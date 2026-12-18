#!/usr/bin/env bash
# NVMe soak test (see DRIVES.md): a 24 GB write, then cycles of read-back, 64-thread 4 KB random reads,
# mixed I/O and 8 GB rewrites, with idle gaps of 0.5-45 s. Each fio run has a deadline, and the drive's
# controller must stay "live"; otherwise it logs HANG and stops. WRITES the test file (deleted at the end).
# Usage: soak.sh <drive serial> <test file on that drive> [seconds, default 360]
SERIAL=${1:?serial}; T=${2:?test file}
CTRL=$(for c in /sys/class/nvme/nvme*; do [[ $(cat $c/serial | xargs) == "$SERIAL" ]] && echo $c; done)
[[ -n $CTRL ]] || { echo "no NVMe controller with serial $SERIAL" >&2; exit 2; }
OUT=${TMPDIR:-/tmp}/soak-last.json
END=$(( $(date +%s) + ${3:-360} ))
trap 'rm -f "$T"' EXIT
GAPS=(0.5 1 2 5 10 20 45)
log(){ echo "$(date +%H:%M:%S) $*"; }

run(){ # name deadline fio-args...
  local name=$1 dl=$2; shift 2
  fio --name="$name" --filename="$T" --direct=1 --output-format=json "$@" > $OUT 2>&1 &
  local pid=$! t0=$(date +%s)
  while kill -0 $pid 2>/dev/null; do
    if (( $(date +%s) - t0 > dl )) || [[ $(cat $CTRL/state) != live ]]; then
      log "HANG during $name (state $(cat $CTRL/state))"; journalctl -k --since '-2 min' --no-pager | grep -i "$(basename $CTRL)" | tail -5; exit 1
    fi
    sleep 0.5
  done
  python3 -I - "$name" "$OUT" <<'EOF'
import json,sys
r=json.load(open(sys.argv[2]))['jobs'][0]
rd,wr=r['read'],r['write']
p=lambda x:'%.2f GB/s %.0f IOPS'%(x['bw_bytes']/1e9,x['iops'])
print('   %-8s read %s | write %s'%(sys.argv[1],p(rd),p(wr)))
EOF
}

log "start; apst tolerance $(cat $CTRL/power/pm_qos_latency_tolerance_us), temp $(( $(cat $CTRL/hwmon*/temp1_input)/1000 )) C"
run write 900 --rw=write --bs=1M --size=24G --ioengine=libaio --iodepth=32
i=0
while (( $(date +%s) < END )); do
  g=${GAPS[$(( i % ${#GAPS[@]} ))]}; i=$((i+1))
  log "cycle $i, idle gap ${g}s, temp $(( $(cat $CTRL/hwmon*/temp1_input)/1000 )) C"
  sleep $g; run seqread 60 --readonly --rw=read --bs=1M --ioengine=libaio --iodepth=32 --time_based --runtime=10
  sleep $g; run randread 60 --readonly --rw=randread --bs=4k --ioengine=psync --numjobs=64 --group_reporting --time_based --runtime=10
  sleep $g; run mixed 60 --rw=randrw --rwmixread=80 --bs=64k --ioengine=libaio --iodepth=16 --time_based --runtime=10
  sleep $g; run rewrite 400 --rw=write --bs=1M --size=8G --ioengine=libaio --iodepth=32
done
log "PASS: $i cycles, no hang; reset_count $(cat $CTRL/diag/reset_count), errors $(cat $CTRL/diag/command_error_count)"
