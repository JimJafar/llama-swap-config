#!/usr/bin/env bash
# soak.sh plus reads of an existing large file (e.g. a model shard), for a drive that holds data (see DRIVES.md).
# The existing file is only READ (fio --readonly); writes go to a new test file, deleted at the end.
# Usage: soak-with-model-reads.sh <drive serial> <test file on that drive> <existing large file> [seconds, default 360]
SERIAL=${1:?serial}; T=${2:?test file}; SHARD=${3:?existing file}
CTRL=$(for c in /sys/class/nvme/nvme*; do [[ $(cat $c/serial | xargs) == "$SERIAL" ]] && echo $c; done)
[[ -n $CTRL ]] || { echo "no NVMe controller with serial $SERIAL" >&2; exit 2; }
END=$(( $(date +%s) + ${4:-360} ))
GAPS=(0.5 2 5 10 20 45)
OUT=${TMPDIR:-/tmp}/soak-last.json
log(){ echo "$(date +%H:%M:%S) $*"; }
trap 'rm -f $T' EXIT

run(){ # name deadline file fio-args...
  local name=$1 dl=$2 file=$3; shift 3
  fio --name="$name" --filename="$file" --direct=1 --output-format=json "$@" > $OUT 2>&1 &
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
p=lambda x:'%.2f GB/s %.0f IOPS'%(x['bw_bytes']/1e9,x['iops'])
print('   %-12s read %s | write %s'%(sys.argv[1],p(r['read']),p(r['write'])))
EOF
}

log "start: $(basename $CTRL) $(cat $CTRL/model | xargs), link $(cat $(readlink -f $CTRL/device)/current_link_speed), temp $(( $(cat $CTRL/hwmon*/temp1_input)/1000 )) C"
run write 300 $T --rw=write --bs=1M --size=16G --ioengine=libaio --iodepth=32
i=0
while (( $(date +%s) < END )); do
  g=${GAPS[$(( i % ${#GAPS[@]} ))]}; i=$((i+1))
  log "cycle $i, idle gap ${g}s, temp $(( $(cat $CTRL/hwmon*/temp1_input)/1000 )) C"
  sleep $g; run readback 60 $T --readonly --rw=read --bs=1M --ioengine=libaio --iodepth=32 --time_based --runtime=10
  sleep $g; run model-seq 60 $SHARD --readonly --rw=read --bs=1M --ioengine=libaio --iodepth=32 --time_based --runtime=10
  sleep $g; run model-rand 60 $SHARD --readonly --rw=randread --bs=4k --ioengine=psync --numjobs=64 --group_reporting --time_based --runtime=10
  sleep $g; run mixed 60 $T --rw=randrw --rwmixread=80 --bs=64k --ioengine=libaio --iodepth=16 --time_based --runtime=10
  sleep $g; run rewrite 300 $T --rw=write --bs=1M --size=8G --ioengine=libaio --iodepth=32
done
log "PASS: $i cycles, no hang"
