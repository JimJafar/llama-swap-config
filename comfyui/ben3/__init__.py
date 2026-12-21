"""BEN3 background removal for ComfyUI (2026-12-01).

PramaLLC/BEN3 (MIT; DINOv3 ViT-B/16 backbone under Meta's DINOv3 License) has no ComfyUI node,
so this is a small local one. The network is BEN3's own code (ben3_model.py); the weights are
/mnt/data2/models/diffusion/background-removal/ben3.safetensors, converted once from the
SHA-256-checked ben3.pth with torch.load(weights_only=True).

Two nodes: "Remove Background (BEN3)" (images -> RGBA cut-out + mask) and "Video Background to
Colour (BEN3)" (a VIDEO streamed a few frames at a time to an H.264 MP4 on a solid colour, audio
kept, flat memory whatever the length; an output node, it writes the file itself).

It is light (116M parameters, ~0.25 GB in fp16), so it does not take a card from llama-swap:
it runs on whichever of ComfyUI's GPUs has room (ZOTAC first, then the 3090), else on the CPU,
and goes back to the CPU after each run so it holds no VRAM. marvin-gpu-guard skips prompts
made only of light nodes like this one. Source lives in ~/llama-swap/comfyui/ben3 and is
symlinked into ComfyUI's custom_nodes.
"""
import logging
import os
from fractions import Fraction

import av
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

import comfy.model_management
import comfy.utils
import folder_paths

from .ben3_model import DPTSegmentation

FOLDER = "background_removal"
DEFAULT_DIR = "/mnt/data2/models/diffusion/background-removal"
NEED_GIB = 3.0      # free VRAM a card needs before BEN3 uses it (weights + 1024² activations)
CHUNK = 4           # images per forward pass
VIDEO_CHUNK = 8     # video frames decoded, cut out and encoded at a time

log = logging.getLogger("ben3")

# Core ComfyUI has this folder too (its RemoveBackground node, BiRefNet only); add the shared store.
if DEFAULT_DIR not in folder_paths.get_folder_paths(FOLDER):
    folder_paths.add_model_folder_path(FOLDER, DEFAULT_DIR)

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
_cache = {}


def _model(name):
    if _cache.get("name") != name:
        net = DPTSegmentation().eval()
        sd = load_file(folder_paths.get_full_path_or_raise(FOLDER, name))
        # The checkpoint was saved with transformers 4.x; 5.x nests DINOv3's blocks one level
        # deeper (encoder.layer.N -> encoder.model.layer.N). Same weights, same hidden states.
        if any(k.startswith("encoder.model.") for k in net.state_dict()):
            sd = {("encoder.model.layer." + k[len("encoder.layer."):]
                   if k.startswith("encoder.layer.") else k): v for k, v in sd.items()}
        net.load_state_dict(sd, strict=True)
        _cache.clear()
        _cache.update(name=name, net=net)
    return _cache["net"]


def _pick_device(choice):
    if choice == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    if choice.startswith("cuda:"):
        return torch.device(choice)
    # auto: the ZOTAC (cuda:1) first, then the 3090 (cuda:0), whichever has room.
    for i in sorted(range(torch.cuda.device_count()), reverse=True):
        if torch.cuda.mem_get_info(i)[0] / 2**30 >= NEED_GIB:
            return torch.device(f"cuda:{i}")
    log.info("no GPU has %.1f GiB free; running BEN3 on the CPU", NEED_GIB)
    return torch.device("cpu")


def _predict(net, dev, rgb, size):
    """Masks (N, H, W, float 0-1, on `dev`) for 8-bit RGB frames (N, H, W, 3).
    BEN3's own preprocessing: Lanczos to size x size, ImageNet normalisation."""
    fp16 = dev.type == "cuda"
    h, w = rgb.shape[1], rgb.shape[2]
    x = np.stack([cv2.resize(a, (size, size), interpolation=cv2.INTER_LANCZOS4) for a in rgb])
    x = torch.from_numpy(x).permute(0, 3, 1, 2).float().div_(255.0)
    x = ((x - _MEAN) / _STD).to(dev)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
        pred, score = net(x.half() if fp16 else x)
        pred = torch.sigmoid(pred)
        best = pred[torch.arange(pred.shape[0], device=dev), score.argmax(dim=1)]
    m = F.interpolate(best.unsqueeze(1).float(), size=(h, w), mode="bilinear", align_corners=False)
    return m[:, 0].clamp_(0, 1)


class _OnDevice:
    """The model on the chosen device for one run, back on the CPU afterwards (holds no VRAM)."""

    def __init__(self, model, device):
        self.net, self.dev = _model(model), _pick_device(device)

    def __enter__(self):
        fp16 = self.dev.type == "cuda"
        self.net.to(device=self.dev, dtype=torch.float16 if fp16 else torch.float32)
        return self.net, self.dev

    def __exit__(self, *exc):
        self.net.to("cpu", dtype=torch.float32)
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()


class BEN3RemoveBackground:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model": (folder_paths.get_filename_list(FOLDER),),
                "resolution": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 16,
                                       "tooltip": "Size the model sees; it was trained at 1024."}),
                "device": (["auto", "cpu", "cuda:0", "cuda:1"], {"default": "auto"}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("cutout", "mask")
    FUNCTION = "run"
    CATEGORY = "image/background"
    DESCRIPTION = "Removes the background with BEN3: an RGBA cut-out and its mask (1 = keep)."

    def run(self, image, model, resolution, device):
        h, w = image.shape[1], image.shape[2]
        masks = []
        with _OnDevice(model, device) as (net, dev):
            for i in range(0, image.shape[0], CHUNK):
                rgb = (image[i:i + CHUNK, :, :, :3].clamp(0, 1) * 255).round().byte().cpu().numpy()
                masks.append(_predict(net, dev, rgb, resolution).cpu())
        mask = torch.cat(masks)
        cutout = torch.cat([image[..., :3], mask.unsqueeze(-1)], dim=-1)
        log.info("BEN3: %d image(s) %dx%d on %s", image.shape[0], w, h, dev)
        return (cutout, mask)


def _hex_rgb(text):
    t = text.strip().lstrip("#")
    if len(t) == 3:
        t = "".join(c * 2 for c in t)
    try:
        return tuple(int(t[i:i + 2], 16) for i in (0, 2, 4)) if len(t) == 6 else None
    except ValueError:
        return None


class BEN3VideoBackground:
    """Streams a video through BEN3 a few frames at a time and writes an H.264 MP4 with the
    background replaced by a solid colour, keeping the audio. Memory stays flat with length
    (a whole 1080p clip as ComfyUI frames would need ~25 MB of RAM per frame)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("VIDEO",),
                "background": ("STRING", {"default": "#00b140", "tooltip": "Colour behind the subject, as hex."}),
                "model": (folder_paths.get_filename_list(FOLDER),),
                "resolution": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 16}),
                "device": (["auto", "cpu", "cuda:0", "cuda:1"], {"default": "auto"}),
                "filename_prefix": ("STRING", {"default": "remove-background-video"}),
            }
        }

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "run"
    CATEGORY = "image/background"
    DESCRIPTION = "Replaces a video's background with a solid colour using BEN3 (MP4, audio kept)."

    def run(self, video, background, model, resolution, device, filename_prefix):
        colour = _hex_rgb(background)
        if colour is None:
            raise ValueError(f"background must be a hex colour like #00b140, not {background!r}")
        src = video.get_stream_source()
        if hasattr(src, "seek"):
            src.seek(0)
        folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory())
        file = f"{name}_{counter:05}_.mp4"
        path = os.path.join(folder, file)

        with _OnDevice(model, device) as (net, dev), av.open(src) as inp, \
                av.open(path, "w", options={"movflags": "+faststart"}) as out:
            vin = inp.streams.video[0]
            vin.thread_type = "AUTO"
            ain = inp.streams.audio[0] if inp.streams.audio else None
            # The nominal rate (24, not an average like 575/24 from a dropped frame), and the
            # input's own time base below, so frame timestamps copy exactly; rounding them
            # into a coarser time base can give two frames one tick, which the muxer rejects.
            rate = vin.guessed_rate or vin.base_rate or vin.average_rate or Fraction(30)
            total = vin.frames or (int(float(vin.duration * vin.time_base) * rate) if vin.duration else 0)
            pbar = comfy.utils.ProgressBar(max(total or 0, 1))
            bg = torch.tensor(colour, dtype=torch.float32, device=dev).view(1, 1, 1, 3)

            vout = out.add_stream("libx264", rate=rate, options={"crf": "18", "preset": "medium"})
            vout.pix_fmt = "yuv420p"
            vout.codec_context.time_base = vin.time_base
            vout.time_base = vin.time_base
            audio = _AudioOut(out, ain) if ain else None
            state = {"started": False, "last_pts": None, "done": 0}
            pending_audio = []   # audio packets that arrive before the video stream is sized

            def flush(frames):
                comfy.model_management.throw_exception_if_processing_interrupted()
                rgb = np.stack([f for f, _ in frames])
                if not state["started"]:
                    vout.height, vout.width = rgb.shape[1], rgb.shape[2]
                    state["started"] = True
                m = _predict(net, dev, rgb, resolution).unsqueeze(-1)
                comp = torch.from_numpy(rgb).to(dev).float() * m + bg * (1 - m)
                comp = comp.round_().clamp_(0, 255).byte().cpu().numpy()
                for arr, pts in zip(comp, (p for _, p in frames)):
                    vf = av.VideoFrame.from_ndarray(arr, format="rgb24")
                    if pts is not None:
                        if state["last_pts"] is not None and pts <= state["last_pts"]:
                            pts = state["last_pts"] + 1
                        vf.pts, vf.time_base = pts, vin.time_base
                        state["last_pts"] = pts
                    out.mux(vout.encode(vf))
                for pkt in pending_audio:
                    audio.add(pkt)
                pending_audio.clear()
                state["done"] += len(frames)
                pbar.update_absolute(min(state["done"], total or state["done"]), max(total or state["done"], 1))

            frames = []
            for packet in inp.demux(*(s for s in (vin, ain) if s is not None)):
                if packet.stream is vin:
                    for fr in packet.decode():
                        arr = fr.to_ndarray(format="rgb24")
                        k = round((fr.rotation or 0) / 90) % 4   # phone clips carry a display rotation
                        if k:
                            arr = np.ascontiguousarray(np.rot90(arr, k))
                        h, w = arr.shape[0] - arr.shape[0] % 2, arr.shape[1] - arr.shape[1] % 2
                        frames.append((arr[:h, :w], fr.pts))   # H.264 4:2:0 needs even sizes
                        if len(frames) == VIDEO_CHUNK:
                            flush(frames)
                            frames = []
                elif audio is not None:
                    (audio.add(packet) if state["started"] else pending_audio.append(packet))
            if frames:
                flush(frames)
            if not state["started"]:
                raise RuntimeError("the video has no frames")
            out.mux(vout.encode(None))
            for pkt in pending_audio:
                audio.add(pkt)
            if audio:
                audio.finish()
        log.info("BEN3 video: %d frames -> %s on %s", state["done"], file, dev)
        return {"ui": {"images": [{"filename": file, "subfolder": subfolder, "type": "output"}],
                       "animated": (True,)}}


class _AudioOut:
    """Copies AAC/MP3 audio as it is; anything else is re-encoded to AAC."""

    def __init__(self, out, ain):
        self.out, self.ain = out, ain
        self.copy = ain.codec_context.name in ("aac", "mp3")
        if self.copy:
            self.stream = out.add_stream_from_template(ain)
        else:
            rate = ain.codec_context.sample_rate or 48000
            layout = ain.codec_context.layout.name if ain.codec_context.layout else "stereo"
            self.stream = out.add_stream("aac", rate=rate)
            self.stream.codec_context.layout = layout
            self.resampler = av.AudioResampler(format="fltp", layout=layout, rate=rate)
            self.fifo = av.AudioFifo()

    def add(self, packet):
        if self.copy:
            if packet.dts is None:
                return
            packet.stream = self.stream
            self.out.mux(packet)
            return
        for fr in packet.decode():
            fr.pts = None
            for r in self.resampler.resample(fr):
                self.fifo.write(r)
        self._drain(1024)

    def _drain(self, n):
        while self.fifo.samples >= n:
            self.out.mux(self.stream.encode(self.fifo.read(n)))

    def finish(self):
        if not self.copy:
            for r in self.resampler.resample(None):
                self.fifo.write(r)
            if self.fifo.samples:
                self.out.mux(self.stream.encode(self.fifo.read()))
            self.out.mux(self.stream.encode(None))


NODE_CLASS_MAPPINGS = {
    "BEN3RemoveBackground": BEN3RemoveBackground,
    "BEN3VideoBackground": BEN3VideoBackground,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "BEN3RemoveBackground": "Remove Background (BEN3)",
    "BEN3VideoBackground": "Video Background to Colour (BEN3)",
}
