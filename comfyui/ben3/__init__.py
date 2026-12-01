"""BEN3 background removal for ComfyUI (2026-12-01).

PramaLLC/BEN3 (MIT; DINOv3 ViT-B/16 backbone under Meta's DINOv3 License) has no ComfyUI node,
so this is a small local one. The network is BEN3's own code (ben3_model.py); the weights are
/mnt/data/models/diffusion/background-removal/ben3.safetensors, converted once from the
SHA-256-checked ben3.pth with torch.load(weights_only=True).

It is light (116M parameters, ~0.25 GB in fp16), so it does not take a card from llama-swap:
it runs on whichever of ComfyUI's GPUs has room (ZOTAC first, then the 3090), else on the CPU,
and goes back to the CPU after each run so it holds no VRAM. marvin-gpu-guard skips prompts
made only of light nodes like this one. Source lives in ~/llama-swap/comfyui/ben3 and is
symlinked into ComfyUI's custom_nodes.
"""
import logging

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

import folder_paths

from .ben3_model import DPTSegmentation

FOLDER = "background_removal"
DEFAULT_DIR = "/mnt/data/models/diffusion/background-removal"
NEED_GIB = 3.0      # free VRAM a card needs before BEN3 uses it (weights + 1024² activations)
CHUNK = 4           # images per forward pass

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


def _resize(images, size):
    # BEN3's own preprocessing: Lanczos to size x size on 8-bit RGB.
    arr = (images.clamp(0, 1) * 255).round().byte().cpu().numpy()
    out = [cv2.resize(a, (size, size), interpolation=cv2.INTER_LANCZOS4) for a in arr]
    return torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2).float().div_(255.0)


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
        net = _model(model)
        dev = _pick_device(device)
        fp16 = dev.type == "cuda"
        h, w = image.shape[1], image.shape[2]
        masks = []
        try:
            net.to(device=dev, dtype=torch.float16 if fp16 else torch.float32)
            with torch.inference_mode():
                for i in range(0, image.shape[0], CHUNK):
                    x = _resize(image[i:i + CHUNK, :, :, :3], resolution)
                    x = ((x - _MEAN) / _STD).to(dev)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                        pred, score = net(x if not fp16 else x.half())
                        pred = torch.sigmoid(pred)
                        best = pred[torch.arange(pred.shape[0], device=dev), score.argmax(dim=1)]
                    m = F.interpolate(best.unsqueeze(1).float(), size=(h, w), mode="bilinear",
                                      align_corners=False)
                    masks.append(m[:, 0].clamp(0, 1).cpu())
        finally:
            net.to("cpu", dtype=torch.float32)
            if fp16:
                torch.cuda.empty_cache()
        mask = torch.cat(masks)
        cutout = torch.cat([image[..., :3], mask.unsqueeze(-1)], dim=-1)
        log.info("BEN3: %d image(s) %dx%d on %s", image.shape[0], w, h, dev)
        return (cutout, mask)


NODE_CLASS_MAPPINGS = {"BEN3RemoveBackground": BEN3RemoveBackground}
NODE_DISPLAY_NAME_MAPPINGS = {"BEN3RemoveBackground": "Remove Background (BEN3)"}
