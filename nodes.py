from __future__ import annotations

import logging
import os

import numpy as np
import torch
from PIL import Image

import folder_paths

from .rmbg14 import BriaRMBG, postprocess_mask, preprocess_image_uint8
from .utils import get_local_filepath, pil2tensor, tensor2pil_list


log = logging.getLogger("122_kotu.nodes")


_MODEL_CACHE: dict[str, BriaRMBG] = {}


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _get_model_weights_path() -> str:
    model_dir = os.path.join(folder_paths.models_dir, "rembg", "122_kotu")
    url = "https://huggingface.co/briaai/RMBG-1.4/resolve/main/model.pth"
    return get_local_filepath(url, model_dir, "RMBG-1.4-model.pth")


def _get_model(device: torch.device) -> BriaRMBG:
    key = f"RMBG-1.4::{device.type}"
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    weights_path = _get_model_weights_path()
    net = BriaRMBG()
    state = torch.load(weights_path, map_location=device)
    net.load_state_dict(state)
    net.to(device)
    net.eval()
    _MODEL_CACHE[key] = net
    return net


class KotuImageRemoveBackgroundRMBG14:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",)}}

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image_rgba", "alpha")
    FUNCTION = "remove_background"
    CATEGORY = "122_/image/matting"

    def remove_background(self, image: torch.Tensor):
        if not isinstance(image, torch.Tensor):
            raise TypeError("image必须是torch.Tensor")
        if image.ndim != 4:
            raise ValueError("image张量必须为[B,H,W,C]")
        if image.shape[-1] not in (1, 3, 4):
            raise ValueError("image通道数必须为1/3/4")

        device = _select_device()
        net = _get_model(device)
        model_input_hw = (1024, 1024)

        try:
            import comfy.utils

            pbar = comfy.utils.ProgressBar(image.shape[0])
        except Exception:
            pbar = None

        pil_images = tensor2pil_list(image)
        out_rgba: list[Image.Image] = []
        out_alpha: list[Image.Image] = []

        with torch.no_grad():
            for pil_img in pil_images:
                rgb = pil_img.convert("RGB")
                w, h = rgb.size
                rgb_np = np.array(rgb, dtype=np.uint8)
                inp = preprocess_image_uint8(rgb_np, model_input_hw).to(device)
                outs = net(inp)
                alpha_uint8 = postprocess_mask(outs[0], (h, w))
                alpha = Image.fromarray(alpha_uint8, mode="L")

                rgba = rgb.convert("RGBA")
                rgba.putalpha(alpha)
                out_rgba.append(rgba)
                out_alpha.append(alpha)

                if pbar is not None:
                    pbar.update(1)

        rgba_tensor = pil2tensor(out_rgba)
        alpha_tensor = pil2tensor(out_alpha)

        if rgba_tensor.ndim != 4 or rgba_tensor.shape[-1] != 4:
            raise RuntimeError("输出RGBA张量格式异常")
        if alpha_tensor.ndim != 3:
            raise RuntimeError("输出MASK张量格式异常")

        rgba_tensor = rgba_tensor.to(dtype=torch.float32).clamp(0, 1)
        alpha_tensor = alpha_tensor.to(dtype=torch.float32).clamp(0, 1)
        return (rgba_tensor, alpha_tensor)


NODE_CLASS_MAPPINGS = {
    "122_kotu_rmbg14": KotuImageRemoveBackgroundRMBG14,
}


NODE_DISPLAY_NAME_MAPPINGS = {
    "122_kotu_rmbg14": "122_kotu RMBG-1.4 Remove BG",
}

