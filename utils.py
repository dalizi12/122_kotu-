from __future__ import annotations

import hashlib
import logging
import os
from urllib.parse import urlparse

import numpy as np
import torch
from PIL import Image


log = logging.getLogger("122_kotu.rmbg")


def tensor2pil_list(tensor: torch.Tensor) -> list[Image.Image]:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("image必须是torch.Tensor")
    if tensor.ndim != 4:
        raise ValueError("image张量必须为[B,H,W,C]")
    if tensor.shape[-1] not in (1, 3, 4):
        raise ValueError("image通道数必须为1/3/4")

    out: list[Image.Image] = []
    for i in range(tensor.shape[0]):
        img = tensor[i].detach().cpu().clamp(0, 1).numpy()
        img = (img * 255.0).round().astype(np.uint8)
        if img.shape[-1] == 1:
            img = img[:, :, 0]
            out.append(Image.fromarray(img, mode="L"))
        elif img.shape[-1] == 3:
            out.append(Image.fromarray(img, mode="RGB"))
        else:
            out.append(Image.fromarray(img, mode="RGBA"))
    return out


def pil2tensor(images: Image.Image | list[Image.Image]) -> torch.Tensor:
    def single(img: Image.Image) -> torch.Tensor:
        arr = np.array(img).astype(np.float32) / 255.0
        if arr.ndim == 2:
            return torch.from_numpy(arr).unsqueeze(0)
        return torch.from_numpy(arr).unsqueeze(0)

    if isinstance(images, Image.Image):
        return single(images)
    return torch.cat([single(im) for im in images], dim=0)


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_local_filepath(url: str, dirname: str, local_file_name: str | None = None) -> str:
    from torch.hub import download_url_to_file

    ensure_dir(dirname)
    if not local_file_name:
        parsed = urlparse(url)
        local_file_name = os.path.basename(parsed.path)
    destination = os.path.join(dirname, local_file_name)
    if os.path.exists(destination) and os.path.getsize(destination) > 0:
        return destination

    tmp = destination + ".tmp"
    if os.path.exists(tmp):
        try:
            os.remove(tmp)
        except Exception:
            pass

    log.info("Downloading model: %s", url)
    download_url_to_file(url, tmp, progress=True)
    if not os.path.exists(tmp) or os.path.getsize(tmp) == 0:
        raise RuntimeError("模型下载失败：文件为空")
    os.replace(tmp, destination)
    log.info("Model saved: %s (sha256=%s)", destination, _sha256(destination))
    return destination

