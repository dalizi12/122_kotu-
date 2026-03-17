from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch


CUSTOM_NODES_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CUSTOM_NODES_DIR))

import importlib


kotu_nodes = importlib.import_module("122_kotu.nodes")


class FakeNet:
    def __init__(self, device: torch.device):
        self.device = device

    def __call__(self, x: torch.Tensor):
        torch.manual_seed(0)
        return [torch.rand((1, 1, 1024, 1024), device=self.device)]


def test_remove_background_shapes_and_ranges(monkeypatch: pytest.MonkeyPatch):
    def fake_get_model(device: torch.device):
        return FakeNet(device)

    monkeypatch.setattr(kotu_nodes, "_get_model", fake_get_model)
    node = kotu_nodes.KotuImageRemoveBackgroundRMBG14()
    image = torch.rand((2, 64, 48, 3), dtype=torch.float32)
    rgba, alpha = node.remove_background(image=image)

    assert rgba.shape == (2, 64, 48, 4)
    assert alpha.shape == (2, 64, 48)
    assert rgba.dtype == torch.float32
    assert alpha.dtype == torch.float32
    assert float(rgba.min()) >= 0.0
    assert float(rgba.max()) <= 1.0
    assert float(alpha.min()) >= 0.0
    assert float(alpha.max()) <= 1.0
    assert torch.allclose(rgba[..., 3], alpha, atol=1.0 / 255.0)


@pytest.mark.skipif(os.environ.get("KOTU_RUN_INTEGRATION") != "1", reason="integration test disabled")
def test_integration_real_model_download_and_infer():
    node = kotu_nodes.KotuImageRemoveBackgroundRMBG14()
    image = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
    image[:, 16:48, 16:48, :] = 1.0
    rgba, alpha = node.remove_background(image=image)

    assert rgba.shape == (1, 64, 64, 4)
    assert alpha.shape == (1, 64, 64)
