"""
grandqc_unet.py
---------------
Standalone, zero-extra-dependency PyTorch implementation of the GrandQC
Stage-2 Multi-Class Artifact Segmentation network (`GrandQC_MPP15.pth`,
`GrandQC_MPP1.pth`, `GrandQC_MPP2.pth`), immune to Python 3.13 / PyTorch 2.6+
`weights_only=True` and `timm >= 1.0` / `segmentation_models_pytorch` pickle
incompatibilities.

Audit note on internal JPEG Q=80 preprocessing:
- In the official `cpath-ukk/grandqc` repository, internal OpenCV `JPEG Q=80`
  re-encoding exists ONLY in Stage 1 (`wsi_tis_detect.py`, coarse `MPP=10`
  tissue detector).
- Stage 2 (`wsi_process.py`, `GrandQC_MPP15.pth` at `1.5 MPP`, `512x512` tiles)
  uses pure ImageNet RGB normalization (`mean=[0.485, 0.456, 0.406]`,
  `std=[0.229, 0.224, 0.225]`) with ZERO internal JPEG compression.
  Reconstructed codec tiles therefore enter this network completely unaltered.

Attribution & Non-Commercial License Notice (required by GrandQC):
- Citation: Weng, Z., Seper, A., Pryalukhin, A. et al. "GrandQC: A comprehensive
  solution to quality control problem in digital pathology." Nature Communications
  15, 10685 (2024). https://doi.org/10.1038/s41467-024-54769-y
- License: Original GrandQC weights and test datasets are distributed by
  cpath-ukk under CC BY-NC-SA 4.0 (non-commercial academic research only):
  https://github.com/cpath-ukk/grandqc/blob/main/LICENSE
"""

from __future__ import annotations

import pickle
import types
import urllib.request
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GRANDQC_MPP15_URL = "https://zenodo.org/api/records/14041538/files/GrandQC_MPP15.pth/content"
GRANDQC_MPP15_ZENODO_TEST_URL = "https://zenodo.org/api/records/14039591/files/MPP15.tar/content"

# Official GrandQC Artifact Class Coding (0 = unannotated ignore in Zenodo GT)
GRANDQC_IGNORE_CLASS = 0
GRANDQC_CLASSES: dict[int, str] = {
    1: "Normal Tissue",
    2: "Fold",
    3: "Darkspot & Foreign",
    4: "Pen Marking",
    5: "Edge & Air Bubble",
    6: "Out of Focus",
    7: "Background",
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# EfficientNet-B0 Encoder + UNet Decoder (exact `smp==0.3.1` key layout)
# ---------------------------------------------------------------------------


class _SqueezeExcite(nn.Module):
    def __init__(self, in_chs: int, rd_chs: int) -> None:
        super().__init__()
        self.conv_reduce = nn.Conv2d(in_chs, rd_chs, kernel_size=1, bias=True)
        self.act1 = nn.SiLU(inplace=True)
        self.conv_expand = nn.Conv2d(rd_chs, in_chs, kernel_size=1, bias=True)
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_se = x.mean((2, 3), keepdim=True)
        x_se = self.conv_reduce(x_se)
        x_se = self.act1(x_se)
        x_se = self.conv_expand(x_se)
        return x * self.gate(x_se)


class _DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_chs: int, out_chs: int, kernel_size: int = 3, stride: int = 1) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv_dw = nn.Conv2d(in_chs, in_chs, kernel_size, stride=stride, padding=pad, groups=in_chs, bias=False)
        self.bn1 = nn.BatchNorm2d(in_chs)
        self.act1 = nn.SiLU(inplace=True)
        self.se = _SqueezeExcite(in_chs, max(1, in_chs // 4))
        self.conv_pw = nn.Conv2d(in_chs, out_chs, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_chs)
        self.act2 = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_dw(x)
        x = self.bn1(x)
        x = self.act1(x)
        x = self.se(x)
        x = self.conv_pw(x)
        x = self.bn2(x)
        return self.act2(x)


class _InvertedResidual(nn.Module):
    def __init__(
        self,
        in_chs: int,
        out_chs: int,
        dw_kernel_size: int,
        stride: int,
        exp_ratio: int = 6,
    ) -> None:
        super().__init__()
        mid_chs = in_chs * exp_ratio
        pad = dw_kernel_size // 2
        self.has_residual = (in_chs == out_chs) and (stride == 1)
        self.conv_pw = nn.Conv2d(in_chs, mid_chs, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_chs)
        self.act1 = nn.SiLU(inplace=True)
        self.conv_dw = nn.Conv2d(
            mid_chs, mid_chs, dw_kernel_size, stride=stride, padding=pad, groups=mid_chs, bias=False
        )
        self.bn2 = nn.BatchNorm2d(mid_chs)
        self.act2 = nn.SiLU(inplace=True)
        self.se = _SqueezeExcite(mid_chs, max(1, in_chs // 4))
        self.conv_pwl = nn.Conv2d(mid_chs, out_chs, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_chs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.conv_pw(x)
        x = self.bn1(x)
        x = self.act1(x)
        x = self.conv_dw(x)
        x = self.bn2(x)
        x = self.act2(x)
        x = self.se(x)
        x = self.conv_pwl(x)
        x = self.bn3(x)
        if self.has_residual:
            x = x + shortcut
        return x


class _EfficientNetB0Encoder(nn.Module):
    """Exact `timm-efficientnet-b0` encoder layout used by `smp==0.3.1` (`stage_idxs=(2, 3, 5)`)."""

    def __init__(self) -> None:
        super().__init__()
        self.conv_stem = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.act1 = nn.SiLU(inplace=True)

        # EfficientNet-B0 7 block stages: (repeats, in_c, out_c, kernel, stride)
        cfg = [
            (1, 32, 16, 3, 1, True),
            (2, 16, 24, 3, 2, False),
            (2, 24, 40, 5, 2, False),
            (3, 40, 80, 3, 2, False),
            (3, 80, 112, 5, 1, False),
            (4, 112, 192, 5, 2, False),
            (1, 192, 320, 3, 1, False),
        ]
        stages: list[nn.Sequential] = []
        for reps, c_in, c_out, k, s, is_ds in cfg:
            blks: list[nn.Module] = []
            for r in range(reps):
                st = s if r == 0 else 1
                ci = c_in if r == 0 else c_out
                if is_ds:
                    blks.append(_DepthwiseSeparableConv(ci, c_out, kernel_size=k, stride=st))
                else:
                    blks.append(_InvertedResidual(ci, c_out, dw_kernel_size=k, stride=st, exp_ratio=6))
            stages.append(nn.Sequential(*blks))
        self.blocks = nn.Sequential(*stages)

        # Present in saved `GrandQC_MPP*.pth` state_dict (unused during encoder feature forward)
        self.conv_head = nn.Conv2d(320, 1280, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(1280)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        f0 = x
        f1 = self.act1(self.bn1(self.conv_stem(x)))
        f2 = self.blocks[1](self.blocks[0](f1))
        f3 = self.blocks[2](f2)
        f4 = self.blocks[4](self.blocks[3](f3))
        f5 = self.blocks[6](self.blocks[5](f4))
        return [f0, f1, f2, f3, f4, f5]


class _UnetDecoderBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        return self.conv2(x)


class _UnetDecoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # encoder_channels[1:][::-1] = [320, 112, 40, 24, 32]
        in_chs = (320, 256, 128, 64, 32)
        skip_chs = (112, 40, 24, 32, 0)
        out_chs = (256, 128, 64, 32, 16)
        self.blocks = nn.ModuleList(
            [_UnetDecoderBlock(ic, sc, oc) for ic, sc, oc in zip(in_chs, skip_chs, out_chs)]
        )

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        feats = features[1:][::-1]
        x = feats[0]
        skips = feats[1:]
        for i, blk in enumerate(self.blocks):
            skip = skips[i] if i < len(skips) else None
            x = blk(x, skip)
        return x


class GrandQCArtifactUnet(nn.Module):
    """GrandQC 8-channel (`0..7`) Artifact Segmentation UNet."""

    def __init__(self, num_classes: int = 8) -> None:
        super().__init__()
        self.encoder = _EfficientNetB0Encoder()
        self.decoder = _UnetDecoder()
        self.segmentation_head = nn.Sequential(
            nn.Conv2d(16, num_classes, kernel_size=3, padding=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(x)
        dec = self.decoder(feats)
        logits = self.segmentation_head(dec)
        return F.softmax(logits, dim=1)


# ---------------------------------------------------------------------------
# Safe Pickle Weight Extractor & High-Level Predictor
# ---------------------------------------------------------------------------


class _ShellModule(nn.Module):
    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)


class _SafeGrandQCUnpickler(pickle.Unpickler):
    """Maps pickled `segmentation_models_pytorch.*` / legacy `timm.*` classes to neutral `nn.Module` shells."""

    def find_class(self, module: str, name: str) -> type:
        if module.startswith("segmentation_models_pytorch") or module.startswith("timm"):
            return type(name, (_ShellModule,), {"__module__": module})
        return super().find_class(module, name)


def extract_grandqc_state_dict(checkpoint_path: Path) -> dict[str, torch.Tensor]:
    fake_pkl = types.ModuleType("_grandqc_fake_pkl")
    fake_pkl.Unpickler = _SafeGrandQCUnpickler  # type: ignore[attr-defined]
    fake_pkl.load = lambda f, **kw: _SafeGrandQCUnpickler(f).load()  # type: ignore[attr-defined]
    obj = torch.load(checkpoint_path, map_location="cpu", pickle_module=fake_pkl, weights_only=False)
    if isinstance(obj, dict) and "state_dict" in obj:
        return dict(obj["state_dict"])
    if isinstance(obj, dict):
        return dict(obj)
    return dict(obj.state_dict())


def ensure_grandqc_weights(cache_dir: Path | None = None, url: str = GRANDQC_MPP15_URL) -> Path:
    dst_dir = cache_dir or (Path.home() / ".cache" / "wsi_benchmark_weights")
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / "GrandQC_MPP15.pth"
    if not (dst.exists() and dst.stat().st_size > 20_000_000):
        print(f"[GrandQC] Downloading official GrandQC_MPP15.pth from Zenodo -> {dst} ...", flush=True)
        urllib.request.urlretrieve(url, dst)
    return dst


class GrandQCPredictor:
    """Batch predictor for `512x512` RGB `uint8` tiles at `1.5 MPP` (NO internal JPEG re-encoding)."""

    def __init__(self, device: torch.device, checkpoint_path: Path | None = None, cache_dir: Path | None = None) -> None:
        self.device = device
        ckpt = checkpoint_path if (checkpoint_path and checkpoint_path.exists()) else ensure_grandqc_weights(cache_dir)
        sd = extract_grandqc_state_dict(ckpt)
        self.model = GrandQCArtifactUnet(num_classes=8)
        self.model.load_state_dict(sd, strict=True)
        self.model.eval().to(device)

        self._mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def predict_batch(
        self,
        tiles_u8: Sequence[np.ndarray] | np.ndarray,
        batch_size: int = 16,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns `(pred_masks_u8 [N, H, W], oof_prob_f32 [N, H, W])`.

        Channel `0` is non-annotated ignore during training (zero probability mass);
        `argmax` over channels `1..7` (identical to `0..7` in practice) guarantees valid class IDs `1..7`.
        """
        arr = np.asarray(tiles_u8, dtype=np.uint8)
        if arr.ndim == 3:
            arr = arr[None, ...]
        n, h, w, c = arr.shape
        if c != 3:
            raise ValueError(f"Expected RGB uint8 tiles (N, H, W, 3), got {arr.shape}")

        masks_out = np.empty((n, h, w), dtype=np.uint8)
        oof_out = np.empty((n, h, w), dtype=np.float32)

        for start in range(0, n, batch_size):
            batch_np = arr[start : start + batch_size]
            x = torch.from_numpy(batch_np).to(self.device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
            x = (x - self._mean) / self._std
            probs = self.model(x)  # (B, 8, H, W), softmax probabilities
            # Force valid predicted classes 1..7 (channel 0 is unannotated ignore)
            pred_cls = torch.argmax(probs[:, 1:, :, :], dim=1) + 1
            masks_out[start : start + len(batch_np)] = pred_cls.to(torch.uint8).cpu().numpy()
            oof_out[start : start + len(batch_np)] = probs[:, 6, :, :].cpu().numpy()

        return masks_out, oof_out
