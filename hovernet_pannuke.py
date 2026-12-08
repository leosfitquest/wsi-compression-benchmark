"""
hovernet_pannuke.py
-------------------
Dependency-conflict-free PyTorch implementation of TIAToolbox's pretrained
`hovernet_fast-pannuke` model (Graham et al., Medical Image Analysis 2019;
BSD-3-Clause compatible weights from `TIACentre/TIAToolbox_pretrained_weights`).

Why standalone instead of `pip install tiatoolbox`:
- Avoids pulling 30+ heavy WSI/Dask/Numba packages that clash with Colab's
  preinstalled PyTorch / NumPy / CompressAI / Python 3.13 stack.
- Avoids `skimage.morphology.remove_small_objects` (`min_size` -> `max_size`
  breaking API change in scikit-image 0.26) via pure-NumPy connected-component
  filtering.
- Solves the `256x256 -> 164x164` valid-convolution crop cleanly:
  Reflect-pads `256x256` RGB tiles by `48` px per side (`352x352`, divisible by
  32) -> single forward pass yields `260x260` -> watershed on `260x260` ->
  exact center slice `[2:258, 2:258]` (`256x256`) aligned 1:1 with PanNuke GT!
"""

from __future__ import annotations

import math
import urllib.request
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage
from skimage.segmentation import watershed

HOVERNET_PANNUKE_URL = (
    "https://huggingface.co/TIACentre/TIAToolbox_pretrained_weights/resolve/main/hovernet_fast-pannuke.pth"
)
PANNUKE_CLASSES = ("Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial")


def _centre_crop(x: torch.Tensor, crop_hw: tuple[int, int]) -> torch.Tensor:
    ct = crop_hw[0] // 2
    cb = crop_hw[0] - ct
    cl = crop_hw[1] // 2
    cr = crop_hw[1] - cl
    return x[:, :, ct:-cb, cl:-cr]


def _centre_crop_to_shape(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    dh = x.shape[2] - ref.shape[2]
    dw = x.shape[3] - ref.shape[3]
    if dh == 0 and dw == 0:
        return x
    return _centre_crop(x, (dh, dw))


def _remove_small_labels(label_map: np.ndarray, min_size: int) -> np.ndarray:
    """Pure-NumPy replacement for `skimage.morphology.remove_small_objects`."""
    if label_map.max() == 0:
        return label_map
    counts = np.bincount(label_map.ravel())
    drop = counts < min_size
    drop[0] = False
    out = label_map.copy()
    out[drop[out]] = 0
    return out


class TFSamepaddingLayer(nn.Module):
    def __init__(self, ksize: int, stride: int) -> None:
        super().__init__()
        self.ksize = ksize
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[2] % self.stride == 0:
            pad = max(self.ksize - self.stride, 0)
        else:
            pad = max(self.ksize - (x.shape[2] % self.stride), 0)
        p0 = pad // 2
        p1 = pad - p0
        return F.pad(x, (p0, p1, p0, p1), "constant", 0)


class DenseBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        unit_ksizes: list[int],
        unit_chs: list[int],
        unit_count: int,
        split: int = 1,
    ) -> None:
        super().__init__()
        self.nr_unit = unit_count
        self.units = nn.ModuleList()
        cur_ch = in_ch
        for _ in range(unit_count):
            layers = OrderedDict(
                [
                    ("preact_bna/bn", nn.BatchNorm2d(cur_ch, eps=1e-5)),
                    ("preact_bna/relu", nn.ReLU(inplace=True)),
                    ("conv1", nn.Conv2d(cur_ch, unit_chs[0], unit_ksizes[0], stride=1, padding=0, bias=False)),
                    ("conv1/bn", nn.BatchNorm2d(unit_chs[0], eps=1e-5)),
                    ("conv1/relu", nn.ReLU(inplace=True)),
                    (
                        "conv2",
                        nn.Conv2d(
                            unit_chs[0], unit_chs[1], unit_ksizes[1], groups=split, stride=1, padding=0, bias=False
                        ),
                    ),
                ]
            )
            self.units.append(nn.Sequential(layers))
            cur_ch += unit_chs[1]

        self.blk_bna = nn.Sequential(
            OrderedDict([("bn", nn.BatchNorm2d(cur_ch, eps=1e-5)), ("relu", nn.ReLU(inplace=True))])
        )

    def forward(self, prev_feat: torch.Tensor) -> torch.Tensor:
        for idx in range(self.nr_unit):
            new_feat = self.units[idx](prev_feat)
            prev_feat = _centre_crop_to_shape(prev_feat, new_feat)
            prev_feat = torch.cat([prev_feat, new_feat], dim=1)
        return self.blk_bna(prev_feat)


class ResidualBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        unit_ksizes: list[int],
        unit_chs: list[int],
        unit_count: int,
        stride: int = 1,
    ) -> None:
        super().__init__()
        cur_ch = in_ch
        self.units = nn.ModuleList()
        for idx in range(unit_count):
            st = stride if idx == 0 else 1
            unit_layer = [
                ("preact/bn", nn.BatchNorm2d(cur_ch, eps=1e-5)),
                ("preact/relu", nn.ReLU(inplace=True)),
                ("conv1", nn.Conv2d(cur_ch, unit_chs[0], unit_ksizes[0], stride=1, padding=0, bias=False)),
                ("conv1/bn", nn.BatchNorm2d(unit_chs[0], eps=1e-5)),
                ("conv1/relu", nn.ReLU(inplace=True)),
                ("conv2/pad", TFSamepaddingLayer(ksize=unit_ksizes[1], stride=st)),
                ("conv2", nn.Conv2d(unit_chs[0], unit_chs[1], unit_ksizes[1], stride=st, padding=0, bias=False)),
                ("conv2/bn", nn.BatchNorm2d(unit_chs[1], eps=1e-5)),
                ("conv2/relu", nn.ReLU(inplace=True)),
                ("conv3", nn.Conv2d(unit_chs[1], unit_chs[2], unit_ksizes[2], stride=1, padding=0, bias=False)),
            ]
            if idx == 0:
                unit_layer = unit_layer[2:]
            self.units.append(nn.Sequential(OrderedDict(unit_layer)))
            cur_ch = unit_chs[-1]

        self.shortcut = (
            nn.Conv2d(in_ch, unit_chs[-1], 1, stride=stride, bias=False)
            if (in_ch != unit_chs[-1] or stride != 1)
            else None
        )
        self.blk_bna = nn.Sequential(
            OrderedDict([("bn", nn.BatchNorm2d(cur_ch, eps=1e-5)), ("relu", nn.ReLU(inplace=True))])
        )

    def forward(self, prev_feat: torch.Tensor) -> torch.Tensor:
        shortcut = prev_feat if self.shortcut is None else self.shortcut(prev_feat)
        for unit in self.units:
            prev_feat = unit(prev_feat) + shortcut
            shortcut = prev_feat
        return self.blk_bna(prev_feat)


class UpSample2x(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("unpool_mat", torch.ones((2, 2), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        ret = torch.tensordot(x.unsqueeze(-1), self.unpool_mat.unsqueeze(0), dims=1)
        return ret.permute(0, 1, 2, 4, 3, 5).reshape((b, c, h * 2, w * 2))


class HoVerNetFastPanNuke(nn.Module):
    """Exact state_dict-compatible `HoVerNet(num_types=6, mode='fast')`."""

    def __init__(self, num_input_channels: int = 3, num_types: int = 6) -> None:
        super().__init__()
        self.num_types = num_types
        self.conv0 = nn.Sequential(
            OrderedDict(
                [
                    ("pad", TFSamepaddingLayer(ksize=7, stride=1)),
                    ("/", nn.Conv2d(num_input_channels, 64, 7, stride=1, padding=0, bias=False)),
                    ("bn", nn.BatchNorm2d(64, eps=1e-5)),
                    ("relu", nn.ReLU(inplace=True)),
                ]
            )
        )
        self.d0 = ResidualBlock(64, [1, 3, 1], [64, 64, 256], 3, stride=1)
        self.d1 = ResidualBlock(256, [1, 3, 1], [128, 128, 512], 4, stride=2)
        self.d2 = ResidualBlock(512, [1, 3, 1], [256, 256, 1024], 6, stride=2)
        self.d3 = ResidualBlock(1024, [1, 3, 1], [512, 512, 2048], 3, stride=2)
        self.conv_bot = nn.Conv2d(2048, 1024, 1, stride=1, padding=0, bias=False)

        self.decoder = nn.ModuleDict(
            OrderedDict(
                [
                    ("tp", self._create_decoder_branch(ksize=3, out_ch=num_types)),
                    ("np", self._create_decoder_branch(ksize=3, out_ch=2)),
                    ("hv", self._create_decoder_branch(ksize=3, out_ch=2)),
                ]
            )
        )
        self.upsample2x = UpSample2x()

    @staticmethod
    def _create_decoder_branch(ksize: int, out_ch: int) -> nn.Sequential:
        u3 = nn.Sequential(
            OrderedDict(
                [
                    ("conva", nn.Conv2d(1024, 256, ksize, stride=1, padding=0, bias=False)),
                    ("dense", DenseBlock(256, [1, ksize], [128, 32], 8, split=4)),
                    ("convf", nn.Conv2d(512, 512, 1, stride=1, padding=0, bias=False)),
                ]
            )
        )
        u2 = nn.Sequential(
            OrderedDict(
                [
                    ("conva", nn.Conv2d(512, 128, ksize, stride=1, padding=0, bias=False)),
                    ("dense", DenseBlock(128, [1, ksize], [128, 32], 4, split=4)),
                    ("convf", nn.Conv2d(256, 256, 1, stride=1, padding=0, bias=False)),
                ]
            )
        )
        u1 = nn.Sequential(
            OrderedDict(
                [
                    ("conva/pad", TFSamepaddingLayer(ksize=ksize, stride=1)),
                    ("conva", nn.Conv2d(256, 64, ksize, stride=1, padding=0, bias=False)),
                ]
            )
        )
        u0 = nn.Sequential(
            OrderedDict(
                [
                    ("bn", nn.BatchNorm2d(64, eps=1e-5)),
                    ("relu", nn.ReLU(inplace=True)),
                    ("conv", nn.Conv2d(64, out_ch, 1, stride=1, padding=0, bias=True)),
                ]
            )
        )
        return nn.Sequential(OrderedDict([("u3", u3), ("u2", u2), ("u1", u1), ("u0", u0)]))

    def forward(self, x_nchw_u8_float: torch.Tensor) -> dict[str, torch.Tensor]:
        x = x_nchw_u8_float / 255.0
        d0 = self.d0(self.conv0(x))
        d1 = self.d1(d0)
        d2 = self.d2(d1)
        d3 = self.conv_bot(self.d3(d2))
        d = [_centre_crop(d0, (92, 92)), _centre_crop(d1, (36, 36)), d2, d3]

        out: dict[str, torch.Tensor] = OrderedDict()
        for branch_name, branch_desc in self.decoder.items():
            u3 = branch_desc[0](self.upsample2x(d[-1]) + d[-2])
            u2 = branch_desc[1](self.upsample2x(u3) + d[-3])
            u1 = branch_desc[2](self.upsample2x(u2) + d[-4])
            out[branch_name] = branch_desc[3](u1)
        return out


def _watershed_np_hv(np_prob_2d: np.ndarray, hv_2ch: np.ndarray, scale_factor: float = 1.0) -> np.ndarray:
    """TIAToolbox HoVer-Net watershed post-processing without scikit-image version fragility."""
    blb = (np_prob_2d >= 0.5).astype(np.int32)
    blb = ndimage.label(blb)[0]
    blb = _remove_small_labels(blb, min_size=10)
    blb[blb > 0] = 1

    if blb.max() == 0:
        return np.zeros_like(blb, dtype=np.int32)

    h_dir = cv2.normalize(hv_2ch[..., 0], None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    v_dir = cv2.normalize(hv_2ch[..., 1], None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)

    ksize = int((20 * scale_factor) + 1)
    obj_size = math.ceil(10 * (scale_factor ** 2))

    sobel_h = 1.0 - cv2.normalize(
        cv2.Sobel(h_dir, cv2.CV_64F, 1, 0, ksize=ksize), None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F
    )
    sobel_v = 1.0 - cv2.normalize(
        cv2.Sobel(v_dir, cv2.CV_64F, 0, 1, ksize=ksize), None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F
    )

    overall = np.maximum(sobel_h, sobel_v) - (1 - blb)
    overall[overall < 0] = 0

    dist = -cv2.GaussianBlur((1.0 - overall) * blb, (3, 3), 0)
    overall_bin = (overall >= 0.4).astype(np.int32)

    marker = blb - overall_bin
    marker[marker < 0] = 0
    marker = ndimage.binary_fill_holes(marker).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    marker = cv2.morphologyEx(marker, cv2.MORPH_OPEN, kernel)
    marker = ndimage.label(marker)[0]
    marker = _remove_small_labels(marker, min_size=obj_size)

    return watershed(dist, markers=marker, mask=blb).astype(np.int32)


def _split_5class_instances(inst_map_256: np.ndarray, tp_map_256: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """
    Remaps cropped 256x256 instance IDs contiguously (1..K) and assigns each
    nucleus instance to its majority PanNuke class (1..5 -> channels 0..4).
    """
    clean_inst = _remove_small_labels(inst_map_256, min_size=6)
    uniq_ids = np.unique(clean_inst)
    uniq_ids = uniq_ids[uniq_ids > 0]

    remapped_bin = np.zeros((256, 256), dtype=np.int32)
    class_maps = [np.zeros((256, 256), dtype=np.int32) for _ in range(5)]

    for new_id, old_id in enumerate(uniq_ids, start=1):
        m = clean_inst == old_id
        remapped_bin[m] = new_id
        vals, counts = np.unique(tp_map_256[m], return_counts=True)
        order = np.argsort(-counts)
        cls_id = int(vals[order[0]])
        if cls_id == 0 and len(order) > 1:
            cls_id = int(vals[order[1]])
        if 1 <= cls_id <= 5:
            class_maps[cls_id - 1][m] = new_id

    return remapped_bin, class_maps


class HoVerNetPanNukePredictor:
    """Downloads/caches `hovernet_fast-pannuke.pth` and predicts full 256x256 instance masks."""

    def __init__(self, device: torch.device, cache_dir: Path = Path("/tmp/hovernet_cache")) -> None:
        self.device = device
        cache_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = cache_dir / "hovernet_fast-pannuke.pth"
        if not ckpt_path.exists() or ckpt_path.stat().st_size < 50 * 1024 * 1024:
            print(f"[HoVer-Net] Downloading official weights -> {ckpt_path} ...", flush=True)
            urllib.request.urlretrieve(HOVERNET_PANNUKE_URL, ckpt_path)

        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "desc" in state:
            state = state["desc"]
        self.model = HoVerNetFastPanNuke(num_input_channels=3, num_types=6)
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        real_missing = [k for k in missing if not k.endswith("unpool_mat")]
        if real_missing or unexpected:
            raise RuntimeError(f"HoVer-Net state_dict mismatch: missing={real_missing[:5]}, unexpected={list(unexpected)[:5]}")
        self.model.eval().to(device)

    @torch.inference_mode()
    def predict_batch_256(
        self, tiles_u8: list[np.ndarray] | np.ndarray, batch_size: int = 16
    ) -> list[tuple[np.ndarray, list[np.ndarray]]]:
        """
        Args:
            tiles_u8: Sequence/array of (256, 256, 3) RGB uint8 tiles.
        Returns:
            List of `(inst_bin_256, class_insts_5ch)` aligned 1:1 with input 256x256 tiles.
        """
        arr = np.asarray(tiles_u8, dtype=np.uint8)
        if arr.ndim == 3:
            arr = arr[None, ...]
        if arr.shape[1:] != (256, 256, 3):
            raise ValueError(f"HoVerNetPanNukePredictor expects (N, 256, 256, 3), got {arr.shape}")

        results: list[tuple[np.ndarray, list[np.ndarray]]] = []
        n = len(arr)
        for start in range(0, n, batch_size):
            chunk = torch.from_numpy(arr[start : start + batch_size]).permute(0, 3, 1, 2).to(
                device=self.device, dtype=torch.float32
            )
            # Symmetric 48px reflect pad: 256 -> 352; valid conv crop (-92) -> 260; slice [2:258] -> exact 256
            padded = F.pad(chunk, (48, 48, 48, 48), mode="reflect")
            out_dict = self.model(padded)

            np_batch = F.softmax(out_dict["np"].permute(0, 2, 3, 1), dim=-1)[..., 1].cpu().numpy()
            hv_batch = out_dict["hv"].permute(0, 2, 3, 1).cpu().numpy()
            tp_batch = (
                torch.argmax(F.softmax(out_dict["tp"].permute(0, 2, 3, 1), dim=-1), dim=-1)
                .to(torch.uint8)
                .cpu()
                .numpy()
            )
            assert np_batch.shape[1:3] == (260, 260), f"Unexpected raw HoVer-Net output shape: {np_batch.shape}"

            for b in range(len(np_batch)):
                inst_260 = _watershed_np_hv(np_batch[b], hv_batch[b])
                inst_256 = inst_260[2:258, 2:258]
                tp_256 = tp_batch[b, 2:258, 2:258]
                results.append(_split_5class_instances(inst_256, tp_256))

        return results
