"""
run_lictcm_batch.py
-------------------
Lean in-process GPU/CPU batch runner and library helper for LIC-TCM
(`jmliu206/LIC_TCM`, Liu et al., CVPR 2023 Highlight: "Learned Image Compression
with Mixed Transformer-CNN Architectures").

Supports both:
  1. Standalone CLI batch mode outputting the `score_external_codec.py` contract:
       <work_dir>/bit/<tile_id>.bits
       <work_dir>/dec/<tile_id>.png
       <work_dir>/timings.json
       <work_dir>/lictcm_meta.json
  2. Direct in-memory array encoding/decoding (`encode_lictcm_batch`) for
     `evaluate_colab_grandqc.py` (Track C1) and `evaluate_colab_b1_b2.py`
     (Track B1/B2) across all 6 official MSE checkpoints (`q1..q6`).

Compatibility fixes handled transparently without modifying external packages:
  - Namespace-isolated dynamic import of `models/tcm.py` (avoids `sys.modules['models']`
    collision when running in the same Python process as `MLIC++`).
  - `timm.models.layers` (`trunc_normal_`, `DropPath`, `to_2tuple`) shim for
    `timm >= 1.0` or `timm`-free environments.
  - `CompressAI >= 1.2.4` `CompressionModel(entropy_bottleneck_channels=N)` shim,
    `EntropyBottleneck` `_matrix0 <-> _matrices.0` key remapping, and dynamic CDF
    buffer resizing on BOTH `gaussian_conditional` and `entropy_bottleneck`.
  - Device-safe rANS `decompress_tcm()` fixing upstream `models/tcm.py` line 613
    (`torch.Tensor(rv)` CPU hardcoding that otherwise crashes on CUDA).
  - Automatic `(N, M)` channel detection from checkpoint (`N=64` Small 6-point
    curve or `N=128` Large) and `PyTorch >= 2.6` `weights_only=False`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import struct
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from run_mlicpp_batch import (
    _ensure_compressai_compat,
    _quick_psnr,
    _rgb_to_tensor,
    _tensor_to_rgb_u8,
)

# Official `jmliu206/LIC_TCM` Small (N=64, M=320) 6-point MSE checkpoints (Google Drive IDs)
DEFAULT_LICTCM_QS: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
LICTCM_MSE_LAMBDAS: dict[int, float] = {
    1: 0.0025,
    2: 0.0035,
    3: 0.0067,
    4: 0.0130,
    5: 0.0250,
    6: 0.0500,
}
LICTCM_GDRIVE_IDS: dict[int, str] = {
    1: "1zpkW_MCkUWl8nRUlza0L7Fk7dXlXciZd",
    2: "1x2rfIQAv8RsjM3zEByDdOZJtEcPU5XZT",
    3: "17THA1IiPStSO6jG4h5clwkw0ySzgLZID",
    4: "1UbfQFsrr-Z6SrvZvpX4p1QPta5FCORZ5",
    5: "1rc4E2Rke1Jd8UnLq73NaXbfAdcBGGPKg",
    6: "1Quz6_jGJyaG6LMUbT4JuOhhQWxJN26Kh",
}

_HEADER_STRUCT = struct.Struct(">4H2I")  # orig_h, orig_w, z_h, z_w, len_y, len_z (16 bytes)
_TCM_MOD_CACHE: dict[str, Any] = {}


class _FallbackDropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep).div_(keep)
        return x * mask


def _ensure_timm_tcm_shim() -> None:
    """Ensures `from timm.models.layers import trunc_normal_, DropPath, to_2tuple` succeeds."""
    try:
        from timm.models.layers import DropPath, to_2tuple, trunc_normal_  # noqa: F401
        return
    except ImportError:
        pass

    try:
        from timm.layers import DropPath as _DP, to_2tuple as _t2, trunc_normal_ as _tn
    except ImportError:
        _DP = _FallbackDropPath
        _t2 = lambda x: x if isinstance(x, tuple) else (x, x)
        _tn = nn.init.trunc_normal_

    timm_mod = sys.modules.setdefault("timm", types.ModuleType("timm"))
    models_mod = sys.modules.setdefault("timm.models", types.ModuleType("timm.models"))
    layers_mod = sys.modules.setdefault("timm.models.layers", types.ModuleType("timm.models.layers"))
    if not hasattr(layers_mod, "DropPath"):
        layers_mod.DropPath = _DP  # type: ignore[attr-defined]
    if not hasattr(layers_mod, "trunc_normal_"):
        layers_mod.trunc_normal_ = _tn  # type: ignore[attr-defined]
    if not hasattr(layers_mod, "to_2tuple"):
        layers_mod.to_2tuple = _t2  # type: ignore[attr-defined]
    timm_mod.models = models_mod  # type: ignore[attr-defined]
    models_mod.layers = layers_mod  # type: ignore[attr-defined]


def _load_tcm_module(tcm_root: Path) -> Any:
    """Loads `LIC_TCM/models/tcm.py` under an isolated module name to avoid `MLIC++` collisions."""
    tcm_py = tcm_root.resolve() / "models" / "tcm.py"
    if not tcm_py.exists():
        raise FileNotFoundError(f"LIC-TCM model file not found at {tcm_py}")
    key = str(tcm_py)
    if key in _TCM_MOD_CACHE:
        return _TCM_MOD_CACHE[key]

    _ensure_timm_tcm_shim()
    _ensure_compressai_compat()

    spec = importlib.util.spec_from_file_location("_lictcm_isolated_tcm", tcm_py)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {tcm_py}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _TCM_MOD_CACHE[key] = mod
    return mod


_EB_PARAM_RE = re.compile(r"^entropy_bottleneck\._?(matrix|matrices\.|bias|biases\.|factor|factors\.)(\d+)$")


def _remap_tcm_eb_keys(state_dict: dict[str, torch.Tensor], net: nn.Module) -> dict[str, torch.Tensor]:
    """Bridges all 3 CompressAI EntropyBottleneck parameter naming generations:
      - CompressAI <= 1.2.0 : `_matrix0`, `_bias0`, `_factor0`
      - CompressAI ~ 1.2.4  : `_matrices.0`, `_biases.0`, `_factors.0`
      - CompressAI >= 1.2.6 : `matrices.0`, `biases.0`, `factors.0`
    """
    eb_keys = set(net.entropy_bottleneck.state_dict().keys())  # type: ignore[attr-defined]
    if "matrices.0" in eb_keys:
        tgt = {"m": "matrices.", "b": "biases.", "f": "factors."}
    elif "_matrices.0" in eb_keys:
        tgt = {"m": "_matrices.", "b": "_biases.", "f": "_factors."}
    else:
        tgt = {"m": "_matrix", "b": "_bias", "f": "_factor"}

    out: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        m = _EB_PARAM_RE.match(k)
        if m:
            kind_raw, idx = m.group(1), m.group(2)
            fam = kind_raw[0]  # 'm', 'b', or 'f'
            k = f"entropy_bottleneck.{tgt[fam]}{idx}"
        out[k] = v
    return out


def load_lictcm_checkpoint(tcm_root: Path, checkpoint_path: Path, device: torch.device) -> tuple[nn.Module, int, int]:
    """Instantiates `TCM(N, M)`, resizes CDF buffers, loads weights (`strict=True`), and calls `update()`."""
    tcm_mod = _load_tcm_module(tcm_root)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    raw_sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    state_dict = {(k[7:] if k.startswith("module.") else k): v for k, v in raw_sd.items()}

    # Auto-detect N (`g_a.0.conv1.weight` out_channels == 2*N) and M (`g_a.9.weight` out_channels == M)
    n_ch = int(state_dict["g_a.0.conv1.weight"].shape[0]) // 2
    m_ch = int(state_dict["g_a.9.weight"].shape[0])

    net = tcm_mod.TCM(
        config=[2, 2, 2, 2, 2, 2],
        head_dim=[8, 16, 32, 32, 16, 8],
        drop_path_rate=0.0,
        N=n_ch,
        M=m_ch,
    )
    state_dict = _remap_tcm_eb_keys(state_dict, net)
    for submod, prefix, bufs in (
        (net.gaussian_conditional, "gaussian_conditional", ["_quantized_cdf", "_offset", "_cdf_length", "scale_table"]),
        (net.entropy_bottleneck, "entropy_bottleneck", ["_quantized_cdf", "_offset", "_cdf_length"]),
    ):
        present = [b for b in bufs if f"{prefix}.{b}" in state_dict]
        if present:
            tcm_mod.update_registered_buffers(submod, prefix, present, state_dict, policy="resize")

    # Directly load via `nn.Module.load_state_dict` so TCM's partial `load_state_dict` override doesn't re-run `resize_if_empty`
    nn.Module.load_state_dict(net, state_dict, strict=True)
    net = net.to(device).eval()
    net.update(force=False)
    return net, n_ch, m_ch


def decompress_tcm(net: Any, strings: list[list[bytes]], shape: tuple[int, int]) -> torch.Tensor:
    """Device-safe replica of `TCM.decompress()` fixing upstream CPU `torch.Tensor(rv)` crash on CUDA."""
    from compressai.ans import RansDecoder

    dev = next(net.parameters()).device
    z_hat = net.entropy_bottleneck.decompress(strings[1], shape).to(dev)
    latent_scales = net.h_scale_s(z_hat)
    latent_means = net.h_mean_s(z_hat)

    y_shape = (int(z_hat.shape[2]) * 4, int(z_hat.shape[3]) * 4)
    y_string = strings[0][0]

    cdf = net.gaussian_conditional.quantized_cdf.tolist()
    cdf_lengths = net.gaussian_conditional.cdf_length.reshape(-1).int().tolist()
    offsets = net.gaussian_conditional.offset.reshape(-1).int().tolist()

    decoder = RansDecoder()
    decoder.set_stream(y_string)

    y_hat_slices: list[torch.Tensor] = []
    for slice_index in range(net.num_slices):
        support_slices = (
            y_hat_slices if net.max_support_slices < 0 else y_hat_slices[: net.max_support_slices]
        )
        mean_support = torch.cat([latent_means] + support_slices, dim=1)
        mean_support = net.atten_mean[slice_index](mean_support)
        mu = net.cc_mean_transforms[slice_index](mean_support)[:, :, : y_shape[0], : y_shape[1]]

        scale_support = torch.cat([latent_scales] + support_slices, dim=1)
        scale_support = net.atten_scale[slice_index](scale_support)
        scale = net.cc_scale_transforms[slice_index](scale_support)[:, :, : y_shape[0], : y_shape[1]]

        index = net.gaussian_conditional.build_indexes(scale)
        rv = decoder.decode_stream(index.reshape(-1).tolist(), cdf, cdf_lengths, offsets)
        rv_t = torch.tensor(rv, dtype=mu.dtype, device=mu.device).reshape(1, -1, y_shape[0], y_shape[1])
        y_hat_slice = net.gaussian_conditional.dequantize(rv_t, mu)

        lrp_support = torch.cat([mean_support, y_hat_slice], dim=1)
        lrp = 0.5 * torch.tanh(net.lrp_transforms[slice_index](lrp_support))
        y_hat_slice = y_hat_slice + lrp
        y_hat_slices.append(y_hat_slice)

    y_hat = torch.cat(y_hat_slices, dim=1)
    return net.g_s(y_hat).clamp_(0.0, 1.0)


def pack_tcm_bitstream(orig_h: int, orig_w: int, shape: tuple[int, int], strings: list[list[bytes]]) -> bytes:
    y_bytes = bytes(strings[0][0])
    z_bytes = bytes(strings[1][0])
    header = _HEADER_STRUCT.pack(int(orig_h), int(orig_w), int(shape[0]), int(shape[1]), len(y_bytes), len(z_bytes))
    return header + y_bytes + z_bytes


def unpack_tcm_bitstream(raw: bytes) -> tuple[int, int, list[list[bytes]], tuple[int, int]]:
    orig_h, orig_w, z_h, z_w, len_y, len_z = _HEADER_STRUCT.unpack_from(raw, 0)
    off = _HEADER_STRUCT.size
    y_bytes = raw[off : off + len_y]
    z_bytes = raw[off + len_y : off + len_y + len_z]
    if len(y_bytes) != len_y or len(z_bytes) != len_z:
        raise ValueError("Truncated LIC-TCM bitstream.")
    return orig_h, orig_w, [[y_bytes], [z_bytes]], (z_h, z_w)


def encode_lictcm_batch(
    tiles: np.ndarray,
    tcm_root: Path,
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[list[int], np.ndarray]:
    """In-process real rANS compress -> bitstream bytes -> decompress batch helper."""
    net, _, _ = load_lictcm_checkpoint(tcm_root, checkpoint_path, device)
    byte_list: list[int] = []
    rec_stack = np.empty_like(tiles)
    verified_first = False

    with torch.no_grad():
        for i, ref_u8 in enumerate(tiles):
            h, w = ref_u8.shape[:2]
            x = _rgb_to_tensor(ref_u8, device)
            pad_h = (128 - h % 128) % 128
            pad_w = (128 - w % 128) % 128
            x_pad = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h or pad_w) else x

            enc_out = net.compress(x_pad)
            raw_bytes = pack_tcm_bitstream(h, w, tuple(enc_out["shape"]), enc_out["strings"])
            byte_list.append(len(raw_bytes))

            oh, ow, strings, shape = unpack_tcm_bitstream(raw_bytes)
            x_hat = decompress_tcm(net, strings, shape)
            rec_u8 = _tensor_to_rgb_u8(x_hat[:, :, :oh, :ow])

            if not verified_first:
                fwd_u8 = _tensor_to_rgb_u8(net(x_pad)["x_hat"].clamp(0.0, 1.0)[:, :, :h, :w])
                psnr_dec = _quick_psnr(ref_u8, rec_u8)
                psnr_fwd = _quick_psnr(ref_u8, fwd_u8)
                if psnr_dec < 15.0 or abs(psnr_dec - psnr_fwd) > 0.75:
                    raise RuntimeError(
                        f"LIC-TCM rANS roundtrip mismatch on tile {i}: psnr_dec={psnr_dec:.2f} dB vs psnr_fwd={psnr_fwd:.2f} dB"
                    )
                verified_first = True

            rec_stack[i] = rec_u8

    del net
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return byte_list, rec_stack


def run_batch(
    tcm_root: Path,
    checkpoint_path: Path,
    tiles_dir: Path,
    work_dir: Path,
    quality: int,
    limit: int | None = None,
    resume: bool = True,
    require_cuda: bool = False,
) -> None:
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested (--require-cuda), but no GPU is active.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    tiles_dir = tiles_dir.resolve()
    work_dir = work_dir.resolve()
    bit_dir = work_dir / "bit"
    dec_dir = work_dir / "dec"
    bit_dir.mkdir(parents=True, exist_ok=True)
    dec_dir.mkdir(parents=True, exist_ok=True)
    timings_path = work_dir / "timings.json"
    meta_path = work_dir / "lictcm_meta.json"

    png_files = sorted(tiles_dir.glob("*.png"))
    if limit is not None:
        png_files = png_files[:limit]
    if not png_files:
        raise FileNotFoundError(f"No PNG tiles found in {tiles_dir}")

    timings: dict[str, dict[str, float]] = {}
    if resume and timings_path.exists():
        timings = json.loads(timings_path.read_text(encoding="utf-8"))

    net, n_ch, m_ch = load_lictcm_checkpoint(tcm_root, checkpoint_path.resolve(), device)
    print(
        f"[LIC-TCM] q={quality} | N={n_ch}, M={m_ch} | device={device} | tiles={len(png_files)} | ckpt={checkpoint_path.name}",
        flush=True,
    )
    meta_path.write_text(
        json.dumps(
            {
                "quality": quality,
                "N": n_ch,
                "M": m_ch,
                "checkpoint": checkpoint_path.name,
                "device": str(device),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    total = len(png_files)
    processed = 0
    skipped = 0
    verified_first = False

    with torch.no_grad():
        for idx, png_path in enumerate(png_files, start=1):
            tid = png_path.stem
            bit_path = bit_dir / f"{tid}.bits"
            dec_png = dec_dir / f"{tid}.png"

            if resume and bit_path.exists() and dec_png.exists() and tid in timings:
                skipped += 1
                continue

            with Image.open(png_path) as im:
                ref_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
            h, w = ref_u8.shape[:2]
            x = _rgb_to_tensor(ref_u8, device)
            pad_h = (128 - h % 128) % 128
            pad_w = (128 - w % 128) % 128
            x_pad = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h or pad_w) else x

            if not verified_first and device.type == "cuda":
                _ = net.compress(x_pad)
                torch.cuda.synchronize()

            t0 = time.perf_counter()
            enc_out = net.compress(x_pad)
            if device.type == "cuda":
                torch.cuda.synchronize()
            enc_s = time.perf_counter() - t0

            raw_bytes = pack_tcm_bitstream(h, w, tuple(enc_out["shape"]), enc_out["strings"])
            bit_path.write_bytes(raw_bytes)

            oh, ow, strings, shape = unpack_tcm_bitstream(bit_path.read_bytes())
            t1 = time.perf_counter()
            x_hat = decompress_tcm(net, strings, shape)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dec_s = time.perf_counter() - t1

            rec_u8 = _tensor_to_rgb_u8(x_hat[:, :, :oh, :ow])

            if not verified_first:
                fwd_u8 = _tensor_to_rgb_u8(net(x_pad)["x_hat"].clamp(0.0, 1.0)[:, :, :h, :w])
                psnr_dec = _quick_psnr(ref_u8, rec_u8)
                psnr_fwd = _quick_psnr(ref_u8, fwd_u8)
                if psnr_dec < 15.0 or abs(psnr_dec - psnr_fwd) > 0.75:
                    raise RuntimeError(
                        f"LIC-TCM rANS verification failed on {tid}: psnr_dec={psnr_dec:.2f} dB vs psnr_fwd={psnr_fwd:.2f} dB"
                    )
                print(
                    f"[LIC-TCM Check] rANS bitstream verified on {tid}: psnr_dec={psnr_dec:.2f} dB (fwd={psnr_fwd:.2f} dB)",
                    flush=True,
                )
                verified_first = True

            Image.fromarray(rec_u8).save(dec_png, format="PNG", compress_level=1)

            num_bytes = int(bit_path.stat().st_size)
            bpp_actual = (num_bytes * 8.0) / float(h * w)
            timings[tid] = {
                "num_bytes": num_bytes,
                "enc_s": float(enc_s),
                "dec_s": float(dec_s),
            }
            processed += 1

            if processed == 1 or processed % 50 == 0 or idx == total:
                timings_path.write_text(json.dumps(timings, indent=2), encoding="utf-8")
                print(
                    f"  [{idx:>3}/{total}] {tid[:36]:<36} bpp={bpp_actual:.3f} enc={enc_s:.3f}s dec={dec_s:.3f}s",
                    flush=True,
                )

    timings_path.write_text(json.dumps(timings, indent=2), encoding="utf-8")
    print(f"[LIC-TCM] Done q={quality}: processed={processed}, skipped={skipped}, total_recorded={len(timings)}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="In-process GPU/CPU batch runner for LIC-TCM (CVPR 2023).")
    p.add_argument("--tcm-root", type=Path, required=True, help="Path to cloned jmliu206/LIC_TCM repo")
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to LIC-TCM .pth.tar checkpoint")
    p.add_argument("--tiles-dir", type=Path, required=True, help="Directory with RGB PNG tiles")
    p.add_argument("--work-dir", type=Path, required=True, help="Output work directory (bit/, dec/, timings.json)")
    p.add_argument("--quality", type=int, default=1, help="Quality index label (1..6)")
    p.add_argument("--limit", type=int, default=None, help="Optional tile count limit for smoke tests")
    p.add_argument("--no-resume", action="store_true", help="Re-encode even if outputs exist")
    p.add_argument("--require-cuda", action="store_true", help="Fail if CUDA GPU is unavailable")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_batch(
        tcm_root=args.tcm_root,
        checkpoint_path=args.checkpoint,
        tiles_dir=args.tiles_dir,
        work_dir=args.work_dir,
        quality=args.quality,
        limit=args.limit,
        resume=not args.no_resume,
        require_cuda=args.require_cuda,
    )
