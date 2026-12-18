"""
run_mlicpp_batch.py
-------------------
Lean in-process GPU batch runner for MLIC++ (`JiangWeibeta/MLIC`, `MLIC++/`).

Outputs the exact directory contract expected by `score_external_codec.py`:
  <work_dir>/bit/<tile_id>.bits
  <work_dir>/dec/<tile_id>.png
  <work_dir>/timings.json
  <work_dir>/mlicpp_meta.json

Handles modern Colab compatibility cleanly without dependency hacks:
  1. `timm.models.layers.to_2tuple` fallback (unused import in MLIC++ `attention.py`).
  2. `CompressAI >= 1.2.4` `CompressionModel(N)` constructor & dynamic CDF buffer resize.
  3. `PyTorch >= 2.6` `torch.load(..., weights_only=False)`.
  4. Auto-detection of 2023-09 (`SynthesisTransformOld` / `LatentResidualPredictionOld`)
     vs. 2024-04 (`SynthesisTransform` / `LatentResidualPrediction`) checkpoint weights.
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# Official `JiangWeibeta/MLIC` (MLIC++) 6-point MSE checkpoints (Google Drive IDs; q5 has 2023-09 + 2024-04 mirror)
DEFAULT_MLICPP_QS: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
MLIC_MSE_LAMBDAS: dict[int, float] = {
    1: 0.0018,
    2: 0.0035,
    3: 0.0067,
    4: 0.0130,
    5: 0.0250,
    6: 0.0483,
}
MLIC_MSE_GDRIVE_IDS: dict[int, tuple[str, ...]] = {
    1: ("1rRdM5X5ueWvW5-ZN3gwPoXGECvgIcz-2",),
    2: ("1SlIsurg4JocEBAWrnp1jiEe1EnFgw5AP",),
    3: ("1CKpyUXwifJZ9gb0l_Di6R-TMH9f4UmAU",),
    4: ("1Qp4YBea3GkLSGDyYgo7OeaWZa5_rX8kJ",),
    5: ("1krGCTYat0Qkcp0QPaNC5sP3ofrq-eQsv", "1FWPezuHLTQhDmEhShViI3XOSXA5u_Bya"),
    6: ("1mIDwO_2Q1sNVriCFiLS1oxgfbVUaHihl",),
}

_EB_PARAM_RE = re.compile(r"^entropy_bottleneck\._?(matrix|matrices\.|bias|biases\.|factor|factors\.)(\d+)$")


def _ensure_timm_shim() -> None:
    try:
        from timm.models.layers import to_2tuple  # noqa: F401
    except ImportError:
        timm_mod = sys.modules.setdefault("timm", types.ModuleType("timm"))
        models_mod = sys.modules.setdefault("timm.models", types.ModuleType("timm.models"))
        layers_mod = sys.modules.setdefault("timm.models.layers", types.ModuleType("timm.models.layers"))
        layers_mod.to_2tuple = lambda x: x if isinstance(x, tuple) else (x, x)
        timm_mod.models = models_mod
        models_mod.layers = layers_mod


def _ensure_compressai_compat() -> None:
    import compressai.models as cai_models
    import compressai.ops as cai_ops
    from compressai.entropy_models import EntropyBottleneck
    from compressai.models import CompressionModel

    if not hasattr(cai_ops, "ste_round"):
        cai_ops.ste_round = lambda x: torch.round(x) - x.detach() + x

    params = list(inspect.signature(CompressionModel.__init__).parameters.keys())
    if len(params) <= 1:
        class _CompatCompressionModel(CompressionModel):
            def __init__(self, entropy_bottleneck_channels: int | None = None, **kwargs):
                super().__init__()
                if entropy_bottleneck_channels is not None:
                    self.entropy_bottleneck = EntropyBottleneck(entropy_bottleneck_channels)

        cai_models.CompressionModel = _CompatCompressionModel


def _remap_eb_keys(state_dict: dict[str, torch.Tensor], net: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Bridges all 3 CompressAI EntropyBottleneck parameter naming generations (`_matrix0`, `_matrices.0`, `matrices.0`)."""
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
            k = f"entropy_bottleneck.{tgt[kind_raw[0]]}{idx}"
        out[k] = v
    return out


def _rgb_to_tensor(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32).div_(255.0)


def _tensor_to_rgb_u8(x: torch.Tensor) -> np.ndarray:
    return x.squeeze(0).clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()


def _quick_psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 100.0 if mse <= 1e-12 else float(min(100.0, 10.0 * np.log10((255.0 ** 2) / mse)))


def run_batch(
    mlic_root: Path,
    checkpoint_path: Path,
    tiles_dir: Path,
    work_dir: Path,
    quality: int,
    limit: int | None = None,
    resume: bool = True,
    require_cuda: bool = True,
) -> None:
    mlic_root = mlic_root.resolve()
    code_dir = (mlic_root / "MLIC++") if (mlic_root / "MLIC++").is_dir() else mlic_root
    if not (code_dir / "models" / "mlicpp.py").exists():
        raise FileNotFoundError(f"MLIC++ source not found under {code_dir}")

    checkpoint_path = checkpoint_path.resolve()
    if not checkpoint_path.exists() or checkpoint_path.stat().st_size < 1024 * 1024:
        raise FileNotFoundError(f"Missing or incomplete checkpoint: {checkpoint_path}")

    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for MLIC++ compress/decompress (synchronize calls), but no GPU is active.")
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
    meta_path = work_dir / "mlicpp_meta.json"

    png_files = sorted(tiles_dir.glob("*.png"))
    if limit is not None:
        png_files = png_files[:limit]
    if not png_files:
        raise FileNotFoundError(f"No PNG tiles found in {tiles_dir}")

    timings: dict[str, dict[str, float]] = {}
    if resume and timings_path.exists():
        timings = json.loads(timings_path.read_text(encoding="utf-8"))

    _ensure_timm_shim()
    _ensure_compressai_compat()
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))

    from config.config import model_config
    import models.mlicpp as mlicpp_mod
    from utils.func import update_registered_buffers
    from utils.utils import read_body, read_uints, write_body, write_uints

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    raw_sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    state_dict = {(k[7:] if k.startswith("module.") else k): v for k, v in raw_sd.items()}

    is_old_arch = "lrp_anchor.0.lrp_transform.6.weight" in state_dict
    if is_old_arch:
        mlicpp_mod.SynthesisTransform = mlicpp_mod.SynthesisTransformOld
        mlicpp_mod.LatentResidualPrediction = mlicpp_mod.LatentResidualPredictionOld
    else:
        from modules.transform.quantization import LatentResidualPrediction
        from modules.transform.synthesis import SynthesisTransform
        mlicpp_mod.SynthesisTransform = SynthesisTransform
        mlicpp_mod.LatentResidualPrediction = LatentResidualPrediction

    cfg = model_config()
    net = mlicpp_mod.MLICPlusPlus(config=cfg)
    state_dict = _remap_eb_keys(state_dict, net)
    for mod, prefix, bufs in (
        (net.gaussian_conditional, "gaussian_conditional", ["_quantized_cdf", "_offset", "_cdf_length", "scale_table"]),
        (net.entropy_bottleneck, "entropy_bottleneck", ["_quantized_cdf", "_offset", "_cdf_length"]),
    ):
        present = [b for b in bufs if f"{prefix}.{b}" in state_dict]
        if present:
            update_registered_buffers(mod, prefix, present, state_dict, policy="resize")

    net.load_state_dict(state_dict)
    net = net.to(device).eval()
    net.update(force=False)
    del ckpt, raw_sd, state_dict

    arch_tag = "2023-09 (Old LRP/Synthesis)" if is_old_arch else "2024-04 (New LRP/Synthesis)"
    print(
        f"[MLIC++] q={quality} | arch={arch_tag} | device={device} | tiles={len(png_files)} | ckpt={checkpoint_path.name}",
        flush=True,
    )
    meta_path.write_text(
        json.dumps(
            {
                "quality": quality,
                "checkpoint": checkpoint_path.name,
                "arch": arch_tag,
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
            pad_h = (64 - h % 64) % 64
            pad_w = (64 - w % 64) % 64
            x_pad = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h or pad_w) else x

            if not verified_first:
                # Warmup GPU kernels before timing Tile 1
                _ = net.compress(x_pad)
                torch.cuda.synchronize()

            t0 = time.perf_counter()
            enc_out = net.compress(x_pad)
            torch.cuda.synchronize()
            enc_s = time.perf_counter() - t0

            with bit_path.open("wb") as f:
                write_uints(f, (h, w))
                write_body(f, enc_out["shape"], enc_out["strings"])

            with bit_path.open("rb") as f:
                orig_h, orig_w = read_uints(f, 2)
                strings, shape = read_body(f)

            t1 = time.perf_counter()
            dec_out = net.decompress(strings, shape)
            torch.cuda.synchronize()
            dec_s = time.perf_counter() - t1

            rec_u8 = _tensor_to_rgb_u8(dec_out["x_hat"][:, :, :orig_h, :orig_w])

            if not verified_first:
                fwd_u8 = _tensor_to_rgb_u8(net(x_pad)["x_hat"][:, :, :h, :w])
                psnr_dec = _quick_psnr(ref_u8, rec_u8)
                psnr_fwd = _quick_psnr(ref_u8, fwd_u8)
                if psnr_dec < 15.0 or abs(psnr_dec - psnr_fwd) > 1.0:
                    raise RuntimeError(
                        f"MLIC++ rANS verification failed on {tid}: psnr_dec={psnr_dec:.2f} dB vs psnr_fwd={psnr_fwd:.2f} dB"
                    )
                print(
                    f"[MLIC++ Check] rANS bitstream verified on {tid}: psnr_dec={psnr_dec:.2f} dB (fwd={psnr_fwd:.2f} dB)",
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
    print(f"[MLIC++] Done q={quality}: processed={processed}, skipped={skipped}, total_recorded={len(timings)}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="In-process GPU batch runner for MLIC++.")
    p.add_argument("--mlic-root", type=Path, required=True, help="Path to cloned JiangWeibeta/MLIC repo")
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to MLIC++ .pth.tar checkpoint")
    p.add_argument("--tiles-dir", type=Path, required=True, help="Directory with 256x256 RGB PNG tiles")
    p.add_argument("--work-dir", type=Path, required=True, help="Output work directory (bit/, dec/, timings.json)")
    p.add_argument("--quality", type=int, default=1, help="Quality index label (1..6)")
    p.add_argument("--limit", type=int, default=None, help="Optional tile limit for smoke testing")
    p.add_argument("--no-resume", action="store_true", help="Re-encode even if outputs exist")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_batch(
        mlic_root=args.mlic_root,
        checkpoint_path=args.checkpoint,
        tiles_dir=args.tiles_dir,
        work_dir=args.work_dir,
        quality=args.quality,
        limit=args.limit,
        resume=not args.no_resume,
    )
