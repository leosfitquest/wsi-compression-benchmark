"""
run_jpegai_bop_batch.py
-----------------------
Python-3.8-compatible in-process batch runner for JPEG AI Verification Model
(ISO/IEC 6048-1 Tag `IS`, Base Operating Point: cfg/tools_on.json + cfg/profiles/base.json).

Runs inside the isolated `micromamba` Python 3.8 + PyTorch 1.10.2 (cu113) env
on a CUDA sm_75 (T4) GPU, keeping encoder/decoder models resident in VRAM across
all tiles of a target bitrate without reload overhead.

Implements all Tag `IS` safety guards:
  1. Sets CUDA_VISIBLE_DEVICES=0 before importing VM modules (prevents silent 1-thread CPU fallback).
  2. Resets ExtendAction `cfg.default = []` before every `reco_enc.process(...)` call.
  3. Uses strict `<work_dir>/bit/<tile_id>.bits`, `<work_dir>/dec/<tile_id>.png`,
     and `<work_dir>/log/{enc,dec}` directory layout expected by VM profiler hooks.
  4. Passes `-model.bitrate_matcher.rewrite_beta_list_file 0` with `--set_target_bpp`.
  5. Logs source/coded chroma subsampling `(s_ver, s_hor)` and `(c_ver, c_hor)` + CUDA device assertion.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional


def _reset_cfg_defaults(proc_obj: object, inst_attr: str) -> None:
    inst = getattr(proc_obj, inst_attr, None)
    parser = getattr(inst, "base_parser", None) if inst is not None else None
    actions = getattr(parser, "_actions", None) if parser is not None else None
    if not actions:
        return
    for act in actions:
        if getattr(act, "dest", None) == "cfg":
            act.default = []


def _load_tile_paths(tiles_dir: Path, limit: Optional[int]) -> List[Path]:
    pngs = sorted(tiles_dir.glob("*.png"))
    if limit is not None:
        pngs = pngs[:limit]
    if not pngs:
        raise FileNotFoundError("No PNG files found in {}".format(tiles_dir))
    return pngs


def run_rate_batch(
    vm_root: Path,
    tiles_dir: Path,
    work_dir: Path,
    target_bpp: float,
    limit: Optional[int] = None,
    resume: bool = True,
    require_cuda: bool = True,
) -> None:
    # Resolve all paths BEFORE os.chdir(vm_root)
    vm_root = vm_root.resolve()
    tiles_dir = tiles_dir.resolve()
    work_dir = work_dir.resolve()

    bit_dir = work_dir / "bit"
    dec_dir = work_dir / "dec"
    log_enc_dir = work_dir / "log" / "enc"
    log_dec_dir = work_dir / "log" / "dec"
    for d in (bit_dir, dec_dir, log_enc_dir, log_dec_dir):
        d.mkdir(parents=True, exist_ok=True)

    timings_path = work_dir / "timings.json"
    meta_path = work_dir / "run_meta.json"
    timings: Dict[str, Dict[str, float]] = {}
    if resume and timings_path.exists():
        timings = json.loads(timings_path.read_text(encoding="utf-8"))

    tile_paths = _load_tile_paths(tiles_dir, limit)
    bpp_int = int(round(target_bpp * 100))

    # Guard 1: Must be set BEFORE importing VM modules so setup_device_param enables CUDA
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.chdir(str(vm_root))
    if str(vm_root) not in sys.path:
        sys.path.insert(0, str(vm_root))

    import torch
    from src.reco.coders.encoder import RecoEncoderProcess
    from src.reco.coders.decoder import RecoDecoderProcess

    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in the JPEG AI VM environment!")

    reco_enc = RecoEncoderProcess(None)
    reco_dec = RecoDecoderProcess(None)

    total = len(tile_paths)
    skipped = 0
    processed = 0
    meta_logged = False

    print(
        "[JPEG AI VM BOP] target_bpp={:.2f} (int={}) | tiles={} | work_dir={}".format(
            target_bpp, bpp_int, total, work_dir
        ),
        flush=True,
    )

    for idx, in_png in enumerate(tile_paths, start=1):
        tid = in_png.stem
        bit_path = bit_dir / "{}.bits".format(tid)
        dec_png = dec_dir / "{}.png".format(tid)

        if resume and tid in timings and bit_path.exists() and dec_png.exists() and bit_path.stat().st_size > 0:
            skipped += 1
            continue

        # Guard 2: Prevent ExtendAction from accumulating cfg/BRM/regen_list.json in default=[]
        _reset_cfg_defaults(reco_enc, "enc_inst")
        _reset_cfg_defaults(reco_dec, "dec_inst")

        enc_args = [
            str(in_png),
            str(bit_path),
            "--set_target_bpp", str(bpp_int),
            "--cfg", "cfg/tools_on.json", "cfg/profiles/base.json",
            "-model.bitrate_matcher.rewrite_beta_list_file", "0",
        ]
        dec_args = [
            str(bit_path),
            str(dec_png),
            "--device", "gpu" if require_cuda else "cpu",
        ]

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        reco_enc.process(enc_args)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        enc_s = time.perf_counter() - t0

        if not meta_logged:
            enc_dev = str(getattr(reco_enc.ce, "device", "unknown"))
            if require_cuda and not enc_dev.startswith("cuda"):
                raise RuntimeError("Unexpected CPU fallback in RecoEncoderProcess: device={}".format(enc_dev))
            s_sub = (int(getattr(reco_enc.ce, "s_ver", -1)), int(getattr(reco_enc.ce, "s_hor", -1)))
            c_sub = (int(getattr(reco_enc.ce, "c_ver", -1)), int(getattr(reco_enc.ce, "c_hor", -1)))
            meta = {
                "target_bpp": float(target_bpp),
                "target_bpp_int": bpp_int,
                "device": enc_dev,
                "source_chroma_subsampling": list(s_sub),
                "coded_chroma_subsampling": list(c_sub),
                "cfg": ["cfg/tools_on.json", "cfg/profiles/base.json"],
            }
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(
                "[VM Check] device={} | s_sub={} | c_sub={} (1,1 = 4:4:4)".format(enc_dev, s_sub, c_sub),
                flush=True,
            )
            meta_logged = True

        t1 = time.perf_counter()
        reco_dec.process(dec_args)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dec_s = time.perf_counter() - t1

        if not bit_path.exists() or not dec_png.exists():
            raise RuntimeError("Missing output for tile {}: bit={}, dec={}".format(tid, bit_path.exists(), dec_png.exists()))

        num_bytes = int(bit_path.stat().st_size)
        bpp_actual = (num_bytes * 8.0) / (256.0 * 256.0)
        timings[tid] = {
            "num_bytes": num_bytes,
            "enc_s": float(enc_s),
            "dec_s": float(dec_s),
        }
        processed += 1

        if processed == 1 or processed % 20 == 0 or idx == total:
            timings_path.write_text(json.dumps(timings, indent=2), encoding="utf-8")
            print(
                "  [{:>3}/{}] {:<36} bpp={:.3f} enc={:.2f}s dec={:.2f}s".format(
                    idx, total, tid[:36], bpp_actual, enc_s, dec_s
                ),
                flush=True,
            )

    timings_path.write_text(json.dumps(timings, indent=2), encoding="utf-8")
    print(
        "[JPEG AI VM BOP] Done target_bpp={:.2f}: processed={}, skipped={}, total_recorded={}".format(
            target_bpp, processed, skipped, len(timings)
        ),
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="In-process batch runner for JPEG AI VM Tag IS (BOP).")
    p.add_argument("--vm-root", type=Path, required=True, help="Path to cloned jpeg-ai-reference-software (Tag IS)")
    p.add_argument("--tiles-dir", type=Path, required=True, help="Directory with 256x256 lossless PNG tiles")
    p.add_argument("--work-dir", type=Path, required=True, help="Rate working dir (creates bit/, dec/, log/)")
    p.add_argument("--target-bpp", type=float, required=True, help="Target bitrate in bpp, e.g. 0.12, 0.25, 0.35, 0.50, 0.75, 1.00")
    p.add_argument("--limit", type=int, default=None, help="Optional tile limit for smoke test")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--allow-cpu", action="store_true", help="Disable strict CUDA assertion (debug only)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_rate_batch(
        vm_root=args.vm_root,
        tiles_dir=args.tiles_dir,
        work_dir=args.work_dir,
        target_bpp=args.target_bpp,
        limit=args.limit,
        resume=not args.no_resume,
        require_cuda=not args.allow_cpu,
    )
