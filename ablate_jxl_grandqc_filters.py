"""
ablate_jxl_grandqc_filters.py
-----------------------------
Targeted 2x2 ablation on the 24 `S1_Clean_Normal` tiles (`512x512 @ 1.5 MPP`)
from `grandqc_mpp15_v2` at iso-bitrates (`0.25` and `0.50 bpp`) to isolate why
JPEG XL (`libjxl` VarDCT) triggers high False-Positive Out-of-Focus (Class 6)
rates in GrandQC despite >30 dB RGB-PSNR and >0.95 MS-SSIM.

Compares 5 configurations at independently bisected iso-bitrates (`effort=7`):
  0. `imagecodecs (Ref)`      : existing `imagecodecs.jpegxl_encode` Python path
                                (1:1 parity baseline).
  1. `cjxl Default`           : `cjxl -e 7` (`--epf=-1` auto, `--gaborish` auto)
                                via lossless raw 8-bit RGB PPM (`P6`, zero ICC/gamma metadata).
  2. `cjxl No-EPF`            : `cjxl -e 7 --epf=0` (disables decoder Edge-Preserving Filter).
  3. `cjxl No-Gaborish`       : `cjxl -e 7 --gaborish=0` (disables Gaborish smoothing).
  4. `cjxl Raw VarDCT`        : `cjxl -e 7 --epf=0 --gaborish=0` (both filters off;
                                isolates pure XYB + VarDCT adaptive quantization).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import os
import platform
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image

from benchmark_conventional import Codec, CodecUnavailableError, Encoded, JpegXL, log_backend_versions, match_target_bpp
from grandqc_unet import GrandQCPredictor
from metrics import bits_per_pixel, ms_ssim_rgb, psnr_rgb

LIBJXL_V0112_LINUX_URL = "https://github.com/libjxl/libjxl/releases/download/v0.11.2/jxl-linux-x86_64-static.zip"
LIBJXL_V0112_WIN64_URL = "https://github.com/libjxl/libjxl/releases/download/v0.11.2/jxl-x64-windows-static.zip"

ABLATION_MODES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("cjxl Default", ()),
    ("cjxl No-EPF (--epf=0)", ("--epf=0",)),
    ("cjxl No-Gaborish (--gaborish=0)", ("--gaborish=0",)),
    ("cjxl Raw VarDCT (--epf=0 --gaborish=0)", ("--epf=0", "--gaborish=0")),
)


def ensure_jxl_cli_binaries(bin_dir: Path, is_windows: bool = (os.name == "nt")) -> tuple[Path, Path]:
    """Finds or downloads official static `cjxl` & `djxl` (`libjxl v0.11.2`)."""
    exe_ext = ".exe" if is_windows else ""
    cjxl_local = bin_dir / f"cjxl{exe_ext}"
    djxl_local = bin_dir / f"djxl{exe_ext}"
    if cjxl_local.exists() and djxl_local.exists():
        return cjxl_local, djxl_local

    if is_windows == (os.name == "nt"):
        sys_c = shutil.which("cjxl")
        sys_d = shutil.which("djxl")
        if sys_c and sys_d:
            return Path(sys_c), Path(sys_d)

    bin_dir.mkdir(parents=True, exist_ok=True)
    url = LIBJXL_V0112_WIN64_URL if is_windows else LIBJXL_V0112_LINUX_URL
    zip_dst = bin_dir / "jxl_static.zip"
    print(f"[JXL Ablation] Downloading official static libjxl v0.11.2 binaries -> {bin_dir} ...", flush=True)
    urllib.request.urlretrieve(url, zip_dst)

    with zipfile.ZipFile(zip_dst, "r") as zf:
        for member in zf.namelist():
            base = PurePosixPath(member).name
            if base == f"cjxl{exe_ext}":
                cjxl_local.write_bytes(zf.read(member))
            elif base == f"djxl{exe_ext}":
                djxl_local.write_bytes(zf.read(member))
            elif member.endswith((".tar.gz", ".tgz", ".tar")):
                with tarfile.open(fileobj=io.BytesIO(zf.read(member)), mode="r:*") as tf:
                    for ti in tf.getmembers():
                        if not ti.isfile():
                            continue
                        tbase = PurePosixPath(ti.name).name
                        if tbase == f"cjxl{exe_ext}":
                            f_obj = tf.extractfile(ti)
                            if f_obj is not None:
                                cjxl_local.write_bytes(f_obj.read())
                        elif tbase == f"djxl{exe_ext}":
                            f_obj = tf.extractfile(ti)
                            if f_obj is not None:
                                djxl_local.write_bytes(f_obj.read())
    zip_dst.unlink(missing_ok=True)

    if not (cjxl_local.exists() and djxl_local.exists()):
        raise FileNotFoundError(f"Failed to extract cjxl/djxl from {url}")
    if not is_windows:
        os.chmod(cjxl_local, 0o755)
        os.chmod(djxl_local, 0o755)
    return cjxl_local, djxl_local


class CjxlFilterCodec(Codec):
    """Lossless raw 8-bit RGB PPM (`P6`) wrapper around `cjxl`/`djxl` without ICC/PNG-chunk side effects."""

    param_name = "distance"
    param_lo, param_hi = 0.05, 25.0
    integer_param = False
    rate_increases_with_param = False

    def __init__(self, label: str, cjxl_bin: Path, djxl_bin: Path, extra_flags: Sequence[str], effort: int = 7) -> None:
        self.name = label
        self.cjxl_bin = cjxl_bin
        self.djxl_bin = djxl_bin
        self.extra_flags = tuple(extra_flags)
        self.effort = int(effort)

    def available(self) -> bool:
        return self.cjxl_bin.exists() and self.djxl_bin.exists()

    def encode_decode(self, tile: np.ndarray, param: float) -> Encoded:
        if not self.available():
            raise CodecUnavailableError(f"Missing cjxl/djxl at {self.cjxl_bin}")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            src_ppm = tmp_p / "in.ppm"
            bit_jxl = tmp_p / "out.jxl"
            dec_ppm = tmp_p / "dec.ppm"

            # Binary P6 PPM stores raw 8-bit RGB bytes with zero ICC/gAMA/sRGB chunks
            Image.fromarray(tile, mode="RGB").save(src_ppm, format="PPM")

            cmd_enc = [
                str(self.cjxl_bin),
                str(src_ppm),
                str(bit_jxl),
                "-d",
                f"{float(param):.4f}",
                "-e",
                str(self.effort),
                "--num_threads=1",
                *self.extra_flags,
            ]
            t0 = time.perf_counter()
            r_enc = subprocess.run(cmd_enc, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            t1 = time.perf_counter()
            if r_enc.returncode != 0:
                raise RuntimeError(f"cjxl failed ({cmd_enc}): {r_enc.stderr.decode(errors='replace').strip()}")

            cmd_dec = [str(self.djxl_bin), str(bit_jxl), str(dec_ppm), "--num_threads=1"]
            r_dec = subprocess.run(cmd_dec, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            t2 = time.perf_counter()
            if r_dec.returncode != 0:
                raise RuntimeError(f"djxl failed ({cmd_dec}): {r_dec.stderr.decode(errors='replace').strip()}")

            with Image.open(dec_ppm) as im:
                decoded = np.asarray(im.convert("RGB"), dtype=np.uint8)
            return Encoded(
                int(bit_jxl.stat().st_size),
                decoded,
                f"cjxl (e{self.effort} {' '.join(self.extra_flags)}).strip()",
                t1 - t0,
                t2 - t1,
            )


def _ablation_worker(
    args_tuple: tuple[int, np.ndarray, str, Path | None, Path | None, tuple[str, ...], float, int]
) -> tuple[int, int, float, np.ndarray]:
    idx, tile, mode_kind, cjxl_bin, djxl_bin, extra_flags, target_bpp, effort = args_tuple
    if mode_kind == "imagecodecs":
        codec: Codec = JpegXL(effort=effort)
    else:
        assert cjxl_bin is not None and djxl_bin is not None
        codec = CjxlFilterCodec(mode_kind, cjxl_bin, djxl_bin, extra_flags, effort=effort)
    chosen_d, enc = match_target_bpp(codec, tile, target_bpp)
    return idx, enc.num_bytes, float(chosen_d), enc.decoded


def run_ablation(
    data_dir: Path,
    out_dir: Path,
    bin_dir: Path,
    targets: Sequence[float],
    grandqc_ckpt: Path | None = None,
    effort: int = 7,
    workers: int = 2,
    limit: int | None = None,
) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mf = pd.read_csv(data_dir / "manifest_grandqc_proto_v2.csv")
    imgs = np.load(data_dir / "grandqc_mpp15_v2_imgs_u8.npy")
    masks = np.load(data_dir / "grandqc_mpp15_v2_masks_u8.npy")

    s1_df = mf[mf["stratum"] == "S1_Clean_Normal"].copy()
    if limit is not None:
        s1_df = s1_df.iloc[:limit].copy()
    s1_idxs = s1_df["pack_idx"].astype(int).to_numpy()
    s1_imgs = imgs[s1_idxs]
    s1_gts = masks[s1_idxs]
    n_s1 = len(s1_imgs)

    cjxl_bin, djxl_bin = ensure_jxl_cli_binaries(bin_dir)
    log_backend_versions()
    ver_out = subprocess.run([str(cjxl_bin), "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(f"[JXL Ablation] Using {ver_out.stdout.decode(errors='replace').splitlines()[0]} | Device={device} | S1 tiles={n_s1}", flush=True)

    predictor = GrandQCPredictor(device, checkpoint_path=grandqc_ckpt, cache_dir=data_dir)
    ref_preds, ref_oof_p = predictor.predict_batch(s1_imgs, batch_size=16)

    ref_c1_mask = ref_preds == 1
    gt_c1_mask = s1_gts == 1
    ref_c1_tot = max(1, int(ref_c1_mask.sum()))
    gt_c1_tot = max(1, int(gt_c1_mask.sum()))
    print(
        f"[Uncompressed S1 Baseline] Ref Normal px={ref_c1_tot:,} ({100.0*ref_c1_tot/ref_preds.size:.1f}%) | "
        f"S1 FP-Blur (vs GT)={100.0*float(np.logical_and(gt_c1_mask, ref_preds==6).sum())/gt_c1_tot:.3f}% | "
        f"Mean OOF Prob={float(ref_oof_p[gt_c1_mask].mean()):.5f}\n",
        flush=True,
    )

    configs: list[tuple[str, str, tuple[str, ...]]] = []
    if JpegXL(effort=effort).available():
        configs.append(("imagecodecs/libjxl (Ref)", "imagecodecs", ()))
    for label, flags in ABLATION_MODES:
        configs.append((label, label, flags))

    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for tbpp in targets:
            for label, mode_kind, flags in configs:
                tasks = [
                    (i, s1_imgs[i], mode_kind, cjxl_bin, djxl_bin, flags, float(tbpp), effort)
                    for i in range(n_s1)
                ]
                rec_stack = np.empty_like(s1_imgs)
                byte_list = [0] * n_s1
                dist_list = [0.0] * n_s1
                for i, nb, d_val, dec in pool.map(_ablation_worker, tasks, chunksize=2):
                    byte_list[i] = nb
                    dist_list[i] = d_val
                    rec_stack[i] = dec

                dec_preds, dec_oof_p = predictor.predict_batch(rec_stack, batch_size=16)
                bpps = [bits_per_pixel(nb, s1_imgs.shape[1], s1_imgs.shape[2]) for nb in byte_list]
                psnrs = [psnr_rgb(s1_imgs[i], rec_stack[i]) for i in range(n_s1)]
                msssims = [ms_ssim_rgb(s1_imgs[i], rec_stack[i]) for i in range(n_s1)]

                fp_oof_ref = 100.0 * float(np.logical_and(ref_c1_mask, dec_preds == 6).sum()) / ref_c1_tot
                fp_c5_ref = 100.0 * float(np.logical_and(ref_c1_mask, dec_preds == 5).sum()) / ref_c1_tot
                fp_c2_ref = 100.0 * float(np.logical_and(ref_c1_mask, dec_preds == 2).sum()) / ref_c1_tot
                fp_any_ref = 100.0 * float(np.logical_and(ref_c1_mask, (dec_preds >= 2) & (dec_preds <= 6)).sum()) / ref_c1_tot
                fp_oof_gt = 100.0 * float(np.logical_and(gt_c1_mask, dec_preds == 6).sum()) / gt_c1_tot
                mean_oof_prob = float(dec_oof_p[ref_c1_mask].mean())

                row = {
                    "Target bpp": round(float(tbpp), 2),
                    "JXL Configuration": label,
                    "Mean bpp": round(float(np.mean(bpps)), 3),
                    "Mean dist (-d)": round(float(np.mean(dist_list)), 3),
                    "RGB-PSNR [dB]": round(float(np.mean(psnrs)), 2),
                    "MS-SSIM": round(float(np.mean(msssims)), 4),
                    "FP-Blur C6 [%] (vs Ref)": round(fp_oof_ref, 2),
                    "FP-Bubble C5 [%] (vs Ref)": round(fp_c5_ref, 2),
                    "FP-Fold C2 [%] (vs Ref)": round(fp_c2_ref, 2),
                    "FP-AnyArt [%] (vs Ref)": round(fp_any_ref, 2),
                    "S1 FP-Blur [%] (vs GT)": round(fp_oof_gt, 2),
                    "Mean OOF Prob": round(mean_oof_prob, 4),
                }
                rows.append(row)
                print(
                    f"  [target={tbpp:.2f}] {label:<38} bpp={row['Mean bpp']:.3f} | "
                    f"PSNR={row['RGB-PSNR [dB]']:.2f} dB | FP-Blur={fp_oof_ref:5.2f}% | "
                    f"FP-C5={fp_c5_ref:5.2f}% | OOF_Prob={mean_oof_prob:.4f}",
                    flush=True,
                )

    res_df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "jxl_filter_ablation_s1.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"\n=== JPEG XL Filter Ablation on S1_Clean_Normal (n={n_s1} tiles @ 1.5 MPP, effort={effort}) ===")
    print(res_df.to_string(index=False))
    print(f"\n[Saved] {out_csv}", flush=True)
    return res_df


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="JPEG XL EPF/Gaborish filter ablation on GrandQC S1 clean tissue tiles.")
    p.add_argument("--data-dir", type=Path, required=True, help="Directory with cached grandqc_mpp15_v2 files")
    p.add_argument("--out-dir", type=Path, default=Path("results_grandqc_proto"))
    p.add_argument("--bin-dir", type=Path, default=Path("/content/bin_jxl") if Path("/content").is_dir() else Path("bin_jxl_cache"))
    p.add_argument("--grandqc-ckpt", type=Path, default=None)
    p.add_argument("--targets", type=float, nargs="+", default=[0.25, 0.50])
    p.add_argument("--effort", type=int, default=7)
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 2))
    p.add_argument("--limit", type=int, default=None, help="Optional S1 tile limit for quick local smoke test")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_ablation(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        bin_dir=args.bin_dir,
        targets=args.targets,
        grandqc_ckpt=args.grandqc_ckpt,
        effort=args.effort,
        workers=args.workers,
        limit=args.limit,
    )
