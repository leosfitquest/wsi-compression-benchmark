"""
score_external_codec.py
-----------------------
Environment-decoupled scoring bridge for external codecs (e.g., JPEG AI VM BOP
running in an isolated Python 3.8 micromamba env, or MLIC++).

Reads a directory of decoded 8-bit sRGB PNGs + bitstreams (and optional
`timings.json` with per-tile `num_bytes`, `enc_s`, `dec_s`), validates shapes
and PSNR sanity (>= 12 dB), computes unified BT.709 Full-Range metrics via
`metrics.py`, and appends schema-checked rows to:
  - Track A CSV (`ExternalCodecRow`)
  - Optional Track B3 CSV (`evaluate_track_b3_ihc.B3ResultRow`) for `IHC_DAB` tiles
"""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from evaluate_track_b3_ihc import (
    B3ResultRow,
    CHROMA_MODES,
    _rgb_to_lab,
    cie_delta_e,
    dab_psnr_and_dice,
    extract_dab_od,
)
from metrics import bits_per_pixel, ms_ssim_rgb, psnr_chroma_bt709, psnr_rgb, psnr_yuv_channels


@dataclass(frozen=True)
class ExternalCodecRow:
    tile_id: str
    codec: str
    rate_mode: str
    setting_id: str
    target_bpp: float
    backend: str
    bpp: float
    within_tolerance: bool
    psnr_db: float
    psnr_y_db: float
    psnr_u_db: float
    psnr_v_db: float
    psnr_yuv_db: float
    ms_ssim: float
    enc_s: float
    dec_s: float


def _load_rgb_u8(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB image at {path}, got shape {arr.shape}")
    return arr


def _load_completed_keys(out_path: Path, expected_cols: list[str], key_cols: tuple[str, str, str]) -> set[tuple[str, str, str]]:
    done: set[tuple[str, str, str]] = set()
    if not out_path.exists() or out_path.stat().st_size == 0:
        return done
    with out_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != expected_cols:
            raise ValueError(
                f"CSV schema mismatch in {out_path}: found {reader.fieldnames}, expected {expected_cols}."
            )
        k0, k1, k2 = key_cols
        for row in reader:
            try:
                done.add((str(row[k0]), str(row[k1]), str(row[k2])))
            except KeyError:
                continue
    return done


def _load_b3_profiles(manifest_path: Path | None) -> dict[str, str]:
    profiles: dict[str, str] = {}
    if manifest_path is None or not manifest_path.exists():
        return profiles
    mf = pd.read_csv(manifest_path)
    if "stain" in mf.columns:
        for _, r in mf[mf["stain"].astype(str) == "IHC_DAB"].iterrows():
            profiles[str(r["tile_id"])] = str(r.get("stain_detail", "IHC_DAB"))
    elif "subset_or_profile" in mf.columns:
        for _, r in mf.iterrows():
            profiles[str(r["tile_id"])] = str(r["subset_or_profile"])
    return profiles


def score_decoded_batch(
    ref_dir: Path,
    dec_dir: Path,
    codec: str,
    rate_mode: str,
    setting_id: str,
    target_bpp: float,
    backend: str,
    out_csv: Path,
    bits_dir: Path | None = None,
    bits_ext: str = ".bits",
    timings_json: Path | None = None,
    b3_out_csv: Path | None = None,
    manifest_path: Path | None = None,
    chroma_mode: str | None = None,
    category: str = "neural",
    min_psnr_guard: float = 12.0,
    expected_count: int | None = None,
) -> tuple[int, int]:
    timings: dict[str, dict[str, float]] = {}
    if timings_json is not None and timings_json.exists():
        timings = json.loads(timings_json.read_text(encoding="utf-8"))

    a_cols = [fl.name for fl in fields(ExternalCodecRow)]
    done_a = _load_completed_keys(out_csv, a_cols, ("tile_id", "codec", "setting_id"))

    b3_cols = [fl.name for fl in fields(B3ResultRow)]
    done_b3 = _load_completed_keys(b3_out_csv, b3_cols, ("tile_id", "codec_or_model", "setting_id")) if b3_out_csv is not None else set()
    b3_profiles = _load_b3_profiles(manifest_path) if b3_out_csv is not None else {}

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    a_mode = "a" if (out_csv.exists() and out_csv.stat().st_size > 0) else "w"
    a_file = out_csv.open(a_mode, newline="", encoding="utf-8")
    a_writer = csv.DictWriter(a_file, fieldnames=a_cols)
    if a_mode == "w":
        a_writer.writeheader()
        a_file.flush()

    b3_file = None
    b3_writer = None
    if b3_out_csv is not None:
        b3_out_csv.parent.mkdir(parents=True, exist_ok=True)
        b3_mode = "a" if (b3_out_csv.exists() and b3_out_csv.stat().st_size > 0) else "w"
        b3_file = b3_out_csv.open(b3_mode, newline="", encoding="utf-8")
        b3_writer = csv.DictWriter(b3_file, fieldnames=b3_cols)
        if b3_mode == "w":
            b3_writer.writeheader()
            b3_file.flush()

    dec_pngs = sorted(dec_dir.glob("*.png"))
    if not dec_pngs:
        raise FileNotFoundError(f"No decoded PNGs found in {dec_dir}")
    n_ref = len(list(ref_dir.glob("*.png")))
    if expected_count is not None and len(dec_pngs) != expected_count:
        raise ValueError(f"Expected {expected_count} decoded PNGs in {dec_dir}, found {len(dec_pngs)}")
    if len(dec_pngs) != n_ref:
        print(f"[WARN] Decoded PNG count ({len(dec_pngs)}) != reference PNG count ({n_ref}) in {ref_dir}")

    written_a = 0
    written_b3 = 0
    resolved_chroma = chroma_mode or CHROMA_MODES.get(codec, "Neural")

    try:
        for dec_path in dec_pngs:
            tid = dec_path.stem
            b3_prof = None
            if b3_out_csv is not None:
                if tid in b3_profiles:
                    b3_prof = b3_profiles[tid]
                elif tid.lower().startswith("anhir_"):
                    b3_prof = "ANHIR_IHC"

            need_a = (tid, codec, setting_id) not in done_a
            need_b3 = (b3_prof is not None) and ((tid, codec, setting_id) not in done_b3)
            if not need_a and not need_b3:
                continue

            ref_path = ref_dir / f"{tid}.png"
            if not ref_path.exists():
                raise FileNotFoundError(f"Reference PNG not found for {tid}: {ref_path}")

            ref = _load_rgb_u8(ref_path)
            rec = _load_rgb_u8(dec_path)
            if ref.shape != rec.shape:
                raise ValueError(f"Shape mismatch on {tid}: ref={ref.shape} vs rec={rec.shape}")

            t_meta = timings.get(tid, {})
            if "num_bytes" in t_meta:
                num_bytes = int(t_meta["num_bytes"])
            else:
                b_root = bits_dir if bits_dir is not None else dec_dir
                b_path = b_root / f"{tid}{bits_ext}"
                if not b_path.exists():
                    raise FileNotFoundError(f"Bitstream not found for {tid}: {b_path}")
                num_bytes = b_path.stat().st_size

            h, w = ref.shape[:2]
            bpp = bits_per_pixel(num_bytes, h, w)
            p_rgb = psnr_rgb(ref, rec)
            if p_rgb < min_psnr_guard:
                raise RuntimeError(
                    f"Sanity guard failed on {tid} ({codec} {setting_id}): RGB-PSNR={p_rgb:.2f} dB (< {min_psnr_guard} dB). "
                    "Check RGB/BGR channel order, color range, or bitstream integrity."
                )

            py, pu, pv, pyuv = psnr_yuv_channels(ref, rec)
            ssim = ms_ssim_rgb(ref, rec)
            enc_s = float(t_meta.get("enc_s", float("nan")))
            dec_s = float(t_meta.get("dec_s", float("nan")))

            if need_a:
                row_a = ExternalCodecRow(
                    tile_id=tid,
                    codec=codec,
                    rate_mode=rate_mode,
                    setting_id=setting_id,
                    target_bpp=float(target_bpp),
                    backend=backend,
                    bpp=float(bpp),
                    within_tolerance=True,
                    psnr_db=float(p_rgb),
                    psnr_y_db=float(py),
                    psnr_u_db=float(pu),
                    psnr_v_db=float(pv),
                    psnr_yuv_db=float(pyuv),
                    ms_ssim=float(ssim),
                    enc_s=enc_s,
                    dec_s=dec_s,
                )
                a_writer.writerow(asdict(row_a))
                done_a.add((tid, codec, setting_id))
                written_a += 1

            if need_b3 and b3_writer is not None and b3_prof is not None:
                dab_ref = extract_dab_od(ref)
                lab_ref = _rgb_to_lab(ref)
                p_chr = psnr_chroma_bt709(ref, rec)
                p_dab, d_dice = dab_psnr_and_dice(dab_ref, rec)
                de_val = cie_delta_e(lab_ref, rec)
                row_b3 = B3ResultRow(
                    tile_id=tid,
                    profile=b3_prof,
                    category=category,
                    rate_mode=rate_mode,
                    setting_id=setting_id,
                    codec_or_model=codec,
                    chroma_mode=resolved_chroma,
                    setting=float(target_bpp),
                    target_bpp=float(target_bpp),
                    bpp=float(bpp),
                    within_tolerance=True,
                    psnr_rgb_db=float(p_rgb),
                    psnr_y_db=float(py),
                    psnr_u_db=float(pu),
                    psnr_v_db=float(pv),
                    psnr_yuv_db=float(pyuv),
                    psnr_chroma_db=float(p_chr),
                    psnr_dab_db=float(p_dab) if np.isfinite(p_dab) else float("nan"),
                    dab_dice=float(d_dice) if np.isfinite(d_dice) else float("nan"),
                    cie_delta_e=float(de_val),
                    ms_ssim=float(ssim),
                )
                b3_writer.writerow(asdict(row_b3))
                done_b3.add((tid, codec, setting_id))
                written_b3 += 1

        a_file.flush()
        if b3_file is not None:
            b3_file.flush()
    finally:
        a_file.close()
        if b3_file is not None:
            b3_file.close()

    print(f"[{codec} | {setting_id}] Scored +{written_a} Track-A rows (-> {out_csv.name}), +{written_b3} Track-B3 rows")
    return written_a, written_b3


def _run_self_test() -> None:
    rng = np.random.default_rng(123)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        ref_dir, dec_dir = root / "ref", root / "dec"
        ref_dir.mkdir()
        dec_dir.mkdir()
        img = rng.integers(30, 220, (256, 256, 3), dtype=np.uint8)
        rec = np.clip(img.astype(np.int16) + rng.integers(-4, 5, img.shape), 0, 255).astype(np.uint8)
        tid = "anhir_lung-lobes_test_001"
        Image.fromarray(img).save(ref_dir / f"{tid}.png")
        Image.fromarray(rec).save(dec_dir / f"{tid}.png")
        (dec_dir / f"{tid}.bits").write_bytes(b"\x00" * 4096)  # 0.50 bpp
        (dec_dir / "timings.json").write_text(json.dumps({tid: {"num_bytes": 4096, "enc_s": 0.42, "dec_s": 0.19}}), encoding="utf-8")

        out_a = root / "out_a.csv"
        out_b3 = root / "out_b3.csv"
        wa, wb = score_decoded_batch(
            ref_dir, dec_dir, "JPEG AI VM (BOP)", "brm", "bop_0.50", 0.50,
            "jpeg-ai-vm IS (bop)", out_a, timings_json=dec_dir / "timings.json", b3_out_csv=out_b3,
        )
        assert wa == 1 and wb == 1
        df_a = pd.read_csv(out_a)
        df_b3 = pd.read_csv(out_b3)
        assert abs(float(df_a["bpp"].iloc[0]) - 0.50) < 1e-6
        assert float(df_a["psnr_yuv_db"].iloc[0]) > 35.0
        assert len(df_b3) == 1
        # Resume idempotency check
        wa2, wb2 = score_decoded_batch(
            ref_dir, dec_dir, "JPEG AI VM (BOP)", "brm", "bop_0.50", 0.50,
            "jpeg-ai-vm IS (bop)", out_a, timings_json=dec_dir / "timings.json", b3_out_csv=out_b3,
        )
        assert wa2 == 0 and wb2 == 0
    print("[SELF-TEST OK] score_external_codec.py Track-A + Track-B3 scoring & resume passed.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Score externally decoded PNGs + bitstreams in BT.709 Full-Range + Track B3.")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--ref-dir", type=Path)
    p.add_argument("--dec-dir", type=Path)
    p.add_argument("--bits-dir", type=Path, default=None)
    p.add_argument("--bits-ext", default=".bits")
    p.add_argument("--timings-json", type=Path, default=None)
    p.add_argument("--codec", default="JPEG AI VM (BOP)")
    p.add_argument("--rate-mode", default="brm")
    p.add_argument("--setting-id", default=None)
    p.add_argument("--target-bpp", type=float, default=0.50)
    p.add_argument("--backend", default="jpeg-ai-vm IS (tools_on+base)")
    p.add_argument("--chroma-mode", default=None)
    p.add_argument("--out", type=Path)
    p.add_argument("--b3-out", type=Path, default=None)
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--expected-count", type=int, default=None, help="Fail if decoded PNG count differs")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.self_test:
        _run_self_test()
    else:
        if not (args.ref_dir and args.dec_dir and args.out):
            raise SystemExit("Required: --ref-dir, --dec-dir, --out")
        sid = args.setting_id or f"bop_{args.target_bpp:.2f}"
        score_decoded_batch(
            ref_dir=args.ref_dir,
            dec_dir=args.dec_dir,
            codec=args.codec,
            rate_mode=args.rate_mode,
            setting_id=sid,
            target_bpp=args.target_bpp,
            backend=args.backend,
            out_csv=args.out,
            bits_dir=args.bits_dir,
            bits_ext=args.bits_ext,
            timings_json=args.timings_json,
            b3_out_csv=args.b3_out,
            manifest_path=args.manifest,
            chroma_mode=args.chroma_mode,
            expected_count=args.expected_count,
        )
