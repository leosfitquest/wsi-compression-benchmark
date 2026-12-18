"""
evaluate_colab_grandqc.py
-------------------------
Lean Single-Env Colab GPU Pilot for WSI Quality Control under Compression
using GrandQC (`GrandQC_MPP15.pth`, `1.5 um/px`, `512x512` tiles):

1. Zero Internal JPEG Bottleneck:
   - Uses `grandqc_unet.py` (`GrandQCPredictor`), which executes Stage-2
     artifact segmentation directly on RGB `uint8` tiles via pure ImageNet
     normalization (no Stage-1 `JPEG Q=80` re-encoding).

2. Stratified Multi-Organ Official Test Subset (`N=96` default = `24 x 4 organs`):
   - Automatically downloads official Zenodo `MPP15.tar` (Record `14039591`,
     Weng et al., Nat. Commun. 2024) once, deterministically samples a balanced
     `512x512` subset across `Breast`, `Colon`, `Kidney`, and `Prostate` covering:
       * `S1_Clean_Normal`   (pure normal tissue control -> tests FP-Blur alarms)
       * `S2_Out_of_Focus`   (true scanner blur -> tests TP-Blur fidelity)
       * `S3_Tissue_Fold`    (multi-layer folds -> structural boundary fidelity)
       * `S4_Other_Artifact` (`Darkspot/Foreign`, `Pen Marking`, `Edge/Air Bubble`)
   - Caches the compact `~75 MB` pack permanently on Google Drive and removes
     the temporary `1.35 GB` tar archive.
   - Strictly excludes `gt == 0` ("Non-annotated / Ignore") pixels from all
     vs-GT confusion matrices.

3. 7 Single-Env Codecs x 5 Operating Points (`0.12 .. 1.00 bpp`), Resume-Safe:
   - Conventional (5): `JPEG 4:4:4`, `JPEG 4:2:0`, `JPEG 2000`, `JPEG XL`, `AVIF`
   - Learned (2):      `cheng2020-attn` & `MLIC++` (`q in 1, 2, 3, 4, 6`)
   - (Optional VTM flags available for later High-CPU / IPC3 resume.)

Citation & Non-Commercial Academic Research Notice:
- GrandQC weights & test dataset: Weng, Z. et al., Nat. Commun. 15, 10685 (2024),
  https://doi.org/10.1038/s41467-024-54769-y (CC BY-NC-SA 4.0).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import io
import os
import sys
import tarfile
import urllib.request
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from benchmark_compressai import load_model, pad_to_multiple, real_coding, tensor_to_tile, tile_to_tensor
from benchmark_conventional import RATE_TOLERANCE, build_codecs, log_backend_versions, match_target_bpp
from benchmark_video_intra import encode_decode_tile_video_intra
from grandqc_unet import (
    GRANDQC_CLASSES,
    GRANDQC_MPP15_ZENODO_TEST_URL,
    GrandQCPredictor,
)
from metrics import bits_per_pixel, ms_ssim_rgb, psnr_rgb, psnr_yuv_channels
from plot_rd_curves_curated import CODEC_STYLES, compute_visible_ylim
from run_lictcm_batch import DEFAULT_LICTCM_QS, encode_lictcm_batch
from run_mlicpp_batch import (
    _ensure_compressai_compat,
    _ensure_timm_shim,
    _remap_eb_keys,
    _rgb_to_tensor,
    _tensor_to_rgb_u8,
)

TILE_SIZE = 512
TILE_PIXELS = TILE_SIZE * TILE_SIZE  # 262,144
ORGANS = ("Breast", "Colon", "Kidney", "Prostate")
PRESENT_GT_CLASSES = (1, 2, 3, 5, 6)  # Classes 4 (Pen) & 7 (BG) have 0 GT px across Zenodo MPP15.tar
PRESENT_GT_ARTIFACTS = (2, 3, 5, 6)
MIN_REF_SUPPORT_FRAC = 0.0005  # >= 0.05% pixel support required for vs-Ref macro-mIoU inclusion
DEFAULT_PROTO_TARGETS = (0.12, 0.25, 0.35, 0.50, 1.00)
DEFAULT_PROTO_VTM_QPS = (42, 37, 32, 27, 22)
DEFAULT_PROTO_NEURAL_QS = (1, 2, 3, 4, 5, 6)
CONV_PROTO_CODECS = ("JPEG 4:4:4", "JPEG 4:2:0", "JPEG 2000", "JPEG XL", "AVIF")


@dataclass(frozen=True)
class GrandQCProtoRow:
    tile_id: str
    organ: str
    slide_id: str
    stratum: str
    codec_or_model: str
    rate_mode: str
    setting_id: str
    target_bpp: float
    bpp: float
    within_tolerance: bool
    psnr_db: float
    psnr_yuv_db: float
    ms_ssim: float
    valid_gt_px: int
    pixel_acc_gt: float
    pixel_agree_ref: float
    gt_clean_px: int
    gt_clean_fp_oof_px: int
    gt_clean_oof_prob_sum: float
    ref_clean_px: int
    ref_clean_fp_oof_px: int
    ref_clean_fp_any_art_px: int
    ref_clean_bg_dropout_px: int
    ref_clean_oof_prob_sum: float
    cm_gt_49: str
    cm_ref_49: str


# ---------------------------------------------------------------------------
# 7x7 Confusion Matrix Helpers (Classes 1..7; Class 0 = Ignore excluded)
# ---------------------------------------------------------------------------


def confusion_matrix_7x7(true_mask: np.ndarray, pred_mask: np.ndarray) -> np.ndarray:
    """Computes exact 7x7 pixel confusion matrix for classes 1..7 (ignoring true_mask == 0)."""
    valid = (true_mask >= 1) & (true_mask <= 7) & (pred_mask >= 1) & (pred_mask <= 7)
    if not np.any(valid):
        return np.zeros((7, 7), dtype=np.int64)
    idx = (true_mask[valid].astype(np.int64) - 1) * 7 + (pred_mask[valid].astype(np.int64) - 1)
    return np.bincount(idx, minlength=49).reshape(7, 7)


def pack_cm49(cm: np.ndarray) -> str:
    return ":".join(str(int(v)) for v in cm.ravel())


def unpack_cm49(s: str) -> np.ndarray:
    return np.fromiter((int(v) for v in s.split(":")), dtype=np.int64, count=49).reshape(7, 7)


def metrics_from_cm7(cm: np.ndarray, min_support_frac: float = 0.0) -> dict[str, Any]:
    """Extracts per-class IoU, Dice, Recall (classes 1..7), macro averages, and Binary QC Dice.

    - `min_support_frac`: excludes ultra-rare noise classes (e.g. `< 0.05%` stray predictions in
      `vs. Ref`) from receiving full macro-average weight.
    - `binary_qc_dice`: 2-class macro Dice of Keep (`Normal Tissue [1]`) vs. Reject (`Any Artifact [2..6]`)
      on non-background predictions (`pr != 7`), eliminating coarse QuPath fat-vacuole `GT=1 -> PR=7`
      penalties and inter-artifact (`C3 <-> C5/C6`) sub-typing ambiguity.
    """
    ious: dict[int, float] = {}
    dices: dict[int, float] = {}
    recalls: dict[int, float] = {}
    supports: dict[int, int] = {}

    tot = int(cm.sum())
    min_sup = max(1, int(np.ceil(min_support_frac * tot))) if (min_support_frac > 0.0 and tot > 0) else 1

    for cls_id in range(1, 8):
        k = cls_id - 1
        tp = int(cm[k, k])
        fp = int(cm[:, k].sum()) - tp
        fn = int(cm[k, :].sum()) - tp
        sup = tp + fn
        supports[cls_id] = sup
        denom_iou = tp + fp + fn
        ious[cls_id] = float(tp / denom_iou) if denom_iou > 0 else float("nan")
        dices[cls_id] = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else float("nan")
        recalls[cls_id] = float(tp / sup) if sup > 0 else float("nan")

    valid_all = [ious[c] for c in range(1, 8) if supports[c] >= min_sup and not np.isnan(ious[c])]
    valid_dice_all = [dices[c] for c in range(1, 8) if supports[c] >= min_sup and not np.isnan(dices[c])]
    valid_art = [ious[c] for c in range(2, 7) if supports[c] >= min_sup and not np.isnan(ious[c])]
    valid_art_dice = [dices[c] for c in range(2, 7) if supports[c] >= min_sup and not np.isnan(dices[c])]

    # Binary Keep (Class 1) vs. Reject (Classes 2..6) on non-background predictions (cols 0..5)
    tp_keep = int(cm[0, 0])
    fn_keep = int(cm[0, 1:6].sum())  # Clean tissue falsely rejected as artifact 2..6
    fp_keep = int(cm[1:6, 0].sum())  # True artifact 2..6 missed as normal tissue 1
    tp_art = int(cm[1:6, 1:6].sum())
    d_keep = float(2 * tp_keep / (2 * tp_keep + fp_keep + fn_keep)) if (2 * tp_keep + fp_keep + fn_keep) > 0 else float("nan")
    d_art = float(2 * tp_art / (2 * tp_art + fn_keep + fp_keep)) if (2 * tp_art + fn_keep + fp_keep) > 0 else float("nan")
    bin_parts = [d for d in (d_keep, d_art) if not np.isnan(d)]
    binary_qc_dice = float(np.mean(bin_parts)) if bin_parts else 0.0

    non_bg_tot = int(cm[:6, :6].sum())
    non_bg_acc = float((tp_keep + tp_art) / non_bg_tot) if non_bg_tot > 0 else float("nan")
    acc = float(np.trace(cm) / tot) if tot > 0 else float("nan")

    return {
        "pixel_acc": acc,
        "non_bg_binary_acc": non_bg_acc,
        "binary_qc_dice": binary_qc_dice,
        "miou_all": float(np.mean(valid_all)) if valid_all else 0.0,
        "mdice_all": float(np.mean(valid_dice_all)) if valid_dice_all else 0.0,
        "miou_art": float(np.mean(valid_art)) if valid_art else 0.0,
        "mdice_art": float(np.mean(valid_art_dice)) if valid_art_dice else 0.0,
        "n_valid_all": len(valid_all),
        "n_valid_art": len(valid_art),
        "ious": ious,
        "dices": dices,
        "recalls": recalls,
        "supports": supports,
    }


# ---------------------------------------------------------------------------
# Deterministic Stratified Subset Builder from Zenodo `MPP15.tar`
# ---------------------------------------------------------------------------


def _pick_slide_diverse(
    candidates: list[dict[str, Any]],
    quota: int,
    used_keys: set[str],
    sort_key_fn: Any,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Selects up to `quota` items prioritizing distinct `slide_id`s and high annotation quality."""
    pool = [c for c in candidates if c["pair_key"] not in used_keys]
    if not pool or quota <= 0:
        return []
    # Deterministic shuffle before stable sort to break exact ties reproducibly
    perm = rng.permutation(len(pool))
    pool = [pool[int(i)] for i in perm]
    pool.sort(key=sort_key_fn, reverse=True)

    picked: list[dict[str, Any]] = []
    seen_slides: set[str] = set()
    # Pass 1: strictly 1 tile per WSI slide_id
    for c in pool:
        if len(picked) >= quota:
            break
        if c["slide_id"] not in seen_slides:
            picked.append(c)
            seen_slides.add(c["slide_id"])
            used_keys.add(c["pair_key"])
    # Pass 2: allow additional tiles from same organ if fewer unique slides had this artifact
    if len(picked) < quota:
        for c in pool:
            if len(picked) >= quota:
                break
            if c["pair_key"] not in used_keys:
                picked.append(c)
                used_keys.add(c["pair_key"])
    return picked


def _download_with_progress(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length", 0) or 0)
        done_b = 0
        next_log = 250 * 1024 * 1024
        while True:
            chunk = resp.read(4 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            done_b += len(chunk)
            if done_b >= next_log:
                if total > 0:
                    print(f"  ... {done_b / 1e6:.0f} / {total / 1e6:.0f} MB ({100.0 * done_b / total:.0f}%)", flush=True)
                else:
                    print(f"  ... {done_b / 1e6:.0f} MB", flush=True)
                next_log += 250 * 1024 * 1024
    tmp.replace(dst)


def prepare_or_load_grandqc_subset(
    data_dir: Path,
    tiles_per_organ: int = 24,
    tar_path: Path | None = None,
    keep_tar: bool = False,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Loads cached stratified `MPP15` `512x512` subset or builds it once from Zenodo `MPP15.tar`."""
    data_dir.mkdir(parents=True, exist_ok=True)
    imgs_p = data_dir / "grandqc_mpp15_v2_imgs_u8.npy"
    masks_p = data_dir / "grandqc_mpp15_v2_masks_u8.npy"
    mf_p = data_dir / "manifest_grandqc_proto_v2.csv"
    expected_n = tiles_per_organ * len(ORGANS)

    if imgs_p.exists() and masks_p.exists() and mf_p.exists():
        mf = pd.read_csv(mf_p)
        imgs = np.load(imgs_p)
        masks = np.load(masks_p)
        if len(mf) == expected_n and imgs.shape == (expected_n, TILE_SIZE, TILE_SIZE, 3):
            print(f"[Dataset] Loaded cached GrandQC MPP15 v2 subset from {data_dir} (n={len(mf)} tiles).", flush=True)
            _print_subset_overview(mf, masks)
            return imgs, masks, mf

    if tar_path is not None:
        local_tar = tar_path
    elif Path("/content").is_dir():
        local_tar = Path("/content/MPP15.tar")
    else:
        local_tar = data_dir / "MPP15.tar"

    downloaded_temp = False
    if not local_tar.exists():
        print(f"[Dataset] Downloading official GrandQC MPP15.tar (~1.35 GB) from Zenodo -> {local_tar} ...", flush=True)
        _download_with_progress(GRANDQC_MPP15_ZENODO_TEST_URL, local_tar)
        downloaded_temp = True

    print(f"[Dataset] Scanning expert masks in {local_tar} for stratified 4-organ sampling...", flush=True)
    organ_lookup = {o.lower(): o for o in ORGANS}
    jpg_members: dict[str, tarfile.TarInfo] = {}
    png_members: dict[str, tarfile.TarInfo] = {}

    with tarfile.open(local_tar, "r:") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            norm = m.name.replace("\\", "/").lstrip("./")
            if "/._" in norm or "__MACOSX" in norm or "." not in norm:
                continue
            base, ext = norm.rsplit(".", 1)
            ext_l = ext.lower()
            if ext_l == "jpg":
                jpg_members[base] = m
            elif ext_l == "png":
                png_members[base] = m

        common_keys = sorted(set(jpg_members) & set(png_members))
        print(f"[Dataset] Found {len(common_keys)} paired (image.jpg, mask.png) tiles in MPP15.tar.", flush=True)

        by_organ: dict[str, list[dict[str, Any]]] = {o: [] for o in ORGANS}
        for key in common_keys:
            parts = key.split("/")
            org = None
            slide_id = "unknown"
            for idx_p, seg in enumerate(parts):
                if seg.lower() in organ_lookup:
                    org = organ_lookup[seg.lower()]
                    if idx_p + 1 < len(parts):
                        slide_id = parts[idx_p + 1]
                    break
            if org is None:
                continue

            raw_png = tf.extractfile(png_members[key])
            if raw_png is None:
                continue
            mask_arr = np.array(Image.open(io.BytesIO(raw_png.read())))
            if mask_arr.ndim != 2 or mask_arr.shape != (TILE_SIZE, TILE_SIZE):
                continue

            cnts = np.bincount(mask_arr.ravel(), minlength=8)[:8]
            valid_px = int(cnts[1:].sum())
            if valid_px < int(0.15 * TILE_PIXELS):
                continue

            by_organ[org].append(
                {
                    "pair_key": key,
                    "organ": org,
                    "slide_id": slide_id,
                    "valid_px": valid_px,
                    "c0": int(cnts[0]),
                    "c1": int(cnts[1]),
                    "c2": int(cnts[2]),
                    "c3": int(cnts[3]),
                    "c4": int(cnts[4]),
                    "c5": int(cnts[5]),
                    "c6": int(cnts[6]),
                    "c7": int(cnts[7]),
                    "art_px": int(cnts[2:7].sum()),
                }
            )

        def _measure_stained_frac(cand: dict[str, Any]) -> float:
            if "stained_frac" not in cand:
                raw_j = tf.extractfile(jpg_members[cand["pair_key"]])
                assert raw_j is not None
                arr_j = np.array(Image.open(io.BytesIO(raw_j.read())).convert("RGB"), dtype=np.uint8)
                cand["stained_frac"] = float(np.mean(arr_j.min(axis=-1) < 230))
            return float(cand["stained_frac"])

        def _pick_s1_parenchyma(
            pool_in: list[dict[str, Any]],
            quota: int,
            used_keys: set[str],
            min_stained_frac: float,
            rng_local: np.random.Generator,
        ) -> list[dict[str, Any]]:
            avail = [c for c in pool_in if c["pair_key"] not in used_keys]
            if not avail or quota <= 0:
                return []
            perm = rng_local.permutation(len(avail))
            avail = [avail[int(i)] for i in perm]
            avail.sort(key=lambda c: (c["c1"], c["valid_px"]), reverse=True)

            picked: list[dict[str, Any]] = []
            seen_slides: set[str] = set()
            deferred_same_slide: list[dict[str, Any]] = []
            for c in avail:
                if len(picked) >= quota:
                    break
                if c["slide_id"] in seen_slides:
                    deferred_same_slide.append(c)
                    continue
                if _measure_stained_frac(c) >= min_stained_frac:
                    picked.append(c)
                    seen_slides.add(c["slide_id"])
                    used_keys.add(c["pair_key"])
            if len(picked) < quota:
                for c in deferred_same_slide:
                    if len(picked) >= quota:
                        break
                    if c["pair_key"] not in used_keys and _measure_stained_frac(c) >= min_stained_frac:
                        picked.append(c)
                        used_keys.add(c["pair_key"])
            return picked

        rng = np.random.default_rng(seed)
        q_s1 = tiles_per_organ // 4
        q_s2 = tiles_per_organ // 4
        q_s3 = tiles_per_organ // 4

        selected_meta: list[dict[str, Any]] = []
        for org in ORGANS:
            cands = by_organ[org]
            used: set[str] = set()
            org_picks: list[tuple[str, dict[str, Any]]] = []

            # S1: Pure Clean Normal Tissue with >=70% stained parenchyma (img.min(axis=-1) < 230),
            # filtering out empty white adipose vacuoles / slide glass inside coarse QuPath polygons.
            s1_strict = [
                c for c in cands if c["art_px"] == 0 and c["c1"] >= int(0.70 * TILE_PIXELS) and c["valid_px"] >= int(0.80 * TILE_PIXELS)
            ]
            p1 = _pick_s1_parenchyma(s1_strict, q_s1, used, min_stained_frac=0.70, rng_local=rng)
            if len(p1) < q_s1:
                s1_relax = [c for c in cands if c["art_px"] == 0 and c["c1"] >= int(0.40 * TILE_PIXELS)]
                p1.extend(_pick_s1_parenchyma(s1_relax, q_s1 - len(p1), used, min_stained_frac=0.70, rng_local=rng))
            if len(p1) < q_s1:
                s1_fallback = [c for c in cands if c["art_px"] == 0 and c["c1"] >= int(0.40 * TILE_PIXELS)]
                p1.extend(_pick_s1_parenchyma(s1_fallback, q_s1 - len(p1), used, min_stained_frac=0.50, rng_local=rng))
            org_picks.extend(("S1_Clean_Normal", c) for c in p1)

            # S2: Out-of-Focus / Blur (Class 6)
            s2_strict = [c for c in cands if c["c6"] >= 2048 and c["valid_px"] >= int(0.30 * TILE_PIXELS)]
            p2 = _pick_slide_diverse(s2_strict, q_s2, used, lambda c: (min(c["c6"], 65536), c["valid_px"]), rng)
            if len(p2) < q_s2:
                s2_relax = [c for c in cands if c["c6"] >= 256]
                p2.extend(_pick_slide_diverse(s2_relax, q_s2 - len(p2), used, lambda c: (c["c6"], c["valid_px"]), rng))
            org_picks.extend(("S2_Out_of_Focus", c) for c in p2)

            # S3: Tissue Fold (Class 2)
            s3_strict = [c for c in cands if c["c2"] >= 2048 and c["valid_px"] >= int(0.30 * TILE_PIXELS)]
            p3 = _pick_slide_diverse(s3_strict, q_s3, used, lambda c: (min(c["c2"], 65536), c["valid_px"]), rng)
            if len(p3) < q_s3:
                s3_relax = [c for c in cands if c["c2"] >= 256]
                p3.extend(_pick_slide_diverse(s3_relax, q_s3 - len(p3), used, lambda c: (c["c2"], c["valid_px"]), rng))
            org_picks.extend(("S3_Tissue_Fold", c) for c in p3)

            # S4: 3 + 3 split across Darkspot/Foreign (Class 3) & Edge/Air Bubble (Class 5)
            # (Class 4 Pen Marking has 0 annotated pixels in Zenodo MPP15.tar)
            rem_s4 = tiles_per_organ - len(org_picks)
            q_c3 = rem_s4 // 2
            q_c5 = rem_s4 - q_c3
            p4: list[dict[str, Any]] = []
            for ck, sub_need in (("c3", q_c3), ("c5", q_c5)):
                need = min(sub_need, rem_s4 - len(p4))
                if need <= 0:
                    break
                sub_pool = [c for c in cands if c[ck] >= 1024]
                got = _pick_slide_diverse(sub_pool, need, used, lambda c, k=ck: (min(c[k], 65536), c["valid_px"]), rng)
                if len(got) < need:
                    sub_relax = [c for c in cands if c[ck] >= 128]
                    got.extend(_pick_slide_diverse(sub_relax, need - len(got), used, lambda c, k=ck: (c[k], c["valid_px"]), rng))
                p4.extend(got)
            if len(p4) < rem_s4:
                c35_pool = [c for c in cands if (c["c3"] + c["c5"]) >= 512]
                p4.extend(_pick_slide_diverse(c35_pool, rem_s4 - len(p4), used, lambda c: (c["c3"] + c["c5"], c["valid_px"]), rng))
            if len(p4) < rem_s4:
                any_art = [c for c in cands if c["art_px"] >= 1024]
                p4.extend(_pick_slide_diverse(any_art, rem_s4 - len(p4), used, lambda c: (c["art_px"], c["valid_px"]), rng))
            if len(p4) < rem_s4:
                p4.extend(_pick_slide_diverse(cands, rem_s4 - len(p4), used, lambda c: c["valid_px"], rng))
            org_picks.extend(("S4_Other_Artifact", c) for c in p4)

            for stratum, item in org_picks[:tiles_per_organ]:
                rec = dict(item)
                rec["stratum"] = stratum
                selected_meta.append(rec)

        # Extract RGB images & masks for the selected subset (verifying 512x512x3 RGB)
        imgs_list: list[np.ndarray] = []
        masks_list: list[np.ndarray] = []
        mf_rows: list[dict[str, Any]] = []

        for idx, rec in enumerate(selected_meta):
            key = rec["pair_key"]
            raw_jpg = tf.extractfile(jpg_members[key])
            raw_png = tf.extractfile(png_members[key])
            assert raw_jpg is not None and raw_png is not None
            im = np.array(Image.open(io.BytesIO(raw_jpg.read())).convert("RGB"), dtype=np.uint8)
            mk = np.array(Image.open(io.BytesIO(raw_png.read())), dtype=np.uint8)
            if im.shape != (TILE_SIZE, TILE_SIZE, 3):
                im = np.array(Image.fromarray(im).resize((TILE_SIZE, TILE_SIZE), Image.Resampling.LANCZOS), dtype=np.uint8)
            stained_frac = float(np.mean(im.min(axis=-1) < 230))
            tile_id = f"{rec['organ']}_{idx:03d}_{rec['slide_id'][:16]}"
            imgs_list.append(im)
            masks_list.append(mk)
            mf_rows.append(
                {
                    "pack_idx": idx,
                    "tile_id": tile_id,
                    "organ": rec["organ"],
                    "slide_id": rec["slide_id"],
                    "stratum": rec["stratum"],
                    "stained_frac": round(stained_frac, 4),
                    "valid_px": rec["valid_px"],
                    "c1_normal_px": rec["c1"],
                    "c2_fold_px": rec["c2"],
                    "c3_darkspot_px": rec["c3"],
                    "c4_pen_px": rec["c4"],
                    "c5_bubble_edge_px": rec["c5"],
                    "c6_oof_px": rec["c6"],
                    "c7_bg_px": rec["c7"],
                    "orig_key": key,
                }
            )

    imgs_arr = np.stack(imgs_list, axis=0)
    masks_arr = np.stack(masks_list, axis=0)
    mf_df = pd.DataFrame(mf_rows)

    np.save(imgs_p, imgs_arr)
    np.save(masks_p, masks_arr)
    mf_df.to_csv(mf_p, index=False)

    if downloaded_temp and not keep_tar and local_tar.exists():
        local_tar.unlink()
        print(f"[Dataset] Removed temporary archive {local_tar}; cached compact pack in {data_dir}.", flush=True)

    _print_subset_overview(mf_df, masks_arr)
    return imgs_arr, masks_arr, mf_df


def _print_subset_overview(mf_df: pd.DataFrame, masks_arr: np.ndarray) -> None:
    print("\n=== GrandQC MPP15 v2 Stratified Subset Overview (512x512 @ 1.5 um/px) ===")
    piv = mf_df.pivot_table(index="organ", columns="stratum", values="tile_id", aggfunc="count", fill_value=0)
    piv["Total_Tiles"] = piv.sum(axis=1)
    piv["Unique_WSIs"] = [int(mf_df[mf_df["organ"] == o]["slide_id"].nunique()) for o in piv.index]
    if "stained_frac" in mf_df.columns:
        s1_st = []
        for o in piv.index:
            sub = mf_df[(mf_df["organ"] == o) & (mf_df["stratum"] == "S1_Clean_Normal")]
            s1_st.append(round(100.0 * float(sub["stained_frac"].mean()), 1) if not sub.empty else float("nan"))
        piv["S1_Stained_%"] = s1_st
    print(piv.to_string())

    cnts = np.bincount(masks_arr.ravel(), minlength=8)[:8]
    tot_valid = max(1, int(cnts[1:].sum()))
    print(f"\nTotal Unique WSIs: {int(mf_df['slide_id'].nunique())} | Total Pixels: {masks_arr.size:,} (Annotated GT > 0: {tot_valid:,} = {100.0*tot_valid/masks_arr.size:.1f}%)")
    for cid in PRESENT_GT_CLASSES:
        cname = GRANDQC_CLASSES[cid]
        n_tiles_cls = int(np.sum(np.any(masks_arr == cid, axis=(1, 2))))
        print(f"  Class {cid} ({cname:<18}): {int(cnts[cid]):>10,} px ({100.0*cnts[cid]/tot_valid:5.2f}% of GT) across {n_tiles_cls:>2d} tiles")
    print("  (Note: Classes 4 [Pen] & 7 [Background] have 0 annotated GT pixels across Zenodo MPP15.tar)\n", flush=True)


# ---------------------------------------------------------------------------
# Parallel CPU & In-Process GPU Codec Workers
# ---------------------------------------------------------------------------


def _conv_worker(args_tuple: tuple[int, np.ndarray, str, float, int]) -> tuple[int, int, np.ndarray]:
    idx, tile, codec_name, target_bpp, jxl_effort = args_tuple
    codec = {c.name: c for c in build_codecs(jxl_effort=jxl_effort, verbose=False)}[codec_name]
    _, enc = match_target_bpp(codec, tile, target_bpp)
    return idx, enc.num_bytes, enc.decoded


def _vtm_worker(args_tuple: tuple[int, np.ndarray, Path, Path, Path, int]) -> tuple[int, int, np.ndarray]:
    idx, tile, enc_bin, dec_bin, cfg_path, qp = args_tuple
    num_bytes, dec_rgb, _, _ = encode_decode_tile_video_intra(tile, "vtm", enc_bin, dec_bin, cfg_path, qp)
    return idx, num_bytes, dec_rgb


def _encode_mlicpp_batch(
    tiles: np.ndarray,
    mlic_root: Path,
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[list[int], np.ndarray]:
    code_dir = (mlic_root / "MLIC++") if (mlic_root / "MLIC++").is_dir() else mlic_root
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

    if "lrp_anchor.0.lrp_transform.6.weight" in state_dict:
        mlicpp_mod.SynthesisTransform = mlicpp_mod.SynthesisTransformOld
        mlicpp_mod.LatentResidualPrediction = mlicpp_mod.LatentResidualPredictionOld
    else:
        from modules.transform.quantization import LatentResidualPrediction
        from modules.transform.synthesis import SynthesisTransform

        mlicpp_mod.SynthesisTransform = SynthesisTransform
        mlicpp_mod.LatentResidualPrediction = LatentResidualPrediction

    net = mlicpp_mod.MLICPlusPlus(config=model_config())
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

    byte_list: list[int] = []
    rec_stack = np.empty_like(tiles)
    with torch.no_grad():
        for i, ref_u8 in enumerate(tiles):
            h, w = ref_u8.shape[:2]
            x = _rgb_to_tensor(ref_u8, device)
            enc_out = net.compress(x)
            buf = io.BytesIO()
            write_uints(buf, (h, w))
            write_body(buf, enc_out["shape"], enc_out["strings"])
            raw_bytes = buf.getvalue()
            byte_list.append(len(raw_bytes))

            rbuf = io.BytesIO(raw_bytes)
            oh, ow = read_uints(rbuf, 2)
            strings, shape = read_body(rbuf)
            dec_out = net.decompress(strings, shape)
            rec_stack[i] = _tensor_to_rgb_u8(dec_out["x_hat"][:, :, :oh, :ow])

    del net
    torch.cuda.empty_cache()
    return byte_list, rec_stack


# ---------------------------------------------------------------------------
# Smoke-Test, Main Evaluation Loop & Aggregation/Plotting
# ---------------------------------------------------------------------------


def run_smoke_test(
    data_dir: Path,
    device: torch.device,
    grandqc_ckpt: Path | None = None,
    tiles_per_organ: int = 24,
    tar_path: Path | None = None,
) -> None:
    print(f"=== [Smoke-Test] GrandQC_MPP15 Full-Subset Evaluation (strict=True, no JPEG-Q80) on {device} ===", flush=True)
    imgs, masks, mf = prepare_or_load_grandqc_subset(data_dir, tiles_per_organ=tiles_per_organ, tar_path=tar_path)

    predictor = GrandQCPredictor(device, checkpoint_path=grandqc_ckpt, cache_dir=data_dir)
    preds, oof_probs = predictor.predict_batch(imgs, batch_size=16)
    assert preds.shape == (len(imgs), TILE_SIZE, TILE_SIZE), f"Unexpected pred shape {preds.shape}"

    # 1. Full 8x8 (GT 0..7 x Pred 0..7) row-normalized confusion matrix for transparent diagnostics
    idx_8 = masks.ravel().astype(np.int64) * 8 + preds.ravel().astype(np.int64)
    cm8 = np.bincount(idx_8, minlength=64).reshape(8, 8)
    print("=== Full Cohort Confusion Matrix (Rows = GT 0..7, Cols = Pred 0..7, Row-%) ===")
    hdr = "GT\\PR  " + " ".join(f"{c:>6d}" for c in range(8)) + " |   Total_px"
    print(hdr)
    for g_cls in range(8):
        r_sum = int(cm8[g_cls].sum())
        if r_sum == 0:
            cells = " ".join(f"{'-':>6s}" for _ in range(8))
        else:
            cells = " ".join(f"{100.0 * cm8[g_cls, p_cls] / r_sum:6.1f}" for p_cls in range(8))
        print(f"  {g_cls:>2d}   {cells} | {r_sum:>10d}")

    # 2. Per-Organ & Full-Cohort GT Metrics (ignoring GT == 0)
    cm_tot = np.zeros((7, 7), dtype=np.int64)
    print("\n=== Per-Organ Uncompressed Baseline Metrics (GT > 0) ===")
    for org in ORGANS:
        org_rows = mf[mf["organ"] == org]
        if org_rows.empty:
            continue
        idxs = org_rows["pack_idx"].astype(int).to_numpy()
        cm_org = confusion_matrix_7x7(masks[idxs], preds[idxs])
        cm_tot += cm_org
        m_o = metrics_from_cm7(cm_org, min_support_frac=0.0)

        s1_rows = org_rows[org_rows["stratum"] == "S1_Clean_Normal"]
        s1_idxs = s1_rows["pack_idx"].astype(int).to_numpy()
        s1_c1 = masks[s1_idxs] == 1 if len(s1_idxs) > 0 else np.zeros((0,), dtype=bool)
        s1_fp = 100.0 * float(np.logical_and(s1_c1, preds[s1_idxs] == 6).sum()) / max(1, int(s1_c1.sum())) if len(s1_idxs) > 0 else 0.0
        s1_bg = 100.0 * float(np.logical_and(s1_c1, preds[s1_idxs] == 7).sum()) / max(1, int(s1_c1.sum())) if len(s1_idxs) > 0 else 0.0
        print(
            f"  {org:<9}: pixel_acc_GT={m_o['pixel_acc']:.4f} | bin_QC_Dice={m_o['binary_qc_dice']:.4f} | "
            f"5Cls_mIoU={m_o['miou_all']:.4f} | S1_FP_Blur={s1_fp:.2f}% | S1_WhiteBG={s1_bg:.2f}%"
        )

    m_tot = metrics_from_cm7(cm_tot, min_support_frac=0.0)
    tot_acc = m_tot["pixel_acc"]
    bin_dice = m_tot["binary_qc_dice"]
    print(
        f"\n[Cohort Summary n={len(imgs)}] pixel_acc_GT={tot_acc:.4f} | binary_QC_Dice_GT={bin_dice:.4f} | "
        f"5-Cls mIoU={m_tot['miou_all']:.4f} | 4-Art mIoU={m_tot['miou_art']:.4f} | "
        f"Normal Dice={m_tot['dices'][1]:.4f} | Fold IoU={m_tot['ious'][2]:.4f} | OOF IoU={m_tot['ious'][6]:.4f}",
        flush=True,
    )
    if tot_acc < 0.70 or bin_dice < 0.85:
        raise RuntimeError(
            f"Smoke-test failed thresholds: pixel_acc_GT={tot_acc:.4f} (min 0.70), "
            f"binary_QC_Dice_GT={bin_dice:.4f} (min 0.85)."
        )
    print(
        f"[SMOKE-TEST OK] pixel_acc_GT={tot_acc:.4f} (>=0.70) & binary_QC_Dice_GT={bin_dice:.4f} (>=0.85). "
        "Ready for full 7-codec GrandQC run.",
        flush=True,
    )


def _load_done_settings(csv_path: Path, expected_n: int, expected_cols: list[str]) -> set[tuple[str, str]]:
    """Loads completed `(codec_or_model, setting_id)` pairs and strips any partial/duplicate crash remnants."""
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return set()
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != expected_cols:
            raise ValueError(f"Schema mismatch in {csv_path}: {reader.fieldnames} != {expected_cols}")
        all_rows = list(reader)

    grouped: dict[tuple[str, str], dict[str, dict[str, str]]] = {}
    has_dup = False
    for r in all_rows:
        key = (str(r["codec_or_model"]), str(r["setting_id"]))
        tid = str(r["tile_id"])
        bucket = grouped.setdefault(key, {})
        if tid in bucket:
            has_dup = True
        bucket[tid] = r

    complete = {k for k, b in grouped.items() if len(b) == expected_n}
    has_partial = any(len(b) != expected_n for b in grouped.values())
    if has_dup or has_partial:
        clean_rows = [r for k, b in grouped.items() if k in complete for r in b.values()]
        tmp_p = csv_path.with_suffix(".csv.tmp")
        with tmp_p.open("w", newline="", encoding="utf-8") as f_out:
            w = csv.DictWriter(f_out, fieldnames=expected_cols)
            w.writeheader()
            w.writerows(clean_rows)
        tmp_p.replace(csv_path)
    return complete


def _aggregate_and_plot(
    csv_path: Path,
    out_dir: Path,
    ref_metrics: dict[str, Any],
    max_plot_bpp: float = 1.35,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)

    # Filter bisected conventional codecs missing target bitrate by >15%
    kept = []
    for (_, _), grp in df.groupby(["codec_or_model", "setting_id"]):
        if str(grp["rate_mode"].iloc[0]) == "bisect":
            tbpp = float(grp["target_bpp"].iloc[0])
            mbpp = float(grp["bpp"].mean())
            if tbpp > 0 and abs(mbpp - tbpp) / tbpp > 0.15:
                continue
        kept.append(grp)
    df_v = pd.concat(kept, ignore_index=True) if kept else df

    summary_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []

    for (codec, sid), grp in df_v.groupby(["codec_or_model", "setting_id"]):
        cm_gt = np.zeros((7, 7), dtype=np.int64)
        cm_ref = np.zeros((7, 7), dtype=np.int64)
        for s_gt, s_rf in zip(grp["cm_gt_49"], grp["cm_ref_49"]):
            cm_gt += unpack_cm49(str(s_gt))
            cm_ref += unpack_cm49(str(s_rf))

        m_gt = metrics_from_cm7(cm_gt, min_support_frac=0.0)
        m_rf = metrics_from_cm7(cm_ref, min_support_frac=MIN_REF_SUPPORT_FRAC)

        # Clean-tissue control stratum (`S1_Clean_Normal`) strictly isolates FP Blur without true-OOF boundary spillover
        s1 = grp[grp["stratum"] == "S1_Clean_Normal"]
        s1_gt_clean = max(1, int(s1["gt_clean_px"].sum()))
        s1_fp_oof_gt = 100.0 * float(s1["gt_clean_fp_oof_px"].sum()) / s1_gt_clean
        s1_mean_oof_prob = float(s1["gt_clean_oof_prob_sum"].sum()) / s1_gt_clean

        all_ref_clean = max(1, int(grp["ref_clean_px"].sum()))
        fp_oof_vs_ref = 100.0 * float(grp["ref_clean_fp_oof_px"].sum()) / all_ref_clean
        fp_any_art_vs_ref = 100.0 * float(grp["ref_clean_fp_any_art_px"].sum()) / all_ref_clean
        bg_dropout_vs_ref = 100.0 * float(grp["ref_clean_bg_dropout_px"].sum()) / all_ref_clean

        mbpp = round(float(grp["bpp"].mean()), 3)
        summary_rows.append(
            {
                "Codec / Model": str(codec),
                "Setting": str(sid),
                "Mean bpp": mbpp,
                "RGB-PSNR [dB]": round(float(grp["psnr_db"].mean()), 2),
                "YUV-PSNR [dB]": round(float(grp["psnr_yuv_db"].mean()), 2),
                "MS-SSIM": round(float(grp["ms_ssim"].mean()), 4),
                "Binary QC Dice (GT)": round(m_gt["binary_qc_dice"], 4),
                "5-Cls mIoU (GT)": round(m_gt["miou_all"], 4),
                "4-Art mIoU (GT)": round(m_gt["miou_art"], 4),
                "Normal Dice (GT)": round(m_gt["dices"][1], 4),
                "Fold IoU (GT)": round(m_gt["ious"][2], 4),
                "OOF IoU (GT)": round(m_gt["ious"][6], 4),
                "OOF Recall [%]": round(100.0 * m_gt["recalls"][6], 2),
                "S1 FP-Blur [%] (GT)": round(s1_fp_oof_gt, 3),
                "S1 Mean OOF Prob": round(s1_mean_oof_prob, 5),
                "Art mIoU (vs Ref)": round(m_rf["miou_art"], 4),
                "Agree [%] (vs Ref)": round(100.0 * m_rf["pixel_acc"], 2),
                "FP-Blur [%] (vs Ref)": round(fp_oof_vs_ref, 3),
                "FP-AnyArt [%] (vs Ref)": round(fp_any_art_vs_ref, 3),
                "BG-Dropout [%] (vs Ref)": round(bg_dropout_vs_ref, 3),
            }
        )

        pc_row: dict[str, Any] = {"Codec / Model": str(codec), "Setting": str(sid), "Mean bpp": mbpp}
        for cid in PRESENT_GT_CLASSES:
            cname = GRANDQC_CLASSES[cid]
            pc_row[f"IoU_C{cid}_{cname.split()[0]}_GT"] = round(m_gt["ious"][cid], 4)
            pc_row[f"Dice_C{cid}_{cname.split()[0]}_GT"] = round(m_gt["dices"][cid], 4)
        per_class_rows.append(pc_row)

    sum_df = pd.DataFrame(summary_rows).sort_values(["Codec / Model", "Mean bpp"])
    pc_df = pd.DataFrame(per_class_rows).sort_values(["Codec / Model", "Mean bpp"])
    sum_df.to_csv(out_dir / "summary_grandqc_prototype.csv", index=False)
    pc_df.to_csv(out_dir / "summary_grandqc_per_class.csv", index=False)

    print(
        f"\n=== GrandQC-under-Compression Summary (MPP=1.5, 512x512, n={int(df['tile_id'].nunique())} across 4 Organs) ===\n"
        f"Uncompressed Reference vs. Expert GT: "
        f"Binary QC Dice={ref_metrics['binary_qc_dice']:.4f} | "
        f"5-Cls mIoU={ref_metrics['miou_5cls']:.4f} | 4-Art mIoU={ref_metrics['miou_4art']:.4f} | "
        f"Normal Dice={ref_metrics['normal_dice']:.4f} | Fold IoU={ref_metrics['fold_iou']:.4f} | "
        f"OOF IoU={ref_metrics['oof_iou']:.4f} | S1 FP-Blur={ref_metrics['s1_fp_oof_pct']:.3f}% "
        f"(S1 Mean OOF Prob={ref_metrics['s1_mean_oof_prob']:.5f})"
    )
    print(sum_df.to_string(index=False))

    n_tiles = int(df["tile_id"].nunique())
    _plot_overview(sum_df, n_tiles, ref_metrics, out_dir / "rd_curves_grandqc_overview.png", max_plot_bpp)
    _plot_blur_hypothesis(sum_df, n_tiles, ref_metrics, out_dir / "rd_curves_grandqc_blur_hypothesis.png", max_plot_bpp)


def _safe_set_ylim(
    ax: Any,
    curves: dict[str, pd.DataFrame],
    col: str,
    x_right: float,
    ref_val: float | None = None,
    clamp_lo: float | None = 0.0,
    clamp_hi: float | None = 1.005,
) -> None:
    yl = compute_visible_ylim(curves, "Mean bpp", col, x_right, y_max_clamp=clamp_hi)
    if yl is None:
        return
    lo, hi = yl
    if ref_val is not None and not np.isnan(ref_val):
        pad = max(0.005, 0.06 * abs(hi - lo))
        lo = min(lo, ref_val - pad)
        hi = max(hi, ref_val + pad)
    if clamp_lo is not None:
        lo = max(clamp_lo, lo)
    if clamp_hi is not None:
        hi = min(clamp_hi, hi)
    if hi - lo < 1e-4:
        hi = lo + 0.5
    ax.set_ylim(lo, hi)


def _plot_overview(
    sum_df: pd.DataFrame,
    n_tiles: int,
    ref_metrics: dict[str, Any],
    plot_path: Path,
    max_plot_bpp: float,
) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(19.5, 5.8), dpi=300)
    curves: dict[str, pd.DataFrame] = {}
    for name, grp in sum_df.groupby("Codec / Model"):
        g = grp.sort_values("Mean bpp").reset_index(drop=True)
        curves[str(name)] = g
        st = CODEC_STYLES.get(str(name), {"color": "#333333", "marker": ".", "label": str(name), "linestyle": "-"})
        ax1.plot(g["Mean bpp"], g["5-Cls mIoU (GT)"], **st, linewidth=1.9, markersize=5.5)
        ax2.plot(g["Mean bpp"], g["Fold IoU (GT)"], **st, linewidth=1.9, markersize=5.5)
        ax3.plot(g["Mean bpp"], g["Art mIoU (vs Ref)"], **st, linewidth=1.9, markersize=5.5)

    ax1.axhline(ref_metrics["miou_5cls"], color="#222222", linestyle=":", linewidth=1.3, label=f"Uncompressed ({ref_metrics['miou_5cls']:.3f})")
    ax2.axhline(ref_metrics["fold_iou"], color="#222222", linestyle=":", linewidth=1.3, label=f"Uncompressed ({ref_metrics['fold_iou']:.3f})")

    x_right = min(float(sum_df["Mean bpp"].max()) * 1.07, max_plot_bpp) if max_plot_bpp > 0 else float(sum_df["Mean bpp"].max()) * 1.07
    ncol = 2 if len(curves) > 6 else 1

    _safe_set_ylim(ax1, curves, "5-Cls mIoU (GT)", x_right, ref_val=ref_metrics["miou_5cls"], clamp_lo=0.0, clamp_hi=1.005)
    _safe_set_ylim(ax2, curves, "Fold IoU (GT)", x_right, ref_val=ref_metrics["fold_iou"], clamp_lo=0.0, clamp_hi=1.005)
    _safe_set_ylim(ax3, curves, "Art mIoU (vs Ref)", x_right, ref_val=None, clamp_lo=0.0, clamp_hi=1.005)

    for ax in (ax1, ax2, ax3):
        ax.set_xlim(0.0, x_right)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.set_xlabel("Bitrate [bpp]", fontsize=11)
        ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92, ncol=ncol)

    ax1.set_title("Multi-Class QC Accuracy: 5-Class Macro mIoU", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Cohort 5-Class mIoU (vs. Expert GT)", fontsize=11)
    ax2.set_title("Structural Artifact Fidelity: Tissue Fold IoU", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Tissue Fold IoU (vs. Expert GT)", fontsize=11)
    ax3.set_title("QC Decision Stability: Artifact Macro mIoU", fontsize=12, fontweight="bold")
    ax3.set_ylabel("Artifact Macro mIoU (vs. Uncomp., sup >= 0.05%)", fontsize=11)

    fig.suptitle(
        f"GrandQC-under-Compression Pilot (MPP=1.5, 512x512, n={n_tiles} Stratified Tiles across 4 Organs)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved Plot] {plot_path}", flush=True)


def _plot_blur_hypothesis(
    sum_df: pd.DataFrame,
    n_tiles: int,
    ref_metrics: dict[str, Any],
    plot_path: Path,
    max_plot_bpp: float,
) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(19.5, 5.8), dpi=300)
    curves: dict[str, pd.DataFrame] = {}
    for name, grp in sum_df.groupby("Codec / Model"):
        g = grp.sort_values("Mean bpp").reset_index(drop=True)
        curves[str(name)] = g
        st = CODEC_STYLES.get(str(name), {"color": "#333333", "marker": ".", "label": str(name), "linestyle": "-"})
        ax1.plot(g["Mean bpp"], g["OOF IoU (GT)"], **st, linewidth=1.9, markersize=5.5)
        ax2.plot(g["Mean bpp"], g["FP-Blur [%] (vs Ref)"], **st, linewidth=1.9, markersize=5.5)
        ax3.plot(g["Mean bpp"], g["FP-AnyArt [%] (vs Ref)"], **st, linewidth=1.9, markersize=5.5)

    ax1.axhline(ref_metrics["oof_iou"], color="#222222", linestyle=":", linewidth=1.3, label=f"Uncompressed ({ref_metrics['oof_iou']:.3f})")
    ax2.axhline(0.0, color="#222222", linestyle=":", linewidth=1.3, label="Uncompressed (0.00%)")
    ax3.axhline(0.0, color="#222222", linestyle=":", linewidth=1.3, label="Uncompressed (0.00%)")

    x_right = min(float(sum_df["Mean bpp"].max()) * 1.07, max_plot_bpp) if max_plot_bpp > 0 else float(sum_df["Mean bpp"].max()) * 1.07
    ncol = 2 if len(curves) > 6 else 1

    _safe_set_ylim(ax1, curves, "OOF IoU (GT)", x_right, ref_val=ref_metrics["oof_iou"], clamp_lo=0.0, clamp_hi=1.005)
    _safe_set_ylim(ax2, curves, "FP-Blur [%] (vs Ref)", x_right, ref_val=0.0, clamp_lo=0.0, clamp_hi=100.5)
    _safe_set_ylim(ax3, curves, "FP-AnyArt [%] (vs Ref)", x_right, ref_val=0.0, clamp_lo=0.0, clamp_hi=100.5)

    for ax, loc in ((ax1, "lower right"), (ax2, "upper right"), (ax3, "upper right")):
        ax.set_xlim(0.0, x_right)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.set_xlabel("Bitrate [bpp]", fontsize=11)
        ax.legend(loc=loc, fontsize=8.0, framealpha=0.92, ncol=ncol)

    ax1.set_title("True Blur Detection: Out-of-Focus IoU", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Out-of-Focus IoU (vs. Expert GT)", fontsize=11)
    ax2.set_title("False-Positive Blur Alarm (lower = better)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Clean Tissue Flipped to OOF [%] (vs. Uncomp.)", fontsize=11)
    ax3.set_title("False QC Tissue Rejection (lower = better)", fontsize=12, fontweight="bold")
    ax3.set_ylabel("Clean Tissue Flipped to Any Artifact [%] (vs. Uncomp.)", fontsize=11)

    fig.suptitle(
        f"GrandQC Blur-vs.-Smoothing Analysis (MPP=1.5, 512x512, n={n_tiles} Stratified Tiles)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved Plot] {plot_path}", flush=True)


def run_prototype(
    data_dir: Path,
    out_dir: Path,
    grandqc_ckpt: Path | None,
    tiles_per_organ: int,
    tar_path: Path | None,
    vtm_enc: Path | None,
    vtm_dec: Path | None,
    vtm_cfg: Path | None,
    mlic_root: Path | None,
    mlic_ckpt_dir: Path | None,
    workers: int,
    resume: bool,
    max_plot_bpp: float,
    tcm_root: Path | None = None,
    tcm_ckpt_dir: Path | None = None,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[GrandQC Pilot] Device={device} | CPU workers={workers}", flush=True)
    log_backend_versions()

    eval_imgs, gt_masks, mf_df = prepare_or_load_grandqc_subset(
        data_dir=data_dir, tiles_per_organ=tiles_per_organ, tar_path=tar_path
    )
    n_tiles = len(eval_imgs)

    predictor = GrandQCPredictor(device, checkpoint_path=grandqc_ckpt, cache_dir=data_dir)
    print(f"[GrandQC] Computing uncompressed reference segmentation on {n_tiles} tiles (512x512 @ 1.5 MPP)...", flush=True)
    ref_preds, ref_oof_probs = predictor.predict_batch(eval_imgs, batch_size=16)

    cm_ref_vs_gt = np.zeros((7, 7), dtype=np.int64)
    s1_clean_px_tot = 0
    s1_fp_oof_px_tot = 0
    s1_oof_prob_tot = 0.0
    for i in range(n_tiles):
        cm_ref_vs_gt += confusion_matrix_7x7(gt_masks[i], ref_preds[i])
        if str(mf_df.iloc[i]["stratum"]) == "S1_Clean_Normal":
            m_c1 = gt_masks[i] == 1
            c_px = int(m_c1.sum())
            s1_clean_px_tot += c_px
            s1_fp_oof_px_tot += int(np.logical_and(m_c1, ref_preds[i] == 6).sum())
            s1_oof_prob_tot += float(ref_oof_probs[i][m_c1].sum()) if c_px > 0 else 0.0

    m_ref_gt = metrics_from_cm7(cm_ref_vs_gt, min_support_frac=0.0)
    ref_metrics = {
        "pixel_acc": m_ref_gt["pixel_acc"],
        "binary_qc_dice": m_ref_gt["binary_qc_dice"],
        "miou_5cls": m_ref_gt["miou_all"],
        "miou_4art": m_ref_gt["miou_art"],
        "normal_dice": m_ref_gt["dices"][1],
        "fold_iou": m_ref_gt["ious"][2],
        "oof_iou": m_ref_gt["ious"][6],
        "s1_fp_oof_pct": 100.0 * s1_fp_oof_px_tot / max(1, s1_clean_px_tot),
        "s1_mean_oof_prob": s1_oof_prob_tot / max(1, s1_clean_px_tot),
    }
    print(
        f"[GrandQC] Uncompressed Reference vs. GT: "
        f"Binary QC Dice={ref_metrics['binary_qc_dice']:.4f} | "
        f"5-Cls mIoU={ref_metrics['miou_5cls']:.4f} | 4-Art mIoU={ref_metrics['miou_4art']:.4f} | "
        f"Normal Dice={ref_metrics['normal_dice']:.4f} | Fold IoU={ref_metrics['fold_iou']:.4f} | "
        f"OOF IoU={ref_metrics['oof_iou']:.4f} | S1 FP-Blur={ref_metrics['s1_fp_oof_pct']:.3f}%\n",
        flush=True,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "results_grandqc_prototype_v2.csv"
    cols = [fl.name for fl in fields(GrandQCProtoRow)]
    done = _load_done_settings(csv_path, n_tiles, cols) if resume else set()

    f_mode = "a" if (resume and csv_path.exists() and csv_path.stat().st_size > 0) else "w"
    fh = csv_path.open(f_mode, newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=cols)
    if f_mode == "w":
        writer.writeheader()
        fh.flush()

    def _score_and_flush(
        codec_name: str,
        rate_mode: str,
        setting_id: str,
        target_bpp: float,
        byte_list: Sequence[int],
        rec_all: np.ndarray,
    ) -> None:
        dec_preds, dec_oof_probs = predictor.predict_batch(rec_all, batch_size=16)
        cm_gt_acc = np.zeros((7, 7), dtype=np.int64)
        cm_rf_acc = np.zeros((7, 7), dtype=np.int64)

        for i in range(n_tiles):
            ref_t = eval_imgs[i]
            rec_t = rec_all[i]
            gt_m = gt_masks[i]
            rf_m = ref_preds[i]
            pr_m = dec_preds[i]
            oof_p = dec_oof_probs[i]

            h, w = ref_t.shape[:2]
            bpp = bits_per_pixel(int(byte_list[i]), h, w)
            tol = (abs(bpp - target_bpp) / target_bpp <= RATE_TOLERANCE) if rate_mode == "bisect" else True
            _, _, _, pyuv = psnr_yuv_channels(ref_t, rec_t)

            cm_g = confusion_matrix_7x7(gt_m, pr_m)
            cm_r = confusion_matrix_7x7(rf_m, pr_m)
            cm_gt_acc += cm_g
            cm_rf_acc += cm_r

            val_px = int(cm_g.sum())
            acc_gt = float(np.trace(cm_g) / val_px) if val_px > 0 else float("nan")
            agree_rf = float(np.trace(cm_r) / max(1, int(cm_r.sum())))

            m_gt_c1 = gt_m == 1
            gt_c1_px = int(m_gt_c1.sum())
            gt_c1_fp_oof = int(np.logical_and(m_gt_c1, pr_m == 6).sum())
            gt_c1_oof_sum = float(oof_p[m_gt_c1].sum()) if gt_c1_px > 0 else 0.0

            m_rf_c1 = rf_m == 1
            rf_c1_px = int(m_rf_c1.sum())
            rf_c1_fp_oof = int(np.logical_and(m_rf_c1, pr_m == 6).sum())
            rf_c1_fp_any = int(np.logical_and(m_rf_c1, (pr_m >= 2) & (pr_m <= 6)).sum())
            rf_c1_bg_drop = int(np.logical_and(m_rf_c1, pr_m == 7).sum())
            rf_c1_oof_sum = float(oof_p[m_rf_c1].sum()) if rf_c1_px > 0 else 0.0

            row_meta = mf_df.iloc[i]
            writer.writerow(
                asdict(
                    GrandQCProtoRow(
                        tile_id=str(row_meta["tile_id"]),
                        organ=str(row_meta["organ"]),
                        slide_id=str(row_meta["slide_id"]),
                        stratum=str(row_meta["stratum"]),
                        codec_or_model=codec_name,
                        rate_mode=rate_mode,
                        setting_id=setting_id,
                        target_bpp=float(target_bpp),
                        bpp=float(bpp),
                        within_tolerance=bool(tol),
                        psnr_db=float(psnr_rgb(ref_t, rec_t)),
                        psnr_yuv_db=float(pyuv),
                        ms_ssim=float(ms_ssim_rgb(ref_t, rec_t)),
                        valid_gt_px=val_px,
                        pixel_acc_gt=float(acc_gt),
                        pixel_agree_ref=float(agree_rf),
                        gt_clean_px=gt_c1_px,
                        gt_clean_fp_oof_px=gt_c1_fp_oof,
                        gt_clean_oof_prob_sum=gt_c1_oof_sum,
                        ref_clean_px=rf_c1_px,
                        ref_clean_fp_oof_px=rf_c1_fp_oof,
                        ref_clean_fp_any_art_px=rf_c1_fp_any,
                        ref_clean_bg_dropout_px=rf_c1_bg_drop,
                        ref_clean_oof_prob_sum=rf_c1_oof_sum,
                        cm_gt_49=pack_cm49(cm_g),
                        cm_ref_49=pack_cm49(cm_r),
                    )
                )
            )
        fh.flush()
        done.add((codec_name, setting_id))

        m_g = metrics_from_cm7(cm_gt_acc, min_support_frac=0.0)
        m_r = metrics_from_cm7(cm_rf_acc, min_support_frac=MIN_REF_SUPPORT_FRAC)
        mean_bpp = float(np.mean([bits_per_pixel(int(b), TILE_SIZE, TILE_SIZE) for b in byte_list]))
        fp_blur_rf = 100.0 * float(cm_rf_acc[0, 5]) / max(1, int(cm_rf_acc[0, :].sum()))
        print(
            f"  [Done] {codec_name:<18} {setting_id:<12} mean_bpp={mean_bpp:.3f} | "
            f"BinQC_Dice={m_g['binary_qc_dice']:.4f} | 5Cls_mIoU_GT={m_g['miou_all']:.4f} | "
            f"OOF_IoU_GT={m_g['ious'][6]:.4f} | Art_mIoU_Ref={m_r['miou_art']:.4f} | FP_Blur_Ref={fp_blur_rf:.2f}%",
            flush=True,
        )

    try:
        # Step 1: 5 Conventional Codecs (CPU parallel)
        avail_conv = {c.name for c in build_codecs(jxl_effort=7, verbose=False)}
        active_conv = [c for c in CONV_PROTO_CODECS if c in avail_conv]
        print(f"=== [1/4] Conventional Codecs ({active_conv}, {workers} CPU workers) ===", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            for cname in active_conv:
                for tbpp in DEFAULT_PROTO_TARGETS:
                    sid = f"target_{tbpp:.2f}"
                    if (cname, sid) in done:
                        print(f"  [Skip] {cname} {sid} already complete.")
                        continue
                    tasks = [(idx, eval_imgs[idx], cname, tbpp, 7) for idx in range(n_tiles)]
                    rec_all = np.empty_like(eval_imgs)
                    byte_list = [0] * n_tiles
                    for idx, nb, dec in pool.map(_conv_worker, tasks, chunksize=4):
                        byte_list[idx] = nb
                        rec_all[idx] = dec
                    _score_and_flush(cname, "bisect", sid, tbpp, byte_list, rec_all)

        # Optional VTM All-Intra (if explicitly passed)
        if vtm_enc and vtm_dec and vtm_cfg and vtm_enc.exists() and vtm_dec.exists():
            print(f"\n=== [Opt] VTM All-Intra (QPs {DEFAULT_PROTO_VTM_QPS}, {workers} CPU workers) ===", flush=True)
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
                for qp in DEFAULT_PROTO_VTM_QPS:
                    sid = f"qp_{qp}"
                    if ("VTM All-Intra", sid) in done:
                        print(f"  [Skip] VTM All-Intra {sid} already complete.")
                        continue
                    tasks = [(idx, eval_imgs[idx], vtm_enc, vtm_dec, vtm_cfg, qp) for idx in range(n_tiles)]
                    rec_all = np.empty_like(eval_imgs)
                    byte_list = [0] * n_tiles
                    for idx, nb, dec in pool.map(_vtm_worker, tasks, chunksize=2):
                        byte_list[idx] = nb
                        rec_all[idx] = dec
                    _score_and_flush("VTM All-Intra", "fixed_qp", sid, float(qp), byte_list, rec_all)

        # Step 2: CompressAI cheng2020-attn (GPU)
        print(f"\n=== [2/4] CompressAI cheng2020-attn (q in {DEFAULT_PROTO_NEURAL_QS}) ===", flush=True)
        for q in DEFAULT_PROTO_NEURAL_QS:
            sid = f"q_{q}"
            if ("cheng2020-attn", sid) in done:
                print(f"  [Skip] cheng2020-attn {sid} already complete.")
                continue
            model = load_model("cheng2020-attn", q, "mse", device)
            rec_all = np.empty_like(eval_imgs)
            byte_list = []
            for idx, tile in enumerate(eval_imgs):
                x, hw = pad_to_multiple(tile_to_tensor(tile))
                nb, x_hat, _, _ = real_coding(model, x, hw)
                byte_list.append(nb)
                rec_all[idx] = tensor_to_tile(x_hat)
            del model
            torch.cuda.empty_cache()
            _score_and_flush("cheng2020-attn", "neural_q", sid, float(q), byte_list, rec_all)

        # Step 3: MLIC++ (GPU)
        if mlic_root and mlic_ckpt_dir and mlic_root.exists() and mlic_ckpt_dir.exists():
            print(f"\n=== [3/4] MLIC++ (q in {DEFAULT_PROTO_NEURAL_QS}) ===", flush=True)
            for q in DEFAULT_PROTO_NEURAL_QS:
                sid = f"mlicpp_q{q}"
                ckpt_p = mlic_ckpt_dir / f"mlicpp_mse_q{q}.pth.tar"
                if ("MLIC++", sid) in done:
                    print(f"  [Skip] MLIC++ {sid} already complete.")
                    continue
                if not ckpt_p.exists():
                    print(f"  [Warn] Missing MLIC++ checkpoint {ckpt_p} -> skipping {sid}.")
                    continue
                byte_list, rec_all = _encode_mlicpp_batch(eval_imgs, mlic_root, ckpt_p, device)
                _score_and_flush("MLIC++", "neural_q", sid, float(q), byte_list, rec_all)

        # Step 4: LIC-TCM (GPU, all 6 MSE quality levels q1..q6)
        if tcm_root and tcm_ckpt_dir and tcm_root.exists() and tcm_ckpt_dir.exists():
            print(f"\n=== [4/4] LIC-TCM (q in {DEFAULT_LICTCM_QS}) ===", flush=True)
            for q in DEFAULT_LICTCM_QS:
                sid = f"lictcm_q{q}"
                ckpt_p = tcm_ckpt_dir / f"lictcm_mse_q{q}.pth.tar"
                if ("LIC-TCM", sid) in done:
                    print(f"  [Skip] LIC-TCM {sid} already complete.")
                    continue
                if not ckpt_p.exists():
                    print(f"  [Warn] Missing LIC-TCM checkpoint {ckpt_p} -> skipping {sid}.")
                    continue
                byte_list, rec_all = encode_lictcm_batch(eval_imgs, tcm_root, ckpt_p, device)
                _score_and_flush("LIC-TCM", "neural_q", sid, float(q), byte_list, rec_all)

    finally:
        fh.close()

    _aggregate_and_plot(csv_path, out_dir, ref_metrics, max_plot_bpp=max_plot_bpp)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Colab GPU GrandQC-under-Compression Pilot (MPP=1.5, 512x512).")
    p.add_argument("--data-dir", type=Path, required=True, help="Directory to cache stratified GrandQC MPP15 subset & weights")
    p.add_argument("--out-dir", type=Path, default=Path("results_grandqc_proto"))
    p.add_argument("--grandqc-ckpt", type=Path, default=None, help="Optional explicit path to GrandQC_MPP15.pth")
    p.add_argument("--tiles-per-organ", type=int, default=24, help="Tiles per organ (4 organs -> default 24x4 = 96 tiles)")
    p.add_argument("--tar-path", type=Path, default=None, help="Optional local path to MPP15.tar")
    p.add_argument("--smoke-test", action="store_true", help="Run full 96-tile GrandQC sanity check only")
    p.add_argument("--vtm-enc", type=Path, default=None)
    p.add_argument("--vtm-dec", type=Path, default=None)
    p.add_argument("--vtm-cfg", type=Path, default=None)
    p.add_argument("--mlic-root", type=Path, default=None)
    p.add_argument("--mlic-ckpt-dir", type=Path, default=None)
    p.add_argument("--tcm-root", type=Path, default=None)
    p.add_argument("--tcm-ckpt-dir", type=Path, default=None)
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 2))
    p.add_argument("--max-plot-bpp", type=float, default=1.35)
    p.add_argument("--no-resume", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.smoke_test:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        run_smoke_test(
            data_dir=args.data_dir,
            device=dev,
            grandqc_ckpt=args.grandqc_ckpt,
            tiles_per_organ=args.tiles_per_organ,
            tar_path=args.tar_path,
        )
    else:
        run_prototype(
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            grandqc_ckpt=args.grandqc_ckpt,
            tiles_per_organ=args.tiles_per_organ,
            tar_path=args.tar_path,
            vtm_enc=args.vtm_enc,
            vtm_dec=args.vtm_dec,
            vtm_cfg=args.vtm_cfg,
            mlic_root=args.mlic_root,
            mlic_ckpt_dir=args.mlic_ckpt_dir,
            workers=args.workers,
            resume=not args.no_resume,
            max_plot_bpp=args.max_plot_bpp,
            tcm_root=args.tcm_root,
            tcm_ckpt_dir=args.tcm_ckpt_dir,
        )
