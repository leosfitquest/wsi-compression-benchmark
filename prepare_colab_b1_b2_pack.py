"""
prepare_colab_b1_b2_pack.py
---------------------------
Packs a compact (~20-25 MB), lossless uint8/uint16 bundle (`colab_bundle_b1_b2.zip`)
for the Colab GPU Downstream AI Prototype (Track B1 + Track B2) from already
extracted local datasets:

1. Track B1 (CAMELYON16 Tumor Classification):
   - Enforces a STRICT SLIDE-DISJOINT split (`train` slides vs. `eval` slides)
     so zero same-slide stain correlation leaks between Linear-Probe training
     and compressed-tile evaluation.
   - Balanced 50/50 Tumor vs. Normal in both `train` (up to 200 tiles) and
     `eval` (up to 100 tiles).

2. Track B2 (PanNuke Fold 3 Nuclei Instance Segmentation & 5-Class Typing):
   - PanNuke Fold 3 is the official held-out test fold for `hovernet_fast-pannuke`
     (which was trained on Folds 1 & 2).
   - Samples 4 nuclei-containing tissue tiles per organ across all 19 organs
     (`n = 76` tiles, random `seed=42`, avoiding top-density bias).
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


def _sample_stratified(df: pd.DataFrame, group_col: str, n_total: int, seed: int) -> pd.DataFrame:
    if len(df) <= n_total:
        return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    groups = sorted(df[group_col].astype(str).unique())
    base = n_total // len(groups)
    rem = n_total % len(groups)
    chosen_parts: list[pd.DataFrame] = []
    leftover_parts: list[pd.DataFrame] = []
    for idx, g in enumerate(groups):
        sub = df[df[group_col].astype(str) == g]
        want = base + (1 if idx < rem else 0)
        take = min(want, len(sub))
        perm = rng.permutation(len(sub))
        chosen_parts.append(sub.iloc[perm[:take]])
        if take < len(sub):
            leftover_parts.append(sub.iloc[perm[take:]])
    chosen = pd.concat(chosen_parts, ignore_index=True)
    if len(chosen) < n_total and leftover_parts:
        need = n_total - len(chosen)
        pool = pd.concat(leftover_parts, ignore_index=True)
        extra_idx = rng.permutation(len(pool))[:need]
        chosen = pd.concat([chosen, pool.iloc[extra_idx]], ignore_index=True)
    return chosen.reset_index(drop=True)


def build_b1_b2_pack(
    out_dir: Path,
    zip_path: Path,
    b1_train_per_class: int = 100,
    b1_eval_per_class: int = 50,
    b2_per_organ: int = 4,
    seed: int = 42,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Track B1: Slide-Disjoint CAMELYON16 Split
    # ------------------------------------------------------------------
    b1_mf_src = pd.read_csv("results/curated_v1/manifest_track_b1_tumor.csv")
    b1_imgs_list: list[np.ndarray] = [np.load("camelyon_data/b1_tiles_u8.npy", mmap_mode="r")]

    # Note: tumor_002 in CAMELYON16 is a tiny micrometastasis (only 4 grid tiles >=30% overlap).
    # Top up held-out tumor slides with tumor_091 (521 MB WSI, ~735 tumor tiles) once and cache locally.
    extra_npy = Path("camelyon_data/b1_extra_tumor_091_u8.npy")
    extra_csv = Path("camelyon_data/b1_extra_tumor_091.csv")
    if (b1_mf_src[b1_mf_src["slide_id"] != "tumor_001"]["label"] == 1).sum() < b1_eval_per_class:
        if not (extra_npy.exists() and extra_csv.exists()):
            from prepare_track_b1_camelyon import (
                _build_slide_urls,
                _discover_s3_keys,
                _download_file,
                extract_tumor_tiles_from_slide,
                measure_8x8_blockiness,
            )

            sid_extra = "tumor_091"
            xml_p = Path("camelyon_data/lesion_annotations") / f"{sid_extra}.xml"
            tif_p = Path("camelyon_data/wsi_tmp") / f"{sid_extra}.tif"
            if not tif_p.exists():
                s3_keys = _discover_s3_keys()
                _download_file(_build_slide_urls(sid_extra, is_tumor=True, s3_keys=s3_keys), tif_p)
            extracted = extract_tumor_tiles_from_slide(
                tif_p, xml_p, sid_extra, max_tiles=80, min_tumor_overlap=0.30, seed=seed
            )
            tif_p.unlink(missing_ok=True)
            ex_stack = np.stack([t[4] for t in extracted], axis=0).astype(np.uint8)
            np.save(extra_npy, ex_stack)
            base_offset = int(len(b1_imgs_list[0]))
            ex_rows = [
                {
                    "tile_id": tid,
                    "tile_idx": base_offset + i,
                    "track": "B1",
                    "slide_id": s_id,
                    "label": 1,
                    "class_name": "tumor",
                    "level0_x": x0,
                    "level0_y": y0,
                    "h_ratio": 0.0,
                    "blockiness_8x8": round(measure_8x8_blockiness(patch), 4),
                    "is_fast_subset": True,
                }
                for i, (tid, s_id, x0, y0, patch) in enumerate(extracted)
            ]
            pd.DataFrame(ex_rows).to_csv(extra_csv, index=False)

        ex_df = pd.read_csv(extra_csv)
        ex_imgs = np.load(extra_npy, mmap_mode="r")
        ex_df["tile_idx"] = np.arange(len(b1_imgs_list[0]), len(b1_imgs_list[0]) + len(ex_imgs), dtype=np.int32)
        b1_mf_src = pd.concat([b1_mf_src, ex_df], ignore_index=True)
        b1_imgs_list.append(ex_imgs)

    def _get_b1_tile(idx: int) -> np.ndarray:
        n0 = len(b1_imgs_list[0])
        if idx < n0:
            return np.asarray(b1_imgs_list[0][idx], dtype=np.uint8)
        return np.asarray(b1_imgs_list[1][idx - n0], dtype=np.uint8)

    tum_slides = sorted(b1_mf_src[b1_mf_src["label"] == 1]["slide_id"].astype(str).unique())
    nrm_slides = sorted(b1_mf_src[b1_mf_src["label"] == 0]["slide_id"].astype(str).unique())
    if len(tum_slides) < 2 or len(nrm_slides) < 2:
        raise RuntimeError(
            f"Slide-disjoint split requires >=2 tumor and >=2 normal slides; found tumor={tum_slides}, normal={nrm_slides}"
        )

    # Slide-Set A (train): tumor_001 + normal_001 | Slide-Set B (eval): remaining slides (e.g. tumor_002, tumor_091 + normal_002)
    train_slides = {tum_slides[0], nrm_slides[0]}
    eval_slides = set(tum_slides[1:] + nrm_slides[1:])
    assert train_slides.isdisjoint(eval_slides), "Slide leakage detected between train and eval!"

    tr_pool = b1_mf_src[b1_mf_src["slide_id"].astype(str).isin(train_slides)]
    ev_pool = b1_mf_src[b1_mf_src["slide_id"].astype(str).isin(eval_slides)]

    n_tr_cls = min(
        b1_train_per_class,
        int((tr_pool["label"] == 1).sum()),
        int((tr_pool["label"] == 0).sum()),
    )
    n_ev_cls = min(
        b1_eval_per_class,
        int((ev_pool["label"] == 1).sum()),
        int((ev_pool["label"] == 0).sum()),
    )

    tr_pos = _sample_stratified(tr_pool[tr_pool["label"] == 1], "slide_id", n_tr_cls, seed=seed)
    tr_neg = _sample_stratified(tr_pool[tr_pool["label"] == 0], "slide_id", n_tr_cls, seed=seed + 1)
    ev_pos = _sample_stratified(ev_pool[ev_pool["label"] == 1], "slide_id", n_ev_cls, seed=seed + 2)
    ev_neg = _sample_stratified(ev_pool[ev_pool["label"] == 0], "slide_id", n_ev_cls, seed=seed + 3)

    tr_df = pd.concat([tr_pos, tr_neg], ignore_index=True)
    tr_df["split"] = "train"
    ev_df = pd.concat([ev_pos, ev_neg], ignore_index=True)
    ev_df["split"] = "eval"

    b1_pack_df = pd.concat([tr_df, ev_df], ignore_index=True)
    assert set(b1_pack_df[b1_pack_df["split"] == "train"]["slide_id"]).isdisjoint(
        set(b1_pack_df[b1_pack_df["split"] == "eval"]["slide_id"])
    )

    b1_stack = np.empty((len(b1_pack_df), 256, 256, 3), dtype=np.uint8)
    for new_i, src_idx in enumerate(b1_pack_df["tile_idx"].astype(int)):
        b1_stack[new_i] = _get_b1_tile(src_idx)
    b1_pack_df["src_tile_idx"] = b1_pack_df["tile_idx"].astype(int)
    b1_pack_df["pack_idx"] = np.arange(len(b1_pack_df), dtype=np.int32)

    b1_cols = ["tile_id", "pack_idx", "src_tile_idx", "split", "slide_id", "label", "class_name", "blockiness_8x8"]
    b1_cols = [c for c in b1_cols if c in b1_pack_df.columns]
    b1_mf_out = out_dir / "manifest_b1_proto.csv"
    b1_npy_out = out_dir / "b1_proto_tiles_u8.npy"
    b1_pack_df[b1_cols].to_csv(b1_mf_out, index=False)
    np.save(b1_npy_out, b1_stack)

    print("=== [Track B1] CAMELYON16 Slide-Disjoint Split Overview ===")
    b1_summary = (
        b1_pack_df.groupby(["split", "slide_id", "label", "class_name"], sort=True)
        .size()
        .reset_index(name="N_Tiles")
    )
    print(b1_summary.to_string(index=False))
    print(
        f"-> B1 Total: train={int((b1_pack_df['split'] == 'train').sum())} (uncompressed probe fit only) | "
        f"eval={int((b1_pack_df['split'] == 'eval').sum())} (compressed benchmark) | "
        f"disjoint_slides_verified=True\n"
    )

    # ------------------------------------------------------------------
    # 2. Track B2: Stratified 19-Organ PanNuke Fold-3 Subset
    # ------------------------------------------------------------------
    b2_mf_src = pd.read_csv("results/curated_v1/manifest_track_b2_pannuke.csv")
    b2_imgs_src = np.load("pannuke_fold3/images_u8.npy", mmap_mode="r")
    b2_masks_src = np.load("pannuke_fold3/masks_u16.npz")["masks"]

    rng = np.random.default_rng(seed)
    b2_chosen_parts: list[pd.DataFrame] = []
    for organ, grp in sorted(b2_mf_src.groupby("organ")):
        # Prefer nuclei-containing tissue tiles (>=3 nuclei & >=40% non-white pixels), fallback to >=1 nucleus
        strict_keep = []
        fallback_keep = []
        for _, r in grp.iterrows():
            tot_n = int(r["total_nuclei"])
            arr_chk = np.asarray(b2_imgs_src[int(r["tile_idx"])], dtype=np.uint8)
            t_frac = float(np.mean(arr_chk.mean(axis=-1) < 225.0))
            strict_keep.append(tot_n >= 3 and t_frac >= 0.40)
            fallback_keep.append(tot_n >= 1)

        cand = grp[strict_keep]
        if len(cand) < b2_per_organ:
            cand = grp[fallback_keep]
        if len(cand) < b2_per_organ:
            cand = grp
        perm = rng.permutation(len(cand))[: min(b2_per_organ, len(cand))]
        b2_chosen_parts.append(cand.iloc[perm])

    b2_pack_df = pd.concat(b2_chosen_parts, ignore_index=True)
    b2_tiles_stack = np.empty((len(b2_pack_df), 256, 256, 3), dtype=np.uint8)
    b2_masks_stack = np.empty((len(b2_pack_df), 256, 256, 5), dtype=np.uint16)

    for new_i, src_idx in enumerate(b2_pack_df["tile_idx"].astype(int)):
        b2_tiles_stack[new_i] = np.asarray(b2_imgs_src[src_idx], dtype=np.uint8)
        b2_masks_stack[new_i] = np.asarray(b2_masks_src[src_idx], dtype=np.uint16)

    b2_pack_df["src_tile_idx"] = b2_pack_df["tile_idx"].astype(int)
    b2_pack_df["pack_idx"] = np.arange(len(b2_pack_df), dtype=np.int32)

    b2_mf_out = out_dir / "manifest_b2_proto.csv"
    b2_npy_out = out_dir / "b2_proto_tiles_u8.npy"
    b2_npz_out = out_dir / "b2_proto_masks_u16.npz"
    b2_pack_df.to_csv(b2_mf_out, index=False)
    np.save(b2_npy_out, b2_tiles_stack)
    np.savez_compressed(b2_npz_out, masks=b2_masks_stack)

    print("=== [Track B2] PanNuke Fold 3 (Held-Out Test Fold) 19-Organ Overview ===")
    b2_summary = (
        b2_pack_df.groupby("organ", sort=True)
        .agg(
            N_Tiles=("tile_id", "count"),
            Total_Nuclei=("total_nuclei", "sum"),
            Mean_Nuclei=("total_nuclei", "mean"),
            Mean_Area_Frac=("nuclei_area_fraction", "mean"),
        )
        .reset_index()
    )
    b2_summary["Mean_Nuclei"] = b2_summary["Mean_Nuclei"].round(1)
    b2_summary["Mean_Area_Frac"] = b2_summary["Mean_Area_Frac"].round(3)
    print(b2_summary.to_string(index=False))
    print(
        f"-> B2 Total: {len(b2_pack_df)} tiles across {b2_pack_df['organ'].nunique()} organs | "
        f"Total GT nuclei instances: {int(b2_pack_df['total_nuclei'].sum())}\n"
    )

    # ------------------------------------------------------------------
    # 3. Create single upload ZIP
    # ------------------------------------------------------------------
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fpath in (b1_mf_out, b1_npy_out, b2_mf_out, b2_npy_out, b2_npz_out):
            zf.write(fpath, arcname=f"b1_b2_proto/{fpath.name}")

    print(f"[PACK OK] ZIP ready for Google Drive upload: {zip_path.resolve()} ({zip_path.stat().st_size / (1024 * 1024):.2f} MB)")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build compact slide-disjoint Track B1 + B2 Colab prototype bundle.")
    p.add_argument("--out-dir", type=Path, default=Path("tiles_b1_b2_proto"))
    p.add_argument("--zip-out", type=Path, default=Path("colab_bundle_b1_b2.zip"))
    p.add_argument("--b1-train-per-class", type=int, default=100)
    p.add_argument("--b1-eval-per-class", type=int, default=50)
    p.add_argument("--b2-per-organ", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_b1_b2_pack(
        out_dir=args.out_dir,
        zip_path=args.zip_out,
        b1_train_per_class=args.b1_train_per_class,
        b1_eval_per_class=args.b1_eval_per_class,
        b2_per_organ=args.b2_per_organ,
        seed=args.seed,
    )
