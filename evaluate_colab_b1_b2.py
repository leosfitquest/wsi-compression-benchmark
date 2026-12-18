"""
evaluate_colab_b1_b2.py
-----------------------
Lean Single-Env Colab GPU Prototype for Downstream Pathology AI Evaluation
following Fischer et al. (MICCAI MLMI 2023, LNCS 14349 / arXiv:2412.13137):

- Track B1 (CAMELYON16 Tumor Classification):
  * Strict slide-disjoint split (`train` slides vs. `eval` slides).
  * Official `owkin/phikon` (`AutoImageProcessor` + `AutoModel`) 768-D embeddings.
  * Balanced L2-regularized Logistic Linear Probe fitted EXCLUSIVELY on
    uncompressed `train` tiles; evaluated on compressed `eval` tiles.
  * Metrics: `AUROC`, `Delta AUROC`, `Decision Match [%]`, `Phikon Feature CosSim`.

- Track B2 (PanNuke Fold 3 Nuclei Instance Segmentation & 5-Class Typing):
  * Official `hovernet_fast-pannuke` PyTorch weights via `hovernet_pannuke.py`
    (48px reflect-pad -> 352x352 -> 260x260 watershed -> [2:258, 2:258] exact 256x256).
  * PanNuke Fold 3 is the official held-out test fold (zero train/test leakage).
  * Metrics: `bPQ (vs GT)`, `5-Class mPQ (vs GT)`, `Dice (vs GT)`,
    `bPQ (vs Uncompressed Ref)`, and `Phikon Feature CosSim`.

- 8 Single-Env Codecs x 5 Operating Points (0.12 .. 1.00 bpp):
  * Conventional (5): `JPEG 4:4:4`, `JPEG 4:2:0`, `JPEG 2000`, `JPEG XL`, `AVIF`
  * Video Intra (1):  `VTM All-Intra` (cached static binaries, QPs 42,37,32,27,22)
  * Learned (2):      `cheng2020-attn` & `MLIC++` (q in 1,2,3,4,6)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import io
import os
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import pearsonr, spearmanr

from benchmark_compressai import load_model, pad_to_multiple, real_coding, tensor_to_tile, tile_to_tensor
from benchmark_conventional import RATE_TOLERANCE, build_codecs, log_backend_versions, match_target_bpp
from benchmark_video_intra import encode_decode_tile_video_intra
from hovernet_pannuke import HoVerNetPanNukePredictor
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

DEFAULT_PROTO_TARGETS = (0.12, 0.25, 0.35, 0.50, 1.00)
DEFAULT_PROTO_VTM_QPS = (42, 37, 32, 27, 22)
DEFAULT_PROTO_NEURAL_QS = (1, 2, 3, 4, 5, 6)
CONV_PROTO_CODECS = ("JPEG 4:4:4", "JPEG 4:2:0", "JPEG 2000", "JPEG XL", "AVIF")


@dataclass(frozen=True)
class B1ProtoRow:
    tile_id: str
    slide_id: str
    label: int
    class_name: str
    codec_or_model: str
    rate_mode: str
    setting_id: str
    target_bpp: float
    bpp: float
    within_tolerance: bool
    psnr_db: float
    psnr_yuv_db: float
    ms_ssim: float
    phikon_cos_sim: float
    prob_ref: float
    prob_dec: float
    abs_prob_drift: float
    decision_match: int


@dataclass(frozen=True)
class B2ProtoRow:
    tile_id: str
    organ: str
    codec_or_model: str
    rate_mode: str
    setting_id: str
    target_bpp: float
    bpp: float
    within_tolerance: bool
    psnr_db: float
    psnr_yuv_db: float
    ms_ssim: float
    phikon_cos_sim: float
    dice_gt: float
    bpq_gt: float
    mpq_tile_gt: float
    dice_vs_ref: float
    bpq_vs_ref: float
    bin_stats_gt: str
    c0_stats_gt: str
    c1_stats_gt: str
    c2_stats_gt: str
    c3_stats_gt: str
    c4_stats_gt: str


# ---------------------------------------------------------------------------
# Metrics: Disjoint GT Merging & Panoptic Quality (TP, FP, FN, IoU_sum)
# ---------------------------------------------------------------------------


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney-U AUROC (local copy; avoids openslide/pydicom import chain)."""
    y_t = np.asarray(y_true, dtype=np.int32)
    y_s = np.asarray(y_score, dtype=np.float64)
    pos, neg = y_s[y_t == 1], y_s[y_t == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def merge_5ch_gt_instances(gt_5ch: np.ndarray) -> np.ndarray:
    """Merges per-channel (1..K_c) PanNuke GT masks into unique tile-wide IDs (1..K_tot)."""
    merged = np.zeros(gt_5ch.shape[:2], dtype=np.int32)
    offset = 0
    for c in range(5):
        ch = gt_5ch[..., c].astype(np.int32)
        m = ch > 0
        if np.any(m):
            merged[m] = ch[m] + offset
            offset = int(merged.max())
    return merged


def compute_dice(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    inter = float(np.logical_and(mask_a, mask_b).sum())
    tot = float(mask_a.sum() + mask_b.sum())
    return (2.0 * inter / tot) if tot > 0.0 else 1.0


def pq_counts(inst_true: np.ndarray, inst_pred: np.ndarray) -> tuple[int, int, int, float]:
    """Exact IoU > 0.5 instance matching returning (tp, fp, fn, iou_sum)."""
    u_t, t_inv = np.unique(inst_true, return_inverse=True)
    u_p, p_inv = np.unique(inst_pred, return_inverse=True)
    t_map = t_inv.reshape(inst_true.shape) + (1 if u_t[0] != 0 else 0)
    p_map = p_inv.reshape(inst_pred.shape) + (1 if u_p[0] != 0 else 0)

    n_true = int(t_map.max())
    n_pred = int(p_map.max())
    if n_true == 0 or n_pred == 0:
        return 0, n_pred, n_true, 0.0

    t_areas = np.bincount(t_map.ravel())[1:]
    p_areas = np.bincount(p_map.ravel())[1:]
    fg = (t_map > 0) & (p_map > 0)
    if not np.any(fg):
        return 0, n_pred, n_true, 0.0

    pairs = t_map[fg].astype(np.int64) * (n_pred + 1) + p_map[fg].astype(np.int64)
    uniq_pairs, inter_counts = np.unique(pairs, return_counts=True)

    tp = 0
    iou_sum = 0.0
    matched_t: set[int] = set()
    matched_p: set[int] = set()
    for pair_val, inter in zip(uniq_pairs, inter_counts):
        t_id = int(pair_val // (n_pred + 1))
        p_id = int(pair_val % (n_pred + 1))
        union = float(t_areas[t_id - 1] + p_areas[p_id - 1] - inter)
        iou = float(inter) / union
        if iou > 0.5 and t_id not in matched_t and p_id not in matched_p:
            tp += 1
            iou_sum += iou
            matched_t.add(t_id)
            matched_p.add(p_id)

    return tp, n_pred - tp, n_true - tp, iou_sum


def pq_from_counts(tp: int, fp: int, fn: int, iou_sum: float) -> float:
    if tp == 0 and fp == 0 and fn == 0:
        return 1.0
    denom = tp + 0.5 * fp + 0.5 * fn
    return float(iou_sum / denom) if denom > 0.0 else 0.0


def _pack_stats(stats: tuple[int, int, int, float]) -> str:
    return f"{stats[0]}:{stats[1]}:{stats[2]}:{stats[3]:.6f}"


def _unpack_stats(s: str) -> tuple[int, int, int, float]:
    p = s.split(":")
    return int(p[0]), int(p[1]), int(p[2]), float(p[3])


# ---------------------------------------------------------------------------
# Pretrained Pathology Backbone (`owkin/phikon`) & Slide-Disjoint Probe
# ---------------------------------------------------------------------------


class PhikonEmbedder:
    """Official `owkin/phikon` ViT-B/16 pathology foundation embedder via `AutoImageProcessor`."""

    def __init__(self, device: torch.device, model_id: str = "owkin/phikon") -> None:
        from transformers import AutoImageProcessor, AutoModel

        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id, add_pooling_layer=False).eval().to(device)

    @torch.inference_mode()
    def embed_batch(self, tiles_u8: Sequence[np.ndarray] | np.ndarray, batch_size: int = 32) -> np.ndarray:
        arr = np.asarray(tiles_u8, dtype=np.uint8)
        if arr.ndim == 3:
            arr = arr[None, ...]
        parts: list[np.ndarray] = []
        for start in range(0, len(arr), batch_size):
            pil_batch = [Image.fromarray(t) for t in arr[start : start + batch_size]]
            inputs = self.processor(images=pil_batch, return_tensors="pt")
            pv = inputs["pixel_values"].to(self.device)
            cls_tok = self.model(pixel_values=pv).last_hidden_state[:, 0, :]
            cls_norm = F.normalize(cls_tok, p=2, dim=-1)
            parts.append(cls_norm.cpu().numpy().astype(np.float64))
        return np.concatenate(parts, axis=0)


class BalancedLogisticLinearProbe:
    """Balanced L2-regularized Logistic Regression fitted strictly on uncompressed train slides."""

    def __init__(self, l2_reg: float = 0.05) -> None:
        self.l2_reg = l2_reg
        self.w: np.ndarray | None = None
        self.b: float = 0.0

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        x = np.asarray(x_train, dtype=np.float64)
        y = np.asarray(y_train, dtype=np.float64)
        n, d = x.shape
        n_pos = max(1.0, float(np.sum(y == 1)))
        n_neg = max(1.0, float(np.sum(y == 0)))
        sw = np.where(y == 1, 0.5 * n / n_pos, 0.5 * n / n_neg)

        def _loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            w = theta[:-1]
            b = float(theta[-1])
            z = x @ w + b
            p = expit(z)
            ce = np.logaddexp(0.0, z) - y * z
            loss = float(np.mean(sw * ce) + 0.5 * self.l2_reg * np.sum(w * w))
            dz = sw * (p - y) / float(n)
            gw = x.T @ dz + self.l2_reg * w
            gb = float(np.sum(dz))
            return loss, np.append(gw, gb)

        res = minimize(_loss_and_grad, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B")
        self.w = res.x[:-1]
        self.b = float(res.x[-1])

    def predict_proba(self, x_eval: np.ndarray) -> np.ndarray:
        assert self.w is not None
        return expit(np.asarray(x_eval, dtype=np.float64) @ self.w + self.b)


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


def run_smoke_test(data_dir: Path, device: torch.device) -> None:
    print(f"=== [Smoke-Test] owkin/phikon + hovernet_fast-pannuke on {device} ===", flush=True)
    b1_tiles = np.load(data_dir / "b1_proto_tiles_u8.npy", mmap_mode="r")
    b2_mf = pd.read_csv(data_dir / "manifest_b2_proto.csv")
    b2_tiles = np.load(data_dir / "b2_proto_tiles_u8.npy", mmap_mode="r")
    b2_masks = np.load(data_dir / "b2_proto_masks_u16.npz")["masks"]

    phikon = PhikonEmbedder(device)
    emb = phikon.embed_batch(np.asarray(b1_tiles[:2], dtype=np.uint8))
    norms = np.linalg.norm(emb, axis=-1)
    assert emb.shape == (2, 768) and np.allclose(norms, 1.0, atol=1e-4), f"Unexpected Phikon shape/norms: {emb.shape}, {norms}"
    print(f"[OK] owkin/phikon AutoImageProcessor + ViT-B/16 verified: shape={emb.shape}, cos(t0,t1)={float(np.sum(emb[0]*emb[1])):.4f}")

    top2 = b2_mf.sort_values("total_nuclei", ascending=False).head(2)
    idx2 = top2["pack_idx"].astype(int).to_numpy()
    sample_tiles = np.asarray(b2_tiles[idx2], dtype=np.uint8)
    hover = HoVerNetPanNukePredictor(device)
    preds = hover.predict_batch_256(sample_tiles)

    dices, bpqs = [], []
    for k, p_idx in enumerate(idx2):
        pred_bin, _ = preds[k]
        assert pred_bin.shape == (256, 256), f"Expected (256, 256) HoVer-Net mask, got {pred_bin.shape}"
        gt_bin = merge_5ch_gt_instances(b2_masks[p_idx])
        d_val = compute_dice(gt_bin > 0, pred_bin > 0)
        b_val = pq_from_counts(*pq_counts(gt_bin, pred_bin))
        dices.append(d_val)
        bpqs.append(b_val)
        print(
            f"  [B2 Tile {k+1}] {top2.iloc[k]['tile_id']} ({top2.iloc[k]['organ']}): "
            f"GT_nuclei={len(np.unique(gt_bin)) - 1} | Pred_nuclei={len(np.unique(pred_bin)) - 1} | Dice_GT={d_val:.3f} | bPQ_GT={b_val:.3f}"
        )

    if float(np.mean(dices)) < 0.55 or float(np.mean(bpqs)) < 0.35:
        raise RuntimeError(f"HoVer-Net GT alignment sanity check failed: Dice={dices}, bPQ={bpqs}")
    print("[SMOKE-TEST OK] Both pretrained pathology models & 256x256 alignment verified!\n", flush=True)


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
    b1_csv: Path,
    b2_csv: Path,
    out_dir: Path,
    ref_auroc: float,
    ref_b2_metrics: dict[str, float],
    max_plot_bpp: float = 1.35,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df1 = pd.read_csv(b1_csv)
    df2 = pd.read_csv(b2_csv)

    # Filter bisected conventional codecs that miss target bitrate by >15%
    def _filter_tol(df: pd.DataFrame) -> pd.DataFrame:
        kept = []
        for (_, _), grp in df.groupby(["codec_or_model", "setting_id"]):
            mode = str(grp["rate_mode"].iloc[0])
            if mode == "bisect":
                tbpp = float(grp["target_bpp"].iloc[0])
                mbpp = float(grp["bpp"].mean())
                if tbpp > 0 and abs(mbpp - tbpp) / tbpp > 0.15:
                    continue
            kept.append(grp)
        return pd.concat(kept, ignore_index=True) if kept else df

    df1_v = _filter_tol(df1)
    df2_v = _filter_tol(df2)

    # 1. Track B1 Summary
    b1_rows = []
    for (codec, sid), grp in df1_v.groupby(["codec_or_model", "setting_id"]):
        auroc_val = compute_auroc(grp["label"].to_numpy(), grp["prob_dec"].to_numpy())
        b1_rows.append(
            {
                "Codec / Model": str(codec),
                "Setting": str(sid),
                "Mean bpp": round(float(grp["bpp"].mean()), 3),
                "RGB-PSNR [dB]": round(float(grp["psnr_db"].mean()), 2),
                "YUV-PSNR [dB]": round(float(grp["psnr_yuv_db"].mean()), 2),
                "MS-SSIM": round(float(grp["ms_ssim"].mean()), 4),
                "Phikon CosSim": round(float(grp["phikon_cos_sim"].mean()), 4),
                "Decision Match [%]": round(100.0 * float(grp["decision_match"].mean()), 2),
                "AUROC": round(auroc_val, 4),
                "Delta AUROC": round(auroc_val - ref_auroc, 4),
            }
        )
    sum_b1 = pd.DataFrame(b1_rows).sort_values(["Codec / Model", "Mean bpp"])
    sum_b1.to_csv(out_dir / "summary_b1_prototype.csv", index=False)

    # 2. Track B2 Summary (Cohort-Accumulated Official PanNuke bPQ & 5-Class mPQ)
    b2_rows = []
    for (codec, sid), grp in df2_v.groupby(["codec_or_model", "setting_id"]):
        tp_b = fp_b = fn_b = 0
        iou_b = 0.0
        for s in grp["bin_stats_gt"]:
            t, fp, fn, io_s = _unpack_stats(str(s))
            tp_b += t
            fp_b += fp
            fn_b += fn
            iou_b += io_s
        cohort_bpq_gt = pq_from_counts(tp_b, fp_b, fn_b, iou_b)

        cls_pqs = []
        for c in range(5):
            tp_c = fp_c = fn_c = 0
            iou_c = 0.0
            for s in grp[f"c{c}_stats_gt"]:
                t, fp, fn, io_s = _unpack_stats(str(s))
                tp_c += t
                fp_c += fp
                fn_c += fn
                iou_c += io_s
            if (tp_c + fp_c + fn_c) > 0:
                cls_pqs.append(pq_from_counts(tp_c, fp_c, fn_c, iou_c))
        cohort_mpq_gt = float(np.mean(cls_pqs)) if cls_pqs else 0.0

        b2_rows.append(
            {
                "Codec / Model": str(codec),
                "Setting": str(sid),
                "Mean bpp": round(float(grp["bpp"].mean()), 3),
                "RGB-PSNR [dB]": round(float(grp["psnr_db"].mean()), 2),
                "YUV-PSNR [dB]": round(float(grp["psnr_yuv_db"].mean()), 2),
                "Phikon CosSim": round(float(grp["phikon_cos_sim"].mean()), 4),
                "Dice (vs GT)": round(float(grp["dice_gt"].mean()), 4),
                "bPQ (vs GT)": round(cohort_bpq_gt, 4),
                "mPQ 5-Class (vs GT)": round(cohort_mpq_gt, 4),
                "bPQ (vs Uncomp. Ref)": round(float(grp["bpq_vs_ref"].mean()), 4),
            }
        )
    sum_b2 = pd.DataFrame(b2_rows).sort_values(["Codec / Model", "Mean bpp"])
    sum_b2.to_csv(out_dir / "summary_b2_prototype.csv", index=False)

    print(f"\n=== Track B1 Summary (CAMELYON16 Slide-Disjoint Eval, Uncompressed AUROC = {ref_auroc:.4f}) ===")
    print(sum_b1.to_string(index=False))

    print(
        f"\n=== Track B2 Summary (PanNuke Fold 3 Held-Out, Uncompressed HoVer-Net: "
        f"bPQ_GT={ref_b2_metrics['bpq_gt']:.4f}, mPQ_GT={ref_b2_metrics['mpq_gt']:.4f}, Dice_GT={ref_b2_metrics['dice_gt']:.4f}) ==="
    )
    print(sum_b2.to_string(index=False))

    # 3. Fischer et al. (MLMI 2023) Feature-Similarity Correlation Check
    if len(sum_b1) >= 5 and len(sum_b2) >= 5:
        r_b1, _ = pearsonr(sum_b1["Phikon CosSim"], sum_b1["AUROC"])
        rho_b1, _ = spearmanr(sum_b1["Phikon CosSim"], sum_b1["AUROC"])
        r_b2, _ = pearsonr(sum_b2["Phikon CosSim"], sum_b2["mPQ 5-Class (vs GT)"])
        rho_b2, _ = spearmanr(sum_b2["Phikon CosSim"], sum_b2["mPQ 5-Class (vs GT)"])
        print(
            "\n=== Fischer et al. (MLMI 2023) Feature-Similarity Proxy Check (Phikon ViT-B/16) ===\n"
            f"  Track B1 (Phikon CosSim vs. AUROC, N={len(sum_b1)} pts):          Pearson r = {r_b1:.4f} | Spearman rho = {rho_b1:.4f}\n"
            f"  Track B2 (Phikon CosSim vs. 5-Class mPQ_GT, N={len(sum_b2)} pts): Pearson r = {r_b2:.4f} | Spearman rho = {rho_b2:.4f}"
        )

    # 4. Plots (1x3 panels each, zoomed to 0..max_plot_bpp with Y-autoscaling)
    _plot_b1(sum_b1, int(df1["tile_id"].nunique()), ref_auroc, out_dir / "rd_curves_track_b1_prototype.png", max_plot_bpp)
    _plot_b2(sum_b2, int(df2["tile_id"].nunique()), int(df2["organ"].nunique()), ref_b2_metrics, out_dir / "rd_curves_track_b2_prototype.png", max_plot_bpp)


def _plot_b1(sum_df: pd.DataFrame, n_tiles: int, ref_auroc: float, plot_path: Path, max_plot_bpp: float) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(19.5, 5.8), dpi=300)
    curves: dict[str, pd.DataFrame] = {}
    for name, grp in sum_df.groupby("Codec / Model"):
        g = grp.sort_values("Mean bpp").reset_index(drop=True)
        curves[str(name)] = g
        st = CODEC_STYLES.get(str(name), {"color": "#333333", "marker": ".", "label": str(name), "linestyle": "-"})
        ax1.plot(g["Mean bpp"], g["AUROC"], **st, linewidth=1.9, markersize=5.5)
        ax2.plot(g["Mean bpp"], g["Decision Match [%]"], **st, linewidth=1.9, markersize=5.5)
        ax3.plot(g["Mean bpp"], g["Phikon CosSim"], **st, linewidth=1.9, markersize=5.5)

    ax1.axhline(ref_auroc, color="#222222", linestyle=":", linewidth=1.3, label=f"Uncompressed Ref ({ref_auroc:.3f})")
    x_right = min(float(sum_df["Mean bpp"].max()) * 1.07, max_plot_bpp) if max_plot_bpp > 0 else float(sum_df["Mean bpp"].max()) * 1.07
    ncol = 2 if len(curves) > 6 else 1

    for ax, col, clamp_hi in (
        (ax1, "AUROC", 1.005),
        (ax2, "Decision Match [%]", 100.5),
        (ax3, "Phikon CosSim", 1.003),
    ):
        ax.set_xlim(0.0, x_right)
        yl = compute_visible_ylim(curves, "Mean bpp", col, x_right, y_max_clamp=clamp_hi)
        if yl is not None:
            lo, hi = (min(yl[0], ref_auroc - 0.01), max(yl[1], ref_auroc + 0.01)) if col == "AUROC" else yl
            ax.set_ylim(lo, min(hi, clamp_hi))
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.set_xlabel("Bitrate [bpp]", fontsize=11)
        ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92, ncol=ncol)

    ax1.set_title("Tumor Classification: AUROC", fontsize=12, fontweight="bold")
    ax1.set_ylabel("AUROC (Slide-Disjoint Held-Out)", fontsize=11)
    ax2.set_title("Classifier Stability: Decision Agreement", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Agreement vs. Uncompressed [%]", fontsize=11)
    ax3.set_title("Pathology Feature Similarity (Phikon ViT-B/16)", fontsize=12, fontweight="bold")
    ax3.set_ylabel("Cosine Similarity vs. Uncompressed", fontsize=11)

    fig.suptitle(f"Track B1 Downstream Prototype: CAMELYON16 Metastasis Classification (Slide-Disjoint n={n_tiles} Tiles)", fontsize=13.5, y=0.995)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(plot_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"Track-B1-Plot gespeichert: {plot_path.resolve()}")


def _plot_b2(
    sum_df: pd.DataFrame,
    n_tiles: int,
    n_organs: int,
    ref_b2: dict[str, float],
    plot_path: Path,
    max_plot_bpp: float,
) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(19.5, 5.8), dpi=300)
    curves: dict[str, pd.DataFrame] = {}
    for name, grp in sum_df.groupby("Codec / Model"):
        g = grp.sort_values("Mean bpp").reset_index(drop=True)
        curves[str(name)] = g
        st = CODEC_STYLES.get(str(name), {"color": "#333333", "marker": ".", "label": str(name), "linestyle": "-"})
        ax1.plot(g["Mean bpp"], g["bPQ (vs GT)"], **st, linewidth=1.9, markersize=5.5)
        ax2.plot(g["Mean bpp"], g["mPQ 5-Class (vs GT)"], **st, linewidth=1.9, markersize=5.5)
        ax3.plot(g["Mean bpp"], g["bPQ (vs Uncomp. Ref)"], **st, linewidth=1.9, markersize=5.5)

    ax1.axhline(ref_b2["bpq_gt"], color="#222222", linestyle=":", linewidth=1.3, label=f"Uncompressed ({ref_b2['bpq_gt']:.3f})")
    ax2.axhline(ref_b2["mpq_gt"], color="#222222", linestyle=":", linewidth=1.3, label=f"Uncompressed ({ref_b2['mpq_gt']:.3f})")

    x_right = min(float(sum_df["Mean bpp"].max()) * 1.07, max_plot_bpp) if max_plot_bpp > 0 else float(sum_df["Mean bpp"].max()) * 1.07
    ncol = 2 if len(curves) > 6 else 1

    for ax, col, ref_v, clamp_hi in (
        (ax1, "bPQ (vs GT)", ref_b2["bpq_gt"], 1.005),
        (ax2, "mPQ 5-Class (vs GT)", ref_b2["mpq_gt"], 1.005),
        (ax3, "bPQ (vs Uncomp. Ref)", None, 1.005),
    ):
        ax.set_xlim(0.0, x_right)
        yl = compute_visible_ylim(curves, "Mean bpp", col, x_right, y_max_clamp=clamp_hi)
        if yl is not None:
            lo, hi = (min(yl[0], ref_v - 0.01), max(yl[1], ref_v + 0.015)) if ref_v is not None else yl
            ax.set_ylim(max(0.0, lo), min(hi, clamp_hi))
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.set_xlabel("Bitrate [bpp]", fontsize=11)
        ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92, ncol=ncol)

    ax1.set_title("Nuclei Detection: Binary PQ (vs. PanNuke GT)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Cohort Binary Panoptic Quality (bPQ)", fontsize=11)
    ax2.set_title("5-Class Nuclei Typing: Multi-Class mPQ (vs. GT)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Cohort 5-Class mPQ", fontsize=11)
    ax3.set_title("Segmentation Stability: bPQ (vs. Uncompressed)", fontsize=12, fontweight="bold")
    ax3.set_ylabel("Binary PQ vs. Uncompressed HoVer-Net", fontsize=11)

    fig.suptitle(
        f"Track B2 Downstream Prototype: PanNuke Fold 3 HoVer-Net Segmentation (n={n_tiles} Tiles across {n_organs} Organs)",
        fontsize=13.5,
        y=0.995,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(plot_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"Track-B2-Plot gespeichert: {plot_path.resolve()}")


def run_prototype(
    data_dir: Path,
    out_dir: Path,
    vtm_enc: Path | None = None,
    vtm_dec: Path | None = None,
    vtm_cfg: Path | None = None,
    mlic_root: Path | None = None,
    mlic_ckpt_dir: Path | None = None,
    workers: int = 4,
    resume: bool = True,
    max_plot_bpp: float = 1.35,
    tcm_root: Path | None = None,
    tcm_ckpt_dir: Path | None = None,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[B1/B2 Prototype] Device={device} | CPU workers={workers}", flush=True)
    log_backend_versions()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    b1_mf = pd.read_csv(data_dir / "manifest_b1_proto.csv")
    b1_all_imgs = np.load(data_dir / "b1_proto_tiles_u8.npy")
    b2_mf = pd.read_csv(data_dir / "manifest_b2_proto.csv")
    b2_imgs = np.load(data_dir / "b2_proto_tiles_u8.npy")
    b2_masks = np.load(data_dir / "b2_proto_masks_u16.npz")["masks"]

    tr_b1 = b1_mf[b1_mf["split"] == "train"].reset_index(drop=True)
    ev_b1 = b1_mf[b1_mf["split"] == "eval"].reset_index(drop=True)
    assert set(tr_b1["slide_id"]).isdisjoint(set(ev_b1["slide_id"])), "Slide leakage between B1 train & eval!"

    tr_b1_imgs = b1_all_imgs[tr_b1["pack_idx"].astype(int).to_numpy()]
    ev_b1_imgs = b1_all_imgs[ev_b1["pack_idx"].astype(int).to_numpy()]
    b2_eval_imgs = b2_imgs[b2_mf["pack_idx"].astype(int).to_numpy()]
    b2_eval_masks = b2_masks[b2_mf["pack_idx"].astype(int).to_numpy()]

    n_b1 = len(ev_b1_imgs)
    n_b2 = len(b2_eval_imgs)
    combined_eval_imgs = np.concatenate([ev_b1_imgs, b2_eval_imgs], axis=0)

    print(f"[Init] Loading owkin/phikon & hovernet_fast-pannuke on {device}...", flush=True)
    phikon = PhikonEmbedder(device)
    hover = HoVerNetPanNukePredictor(device)

    # 1. Fit B1 Linear Probe strictly on UNCOMPRESSED Slide-Set A
    print(f"[Track B1] Fitting Linear Probe on {len(tr_b1_imgs)} uncompressed train tiles ({sorted(tr_b1['slide_id'].unique())})...", flush=True)
    x_tr = phikon.embed_batch(tr_b1_imgs)
    y_tr = tr_b1["label"].astype(int).to_numpy()
    probe = BalancedLogisticLinearProbe(l2_reg=0.05)
    probe.fit(x_tr, y_tr)

    # 2. Uncompressed References on B1 Eval (Slide-Set B) and B2 Eval (PanNuke Fold 3)
    f_ref_all = phikon.embed_batch(combined_eval_imgs)
    f_ref_b1 = f_ref_all[:n_b1]
    f_ref_b2 = f_ref_all[n_b1:]
    y_ev_b1 = ev_b1["label"].astype(int).to_numpy()
    prob_ref_b1 = probe.predict_proba(f_ref_b1)
    ref_auroc = compute_auroc(y_ev_b1, prob_ref_b1)
    print(
        f"[Track B1] Uncompressed Held-Out Slides ({sorted(ev_b1['slide_id'].unique())}, n={n_b1}): AUROC = {ref_auroc:.4f}",
        flush=True,
    )

    print(f"[Track B2] Computing uncompressed HoVer-Net reference on {n_b2} PanNuke Fold-3 tiles...", flush=True)
    b2_gt_bins = [merge_5ch_gt_instances(m) for m in b2_eval_masks]
    b2_ref_preds = hover.predict_batch_256(b2_eval_imgs)

    tp_rb = fp_rb = fn_rb = 0
    iou_rb = 0.0
    ref_dices = []
    ref_cls_acc = [[0, 0, 0, 0.0] for _ in range(5)]
    for i in range(n_b2):
        r_bin, r_5ch = b2_ref_preds[i]
        ref_dices.append(compute_dice(b2_gt_bins[i] > 0, r_bin > 0))
        t, fp, fn, io_s = pq_counts(b2_gt_bins[i], r_bin)
        tp_rb += t
        fp_rb += fp
        fn_rb += fn
        iou_rb += io_s
        for c in range(5):
            tc, fpc, fnc, ioc = pq_counts(b2_eval_masks[i, ..., c].astype(np.int32), r_5ch[c])
            ref_cls_acc[c][0] += tc
            ref_cls_acc[c][1] += fpc
            ref_cls_acc[c][2] += fnc
            ref_cls_acc[c][3] += ioc

    ref_b2_metrics = {
        "dice_gt": float(np.mean(ref_dices)),
        "bpq_gt": pq_from_counts(tp_rb, fp_rb, fn_rb, iou_rb),
        "mpq_gt": float(
            np.mean([pq_from_counts(a[0], a[1], a[2], a[3]) for a in ref_cls_acc if (a[0] + a[1] + a[2]) > 0])
        ),
    }
    print(
        f"[Track B2] Uncompressed HoVer-Net vs. PanNuke GT: "
        f"bPQ={ref_b2_metrics['bpq_gt']:.4f} | 5-Class mPQ={ref_b2_metrics['mpq_gt']:.4f} | Dice={ref_b2_metrics['dice_gt']:.4f}\n",
        flush=True,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    b1_csv = out_dir / "results_b1_prototype.csv"
    b2_csv = out_dir / "results_b2_prototype.csv"
    b1_cols = [fl.name for fl in fields(B1ProtoRow)]
    b2_cols = [fl.name for fl in fields(B2ProtoRow)]

    done_b1 = _load_done_settings(b1_csv, n_b1, b1_cols) if resume else set()
    done_b2 = _load_done_settings(b2_csv, n_b2, b2_cols) if resume else set()
    done_both = done_b1 & done_b2

    f1_mode = "a" if (resume and b1_csv.exists() and b1_csv.stat().st_size > 0) else "w"
    f2_mode = "a" if (resume and b2_csv.exists() and b2_csv.stat().st_size > 0) else "w"
    f1 = b1_csv.open(f1_mode, newline="", encoding="utf-8")
    f2 = b2_csv.open(f2_mode, newline="", encoding="utf-8")
    w1 = csv.DictWriter(f1, fieldnames=b1_cols)
    w2 = csv.DictWriter(f2, fieldnames=b2_cols)
    if f1_mode == "w":
        w1.writeheader()
        f1.flush()
    if f2_mode == "w":
        w2.writeheader()
        f2.flush()

    def _score_and_flush_batch(
        codec_name: str,
        rate_mode: str,
        setting_id: str,
        target_bpp: float,
        byte_list: Sequence[int],
        rec_all: np.ndarray,
    ) -> None:
        f_dec_all = phikon.embed_batch(rec_all)
        f_dec_b1 = f_dec_all[:n_b1]
        f_dec_b2 = f_dec_all[n_b1:]
        cos_b1 = np.sum(f_ref_b1 * f_dec_b1, axis=-1)
        cos_b2 = np.sum(f_ref_b2 * f_dec_b2, axis=-1)

        if (codec_name, setting_id) not in done_b1:
            prob_dec = probe.predict_proba(f_dec_b1)
            for i in range(n_b1):
                ref_t = ev_b1_imgs[i]
                rec_t = rec_all[i]
                bpp = bits_per_pixel(int(byte_list[i]), 256, 256)
                tol = (abs(bpp - target_bpp) / target_bpp <= RATE_TOLERANCE) if rate_mode == "bisect" else True
                _, _, _, pyuv = psnr_yuv_channels(ref_t, rec_t)
                p_r = float(prob_ref_b1[i])
                p_d = float(prob_dec[i])
                w1.writerow(
                    asdict(
                        B1ProtoRow(
                            tile_id=str(ev_b1.iloc[i]["tile_id"]),
                            slide_id=str(ev_b1.iloc[i]["slide_id"]),
                            label=int(y_ev_b1[i]),
                            class_name=str(ev_b1.iloc[i]["class_name"]),
                            codec_or_model=codec_name,
                            rate_mode=rate_mode,
                            setting_id=setting_id,
                            target_bpp=float(target_bpp),
                            bpp=float(bpp),
                            within_tolerance=bool(tol),
                            psnr_db=float(psnr_rgb(ref_t, rec_t)),
                            psnr_yuv_db=float(pyuv),
                            ms_ssim=float(ms_ssim_rgb(ref_t, rec_t)),
                            phikon_cos_sim=float(cos_b1[i]),
                            prob_ref=p_r,
                            prob_dec=p_d,
                            abs_prob_drift=abs(p_d - p_r),
                            decision_match=int((p_d >= 0.5) == (p_r >= 0.5)),
                        )
                    )
                )
            f1.flush()
            done_b1.add((codec_name, setting_id))

        if (codec_name, setting_id) not in done_b2:
            b2_dec_preds = hover.predict_batch_256(rec_all[n_b1:])
            for i in range(n_b2):
                ref_t = b2_eval_imgs[i]
                rec_t = rec_all[n_b1 + i]
                bpp = bits_per_pixel(int(byte_list[n_b1 + i]), 256, 256)
                tol = (abs(bpp - target_bpp) / target_bpp <= RATE_TOLERANCE) if rate_mode == "bisect" else True
                _, _, _, pyuv = psnr_yuv_channels(ref_t, rec_t)

                d_bin, d_5ch = b2_dec_preds[i]
                r_bin, _ = b2_ref_preds[i]
                gt_bin = b2_gt_bins[i]
                gt_5ch = b2_eval_masks[i].astype(np.int32)

                b_counts = pq_counts(gt_bin, d_bin)
                bpq_gt_val = pq_from_counts(*b_counts)
                dice_gt_val = compute_dice(gt_bin > 0, d_bin > 0)
                dice_ref_val = compute_dice(r_bin > 0, d_bin > 0)
                bpq_ref_val = pq_from_counts(*pq_counts(r_bin, d_bin))

                c_counts = [pq_counts(gt_5ch[..., c], d_5ch[c]) for c in range(5)]
                present_pqs = [pq_from_counts(*c_counts[c]) for c in range(5) if (c_counts[c][0] + c_counts[c][1] + c_counts[c][2]) > 0]
                mpq_tile_val = float(np.mean(present_pqs)) if present_pqs else 1.0

                w2.writerow(
                    asdict(
                        B2ProtoRow(
                            tile_id=str(b2_mf.iloc[i]["tile_id"]),
                            organ=str(b2_mf.iloc[i]["organ"]),
                            codec_or_model=codec_name,
                            rate_mode=rate_mode,
                            setting_id=setting_id,
                            target_bpp=float(target_bpp),
                            bpp=float(bpp),
                            within_tolerance=bool(tol),
                            psnr_db=float(psnr_rgb(ref_t, rec_t)),
                            psnr_yuv_db=float(pyuv),
                            ms_ssim=float(ms_ssim_rgb(ref_t, rec_t)),
                            phikon_cos_sim=float(cos_b2[i]),
                            dice_gt=float(dice_gt_val),
                            bpq_gt=float(bpq_gt_val),
                            mpq_tile_gt=float(mpq_tile_val),
                            dice_vs_ref=float(dice_ref_val),
                            bpq_vs_ref=float(bpq_ref_val),
                            bin_stats_gt=_pack_stats(b_counts),
                            c0_stats_gt=_pack_stats(c_counts[0]),
                            c1_stats_gt=_pack_stats(c_counts[1]),
                            c2_stats_gt=_pack_stats(c_counts[2]),
                            c3_stats_gt=_pack_stats(c_counts[3]),
                            c4_stats_gt=_pack_stats(c_counts[4]),
                        )
                    )
                )
            f2.flush()
            done_b2.add((codec_name, setting_id))
        if (codec_name, setting_id) in done_b1 and (codec_name, setting_id) in done_b2:
            done_both.add((codec_name, setting_id))

        mean_bpp = float(np.mean([bits_per_pixel(int(b), 256, 256) for b in byte_list]))
        print(f"  [Done] {codec_name:<18} {setting_id:<12} mean_bpp={mean_bpp:.3f} | cos_B1={float(np.mean(cos_b1)):.4f} | cos_B2={float(np.mean(cos_b2)):.4f}", flush=True)

    try:
        # Step A: 5 Conventional Codecs (CPU parallel)
        avail_conv = {c.name for c in build_codecs(jxl_effort=7, verbose=False)}
        active_conv = [c for c in CONV_PROTO_CODECS if c in avail_conv]
        print(f"=== [1/5] Conventional Codecs ({active_conv}, {workers} CPU workers) ===", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            for cname in active_conv:
                for tbpp in DEFAULT_PROTO_TARGETS:
                    sid = f"target_{tbpp:.2f}"
                    if (cname, sid) in done_both:
                        print(f"  [Skip] {cname} {sid} already complete.")
                        continue
                    tasks = [(idx, combined_eval_imgs[idx], cname, tbpp, 7) for idx in range(len(combined_eval_imgs))]
                    rec_all = np.empty_like(combined_eval_imgs)
                    byte_list = [0] * len(combined_eval_imgs)
                    for idx, nb, dec in pool.map(_conv_worker, tasks, chunksize=8):
                        byte_list[idx] = nb
                        rec_all[idx] = dec
                    _score_and_flush_batch(cname, "bisect", sid, tbpp, byte_list, rec_all)

        # Step B: VTM All-Intra (cached binary, CPU parallel)
        if vtm_enc and vtm_dec and vtm_cfg and vtm_enc.exists() and vtm_dec.exists():
            print(f"\n=== [2/5] VTM All-Intra (QPs {DEFAULT_PROTO_VTM_QPS}, {workers} CPU workers) ===", flush=True)
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
                for qp in DEFAULT_PROTO_VTM_QPS:
                    sid = f"qp_{qp}"
                    if ("VTM All-Intra", sid) in done_both:
                        print(f"  [Skip] VTM All-Intra {sid} already complete.")
                        continue
                    tasks = [
                        (idx, combined_eval_imgs[idx], vtm_enc, vtm_dec, vtm_cfg, qp)
                        for idx in range(len(combined_eval_imgs))
                    ]
                    rec_all = np.empty_like(combined_eval_imgs)
                    byte_list = [0] * len(combined_eval_imgs)
                    for idx, nb, dec in pool.map(_vtm_worker, tasks, chunksize=4):
                        byte_list[idx] = nb
                        rec_all[idx] = dec
                    _score_and_flush_batch("VTM All-Intra", "fixed_qp", sid, float(qp), byte_list, rec_all)

        # Step C: CompressAI cheng2020-attn (GPU)
        print(f"\n=== [3/5] CompressAI cheng2020-attn (q in {DEFAULT_PROTO_NEURAL_QS}) ===", flush=True)
        for q in DEFAULT_PROTO_NEURAL_QS:
            sid = f"q_{q}"
            if ("cheng2020-attn", sid) in done_both:
                print(f"  [Skip] cheng2020-attn {sid} already complete.")
                continue
            model = load_model("cheng2020-attn", q, "mse", device)
            rec_all = np.empty_like(combined_eval_imgs)
            byte_list = []
            for idx, tile in enumerate(combined_eval_imgs):
                x, hw = pad_to_multiple(tile_to_tensor(tile))
                nb, x_hat, _, _ = real_coding(model, x, hw)
                byte_list.append(nb)
                rec_all[idx] = tensor_to_tile(x_hat)
            del model
            torch.cuda.empty_cache()
            _score_and_flush_batch("cheng2020-attn", "neural_q", sid, float(q), byte_list, rec_all)

        # Step D: MLIC++ (GPU)
        if mlic_root and mlic_ckpt_dir and mlic_root.exists() and mlic_ckpt_dir.exists():
            print(f"\n=== [4/5] MLIC++ (q in {DEFAULT_PROTO_NEURAL_QS}) ===", flush=True)
            for q in DEFAULT_PROTO_NEURAL_QS:
                sid = f"mlicpp_q{q}"
                ckpt_p = mlic_ckpt_dir / f"mlicpp_mse_q{q}.pth.tar"
                if ("MLIC++", sid) in done_both:
                    print(f"  [Skip] MLIC++ {sid} already complete.")
                    continue
                if not ckpt_p.exists():
                    print(f"  [Warn] Missing MLIC++ checkpoint {ckpt_p} -> skipping {sid}.")
                    continue
                byte_list, rec_all = _encode_mlicpp_batch(combined_eval_imgs, mlic_root, ckpt_p, device)
                _score_and_flush_batch("MLIC++", "neural_q", sid, float(q), byte_list, rec_all)

        # Step E: LIC-TCM (GPU, all 6 MSE quality levels q1..q6)
        if tcm_root and tcm_ckpt_dir and tcm_root.exists() and tcm_ckpt_dir.exists():
            print(f"\n=== [5/5] LIC-TCM (q in {DEFAULT_LICTCM_QS}) ===", flush=True)
            for q in DEFAULT_LICTCM_QS:
                sid = f"lictcm_q{q}"
                ckpt_p = tcm_ckpt_dir / f"lictcm_mse_q{q}.pth.tar"
                if ("LIC-TCM", sid) in done_both:
                    print(f"  [Skip] LIC-TCM {sid} already complete.")
                    continue
                if not ckpt_p.exists():
                    print(f"  [Warn] Missing LIC-TCM checkpoint {ckpt_p} -> skipping {sid}.")
                    continue
                byte_list, rec_all = encode_lictcm_batch(combined_eval_imgs, tcm_root, ckpt_p, device)
                _score_and_flush_batch("LIC-TCM", "neural_q", sid, float(q), byte_list, rec_all)

    finally:
        f1.close()
        f2.close()

    _aggregate_and_plot(b1_csv, b2_csv, out_dir, ref_auroc, ref_b2_metrics, max_plot_bpp=max_plot_bpp)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Colab GPU Downstream Prototype Evaluator (Track B1 + Track B2).")
    p.add_argument("--data-dir", type=Path, required=True, help="Unzipped b1_b2_proto directory")
    p.add_argument("--out-dir", type=Path, default=Path("results_b1_b2_proto"))
    p.add_argument("--smoke-test", action="store_true", help="Run isolated 2-tile Phikon + HoVer-Net check only")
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
        run_smoke_test(args.data_dir, dev)
    else:
        run_prototype(
            data_dir=args.data_dir,
            out_dir=args.out_dir,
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
