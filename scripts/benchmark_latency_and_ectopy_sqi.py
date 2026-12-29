#!/usr/bin/env python3
"""Standalone benchmark for single-patient CPU latency and PTB-XL Fold 10 ectopy Beat-SQI pass rates.

Measures:
  1. Single-patient (batch_size=1) CPU inference latency for:
     - AsyncWatchNet 2-model ensemble (3 contacts, 832 samples)
     - AsyncWatchNet 2-model ensemble (4 contacts, 624 samples)
     - Single AsyncWatchNet ensemble member (3 contacts, 832 samples)
     - LeadPolarityGuardNet (on 3-lead median beats, and with beat extraction)
  2. Beat-SQI quality-gate pass rates on PTB-XL Fold 10 rhythm subgroups:
     - Ventricular bigeminy (`BIGU`)
     - Ventricular trigeminy (`TRIGU`)
     - Premature ventricular contractions (`PVC`)
     - Clean normals (`NORM` without `PVC`/`BIGU`/`TRIGU`)
     - All PTB-XL Fold 10 records

Evaluates both fixed 3.33 s sequential windows (`SEG_LEN=832`) and the shipped
`2.5 s -> 5.0 s` Best-SQI adaptive capture fallback (`BestSQIFallbackConfig`).
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import platform
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from asyncwatchnet.app.calibration.capture import (
    BestSQIFallbackConfig,
    select_best_sqi_windows_gpu,
)
from asyncwatchnet.core.models.clinical import (
    AsyncWatchNetClinical,
    infer_ensemble_logits_and_sqi,
    load_clinical_checkpoint,
)
from asyncwatchnet.core.models.polarity_guard import (
    extract_polarity_physics_features_gpu,
    load_polarity_guard_checkpoint,
)
from asyncwatchnet.core.signal.beats import extract_beats_and_features_gpu
from asyncwatchnet.core.signal.dsp import (
    SEG_LEN,
    SEG_LEN_4LEAD,
    derive_bipolar_chest_leads,
    slice_sequential_windows,
)
from asyncwatchnet.core.signal.filters import (
    TRUNK_LPF_CUTOFF_HZ,
    TRUNK_LPF_TAPS,
    apply_linear_phase_fir_gpu,
    build_linear_phase_lpf_kernel,
)
from asyncwatchnet.core.triage.safety import evaluate_quality_gate

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLINICAL_CKPT = REPO_ROOT / "weights" / "asyncwatchnet_clinical.pt"
DEFAULT_GUARD_CKPT = REPO_ROOT / "weights" / "asyncwatchnet_polarity_guard.pt"


def _time_fn_ms(fn: Callable[[], Any], warmup: int, trials: int) -> Dict[str, float]:
    for _ in range(warmup):
        fn()
    samples_ms: List[float] = []
    for _ in range(trials):
        t0 = time.perf_counter()
        fn()
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "median_ms": round(float(np.median(arr)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "min_ms": round(float(np.min(arr)), 2),
    }


@torch.no_grad()
def _shared_frontend_ensemble_step(
    models: List[AsyncWatchNetClinical],
    x4_np: np.ndarray,
    hl4_np: np.ndarray,
    lpf_kern: torch.Tensor,
) -> np.ndarray:
    """Single-patient path sharing 42 Hz FIR + Beat-SQI + median-beat/VCG extraction across both seeds."""
    xb = torch.from_numpy(x4_np)
    hlb = torch.from_numpy(hl4_np)
    xb = xb - xb.mean(dim=-1, keepdim=True)
    xb_harm = apply_linear_phase_fir_gpu(xb, lpf_kern)
    xb_harm = xb_harm - xb_harm.mean(dim=-1, keepdim=True)
    xb_harm[:, 3, :] = xb_harm[:, 3, :] * hlb.unsqueeze(-1)
    b10, lsqi, phi = extract_beats_and_features_gpu(xb_harm, has_lead4=hlb)
    logits = sum(
        m(xb, has_lead4=hlb, precomputed_beats=b10, precomputed_sqi=lsqi, precomputed_phys=phi)
        for m in models
    ) / float(len(models))
    return logits.numpy()


def benchmark_cpu_latency(
    clinical_ckpt: Path,
    guard_ckpt: Path,
    sample_x4_3l: np.ndarray,
    sample_x4_4l: np.ndarray,
    warmup: int,
    trials: int,
) -> Dict[str, Any]:
    """Run batch_size=1 CPU latency benchmarks for AsyncWatchNet and LeadPolarityGuardNet."""
    cpu = torch.device("cpu")
    models, _, _, _, _, _, ckpt_sha = load_clinical_checkpoint(str(clinical_ckpt), device=cpu)
    guard_model, _, _ = load_polarity_guard_checkpoint(str(guard_ckpt), device=cpu)
    lpf_kern = build_linear_phase_lpf_kernel(TRUNK_LPF_CUTOFF_HZ, TRUNK_LPF_TAPS).to(cpu)

    x3_in = np.ascontiguousarray(sample_x4_3l[:, :3, :SEG_LEN], dtype=np.float32)
    x4_3l_padded = np.zeros((1, 4, SEG_LEN), dtype=np.float32)
    x4_3l_padded[:, :3, :] = x3_in
    hl4_false = np.zeros((1,), dtype=np.float32)

    x4_in = np.ascontiguousarray(sample_x4_4l[:, :4, :SEG_LEN_4LEAD], dtype=np.float32)
    hl4_true_bool = np.ones((1,), dtype=bool)
    hl4_true_f32 = np.ones((1,), dtype=np.float32)

    # Pre-extract 3-lead median beats once for the shared-pipeline polarity guard timing
    with torch.no_grad():
        xb0 = torch.from_numpy(x4_3l_padded)
        xb0 = xb0 - xb0.mean(dim=-1, keepdim=True)
        xb0_h = apply_linear_phase_fir_gpu(xb0, lpf_kern)
        xb0_h = xb0_h - xb0_h.mean(dim=-1, keepdim=True)
        b10_ref, _, _ = extract_beats_and_features_gpu(xb0_h, has_lead4=torch.from_numpy(hl4_false))
        beats_3_ref = b10_ref[:, :3, :].contiguous()

    @torch.no_grad()
    def _guard_on_beats() -> np.ndarray:
        phys = extract_polarity_physics_features_gpu(beats_3_ref)
        lg = guard_model(beats_3_ref, phys)
        return torch.softmax(lg.float(), dim=-1).numpy()

    @torch.no_grad()
    def _guard_end_to_end() -> np.ndarray:
        xb = torch.from_numpy(x4_3l_padded)
        xb = xb - xb.mean(dim=-1, keepdim=True)
        xb_h = apply_linear_phase_fir_gpu(xb, lpf_kern)
        xb_h = xb_h - xb_h.mean(dim=-1, keepdim=True)
        b10, _, _ = extract_beats_and_features_gpu(xb_h, has_lead4=torch.from_numpy(hl4_false))
        b3 = b10[:, :3, :]
        phys = extract_polarity_physics_features_gpu(b3)
        lg = guard_model(b3, phys)
        return torch.softmax(lg.float(), dim=-1).numpy()

    return {
        "hardware": {
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "warmup": warmup,
            "trials": trials,
            "checkpoint_sha256_prefix": ckpt_sha[:12],
        },
        "shared_frontend_single_patient": {
            "ensemble_2seed_3lead": _time_fn_ms(
                lambda: _shared_frontend_ensemble_step(models, x4_3l_padded, hl4_false, lpf_kern),
                warmup=warmup,
                trials=trials,
            ),
            "ensemble_2seed_4lead": _time_fn_ms(
                lambda: _shared_frontend_ensemble_step(models, x4_in, hl4_true_f32, lpf_kern),
                warmup=warmup,
                trials=trials,
            ),
            "single_member_3lead": _time_fn_ms(
                lambda: _shared_frontend_ensemble_step([models[0]], x4_3l_padded, hl4_false, lpf_kern),
                warmup=warmup,
                trials=trials,
            ),
            "polarity_guard_on_beats": _time_fn_ms(_guard_on_beats, warmup=warmup, trials=trials),
            "polarity_guard_end_to_end": _time_fn_ms(_guard_end_to_end, warmup=warmup, trials=trials),
        },
        "infer_ensemble_helper_batch1": {
            "ensemble_2seed_3lead": _time_fn_ms(
                lambda: infer_ensemble_logits_and_sqi(models, x3_in, device=cpu, batch_size=1),
                warmup=warmup,
                trials=trials,
            ),
            "ensemble_2seed_4lead": _time_fn_ms(
                lambda: infer_ensemble_logits_and_sqi(
                    models, x4_in, device=cpu, has_lead4=hl4_true_bool, batch_size=1
                ),
                warmup=warmup,
                trials=trials,
            ),
            "single_member_3lead": _time_fn_ms(
                lambda: infer_ensemble_logits_and_sqi([models[0]], x3_in, device=cpu, batch_size=1),
                warmup=warmup,
                trials=trials,
            ),
        },
    }


def _find_ptbxl_cache(explicit_cache: Optional[str]) -> Optional[Path]:
    candidates: List[Path] = []
    if explicit_cache:
        candidates.append(Path(explicit_cache))
    candidates.extend(
        [
            REPO_ROOT / ".cache",
            REPO_ROOT.parent / "math" / "asyncwatchnet" / ".cache",
        ]
    )
    for c in candidates:
        if (c / "ptbxl_f9_f10_250hz.npz").is_file() and (c / "ptbxl_raw" / "ptbxl_database.csv").is_file():
            return c
    return None


@torch.no_grad()
def _compute_sqi_3lead_batch(x3_seg: np.ndarray, device: torch.device, batch_size: int = 256) -> np.ndarray:
    """Compute per-lead Beat-SQI `(N, 3)` after production 42 Hz FIR harmonization."""
    n, _, t_len = x3_seg.shape
    lpf_kern = build_linear_phase_lpf_kernel(TRUNK_LPF_CUTOFF_HZ, TRUNK_LPF_TAPS).to(device)
    out = np.zeros((n, 3), dtype=np.float32)
    for i in range(0, n, batch_size):
        b = min(batch_size, n - i)
        x4 = np.zeros((b, 4, t_len), dtype=np.float32)
        x4[:, :3, :] = x3_seg[i : i + b]
        xb = torch.from_numpy(x4).to(device)
        hlb = torch.zeros((b,), dtype=torch.float32, device=device)
        xb = xb - xb.mean(dim=-1, keepdim=True)
        xb_harm = apply_linear_phase_fir_gpu(xb, lpf_kern)
        xb_harm = xb_harm - xb_harm.mean(dim=-1, keepdim=True)
        _, lsqi, _ = extract_beats_and_features_gpu(xb_harm, has_lead4=hlb)
        out[i : i + b] = lsqi[:, :3].cpu().numpy()
    return out


def _evaluate_adaptive_25s_to_50s_sqi(
    x3_10s: np.ndarray,
    fb_cfg: BestSQIFallbackConfig,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run shipped Best-SQI 2.5 s -> 5.0 s adaptive capture and return `(final_sqi_3l, gate_pass)`."""
    _, sqi_25 = select_best_sqi_windows_gpu(x3_10s, win_len=SEG_LEN_4LEAD, device=device, stride=250, batch_size=256)
    _, sqi_50 = select_best_sqi_windows_gpu(x3_10s, win_len=1250, device=device, stride=250, batch_size=256)

    min_25 = sqi_25.min(axis=1)
    mean_25 = sqi_25.mean(axis=1)
    need_fb = (min_25 < fb_cfg.sqi_min_thr) | (mean_25 < fb_cfg.sqi_mean_thr_3l)

    gp_25, _, _, _ = evaluate_quality_gate(sqi_25)
    gp_50, _, _, _ = evaluate_quality_gate(sqi_50)
    mean_50 = sqi_50.mean(axis=1)
    use_50 = need_fb & (gp_50 | ((~gp_25) & (mean_50 > mean_25 + fb_cfg.mean_improvement_margin)))

    final_sqi = np.where(use_50[:, None], sqi_50, sqi_25).astype(np.float32)
    gate_pass, _, _, _ = evaluate_quality_gate(final_sqi)
    return final_sqi, gate_pass


def benchmark_ptbxl_ectopy_sqi(cache_dir: Path, clinical_ckpt: Path) -> Dict[str, Any]:
    """Measure Beat-SQI quality-gate pass rates on PTB-XL Fold 10 ectopy subgroups."""
    ckpt = torch.load(clinical_ckpt, map_location="cpu", weights_only=False)
    fb_cfg = BestSQIFallbackConfig.from_checkpoint(ckpt)

    d = np.load(cache_dir / "ptbxl_f9_f10_250hz.npz")
    x5_all = d["X5"]
    folds = d["fold"]

    with open(cache_dir / "ptbxl_raw" / "ptbxl_database.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["strat_fold"]) in (9, 10)]
    if len(rows) != len(folds):
        raise RuntimeError(f"Row mismatch between ptbxl_database.csv ({len(rows)}) and npz ({len(folds)}).")

    f10_idx = np.where(folds == 10)[0]
    x5_f10 = x5_all[f10_idx]
    f10_rows = [rows[int(i)] for i in f10_idx]

    # Derive canonical bipolar watch leads [I, III, CR2]
    x6_f10 = derive_bipolar_chest_leads(x5_f10)
    x3_f10_10s = x6_f10[:, [0, 1, 3], :]

    device = torch.device("cpu")
    x3_seq = slice_sequential_windows(x3_f10_10s)
    sqi_seq = _compute_sqi_3lead_batch(x3_seq, device=device)
    gp_seq, _, _, _ = evaluate_quality_gate(sqi_seq)

    sqi_adapt, gp_adapt = _evaluate_adaptive_25s_to_50s_sqi(x3_f10_10s, fb_cfg=fb_cfg, device=device)

    codes_list = [set(ast.literal_eval(r["scp_codes"]).keys()) for r in f10_rows]
    masks = {
        "sinus_normal_NORM": np.array(["NORM" in c for c in codes_list], dtype=bool),
        "clean_normal_NORM_no_ectopy": np.array(
            [("NORM" in c) and not ({"PVC", "BIGU", "TRIGU"} & c) for c in codes_list],
            dtype=bool,
        ),
        "left_bundle_branch_block_CLBBB": np.array(["CLBBB" in c for c in codes_list], dtype=bool),
        "atrial_fibrillation_AFIB": np.array(["AFIB" in c for c in codes_list], dtype=bool),
        "paced_rhythm_PACE": np.array(["PACE" in c for c in codes_list], dtype=bool),
        "frequent_pvc_PVC": np.array(["PVC" in c for c in codes_list], dtype=bool),
        "ventricular_trigeminy_TRIGU": np.array(["TRIGU" in c for c in codes_list], dtype=bool),
        "ventricular_bigeminy_BIGU": np.array(["BIGU" in c for c in codes_list], dtype=bool),
        "all_fold10": np.ones(len(f10_rows), dtype=bool),
    }

    subgroups: Dict[str, Any] = {}
    for name, m in masks.items():
        n_sub = int(m.sum())
        p_seq = int(gp_seq[m].sum())
        p_adp = int(gp_adapt[m].sum())
        subgroups[name] = {
            "n": n_sub,
            "sequential_3_33s_passed": p_seq,
            "sequential_3_33s_pass_pct": round(100.0 * p_seq / max(n_sub, 1), 1),
            "sequential_3_33s_mean_sqi": round(float(sqi_seq[m].mean()), 3) if n_sub else 0.0,
            "adaptive_2_5s_to_5_0s_passed": p_adp,
            "adaptive_2_5s_to_5_0s_pass_pct": round(100.0 * p_adp / max(n_sub, 1), 1),
            "adaptive_2_5s_to_5_0s_mean_sqi": round(float(sqi_adapt[m].mean()), 3) if n_sub else 0.0,
        }

    return {
        "cache_dir": str(cache_dir),
        "fold10_total": len(f10_rows),
        "fallback_config": {
            "sqi_min_thr": fb_cfg.sqi_min_thr,
            "sqi_mean_thr_3l": fb_cfg.sqi_mean_thr_3l,
            "sqi_mean_thr_4l": fb_cfg.sqi_mean_thr_4l,
            "min_lead_floor": fb_cfg.min_lead_floor,
        },
        "subgroups": subgroups,
    }


def _load_real_sample_pair(cache_dir: Optional[Path]) -> Tuple[np.ndarray, np.ndarray, str]:
    """Return `(x4_3l_832, x4_4l_624, source_label)` using a real PTB-XL ECG if cached, else deterministic synthetic."""
    if cache_dir is not None:
        d = np.load(cache_dir / "ptbxl_f9_f10_250hz.npz")
        x5 = d["X5"][:1]
        x6 = derive_bipolar_chest_leads(x5)
        x3 = x6[:, [0, 1, 3], :]
        x4_3l = np.zeros((1, 4, SEG_LEN), dtype=np.float32)
        x4_3l[:, :3, :] = slice_sequential_windows(x3)
        x4_4l = np.zeros((1, 4, SEG_LEN_4LEAD), dtype=np.float32)
        x4_4l[:, 0, :] = x3[:, 0, :SEG_LEN_4LEAD]
        x4_4l[:, 1, :] = x3[:, 1, SEG_LEN_4LEAD : 2 * SEG_LEN_4LEAD]
        x4_4l[:, 2, :] = x3[:, 2, 2 * SEG_LEN_4LEAD : 3 * SEG_LEN_4LEAD]
        x4_4l[:, 3, :] = x6[:, 4, 3 * SEG_LEN_4LEAD : 4 * SEG_LEN_4LEAD]
        return x4_3l, x4_4l, f"PTB-XL cached sample ({cache_dir})"

    rng = np.random.default_rng(42)
    t3 = np.linspace(0.0, SEG_LEN / 250.0, SEG_LEN, dtype=np.float32)
    t4 = np.linspace(0.0, SEG_LEN_4LEAD / 250.0, SEG_LEN_4LEAD, dtype=np.float32)
    x4_3l = np.zeros((1, 4, SEG_LEN), dtype=np.float32)
    x4_4l = np.zeros((1, 4, SEG_LEN_4LEAD), dtype=np.float32)
    for c in range(3):
        x4_3l[0, c] = 0.8 * np.sin(2.0 * np.pi * 1.15 * t3) + 0.05 * rng.standard_normal(SEG_LEN)
    for c in range(4):
        x4_4l[0, c] = 0.8 * np.sin(2.0 * np.pi * 1.15 * t4) + 0.05 * rng.standard_normal(SEG_LEN_4LEAD)
    return x4_3l, x4_4l, "synthetic fallback waveform"


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark single-patient CPU latency and PTB-XL Fold 10 ectopy Beat-SQI.")
    parser.add_argument("--clinical-ckpt", type=Path, default=DEFAULT_CLINICAL_CKPT)
    parser.add_argument("--guard-ckpt", type=Path, default=DEFAULT_GUARD_CKPT)
    parser.add_argument("--cache-dir", type=str, default=None, help="Path to PTB-XL cache directory.")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--trials", type=int, default=150)
    parser.add_argument("--threads", type=int, default=None, help="Optional torch.set_num_threads override.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional output JSON path.")
    args = parser.parse_args()

    if args.threads is not None:
        torch.set_num_threads(args.threads)

    cache_dir = _find_ptbxl_cache(args.cache_dir)
    x4_3l, x4_4l, sample_src = _load_real_sample_pair(cache_dir)

    latency = benchmark_cpu_latency(
        clinical_ckpt=args.clinical_ckpt,
        guard_ckpt=args.guard_ckpt,
        sample_x4_3l=x4_3l,
        sample_x4_4l=x4_4l,
        warmup=args.warmup,
        trials=args.trials,
    )
    latency["sample_source"] = sample_src

    ectopy: Optional[Dict[str, Any]] = None
    if cache_dir is not None:
        ectopy = benchmark_ptbxl_ectopy_sqi(cache_dir=cache_dir, clinical_ckpt=args.clinical_ckpt)

    payload = {
        "cpu_latency": latency,
        "ptbxl_fold10_ectopy_sqi": ectopy,
    }
    print(json.dumps(payload, indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out_json.with_suffix(f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, args.out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
