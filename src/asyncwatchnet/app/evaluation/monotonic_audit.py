"""Zero-retraining Monotonic 3->4-Lead hardware/motion/drift stress sweeps and 4-row safety-gate ablation."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from scipy.signal import butter, lfilter

from ...adapters.cli.base import Command, CommandStage, CommandTier, add_checkpoint_arg, add_runtime_args
from ...adapters.cohorts.georgia import ensure_georgia_10k_8lead_250hz
from ...adapters.cohorts.nstdb import ensure_nstdb_250hz
from ...adapters.cohorts.ptbxl import (
    build_ptbxl_6head_labels,
    ensure_ptbxl_f9_f10_250hz,
    ensure_ptbxl_f9_f10_lat3_250hz,
    ensure_ptbxl_metadata,
)
from ...adapters.cohorts.smartwatches import WATCH_DISPLAY_NAMES, ensure_smartwatch_bode_tfs_cached
from ...core.metrics.statistics import patient_clustered_auroc_ci95, patient_clustered_three_zone_summary
from ...core.models.clinical import load_clinical_checkpoint
from ...core.signal.dsp import (
    FS,
    apply_inter_lead_physiological_drift,
    derive_bipolar_8lead_chest,
    mix_nstdb_noise,
)
from ...core.signal.filters import apply_complex_transfer_function, reconstruct_minimum_phase_tf
from ...core.triage.routing import route_3l_to_4l_regime_a
from ...core.triage.safety import (
    apply_clinical_triage,
    apply_logit_combiner,
    compute_stage2_differential_probs,
)
from ..calibration.capture import BestSQIFallbackConfig
from .adaptive_audit import execute_mechanism_m1_tq_stepup
from .robustness_audit import _infer_3l_4l_pair, _inject_intermittent_motion_burst


def summarize_monotonic_arm(
    tri: Dict[str, np.ndarray],
    p_comb: np.ndarray,
    m_ac: np.ndarray,
    m_ctrl: np.ndarray,
    pat_ids: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 100,
) -> Dict[str, Any]:
    """Summarize AUROC, non-missed coverage, urgent sensitivity, and control specificity for a triage arm."""
    y_bin = np.concatenate([np.ones(int(m_ac.sum()), dtype=np.int64), np.zeros(int(m_ctrl.sum()), dtype=np.int64)])
    s_bin = np.concatenate([p_comb[m_ac, 0], p_comb[m_ctrl, 0]])
    c_bin = np.concatenate([pat_ids[m_ac], pat_ids[m_ctrl]])
    auc_d = patient_clustered_auroc_ci95(y_bin, s_bin, c_bin, n_boot=n_boot, seed=seed)
    ac_sum = patient_clustered_three_zone_summary(m_ac, tri, pat_ids, n_boot=n_boot, seed=seed + 1)
    ct_sum = patient_clustered_three_zone_summary(m_ctrl, tri, pat_ids, n_boot=n_boot, seed=seed + 2)
    return {
        "auroc": round(float(auc_d["point"]), 4),
        "auroc_ci95": [round(float(auc_d["ci95"][0]), 4), round(float(auc_d["ci95"][1]), 4)],
        "cov_pct": ac_sum["rule_out_coverage"]["pct"],
        "cov_ci95": ac_sum["rule_out_coverage"]["ci95"],
        "fn": int(ac_sum["safe_t_minus"]["count"]),
        "n_ac": int(ac_sum["n"]),
        "urgent_sens_pct": ac_sum["urgent_t_plus"]["pct"],
        "urgent_sens_ci95": ac_sum["urgent_t_plus"]["ci95"],
        "ctrl_spec_pct": ct_sum["rule_in_spec_pct"],
        "ctrl_fa_pct": ct_sum["urgent_t_plus"]["pct"],
        "ctrl_t_minus_pct": ct_sum["safe_t_minus"]["pct"],
    }


def evaluate_safety_gate_ablation(
    p3: np.ndarray,
    sq3: np.ndarray,
    p4: np.ndarray,
    sq4: np.ndarray,
    pd3: Optional[np.ndarray],
    pd4: Optional[np.ndarray],
    c3: Dict[str, Any],
    c4_always: Dict[str, Any],
    c4_routed: Dict[str, Any],
    routing_policy: Dict[str, Any],
    m_ac: np.ndarray,
    m_ctrl: np.ndarray,
    pat_ids: np.ndarray,
    *,
    n_boot: int = 1000,
) -> Dict[str, Dict[str, Any]]:
    """Run the 4-row inference-time safety-gate and routing ablation directly from frozen 7-head predictions."""
    hl4_t = np.ones(len(p4), dtype=bool)
    c3_noperic = copy.deepcopy(c3)
    c4_noperic = copy.deepcopy(c4_always)
    c4r_noperic = copy.deepcopy(c4_routed)
    for cfg in (c3_noperic, c4_noperic, c4r_noperic):
        unified = cfg["unified_acute_triage"]
        unified["p_safe_peric_2d"] = {0: 1.0, 1: 1.0, "0": 1.0, "1": 1.0}
        unified["peric_urgent_thr"] = 2.0

    t3_base = apply_clinical_triage(p3, sq3[:, :3], c3_noperic, has_lead4=None, p_ste_diff=None)
    t4_base = apply_clinical_triage(p4, sq4, c4r_noperic, has_lead4=hl4_t, p_ste_diff=None)
    esc_naive = route_3l_to_4l_regime_a(p3, sq3[:, :3], routing_policy)
    tri_i = {k: np.where(esc_naive, t4_base[k], t3_base[k]) for k in ("gate_pass", "pred_alert", "pred_safe", "pred_indet")}
    p_i = np.where(esc_naive[:, None], p4, p3)

    tri_ii, _, p_ii, _ = execute_mechanism_m1_tq_stepup(
        p3, sq3, c3_noperic, p4, sq4, c4_noperic, pd3=None, pd4=None, allow_joint_ultrasafe_s4_clear=False
    )
    tri_iii, _, p_iii, _ = execute_mechanism_m1_tq_stepup(
        p3, sq3, c3, p4, sq4, c4_always, pd3=None, pd4=None, allow_joint_ultrasafe_s4_clear=False
    )
    tri_iv, _, p_iv, _ = execute_mechanism_m1_tq_stepup(
        p3, sq3, c3, p4, sq4, c4_always, pd3=pd3, pd4=pd4, allow_joint_ultrasafe_s4_clear=False
    )

    return {
        "i_2head_naive_3to4L": summarize_monotonic_arm(tri_i, p_i, m_ac, m_ctrl, pat_ids, n_boot=n_boot, seed=500),
        "ii_plus_monotonic_lock": summarize_monotonic_arm(tri_ii, p_ii, m_ac, m_ctrl, pat_ids, n_boot=n_boot, seed=510),
        "iii_plus_peric_block": summarize_monotonic_arm(tri_iii, p_iii, m_ac, m_ctrl, pat_ids, n_boot=n_boot, seed=520),
        "iv_plus_ber_brake_full": summarize_monotonic_arm(tri_iv, p_iv, m_ac, m_ctrl, pat_ids, n_boot=n_boot, seed=530),
    }


def _load_ptbxl_f10(cache_dir: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    df_ptb = ensure_ptbxl_metadata(cache_dir)
    ptb_f910 = ensure_ptbxl_f9_f10_250hz(cache_dir, df_ptb)
    ptb_lat3 = ensure_ptbxl_f9_f10_lat3_250hz(cache_dir, df_ptb)
    idx_f10 = np.where(ptb_f910["fold"] == 10)[0]
    df_f10 = df_ptb[df_ptb["strat_fold"].isin([9, 10])].iloc[idx_f10].copy().reset_index(drop=True)
    x8_f10 = np.concatenate([ptb_f910["X5"][idx_f10].astype(np.float32), ptb_lat3[idx_f10].astype(np.float32)], axis=1)
    bip8_f10 = derive_bipolar_8lead_chest(x8_f10)
    y_f10, m_f10 = build_ptbxl_6head_labels(df_f10)
    f10_ctrl = (y_f10[:, 0] == 0) & (y_f10[:, 1] == 0) & (y_f10[:, 2] == 0) & (m_f10[:, 1] == 1)
    f10_ac = df_f10["is_acute"].values == 1
    return bip8_f10, f10_ac, f10_ctrl, df_f10["patient_id"].values


def _load_georgia_10k(cache_dir: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ga8_data, _ = ensure_georgia_10k_8lead_250hz(cache_dir)
    bip8_ga = derive_bipolar_8lead_chest(ga8_data["X8_full"].astype(np.float32))
    dx_g = [set(str(s).replace(" ", "").split(",")) - {""} for s in ga8_data["dx_full"]]

    def _gm(codes: set[str]) -> np.ndarray:
        return np.array([bool(s & codes) for s in dx_g], dtype=bool)

    g_mi = _gm({"164865005", "413444003"})
    g_terr = _gm({"426434006", "425419005", "425623009"})
    g_ste = _gm({"164931005"})
    g_qab = _gm({"164917005"})
    g_ere = _gm({"428417006"})
    g_ctrl = ~(g_mi | g_terr | g_ste | g_qab | _gm({"429622005", "164930006", "164934002", "428750005", "59931005"}))
    g_ste_clean = g_ste & (~g_ere)
    return bip8_ga, g_ste_clean, g_ctrl, np.arange(len(bip8_ga), dtype=np.int64)


def run_monotonic_stress_and_ablation_suite(
    checkpoint_path: str,
    cache_dir: str,
    out_artifacts_dir: str,
    *,
    device: torch.device,
    n_boot: int = 1000,
) -> Dict[str, Any]:
    """Run Monotonic 3->4-Lead hardware/motion/drift stress sweeps and 4-row safety-gate ablation."""
    t0 = time.time()
    os.makedirs(out_artifacts_dir, exist_ok=True)
    models, c4_always, c4_routed, c3, routing_policy, raw_ck, ckpt_sha = load_clinical_checkpoint(checkpoint_path, device)
    use_best_sqi = str(raw_ck.get("capture_mode", "best_sqi_2.5s_fb_5s")) == "best_sqi_2.5s_fb_5s"
    fb_cfg = BestSQIFallbackConfig.from_checkpoint(raw_ck)
    comb4 = raw_ck.get("logit_combiner_4lead") or c4_always.get("logit_combiner")
    comb3 = raw_ck.get("logit_combiner_3lead") or c3.get("logit_combiner")
    s2_4 = raw_ck.get("stage2_diff_4lead") or c4_always.get("stage2_diff")
    s2_3 = raw_ck.get("stage2_diff_3lead") or c3.get("stage2_diff")
    has_s2_4 = bool(s2_4 and s2_4.get("enabled"))
    has_s2_3 = bool(s2_3 and s2_3.get("enabled"))

    def _infer(x3_10: np.ndarray, x4_10: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        lg3, sq3, lg4, sq4 = _infer_3l_4l_pair(models, x3_10, x4_10, device=device, use_best_sqi=use_best_sqi, fb_cfg=fb_cfg)
        p3 = apply_logit_combiner(lg3, comb3)
        p4 = apply_logit_combiner(lg4, comb4)
        pd3 = compute_stage2_differential_probs(lg3, s2_3) if has_s2_3 else None
        pd4 = compute_stage2_differential_probs(lg4, s2_4) if has_s2_4 else None
        return p3, sq3, p4, sq4, pd3, pd4

    def _eval_m1a(x3_10: np.ndarray, x4_10: np.ndarray, m_ac: np.ndarray, m_ctrl: np.ndarray, pat_ids: np.ndarray, seed: int) -> Tuple[Dict[str, Any], Tuple[Any, ...]]:
        pack = _infer(x3_10, x4_10)
        p3, sq3, p4, sq4, pd3, pd4 = pack
        tri, esc, p_m1a, _ = execute_mechanism_m1_tq_stepup(
            p3, sq3, c3, p4, sq4, c4_always, pd3=pd3, pd4=pd4, allow_joint_ultrasafe_s4_clear=False
        )
        res = summarize_monotonic_arm(tri, p_m1a, m_ac, m_ctrl, pat_ids, n_boot=n_boot, seed=seed)
        res["mean_scans"] = round(float(3.0 + esc.mean()), 2)
        return res, pack

    bip8_f10, f10_ac, f10_ctrl, pat_f10 = _load_ptbxl_f10(cache_dir)
    stress: Dict[str, Any] = {}
    stress["clean_reference"], clean_pack = _eval_m1a(
        bip8_f10[:, [0, 1, 3], :], bip8_f10[:, [0, 1, 3, 5], :], f10_ac, f10_ctrl, pat_f10, 100
    )

    b_hp, a_hp = butter(2, 0.5 / (0.5 * FS), btype="high")
    bip8_iir = lfilter(b_hp, a_hp, bip8_f10, axis=-1).astype(np.float32)
    stress["causal_05hz_butterworth_iir"], _ = _eval_m1a(
        bip8_iir[:, [0, 1, 3], :], bip8_iir[:, [0, 1, 3, 5], :], f10_ac, f10_ctrl, pat_f10, 110
    )

    watch_tfs = ensure_smartwatch_bode_tfs_cached(cache_dir)
    for idx, slug in enumerate(WATCH_DISPLAY_NAMES):
        f_u, h_mp = reconstruct_minimum_phase_tf(watch_tfs[slug]["f_2048"], watch_tfs[slug]["h_2048_paired_bode"], n_fft=2048)
        bip8_w = apply_complex_transfer_function(bip8_f10, f_u, h_mp)
        stress[slug], _ = _eval_m1a(bip8_w[:, [0, 1, 3], :], bip8_w[:, [0, 1, 3, 5], :], f10_ac, f10_ctrl, pat_f10, 120 + idx * 10)

    nstdb = ensure_nstdb_250hz(cache_dir)
    rng_n = np.random.default_rng(40401)
    for idx, (lbl, snr_val) in enumerate((("snr_12db", 12.0), ("snr_6db", 6.0), ("snr_0db", 0.0))):
        xn3 = mix_nstdb_noise(bip8_f10[:, [0, 1, 3], :], snr_val, rng_n, nstdb)
        xn4 = mix_nstdb_noise(bip8_f10[:, [0, 1, 3, 5], :], snr_val, rng_n, nstdb)
        stress[lbl], _ = _eval_m1a(xn3, xn4, f10_ac, f10_ctrl, pat_f10, 160 + idx * 10)

    xb4 = _inject_intermittent_motion_burst(bip8_f10[:, [0, 1, 3, 5], :], nstdb, burst_len=750, snr_db=0.0, seed=40499)
    stress["burst_0dB_3s"], _ = _eval_m1a(xb4[:, :3, :], xb4, f10_ac, f10_ctrl, pat_f10, 190)

    xd4 = apply_inter_lead_physiological_drift(
        bip8_f10[:, [0, 1, 3, 5], :], rr_stretch_max=0.12, resp_amp_mod_max=0.25,
        gain_jitter_max=0.18, wander_mv_max=0.12, seed=202602,
    )
    stress["synth_60s_severe_drift"], _ = _eval_m1a(xd4[:, :3, :], xd4, f10_ac, f10_ctrl, pat_f10, 200)

    bip8_ga, ga_ac, ga_ctrl, ga_pat = _load_georgia_10k(cache_dir)
    ga_pack = _infer(bip8_ga[:, [0, 1, 3], :], bip8_ga[:, [0, 1, 3, 5], :])

    report: Dict[str, Any] = {
        "suite": "Monotonic 3->4-Lead Hardware/Motion/Drift Stress Sweeps & 4-Row Safety-Gate Ablation",
        "checkpoint_filename": os.path.basename(checkpoint_path),
        "checkpoint_sha256": ckpt_sha,
        "n_bootstrap": int(n_boot),
        "ptbxl_f10_monotonic_stress": stress,
        "safety_gate_ablation": {
            "ptbxl_f10": evaluate_safety_gate_ablation(
                *clean_pack, c3, c4_always, c4_routed, routing_policy, f10_ac, f10_ctrl, pat_f10, n_boot=n_boot
            ),
            "georgia_10k": evaluate_safety_gate_ablation(
                *ga_pack, c3, c4_always, c4_routed, routing_policy, ga_ac, ga_ctrl, ga_pat, n_boot=n_boot
            ),
        },
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out_path = os.path.join(out_artifacts_dir, "asyncwatchnet_monotonic_stress_and_ablation.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return report


class EvalMonotonicStressCommand(Command):
    name = "eval-monotonic-stress"
    help = "Run Monotonic 3->4-Lead smartwatch/motion/drift stress sweeps and 4-row inference-time safety-gate ablation."
    stage = CommandStage.EVALUATION
    tier = CommandTier.ADVANCED
    make_target = "eval-monotonic-stress"
    default_gpu = "L4"
    memory_gb = 16
    timeout_s = 1800
    expected_outputs = (
        ("artifacts/asyncwatchnet_monotonic_stress_and_ablation.json", "{out_dir}/asyncwatchnet_monotonic_stress_and_ablation.json"),
    )

    @classmethod
    def register_args(cls, parser: argparse.ArgumentParser) -> None:
        add_runtime_args(parser, default_provider="local", gpu_hint="L4")
        add_checkpoint_arg(parser)
        parser.add_argument("--n-boot", type=int, default=1000, help="Patient-clustered bootstrap replicates (default: 1000).")

    def run(self, args: argparse.Namespace, t0: float, *, use_modal: bool) -> int:
        from ..runtime import resolve_device

        if use_modal:
            raise NotImplementedError("eval-monotonic-stress runs locally in ~2 minutes on CPU/MPS; pass --provider local.")
        run_monotonic_stress_and_ablation_suite(
            checkpoint_path=args.checkpoint,
            cache_dir=args.cache_dir,
            out_artifacts_dir=args.out_dir,
            device=resolve_device(args.device),
            n_boot=args.n_boot,
        )
        print(f"[OK] Completed Monotonic 3->4-Lead stress & ablation audit in {time.time() - t0:.1f}s -> {os.path.abspath(args.out_dir)}")
        return 0
