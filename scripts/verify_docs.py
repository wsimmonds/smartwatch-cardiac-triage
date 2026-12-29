#!/usr/bin/env python3
"""Verify artifact checkpoint SHAs and published Markdown numbers against JSON artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

MODEL_WEIGHT_REL = Path("weights/asyncwatchnet_clinical.pt")
GUARD_WEIGHT_REL = Path("weights/asyncwatchnet_polarity_guard.pt")

MODEL_INDEPENDENT_ARTIFACTS = frozenset(
    {
        "asyncwatchnet_lead_pareto_devselect_1to5L.json",
        "asyncwatchnet_watch_st_step_time_domain_audit.json",
    }
)

VT_COHORT_MAP = {
    "MIMIC-IV Fold 9": "mimic_f9_boston",
    "PTB-XL Fold 10": "ptbxl_germany",
    "Georgia G12EC": "georgia_atlanta",
    "Chapman\u2013Shaoxing": "chapman_china",
    "Chapman-Shaoxing": "chapman_china",
}
VT_VARIANT_MAP = {
    "Clean Hospital": "clean_hospital",
    "Apple Watch S9 (+12 dB)": "apple_watch_s9_12db",
    "Apple Watch S9 (+6 dB)": "apple_watch_s9_6db",
}
COHORT_ARCHIVE_MAP = {
    "PTB-XL Fold 10 (Germany)": "ptbxl_f10",
    "MIMIC-IV Fold 9 (Boston, 20k sample)": "mimic_f9",
    "Georgia G12EC (Atlanta, ST-Elevation)": "georgia_10k",
    "Georgia G12EC (Territorial Ischemia)": "georgia_10k_terr_isch",
    "Chapman\u2013Shaoxing (China)": "chapman_45k",
    "Chapman-Shaoxing (China)": "chapman_45k",
}
COHORT_MONOTONIC_MAP = {
    "PTB-XL Fold 10 (Internal, Germany)": ("ptbxl_f10", "adaptive_mechanisms_rolling_best_sqi", "acute_h0_auroc"),
    "MIMIC-IV-ECG Fold 9 (Internal, unsampled)": ("mimic_f9_full", "adaptive_mechanisms_rolling_best_sqi", "acute_h0_auroc"),
    "Georgia G12EC \u2014 Primary STE (External)": ("georgia_10k", "primary_ste_mechanisms", "acute_h0_auroc"),
    "Georgia G12EC \u2014 Territorial Ischemia (External)": ("georgia_10k", "territorial_ischemia_mechanisms", "acute_h1_auroc"),
    "Chapman\u2013Shaoxing \u2014 Unstaged MI (External)": ("chapman_45k", "unstaged_snomed_mi_164865005_mechanisms", "acute_h0_auroc"),
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _strip_md(cell: str) -> str:
    return cell.replace("**", "").replace("`", "").strip()


def _parse_table_rows(text: str, header_prefix: str) -> list[list[str]]:
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.strip().startswith(header_prefix)), None)
    if start is None:
        raise AssertionError(f"Could not find table header starting with {header_prefix!r}")
    rows: list[list[str]] = []
    for ln in lines[start + 2 :]:
        if not ln.strip().startswith("|"):
            break
        cells = [_strip_md(c) for c in ln.strip().strip("|").split("|")]
        rows.append(cells)
    return rows


_TRACE: list[tuple[str, str, str, str, bool]] | None = None
_TRACE_GROUP: str = ""


def _record_trace(label: str, doc_val: str, expected_val: str, ok: bool) -> None:
    if _TRACE is not None:
        _TRACE.append((_TRACE_GROUP, label, doc_val, expected_val, ok))


def _expect_equal(errors: list[str], label: str, actual: str, expected: str) -> None:
    ok = actual == expected
    _record_trace(label, actual, expected, ok)
    if not ok:
        errors.append(f"{label}: doc={actual!r} != json={expected!r}")


def _expect_contains(errors: list[str], label: str, haystack: str, needle: str) -> None:
    ok = needle in haystack
    _record_trace(label, needle if ok else "<missing>", needle, ok)
    if not ok:
        errors.append(f"{label}: expected {needle!r} in {haystack!r}")


def check_artifact_checkpoint_shas(root: Path) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    notes: list[str] = []
    model_sha = _sha256(root / MODEL_WEIGHT_REL)
    guard_sha = _sha256(root / GUARD_WEIGHT_REL)

    for path in sorted((root / "artifacts").glob("*.json")):
        if path.name in MODEL_INDEPENDENT_ARTIFACTS:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        sha = data.get("checkpoint_sha256")
        if isinstance(sha, str) and sha:
            if len(sha) < 12 or not model_sha.startswith(sha):
                errors.append(f"artifacts/{path.name}: checkpoint_sha256={sha!r} != {model_sha[:16]}...")
            continue

        cp = data.get("checkpoints")
        if isinstance(cp, dict) and isinstance(cp.get("model"), dict):
            m_pref = str(cp["model"].get("sha256_prefix", ""))
            if len(m_pref) < 12 or not model_sha.startswith(m_pref):
                errors.append(f"artifacts/{path.name}: checkpoints.model.sha256_prefix={m_pref!r} != {model_sha[:16]}...")
            if isinstance(cp.get("polarity_guard"), dict):
                g_pref = str(cp["polarity_guard"].get("sha256_prefix", ""))
                if g_pref and (len(g_pref) < 12 or not guard_sha.startswith(g_pref)):
                    errors.append(
                        f"artifacts/{path.name}: checkpoints.polarity_guard.sha256_prefix={g_pref!r} != {guard_sha[:16]}..."
                    )
            continue

        errors.append(f"artifacts/{path.name}: missing checkpoint_sha256 metadata")

    return errors, notes


def check_readme_virtual_trial(root: Path, vt: dict) -> list[str]:
    errors: list[str] = []
    text = (root / "README.md").read_text(encoding="utf-8")
    rows = _parse_table_rows(text, "| Held-Out Cohort | Variant |")
    if len(rows) != 8:
        return [f"README.md virtual trial table: expected 8 rows, found {len(rows)}"]

    current_cohort = ""
    for row in rows:
        cohort_cell, variant_cell, auroc, flagged, fa, s959, s941 = row
        if cohort_cell:
            current_cohort = next((v for k, v in VT_COHORT_MAP.items() if k in cohort_cell), "")
        variant_key = VT_VARIANT_MAP.get(variant_cell, "")
        if not current_cohort or not variant_key:
            errors.append(f"README.md virtual trial row unrecognized: {cohort_cell!r} / {variant_cell!r}")
            continue
        mono = vt["cohorts"][current_cohort]["variants"][variant_key]["monotonic_3to4l"]
        bx, tz = mono["binary_exact"], mono["three_zone"]
        tag = f"README.md [{current_cohort} / {variant_key}]"
        _expect_equal(errors, f"{tag} AUROC", auroc, f"{bx['auroc']['mean']:.3f}")
        _expect_equal(errors, f"{tag} Flagged", flagged, f"{tz['acs_non_missed_pct']['mean']:.1f}%")
        _expect_equal(errors, f"{tag} Ctrl FA", fa, f"{tz['ctrl_fa_pct']['mean']:.2f}%")
        _expect_equal(errors, f"{tag} Sens@95.9%", s959, f"{bx['sens_at_95_9_spec_pct']['mean']:.1f}%")
        _expect_equal(errors, f"{tag} Sens@94.1%", s941, f"{bx['sens_at_94_1_spec_pct']['mean']:.1f}%")
    return errors


def check_overview_virtual_trial(root: Path, vt: dict) -> list[str]:
    errors: list[str] = []
    text = (root / "docs/overview.md").read_text(encoding="utf-8")
    rows = _parse_table_rows(text, "| Held-Out Cohort (N / Draw) | Waveform Variant |")
    if len(rows) != 12:
        return [f"docs/overview.md virtual trial table: expected 12 rows, found {len(rows)}"]

    current_cohort = ""
    for row in rows:
        cohort_cell, variant_cell, auroc, flagged, tq, fa, s959, s941 = row
        if cohort_cell:
            current_cohort = next((v for k, v in VT_COHORT_MAP.items() if k in cohort_cell), "")
        variant_key = VT_VARIANT_MAP.get(variant_cell, "")
        if not current_cohort or not variant_key:
            errors.append(f"docs/overview.md virtual trial row unrecognized: {cohort_cell!r} / {variant_cell!r}")
            continue
        mono = vt["cohorts"][current_cohort]["variants"][variant_key]["monotonic_3to4l"]
        bx, tz = mono["binary_exact"], mono["three_zone"]
        tag = f"docs/overview.md [{current_cohort} / {variant_key}]"
        _expect_equal(errors, f"{tag} AUROC", auroc, f"{bx['auroc']['mean']:.3f}")
        _expect_equal(errors, f"{tag} Flagged", flagged, f"{tz['acs_non_missed_pct']['mean']:.1f}%")
        _expect_equal(errors, f"{tag} T?", tq, f"{tz['overall_t_q_pct']['mean']:.1f}%")
        _expect_equal(errors, f"{tag} Ctrl FA", fa, f"{tz['ctrl_fa_pct']['mean']:.2f}%")
        _expect_equal(errors, f"{tag} Sens@95.9%", s959, f"{bx['sens_at_95_9_spec_pct']['mean']:.1f}%")
        _expect_equal(errors, f"{tag} Sens@94.1%", s941, f"{bx['sens_at_94_1_spec_pct']['mean']:.1f}%")
    return errors


def _sweep_auroc(cv: dict, task_prefix: str) -> float:
    for entry in cv["binary_multi_specificity_sweep"]:
        if entry["task"].startswith(task_prefix):
            return float(entry["regime_a_adaptive"]["auroc"])
    raise AssertionError(f"Sweep task not found: {task_prefix!r}")


def _adaptive_arm(suite: dict) -> dict:
    for key, val in suite.items():
        if key.startswith("adaptive") and isinstance(val, dict):
            return val
    raise AssertionError(f"Adaptive key missing in {list(suite.keys())}")


def _check_cohorts_monotonic_table(text: str, rem: dict, supp: dict) -> list[str]:
    errors: list[str] = []
    rows = _parse_table_rows(text, "| Held-Out Cohort (Split) | Usable ECGs |")
    if len(rows) != 5:
        return [f"docs/cohorts.md monotonic table: expected 5 rows, found {len(rows)}"]

    for cohort_cell, n_usable, scans, auroc_ci, cov_fn, sens, spec in rows:
        spec_tuple = COHORT_MONOTONIC_MAP.get(cohort_cell)
        if spec_tuple is None:
            errors.append(f"docs/cohorts.md monotonic row unrecognized: {cohort_cell!r}")
            continue
        ck, mkey, auc_key = spec_tuple
        c_obj = rem["cohorts"][ck]
        ad = _adaptive_arm(c_obj[mkey]["m1a_tq_monotonic_stepup"])
        auc = ad.get(auc_key) or supp["cohorts_full_3zone_ci95"]["georgia_10k_terr_isch"]["regime_a_adaptive"][auc_key]
        ac, ct = ad["zones"]["acute"], ad["zones"]["all_controls"]
        tag = f"docs/cohorts.md monotonic [{ck}/{mkey}]"
        _expect_equal(errors, f"{tag} Usable ECGs", n_usable, f"{c_obj['contingency_100pct_m1a']['n_usable_total']:,}")
        _expect_equal(errors, f"{tag} Mean Scans", scans, f"{ad['avg_scans']:.2f}")
        _expect_equal(
            errors,
            f"{tag} Primary AUROC",
            auroc_ci,
            f"{auc['point']:.3f} ({auc['ci95'][0]:.3f}\u2013{auc['ci95'][1]:.3f})",
        )
        _expect_equal(
            errors,
            f"{tag} Non-Missed Cov",
            cov_fn,
            f"{ac['rule_out_coverage']['pct']:.1f}% ({ac['safe_t_minus']['count']})",
        )
        _expect_equal(errors, f"{tag} Urgent Sens", sens, f"{ac['urgent_t_plus']['pct']:.1f}%")
        _expect_equal(errors, f"{tag} Ref Ctrl Spec", spec, f"{ct['rule_in_spec_pct']:.1f}%")
    return errors


def _check_cohorts_archive_table(text: str, cv: dict) -> list[str]:
    errors: list[str] = []
    rows = _parse_table_rows(text, "| Cohort | Evaluated ECGs |")
    if len(rows) != 5:
        return [f"docs/cohorts.md archive table: expected 5 rows, found {len(rows)}"]

    for cohort_cell, n_eval, auroc_pair, flagged, ri_sens, ri_spec in rows:
        key = COHORT_ARCHIVE_MAP.get(cohort_cell, "")
        if not key:
            errors.append(f"docs/cohorts.md archive row unrecognized: {cohort_cell!r}")
            continue
        cd = cv["cohorts"][key]
        ra, a4 = cd["regime_a_adaptive"], cd["always_4l"]
        tag = f"docs/cohorts.md [{key}]"
        _expect_equal(errors, f"{tag} Evaluated ECGs", n_eval, f"{ra['n_total']:,}")
        _expect_equal(errors, f"{tag} 4L AUROC", auroc_pair, f"{a4['acute_h0_auroc']:.3f} / {a4['acute_h1_auroc']:.3f}")
        _expect_equal(errors, f"{tag} Flagged", flagged, f"{ra['acute_cov_pct']:.1f}%")
        _expect_equal(errors, f"{tag} Urgent Sens", ri_sens, f"{ra['rule_in_sens_pct']:.1f}%")
        _expect_equal(errors, f"{tag} Ctrl Spec", ri_spec, f"{ra['rule_in_spec_pct']:.1f}%")
    return errors


def _check_cohorts_stress_and_footnote(text: str, cv: dict, rw: dict, rem: dict, ms: dict) -> list[str]:
    errors: list[str] = []

    if "four countries" in text.lower():
        errors.append("docs/cohorts.md: must not say 'four countries' (4 cohorts span 3 countries / 3 continents)")

    # Separate non-combined endpoint footnote
    footnote_checks = [
        ("MIMIC F9 H1 vs All Ctrls", f"{_sweep_auroc(cv, 'MIMIC F9: Active Non-STE Isch (H1) vs All Ctrls'):.3f}"),
        ("MIMIC F9 H0 vs All Ctrls", f"{_sweep_auroc(cv, 'MIMIC F9: Acute MI / STEMI (H0) vs All Ctrls'):.3f}"),
        ("MIMIC F9 H0 vs Pure Normal", f"{_sweep_auroc(cv, 'MIMIC F9: Acute MI / STEMI (H0) vs Pure Normal'):.3f}"),
        ("PTB-XL F10 Any Isch vs Pure Normal", f"{_sweep_auroc(cv, 'PTB-XL F10: Any Acute Isch (MI/ISC*) vs Pure Normal'):.3f}"),
        ("PTB-XL F10 Any Isch vs All Ctrls", f"{_sweep_auroc(cv, 'PTB-XL F10: Any Acute Isch (MI/ISC*) vs All Ctrls'):.3f}"),
        ("Georgia H1 vs Pure NSR", f"{_sweep_auroc(cv, 'Georgia 10k: Terr Non-STE Isch (H1) vs Pure NSR'):.3f}"),
        ("Georgia H0 vs Pure NSR", f"{_sweep_auroc(cv, 'Georgia 10k: Primary STE (non-BER, H0) vs Pure NSR'):.3f}"),
    ]
    footnote_line = next((ln for ln in text.splitlines() if "Separate non-combined endpoints" in ln), "")
    for label, val in footnote_checks:
        _expect_contains(errors, f"docs/cohorts.md footnote ({label})", footnote_line, f"`{val}`")

    # Stress & Real-Wearable Summary table (Primary Monotonic 3->4-Lead)
    rows = {r[0]: r[1] for r in _parse_table_rows(text, "| Stress / Real-Wearable Check | Result |")}
    if len(rows) != 4:
        errors.append(f"docs/cohorts.md stress table: expected 4 rows, found {len(rows)}")
        return errors

    mim_s = rem["cohorts"]["mimic_f9_full"]["adaptive_mechanisms_rolling_best_sqi"]["m1a_tq_monotonic_stepup"]
    mim_ad = _adaptive_arm(mim_s)["zones"]
    mim_s4 = mim_s["escalated_4l_s4"]["zones"]
    ga_ad = _adaptive_arm(rem["cohorts"]["georgia_10k"]["primary_ste_mechanisms"]["m1a_tq_monotonic_stepup"])["zones"]

    peric_tm = mim_ad["acute_pericarditis"]["safe_t_minus"]
    peric_s4 = mim_s4["acute_pericarditis"]
    mono_summary_line = next((ln for ln in text.splitlines() if "Under Monotonic 3\u21924-Lead across all" in ln), "")
    _expect_contains(errors, "Monotonic summary peric%", mono_summary_line, f"{peric_tm['pct']:.2f}%")
    _expect_contains(errors, "Monotonic summary Georgia BER%", mono_summary_line, f"{ga_ad['ber']['urgent_t_plus']['pct']:.2f}%")
    _expect_contains(errors, "Monotonic summary MIMIC BER%", mono_summary_line, f"{mim_ad['ber']['urgent_t_plus']['pct']:.2f}%")

    mimic_line = rows.get("Heart-Attack Mimic Safety", "")
    _expect_contains(errors, "Mimic peric M1a%", mimic_line, f"{peric_tm['pct']:.2f}%")
    _expect_contains(errors, "Mimic peric M1a count", mimic_line, f"{peric_tm['count']}/{mim_ad['acute_pericarditis']['n']}")
    _expect_contains(errors, "Mimic peric S4 count", mimic_line, f"{peric_s4['safe_t_minus']['count']}/{peric_s4['n']}")
    _expect_contains(errors, "Georgia BER FA", mimic_line, f"{ga_ad['ber']['urgent_t_plus']['pct']:.2f}%")
    _expect_contains(errors, "MIMIC BER FA", mimic_line, f"{mim_ad['ber']['urgent_t_plus']['pct']:.2f}%")

    mono_stress = ms["ptbxl_f10_monotonic_stress"]
    bode_line = rows.get("4 Commercial Smartwatch Filters", "")
    watch_keys = (
        ("applewatch_serie9", "Apple Watch S9"),
        ("samsunggalaxy6", "Galaxy Watch 6"),
        ("fitbitsense2", "Fitbit Sense 2"),
        ("withingsscanwatch", "Withings ScanWatch"),
    )
    for key, label in watch_keys:
        _expect_contains(errors, f"Bode {label}", bode_line, f"{mono_stress[key]['auroc']:.3f}")
        _expect_contains(errors, f"Bode {label} cov", bode_line, f"{mono_stress[key]['cov_pct']:.1f}%")

    noise_line = rows.get("PTB-XL F10 Motion-Noise Ladder", "")
    for key in ("clean_reference", "snr_12db", "snr_6db", "snr_0db", "burst_0dB_3s"):
        _expect_contains(errors, f"Noise {key} AUROC", noise_line, f"{mono_stress[key]['auroc']:.3f}")
        _expect_contains(errors, f"Noise {key} Cov", noise_line, f"{mono_stress[key]['cov_pct']:.1f}%")

    sj = rw["sjlife_live_apple_watch_s7_n243"]
    cl12 = rw["wecgdb_real_ami_wearable"]["clinical_12l_cr2_cr4_n92"]
    we = rw["wecgdb_real_ami_wearable"]["real_async_wearable_wi_wiii_wcr3_wcr5_n64"]
    dropped_stemi = int(cl12["n_stemi"]) - int(we["n_stemi"])
    wear_line = rows.get("Live Human Wearables", "")
    _expect_contains(errors, "SJLIFE alert%", wear_line, f"{sj['apple_alert_pct']:.1f}%")
    _expect_contains(errors, "SJLIFE alert count", wear_line, f"{sj['apple_alert_count'][0]}/{sj['apple_alert_count'][1]}")
    _expect_contains(errors, "SJLIFE concordance%", wear_line, f"{sj['zone_concordance_pct']:.1f}%")
    _expect_contains(errors, "wECGdb pre-PCI dropout", wear_line, f"{dropped_stemi}/{cl12['n_stemi']}")
    _expect_contains(errors, "wECGdb AUROC", wear_line, f"{we['stemi_uni_auroc']:.3f}")
    _expect_contains(errors, "wECGdb flagged%", wear_line, f"{we['stemi_cov_pct']:.1f}%")
    _expect_contains(errors, "wECGdb ctrl spec%", wear_line, f"{we['ctrl_tplus_spec_pct']:.1f}%")
    _expect_contains(errors, "wECGdb healthy spec%", wear_line, f"{we['hlth_tplus_spec_pct']:.1f}%")
    return errors


def check_cohorts_doc(root: Path, cv: dict, rw: dict, rem: dict, supp: dict, ms: dict) -> list[str]:
    text = (root / "docs/cohorts.md").read_text(encoding="utf-8")
    return (
        _check_cohorts_monotonic_table(text, rem, supp)
        + _check_cohorts_archive_table(text, cv)
        + _check_cohorts_stress_and_footnote(text, cv, rw, rem, ms)
    )


def _check_neural_model_specs(root: Path) -> list[str]:
    """Verify parameter counts, weight disk sizes, and head loss weights in neural-model.md and overview.md."""
    from asyncwatchnet.core.models.clinical import HEAD_LOSS_WEIGHTS_7, HEAD_NAMES_7, AsyncWatchNetClinical
    from asyncwatchnet.core.models.polarity_guard import LeadPolarityGuardNet

    errors: list[str] = []
    model = AsyncWatchNetClinical(n_heads=7)
    guard = LeadPolarityGuardNet()

    def _nparams(*mods) -> int:
        return sum(p.numel() for m in mods for p in m.parameters())

    p_enc = _nparams(model.t0, model.t1, model.t2, model.t3)
    p_pool = _nparams(model.p0, model.p1, model.p2, model.p3)
    p_trunk = _nparams(model.trunk)
    p_recip = _nparams(model.reciprocal)
    p_beat = _nparams(model.beat_encoder)
    p_phys = _nparams(model.phys_mlp)
    p_heads = _nparams(model.heads)
    p_1seed = _nparams(model)
    p_2seed = 2 * p_1seed
    p_guard = _nparams(guard)

    model_bytes = (root / MODEL_WEIGHT_REL).stat().st_size
    guard_bytes = (root / GUARD_WEIGHT_REL).stat().st_size
    model_mib = f"{model_bytes / (1024 ** 2):.1f} MiB"
    model_mb = f"{model_bytes / 1e6:.2f} MB"
    guard_kib = f"{guard_bytes / 1024:.0f} KiB"
    guard_kb = f"{guard_bytes / 1e3:.1f} KB"

    neural_p = root / "docs/architecture/neural-model.md"
    if neural_p.is_file():
        n_text = neural_p.read_text(encoding="utf-8")
        if "tower" in n_text.lower():
            errors.append("docs/architecture/neural-model.md: use 'encoder'/'encoders' instead of 'tower'/'towers'")
        param_checks = (
            ("t0..t3 params", f"`{p_enc:,}`"),
            ("p0..p3 params", f"`{p_pool:,}`"),
            ("trunk params", f"`{p_trunk:,}`"),
            ("reciprocal params", f"`{p_recip:,}`"),
            ("beat_encoder params", f"`{p_beat:,}`"),
            ("phys_mlp params", f"`{p_phys:,}`"),
            ("heads params", f"`{p_heads:,}`"),
            ("1-seed total params", f"**`{p_1seed:,}`**"),
            ("2-seed ensemble params", f"**`{p_2seed:,}`**"),
            ("polarity guard params", f"`{p_guard:,}`"),
            ("ensemble MiB size", model_mib),
            ("ensemble MB size", model_mb),
            ("guard KiB size", guard_kib),
            ("guard KB size", guard_kb),
        )
        for label, expected in param_checks:
            _expect_contains(errors, f"neural-model.md {label}", n_text, expected)
        for h_name, h_wt in zip(HEAD_NAMES_7, HEAD_LOSS_WEIGHTS_7, strict=True):
            _expect_contains(errors, f"neural-model.md head {h_name}", n_text, f"| `{h_name}` | `{h_wt:.2f}` |")

    overview_p = root / "docs/overview.md"
    if overview_p.is_file():
        ov_text = overview_p.read_text(encoding="utf-8")
        _expect_contains(errors, "overview.md ensemble params", ov_text, f"{p_2seed / 1e6:.2f}M")
        _expect_contains(errors, "overview.md single-member params", ov_text, f"{p_1seed / 1e6:.2f}M")
        _expect_contains(errors, "overview.md guard params", ov_text, f"{p_guard / 1e3:.1f}k")
        _expect_contains(errors, "overview.md guard KB", ov_text, f"{guard_bytes / 1024:.0f} KB")

    return errors


def _check_signal_and_capture_specs(root: Path) -> list[str]:
    """Verify DSP, Beat-SQI floor, and adaptive capture fallback constants in signal-and-capture.md."""
    import torch

    from asyncwatchnet.app.calibration.capture import BestSQIFallbackConfig
    from asyncwatchnet.core.signal.dsp import FS, SEG_LEN, SEG_LEN_4LEAD, SQI_PER_LEAD_FLOOR
    from asyncwatchnet.core.signal.filters import TRUNK_LPF_CUTOFF_HZ, TRUNK_LPF_TAPS
    from asyncwatchnet.core.triage.safety import strip_sqi_floor_for_k

    errors: list[str] = []
    sig_p = root / "docs/architecture/signal-and-capture.md"
    if not sig_p.is_file():
        return errors

    s_text = sig_p.read_text(encoding="utf-8")
    ckpt = torch.load(root / MODEL_WEIGHT_REL, map_location="cpu", weights_only=False)
    fb = BestSQIFallbackConfig.from_checkpoint(ckpt)

    checks = (
        ("sampling rate", f"`{int(FS)} Hz`"),
        ("LPF cutoff", f"`{TRUNK_LPF_CUTOFF_HZ:.1f} Hz`"),
        ("LPF taps", f"`{int(TRUNK_LPF_TAPS)}`-tap"),
        ("3L SEG_LEN", f"`{int(SEG_LEN)}`"),
        ("4L SEG_LEN_4LEAD", f"`{int(SEG_LEN_4LEAD)}`"),
        ("per-lead SQI floor", f"`>= {SQI_PER_LEAD_FLOOR:.2f}`"),
        ("3L strip SQI floor", f"`>= {strip_sqi_floor_for_k(3):.4f}`"),
        ("4L strip SQI floor", f"`>= {strip_sqi_floor_for_k(4):.4f}`"),
        ("fallback min SQI", f"`{fb.sqi_min_thr:.2f}`"),
        ("fallback 3L/4L mean SQI", f"`{fb.sqi_mean_thr_3l:.2f}` / `{fb.sqi_mean_thr_4l:.2f}`"),
    )
    for label, expected in checks:
        _expect_contains(errors, f"signal-and-capture.md {label}", s_text, expected)
    return errors


def check_limitations_doc(root: Path, rw: dict) -> list[str]:
    """Verify Polarity Guard prose numbers in docs/limitations.md against the wearable audit JSON."""
    errors: list[str] = []
    lim_p = root / "docs/limitations.md"
    if not lim_p.is_file():
        return errors

    text = lim_p.read_text(encoding="utf-8")
    pg = rw["polarity_guard_zero_shot_validation"]
    dev = pg["deveval_metrics"]
    we = pg["wecgdb_real_ami_wearable"]
    if int(we["real_wearable_n64_false_warn_lead_i"]) != 0 or int(we["real_wearable_n64_false_warn_chest"]) != 0:
        errors.append("limitations.md: JSON reports non-zero upright wearable polarity false warnings")
    _expect_contains(errors, "limitations.md polarity guard min sens", text, f"{dev['chest_inversion_sens_pct']:.1f}%")
    _expect_contains(
        errors,
        "limitations.md polarity guard max sens",
        text,
        f"{we['real_wearable_lead_i_inverted_caught_pct']:.1f}%",
    )
    _expect_contains(errors, "limitations.md polarity guard upright false warn", text, "0.0% false warnings")
    _expect_contains(errors, "limitations.md chest hand-swap sens", text, f"{dev['chest_hand_swap_sens_pct']:.1f}%")
    return errors


def check_architecture_explorer_html(root: Path, model_sha: str) -> list[str]:
    """Verify embedded PyTorch activation SHA prefix inside architecture.html matches weights/asyncwatchnet_clinical.pt."""
    errors: list[str] = []
    arch_p = root / "src/asyncwatchnet/app/evidence/architecture.html"
    if not arch_p.is_file():
        return errors

    html = arch_p.read_text(encoding="utf-8")
    m = re.search(r'sha256_prefix:"([0-9a-f]+)"', html)
    if not m:
        _record_trace("architecture.html sha256_prefix", "<missing>", model_sha[:12], False)
        errors.append("src/asyncwatchnet/app/evidence/architecture.html: missing embedded sha256_prefix")
    else:
        pref = m.group(1)
        ok_sha = len(pref) >= 12 and model_sha.startswith(pref)
        _record_trace("architecture.html sha256_prefix", pref, model_sha[: len(pref)], ok_sha)
        if not ok_sha:
            errors.append(
                f"src/asyncwatchnet/app/evidence/architecture.html: sha256_prefix={pref!r} != {model_sha[:16]}..."
            )
    no_tower = "Per-Lead Tower" not in html and "Waveform Towers" not in html
    _record_trace("architecture.html no stale Tower wording", "clean" if no_tower else "stale", "clean", no_tower)
    if not no_tower:
        errors.append("src/asyncwatchnet/app/evidence/architecture.html: stale 'Tower'/'Towers' wording in inspector")
    return errors


def check_architecture_docs(root: Path, deveval: dict, model_sha: str) -> list[str]:
    errors: list[str] = []
    triage_p = root / "docs/architecture/triage-and-calibration.md"
    if triage_p.is_file():
        t_text = triage_p.read_text(encoding="utf-8")
        lc4 = deveval["logit_combiner_4lead"]
        w1 = lc4["w_head1"]
        _expect_contains(
            errors,
            "triage-and-calibration.md combiner accepted_head0",
            t_text,
            f"accepted_head0 = {str(bool(lc4['accepted_head0'])).lower()}",
        )
        _expect_contains(
            errors,
            "triage-and-calibration.md combiner accepted_head1",
            t_text,
            f"accepted_head1 = {str(bool(lc4['accepted_head1'])).lower()}",
        )
        _expect_contains(errors, "triage-and-calibration.md combiner w_head1[3]", t_text, f"{w1[3]:.5f}")
        _expect_contains(errors, "triage-and-calibration.md combiner w_head1[6]", t_text, f"{w1[6]:.5f}")

    errors.extend(_check_neural_model_specs(root))
    errors.extend(_check_signal_and_capture_specs(root))
    errors.extend(check_architecture_explorer_html(root, model_sha))
    return errors


def _collect_artifact_provenance(root: Path, model_sha: str, guard_sha: str) -> list[tuple[str, str, str, str]]:
    """Return `(artifact_name, binding_type, embedded_sha_prefix, status)` for every JSON in `artifacts/`."""
    rows: list[tuple[str, str, str, str]] = []
    for path in sorted((root / "artifacts").glob("*.json")):
        if path.name in MODEL_INDEPENDENT_ARTIFACTS:
            rows.append((path.name, "model-independent", "—", "EXEMPT"))
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        sha = data.get("checkpoint_sha256")
        if isinstance(sha, str) and sha:
            ok = len(sha) >= 12 and model_sha.startswith(sha)
            rows.append((path.name, "clinical", sha[:16], "MATCH" if ok else "MISMATCH"))
            continue
        cp = data.get("checkpoints")
        if isinstance(cp, dict) and isinstance(cp.get("model"), dict):
            m_pref = str(cp["model"].get("sha256_prefix", ""))
            m_ok = len(m_pref) >= 12 and model_sha.startswith(m_pref)
            g_pref = ""
            g_ok = True
            if isinstance(cp.get("polarity_guard"), dict):
                g_pref = str(cp["polarity_guard"].get("sha256_prefix", ""))
                if g_pref:
                    g_ok = len(g_pref) >= 12 and guard_sha.startswith(g_pref)
            label = f"{m_pref[:12]} / {g_pref[:12]}" if g_pref else m_pref[:16]
            kind = "clinical + guard" if g_pref else "clinical"
            rows.append((path.name, kind, label, "MATCH" if (m_ok and g_ok) else "MISMATCH"))
            continue
        rows.append((path.name, "missing", "—", "MISSING"))
    return rows


def _print_verbose_report(
    root: Path,
    check_results: list[tuple[str, str, list[str]]],
    trace_rows: list[tuple[str, str, str, str, bool]],
    *,
    debug: bool,
) -> None:
    """Render artifact-to-checkpoint lineage, doc-verification counts, and optional value-by-value trace."""
    use_color = sys.stdout.isatty()
    c_bold = "\033[1m" if use_color else ""
    c_cyan = "\033[36m" if use_color else ""
    c_green = "\033[32m" if use_color else ""
    c_yellow = "\033[33m" if use_color else ""
    c_red = "\033[31m" if use_color else ""
    c_dim = "\033[2m" if use_color else ""
    c_reset = "\033[0m" if use_color else ""

    model_sha = _sha256(root / MODEL_WEIGHT_REL)
    guard_sha = _sha256(root / GUARD_WEIGHT_REL)
    rows = _collect_artifact_provenance(root, model_sha, guard_sha)

    print(f"\n{c_bold}{c_cyan}━━━ Artifact-to-Checkpoint Lineage ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━{c_reset}")
    print(f"  {c_bold}Clinical weights:{c_reset} {MODEL_WEIGHT_REL}  {c_dim}sha256:{c_reset}{model_sha[:16]}...")
    print(f"  {c_bold}Polarity guard:  {c_reset} {GUARD_WEIGHT_REL}  {c_dim}sha256:{c_reset}{guard_sha[:16]}...\n")

    w_name = max(len(r[0]) for r in rows)
    header = f"  {'Artifact JSON':<{w_name}}  {'Binding':<17}  {'Embedded SHA Prefix':<27}  Status"
    print(f"{c_bold}{header}{c_reset}")
    print(f"  {'-' * w_name}  {'-' * 17}  {'-' * 27}  ------")
    for name, kind, sha_pref, status in rows:
        color = c_green if status == "MATCH" else (c_yellow if status == "EXEMPT" else c_red)
        print(f"  {name:<{w_name}}  {kind:<17}  {sha_pref:<27}  {color}{status}{c_reset}")

    counts_by_group: dict[str, tuple[int, int]] = {}
    for grp, _, _, _, ok in trace_rows:
        passed, total = counts_by_group.get(grp, (0, 0))
        counts_by_group[grp] = (passed + (1 if ok else 0), total + 1)

    print(f"\n{c_bold}{c_cyan}━━━ Published Docs & Explorer Parity ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━{c_reset}")
    w_chk = max(len(label) for label, _, _ in check_results)
    w_src = max(len(src) for _, src, _ in check_results)
    print(f"  {c_bold}{'Document / Surface':<{w_chk}}  {'Source of Truth':<{w_src}}  {'Checks':>9}  Status{c_reset}")
    print(f"  {'-' * w_chk}  {'-' * w_src}  {'-' * 9}  ------")
    for label, src, errs in check_results:
        passed, total = counts_by_group.get(label, (1 if not errs else 0, 1))
        chk_str = f"{passed}/{total}"
        status_str = f"{c_green}PASS{c_reset}" if not errs else f"{c_red}FAIL ({len(errs)}){c_reset}"
        print(f"  {label:<{w_chk}}  {src:<{w_src}}  {chk_str:>9}  {status_str}")

    if debug:
        print(
            f"\n{c_bold}{c_cyan}━━━ Full Value-by-Value Trace ({len(trace_rows)} Checked Numbers & Specs) "
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━{c_reset}"
        )
        for label, src, _ in check_results:
            grp_rows = [r for r in trace_rows if r[0] == label]
            if not grp_rows:
                continue
            print(f"\n  {c_bold}{label}{c_reset}  {c_dim}<- {src}{c_reset}")
            w_lbl = max(len(r[1]) for r in grp_rows)
            w_doc = max(max(len(r[2]) for r in grp_rows), 9)
            w_exp = max(max(len(r[3]) for r in grp_rows), 12)
            print(f"    {c_dim}{'Check':<{w_lbl}}  {'Doc Value':<{w_doc}}  {'Source Value':<{w_exp}}  Status{c_reset}")
            for _, metric, doc_val, exp_val, ok in grp_rows:
                st = f"{c_green}MATCH{c_reset}" if ok else f"{c_red}DIFF{c_reset}"
                print(f"    {metric:<{w_lbl}}  {doc_val:<{w_doc}}  {exp_val:<{w_exp}}  {st}")
    else:
        print(f"\n  {c_dim}Tip: run `make verify DEBUG=1` (or `--debug`) to print all {len(trace_rows)} value-by-value checks.{c_reset}")
    print()


def verify_all(
    root: Path,
    *,
    check_commands_doc: bool = True,
    verbose: bool = False,
    debug: bool = False,
) -> tuple[list[str], list[str]]:
    global _TRACE, _TRACE_GROUP
    errors: list[str] = []
    notes: list[str] = []
    check_results: list[tuple[str, str, list[str]]] = []
    trace_rows: list[tuple[str, str, str, str, bool]] = []

    model_sha = _sha256(root / MODEL_WEIGHT_REL)
    sha_errs, sha_notes = check_artifact_checkpoint_shas(root)
    errors.extend(sha_errs)
    notes.extend(sha_notes)

    vt = json.loads((root / "artifacts/asyncwatchnet_salinas_virtual_trial.json").read_text(encoding="utf-8"))
    cv = json.loads((root / "artifacts/asyncwatchnet_clinical_validation.json").read_text(encoding="utf-8"))
    rw = json.loads(
        (root / "artifacts/asyncwatchnet_real_wearable_and_polarity_guard_audit.json").read_text(encoding="utf-8")
    )
    rem = json.loads((root / "artifacts/asyncwatchnet_remediation_supplement.json").read_text(encoding="utf-8"))
    supp = json.loads((root / "artifacts/asyncwatchnet_manuscript_supplement.json").read_text(encoding="utf-8"))
    ms = json.loads((root / "artifacts/asyncwatchnet_monotonic_stress_and_ablation.json").read_text(encoding="utf-8"))
    deveval = json.loads((root / "artifacts/asyncwatchnet_deveval_report.json").read_text(encoding="utf-8"))

    plan = (
        ("README.md (virtual trial table)", "salinas_virtual_trial.json", lambda: check_readme_virtual_trial(root, vt)),
        ("docs/overview.md (12-row virtual trial)", "salinas_virtual_trial.json", lambda: check_overview_virtual_trial(root, vt)),
        (
            "docs/cohorts.md (archive, monotonic, wearables)",
            "clinical_val + remediation + wearables + stress",
            lambda: check_cohorts_doc(root, cv, rw, rem, supp, ms),
        ),
        ("docs/limitations.md (Polarity Guard metrics)", "real_wearable_and_polarity_guard_audit.json", lambda: check_limitations_doc(root, rw)),
        (
            "docs/architecture/*.md + architecture.html",
            "live model + weights + DSP + deveval_report.json",
            lambda: check_architecture_docs(root, deveval, model_sha),
        ),
    )

    _TRACE = trace_rows
    try:
        for label, src, fn in plan:
            _TRACE_GROUP = label
            errs = fn()
            errors.extend(errs)
            check_results.append((label, src, errs))
    finally:
        _TRACE = None
        _TRACE_GROUP = ""

    if check_commands_doc:
        rc = subprocess.call(  # noqa: S603
            [sys.executable, str(root / "scripts/generate_commands_doc.py"), "--check"],
            cwd=str(root),
        )
        cmd_errs = ["docs/commands.md is out of date (run `make docs`)"] if rc != 0 else []
        errors.extend(cmd_errs)
        check_results.append(("docs/commands.md (CLI registry parity)", "live CLI Command subclasses", cmd_errs))

    if verbose or debug:
        _print_verbose_report(root, check_results, trace_rows, debug=debug)

    return errors, notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify artifact checkpoint SHAs and published doc numbers.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print artifact lineage and per-doc check summary.")
    parser.add_argument("--debug", action="store_true", help="Print every individual checked number (doc vs. source).")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parent.parent
    errors, notes = verify_all(root, verbose=args.verbose, debug=args.debug)
    for note in notes:
        print(f"[NOTE] {note}")
    if errors:
        for err in errors:
            print(f"[FAIL] {err}", file=sys.stderr)
        return 1
    print("[OK] Verified artifact checkpoint SHAs, doc numbers (README/overview/cohorts), and commands.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
