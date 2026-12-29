#!/usr/bin/env python3
"""Promote a candidate AsyncWatchNet checkpoint + artifacts, archive previous JSONs, and update Markdown tables.

Strictly local file operations + optional `make` eval steps; NEVER runs `git add`, `git commit`, or `git push`.

Example:
    uv run --frozen python scripts/promote_release.py \\
        --weights-dir weights.candidate \\
        --out-dir artifacts_candidate \\
        --archive-label prev_release \\
        --provider modal
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

MODEL_FILENAME = "asyncwatchnet_clinical.pt"
GUARD_FILENAME = "asyncwatchnet_polarity_guard.pt"
CANONICAL_WEIGHTS_DIR = Path("weights")
CANONICAL_ARTIFACTS_DIR = Path("artifacts")

MODEL_INDEPENDENT_ARTIFACTS: tuple[str, ...] = (
    "asyncwatchnet_lead_pareto_devselect_1to5L.json",
    "asyncwatchnet_watch_st_step_time_domain_audit.json",
)

# Ordered list of (artifact_filename, make_target_or_None, uses_provider)
MODEL_DEPENDENT_ARTIFACTS: tuple[tuple[str, str | None, bool], ...] = (
    ("asyncwatchnet_deveval_report.json", None, False),
    ("asyncwatchnet_salinas_virtual_trial.json", "virtual-trial", True),
    ("asyncwatchnet_clinical_validation.json", "eval", True),
    ("asyncwatchnet_manuscript_supplement.json", "eval-supplement", True),
    ("asyncwatchnet_remediation_supplement.json", "audit", True),
    ("asyncwatchnet_monotonic_stress_and_ablation.json", "eval-monotonic-stress", False),
    ("asyncwatchnet_real_wearable_and_polarity_guard_audit.json", "wearables", False),
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _artifact_matches_sha(artifact_path: Path, model_sha: str, guard_sha: str | None) -> bool:
    """Return True iff `artifact_path` exists and its embedded checkpoint SHA matches `model_sha` (and guard if present)."""
    if not artifact_path.is_file():
        return False
    try:
        data = json.loads(artifact_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False

    sha = data.get("checkpoint_sha256")
    if isinstance(sha, str) and len(sha) >= 12:
        return model_sha.startswith(sha)

    cp = data.get("checkpoints")
    if isinstance(cp, dict) and isinstance(cp.get("model"), dict):
        m_pref = str(cp["model"].get("sha256_prefix", ""))
        if len(m_pref) < 12 or not model_sha.startswith(m_pref):
            return False
        if guard_sha and isinstance(cp.get("polarity_guard"), dict):
            g_pref = str(cp["polarity_guard"].get("sha256_prefix", ""))
            if g_pref and (len(g_pref) < 12 or not guard_sha.startswith(g_pref)):
                return False
        return True
    return False


def _replace_markdown_table(text: str, header_prefix: str, new_body_lines: list[str]) -> str:
    """Replace only the body rows of the Markdown table whose header starts with `header_prefix`."""
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.strip().startswith(header_prefix)), None)
    if start is None:
        raise ValueError(f"Table header not found: {header_prefix!r}")
    body_start = start + 2
    body_end = body_start
    while body_end < len(lines) and lines[body_end].strip().startswith("|"):
        body_end += 1
    updated = lines[:body_start] + new_body_lines + lines[body_end:]
    trailing_nl = "\n" if text.endswith("\n") else ""
    return "\n".join(updated) + trailing_nl


def _render_readme_virtual_trial_rows(vt: dict[str, Any]) -> list[str]:
    specs = (
        ("mimic_f9_boston", "**MIMIC-IV Fold 9** (Boston, N=309)"),
        ("ptbxl_germany", "**PTB-XL Fold 10** (Germany, N=100)"),
        ("georgia_atlanta", "**Georgia G12EC** (Atlanta, N=252)"),
        ("chapman_china", "**Chapman\u2013Shaoxing** (China, N=309)"),
    )
    rows: list[str] = []
    for cohort_key, cohort_label in specs:
        for idx, (var_key, var_label) in enumerate(
            (("clean_hospital", "Clean Hospital"), ("apple_watch_s9_12db", "Apple Watch S9 (+12 dB)"))
        ):
            mono = vt["cohorts"][cohort_key]["variants"][var_key]["monotonic_3to4l"]
            bx, tz = mono["binary_exact"], mono["three_zone"]
            c_cell = cohort_label if idx == 0 else ""
            rows.append(
                f"| {c_cell} | {var_label} | {bx['auroc']['mean']:.3f} | "
                f"{tz['acs_non_missed_pct']['mean']:.1f}% | {tz['ctrl_fa_pct']['mean']:.2f}% | "
                f"{bx['sens_at_95_9_spec_pct']['mean']:.1f}% | {bx['sens_at_94_1_spec_pct']['mean']:.1f}% |"
            )
    return rows


def _render_overview_virtual_trial_rows(vt: dict[str, Any]) -> list[str]:
    specs = (
        ("mimic_f9_boston", "**MIMIC-IV Fold 9** (Boston, N=309)"),
        ("ptbxl_germany", "**PTB-XL Fold 10** (Germany, N=100)"),
        ("georgia_atlanta", "**Georgia G12EC** (Atlanta, N=252)"),
        ("chapman_china", "**Chapman\u2013Shaoxing** (China, N=309)"),
    )
    variants = (
        ("clean_hospital", "Clean Hospital"),
        ("apple_watch_s9_12db", "Apple Watch S9 (+12 dB)"),
        ("apple_watch_s9_6db", "Apple Watch S9 (+6 dB)"),
    )
    rows: list[str] = []
    for cohort_key, cohort_label in specs:
        for idx, (var_key, var_label) in enumerate(variants):
            mono = vt["cohorts"][cohort_key]["variants"][var_key]["monotonic_3to4l"]
            bx, tz = mono["binary_exact"], mono["three_zone"]
            c_cell = cohort_label if idx == 0 else ""
            rows.append(
                f"| {c_cell} | {var_label} | {bx['auroc']['mean']:.3f} | "
                f"{tz['acs_non_missed_pct']['mean']:.1f}% | {tz['overall_t_q_pct']['mean']:.1f}% | "
                f"{tz['ctrl_fa_pct']['mean']:.2f}% | {bx['sens_at_95_9_spec_pct']['mean']:.1f}% | "
                f"{bx['sens_at_94_1_spec_pct']['mean']:.1f}% |"
            )
    return rows


def _sweep_auroc(cv: dict[str, Any], task_prefix: str) -> float:
    for entry in cv["binary_multi_specificity_sweep"]:
        if entry["task"].startswith(task_prefix):
            return float(entry["regime_a_adaptive"]["auroc"])
    raise ValueError(f"Sweep task not found: {task_prefix!r}")


def _adaptive_arm(suite: dict[str, Any]) -> dict[str, Any]:
    for key, val in suite.items():
        if key.startswith("adaptive") and isinstance(val, dict):
            return val
    raise ValueError(f"Adaptive key missing in {list(suite.keys())}")


def _render_cohorts_monotonic_rows(rem: dict[str, Any], supp: dict[str, Any]) -> list[str]:
    specs = (
        ("PTB-XL Fold 10 (Internal, Germany)", "ptbxl_f10", "adaptive_mechanisms_rolling_best_sqi", "acute_h0_auroc"),
        ("MIMIC-IV-ECG Fold 9 (Internal, unsampled)", "mimic_f9_full", "adaptive_mechanisms_rolling_best_sqi", "acute_h0_auroc"),
        ("Georgia G12EC \u2014 Primary STE (External)", "georgia_10k", "primary_ste_mechanisms", "acute_h0_auroc"),
        ("Georgia G12EC \u2014 Territorial Ischemia (External)", "georgia_10k", "territorial_ischemia_mechanisms", "acute_h1_auroc"),
        ("Chapman\u2013Shaoxing \u2014 Unstaged MI (External)", "chapman_45k", "unstaged_snomed_mi_164865005_mechanisms", "acute_h0_auroc"),
    )
    rows: list[str] = []
    for label, ck, mkey, auc_key in specs:
        c_obj = rem["cohorts"][ck]
        ad = _adaptive_arm(c_obj[mkey]["m1a_tq_monotonic_stepup"])
        auc = ad.get(auc_key) or supp["cohorts_full_3zone_ci95"]["georgia_10k_terr_isch"]["regime_a_adaptive"][auc_key]
        ac, ct = ad["zones"]["acute"], ad["zones"]["all_controls"]
        n_usable = c_obj["contingency_100pct_m1a"]["n_usable_total"]
        rows.append(
            f"| {label} | {n_usable:,} | {ad['avg_scans']:.2f} | "
            f"{auc['point']:.3f} ({auc['ci95'][0]:.3f}\u2013{auc['ci95'][1]:.3f}) | "
            f"{ac['rule_out_coverage']['pct']:.1f}% ({ac['safe_t_minus']['count']}) | "
            f"{ac['urgent_t_plus']['pct']:.1f}% | {ct['rule_in_spec_pct']:.1f}% |"
        )
    return rows


def _render_cohorts_archive_rows(cv: dict[str, Any]) -> list[str]:
    specs = (
        ("ptbxl_f10", "PTB-XL Fold 10 (Germany)"),
        ("mimic_f9", "MIMIC-IV Fold 9 (Boston, 20k sample)"),
        ("georgia_10k", "Georgia G12EC (Atlanta, ST-Elevation)"),
        ("georgia_10k_terr_isch", "Georgia G12EC (Territorial Ischemia)"),
        ("chapman_45k", "Chapman\u2013Shaoxing (China)"),
    )
    rows: list[str] = []
    for key, label in specs:
        cd = cv["cohorts"][key]
        ra, a4 = cd["regime_a_adaptive"], cd["always_4l"]
        rows.append(
            f"| {label} | {ra['n_total']:,} | {a4['acute_h0_auroc']:.3f} / {a4['acute_h1_auroc']:.3f} | "
            f"{ra['acute_cov_pct']:.1f}% | {ra['rule_in_sens_pct']:.1f}% | {ra['rule_in_spec_pct']:.1f}% |"
        )
    return rows


def _render_cohorts_footnote(cv: dict[str, Any]) -> str:
    m_h1 = _sweep_auroc(cv, "MIMIC F9: Active Non-STE Isch (H1) vs All Ctrls")
    m_h0 = _sweep_auroc(cv, "MIMIC F9: Acute MI / STEMI (H0) vs All Ctrls")
    m_h0_pn = _sweep_auroc(cv, "MIMIC F9: Acute MI / STEMI (H0) vs Pure Normal")
    p_pn = _sweep_auroc(cv, "PTB-XL F10: Any Acute Isch (MI/ISC*) vs Pure Normal")
    p_all = _sweep_auroc(cv, "PTB-XL F10: Any Acute Isch (MI/ISC*) vs All Ctrls")
    g_h1 = _sweep_auroc(cv, "Georgia 10k: Terr Non-STE Isch (H1) vs Pure NSR")
    g_h0 = _sweep_auroc(cv, "Georgia 10k: Primary STE (non-BER, H0) vs Pure NSR")
    return (
        "*Separate non-combined endpoints in `artifacts/asyncwatchnet_clinical_validation.json` "
        "(`binary_multi_specificity_sweep`, Regime-A adaptive AUROC): "
        f"**MIMIC F9** Active Non-STE Ischemia (`H1`, `n=964`) vs. All Controls = `{m_h1:.3f}` "
        f"(Acute MI/STEMI `H0`, `n=1,380` = `{m_h0:.3f}`, vs. Pure Normal = `{m_h0_pn:.3f}`); "
        f"**PTB-XL F10** Any Acute Ischemia (`MI/ISC*`, `n=247`) vs. Pure Normal = `{p_pn:.3f}` "
        f"(vs. All Controls = `{p_all:.3f}`); "
        f"**Georgia 10k** Territorial Non-STE Ischemia (`H1`, `n=1,568`) vs. Pure NSR = `{g_h1:.3f}` "
        f"(Primary STE `H0`, `n=98` = `{g_h0:.3f}`).*"
    )


def _render_cohorts_stress_rows(rem: dict[str, Any], ms: dict[str, Any], rw: dict[str, Any]) -> list[str]:
    mim_s = rem["cohorts"]["mimic_f9_full"]["adaptive_mechanisms_rolling_best_sqi"]["m1a_tq_monotonic_stepup"]
    mim_ad = _adaptive_arm(mim_s)["zones"]
    mim_s4 = mim_s["escalated_4l_s4"]["zones"]
    ga_ad = _adaptive_arm(rem["cohorts"]["georgia_10k"]["primary_ste_mechanisms"]["m1a_tq_monotonic_stepup"])["zones"]
    peric_tm = mim_ad["acute_pericarditis"]["safe_t_minus"]
    peric_s4 = mim_s4["acute_pericarditis"]

    mono_stress = ms["ptbxl_f10_monotonic_stress"]
    b_aw = mono_stress["applewatch_serie9"]
    b_gw = mono_stress["samsunggalaxy6"]
    b_fb = mono_stress["fitbitsense2"]
    b_wi = mono_stress["withingsscanwatch"]
    b_aucs = [b_aw["auroc"], b_gw["auroc"], b_fb["auroc"], b_wi["auroc"]]
    b_covs = [b_aw["cov_pct"], b_gw["cov_pct"], b_fb["cov_pct"], b_wi["cov_pct"]]
    b_fns = sum(int(x["fn"]) for x in (b_aw, b_gw, b_fb, b_wi))
    cov_lbl = f"{min(b_covs):.1f}%" if abs(max(b_covs) - min(b_covs)) < 1e-6 else f"{min(b_covs):.1f}% to {max(b_covs):.1f}%"

    sj = rw["sjlife_live_apple_watch_s7_n243"]
    cl12 = rw["wecgdb_real_ami_wearable"]["clinical_12l_cr2_cr4_n92"]
    we = rw["wecgdb_real_ami_wearable"]["real_async_wearable_wi_wiii_wcr3_wcr5_n64"]
    dropped_stemi = int(cl12["n_stemi"]) - int(we["n_stemi"])
    dropped_pct = 100.0 * dropped_stemi / max(int(cl12["n_stemi"]), 1)
    pg_we = (rw.get("polarity_guard_zero_shot_validation") or {}).get("wecgdb_real_ami_wearable") or {}
    pg_fw = int(pg_we.get("real_wearable_n64_false_warn_lead_i", 0)) + int(pg_we.get("real_wearable_n64_false_warn_chest", 0))

    return [
        (
            "| Heart-Attack Mimic Safety | "
            f"Acute pericarditis non-alert (`T\u2212`) error {peric_tm['pct']:.2f}% on unsampled MIMIC F9 "
            f"(`{peric_tm['count']}/{mim_ad['acute_pericarditis']['n']}`, "
            f"`{peric_s4['safe_t_minus']['count']}/{peric_s4['n']}` on escalated 4-lead scans); "
            f"benign early repolarization false urgent alerts (`T+`) {ga_ad['ber']['urgent_t_plus']['pct']:.2f}% on Georgia "
            f"(`n={ga_ad['ber']['n']}`) and {mim_ad['ber']['urgent_t_plus']['pct']:.2f}% on MIMIC F9 (`n={mim_ad['ber']['n']}`) |"
        ),
        (
            "| 4 Commercial Smartwatch Filters | "
            f"{cov_lbl} non-missed coverage (`{b_fns}` false negatives) across "
            f"Apple Watch S9 (`{b_aucs[0]:.3f}`), Galaxy Watch 6 (`{b_aucs[1]:.3f}`), "
            f"Fitbit Sense 2 (`{b_aucs[2]:.3f}`), and Withings ScanWatch (`{b_aucs[3]:.3f}`; "
            f"Monotonic 3\u21924L AUROC {min(b_aucs):.3f} to {max(b_aucs):.3f} on PTB-XL F10) |"
        ),
        (
            "| PTB-XL F10 Motion-Noise Ladder | "
            f"Monotonic 3\u21924L AUROC `{mono_stress['clean_reference']['auroc']:.3f}` "
            f"(clean, {mono_stress['clean_reference']['cov_pct']:.1f}% flagged), "
            f"`{mono_stress['snr_12db']['auroc']:.3f}` "
            f"(+12 dB, {mono_stress['snr_12db']['cov_pct']:.1f}%), "
            f"`{mono_stress['snr_6db']['auroc']:.3f}` "
            f"(+6 dB, {mono_stress['snr_6db']['cov_pct']:.1f}%), "
            f"`{mono_stress['snr_0db']['auroc']:.3f}` "
            f"(0 dB, {mono_stress['snr_0db']['cov_pct']:.1f}%), and "
            f"`{mono_stress['burst_0dB_3s']['auroc']:.3f}` "
            f"(0 dB 3 s burst, {mono_stress['burst_0dB_3s']['cov_pct']:.1f}%) |"
        ),
        (
            "| Live Human Wearables | "
            f"SJLIFE live Apple Watch S7 (`n={sj['apple_alert_count'][1]}` pairs): "
            f"`{sj['apple_alert_pct']:.1f}%` urgent false alerts "
            f"(`{sj['apple_alert_count'][0]}/{sj['apple_alert_count'][1]}`, "
            f"`{sj['zone_concordance_pct']:.1f}%` zone concordance); "
            f"wECGdb post-catheterization async wearable (`n={we['n_total']}`, pre-filtered `0.5\u2013100 Hz` "
            f"amplitude-scaled average beats; `{dropped_stemi}/{cl12['n_stemi']}` [{dropped_pct:.1f}%] STEMI patients "
            f"lacked pre-PCI wearable capture): STEMI AUROC **`{we['stemi_uni_auroc']:.3f}`** "
            f"(`{we['stemi_cov_pct']:.1f}%` flagged, `{we['ctrl_tplus_spec_pct']:.1f}%` all-control spec., "
            f"`{we['hlth_tplus_spec_pct']:.1f}%` healthy spec., `{pg_fw}` Lead-I/chest polarity false warnings) |"
        ),
    ]


def update_published_docs(
    root: Path,
    vt: dict[str, Any],
    cv: dict[str, Any],
    rw: dict[str, Any],
    rem: dict[str, Any],
    supp: dict[str, Any],
    ms: dict[str, Any],
    *,
    dry_run: bool,
) -> None:
    """Update README.md, docs/overview.md, and docs/cohorts.md tables from promoted JSON artifacts."""
    readme_p = root / "README.md"
    readme_new = _replace_markdown_table(
        readme_p.read_text(encoding="utf-8"),
        "| Held-Out Cohort | Variant |",
        _render_readme_virtual_trial_rows(vt),
    )

    overview_p = root / "docs" / "overview.md"
    overview_new = _replace_markdown_table(
        overview_p.read_text(encoding="utf-8"),
        "| Held-Out Cohort (N / Draw) | Waveform Variant |",
        _render_overview_virtual_trial_rows(vt),
    )

    cohorts_p = root / "docs" / "cohorts.md"
    cohorts_text = cohorts_p.read_text(encoding="utf-8")
    cohorts_text = _replace_markdown_table(
        cohorts_text,
        "| Held-Out Cohort (Split) | Usable ECGs |",
        _render_cohorts_monotonic_rows(rem, supp),
    )
    cohorts_text = _replace_markdown_table(
        cohorts_text,
        "| Cohort | Evaluated ECGs |",
        _render_cohorts_archive_rows(cv),
    )
    cohorts_lines = cohorts_text.splitlines()
    fn_idx = next((i for i, ln in enumerate(cohorts_lines) if "Separate non-combined endpoints" in ln), None)
    if fn_idx is None:
        raise ValueError("Could not find 'Separate non-combined endpoints' footnote in docs/cohorts.md")
    cohorts_lines[fn_idx] = _render_cohorts_footnote(cv)
    cohorts_text = "\n".join(cohorts_lines) + ("\n" if cohorts_text.endswith("\n") else "")
    cohorts_new = _replace_markdown_table(
        cohorts_text,
        "| Stress / Real-Wearable Check | Result |",
        _render_cohorts_stress_rows(rem, ms, rw),
    )

    if dry_run:
        print("[dry-run] Would update README.md, docs/overview.md, and docs/cohorts.md")
        return
    readme_p.write_text(readme_new, encoding="utf-8")
    overview_p.write_text(overview_new, encoding="utf-8")
    cohorts_p.write_text(cohorts_new, encoding="utf-8")
    print("[OK] Updated README.md, docs/overview.md, and docs/cohorts.md")


def regenerate_sha256sums(root: Path, *, dry_run: bool) -> None:
    """Regenerate SHA256SUMS.txt for the 2 canonical weights + all top-level artifacts/*.json."""
    rel_paths = [
        CANONICAL_WEIGHTS_DIR / GUARD_FILENAME,
        CANONICAL_WEIGHTS_DIR / MODEL_FILENAME,
        *sorted((root / CANONICAL_ARTIFACTS_DIR).glob("*.json")),
    ]
    lines: list[str] = []
    for p in rel_paths:
        abs_p = p if p.is_absolute() else (root / p)
        rel_s = abs_p.relative_to(root).as_posix()
        lines.append(f"{_sha256(abs_p)}  {rel_s}")
    content = "\n".join(lines) + "\n"
    if dry_run:
        print(f"[dry-run] Would write {len(lines)} entries to SHA256SUMS.txt")
        return
    (root / "SHA256SUMS.txt").write_text(content, encoding="utf-8")
    print(f"[OK] Regenerated SHA256SUMS.txt ({len(lines)} entries)")


def _run_missing_evals(
    root: Path,
    weights_dir: Path,
    out_dir: Path,
    model_sha: str,
    guard_sha: str | None,
    *,
    provider: str,
    gpu: str | None,
    run_missing: bool,
    dry_run: bool,
) -> None:
    missing: list[tuple[str, str | None, bool]] = []
    for fname, make_target, uses_provider in MODEL_DEPENDENT_ARTIFACTS:
        if not _artifact_matches_sha(out_dir / fname, model_sha, guard_sha):
            missing.append((fname, make_target, uses_provider))

    if not missing:
        print(f"[OK] All {len(MODEL_DEPENDENT_ARTIFACTS)} model-dependent artifacts already present & SHA-verified in {out_dir}")
        return

    for fname, make_target, uses_provider in missing:
        if make_target is None:
            raise FileNotFoundError(
                f"Required training report '{out_dir / fname}' is missing or has mismatched SHA for {weights_dir / MODEL_FILENAME}."
            )
        if not run_missing:
            raise FileNotFoundError(
                f"Missing or stale artifact '{out_dir / fname}' (re-run without --no-run-missing or run `make {make_target}`)."
            )
        cmd = ["make", make_target, f"WEIGHTS_DIR={weights_dir}", f"OUT_DIR={out_dir}"]
        if uses_provider:
            cmd.append(f"PROVIDER={provider}")
            if gpu:
                cmd.append(f"GPU={gpu}")
        print(f"[run] {' '.join(cmd)}", flush=True)
        if not dry_run:
            subprocess.run(cmd, cwd=str(root), check=True)  # noqa: S603
            if not _artifact_matches_sha(out_dir / fname, model_sha, guard_sha):
                raise RuntimeError(
                    f"Artifact '{out_dir / fname}' still does not match candidate SHA {model_sha[:12]} after `make {make_target}`."
                )


def promote_release(
    root: Path,
    *,
    weights_dir: Path,
    out_dir: Path,
    archive_label: str,
    provider: str = "modal",
    gpu: str | None = None,
    run_missing: bool = True,
    force_archive: bool = False,
    dry_run: bool = False,
    verify: bool = True,
) -> int:
    cand_model = weights_dir / MODEL_FILENAME
    if not cand_model.is_file():
        raise FileNotFoundError(f"Candidate clinical checkpoint not found: {cand_model}")
    cand_guard = weights_dir / GUARD_FILENAME
    model_sha = _sha256(cand_model)
    guard_sha = _sha256(cand_guard) if cand_guard.is_file() else None

    print(f"[promote] Candidate model: {cand_model} (sha256={model_sha[:12]}...)")
    if guard_sha:
        print(f"[promote] Candidate guard: {cand_guard} (sha256={guard_sha[:12]}...)")

    # 1. Run any missing/stale evaluation targets
    _run_missing_evals(
        root,
        weights_dir,
        out_dir,
        model_sha,
        guard_sha,
        provider=provider,
        gpu=gpu,
        run_missing=run_missing,
        dry_run=dry_run,
    )

    # 2. Archive previous model-dependent JSONs into artifacts/archive/<archive_label>/
    archive_dir = root / CANONICAL_ARTIFACTS_DIR / "archive" / archive_label
    if archive_dir.exists() and not force_archive:
        raise FileExistsError(
            f"Archive directory already exists: {archive_dir} (pass --force-archive or choose a new --archive-label)."
        )
    if dry_run:
        print(f"[dry-run] Would archive {len(MODEL_DEPENDENT_ARTIFACTS)} JSONs -> {archive_dir}")
    else:
        archive_dir.mkdir(parents=True, exist_ok=True)
        for fname, _, _ in MODEL_DEPENDENT_ARTIFACTS:
            src_old = root / CANONICAL_ARTIFACTS_DIR / fname
            if src_old.is_file():
                shutil.copy2(src_old, archive_dir / fname)
        print(f"[OK] Archived previous JSON artifacts -> {archive_dir.relative_to(root)}")

    # 3. Promote candidate weights & JSONs into canonical paths
    if dry_run:
        print(f"[dry-run] Would promote weights -> {CANONICAL_WEIGHTS_DIR} and JSONs -> {CANONICAL_ARTIFACTS_DIR}")
    else:
        dst_w = root / CANONICAL_WEIGHTS_DIR
        dst_w.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cand_model, dst_w / MODEL_FILENAME)
        if cand_guard.is_file():
            shutil.copy2(cand_guard, dst_w / GUARD_FILENAME)
        dst_a = root / CANONICAL_ARTIFACTS_DIR
        dst_a.mkdir(parents=True, exist_ok=True)
        for fname, _, _ in MODEL_DEPENDENT_ARTIFACTS:
            shutil.copy2(out_dir / fname, dst_a / fname)
        print(f"[OK] Promoted weights -> {CANONICAL_WEIGHTS_DIR}/ and {len(MODEL_DEPENDENT_ARTIFACTS)} JSONs -> {CANONICAL_ARTIFACTS_DIR}/")

    # 4. Auto-update published Markdown docs from the promoted JSONs
    if not dry_run:
        vt = json.loads((root / CANONICAL_ARTIFACTS_DIR / "asyncwatchnet_salinas_virtual_trial.json").read_text(encoding="utf-8"))
        cv = json.loads((root / CANONICAL_ARTIFACTS_DIR / "asyncwatchnet_clinical_validation.json").read_text(encoding="utf-8"))
        rw = json.loads((root / CANONICAL_ARTIFACTS_DIR / "asyncwatchnet_real_wearable_and_polarity_guard_audit.json").read_text(encoding="utf-8"))
        rem = json.loads((root / CANONICAL_ARTIFACTS_DIR / "asyncwatchnet_remediation_supplement.json").read_text(encoding="utf-8"))
        supp = json.loads((root / CANONICAL_ARTIFACTS_DIR / "asyncwatchnet_manuscript_supplement.json").read_text(encoding="utf-8"))
        ms = json.loads((root / CANONICAL_ARTIFACTS_DIR / "asyncwatchnet_monotonic_stress_and_ablation.json").read_text(encoding="utf-8"))
        update_published_docs(root, vt, cv, rw, rem, supp, ms, dry_run=False)
    else:
        print("[dry-run] Would update README.md, docs/overview.md, and docs/cohorts.md from promoted JSONs")

    # 5. Regenerate SHA256SUMS.txt
    regenerate_sha256sums(root, dry_run=dry_run)

    # 6. Run release verification (SHA-256, SBOM, verify_docs, pytest)
    if verify and not dry_run:
        print("[verify] Running scripts/verify_release.py ...", flush=True)
        rc = subprocess.call([sys.executable, str(root / "scripts" / "verify_release.py")], cwd=str(root))  # noqa: S603
        if rc != 0:
            return rc
    print("\n[DONE] Promotion complete (no git commit or push performed). Review `git status` and `git diff` before committing.")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Promote candidate AsyncWatchNet weights/artifacts, archive old JSONs, and update Markdown tables."
    )
    p.add_argument("--weights-dir", required=True, help="Candidate weights directory (e.g., weights.candidate).")
    p.add_argument("--out-dir", required=True, help="Candidate artifacts directory (e.g., artifacts_candidate).")
    p.add_argument("--archive-label", required=True, help="Subfolder name under artifacts/archive/ for previous JSONs (e.g., prev_release).")
    p.add_argument("--provider", default="modal", choices=("modal", "local", "gcp"), help="Compute provider for missing GPU eval targets.")
    p.add_argument("--gpu", default=None, help="Optional GPU override for missing eval targets (e.g., H100, B200).")
    p.add_argument("--no-run-missing", action="store_true", help="Fail instead of running missing evaluation targets.")
    p.add_argument("--force-archive", action="store_true", help="Allow overwriting an existing artifacts/archive/<label> directory.")
    p.add_argument("--skip-verify", action="store_true", help="Skip running scripts/verify_release.py at the end.")
    p.add_argument("--dry-run", action="store_true", help="Preview all actions without modifying any files or running commands.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(__file__).resolve().parent.parent
    wdir = Path(args.weights_dir)
    if not wdir.is_absolute():
        wdir = root / wdir
    odir = Path(args.out_dir)
    if not odir.is_absolute():
        odir = root / odir
    return promote_release(
        root,
        weights_dir=wdir,
        out_dir=odir,
        archive_label=args.archive_label,
        provider=args.provider,
        gpu=args.gpu,
        run_missing=not args.no_run_missing,
        force_archive=bool(args.force_archive),
        dry_run=bool(args.dry_run),
        verify=not args.skip_verify,
    )


if __name__ == "__main__":
    raise SystemExit(main())
