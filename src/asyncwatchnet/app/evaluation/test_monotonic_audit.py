"""Unit specs for the inference-time Monotonic 3->4-Lead safety-gate ablation."""

from __future__ import annotations

import numpy as np

from asyncwatchnet.app.evaluation.monotonic_audit import evaluate_safety_gate_ablation


def _mock_conformal_cfg() -> dict:
    return {
        "unified_acute_triage": {
            "p_safe_ste_2d": {0: 0.10, 1: 0.15},
            "p_alert_ste_2d": {0: 0.80, 1: 0.75},
            "p_safe_isch_2d": {0: 0.10, 1: 0.15},
            "p_alert_isch_2d": {0: 0.80, 1: 0.75},
            "p_safe_peric_2d": {0: 0.05, 1: 0.05},
            "peric_urgent_thr": 0.50,
            "p_veto_ste_diff_2d": {0: 0.50, 1: 0.50},
        }
    }


def test_safety_gate_ablation_monotonic_lock_and_ber_brake_behave_monotonically() -> None:
    """Given synthetic 7-head predictions, the 4-row ablation reports all stages cleanly and demotes BER without creating T- misses."""
    n = 12
    p3 = np.full((n, 7), 0.02, dtype=np.float32)
    p4 = np.full((n, 7), 0.02, dtype=np.float32)
    sq3 = np.full((n, 3), 0.92, dtype=np.float32)
    sq4 = np.full((n, 4), 0.92, dtype=np.float32)

    # First 4 are acute positives; row 0 is 3L indeterminate -> 4L clear (caught by monotonic lock!)
    p3[0, 0], p4[0, 0] = 0.40, 0.05
    p3[1:4, 0], p4[1:4, 0] = 0.85, 0.90
    # Row 4 is a BER control triggering raw T+ that Stage-2 BER brake demotes to T?
    p3[4, 0], p4[4, 0] = 0.82, 0.82
    p3[4, 4], p4[4, 4] = 0.90, 0.90
    pd3 = np.where(np.arange(n) == 4, 0.20, 0.95).astype(np.float32)
    pd4 = np.where(np.arange(n) == 4, 0.20, 0.95).astype(np.float32)

    m_ac = np.arange(n) < 4
    m_ctrl = ~m_ac
    pat_ids = np.arange(n, dtype=np.int64)
    cfg = _mock_conformal_cfg()
    routing = {
        "esc_lo_ste": 0.15,
        "esc_hi_ste": 0.75,
        "esc_lo_isch": 0.15,
        "esc_hi_isch": 0.75,
        "tau_ber_mimic": 0.15,
        "tau_scar_mimic": 0.20,
        "tau_peric_escalate": 0.25,
    }

    out = evaluate_safety_gate_ablation(p3, sq3, p4, sq4, pd3, pd4, cfg, cfg, cfg, routing, m_ac, m_ctrl, pat_ids, n_boot=50)
    assert set(out.keys()) == {
        "i_2head_naive_3to4L",
        "ii_plus_monotonic_lock",
        "iii_plus_peric_block",
        "iv_plus_ber_brake_full",
    }
    assert out["i_2head_naive_3to4L"]["fn"] == 1
    assert out["ii_plus_monotonic_lock"]["fn"] == 0
    assert out["iv_plus_ber_brake_full"]["ctrl_fa_pct"] < out["iii_plus_peric_block"]["ctrl_fa_pct"]
    assert out["iv_plus_ber_brake_full"]["fn"] == 0
