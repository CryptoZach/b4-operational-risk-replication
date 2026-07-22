#!/usr/bin/env python3
"""Verify every headline number (abstract and Section 1) in B4 PAPER.md against the packaged files.

This is the claim-to-artifact checker for the B4 replication package. Each row below names a
headline quantity, the value the manuscript quotes for it, the packaged file it is read from,
and the exact field or derivation. The script reads each file, extracts the value, and checks it
matches the quoted number at the manuscript's stated precision. It exits non-zero if any row fails,
so a packaged result file drifting from the manuscript is caught mechanically rather than by eye.

Self-contained: needs only numpy and pandas (pinned in requirements-lock.txt) plus the standard
library. It does NOT import from src/, so it runs whether or not src/ has been added to the package.
The two reputation numbers are re-derived here with the same recipe derive_paper_numbers.py uses
(competitor scenario, PID emission arm, last avg_reputation), so the package is checkable on its own.

Usage (from the package root):
    python3 verify_claims.py [--results results_v7_regenerated]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PKG_ROOT = Path(__file__).resolve().parent


# ── Trajectory-based reputation derivation (mirrors src/derive_paper_numbers.py) ──────────────
def _competitor_pid(df):
    return (df[(df["scenario"] == "competitor") & (df["emission_model"] == "pid")]
            .sort_values("timestep").reset_index(drop=True))


def _untagged(df):
    """The seed-42 timeseries arm of the oprisk file, excluding the sweep/profile/rho/interaction
    records that share the same CSV."""
    mask = pd.Series(True, index=df.index)
    for col in ("sweep_param", "profile", "rho_corr", "interaction_label"):
        if col in df.columns:
            mask &= df[col].isna()
    return df[mask]


def _read(results, stem):
    for candidate in (results / f"{stem}.csv", results / f"{stem}.csv.gz"):
        if candidate.exists():
            return pd.read_csv(candidate)
    raise FileNotFoundError(f"{stem}.csv[.gz] not found under {results}")


def derive_reputation(results):
    """Returns (rep_final_baseline, rep_final_oprisk): year-5 average reputation, both arms, seed 42."""
    baseline = _read(results, "simulation_results_baseline")
    oprisk_all = _read(results, "simulation_results_oprisk")
    cb = _competitor_pid(baseline)
    co = _competitor_pid(_untagged(oprisk_all))
    return round(float(cb["avg_reputation"].iloc[-1]), 4), round(float(co["avg_reputation"].iloc[-1]), 4)


def ensemble_cell(ens, scenario, model, op_risk, col):
    """One cell of ensemble_comparison.csv, keyed by scenario / emission_model / op_risk."""
    truthy = ("true", "1")
    m = ((ens["scenario"] == scenario)
         & (ens["emission_model"] == model)
         & (ens["op_risk"].astype(str).str.lower().isin(truthy) == op_risk))
    hit = ens[m]
    if len(hit) != 1:
        raise ValueError(f"expected 1 row for {scenario}/{model}/op_risk={op_risk}, got {len(hit)}")
    return float(hit[col].iloc[0])


def ensemble_reputation_mean(finals, op_risk):
    """30-seed competitor/PID mean of avg_reputation from headline_ensemble_finals.csv (the
    Section 6.5 disclosure pair: the ensemble comparison the trajectory-quoted pair sits under)."""
    truthy = ("true", "1")
    m = ((finals["scenario"] == "competitor")
         & (finals["emission_model"] == "pid")
         & (finals["op_risk"].astype(str).str.lower().isin(truthy) == op_risk))
    hit = finals[m]
    if len(hit) != 30:
        raise ValueError(f"expected 30 competitor/pid seeds at op_risk={op_risk}, got {len(hit)}")
    return float(hit["avg_reputation"].mean())


def threshold_repair_value(results):
    """avg_reputation_year5 at the 0.95 threshold sweep point (the repair the abstract cites)."""
    sw = pd.read_csv(results / "gap2_reputation_sweep.csv")
    thr = sw[sw["sweep_type"] == "threshold"]
    hit = thr[np.isclose(thr["sweep_value"], 0.95)]
    return round(float(hit["avg_reputation_year5"].mean()), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=PKG_ROOT / "results_v7_regenerated")
    args = ap.parse_args()
    R = args.results if args.results.is_absolute() else (PKG_ROOT / args.results)

    hb = json.loads((R / "headline_bootstrap.json").read_text())
    hs = json.loads((R / "headline_supplementary.json").read_text())
    gr = json.loads((R / "gap_results_summary.json").read_text())
    rs = json.loads((R / "results_summary.json").read_text())
    uq = json.loads((R / "uptime_qualification.json").read_text())
    cf = json.loads((R / "counterfactual_downtime_clearance.json").read_text())
    ens = pd.read_csv(R / "ensemble_comparison.csv")

    def cf_at(threshold, key):
        for s in cf["series"]:
            if abs(float(s["threshold"]) - threshold) < 1e-9:
                return float(s[key])
        raise ValueError(f"no counterfactual series entry at threshold {threshold}")

    rep_base, rep_op = derive_reputation(R)
    six_ratios = [
        hb["scenarios"]["competitor"]["baseline"]["ratio"],
        hb["scenarios"]["competitor"]["oprisk"]["ratio"],
        hb["scenarios"]["regulatory"]["baseline"]["ratio"],
        hb["scenarios"]["regulatory"]["oprisk"]["ratio"],
        hs["p_ratio_exceeds_1"]["bear"]["economic_only"]["ratio"],
        hs["p_ratio_exceeds_1"]["bear"]["with_op_risk"]["ratio"],
    ]
    all_ci_lo = []
    for sc in ("competitor", "regulatory", "bear"):
        for arm in ("economic_only", "with_op_risk"):
            all_ci_lo.append(hs["p_ratio_exceeds_1"][sc][arm]["ratio_ci95"][0])

    # Each row: (id, abstract text, quoted value, actual value, ok?, source).
    # `ok` compares the packaged value to the manuscript's quoted number at the quoted precision.
    def rd(x, dp):
        return round(float(x), dp)

    rows = []

    def check(cid, text, quoted, actual, ok, source):
        rows.append((cid, text, quoted, actual, bool(ok), source))

    # ── Finding 1: compression ratio exceeds parity in every stress-scenario-by-arm cell ──────
    check("1a", "competitor economic-only compression ratio", "5.53", six_ratios[0],
          rd(six_ratios[0], 2) == 5.53, "headline_bootstrap.json: scenarios.competitor.baseline.ratio")
    check("1b", "competitor with-op-risk compression ratio", "5.37", six_ratios[1],
          rd(six_ratios[1], 2) == 5.37, "headline_bootstrap.json: scenarios.competitor.oprisk.ratio")
    check("1c", "regulatory economic-only compression ratio", "3.19", six_ratios[2],
          rd(six_ratios[2], 2) == 3.19, "headline_bootstrap.json: scenarios.regulatory.baseline.ratio")
    check("1d", "regulatory with-op-risk compression ratio", "6.41", six_ratios[3],
          rd(six_ratios[3], 2) == 6.41, "headline_bootstrap.json: scenarios.regulatory.oprisk.ratio")
    check("1e", "bear economic-only compression ratio", "4.34", six_ratios[4],
          rd(six_ratios[4], 2) == 4.34, "headline_supplementary.json: p_ratio_exceeds_1.bear.economic_only.ratio")
    check("1f", "bear with-op-risk compression ratio", "4.95", six_ratios[5],
          rd(six_ratios[5], 2) == 4.95, "headline_supplementary.json: p_ratio_exceeds_1.bear.with_op_risk.ratio")
    check("1g", "compression 'three to six fold' (range of the six cells)",
          "3 to 6", f"{min(six_ratios):.2f} to {max(six_ratios):.2f}",
          3.0 <= min(six_ratios) and max(six_ratios) <= 6.5,
          "min/max of the six cell ratios above")
    check("1h", "'every bootstrap interval excluding parity' (all lower CI bounds > 1.0)",
          "all > 1.0", f"min lower bound {min(all_ci_lo):.3f}", min(all_ci_lo) > 1.0,
          "headline_supplementary.json: p_ratio_exceeds_1.*.*.ratio_ci95[0]")

    # ── Finding 1, the shock-dependence: competitor null, regulatory increase ─────────────────
    cc = hb["scenarios"]["competitor"]
    rc = hb["scenarios"]["regulatory"]
    check("2a", "competitor compression-ratio change", "-0.16", cc["ratio_change_oprisk_minus_baseline"],
          rd(cc["ratio_change_oprisk_minus_baseline"], 2) == -0.16,
          "headline_bootstrap.json: scenarios.competitor.ratio_change_oprisk_minus_baseline")
    check("2b", "competitor ratio-change 95% CI", "[-3.47, +2.83]",
          str([rd(cc["ratio_change_ci95"][0], 2), rd(cc["ratio_change_ci95"][1], 2)]),
          rd(cc["ratio_change_ci95"][0], 2) == -3.47 and rd(cc["ratio_change_ci95"][1], 2) == 2.83,
          "headline_bootstrap.json: scenarios.competitor.ratio_change_ci95")
    check("3a", "regulatory compression-ratio change", "+3.22", rc["ratio_change_oprisk_minus_baseline"],
          rd(rc["ratio_change_oprisk_minus_baseline"], 2) == 3.22,
          "headline_bootstrap.json: scenarios.regulatory.ratio_change_oprisk_minus_baseline")
    check("3b", "regulatory ratio-change 95% CI", "[+0.10, +6.85]",
          str([rd(rc["ratio_change_ci95"][0], 2), rd(rc["ratio_change_ci95"][1], 2)]),
          rd(rc["ratio_change_ci95"][0], 2) == 0.10 and rd(rc["ratio_change_ci95"][1], 2) == 6.85,
          "headline_bootstrap.json: scenarios.regulatory.ratio_change_ci95")

    # ── Finding 1 mechanism: static side collapses under regulatory, controller holds ─────────
    v = ensemble_cell(ens, "regulatory", "static", False, "N_cv")
    check("4a", "regulatory static CV, economic-only", "0.31", v, rd(v, 2) == 0.31,
          "ensemble_comparison.csv: regulatory/static/op_risk=False N_cv")
    v = ensemble_cell(ens, "regulatory", "static", True, "N_cv")
    check("4b", "regulatory static CV, with op risk", "0.51", v, rd(v, 2) == 0.51,
          "ensemble_comparison.csv: regulatory/static/op_risk=True N_cv")
    v = ensemble_cell(ens, "regulatory", "static", True, "N_p5")
    check("5", "regulatory static 5th-percentile node count, with op risk", "1,466", v, round(v) == 1466,
          "ensemble_comparison.csv: regulatory/static/op_risk=True N_p5")
    v = ensemble_cell(ens, "regulatory", "pid", False, "N_cv")
    check("6a", "regulatory PID CV, economic-only", "0.10", v, rd(v, 2) == 0.10,
          "ensemble_comparison.csv: regulatory/pid/op_risk=False N_cv")
    v = ensemble_cell(ens, "regulatory", "pid", True, "N_cv")
    check("6b", "regulatory PID CV, with op risk", "0.08", v, rd(v, 2) == 0.08,
          "ensemble_comparison.csv: regulatory/pid/op_risk=True N_cv")
    v = ensemble_cell(ens, "regulatory", "pid", True, "N_p5")
    check("6c", "regulatory PID 5th-percentile node count, with op risk", "9,225", v, round(v) == 9225,
          "ensemble_comparison.csv: regulatory/pid/op_risk=True N_p5")

    # ── Finding 2: reputation collapse in the base protocol, deepened by the layer ────────────
    check("7", "economic-only year-5 average reputation", "0.2764", rep_base, rd(rep_base, 4) == 0.2764,
          "derived from simulation_results_baseline.csv.gz (competitor/PID, last avg_reputation)")
    check("8a", "with-layer year-5 average reputation (derived)", "0.1722", rep_op, rd(rep_op, 4) == 0.1722,
          "derived from simulation_results_oprisk.csv.gz (competitor/PID untagged, last avg_reputation)")
    check("8b", "with-layer year-5 average reputation (summary field)", "0.1722",
          rs["hypotheses"]["h3_avg_reputation_oprisk"],
          rd(rs["hypotheses"]["h3_avg_reputation_oprisk"], 4) == 0.1722,
          "results_summary.json: hypotheses.h3_avg_reputation_oprisk")
    finals = pd.read_csv(R / "results_all3" / "headline_ensemble_finals.csv")
    ens_rep_base = ensemble_reputation_mean(finals, False)
    ens_rep_op = ensemble_reputation_mean(finals, True)
    check("8c", "disclosed 30-seed ensemble economic-only mean reputation (Section 6.5)", "0.3103",
          ens_rep_base, rd(ens_rep_base, 4) == 0.3103,
          "results_all3/headline_ensemble_finals.csv: competitor/pid/op_risk=False, mean avg_reputation")
    check("8d", "disclosed 30-seed ensemble with-layer mean reputation (Section 6.5)", "0.1722",
          ens_rep_op, rd(ens_rep_op, 4) == 0.1722,
          "results_all3/headline_ensemble_finals.csv: competitor/pid/op_risk=True, mean avg_reputation")
    deepen = rep_base / rep_op
    check("9", "layer deepens the collapse by 'roughly 60 percent'", "~1.60x", f"{deepen:.3f}x",
          1.55 <= deepen <= 1.65, "ratio of economic-only to with-layer reputation")
    ens_deepen = ens_rep_base / ens_rep_op
    check("9b", "disclosed ensemble deepening 'roughly 80 percent' (Section 6.5)", "~1.80x",
          f"{ens_deepen:.3f}x", 1.75 <= ens_deepen <= 1.85,
          "ratio of ensemble economic-only to with-layer mean reputation")
    rep95 = threshold_repair_value(R)
    check("10", "lowering the threshold to 0.95 repairs it (year-5 reputation above collapse)",
          ">= ~1.0", f"{rep95:.3f}", rep95 >= 0.95,
          "gap2_reputation_sweep.csv: threshold sweep at 0.95, avg_reputation_year5 mean")

    # ── Section 1: competitor static CV falls (contrast with regulatory) ──────────────────────
    v = ensemble_cell(ens, "competitor", "static", False, "N_cv")
    check("11a", "competitor static CV, economic-only", "0.52", v, rd(v, 2) == 0.52,
          "ensemble_comparison.csv: competitor/static/op_risk=False N_cv")
    v = ensemble_cell(ens, "competitor", "static", True, "N_cv")
    check("11b", "competitor static CV, with op risk", "0.46", v, rd(v, 2) == 0.46,
          "ensemble_comparison.csv: competitor/static/op_risk=True N_cv")

    # ── Section 1: largest single-day node-count drop (the non-flash-crash) ───────────────────
    v = rs["hypotheses"]["h2_flash_crash_max_drop_pct"]
    check("12", "largest single-day node-count drop (month-18 competitor shock)", "25.0%", v,
          rd(v, 1) == 25.0, "results_summary.json: hypotheses.h2_flash_crash_max_drop_pct")

    # ── Section 1: regulatory 30-seed ensemble levels ─────────────────────────────────────────
    v = gr["regulatory_ensemble"]["pid_oprisk_mean"]
    check("13a", "regulatory PID mean nodes, with op risk (30-seed)", "10,585", v, round(v) == 10585,
          "gap_results_summary.json: regulatory_ensemble.pid_oprisk_mean")
    v = ensemble_cell(ens, "regulatory", "static", False, "N_mean")
    check("13b", "regulatory static mean nodes, economic-only", "10,658", v, round(v) == 10658,
          "ensemble_comparison.csv: regulatory/static/op_risk=False N_mean")
    v = gr["regulatory_ensemble"]["static_oprisk_mean"]
    check("13c", "regulatory static mean nodes, with op risk", "8,821", v, round(v) == 8821,
          "gap_results_summary.json: regulatory_ensemble.static_oprisk_mean")
    v = ensemble_cell(ens, "regulatory", "pid", False, "N_mean")
    check("13d", "regulatory PID mean nodes, economic-only", "10,368", v, round(v) == 10368,
          "ensemble_comparison.csv: regulatory/pid/op_risk=False N_mean")
    static_base = ensemble_cell(ens, "regulatory", "static", False, "N_mean")
    static_op = gr["regulatory_ensemble"]["static_oprisk_mean"]
    loss = 100 * (static_base - static_op) / static_base
    check("13e", "regulatory fixed-emission operator loss under op risk", "17%", f"{loss:.1f}%",
          16.0 <= loss <= 18.0, "derived: (static economic-only mean - static op-risk mean) / static economic-only mean")

    # ── Section 6.5 internal-consistency check (C2): uptime process predicts the collapse ─────
    v = uq["predicted_steady_state_reputation_at_year5_rate"]
    check("14", "uptime process predicts year-5 reputation (C2 consistency vs measured 0.2764)", "0.2638", v,
          rd(v, 4) == 0.2638, "uptime_qualification.json: predicted_steady_state_reputation_at_year5_rate")

    # ── Section 6.5 counterfactual (v8 item-11): clustered downtime clears gradually, no saturation ─
    v = cf_at(0.96, "clearance_independent_binomial")
    check("cf1", "independent-day binomial clearance at the 0.96 threshold", "0.9989", v,
          rd(v, 4) == 0.9989, "counterfactual_downtime_clearance.json: series[0.96].clearance_independent_binomial")
    below = [float(s["clearance_independent_binomial"]) for s in cf["series"] if float(s["threshold"]) <= 0.95]
    check("cf2", "independent-day binomial clearance from 0.95 downward", ">= 0.999", f"min {min(below):.4f}",
          min(below) >= 0.999, "counterfactual_downtime_clearance.json: series[threshold<=0.95].clearance_independent_binomial")
    clustered = [float(s["clearance_clustered_montecarlo"]) for s in cf["series"]]
    check("cf3", "clustered clearance range across the sweep (no saturation)", "0.64 to 0.97",
          f"{min(clustered):.2f} to {max(clustered):.2f}",
          rd(min(clustered), 2) == 0.64 and rd(max(clustered), 2) == 0.97 and max(clustered) < 1.0,
          "counterfactual_downtime_clearance.json: series[*].clearance_clustered_montecarlo")

    # ── Report ────────────────────────────────────────────────────────────────────────────────
    print(f"Verifying B4 headline claims against {R}")
    print("=" * 100)
    n_fail = 0
    for cid, text, quoted, actual, ok, source in rows:
        if not ok:
            n_fail += 1
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {cid:4s} {text}")
        print(f"         quoted {quoted!s:>16s} | packaged {actual!s:>16s} | {source}")
    print("=" * 100)
    print(f"  {len(rows) - n_fail}/{len(rows)} rows resolve. "
          + ("ALL CLAIM-TO-ARTIFACT ROWS PASS." if n_fail == 0 else f"{n_fail} MISMATCH(ES)."))
    print("  Two headline quantities are not simulation outputs and are not checked here:")
    print("    - the 624-configuration / 1,126-run battery accounting (a run-count, documented in README);")
    print("    - the ValOS (74 vectors, 64 controls) and NORS (36 objectives) taxonomy counts (external standards).")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
