#!/usr/bin/env python3
"""Compute the supplementary headline quantities the reframe reports but the main
bootstrap file does not carry, into a single committed JSON so the manuscript quotes
of-record numbers rather than session-computed ones (dispatch G2 / HALT-3).

Three quantities, all resampled from the per-seed ensemble finals:

  1. P(compression ratio > 1) per scenario-by-arm cell. The reframe leads with the
     LEVEL (dispatch U1): the adaptive controller compresses dispersion against fixed
     emission in every cell. P(ratio > 1) quantifies how decisively each cell excludes
     parity, and it needs no multiplicity correction because it is not one comparison
     chosen from a family.

  2. The change in the CONTROLLER's own coefficient of variation (PID CV, oprisk minus
     economic-only) with a 95 percent interval, per scenario. This is the within-arm
     dispersion change session 90778 proposed and retracted as a headline; the reframe
     reports it as not distinguishable from zero (dispatch Section 3c, U1 caveat).

  3. A bootstrap power projection for the regulatory compression-ratio DELTA at seed
     counts 30/60/120/240, at alpha 0.05 and alpha 0.0167 (Bonferroni over three stress
     scenarios). This replaces Section 8.3's interval-absence limitation with what the
     intervals we now have imply about the sample size the effect needs (dispatch U2).

Usage:
    python3 compute_headline_supplementary.py [--finals CSV] [--out JSON]
                                              [--boot 20000] [--seed 42]
                                              [--power-outer 500] [--power-inner 1000]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def cv_rows(a):
    """Coefficient of variation along axis 1 (per bootstrap row)."""
    return a.std(ddof=1, axis=1) / a.mean(axis=1)


def boot_ratio(pid, static, n_boot, rng):
    """Percentile bootstrap of CV(static)/CV(pid), each arm resampled independently
    (matching run_headline_ensemble_finals.bootstrap_ratio: the two arms are separate
    simulations at the same seeds, not paired observations of one draw)."""
    k = pid.size
    ip = rng.integers(0, k, size=(n_boot, k))
    is_ = rng.integers(0, static.size, size=(n_boot, static.size))
    cvp = cv_rows(pid[ip])
    cvs = cv_rows(static[is_])
    return cvs / cvp


def boot_cv_change(base, op, n_boot, rng):
    """Bootstrap of CV(op) - CV(base) for one arm across the two risk modes."""
    ib = rng.integers(0, base.size, size=(n_boot, base.size))
    io = rng.integers(0, op.size, size=(n_boot, op.size))
    return cv_rows(op[io]) - cv_rows(base[ib])


def ratio_change_boot(pb, sb, po, so, n, n_boot, rng):
    """Bootstrap distribution of the ratio CHANGE (oprisk minus baseline) for a synthetic
    experiment of `n` seeds per arm. Used by the power projection."""
    ipb = rng.integers(0, pb.size, size=(n_boot, n))
    isb = rng.integers(0, sb.size, size=(n_boot, n))
    ipo = rng.integers(0, po.size, size=(n_boot, n))
    iso = rng.integers(0, so.size, size=(n_boot, n))
    r_base = cv_rows(sb[isb]) / cv_rows(pb[ipb])
    r_op = cv_rows(so[iso]) / cv_rows(po[ipo])
    return r_op - r_base


def power_projection(pb, sb, po, so, sizes, alphas, m_outer, m_inner, rng):
    """Nested-bootstrap power for detecting the regulatory ratio-change delta.

    Outer: draw a synthetic experiment of n seeds by resampling the empirical 30-seed
    ensembles (the alternative is the observed effect). Inner: bootstrap that experiment's
    ratio-change interval and count it significant when the two-sided interval at the given
    alpha excludes zero. Power is the share of significant experiments."""
    out = {}
    for n in sizes:
        for a in alphas:
            lo_pct, hi_pct = 100 * a / 2, 100 * (1 - a / 2)
            sig = 0
            for _ in range(m_outer):
                # one synthetic experiment of n seeds per arm
                epb = pb[rng.integers(0, pb.size, n)]
                esb = sb[rng.integers(0, sb.size, n)]
                epo = po[rng.integers(0, po.size, n)]
                eso = so[rng.integers(0, so.size, n)]
                deltas = ratio_change_boot(epb, esb, epo, eso, n, m_inner, rng)
                lo, hi = np.nanpercentile(deltas, [lo_pct, hi_pct])
                if lo > 0 or hi < 0:
                    sig += 1
            out[f"n{n}_alpha{a}"] = round(sig / m_outer, 3)
    return out


def arm_arrays(df, scenario):
    s = df[df.scenario == scenario]
    def arr(model, op):
        return s[(s.emission_model == model) & (s.op_risk == op)]["N"].to_numpy(float)
    return {
        "pid_base": arr("pid", False), "static_base": arr("static", False),
        "pid_op": arr("pid", True), "static_op": arr("static", True),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--finals", type=Path,
                    default=ROOT / "results_v7_regenerated" / "headline_ensemble_finals.csv")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results_v7_regenerated" / "headline_supplementary.json")
    ap.add_argument("--boot", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--power-outer", type=int, default=500)
    ap.add_argument("--power-inner", type=int, default=1000)
    args = ap.parse_args()

    df = pd.read_csv(args.finals)
    scenarios = list(dict.fromkeys(df.scenario))
    rng = np.random.default_rng(args.seed)

    report = {
        "source_finals": str(args.finals.relative_to(ROOT.parent)) if args.finals.is_relative_to(ROOT.parent) else str(args.finals),
        "n_seeds": int(df.groupby(["scenario", "emission_model", "op_risk"]).size().iloc[0]),
        "n_boot": args.boot,
        "seed": args.seed,
        "p_ratio_exceeds_1": {},
        "pid_cv_change": {},
        "power_regulatory_delta": {
            "method": "nested bootstrap; outer draws a synthetic n-seed experiment by "
                      "resampling the empirical ensembles, inner bootstraps its two-sided "
                      "ratio-change interval; power is the share whose interval excludes zero",
            "m_outer": args.power_outer, "m_inner": args.power_inner,
            "table": {},
        },
    }

    # 1. P(ratio > 1) per scenario-by-arm cell
    for sc in scenarios:
        a = arm_arrays(df, sc)
        cell = {}
        for arm, (pid, sta) in {"economic_only": (a["pid_base"], a["static_base"]),
                                "with_op_risk": (a["pid_op"], a["static_op"])}.items():
            b = boot_ratio(pid, sta, args.boot, rng)
            cell[arm] = {
                "ratio": round(float((sta.std(ddof=1) / sta.mean()) / (pid.std(ddof=1) / pid.mean())), 3),
                "ratio_ci95": [round(float(np.nanpercentile(b, 2.5)), 3),
                               round(float(np.nanpercentile(b, 97.5)), 3)],
                "p_ratio_gt_1": round(float(np.nanmean(b > 1)), 4),
            }
        report["p_ratio_exceeds_1"][sc] = cell

    # 2. PID CV change (oprisk minus economic-only), per scenario
    for sc in scenarios:
        a = arm_arrays(df, sc)
        b = boot_cv_change(a["pid_base"], a["pid_op"], args.boot, rng)
        report["pid_cv_change"][sc] = {
            "cv_pid_economic_only": round(float(a["pid_base"].std(ddof=1) / a["pid_base"].mean()), 4),
            "cv_pid_with_op_risk": round(float(a["pid_op"].std(ddof=1) / a["pid_op"].mean()), 4),
            "change": round(float((a["pid_op"].std(ddof=1) / a["pid_op"].mean())
                                  - (a["pid_base"].std(ddof=1) / a["pid_base"].mean())), 4),
            "change_ci95": [round(float(np.nanpercentile(b, 2.5)), 4),
                            round(float(np.nanpercentile(b, 97.5)), 4)],
            "distinguishable_from_zero": bool(np.nanpercentile(b, 2.5) > 0 or np.nanpercentile(b, 97.5) < 0),
        }

    # 3. Power projection on the regulatory ratio-change delta
    if "regulatory" in scenarios:
        a = arm_arrays(df, "regulatory")
        sizes = [30, 60, 120, 240]
        alphas = [0.05, 0.0167]
        tbl = power_projection(a["pid_base"], a["static_base"], a["pid_op"], a["static_op"],
                               sizes, alphas, args.power_outer, args.power_inner, rng)
        report["power_regulatory_delta"]["observed_delta"] = round(
            float((a["static_op"].std(ddof=1) / a["static_op"].mean()) / (a["pid_op"].std(ddof=1) / a["pid_op"].mean())
                  - (a["static_base"].std(ddof=1) / a["static_base"].mean()) / (a["pid_base"].std(ddof=1) / a["pid_base"].mean())), 3)
        for n in sizes:
            report["power_regulatory_delta"]["table"][f"n_{n}"] = {
                "alpha_0.05": tbl[f"n{n}_alpha0.05"],
                "alpha_0.0167": tbl[f"n{n}_alpha0.0167"],
            }

    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
