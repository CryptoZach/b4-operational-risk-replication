#!/usr/bin/env python3
"""Re-run the headline ensembles SAVING per-seed final records, then bootstrap the compression ratio.

Why this exists. `meshnet_oprisk_parallel.py` computes the 30-seed ensembles that produce the
paper's coefficients of variation, but writes only the aggregates: `results_summary.json` and
`ensemble_comparison.csv`. The per-seed final records, which are the sample the coefficients are
estimated FROM, are discarded. That is exactly the sample a confidence interval needs, so the
paper's Section 8.3 concession that "no confidence interval is reported on either the coefficients
or their ratio" was not a choice about rigour so much as a consequence of the harness throwing the
sample away.

That gap became load-bearing on 2026-07-21. Regenerating from the committed source moved the
competitor-shock compression ratio from 6.25x (economic-only) and 6.89x (with operational risk) to
5.53x and 5.37x, which REVERSES the paper's first headline finding. Before that reversal can be
acted on, someone has to answer whether either ordering is distinguishable from sampling noise at
n = 30. This script produces the sample that answers it.

Scenarios are restricted to competitor and regulatory by default. Competitor carries the headline.
Regulatory is included because the regenerated aggregates show the two scenarios disagreeing about
the direction, which is itself the finding, and a bootstrap on one without the other cannot show it.

Usage:
    python3 run_headline_ensemble_finals.py [--scenarios competitor regulatory] [--seeds 30]
                                            [--results DIR] [--boot 20000]
"""
import argparse
import json
import sys
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from meshnet_oprisk import run_simulation, SCENARIOS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BASE_SEED = 1000
NCPU = max(1, cpu_count() - 1)


def _one(args):
    sname, use_pid, seed, op_risk = args
    rec = run_simulation(sname, SCENARIOS[sname], use_pid, seed, op_risk=op_risk)[-1]
    return {
        "scenario": sname,
        "emission_model": "pid" if use_pid else "static",
        "op_risk": op_risk,
        "seed": seed,
        "N": rec["N"],
        "avg_reputation": rec.get("avg_reputation"),
        "op_exited_total": rec.get("op_exited_total"),
        "downtime_count": rec.get("downtime_count"),
    }


def cv(x):
    x = np.asarray(x, dtype=float)
    return x.std(ddof=1) / x.mean()


def bootstrap_ratio(pid, static, n_boot, rng):
    """Percentile bootstrap on the compression ratio CV(static) / CV(pid). Resamples each arm
    independently, which matches how the two arms were generated (same seeds, but the static and
    PID runs are separate simulations, not paired observations of one draw)."""
    pid, static = np.asarray(pid, float), np.asarray(static, float)
    out = np.empty(n_boot)
    for i in range(n_boot):
        p = rng.choice(pid, pid.size, replace=True)
        s = rng.choice(static, static.size, replace=True)
        cp = p.std(ddof=1) / p.mean()
        out[i] = (s.std(ddof=1) / s.mean()) / cp if cp > 0 else np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", default=["competitor", "regulatory"])
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--boot", type=int, default=20000)
    ap.add_argument("--boot-seed", type=int, default=42)
    args = ap.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)

    jobs = [(s, pid, BASE_SEED + k, op)
            for s in args.scenarios
            for k in range(args.seeds)
            for pid in (True, False)
            for op in (False, True)]
    print(f"Running {len(jobs)} configurations on {NCPU} workers "
          f"({args.scenarios}, {args.seeds} seeds, PID and static, both risk arms)", flush=True)

    with Pool(NCPU) as pool:
        rows = pool.map(_one, jobs)

    df = pd.DataFrame(rows)
    out_csv = args.results / "headline_ensemble_finals.csv"
    df.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv}: {len(df)} rows")

    rng = np.random.default_rng(args.boot_seed)
    report = {"n_seeds": args.seeds, "n_boot": args.boot, "scenarios": {}}

    for sname in args.scenarios:
        s = df[df.scenario == sname]
        entry = {}
        draws = {}
        for op in (False, True):
            pid = s[(s.emission_model == "pid") & (s.op_risk == op)]["N"].values
            sta = s[(s.emission_model == "static") & (s.op_risk == op)]["N"].values
            arm = "oprisk" if op else "baseline"
            b = bootstrap_ratio(pid, sta, args.boot, rng)
            draws[arm] = b
            entry[arm] = {
                "cv_pid": round(float(cv(pid)), 4),
                "cv_static": round(float(cv(sta)), 4),
                "ratio": round(float(cv(sta) / cv(pid)), 3),
                "ratio_ci95": [round(float(np.nanpercentile(b, 2.5)), 3),
                               round(float(np.nanpercentile(b, 97.5)), 3)],
                "mean_n_pid": round(float(pid.mean()), 1),
                "mean_n_static": round(float(sta.mean()), 1),
            }
        # The question is not what each ratio is, it is whether they differ.
        diff = draws["oprisk"] - draws["baseline"]
        lo, hi = np.nanpercentile(diff, [2.5, 97.5])
        entry["ratio_change_oprisk_minus_baseline"] = round(float(entry["oprisk"]["ratio"]
                                                                 - entry["baseline"]["ratio"]), 3)
        entry["ratio_change_ci95"] = [round(float(lo), 3), round(float(hi), 3)]
        entry["change_distinguishable_from_zero"] = bool(lo > 0 or hi < 0)
        entry["p_oprisk_ratio_exceeds_baseline"] = round(float(np.nanmean(diff > 0)), 4)
        report["scenarios"][sname] = entry

    out_json = args.results / "headline_bootstrap.json"
    out_json.write_text(json.dumps(report, indent=2))

    print("\n" + "=" * 78)
    print("COMPRESSION RATIO, BOOTSTRAPPED")
    print("=" * 78)
    for sname, e in report["scenarios"].items():
        print(f"\n{sname}:")
        for arm in ("baseline", "oprisk"):
            a = e[arm]
            print(f"  {arm:9s} CV pid {a['cv_pid']:.4f}  CV static {a['cv_static']:.4f}  "
                  f"ratio {a['ratio']:.3f}  95% CI [{a['ratio_ci95'][0]:.3f}, {a['ratio_ci95'][1]:.3f}]")
        print(f"  change (oprisk minus baseline): {e['ratio_change_oprisk_minus_baseline']:+.3f}  "
              f"95% CI [{e['ratio_change_ci95'][0]:+.3f}, {e['ratio_change_ci95'][1]:+.3f}]")
        print(f"  distinguishable from zero: {e['change_distinguishable_from_zero']}   "
              f"P(oprisk ratio > baseline ratio) = {e['p_oprisk_ratio_exceeds_baseline']:.3f}")
    print(f"\nWrote {out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
