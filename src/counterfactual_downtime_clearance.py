#!/usr/bin/env python3
"""Section 6.5 counterfactual: seasonal clearance under a within-season downtime-count rule.

Why this exists. Section 6.5 contrasts the observed (smooth, no-plateau) reputation response to the
uptime recovery threshold against what a HYPOTHETICAL alternative rule would produce: one that gates
recovery on accumulated downtime days within the 90-day season rather than on a persistent uptime
state sampled at the boundary. Earlier text computed that counterfactual's clearance probability by
treating each day as an independent 0.5% downtime draw (Binomial(90, 0.005)). That idealization is
inconsistent with the model's own downtime process, in which downtime arrives in multi-day EPISODES:
an operator not already down starts an episode with per-epoch probability p_down, and the episode
lasts min(int(Exp(mean=3)) + 1, cap=42) days (meshnet_oprisk.py step 2, and the T_recover footnote).
Down-days therefore CLUSTER, so the seasonal down-day count is over-dispersed relative to the Binomial
and its mean is higher (about 1.5 against 0.45). This script reports both so the manuscript states the
model's own counterfactual rather than an idealization of it.

The clearance map: an uptime threshold t over a 90-day season admits down-days <= floor((1 - t) * 90).
For each t we report P(seasonal down-days <= that allowance) under (a) the exact independent-day
Binomial and (b) a Monte Carlo of the model's episodic process.

Output: working/results_v7_regenerated/counterfactual_downtime_clearance.json
Deterministic: fixed seed. No dependency on any battery run.

Usage:
    python3 counterfactual_downtime_clearance.py [--out DIR] [--paths N] [--seed S]
"""
import argparse
import json
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SEASON = 90
P_DOWN = 0.005          # per-epoch episode-start hazard among up-days (P_DOWN_BASE)
T_RECOVER_MEAN = 3      # exponential mean recovery, days
T_RECOVER_CAP = 42      # recovery cap (Filecoin auto-termination analog)
THRESHOLDS = [0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.93, 0.92, 0.91, 0.90]


def allowance(t):
    """Down-days admitted at uptime threshold t over the season."""
    return int((1.0 - t) * SEASON + 1e-9)


def binomial_clearance(t):
    """Exact P(down-days <= allowance) under independent Bernoulli(P_DOWN) days."""
    k = allowance(t)
    return sum(comb(SEASON, i) * P_DOWN ** i * (1 - P_DOWN) ** (SEASON - i) for i in range(k + 1))


def clustered_season_downdays(rng, n_paths):
    """Monte Carlo seasonal down-day counts under the model's episodic downtime process.

    Faithful to meshnet_oprisk.py: an operator not already down starts an episode with probability
    P_DOWN; on start the epoch is a down-day and the recovery timer is set to duration - 1 (the timer
    is decremented in the same epoch it is set, per the T_recover footnote); on a subsequent down epoch
    the timer decrements and the epoch counts as a down-day.
    """
    down_days = np.empty(n_paths, dtype=np.int32)
    for i in range(n_paths):
        dr = 0
        dd = 0
        for _ in range(SEASON):
            if dr <= 0:
                if rng.random() < P_DOWN:
                    dur = min(int(rng.exponential(T_RECOVER_MEAN)) + 1, T_RECOVER_CAP)
                    dd += 1
                    dr = dur - 1
            else:
                dd += 1
                dr -= 1
        down_days[i] = dd
    return down_days


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results_v7_regenerated")
    ap.add_argument("--paths", type=int, default=400000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    dd = clustered_season_downdays(rng, args.paths)

    rows = []
    for t in THRESHOLDS:
        k = allowance(t)
        rows.append({
            "threshold": t,
            "down_days_allowed": k,
            "clearance_independent_binomial": round(float(binomial_clearance(t)), 5),
            "clearance_clustered_montecarlo": round(float((dd <= k).mean()), 5),
        })

    out = {
        "description": "Section 6.5 counterfactual clearance for a within-season downtime-count rule",
        "season_days": SEASON,
        "p_down_per_epoch": P_DOWN,
        "t_recover_mean_days": T_RECOVER_MEAN,
        "t_recover_cap_days": T_RECOVER_CAP,
        "monte_carlo_paths": args.paths,
        "seed": args.seed,
        "mean_seasonal_downdays_clustered": round(float(dd.mean()), 4),
        "mean_seasonal_downdays_independent": round(SEASON * P_DOWN, 4),
        "note": (
            "Independent-day figures are the exact Binomial(90, 0.005) cumulative used in the earlier "
            "text; clustered figures are the model's own episodic process. Under clustering the count "
            "rule clears far more gradually and does not saturate across the swept range."
        ),
        "series": rows,
    }
    p = args.out / "counterfactual_downtime_clearance.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {p}")
    print(f"  mean seasonal down-days: clustered {out['mean_seasonal_downdays_clustered']} "
          f"vs independent {out['mean_seasonal_downdays_independent']}")
    for r in rows:
        print(f"  t={r['threshold']}  down<= {r['down_days_allowed']:2d}  "
              f"binom={r['clearance_independent_binomial']:.5f}  "
              f"clustered={r['clearance_clustered_montecarlo']:.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
