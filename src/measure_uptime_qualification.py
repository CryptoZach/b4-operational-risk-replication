#!/usr/bin/env python3
"""Measure the uptime qualification rate that B4 Section 6.5's mechanism turns on.

Section 6.5 argues that reputation collapses because the share of operators reading above the 0.99
recovery threshold at a season boundary falls toward a tail probability, so the +1.0 award arrives
too rarely to offset the 15 percent seasonal decay. The paper states that mechanism qualitatively and
states the steady state E[r*] = (0.85 / 0.15) x E[net seasonal gain], but never measures the
qualification rate, so the loop is left open.

It can be closed cheaply. The uptime process is independent of the rest of the model: operational
downtime sets a recovery timer and a partial-failure flag but never writes the uptime variable (this
is the paper's Section 6.4 finding), and no other state feeds back into it. So the process can be
simulated on its own, exactly as `meshnet_model.py` implements it, without running the economy.

Implementation being reproduced, from meshnet_model.py:
  founders  : uptime = min(1.0, uptime_base + N(0, 0.01)), uptime_base by operator type
  entrants  : uptime = 0.95 + N(0, 0.02), regardless of type   (line 307)
  each epoch: uptime = min(1.0, max(0.5, uptime + N(0, 0.005)))  (line 249)
  award test: uptime > 0.99 at a 90-day season boundary          (line 338)

Usage: python3 measure_uptime_qualification.py [--paths N] [--seed S] [--json OUT]
"""
import argparse
import json
import sys

import numpy as np

# Mirrors meshnet_model.py create_operators: 40% high-commitment, 30% casual, 15% mercenary,
# remainder casual. Uptime bases 0.995 / 0.95 / 0.85.
TYPE_MIX = ((0.40, 0.995), (0.30, 0.95), (0.15, 0.85))
FOUNDER_INIT_SD = 0.01
ENTRANT_INIT_MEAN, ENTRANT_INIT_SD = 0.95, 0.02
WALK_SD = 0.005
CLIP_LO, CLIP_HI = 0.5, 1.0
THRESHOLD = 0.99
SEASON = 90
HORIZON = 1825


def _walk(u, steps, rng):
    for _ in range(steps):
        u = np.clip(u + rng.normal(0, WALK_SD, u.size), CLIP_LO, CLIP_HI)
    return u


def _founders(n, rng):
    parts = []
    assigned = 0
    for share, base in TYPE_MIX:
        k = int(n * share)
        parts.append(np.full(k, base))
        assigned += k
    parts.append(np.full(n - assigned, 0.95))  # remainder is casual
    return np.minimum(CLIP_HI, np.concatenate(parts) + rng.normal(0, FOUNDER_INIT_SD, n))


def _entrants(n, rng):
    return np.clip(ENTRANT_INIT_MEAN + rng.normal(0, ENTRANT_INIT_SD, n), CLIP_LO, CLIP_HI)


def measure(paths, seed):
    rng = np.random.default_rng(seed)
    checkpoints = [0, SEASON, 180, 365, 730, 1095, 1460, HORIZON]
    out = {"paths": paths, "seed": seed, "threshold": THRESHOLD, "cohorts": {}}

    for label, init in (("entrant", _entrants), ("founder", _founders)):
        u = init(paths, rng)
        prev = 0
        rows = {}
        for c in checkpoints:
            u = _walk(u, c - prev, rng)
            prev = c
            rows[c] = {
                "share_above_threshold": round(float(np.mean(u > THRESHOLD)), 5),
                "mass_at_ceiling": round(float(np.mean(u >= CLIP_HI)), 5),
                "mean_uptime": round(float(u.mean()), 5),
            }
        out["cohorts"][label] = rows

    # Long-run reference: a driftless walk on a clipped interval, started from uniform.
    u = _walk(rng.uniform(CLIP_LO, CLIP_HI, paths), 20000, rng)
    out["stationary"] = {
        "share_above_threshold": round(float(np.mean(u > THRESHOLD)), 5),
        "mass_at_ceiling": round(float(np.mean(u >= CLIP_HI)), 5),
    }

    # Close the loop against the paper's own steady-state relation:
    #   r(t+1) = 0.85 * (r(t) + 1 * I_qualify)  =>  E[r*] = (0.85 / 0.15) * E[per-season gain]
    q5 = out["cohorts"]["entrant"][HORIZON]["share_above_threshold"]
    out["predicted_steady_state_reputation_at_year5_rate"] = round((0.85 / 0.15) * q5, 4)
    q_inf = out["stationary"]["share_above_threshold"]
    out["predicted_steady_state_reputation_at_stationary_rate"] = round((0.85 / 0.15) * q_inf, 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--json", help="write the measurement here")
    args = ap.parse_args()

    res = measure(args.paths, args.seed)

    print(f"Uptime qualification rate, threshold {THRESHOLD}, {args.paths:,} paths, seed {args.seed}")
    for label, rows in res["cohorts"].items():
        print(f"\n  {label} cohort")
        print(f"    {'epoch':>6} {'years':>6} {'share>0.99':>11} {'at ceiling':>11} {'mean':>8}")
        for epoch, r in rows.items():
            print(f"    {epoch:>6} {epoch/365:>6.2f} {r['share_above_threshold']*100:>10.2f}%"
                  f" {r['mass_at_ceiling']*100:>10.2f}% {r['mean_uptime']:>8.4f}")

    s = res["stationary"]
    print(f"\n  stationary: share above threshold {s['share_above_threshold']*100:.2f}%,"
          f" mass at ceiling {s['mass_at_ceiling']*100:.2f}%")
    print(f"\n  Steady-state reputation implied by the paper's own E[r*] = (0.85/0.15) x E[gain]:")
    print(f"    at the year-5 qualification rate:   {res['predicted_steady_state_reputation_at_year5_rate']}")
    print(f"    at the stationary rate:             {res['predicted_steady_state_reputation_at_stationary_rate']}")
    print("    (compare against the measured economic-only year-5 average reputation)")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=2)
        print(f"\nWrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
