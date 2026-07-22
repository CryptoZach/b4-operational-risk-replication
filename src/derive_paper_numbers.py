#!/usr/bin/env python3
"""Re-derive every simulation-sourced number quoted in B4 PAPER.md from a results directory.

Written 2026-07-21 for the v7 regeneration cycle. Each recipe below was validated against the
archived result set first: run with --expect-archived and every derived value reproduces the
number the v6 manuscript quotes, which is what licenses using the same recipe on fresh runs.

Usage:
    python3 derive_paper_numbers.py [--results DIR] [--json OUT.json] [--compare BASELINE.json]

The point of --compare is the regeneration workflow: derive once from the archived results, once
from the regenerated results, and diff, so that every manuscript edit is driven by a measured
delta rather than by re-reading the paper and hoping nothing was missed.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_RESULTS = Path(__file__).resolve().parent.parent / "results"

# Manuscript values as they stand in the v6 candidate, keyed to the same identifiers the
# derivation emits. Used only for reporting drift; never for computing anything.
V6_QUOTED = {
    "cv_pid_baseline": 0.0871,
    "cv_pid_oprisk": 0.0825,
    "cv_static_baseline": 0.5440,
    "cv_static_oprisk": 0.5687,
    "compression_baseline": 6.25,
    "compression_oprisk": 6.89,
    "mean_n_pid_baseline": 10099.0,
    "mean_n_pid_oprisk": 10346.0,
    "p5_pid_baseline": 8880.0,
    "p5_pid_oprisk": 9041.0,
    "p5_static_baseline": 1049.0,
    "rep_final_baseline": 0.3239,
    "rep_final_oprisk": 0.1827,
    "op_exits_total": 1466,
    "downtime_count": 110,
    "window_mean_n_oprisk": 4737,
    "window_mean_n_baseline": 5851,
    "window_pct_lower": 19.0,
    "days_above_2x_oprisk": 238,
    "days_above_2x_baseline": 168,
    "days_above_1x_oprisk": 938,
    "days_above_1x_baseline": 812,
    "integral_neg_clamp_year_oprisk": 4.4,
    "integral_neg_clamp_year_baseline": 3.5,
    "max_drop_pct": 24.94,
    "max_drop_from": 11508,
    "max_drop_to": 8638,
    "largest_nonshock_drop_pct": 0.45,
    "days_to_regain_target": 56,
    "days_to_regain_preshock": 186,
    "reg_pid_mean_oprisk": 10802.0,
    "reg_pid_cv_oprisk": 0.0705,
    "reg_pid_p5_oprisk": 9628.0,
    "reg_static_mean_oprisk": 8271.0,
    "reg_static_cv_oprisk": 0.5614,
    "reg_static_p5_oprisk": 1030.0,
    "profile_mean_ethereum_like": 10119,
    "profile_mean_helium_like": 11000,
    "profile_mean_filecoin_like": 10608,
    "rho_cv_at_010": 0.083,
    "rho_cv_at_030": 0.106,
}

# The excess-emission window and the competitor-shock epoch are structural features of the
# scenario, not fitted quantities, so they stay fixed across regenerations.
WINDOW_START, WINDOW_END = 42, 279


def _competitor_pid(df):
    return (df[(df["scenario"] == "competitor") & (df["emission_model"] == "pid")]
            .sort_values("timestep").reset_index(drop=True))


def _regulatory_pid(df):
    return (df[(df["scenario"] == "regulatory") & (df["emission_model"] == "pid")]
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
    """Results land as .csv from a fresh run and as .csv.gz once archived; accept either."""
    for candidate in (results / f"{stem}.csv", results / f"{stem}.csv.gz"):
        if candidate.exists():
            return pd.read_csv(candidate)
    raise FileNotFoundError(f"{stem}.csv[.gz] not found under {results}")


def derive(results: Path) -> dict:
    out = {}
    baseline = _read(results, "simulation_results_baseline")
    oprisk_all = _read(results, "simulation_results_oprisk")
    ts_oprisk = _untagged(oprisk_all)

    cb = _competitor_pid(baseline)
    co = _competitor_pid(ts_oprisk)

    # ── Section 6.5 and 9: year-5 reputation, both arms, seed 42 ─────────────
    out["rep_final_baseline"] = round(float(cb["avg_reputation"].iloc[-1]), 4)
    out["rep_final_oprisk"] = round(float(co["avg_reputation"].iloc[-1]), 4)

    # ── Section 6.2: permanent operational exits over the run ───────────────
    out["op_exits_total"] = int(co["op_exited_total"].iloc[-1])
    out["downtime_count"] = int(co["downtime_count"].iloc[-1])
    out["final_n_oprisk_seed42"] = int(co["N"].iloc[-1])
    out["final_n_baseline_seed42"] = int(cb["N"].iloc[-1])

    # ── Excess-emission-window node counts: quoted by v6 Section 6.2, no longer printed by
    # the current manuscript; kept for V6_QUOTED drift reporting ──
    win_o = co[(co.timestep >= WINDOW_START) & (co.timestep <= WINDOW_END)]["N"].mean()
    win_b = cb[(cb.timestep >= WINDOW_START) & (cb.timestep <= WINDOW_END)]["N"].mean()
    out["window_mean_n_oprisk"] = int(round(win_o))
    out["window_mean_n_baseline"] = int(round(win_b))
    out["window_pct_lower"] = round(float(100 * (1 - win_o / win_b)), 1)

    # ── Emission-duration stats on the competitor trajectory: v6's Section 6.3 basis, kept
    # for V6_QUOTED drift reporting. The current Section 6.3 (Exhibit 2) illustrates the
    # regulatory trajectory; the numbers it prints are the *_regulatory_* keys below. ──
    for label, d in (("oprisk", co), ("baseline", cb)):
        out[f"days_above_2x_{label}"] = int((d["pid_emission_rate"] > 2.0).sum())
        out[f"days_above_1x_{label}"] = int((d["pid_emission_rate"] > 1.0).sum())
        lo = d["pid_integral"].min()
        first_lo = d[d["pid_integral"] <= lo + 1e-9]["timestep"].iloc[0]
        out[f"integral_neg_clamp_year_{label}"] = round(float(first_lo) / 365, 1)
        hi = d["pid_integral"].max()
        out[f"integral_ceiling_day_{label}"] = int(d[d["pid_integral"] >= hi - 1e-9]["timestep"].iloc[0])

    # ── Section 6.3 and Exhibit 2 as printed (regulatory shock, seed 42): emission-duration
    # and integral stats on the trajectory the exhibit visualizes ──
    rb = _regulatory_pid(baseline)
    ro = _regulatory_pid(ts_oprisk)
    for label, d in (("oprisk", ro), ("baseline", rb)):
        out[f"days_above_2x_regulatory_{label}"] = int((d["pid_emission_rate"] > 2.0).sum())
        out[f"days_above_1x_regulatory_{label}"] = int((d["pid_emission_rate"] > 1.0).sum())
        lo = d["pid_integral"].min()
        first_lo = d[d["pid_integral"] <= lo + 1e-9]["timestep"].iloc[0]
        out[f"integral_neg_clamp_year_regulatory_{label}"] = round(float(first_lo) / 365, 1)
        hi = d["pid_integral"].max()
        out[f"integral_ceiling_day_regulatory_{label}"] = int(d[d["pid_integral"] >= hi - 1e-9]["timestep"].iloc[0])

    # ── Section 6.4: the single-day drop structure ───────────────────────────
    n = co["N"].values
    drops = (n[:-1] - n[1:]) / np.maximum(n[:-1], 1)
    i = int(np.argmax(drops))
    out["max_drop_pct"] = round(float(drops[i] * 100), 2)
    out["max_drop_day"] = int(co["timestep"].iloc[i + 1])
    out["max_drop_from"] = int(n[i])
    out["max_drop_to"] = int(n[i + 1])
    others = np.delete(drops, i)
    out["largest_nonshock_drop_pct"] = round(float(others.max() * 100), 2)
    post = co.iloc[i + 1:]
    regain_target = post[post["N"] >= 10000]
    out["days_to_regain_target"] = (
        int(regain_target["timestep"].iloc[0] - co["timestep"].iloc[i + 1]) if len(regain_target) else None)
    regain_pre = post[post["N"] >= n[i]]
    out["days_to_regain_preshock"] = (
        int(regain_pre["timestep"].iloc[0] - co["timestep"].iloc[i + 1]) if len(regain_pre) else None)

    # ── Sections 6.1, 6.2, 6.6: the 30-seed ensemble statistics ──────────────
    summary_path = results / "results_summary.json"
    if summary_path.exists():
        s = json.loads(summary_path.read_text())
        for arm in ("baseline", "oprisk"):
            a = s.get(arm, {})
            out[f"cv_pid_{arm}"] = a.get("competitor_pid_cv")
            out[f"cv_static_{arm}"] = a.get("competitor_static_cv")
            out[f"compression_{arm}"] = a.get("variance_compression_ratio")
            out[f"mean_n_pid_{arm}"] = a.get("competitor_pid_mean")
            out[f"mean_n_static_{arm}"] = a.get("competitor_static_mean")
            out[f"p5_pid_{arm}"] = a.get("competitor_pid_5pct")
            out[f"p5_static_{arm}"] = a.get("competitor_static_5pct")

    # ── Sections 6.6 and 8.2: per-scenario CVs, the leg the v6 limitation ────
    # records as uncovered by any archived result set.
    ens_path = results / "ensemble_comparison.csv"
    if ens_path.exists():
        ens = pd.read_csv(ens_path)
        for _, row in ens.iterrows():
            arm = "oprisk" if str(row["op_risk"]).lower() in ("true", "1") else "baseline"
            key = f"{row['scenario']}_{row['emission_model']}_{arm}"
            out[f"cv_{key}"] = round(float(row["N_cv"]), 4)
            out[f"mean_{key}"] = round(float(row["N_mean"]), 0)
            out[f"p5_{key}"] = round(float(row["N_p5"]), 0)

    # ── Section 6.2 and 6.6: the regulatory 30-seed ensemble ────────────────
    gap_path = results / "gap_results_summary.json"
    if gap_path.exists():
        g = json.loads(gap_path.read_text())
        reg = g.get("regulatory_ensemble", {})
        out["reg_pid_mean_oprisk"] = reg.get("pid_oprisk_mean")
        out["reg_pid_cv_oprisk"] = reg.get("pid_oprisk_cv")
        out["reg_pid_p5_oprisk"] = reg.get("pid_oprisk_5pct")
        out["reg_static_mean_oprisk"] = reg.get("static_oprisk_mean")
        out["reg_static_cv_oprisk"] = reg.get("static_oprisk_cv")
        out["reg_static_p5_oprisk"] = reg.get("static_oprisk_5pct")
        rho = g.get("rho_reversal", {})
        out["rho_cv_at_010"] = rho.get("rho_010_cv")
        out["rho_cv_at_030"] = rho.get("rho_030_cv")
        out["rho_mean_at_030"] = rho.get("rho_030_mean_N")
        rep = g.get("reputation_threshold", {})
        out["critical_threshold"] = rep.get("critical_threshold")

    # ── Section 6.5, Exhibit 4: the threshold and decay sweeps ───────────────
    sweep_path = results / "gap2_reputation_sweep.csv"
    if sweep_path.exists():
        sw = pd.read_csv(sweep_path)
        thr = sw[sw["sweep_type"] == "threshold"]
        for t in (0.99, 0.95, 0.90):
            hit = thr[np.isclose(thr["sweep_value"], t)]
            if len(hit):
                out[f"rep_at_threshold_{str(t).replace('.', '')}"] = round(
                    float(hit["avg_reputation_year5"].mean()), 3)
        # The delta_rep = 0 arm at the default threshold: the paper leans on this reproducing
        # the economic-only baseline, so it is derived rather than asserted.
        d0 = sw[(sw["sweep_type"] == "delta_rep_at_099") & np.isclose(sw["sweep_value"], 0.0)]
        if len(d0):
            out["rep_at_delta_rep_zero_099"] = round(float(d0["avg_reputation_year5"].mean()), 3)
        # Slope across the threshold sweep, quoted as roughly 0.2 points per percentage point.
        if len(thr) >= 2:
            fit = np.polyfit(thr["sweep_value"].astype(float), thr["avg_reputation_year5"].astype(float), 1)
            out["rep_slope_per_pct_threshold"] = round(float(-fit[0] / 100), 3)

    # ── Section 6.6, Exhibit 6: protocol profile means ───────────────────────
    ex5_path = results / "exhibit5_multiseed.csv"
    if ex5_path.exists():
        ex5 = pd.read_csv(ex5_path)
        ncol = "final_N" if "final_N" in ex5.columns else "N"
        for name, grp in ex5.groupby("profile"):
            out[f"profile_mean_{name}"] = int(round(grp[ncol].mean()))

    # ── Section 6.6, Exhibit 5: the rho ensemble shape ───────────────────────
    rho_path = results / "gap4_rho_multiseed.csv"
    if rho_path.exists():
        r = pd.read_csv(rho_path)
        if "rho_corr" in r.columns:
            means = r.groupby("rho_corr")["N"].mean()
            out["rho_levels"] = int(len(means))
            out["rho_min_mean"] = int(round(means.min()))
            out["rho_min_mean_at"] = float(means.idxmin())
            out["rho_max_dev_pct_from_target"] = round(
                float((means - 10000).abs().max() / 100), 1)
            out["rho_levels_below_target"] = int((means < 10000).sum())

    return out


# ── Direction gates ──────────────────────────────────────────────────────────
# A regenerated number that MOVES is an edit. A regenerated number that moves far enough to
# REVERSE the sign of a headline claim is a paper-level event: the title, the abstract, and two
# sections would then assert the opposite of the result. Those two cases need different handling,
# and the difference must not depend on someone remembering to look. Each gate below names the
# claim, the comparison that decides it, and what the manuscript says if it fails.
def _reg_ratio(d, arm):
    """Regulatory compression ratio (static CV / PID CV) for arm in {'baseline','oprisk'}."""
    pid = d.get(f"cv_regulatory_pid_{arm}")
    sta = d.get(f"cv_regulatory_static_{arm}")
    return (sta / pid) if (pid and sta) else None


def _cell_ratios(d):
    """The six stress-scenario compression ratios (static CV / PID CV), one per scenario-by-arm cell.
    The reframed headline leads with the LEVEL: this ratio exceeds parity in every one of them."""
    r = [d.get("compression_baseline"), d.get("compression_oprisk")]  # competitor, both arms
    for sc in ("regulatory", "bear"):
        for arm in ("baseline", "oprisk"):
            pid, sta = d.get(f"cv_{sc}_pid_{arm}"), d.get(f"cv_{sc}_static_{arm}")
            r.append((sta / pid) if (pid and sta) else None)
    return r


# Post-reframe (2026-07-21): the gates guard the CURRENT claims. The first headline is no longer
# "operational risk improves competitor-shock compression" (that comparison is now a reported null);
# it is the LEVEL (compression exceeds parity in every cell) plus the REGULATORY increase. H4 is
# repointed to the one scenario the manuscript says it holds in. A regeneration that flips any of
# these is a paper-level event, exactly as before.
DIRECTION_GATES = [
    {
        "name": "compression-level-exceeds-parity",
        "claim": "the adaptive controller compresses dispersion against fixed-rate emission in every "
                 "stress-scenario-by-arm cell (the level the reframed headline leads with)",
        "test": lambda d: all((x is not None and x > 1.0) for x in _cell_ratios(d)),
        "report": lambda d: "cell ratios " + ", ".join(
            (f"{x:.2f}" if x is not None else "NA") for x in _cell_ratios(d)),
        "on_fail": "A cell no longer compresses dispersion. The abstract, Section 1, Section 6.2 and "
                   "Section 9 lead with the claim that every cell exceeds parity. HALT and surface.",
    },
    {
        "name": "regulatory-compression-increases",
        "claim": "operational risk INCREASES compression under sustained regulatory withdrawal (the "
                 "scenario the reframe promotes to the first finding)",
        "test": lambda d: (_reg_ratio(d, "oprisk") or 0) > (_reg_ratio(d, "baseline") or 9),
        "report": lambda d: (f"regulatory ratio {_reg_ratio(d, 'baseline'):.2f} -> "
                             f"{_reg_ratio(d, 'oprisk'):.2f}" if _reg_ratio(d, 'baseline') else "NA"),
        "on_fail": "The regulatory compression increase is the reframed first finding, in the title, "
                   "abstract, Section 1, Section 6.2 and Section 9. HALT and surface; do NOT "
                   "re-reframe without the author.",
    },
    {
        "name": "H3-collapse-precedes-the-layer",
        "claim": "the reputation collapse exists in the economic-only arm, so it is a base-protocol "
                 "defect the layer exposes rather than causes (the second headline finding)",
        "test": lambda d: (d.get("rep_final_baseline") or 9) < 1.0,
        "report": lambda d: f"economic-only year-5 reputation {d.get('rep_final_baseline')} "
                            f"(collapse threshold 1.0 on a 0 to 5 scale)",
        "on_fail": "The economic-only arm no longer collapses, so the base-protocol attribution "
                   "fails. HALT and surface; this reverses a reframing already made this cycle.",
    },
    {
        "name": "H3-layer-deepens-the-collapse",
        "claim": "the operational risk layer deepens the collapse rather than relieving it",
        "test": lambda d: (d.get("rep_final_oprisk") or 9) < (d.get("rep_final_baseline") or 0),
        "report": lambda d: f"reputation {d.get('rep_final_baseline')} economic-only "
                            f"-> {d.get('rep_final_oprisk')} with the layer",
        "on_fail": "The layer no longer deepens the collapse. HALT and surface.",
    },
    {
        "name": "H4-holds-only-under-regulatory",
        "claim": "fixed-rate emission gets relatively worse under operational risk in the one stress "
                 "scenario the manuscript says it does, sustained regulatory withdrawal (Section 6.6)",
        "test": lambda d: (d.get("cv_regulatory_static_oprisk") or 0) > (d.get("cv_regulatory_static_baseline") or 9),
        "report": lambda d: f"regulatory static CV {d.get('cv_regulatory_static_baseline')} "
                            f"-> {d.get('cv_regulatory_static_oprisk')}",
        "on_fail": "Sections 6.6 and 8.2 report H4 as holding under regulatory shock. HALT and surface.",
    },
]

# Magnitude claims the prose states in words rather than figures, so a moved number can leave the
# direction intact while making the WORDING wrong. Not gates; they print for adjudication.
MAGNITUDE_CLAIMS = [
    {
        "name": "layer-deepens-the-collapse-roughly-60-percent",
        "prose": "the manuscript says the layer 'deepens by roughly 60 percent' (Sections 1, 6.5, "
                 "9; the Section 6.5 disclosure gives the 30-seed ensemble comparison as roughly "
                 "80 percent), and canonical F-B4-2's newest status line (docs/KEY_FINDINGS.md, "
                 "the 2026-07-21 numbers-refresh append) reads the same, 'roughly 60 percent "
                 "(ratio 1.605x)'; only preserved point-in-time lines still say 'roughly doubles'. "
                 "This row guards the live trajectory wording and trips if a regeneration moves "
                 "the ratio out from under it",
        "value": lambda d: ((d.get("rep_final_baseline") or 0) / d["rep_final_oprisk"]
                            if d.get("rep_final_oprisk") else None),
        "holds_if": lambda x: x is not None and 1.45 <= x <= 1.75,
        "fmt": "ratio of economic-only to with-layer reputation = {:.3f}x",
    },
]


def check_directions(derived):
    """Returns (all_passed, lines). Printed prominently and, on failure, exits non-zero, so a
    reversal cannot be mistaken for a routine value movement."""
    lines, passed = [], True
    for g in DIRECTION_GATES:
        ok = bool(g["test"](derived))
        passed &= ok
        lines.append(f"  [{'PASS' if ok else 'FAIL'}] {g['name']}: {g['report'](derived)}")
        lines.append(f"         claim: {g['claim']}")
        if not ok:
            lines.append(f"         >>> {g['on_fail']}")
    return passed, lines


def check_magnitudes(derived):
    lines = []
    for m in MAGNITUDE_CLAIMS:
        v = m["value"](derived)
        ok = m["holds_if"](v)
        shown = m["fmt"].format(v) if v is not None else "not derivable"
        lines.append(f"  [{'holds' if ok else 'RESTATE'}] {m['name']}: {shown}")
        lines.append(f"         prose: {m['prose']}")
    return lines


def self_test():
    """A gate that cannot fail proves nothing. This shows each one is individually reachable: the
    real archived values pass all four, and a single perturbation of the quantity a given gate
    watches trips that gate and only that gate."""
    baseline = {
        "compression_baseline": 5.53, "compression_oprisk": 5.37,
        "cv_regulatory_pid_baseline": 0.0963, "cv_regulatory_static_baseline": 0.3072,
        "cv_regulatory_pid_oprisk": 0.08, "cv_regulatory_static_oprisk": 0.5129,
        "cv_bear_pid_baseline": 0.2217, "cv_bear_static_baseline": 0.962,
        "cv_bear_pid_oprisk": 0.1994, "cv_bear_static_oprisk": 0.9878,
        "rep_final_baseline": 0.2764, "rep_final_oprisk": 0.1722,
    }
    perturbations = {
        "compression-level-exceeds-parity": {"compression_baseline": 0.90},
        "regulatory-compression-increases": {"cv_regulatory_pid_oprisk": 0.20},
        "H3-collapse-precedes-the-layer": {"rep_final_baseline": 1.20},
        "H3-layer-deepens-the-collapse": {"rep_final_oprisk": 0.40},
        "H4-holds-only-under-regulatory": {"cv_regulatory_static_oprisk": 0.29},
    }

    failures = []
    ok, _ = check_directions(baseline)
    print(f"  [{'ok' if ok else 'BROKEN'}] real archived values pass all gates")
    if not ok:
        failures.append("archived values do not pass")

    for name, delta in perturbations.items():
        d = dict(baseline)
        d.update(delta)
        ok, lines = check_directions(d)
        tripped = {l.split(":")[0].replace("[FAIL]", "").strip()
                   for l in lines if l.strip().startswith("[FAIL]")}
        exact = (tripped == {name})
        print(f"  [{'ok' if exact else 'BROKEN'}] perturbing {name} trips "
              f"{sorted(tripped) if tripped else 'NOTHING'}")
        if not exact:
            failures.append(f"{name} not individually reachable (tripped {sorted(tripped)})")

    print()
    if failures:
        for f in failures:
            print(f"  FAIL: {f}")
        return 1
    print("  All direction gates are individually reachable. Not vacuous.")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--json", type=Path, help="write the derived values here")
    ap.add_argument("--compare", type=Path, help="diff against a previously derived JSON")
    ap.add_argument("--expect-archived", action="store_true",
                    help="check every derived value against the v6 manuscript's quoted number")
    ap.add_argument("--check-directions", action="store_true",
                    help="run the headline direction gates; exit non-zero if any reverses")
    ap.add_argument("--self-test", action="store_true",
                    help="prove every direction gate is individually reachable, then exit")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    derived = derive(args.results)

    print(f"Derived from {args.results}")
    print("-" * 78)
    for k, v in derived.items():
        print(f"  {k:42s} {v}")

    exit_code = 0

    if args.check_directions:
        print("\n" + "=" * 78)
        print("HEADLINE DIRECTION GATES")
        print("=" * 78)
        ok, lines = check_directions(derived)
        print("\n".join(lines))
        print("\n  MAGNITUDE CLAIMS (wording, not direction)")
        print("\n".join(check_magnitudes(derived)))
        print("\n" + "=" * 78)
        if ok:
            print("  ALL DIRECTION GATES PASSED. Value movements are edits, not reversals.")
        else:
            print("  DIRECTION GATE FAILED. This is a paper-level reversal, NOT a number update.")
            print("  HALT: surface to the author before editing any prose.")
            exit_code = max(exit_code, 2)
        print("=" * 78)

    if args.expect_archived:
        print("\nAgainst the v6 manuscript's quoted values")
        print("-" * 78)
        mismatches = 0
        for k, quoted in V6_QUOTED.items():
            got = derived.get(k)
            if got is None:
                print(f"  {k:42s} NOT DERIVED (quoted {quoted})")
                continue
            same = np.isclose(float(got), float(quoted), rtol=0.005, atol=0.005)
            if not same:
                mismatches += 1
                print(f"  {k:42s} quoted {quoted} vs derived {got}   DIFFERS")
        print(f"\n  {mismatches} mismatch(es)")
        exit_code = max(exit_code, 1 if mismatches else 0)

    if args.compare and args.compare.exists():
        old = json.loads(args.compare.read_text())
        print(f"\nDelta against {args.compare}")
        print("-" * 78)
        moved = 0
        for k in sorted(set(old) | set(derived)):
            a, b = old.get(k), derived.get(k)
            if a is None or b is None:
                print(f"  {k:42s} {a} -> {b}   (key present on one side only)")
                moved += 1
                continue
            if isinstance(a, str) or isinstance(b, str) or isinstance(a, bool) or isinstance(b, bool):
                if a != b:
                    print(f"  {k:42s} {a} -> {b}")
                    moved += 1
                continue
            if not np.isclose(float(a), float(b), rtol=1e-9, atol=1e-9):
                pct = (100 * (float(b) - float(a)) / float(a)) if a else float("nan")
                print(f"  {k:42s} {a} -> {b}   ({pct:+.2f}%)")
                moved += 1
        print(f"\n  {moved} value(s) moved")

    if args.json:
        args.json.write_text(json.dumps(derived, indent=2, sort_keys=True))
        print(f"\nWrote {args.json}")

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
