#!/usr/bin/env python3
"""Regenerate all six B4 exhibits from the committed regenerated results, with correct manuscript
numbering and the v7 reframe scenarios.

Why this exists. The per-exhibit generators in `meshnet_oprisk_parallel.py` and the multi-seed
runners write files whose baked-in titles and filenames use an OLD numbering permutation (the
integral figure is titled "Exhibit 3", the reputation figure "Exhibit 6", and so on), and they are
coupled to a full 74-minute battery run. The battery has already been regenerated and committed, so
this driver reads the committed result files directly and renders each figure with the number it
carries in the manuscript. It also applies the v7 reframe: the headline is now the regulatory
compression result, so Exhibit 1 (variance compression) and Exhibit 2 (integral over-accumulation,
the buffer mechanism, which on the apples-to-apples regenerated data holds under regulatory rather
than competitor) both plot the regulatory scenario; Exhibit 3 (the discrete competitor shock the
controller absorbs) stays on competitor.

Data source is `working/results_v7_regenerated/`. Renders to --out (default the repo exhibits dir).

Usage:
    python3 regenerate_exhibits_v7.py [--out DIR] [--results DIR]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

sys.path.insert(0, str(Path(__file__).resolve().parent))
from meshnet_oprisk import COLORS, setup_chart_style  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
N_TARGET = 10000
CI_BAND = "#ffcccc"


def _seed42(ts, scenario, model="pid"):
    """One clean seed-42 trajectory. The committed timeseries append the 30-seed ensemble finals at
    the terminal timestep (day 1824), so drop those duplicates, keeping the trajectory's own row
    (first in file order), before sorting; otherwise they render as a spurious end-of-run spike."""
    d = ts[(ts["scenario"] == scenario) & (ts["emission_model"] == model)]
    d = d.drop_duplicates(subset="timestep", keep="first").sort_values("timestep")
    return d


def exhibit_1(finals, out):
    """Variance compression, regulatory scenario. Boxplot (Panel A) + CV bars (Panel B)."""
    setup_chart_style()
    sc = "regulatory"
    def arm(op):
        return finals[(finals.scenario == sc) & (finals.op_risk == op)]
    groups = {
        "PID\n(econ only)": arm(False)[arm(False).emission_model == "pid"]["N"],
        "PID\n(+op risk)": arm(True)[arm(True).emission_model == "pid"]["N"],
        "Static\n(econ only)": arm(False)[arm(False).emission_model == "static"]["N"],
        "Static\n(+op risk)": arm(True)[arm(True).emission_model == "static"]["N"],
    }
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [2, 1]})
    colors = [COLORS["pid_econ"], COLORS["pid_oprisk"], COLORS["static_econ"], COLORS["static_oprisk"]]
    bp = ax1.boxplot([groups[k].values for k in groups], labels=list(groups.keys()),
                     patch_artist=True, widths=0.6)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.7)
    ax1.axhline(N_TARGET, color="black", linestyle="--", linewidth=0.8, alpha=0.5, label=f"Target ({N_TARGET:,})")
    ax1.set_ylabel("Final Node Count (Year 5)")
    ax1.set_title("Panel A: Node Count Distribution Under Regulatory Shock")
    ax1.legend(loc="upper right", fontsize=9)
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    cv_vals = [s.std() / max(s.mean(), 1) for s in groups.values()]
    bars = ax2.bar(range(len(groups)), cv_vals, color=colors, alpha=0.7, edgecolor="black", linewidth=0.5)
    ax2.set_xticks(range(len(groups)))
    ax2.set_xticklabels([k.replace("\n", " ") for k in groups], fontsize=8, rotation=15, ha="right")
    ax2.set_ylabel("Coefficient of Variation")
    ax2.set_title("Panel B: Variance Compression")
    for bar, cv in zip(bars, cv_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                 f"{cv:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    fig.tight_layout()
    p = out / "exhibit_1_variance_compression.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print(f"  {p.name}")


def exhibit_2(ts_base, ts_op, out):
    """Integral over-accumulation, regulatory scenario (the buffer mechanism)."""
    setup_chart_style()
    base = _seed42(ts_base, "regulatory"); op = _seed42(ts_op, "regulatory")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    ax1.plot(base["timestep"] / 365, base["pid_integral"], color=COLORS["pid_econ"], linewidth=1.5, label="Economic only")
    ax1.plot(op["timestep"] / 365, op["pid_integral"], color=COLORS["pid_oprisk"], linewidth=1.5, label="+ Operational risk")
    ax1.axhline(0, color="black", linewidth=0.5)
    ax1.set_ylabel("PID Integral (normalized)"); ax1.set_title("Panel A: Integral Accumulation"); ax1.legend()
    ax2.plot(base["timestep"] / 365, base["pid_emission_rate"], color=COLORS["pid_econ"], linewidth=1.5, label="Economic only")
    ax2.plot(op["timestep"] / 365, op["pid_emission_rate"], color=COLORS["pid_oprisk"], linewidth=1.5, label="+ Operational risk")
    ax2.axhline(1.0, color="black", linestyle="--", linewidth=0.8, alpha=0.5, label="Base rate (1.0x)")
    ax2.set_xlabel("Year"); ax2.set_ylabel("Emission Rate (multiple of base)")
    ax2.set_title("Panel B: Emission Rate Multiplier"); ax2.legend()
    fig.tight_layout()
    p = out / "exhibit_2_integral_accumulation.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print(f"  {p.name}")


def exhibit_3(ts_op, out):
    """Node count drops are transient, competitor scenario (the discrete shock absorbed)."""
    setup_chart_style()
    comp = _seed42(ts_op, "competitor")
    fig, ax = plt.subplots(figsize=(10, 6))
    t = comp["timestep"].values; n = comp["N"].values
    ax.plot(t / 365, n, color=COLORS["pid_oprisk"], linewidth=1.5, label="PID + Op Risk")
    ax.axhline(N_TARGET, color="black", linestyle="--", linewidth=0.8, alpha=0.5, label=f"Target ({N_TARGET:,})")
    pct = pd.Series(n).pct_change()
    event_days = pct[pct < -0.02].index.tolist()
    clusters = []
    for d in event_days:
        if not clusters or d - clusters[-1][-1] > 14:
            clusters.append([d])
        else:
            clusters[-1].append(d)
    for cl in clusters[:10]:
        ax.axvspan((cl[0] - 5) / 365, (cl[-1] + 14) / 365, alpha=0.30, color="#e53935", zorder=0,
                   label="_nolegend_")
    ax.set_xlabel("Year"); ax.set_ylabel("Active Node Count")
    ax.legend(loc="lower right")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    p = out / "exhibit_3_correlated_event.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print(f"  {p.name}")


def exhibit_4(rep, out):
    """Reputation threshold + delta_rep sweep, two panels."""
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 11, "axes.titlesize": 12, "figure.dpi": 150, "savefig.dpi": 300})
    thresh = rep[rep.sweep_type == "threshold"].sort_values("sweep_value", ascending=False)
    dr99 = rep[rep.sweep_type == "delta_rep_at_099"].sort_values("sweep_value")
    dr95 = rep[rep.sweep_type == "delta_rep_at_095"].sort_values("sweep_value")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    ax1.plot(thresh.sweep_value, thresh.avg_reputation_year5, color="#1f4e79", marker="o", linewidth=2, markersize=6)
    ax1.axhline(1.0, color="gray", linestyle="--", linewidth=1, alpha=0.7)
    ax1.text(0.945, 1.05, "Stable reputation floor", fontsize=8, color="gray", fontstyle="italic")
    ax1.set_xlabel("Uptime Recovery Threshold"); ax1.set_ylabel("Average Reputation at Year 5")
    ax1.set_title("A. Uptime Threshold Sweep"); ax1.set_xlim(0.995, 0.895); ax1.set_ylim(0, 3.0)
    ax1.set_xticks(np.arange(0.90, 1.00, 0.01))
    ax2.plot(dr99.sweep_value, dr99.avg_reputation_year5, color="#c00000", marker="^", linewidth=2, markersize=5, label="Threshold = 0.99 (current)")
    ax2.plot(dr95.sweep_value, dr95.avg_reputation_year5, color="#1f4e79", marker="o", linewidth=2, markersize=5, label="Threshold = 0.95 (recommended)")
    ax2.axhline(1.0, color="gray", linestyle="--", linewidth=1, alpha=0.7)
    ax2.text(0.10, 0.15, "At threshold=0.99, no\n$\\delta_{rep}$ restores stability", fontsize=8, color="#c00000",
             fontstyle="italic", bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff0f0", alpha=0.8))
    ax2.set_xlabel("Reputation Decay per Incident ($\\delta_{rep}$)"); ax2.set_ylabel("Average Reputation at Year 5")
    ax2.set_title("B. Delta_rep Sweep at Two Thresholds"); ax2.set_ylim(0, 3.0); ax2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    p = out / "exhibit_4_reputation_threshold.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print(f"  {p.name}")


def exhibit_5(rho, out):
    """Correlated-shock sensitivity, multi-seed, line + 5th-95th band."""
    setup_chart_style()
    final = rho[rho.timestep == rho.timestep.max()]
    rho_vals = sorted(final.rho_corr.unique())
    means = [final[final.rho_corr == r]["N"].mean() for r in rho_vals]
    p5s = [final[final.rho_corr == r]["N"].quantile(0.05) for r in rho_vals]
    p95s = [final[final.rho_corr == r]["N"].quantile(0.95) for r in rho_vals]
    rho_pct = [r * 100 for r in rho_vals]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.fill_between(rho_pct, p5s, p95s, alpha=0.4, color=CI_BAND, label="5th-95th percentile")
    ax.plot(rho_pct, means, color=COLORS["pid_oprisk"], marker="o", linewidth=2, markersize=6, label="PID + Op Risk (mean)")
    ax.axhline(N_TARGET, color="black", linestyle="--", linewidth=0.8, alpha=0.5, label=f"Target ({N_TARGET:,})")
    ax.set_xlabel("RHO_CORR (%)"); ax.set_ylabel("Final Node Count (Year 5)")
    ax.legend(loc="lower left", fontsize=9)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    p = out / "exhibit_5_rho_sensitivity.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print(f"  {p.name}")


def exhibit_6(prof, finals, out):
    """Protocol-specific risk profiles, bar with 5th-95th error bars.

    The MeshNet base-case bar is derived from the committed 30-seed operational risk ensemble the
    manuscript designates as its provenance in Section 4.8 (competitor shock, PID emission, op risk
    on), under the same mean / 5th / 95th reduction applied to the three profile bars. It was
    formerly hardcoded at 10346.0 / 9040.6 / 11723.2, a legacy triple from the pre-regeneration
    battery that matches no committed result set, so the rendered bar could not be reproduced from
    the artifacts the paper hands a reader.
    """
    setup_chart_style()
    base = finals[(finals.scenario == "competitor") & (finals.emission_model == "pid")
                  & finals.op_risk]["N"]
    base_mean = base.mean()
    base_p5, base_p95 = base.quantile(0.05), base.quantile(0.95)
    profiles = ["ethereum_like", "helium_like", "filecoin_like"]
    labels = ["Ethereum-like", "Helium-like", "Filecoin-like", "MeshNet\n(base case)"]
    colors = ["#2196F3", "#FF9800", "#4CAF50", COLORS["pid_econ"]]
    means, err_lo, err_hi = [], [], []
    for p in profiles:
        sub = prof[prof.profile == p]["final_N"]
        m = sub.mean()
        means.append(m); err_lo.append(m - sub.quantile(0.05)); err_hi.append(sub.quantile(0.95) - m)
    means.append(base_mean); err_lo.append(base_mean - base_p5); err_hi.append(base_p95 - base_mean)
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(labels))
    bars = ax.bar(x, means, color=colors, width=0.6, edgecolor="black", linewidth=0.5)
    ax.errorbar(x, means, yerr=[err_lo, err_hi], fmt="none", ecolor="black", capsize=6, capthick=1.5, linewidth=1.5)
    ax.axhline(10000, color="gray", linestyle="--", linewidth=1, label="N target (10,000)")
    ax.axhline(base_mean, color=COLORS["pid_econ"], linestyle=":", linewidth=1, alpha=0.5, label=f"Base-case PID mean ({base_mean:,.0f})")
    ax.set_ylabel("Final Node Count (N)"); ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=9, frameon=False)
    for i, (bar, m) in enumerate(zip(bars, means)):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + err_hi[i] + 100, f"{m:,.0f}",
                ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylim(0, max(means) + max(err_hi) + 800)
    p = out / "exhibit_6_protocol_profiles.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print(f"  {p.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=ROOT / "results_v7_regenerated")
    ap.add_argument("--out", type=Path, default=ROOT / "exhibits")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    R = args.results
    print(f"Regenerating exhibits from {R} into {args.out}")
    finals = pd.read_csv(R / "results_all3" / "headline_ensemble_finals.csv")
    ts_base = pd.read_csv(R / "simulation_results_baseline.csv.gz")
    ts_op = pd.read_csv(R / "simulation_results_oprisk.csv.gz")
    rep = pd.read_csv(R / "gap2_reputation_sweep.csv")
    rho = pd.read_csv(R / "gap4_rho_multiseed.csv")
    prof = pd.read_csv(R / "exhibit5_multiseed.csv")
    exhibit_1(finals, args.out)
    exhibit_2(ts_base, ts_op, args.out)
    exhibit_3(ts_op, args.out)
    exhibit_4(rep, args.out)
    exhibit_5(rho, args.out)
    exhibit_6(prof, finals, args.out)
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
