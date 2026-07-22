#!/usr/bin/env python3
"""
Task 1: Multi-seed Exhibit 5 — Protocol-Specific Risk Profiles.
3 profiles x 30 seeds x competitor scenario x PID only x op_risk=True = 90 runs.
Uses multiprocessing for ~15x speedup on 16 cores.
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from multiprocessing import Pool, cpu_count

sys.path.insert(0, str(Path(__file__).resolve().parent))
from meshnet_oprisk import (
    run_simulation, SCENARIOS, PROTOCOL_PROFILES,
    RESULTS_DIR, EXHIBITS_DIR,
)

N_SEEDS = 30
BASE_SEED = 1000

# Where the committed operational risk ensemble lives. The MeshNet base-case bar is derived from it
# rather than hardcoded (see _base_case_triple). It is deliberately NOT RESULTS_DIR: that directory
# holds this script's own outputs and the pre-regeneration battery, which carries the superseded
# base-case value and no ensemble file at all.
ENSEMBLE_RESULTS_DIR = RESULTS_DIR.parent / "results_v7_regenerated"
NCPU = max(1, cpu_count() - 1)

COLORS = {
    'ethereum': '#1f4e79',
    'helium': '#d4a017',
    'filecoin': '#2e7d32',
    'base': '#c00000',
}


def _run_one(args):
    """Worker: run one simulation and return summary row."""
    profile_name, params, seed = args
    scenario_name = 'competitor'
    scenario = SCENARIOS[scenario_name]
    records = run_simulation(scenario_name, scenario, True, seed,
                             op_risk=True, params=params)
    final = records[-1]
    return {
        'profile': profile_name,
        'seed': seed,
        'final_N': final['N'],
        'avg_reputation_year5': final.get('avg_reputation', 0),
    }


def run_multiseed_profiles():
    """Run 90 simulations in parallel."""
    tasks = []
    for profile_name, params in PROTOCOL_PROFILES.items():
        for seed_offset in range(N_SEEDS):
            seed = BASE_SEED + seed_offset
            tasks.append((profile_name, params, seed))

    print(f"Running {len(tasks)} simulations on {NCPU} cores...", file=sys.stderr)
    with Pool(NCPU) as pool:
        results = pool.map(_run_one, tasks)

    df = pd.DataFrame(results)
    df.to_csv(RESULTS_DIR / 'exhibit5_multiseed.csv', index=False)
    print(f"Saved exhibit5_multiseed.csv ({len(df)} rows)", file=sys.stderr)
    return df


def _base_case_triple(results_dir=None):
    """Mean, 5th and 95th percentile of the MeshNet base case, derived from the committed 30-seed
    operational risk ensemble (competitor shock, PID emission, op risk on).

    This was formerly hardcoded at 10346.0 / 9040.6 / 11723.2, a legacy triple from the
    pre-regeneration battery that matches no committed result set, so the rendered base-case bar
    could not be reproduced from the artifacts the paper designates as its provenance. Same defect
    and same fix as regenerate_exhibits_v7.py exhibit_6(), which is the of-record generator for this
    figure; this runner renders its own copy under the pre-v7 numbering.

    Raises rather than falling back to a constant: a missing ensemble means the caller pointed at the
    wrong result set, and silently re-substituting a hardcoded value is how the original defect
    survived a full regeneration.
    """
    d = Path(results_dir) if results_dir is not None else ENSEMBLE_RESULTS_DIR
    path = d / "ensemble_comparison.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"cannot derive the MeshNet base case: {path} not found. Point ENSEMBLE_RESULTS_DIR (or "
            f"the results_dir argument) at a directory holding the committed operational risk "
            f"ensemble; the pre-regeneration results/ directory does not contain one."
        )
    ec = pd.read_csv(path)
    row = ec[(ec.scenario == "competitor") & (ec.emission_model == "pid") & ec.op_risk]
    if len(row) != 1:
        raise ValueError(
            f"expected exactly 1 competitor/pid/op_risk row in {path}, found {len(row)}"
        )
    r = row.iloc[0]
    return float(r["N_mean"]), float(r["N_p5"]), float(r["N_p95"])


def generate_exhibit5(df):
    """Generate Exhibit 5 bar chart with error bars."""
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'font.size': 11,
        'axes.titlesize': 13,
        'figure.figsize': (10, 6),
        'figure.dpi': 150,
        'savefig.dpi': 300,
    })

    base_mean, base_p5, base_p95 = _base_case_triple()

    profiles = ['ethereum_like', 'helium_like', 'filecoin_like']
    labels = ['Ethereum-like', 'Helium-like', 'Filecoin-like', 'MeshNet\n(base case)']
    colors = [COLORS['ethereum'], COLORS['helium'], COLORS['filecoin'], COLORS['base']]

    means = []
    err_lo = []
    err_hi = []

    for p in profiles:
        sub = df[df['profile'] == p]['final_N']
        m = sub.mean()
        p5 = sub.quantile(0.05)
        p95 = sub.quantile(0.95)
        means.append(m)
        err_lo.append(m - p5)
        err_hi.append(p95 - m)

    # Add base case
    means.append(base_mean)
    err_lo.append(base_mean - base_p5)
    err_hi.append(base_p95 - base_mean)

    fig, ax = plt.subplots()
    x = np.arange(len(labels))
    bars = ax.bar(x, means, color=colors, width=0.6, edgecolor='black', linewidth=0.5)
    ax.errorbar(x, means, yerr=[err_lo, err_hi], fmt='none', ecolor='black',
                capsize=6, capthick=1.5, linewidth=1.5)

    ax.axhline(10000, color='gray', linestyle='--', linewidth=1, label='$N$ target (10,000)')
    ax.axhline(base_mean, color=COLORS['base'], linestyle=':', linewidth=1,
               alpha=0.5, label=f'Base-case PID mean ({base_mean:,.0f})')

    ax.set_ylabel('Final Node Count ($N$)')
    ax.set_title('Exhibit 5. Protocol-Specific Risk Profiles Under Operational Risk')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(loc='upper right', fontsize=9)

    # Add mean labels on bars
    for i, (bar, m) in enumerate(zip(bars, means)):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + err_hi[i] + 100,
                f'{m:,.0f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_ylim(0, max(means) + max(err_hi) + 800)

    fig.text(0.02, 0.01,
             "Author's calculation. 30-seed ensemble, competitor shock, PID only. "
             "Error bars: 5th to 95th percentile. Dashed line: N target (10,000) "
             f"and base-case PID mean ({base_mean:,.0f}).",
             fontsize=8, fontstyle='italic', color='#666666')

    path = EXHIBITS_DIR / 'exhibit_5_protocol_profiles.png'
    fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"Saved {path}", file=sys.stderr)


if __name__ == '__main__':
    print("=" * 60, file=sys.stderr)
    print("MULTI-SEED EXHIBIT 5: Protocol Profiles (90 runs, parallel)", file=sys.stderr)
    print("=" * 60, file=sys.stderr)
    df = run_multiseed_profiles()

    # Print summary
    for p in df['profile'].unique():
        sub = df[df['profile'] == p]['final_N']
        print(f"  {p}: mean={sub.mean():.0f}, p5={sub.quantile(0.05):.0f}, "
              f"p95={sub.quantile(0.95):.0f}, std={sub.std():.0f}", file=sys.stderr)

    generate_exhibit5(df)
    print("Done.", file=sys.stderr)
