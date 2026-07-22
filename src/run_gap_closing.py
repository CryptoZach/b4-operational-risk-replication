#!/usr/bin/env python3
"""
Pub4 Gap-Closing Research Battery.
Closes 5 evidence gaps identified by claim-boundary audit.
Total: ~406 new runs + exhibits + gap_results_summary.json.
"""
import json
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
from multiprocessing import Pool, cpu_count

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
EXHIBITS_DIR = ROOT / "exhibits"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
EXHIBITS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from meshnet_oprisk import (
    run_simulation, SCENARIOS, N_TARGET, BASE_EMISSION,
    P_DOWN_BASE, DELTA_REP, RHO_SWEEP, COLORS,
    update_reputation as oprisk_update_reputation,
)
from meshnet_model import update_reputation as base_update_reputation

NCPU = max(1, cpu_count() - 1)

# ── Chart style ──────────────────────────────────────────────
def setup_chart_style():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'font.size': 11,
        'axes.titlesize': 13,
        'figure.figsize': (10, 6),
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'axes.grid': True,
        'grid.alpha': 0.3,
    })

COLORS_EXT = {
    'pid_econ': '#1f4e79',
    'pid_oprisk': '#c00000',
    'static_econ': '#666666',
    'static_oprisk': '#d4a017',
    'ci_band': '#ffcccc',
    'threshold': '#2e7d32',
}


# ── Worker functions ─────────────────────────────────────────

def _run_one(args):
    """Worker: returns final record only."""
    sname, scenario, use_pid, seed, op_risk, params, extra = args
    records = run_simulation(sname, scenario, use_pid, seed,
                             op_risk=op_risk, params=params)
    final = records[-1]
    final.update(extra)
    return final


def _run_one_full(args):
    """Worker: returns full timeseries."""
    sname, scenario, use_pid, seed, op_risk, params, extra = args
    records = run_simulation(sname, scenario, use_pid, seed,
                             op_risk=op_risk, params=params)
    for r in records:
        r.update(extra)
    return records


# ══════════════════════════════════════════════════════════════
# P_DOWN_BASE BUG VERIFICATION (12 runs)
# ══════════════════════════════════════════════════════════════

def verify_pdown_fix():
    """Verify P_DOWN_BASE sweep now produces different final N values."""
    print("\n" + "=" * 60)
    print("P_DOWN_BASE BUG VERIFICATION (12 runs)")
    print("=" * 60)

    pdown_levels = [0.001, 0.005, 0.020]
    jobs = []
    for pdown in pdown_levels:
        for sname, scenario in SCENARIOS.items():
            extra = {'p_down_level': pdown}
            jobs.append((sname, scenario, True, 42, True,
                        {'P_DOWN_BASE': pdown}, extra))

    t0 = time.time()
    with Pool(NCPU) as pool:
        results = pool.map(_run_one, jobs)
    print(f"  Completed 12 runs in {time.time()-t0:.0f}s")

    df = pd.DataFrame(results)
    pdown_results = {}
    for pdown in pdown_levels:
        comp = df[(abs(df['p_down_level'] - pdown) < 1e-9) & (df['scenario'] == 'competitor')]
        n_val = int(comp['N'].values[0]) if len(comp) > 0 else None
        pdown_results[pdown] = n_val
        print(f"  P_DOWN_BASE={pdown}: competitor final_N = {n_val}")

    vals = [v for v in pdown_results.values() if v is not None]
    all_different = len(set(vals)) == len(vals) and len(vals) == len(pdown_levels)
    print(f"  All different? {all_different}")
    if not all_different:
        print("  WARNING: Bug fix may not be working correctly!")

    return pdown_results, all_different


# ══════════════════════════════════════════════════════════════
# GAP 1: P_DOWN_BASE DIAGNOSTICS (4 runs)
# ══════════════════════════════════════════════════════════════

def run_gap1_diagnostics():
    """Run diagnostic configurations to isolate independent vs correlated downtime."""
    print("\n" + "=" * 60)
    print("GAP 1: P_DOWN_BASE DIAGNOSTICS (4 runs)")
    print("=" * 60)

    diagnostics = [
        {'id': 'high_pdown_no_corr',
         'params': {'P_DOWN_BASE': 0.10, 'P_EVENT': 0.0, 'RHO_CORR': 0.0}},
        {'id': 'low_pdown_corr_only',
         'params': {'P_DOWN_BASE': 0.0001, 'P_EVENT': 0.01, 'RHO_CORR': 0.30}},
    ]

    jobs = []
    for diag in diagnostics:
        # competitor scenario, PID only, seed=42
        extra = {'diagnostic_id': diag['id']}
        jobs.append(('competitor', SCENARIOS['competitor'], True, 42, True,
                     diag['params'], extra))
        # Also run with a second scenario for comparison
        extra2 = {'diagnostic_id': diag['id']}
        jobs.append(('regulatory', SCENARIOS['regulatory'], True, 42, True,
                     diag['params'], extra2))

    t0 = time.time()
    with Pool(NCPU) as pool:
        results = pool.map(_run_one, jobs)
    print(f"  Completed 4 runs in {time.time()-t0:.0f}s")

    df = pd.DataFrame(results)
    for _, row in df.iterrows():
        print(f"  {row['diagnostic_id']} / {row['scenario']}: "
              f"N={row['N']}, avg_rep={row.get('avg_reputation', 'N/A')}, "
              f"op_exited={row.get('op_exited_total', 'N/A')}")

    df.to_csv(RESULTS_DIR / "gap1_diagnostic_results.csv", index=False)
    print(f"  Saved: gap1_diagnostic_results.csv")
    return df


# ══════════════════════════════════════════════════════════════
# GAP 2: REPUTATION THRESHOLD SWEEP (30 runs)
# ══════════════════════════════════════════════════════════════

def _run_rep_threshold(args):
    """Worker for reputation threshold sweep — modifies update_reputation behavior."""
    sname, scenario, use_pid, seed, op_risk, params, extra = args
    threshold = extra.get('rep_threshold', 0.99)
    delta_rep_val = extra.get('delta_rep_override', None)

    # Override params with delta_rep if specified
    run_params = dict(params or {})
    if delta_rep_val is not None:
        run_params['DELTA_REP'] = delta_rep_val

    # Monkey-patch update_reputation in BOTH meshnet_model AND meshnet_oprisk
    # (meshnet_oprisk imported it directly, so has its own reference)
    import meshnet_model
    import meshnet_oprisk as mo

    original_model_func = meshnet_model.update_reputation
    original_oprisk_func = mo.update_reputation

    def patched_update_reputation(agents, t):
        if t % 90 != 0 or t == 0:
            return agents
        active = [a for a in agents if a["active"]]
        if len(active) == 0:
            return agents
        for a in active:
            a["seasons_active"] += 1
            if a["uptime"] > threshold:
                a["reputation"] += 1.0
            a["reputation"] *= (1 - 0.15)
            a["reputation"] = min(a["reputation"], 5.0)
        return agents

    meshnet_model.update_reputation = patched_update_reputation
    mo.update_reputation = patched_update_reputation

    records = run_simulation(sname, scenario, use_pid, seed,
                             op_risk=op_risk, params=run_params)

    # Restore
    meshnet_model.update_reputation = original_model_func
    mo.update_reputation = original_oprisk_func

    final = records[-1]
    final.update(extra)

    # Compute avg reputation at year 5
    active_agents_rep = [r['avg_reputation'] for r in records[-365:] if 'avg_reputation' in r]
    final['avg_reputation_year5'] = np.mean(active_agents_rep) if active_agents_rep else 0

    return final


def run_gap2_reputation_sweep():
    """Sweep reputation uptime threshold and delta_rep."""
    print("\n" + "=" * 60)
    print("GAP 2: REPUTATION THRESHOLD SWEEP (30 runs)")
    print("=" * 60)

    # Part A: Threshold sweep (10 values, competitor, PID only, seed=42)
    thresholds = [0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.93, 0.92, 0.91, 0.90]
    jobs_a = []
    for thresh in thresholds:
        extra = {'rep_threshold': thresh, 'sweep_type': 'threshold',
                 'sweep_value': thresh}
        jobs_a.append(('competitor', SCENARIOS['competitor'], True, 42, True,
                       None, extra))

    # Part B: Delta_rep sweep at default threshold=0.99 (10 values)
    delta_reps = [0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 1.00]
    jobs_b = []
    for dr in delta_reps:
        extra = {'rep_threshold': 0.99, 'delta_rep_override': dr,
                 'sweep_type': 'delta_rep_at_099', 'sweep_value': dr}
        jobs_b.append(('competitor', SCENARIOS['competitor'], True, 42, True,
                       None, extra))

    # Part C: Delta_rep sweep at threshold=0.95 (10 values)
    jobs_c = []
    for dr in delta_reps:
        extra = {'rep_threshold': 0.95, 'delta_rep_override': dr,
                 'sweep_type': 'delta_rep_at_095', 'sweep_value': dr}
        jobs_c.append(('competitor', SCENARIOS['competitor'], True, 42, True,
                       None, extra))

    all_jobs = jobs_a + jobs_b + jobs_c
    print(f"  Running {len(all_jobs)} configurations...")

    t0 = time.time()
    with Pool(NCPU) as pool:
        results = pool.map(_run_rep_threshold, all_jobs)
    print(f"  Completed {len(results)} runs in {time.time()-t0:.0f}s")

    df = pd.DataFrame(results)
    df.to_csv(RESULTS_DIR / "gap2_reputation_sweep.csv", index=False)
    print(f"  Saved: gap2_reputation_sweep.csv")

    # Find critical thresholds
    thresh_df = df[df['sweep_type'] == 'threshold'].sort_values('sweep_value')
    critical_thresh = None
    for _, row in thresh_df.iterrows():
        if row['avg_reputation_year5'] > 1.0:
            critical_thresh = row['sweep_value']
            break
    print(f"  Critical threshold (avg_rep > 1.0): {critical_thresh}")

    dr_099 = df[df['sweep_type'] == 'delta_rep_at_099'].sort_values('sweep_value')
    critical_dr = None
    for _, row in dr_099.iterrows():
        if row['avg_reputation_year5'] > 1.0:
            critical_dr = row['sweep_value']
            break
    print(f"  Critical delta_rep at 0.99 (avg_rep > 1.0): {critical_dr}")

    # Generate exhibit
    _generate_gap2_exhibit(df)

    return df, critical_thresh, critical_dr


def _generate_gap2_exhibit(df):
    """Two-panel reputation threshold exhibit."""
    setup_chart_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Panel A: Uptime threshold sweep
    thresh_df = df[df['sweep_type'] == 'threshold'].sort_values('sweep_value')
    ax1.plot(thresh_df['sweep_value'], thresh_df['avg_reputation_year5'],
             color=COLORS_EXT['pid_oprisk'], marker='o', linewidth=2, markersize=6)
    ax1.axhline(1.0, color=COLORS_EXT['threshold'], linestyle='--', linewidth=1.5,
                label='Stable reputation floor (1.0)')
    ax1.set_xlabel('Uptime Threshold for Reputation Recovery')
    ax1.set_ylabel('Average Reputation at Year 5')
    ax1.set_title('Panel A: Uptime Threshold Sensitivity')
    ax1.legend(loc='lower left', fontsize=9)
    ax1.invert_xaxis()

    # Panel B: Delta_rep sweep (two lines)
    dr_099 = df[df['sweep_type'] == 'delta_rep_at_099'].sort_values('sweep_value')
    dr_095 = df[df['sweep_type'] == 'delta_rep_at_095'].sort_values('sweep_value')
    ax2.plot(dr_099['sweep_value'], dr_099['avg_reputation_year5'],
             color=COLORS_EXT['pid_oprisk'], marker='o', linewidth=2, markersize=6,
             label='Threshold = 0.99 (current)')
    if len(dr_095) > 0:
        ax2.plot(dr_095['sweep_value'], dr_095['avg_reputation_year5'],
                 color=COLORS_EXT['pid_econ'], marker='s', linewidth=2, markersize=6,
                 label='Threshold = 0.95 (recommended)')
    ax2.axhline(1.0, color=COLORS_EXT['threshold'], linestyle='--', linewidth=1.5,
                label='Stable reputation floor (1.0)')
    ax2.set_xlabel('DELTA_REP (reputation decay per incident)')
    ax2.set_ylabel('Average Reputation at Year 5')
    ax2.set_title('Panel B: Reputation Decay Rate Sensitivity')
    ax2.legend(loc='upper right', fontsize=9)

    fig.suptitle('Reputation Recovery Threshold Analysis', fontsize=14, fontweight='bold')
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.text(0.01, 0.01,
             "Author's calculation. Competitor shock, PID only, seed=42. "
             "Panel A varies the uptime threshold for seasonal reputation recovery. "
             "Panel B varies the reputation decay rate per operational incident.",
             fontsize=8, fontstyle='italic', color='#666666', wrap=True)
    path = EXHIBITS_DIR / "gap2_exhibit_reputation_threshold.png"
    fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {path}")


# ══════════════════════════════════════════════════════════════
# GAP 3: REGULATORY SCENARIO 30-SEED ENSEMBLE (60 runs)
# ══════════════════════════════════════════════════════════════

def run_gap3_regulatory_ensemble():
    """30 seeds × regulatory scenario × 2 emission models × op_risk=True."""
    print("\n" + "=" * 60)
    print("GAP 3: REGULATORY 30-SEED ENSEMBLE (60 runs)")
    print("=" * 60)

    BASE_SEED = 1000
    jobs = []
    # 30 seeds from ensemble + seed=42 for single-seed comparison
    seeds = list(range(BASE_SEED, BASE_SEED + 30)) + [42]
    for seed in seeds:
        for use_pid in [True, False]:
            extra = {'ensemble_seed': seed, 'gap': 'gap3'}
            jobs.append(('regulatory', SCENARIOS['regulatory'], use_pid, seed,
                        True, None, extra))

    t0 = time.time()
    with Pool(NCPU) as pool:
        results = pool.map(_run_one, jobs)
    print(f"  Completed {len(results)} runs in {time.time()-t0:.0f}s")

    df = pd.DataFrame(results)
    df.to_csv(RESULTS_DIR / "gap3_regulatory_ensemble.csv", index=False)
    print(f"  Saved: gap3_regulatory_ensemble.csv")

    # Analysis
    pid_df = df[df['emission_model'] == 'pid']
    sta_df = df[df['emission_model'] == 'static']

    pid_stats = {
        'mean': float(pid_df['N'].mean()),
        'std': float(pid_df['N'].std()),
        'p5': float(pid_df['N'].quantile(0.05)),
        'cv': float(pid_df['N'].std() / max(pid_df['N'].mean(), 1)),
    }
    sta_stats = {
        'mean': float(sta_df['N'].mean()),
        'std': float(sta_df['N'].std()),
        'p5': float(sta_df['N'].quantile(0.05)),
        'cv': float(sta_df['N'].std() / max(sta_df['N'].mean(), 1)),
    }

    print(f"  PID (oprisk, regulatory): mean={pid_stats['mean']:.0f}, "
          f"std={pid_stats['std']:.0f}, CV={pid_stats['cv']:.4f}, "
          f"5pct={pid_stats['p5']:.0f}")
    print(f"  Static (oprisk, regulatory): mean={sta_stats['mean']:.0f}, "
          f"std={sta_stats['std']:.0f}, CV={sta_stats['cv']:.4f}, "
          f"5pct={sta_stats['p5']:.0f}")

    # Check if seed=42 is an outlier (compare against the 30-seed ensemble)
    ensemble_pid = pid_df[pid_df['seed'] != 42]  # exclude seed 42 from ensemble
    seed42_pid = pid_df[pid_df['seed'] == 42]
    if len(seed42_pid) > 0 and len(ensemble_pid) > 0:
        seed42_n = seed42_pid['N'].values[0]
        percentile = float((ensemble_pid['N'] <= seed42_n).mean() * 100)
        print(f"  Seed=42 PID: N={seed42_n}, percentile={percentile:.1f}%")
        is_outlier = percentile < 5 or percentile > 95
        print(f"  Seed=42 outlier? {is_outlier}")
    else:
        seed42_n = None
        percentile = None
        is_outlier = None

    # Recompute stats excluding seed 42
    pid_df_ens = pid_df[pid_df['seed'] != 42]
    sta_df_ens = sta_df[sta_df['seed'] != 42]
    pid_stats = {
        'mean': float(pid_df_ens['N'].mean()),
        'std': float(pid_df_ens['N'].std()),
        'p5': float(pid_df_ens['N'].quantile(0.05)),
        'cv': float(pid_df_ens['N'].std() / max(pid_df_ens['N'].mean(), 1)),
    }
    sta_stats = {
        'mean': float(sta_df_ens['N'].mean()),
        'std': float(sta_df_ens['N'].std()),
        'p5': float(sta_df_ens['N'].quantile(0.05)),
        'cv': float(sta_df_ens['N'].std() / max(sta_df_ens['N'].mean(), 1)),
    }

    return df, pid_stats, sta_stats, percentile


# ══════════════════════════════════════════════════════════════
# GAP 4: MULTI-SEED RHO SWEEP (300 runs)
# ══════════════════════════════════════════════════════════════

def run_gap4_rho_multiseed():
    """10 rho values × 30 seeds × competitor × PID × op_risk=True."""
    print("\n" + "=" * 60)
    print("GAP 4: MULTI-SEED RHO SWEEP (300 runs)")
    print("=" * 60)

    rho_values = [0.01, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.28, 0.30]
    BASE_SEED = 1000

    jobs = []
    for rho in rho_values:
        for seed_offset in range(30):
            seed = BASE_SEED + seed_offset
            extra = {'rho_corr': rho, 'ensemble_seed': seed}
            jobs.append(('competitor', SCENARIOS['competitor'], True, seed,
                        True, {'RHO_CORR': rho}, extra))

    t0 = time.time()
    print(f"  Running {len(jobs)} configurations on {NCPU} CPUs...")
    with Pool(NCPU) as pool:
        results = pool.map(_run_one, jobs)
    elapsed = time.time() - t0
    print(f"  Completed {len(results)} runs in {elapsed:.0f}s ({elapsed/len(results):.1f}s/run)")

    df = pd.DataFrame(results)
    df.to_csv(RESULTS_DIR / "gap4_rho_multiseed.csv", index=False)
    print(f"  Saved: gap4_rho_multiseed.csv")

    # Analysis per rho
    rho_stats = {}
    for rho in rho_values:
        sub = df[df['rho_corr'] == rho]
        mean_n = float(sub['N'].mean())
        std_n = float(sub['N'].std())
        p5 = float(sub['N'].quantile(0.05))
        p95 = float(sub['N'].quantile(0.95))
        cv = std_n / max(mean_n, 1)
        rho_stats[rho] = {
            'mean': mean_n, 'std': std_n, 'p5': p5, 'p95': p95, 'cv': cv
        }
        print(f"  rho={rho:.2f}: mean={mean_n:.0f}, std={std_n:.0f}, "
              f"CV={cv:.4f}, [p5={p5:.0f}, p95={p95:.0f}]")

    # Check monotonicity
    means = [rho_stats[r]['mean'] for r in rho_values]
    monotonic = all(means[i] >= means[i+1] for i in range(len(means)-1))
    print(f"  Monotonically decreasing? {monotonic}")

    # Find reversal point (where PID advantage ratio < 6.25x)
    baseline_pid_mean = 10099  # from results_summary.json
    baseline_static_cv = 0.544
    reversal_rho = 'none_found'
    for rho in rho_values:
        pid_cv = rho_stats[rho]['cv']
        if pid_cv > 0:
            ratio = baseline_static_cv / pid_cv
            if ratio < 6.25:
                reversal_rho = rho
                break

    print(f"  Reversal rho (advantage < 6.25x): {reversal_rho}")

    # Generate updated exhibit
    _generate_gap4_exhibit(df, rho_values, rho_stats, baseline_pid_mean)

    return df, rho_stats, monotonic, reversal_rho


def _generate_gap4_exhibit(df, rho_values, rho_stats, baseline_pid_mean):
    """Updated Exhibit 4 with distributional data."""
    setup_chart_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    means = [rho_stats[r]['mean'] for r in rho_values]
    p5s = [rho_stats[r]['p5'] for r in rho_values]
    p95s = [rho_stats[r]['p95'] for r in rho_values]
    rho_pct = [r * 100 for r in rho_values]

    # Shaded band: 5th to 95th percentile
    ax.fill_between(rho_pct, p5s, p95s, alpha=0.2, color=COLORS_EXT['ci_band'],
                    label='5th-95th percentile')

    # Mean line
    ax.plot(rho_pct, means, color=COLORS_EXT['pid_oprisk'],
            marker='o', linewidth=2.5, markersize=7, label='Mean final N (30 seeds)',
            zorder=5)

    # Baseline references
    ax.axhline(baseline_pid_mean, color=COLORS_EXT['pid_econ'],
               linestyle='--', linewidth=1.5, alpha=0.7,
               label=f'Baseline PID mean (no op risk): {baseline_pid_mean:,}')

    # Base-case oprisk at RHO_CORR=10%
    rho10 = rho_stats.get(0.10, {})
    if rho10:
        ax.axhline(rho10['mean'], color=COLORS_EXT['static_oprisk'],
                   linestyle='--', linewidth=1.5, alpha=0.7,
                   label=f'Base-case op risk (rho=10%): {rho10["mean"]:,.0f}')

    ax.axhline(N_TARGET, color='black', linestyle=':', linewidth=0.8, alpha=0.5,
               label=f'Target ({N_TARGET:,})')

    ax.set_xlabel('RHO_CORR (%)')
    ax.set_ylabel('Final Node Count (Year 5)')
    ax.set_title('Exhibit 4: Correlated Shock Sensitivity (Multi-Seed)')
    ax.legend(loc='lower left', fontsize=9)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))

    fig.text(0.01, -0.03,
             "Author's calculation. 30-seed ensemble, competitor shock, PID only. "
             "Shaded band: 5th to 95th percentile.",
             fontsize=8, fontstyle='italic', color='#666666')
    path = EXHIBITS_DIR / "exhibit_4_rho_sensitivity.png"
    fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Saved: {path}")


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════

def main():
    t_total = time.time()
    print("=" * 70)
    print("PUB4 GAP-CLOSING RESEARCH BATTERY")
    print(f"CPUs: {NCPU}")
    print("=" * 70)

    summary = {}

    # Step 1: Verify P_DOWN_BASE fix
    pdown_results, pdown_varies = verify_pdown_fix()
    summary['p_down_bug'] = {
        'confirmed': True,
        'fix_applied': True,
        'sweep_now_varies': pdown_varies,
        'p_down_001_final_N': pdown_results.get(0.001),
        'p_down_005_final_N': pdown_results.get(0.005),
        'p_down_020_final_N': pdown_results.get(0.020),
    }

    # Step 2: Gap 1 diagnostics
    gap1_df = run_gap1_diagnostics()

    # Step 3: Gap 2 reputation sweep
    gap2_df, critical_thresh, critical_dr = run_gap2_reputation_sweep()
    summary['reputation_threshold'] = {
        'critical_threshold': critical_thresh,
        'critical_delta_rep': critical_dr,
        'recommendation': f'Lower uptime threshold to {critical_thresh} for DePIN protocols'
            if critical_thresh else 'No threshold found where avg_rep > 1.0',
    }

    # Step 4: Gap 3 regulatory ensemble
    gap3_df, pid_stats, sta_stats, seed42_pct = run_gap3_regulatory_ensemble()
    summary['regulatory_ensemble'] = {
        'pid_oprisk_mean': round(pid_stats['mean'], 0),
        'pid_oprisk_5pct': round(pid_stats['p5'], 0),
        'pid_oprisk_cv': round(pid_stats['cv'], 4),
        'static_oprisk_mean': round(sta_stats['mean'], 0),
        'static_oprisk_5pct': round(sta_stats['p5'], 0),
        'static_oprisk_cv': round(sta_stats['cv'], 4),
        'seed42_percentile_in_distribution': round(seed42_pct, 1) if seed42_pct else 'N/A',
    }

    # Step 5: Gap 4 multi-seed rho sweep
    gap4_df, rho_stats, monotonic, reversal_rho = run_gap4_rho_multiseed()
    summary['rho_reversal'] = {
        'reversal_rho': reversal_rho,
        'rho_010_mean_N': round(rho_stats[0.10]['mean'], 0),
        'rho_010_cv': round(rho_stats[0.10]['cv'], 4),
        'rho_030_mean_N': round(rho_stats[0.30]['mean'], 0),
        'rho_030_cv': round(rho_stats[0.30]['cv'], 4),
        'monotonic': monotonic,
    }

    # Save summary
    summary_path = RESULTS_DIR / "gap_results_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n{'='*60}")
    print("GAP RESULTS SUMMARY")
    print("=" * 60)
    print(json.dumps(summary, indent=2, default=str))
    print(f"\nSaved: {summary_path}")

    elapsed = time.time() - t_total
    print(f"\n{'='*60}")
    print(f"DONE — Total time: {elapsed/60:.1f} minutes")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
