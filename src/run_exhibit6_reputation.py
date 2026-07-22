#!/usr/bin/env python3
"""
Task 2: Generate Exhibit 6 — Reputation Threshold Sweep (two-panel).
Uses existing gap2_reputation_sweep.csv data.
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from meshnet_oprisk import setup_chart_style, RESULTS_DIR, EXHIBITS_DIR


def generate_exhibit6():
    """Two-panel figure: threshold sweep (A) and delta_rep sweep (B)."""
    df = pd.read_csv(RESULTS_DIR / 'gap2_reputation_sweep.csv')

    # Panel A data: threshold sweep
    thresh = df[df['sweep_type'] == 'threshold'].sort_values('sweep_value', ascending=False)

    # Panel B data: delta_rep at threshold=0.99 and threshold=0.95
    dr_099 = df[df['sweep_type'] == 'delta_rep_at_099'].sort_values('sweep_value')
    dr_095 = df[df['sweep_type'] == 'delta_rep_at_095'].sort_values('sweep_value')

    try:
        setup_chart_style()
    except KeyError:
        pass  # skip invalid rcParams on older matplotlib
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'font.size': 11,
        'axes.titlesize': 12,
        'figure.figsize': (10, 5),
        'figure.dpi': 150,
        'savefig.dpi': 300,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

    # ── Panel A: Uptime Threshold Sweep ──
    ax1.plot(thresh['sweep_value'], thresh['avg_reputation_year5'],
             color='#1f4e79', marker='o', linewidth=2, markersize=6)
    ax1.axhline(1.0, color='gray', linestyle='--', linewidth=1, alpha=0.7)
    ax1.text(0.945, 1.05, 'Stable reputation floor', fontsize=8,
             color='gray', fontstyle='italic')

    # Find crossing point
    for i in range(len(thresh) - 1):
        vals = thresh['avg_reputation_year5'].values
        thresholds = thresh['sweep_value'].values
        if vals[i] <= 1.0 <= vals[i + 1] or vals[i] >= 1.0 >= vals[i + 1]:
            # Linear interpolation
            frac = (1.0 - vals[i]) / (vals[i + 1] - vals[i])
            cross = thresholds[i] + frac * (thresholds[i + 1] - thresholds[i])
            ax1.axvline(cross, color='#c00000', linestyle=':', linewidth=1, alpha=0.7)
            ax1.annotate(f'Crossing: {cross:.2f}', xy=(cross, 1.0),
                        xytext=(cross - 0.03, 0.3), fontsize=8, color='#c00000',
                        arrowprops=dict(arrowstyle='->', color='#c00000', lw=1))
            break

    ax1.set_xlabel('Uptime Recovery Threshold')
    ax1.set_ylabel('Average Reputation at Year 5')
    ax1.set_title('A. Uptime Threshold Sweep')
    ax1.set_xlim(0.995, 0.895)  # Reversed: 0.99 on left
    ax1.set_ylim(0, 3.0)
    ax1.set_xticks(np.arange(0.90, 1.00, 0.01))

    # ── Panel B: Delta_rep Sweep ──
    ax2.plot(dr_099['sweep_value'], dr_099['avg_reputation_year5'],
             color='#c00000', marker='^', linewidth=2, markersize=5,
             label='Threshold = 0.99 (current)')
    ax2.plot(dr_095['sweep_value'], dr_095['avg_reputation_year5'],
             color='#1f4e79', marker='o', linewidth=2, markersize=5,
             label='Threshold = 0.95 (recommended)')
    ax2.axhline(1.0, color='gray', linestyle='--', linewidth=1, alpha=0.7)

    # Annotation
    ax2.text(0.55, 0.15, 'At threshold=0.99, no\n$\\delta_{rep}$ restores stability',
             fontsize=8, color='#c00000', fontstyle='italic',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='#fff0f0', alpha=0.8))

    ax2.set_xlabel('Reputation Decay per Incident ($\\delta_{rep}$)')
    ax2.set_ylabel('Average Reputation at Year 5')
    ax2.set_title('B. Delta_rep Sweep at Two Thresholds')
    ax2.set_ylim(0, 3.0)
    ax2.legend(loc='upper right', fontsize=8)

    fig.suptitle('Exhibit 6. Reputation System Recovery Under Operational Risk',
                 fontsize=13, fontweight='bold', y=1.02)
    fig.tight_layout()

    fig.text(0.02, -0.04,
             "Author\u2019s calculation. Competitor shock, PID only, seed=42. "
             "Panel A: average operator reputation at year 5 as a function of the "
             "uptime threshold for seasonal reputation recovery. "
             "Panel B: average reputation as a function of the reputation decay rate "
             "per operational incident, at two thresholds.",
             fontsize=8, fontstyle='italic', color='#666666',
             transform=fig.transFigure, wrap=True)

    path = EXHIBITS_DIR / 'exhibit_6_reputation_threshold.png'
    fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"Saved {path}", file=sys.stderr)


if __name__ == '__main__':
    generate_exhibit6()
    print("Done.", file=sys.stderr)
