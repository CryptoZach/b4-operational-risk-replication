# B4 Replication Package

Replication artifacts for:

> **Operational Risk in Token Economies: How Infrastructure Failures Strengthen Adaptive Controllers Under Sustained Shocks and Expose Reputation Design Defects**
> Zach Zukowski. SSRN 6352118 (https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6352118).

This package holds the pinned environment, the simulation source, the full committed result sets, a
claim-to-artifact map from every headline number to the file and field it is read from, a
self-contained verifier, and a checksum manifest. Its purpose is to let a reader regenerate and check
the paper's headline numbers rather than take them on assertion.

- **Manuscript version of record for this package:** `ssrn_v8.3_2026-07-22` (the Section 6.5 30-seed
  ensemble reputation disclosure, on top of v8.2's O1 closure and the move of Section 6.3's regulatory
  statistics into the derivation tool, on top of v8.1's Exhibit 6 base-case provenance correction, on
  top of v8's audit-execution editorial and exhibit cycle, itself on top of the v7 regulatory-headline
  reframe). None of v8, v8.1, v8.2, or v8.3 changed a simulation result number: they are editorial,
  disclosure, exhibit-provenance, and tooling changes only. v8 added one counterfactual; v8.1
  corrected the Exhibit 6 base-case bar; v8.2 closed O1, corrected the 0.2764 provenance label, named
  the Welch pair, and derived Section 6.3's regulatory statistics in the tool; v8.3 disclosed the
  30-seed ensemble reputation pair in Section 6.5 and added the guarding rows to this package's
  battery (now 38 of 38). The v7 regeneration therefore remains the reference result set.
  `ssrn_v8_2026-07-22` is HELD and was never uploaded.
- **Package assembled:** Phases 1 and 2 on 2026-07-22T05:24Z; source snapshot synced at the v8 freeze
  on 2026-07-22T06:21Z. Reader: before relying on any value, re-derive it with `verify_claims.py`
  (below); the manuscript may have advanced.

- **Source snapshot status: current and complete, and the exhibits now verify end to end.** The
  `src/` here is the of-record source including the Exhibit 6 base-case correction landed at
  `c26e1b4a5`. Regenerating all six exhibits from this package's own `src/regenerate_exhibits_v7.py`
  against `results_v7_regenerated/` reproduces the manuscript's `exhibits/` PNGs byte-identically
  (measured 2026-07-22).

  That check is worth stating carefully, because until the correction landed it was passing for the
  wrong reason. `src/regenerate_exhibits_v7.py` previously hardcoded the Exhibit 6 MeshNet base case
  at 10346.0 / 9040.6 / 11723.2 instead of reading the committed ensemble (10233.7 / 9161.2 /
  11737.55), so the same constant sat on both sides of the comparison and Exhibit 6 reproduced
  byte-identically while proving nothing about provenance; Section 4.8's "base case supplied by the
  main operational risk ensemble" was not true of the generator (same class as EC-2026-07-21-B4, not
  a v8 regression). The generator now derives that triple from the ensemble, so the reproduction is
  a real provenance check. It is also demonstrably capable of failing: run against the packaged
  results, the pre-correction generator does NOT reproduce the corrected Exhibit 6.

  The result data, the headline numbers (all 35 claim rows below), and the direction gates were
  never affected by that defect, since they derive from the committed ensembles rather than from the
  exhibit generator.

---

## 1. What is in this package

| Path | What it is |
|---|---|
| `requirements.txt` | Dependency floors (the loose environment the paper originally shipped). |
| `requirements-lock.txt` | The exact environment of the 2026-07-21 regeneration (Python 3.14.5, numpy 2.4.3, pandas 3.0.1, macOS arm64). |
| `src/` | The simulation source: the base model, the operational risk extension, the ensemble and gap runners, the exhibit generators, the counterfactual script, and the derivation and verification tools. |
| `verify_claims.py` | Self-contained checker: reads each packaged file and confirms every headline number matches at the manuscript's precision. Needs only numpy and pandas. |
| `CHECKSUMS.sha256` | sha256 over every packaged file. |
| `regenerate_checksums.sh` | Refreshes the manifest after a deliberate edit. Holds the exclusion list (the manifest itself, `__pycache__`, `.pyc`, `.DS_Store`), reports which entries were added, removed, or changed before writing, and self-verifies after. `--check` reports staleness and exits non-zero without writing. |
| `results_v7_regenerated/` | The reference result set (see below). Named for provenance: it is the 2026-07-21 regeneration from committed source, not the pre-v7 archived set. |
| `results_v7_regenerated/results_all3/` | The three-scenario (competitor, regulatory, bear) headline bootstrap, used for the all-three multiplicity disclosure. |
| `results_v7_regenerated/exhibits_regenerated/` | The six manuscript exhibits in manuscript numbering, byte-identical to the paper's own `exhibits/` set and regenerable from `src/` against `results_v7_regenerated/`, plus one gap-runner intermediate (`gap2_exhibit_reputation_threshold.png`). Refreshed 2026-07-22 with the Exhibit 6 base-case correction; the earlier permuted, pre-v8-titled set is described in that directory's README. |
| `src/counterfactual_downtime_clearance.py` | The v8 item-11 recompute: the Section 6.5 clustered-downtime clearance counterfactual. |
| `src/generate_oprisk_exhibits.py` | SUPERSEDED, retained for lineage. The pre-v7 exhibit generator. Its output filenames use the OLD numbering permutation (`exhibit_2_correlated_event`, `exhibit_3_integral_accumulation`, `exhibit_4_rho_sensitivity`, `exhibit_5_protocol_profiles`), so they contradict the manuscript-order reference set in `results_v7_regenerated/exhibits_regenerated/`; that permutation is what the v7 cycle closed. It cannot corrupt the reference figures: it writes to a separate `exhibits/` directory, not into `results_v7_regenerated/`. To regenerate the manuscript figures use `src/regenerate_exhibits_v7.py`, which is the of-record generator. |

The result files:

| File | Backs |
|---|---|
| `simulation_results_baseline.csv.gz` | Seed-42 per-epoch trajectories, economic-only arm. Source of the year-5 reputation and the single-day-drop numbers. |
| `simulation_results_oprisk.csv.gz` | Seed-42 per-epoch trajectories, operational-risk arm, plus the sweep and profile records. |
| `ensemble_comparison.csv` | Per-scenario, per-emission-model, per-arm 30-seed means, CVs, and percentiles (competitor, regulatory, bear, bull). |
| `headline_bootstrap.json` | The competitor and regulatory compression-ratio bootstrap (30 seeds, 20,000 resamples): ratios, ratio changes, and 95 percent intervals. |
| `headline_supplementary.json` | The all-cell ratio-exceeds-parity table (with bear) and the power projection for the regulatory effect. |
| `headline_ensemble_finals.csv` | The per-seed final records the bootstrap resamples. |
| `results_summary.json` | The four hypothesis outcomes and the competitor-arm ensemble summary. |
| `gap_results_summary.json` | The regulatory 30-seed ensemble, the reputation-threshold result, and the rho reversal. |
| `gap1_diagnostic_results.csv` | P_down diagnostic leg. |
| `gap2_reputation_sweep.csv` | Reputation threshold and decay sweeps (behind Exhibit 4 and the 0.95-repairs-it claim). |
| `gap3_regulatory_ensemble.csv` | The regulatory 30-seed ensemble rows. |
| `gap4_rho_multiseed.csv` | 10 rho levels by 30 seeds (behind Exhibit 5). |
| `exhibit5_multiseed.csv` | 3 protocol profiles by 30 seeds (behind Exhibit 6). |
| `uptime_qualification.json` | The 100,000-path uptime-qualification model behind the reputation-collapse mechanism and the C2 internal-consistency check. |
| `counterfactual_downtime_clearance.json` | The Section 6.5 clustered-versus-independent downtime-clearance counterfactual (v8 item-11), output of `src/counterfactual_downtime_clearance.py`. |

---

## 2. Environment and the reason it is pinned

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt      # exact versions; use this to reproduce
# requirements.txt (floors only) is kept as the record of the loose environment; do not use it to reproduce.
```

**Why two files.** `requirements.txt` states floors (`numpy>=1.24` and similar). Floors do not pin a
pseudo-random stream: two numpy versions that both satisfy `numpy>=1.24` can produce different draws
from the same seed. The 2026-07-21 audit found that the paper's pre-v7 archived result set did not
reproduce from the committed source, and could not attribute the discrepancy to a source change
versus a numpy stream change, precisely because no exact environment was ever recorded. `requirements-lock.txt`
records the interpreter and library versions that produced the reference set so the next audit does
not face the same ambiguity. This is the practice the paper's Data and Code Availability section
demonstrates rather than asserts.

---

## 3. Seed conventions

Reproducibility here is a property of the seeds, not of the worker count (the scripts parallelize
across `cpu_count() minus 1` workers; that changes wall-time, not results).

- **Trajectory arms** (`simulation_results_baseline`, `simulation_results_oprisk`): seed 42.
- **30-seed ensembles** (`ensemble_comparison.csv`, the gap ensembles, `exhibit5_multiseed.csv`,
  `headline_ensemble_finals.csv`): base seed 1000, so seeds 1000 through 1029.
- **Compression bootstrap** (`headline_bootstrap.json`, `results_all3/`): a single stream
  `np.random.default_rng(42)` with 20,000 resamples. **Scenario order is load-bearing.** The stream
  is consumed per scenario in the order `competitor regulatory bear`, so bear is passed last on
  purpose: running it earlier re-rolls the competitor and regulatory draws and shifts their intervals.
  The competitor and regulatory rows in `results_all3/headline_bootstrap.json` are bit-for-bit
  identical to the two-scenario `headline_bootstrap.json`, which is what confirms the pinned
  environment reproduces the ensembles exactly.
- **Uptime qualification** (`uptime_qualification.json`): 100,000 paths, seed 42.
- **Downtime-clearance counterfactual** (`counterfactual_downtime_clearance.json`): 400,000 Monte
  Carlo paths, seed 42.

---

## 4. Claim-to-artifact map

Every headline number in the manuscript (abstract and Section 1), mapped to the packaged file and
field it is read from. `verify_claims.py` is the executable form of this table: it reads each file
and checks the value at the manuscript's stated precision. Values shown are the of-record numbers.
(The v8 abstract was condensed; several of these numbers now sit in Section 1 rather than the
abstract, and the abstract rounds reputation to two decimals, 0.28 and 0.17, which the four-decimal
file values 0.2764 and 0.1722 back exactly.)

### Finding 1: the adaptive controller compresses dispersion in every stress-scenario-by-arm cell

| Quantity | Value | File : field |
|---|---|---|
| Competitor compression ratio, economic-only | 5.53 | `headline_bootstrap.json` : `scenarios.competitor.baseline.ratio` |
| Competitor compression ratio, with op risk | 5.37 | `headline_bootstrap.json` : `scenarios.competitor.oprisk.ratio` |
| Regulatory compression ratio, economic-only | 3.19 | `headline_bootstrap.json` : `scenarios.regulatory.baseline.ratio` |
| Regulatory compression ratio, with op risk | 6.41 | `headline_bootstrap.json` : `scenarios.regulatory.oprisk.ratio` |
| Bear compression ratio, economic-only | 4.34 | `headline_supplementary.json` : `p_ratio_exceeds_1.bear.economic_only.ratio` |
| Bear compression ratio, with op risk | 4.95 | `headline_supplementary.json` : `p_ratio_exceeds_1.bear.with_op_risk.ratio` |
| "Three to six fold" (range of the six cells) | 3.19 to 6.41 | min and max of the six ratios above |
| "Every bootstrap interval excluding parity" | all lower CI bounds above 1.0 (min 1.298) | `headline_supplementary.json` : `p_ratio_exceeds_1.*.*.ratio_ci95[0]` |

### Finding 1, shock dependence: competitor null, regulatory increase

| Quantity | Value | File : field |
|---|---|---|
| Competitor ratio change | -0.16 | `headline_bootstrap.json` : `scenarios.competitor.ratio_change_oprisk_minus_baseline` |
| Competitor ratio-change 95% CI | [-3.47, +2.83] | `headline_bootstrap.json` : `scenarios.competitor.ratio_change_ci95` |
| Regulatory ratio change | +3.22 | `headline_bootstrap.json` : `scenarios.regulatory.ratio_change_oprisk_minus_baseline` |
| Regulatory ratio-change 95% CI | [+0.10, +6.85] | `headline_bootstrap.json` : `scenarios.regulatory.ratio_change_ci95` |

### Finding 1 mechanism: static side collapses under regulatory withdrawal, controller holds

| Quantity | Value | File : field |
|---|---|---|
| Regulatory static CV, economic-only | 0.31 | `ensemble_comparison.csv` : row regulatory/static/op_risk=False, `N_cv` |
| Regulatory static CV, with op risk | 0.51 | `ensemble_comparison.csv` : row regulatory/static/op_risk=True, `N_cv` |
| Regulatory static 5th-percentile node count, with op risk | 1,466 | `ensemble_comparison.csv` : row regulatory/static/op_risk=True, `N_p5` |
| Regulatory PID CV, economic-only | 0.10 | `ensemble_comparison.csv` : row regulatory/pid/op_risk=False, `N_cv` |
| Regulatory PID CV, with op risk | 0.08 | `ensemble_comparison.csv` : row regulatory/pid/op_risk=True, `N_cv` |
| Regulatory PID 5th-percentile node count, with op risk | 9,225 | `ensemble_comparison.csv` : row regulatory/pid/op_risk=True, `N_p5` |
| Competitor static CV, economic-only | 0.52 | `ensemble_comparison.csv` : row competitor/static/op_risk=False, `N_cv` |
| Competitor static CV, with op risk | 0.46 | `ensemble_comparison.csv` : row competitor/static/op_risk=True, `N_cv` |
| Largest single-day node-count drop (month-18 competitor shock) | 25.0% | `results_summary.json` : `hypotheses.h2_flash_crash_max_drop_pct` |

### Finding 1, regulatory 30-seed ensemble levels

| Quantity | Value | File : field |
|---|---|---|
| Regulatory PID mean nodes, with op risk | 10,585 | `gap_results_summary.json` : `regulatory_ensemble.pid_oprisk_mean` |
| Regulatory static mean nodes, economic-only | 10,658 | `ensemble_comparison.csv` : row regulatory/static/op_risk=False, `N_mean` |
| Regulatory static mean nodes, with op risk | 8,821 | `gap_results_summary.json` : `regulatory_ensemble.static_oprisk_mean` |
| Regulatory PID mean nodes, economic-only | 10,368 | `ensemble_comparison.csv` : row regulatory/pid/op_risk=False, `N_mean` |
| Fixed-emission operator loss under op risk | 17% | derived: (10,658 minus 8,821) / 10,658 |

### Finding 2: reputation collapse in the base protocol, deepened by the layer

| Quantity | Value | File : field |
|---|---|---|
| Economic-only year-5 average reputation (abstract shows 0.28) | 0.2764 | derived from `simulation_results_baseline.csv.gz` (competitor, PID, last `avg_reputation`) |
| With-layer year-5 average reputation (abstract shows 0.17) | 0.1722 | derived from `simulation_results_oprisk.csv.gz`; also `results_summary.json` : `hypotheses.h3_avg_reputation_oprisk` |
| Layer deepens the collapse by "roughly 60 percent" | 1.605x | ratio of the two reputation values above |
| Lowering the threshold to 0.95 repairs it | 1.001 (above the 1.0 collapse line) | `gap2_reputation_sweep.csv` : threshold sweep at 0.95, mean `avg_reputation_year5` |
| Uptime process predicts year-5 reputation (C2 check vs measured 0.2764) | 0.2638 | `uptime_qualification.json` : `predicted_steady_state_reputation_at_year5_rate` |

### Section 6.5 counterfactual (v8 item-11): a within-season downtime-count rule does not saturate

| Quantity | Value | File : field |
|---|---|---|
| Independent-day binomial clearance at the 0.96 threshold | 0.9989 | `counterfactual_downtime_clearance.json` : `series[threshold=0.96].clearance_independent_binomial` |
| Independent-day binomial clearance from 0.95 downward | at or above 0.999 | `counterfactual_downtime_clearance.json` : `series[threshold<=0.95].clearance_independent_binomial` |
| Clustered Monte Carlo clearance across the sweep (no saturation) | 0.64 to 0.97 | `counterfactual_downtime_clearance.json` : `series[*].clearance_clustered_montecarlo` |

### Quantities that are not simulation outputs (not in the result files)

- **The 624-configuration battery, 1,126 runs in total.** A run-count for the designed battery plus
  the supplementary ensembles, not a value read from any single result file. Its provenance is the
  paper's methods section and the METADATA build record.
- **ValOS and NORS control counts** (74 risk vectors, 64 controls; 36 control objectives). Counts
  from the two external operational-risk standards, cited in Section 1, not outputs of this
  simulation.

---

## 5. Verifying this package

Three checks, all fast. Run them from the package root.

```bash
# (1) Every headline number resolves against the packaged files (self-contained; numpy + pandas).
python3 verify_claims.py
#     -> "38/38 rows resolve. ALL CLAIM-TO-ARTIFACT ROWS PASS." exit 0.

# (2) The headline direction gates hold on the packaged results.
python3 src/derive_paper_numbers.py --results results_v7_regenerated --check-directions
#     -> "ALL DIRECTION GATES PASSED." exit 0. The gate exits non-zero if a headline claim's SIGN
#        has flipped; it is what caught the pre-v7 reversal. A proved-non-vacuous self-test is
#        available with: python3 src/derive_paper_numbers.py --self-test

# (3) The checksum manifest verifies.
shasum -a 256 -c CHECKSUMS.sha256
#     -> every line "OK". If you edited a packaged file on purpose, refresh the manifest with
#        ./regenerate_checksums.sh (it carries the exclusion list; --check reports staleness
#        without writing). Do not hand-roll `find | xargs shasum`: running anything in src/ creates
#        src/__pycache__, which git ignores but a hand-rolled manifest would hash and ship.
```

---

## 6. Regenerating from source

The full battery takes hours; the reference set above lets you check the numbers without re-running.
To regenerate, run the legs from the package root (the battery runners write into `results/`, a
scratch directory distinct from the `results_v7_regenerated/` reference so a re-run does not overwrite
it), then diff against the reference with the derive tool's `--compare`.

```bash
python3 src/meshnet_oprisk_parallel.py          # the 624-configuration designed battery. ~75 min on 9 workers (measured).
python3 src/run_gap_closing.py                  # supplementary gap legs 1 to 4 (diagnostic, reputation sweep, regulatory ensemble, rho).
python3 src/run_exhibit5_multiseed.py           # Exhibit 6's 90-run protocol ensemble (3 profiles by 30 seeds).
python3 src/run_exhibit6_reputation.py          # renders Exhibit 4 from the reputation sweep.
python3 src/run_headline_ensemble_finals.py --scenarios competitor regulatory bear --seeds 30 --boot 20000
                                                # per-seed finals plus the compression bootstrap; scenario order is load-bearing (section 3).
python3 src/compute_headline_supplementary.py   # the all-cell ratio table and the power projection. Pass --finals and --out: see the default-path note below.
python3 src/measure_uptime_qualification.py     # the uptime-qualification model (100,000 paths, seed 42).
python3 src/counterfactual_downtime_clearance.py # the Section 6.5 clustered-downtime clearance counterfactual. Pass --out: see the default-path note below.
python3 src/regenerate_exhibits_v7.py           # re-renders the six manuscript exhibits from the results (v8 generators, caption fixes applied).
```

Only the designed battery's runtime (~75 min on 9 workers) was recorded during the v7 regeneration;
the other legs each complete faster (the bootstrap step itself is numpy-fast, the ensemble simulation
legs dominate) and were not separately timed. Then compare a fresh run against the reference:

```bash
python3 src/derive_paper_numbers.py --results results_v7_regenerated --json /tmp/reference.json
python3 src/derive_paper_numbers.py --results results --compare /tmp/reference.json
```

Note on default paths, because two of them point at the reference set rather than at scratch. Most
scripts default their results directory to `results`. `src/compute_headline_supplementary.py` and
`src/counterfactual_downtime_clearance.py` both default their input and output to
`results_v7_regenerated`, so running either of those two bare, as listed above, writes into the
packaged reference directory and overwrites a reference file; the checksum manifest will then fail
on a package that is not actually corrupt. Pass explicit paths (`--finals` and `--out`, or `--out`)
to keep a fresh run separate from the reference set.

---

## 7. Provenance, and what is deliberately excluded

The paper's pre-v7 archived result set is **not** in this package, on purpose. Running the committed
source at the recorded seeds does not reproduce that archived set in either arm; the discrepancy is
filed as `EC-2026-07-21-B4-Archived-Result-Sets-Not-Reproducible-From-Committed-Source`. The v7
regeneration recorded here reproduces from source under the pinned environment, and every headline
number was re-derived from it (that regeneration also surfaced that the paper's original first
finding, a competitor-shock compression improvement, was a statistical null, which is why v7 reframes
the headline around the regulatory-shock result; the v8 cycle then condensed the abstract, closed the
exhibit double-caption defect at the generator, and added the Section 6.5 clustered-downtime
counterfactual, all without changing a result number). Shipping only the reproducible set is the
point of the package: a reader can regenerate what the paper claims, rather than inherit a set that
does not regenerate.
