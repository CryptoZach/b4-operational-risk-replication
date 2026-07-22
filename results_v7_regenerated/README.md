# results_v7_regenerated/

The 2026-07-21 regeneration of B4's simulation battery from the committed source in `../src/`.

**This directory exists because `../results/` is proved non-reproducible.** Running the committed
source at the recorded seeds does not reproduce the files in `../results/`, in either arm. Filed as
`EC-2026-07-21-B4-Archived-Result-Sets-Not-Reproducible-From-Committed-Source`.

## Why two result directories instead of a replacement

The regenerated set is not simply swapped in yet, deliberately. Regenerating REVERSED the paper's
first headline finding (competitor-shock variance compression 6.25x-to-6.89x becomes 5.53x-to-5.37x),
and what the manuscript should claim from that is an OPEN author decision in
`handoff/author_decisions.md`. Until it resolves, the manuscript is in a documented mixed state: some
sections carry regenerated figures, and the held compression sentences still carry archived ones.

Overwriting `../results/` now would make the repository quietly self-inconsistent with the held
sentences and would erase the ability to diff the two sets without going to git history. Keeping both
makes the swap an explicit, reviewable step in the v7 close rather than a side effect.

**The swap is specified as a numbered step in
`handoff/dispatch/b4_v7_remaining_fixes_2026-07-21.md`.** Do not do it ad hoc.

## Environment

Produced under the exact versions pinned in `../requirements-lock.txt` (Python 3.14.5, numpy 2.4.3,
pandas 3.0.1, macOS arm64). `../requirements.txt` states only floors, and floors do not pin a
pseudo-random stream; that omission is why the 2026-07-21 audit could not attribute the original
discrepancy to a cause, and it is why this run's environment is recorded exactly.

## Contents

| File | Runs behind it | Notes |
|---|---|---|
| `simulation_results_baseline.csv.gz` | 8 seed-42 trajectories, economic-only | 14,600 rows |
| `simulation_results_oprisk.csv.gz` | 8 seed-42 trajectories plus batches 2 to 5 | 14,744 rows |
| `results_summary.json` | the two 240-run ensembles | the four hypothesis outcomes |
| `ensemble_comparison.csv` | the same 480 runs | per-scenario, per-model, per-arm means, CVs and percentiles. NEW: `../results/` has no equivalent, which is why the v6 manuscript recorded the bear and bull statistics as uncovered by any archived result set |
| `gap1_diagnostic_results.csv` | 4 | P_DOWN_BASE diagnostic |
| `gap2_reputation_sweep.csv` | 30 | reputation threshold and decay sweeps, behind Exhibit 4 |
| `gap3_regulatory_ensemble.csv` | 62 | regulatory 30-seed ensemble |

**COMPLETE as of 2026-07-21T08:52Z**, bootstrap included (`headline_bootstrap.json`,
`headline_ensemble_finals.csv`). Earlier text said, of the bootstrap: `gap4_rho_multiseed.csv`
(300 runs, Exhibit 5), `exhibit5_multiseed.csv` (90 runs, Exhibit 6) and `gap_results_summary.json`
finished after the first commit of this directory and are now landed. it "was still running". It has since finished and is landed.

**The bootstrap is the decisive result of the whole regeneration, so it is summarized here rather
than left in a JSON file.** Under competitor shock, the scenario the paper headlines, the change in
compression ratio when operational risk is added is **-0.162 with a 95 percent CI of [-3.467,
+2.829]**, which does not exclude zero, and P(with-risk ratio exceeds economic-only) = 0.450, a coin
flip. The single-ratio interval is [3.651, 8.355] on a point estimate of 5.534, so the estimate is
plus or minus roughly 43 percent at n = 30. **All four published and regenerated figures (6.25, 6.89,
5.53, 5.37) fall inside that one interval.** The headline finding was never statistically supported
in either direction; the regeneration surfaced that rather than caused it.

Under regulatory shock the picture is the opposite and is a real result: the change is **+3.221 with
a CI of [+0.102, +6.848]**, which excludes zero, and P = 0.978. Operational risk genuinely improves
the controller's advantage there. The paper headlines the scenario with no detectable effect and
buries the one with a significant effect in Section 6.6.

## exhibits_regenerated/

The six manuscript exhibits plus one gap-runner intermediate.

**These ARE the manuscript figures, in manuscript numbering.** As of 2026-07-22 all six are
byte-identical to the paper's own `../../exhibits/` set, and each regenerates from this package's
own `src/regenerate_exhibits_v7.py` against this directory. `gap2_exhibit_reputation_threshold.png`
is an intermediate from the gap runner, not a manuscript exhibit.

Superseded state, recorded because earlier copies of this package differ: this directory previously
held the pre-v7 generators' OLD filename permutation (manuscript Exhibit 2 as
`exhibit_3_integral_accumulation.png`, Exhibit 3 as `exhibit_2_correlated_event.png`, Exhibit 4 as
`exhibit_6_reputation_threshold.png`, Exhibit 5 as `exhibit_4_rho_sensitivity.png`, Exhibit 6 as
`exhibit_5_protocol_profiles.png`, with only Exhibit 1 matching) and pre-v8 baked titles. Those five
were replaced when the Exhibit 6 base-case correction landed at `c26e1b4a5`.

## Reproducing

```
cd ../src
python3 meshnet_oprisk_parallel.py          # the 624-configuration designed battery, ~75 min on 9 workers
python3 run_gap_closing.py                  # gaps 1 to 4
python3 run_exhibit5_multiseed.py           # Exhibit 6's 90-run protocol ensemble
python3 run_exhibit6_reputation.py          # renders Exhibit 4 from gap2
python3 run_headline_ensemble_finals.py     # per-seed finals plus the compression bootstrap
```

Then check the numbers and, critically, the direction gates:

```
python3 derive_paper_numbers.py --results <dir> --check-directions
```

That gate exits non-zero if a headline claim's SIGN has flipped. It is what caught the reversal, and
it should be run before any manuscript edit, not after.
