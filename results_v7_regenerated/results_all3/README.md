# All-three-scenario headline bootstrap (competitor, regulatory, bear)

Produced by `working/src/run_headline_ensemble_finals.py --scenarios competitor regulatory bear
--results working/results_v7_regenerated/results_all3 --seeds 30 --boot 20000` on the environment
pinned at `working/requirements-lock.txt`.

## Why this exists

The committed `../headline_bootstrap.json` carries only competitor and regulatory. The reframe that
promotes the regulatory compression result to the headline pre-commits (dispatch Section 3a) to
reporting ALL THREE stress scenarios with their intervals, whichever way bear lands, so that "we
report all three and here is which one is significant" replaces "we picked the significant scenario".
Bear had to be measured before that pre-commitment was dischargeable and before HALT-5 (is bear ALSO
significant?) could be resolved.

## Scenario order is load-bearing

Scenarios are passed as `competitor regulatory bear` (bear LAST) on purpose. The bootstrap draws from
a single seeded stream (`np.random.default_rng(42)`) consumed per scenario in order, so placing bear
last leaves the competitor and regulatory draws identical to the committed two-scenario run. Running
bear first would silently re-roll competitor and regulatory, shifting the CIs and the P value the
entire Section 3b multiplicity disclosure is built on. Verified: competitor and regulatory
`ratio_change`, `ratio_change_ci95`, and `p_oprisk_ratio_exceeds_baseline` in this file are identical
to `../headline_bootstrap.json`, which also confirms the pinned environment reproduces the ensembles
bit-for-bit.

## Result

- **Regulatory** (the new headline): change +3.221, CI [+0.102, +6.848], excludes zero, P = 0.9784.
- **Competitor** (a null): change -0.162, CI [-3.467, +2.829], P = 0.4496.
- **Bear** (a null): change +0.613, CI [-1.955, +3.393], P = 0.6979.

**HALT-5 is CLEAR: bear is NOT significant.** One stress scenario of three carries a measurable
between-arm effect (regulatory). The framing is not re-derived; the all-three table is reported as the
honest presentation of the selection.
