# Status

Updated: 2026-12-26 (session 1, end of stage 4)

## Where we are
- Stages 0 to 4 are done, the stress set (E2, E6) included. It was opened once.
- Result on 145 real spectra with GABA from 11 experiments: the usual 90 % interval contains the true GABA/NAA in 11 %
  (on simulated spectra 89 %). NUTS with the same model: 11 %. With an uncertain gain, learned from the other experiments (D):
  85 % (64 to 97 %), five times as wide. Main figure: figures/repair.png.
- Stress set, 90 % intervals of D: in E2 (wrong pH) they contain the truth in 4 of 14 samples, a clear failure. In E6 (bad water
  suppression) in 8 of 9. Figure: figures/stress.png.
- Two checks failed at their first run (check_after.py, check_worst.py). LOG.md says why and what happened then.
- Claude wrote the [ME] parts that the code needs. They wait for the student in exercises/.

## Next step
- Stage 5: README, test from a fresh clone, fresh-eyes test.

## Open points
- The student has not yet answered the three questions of the stages 0 to 4 (exercises/questions.md).
- The student gave no prediction before the runs.
- The two pages of stage 5 are the student's.

## What blocks us
- Nothing.
