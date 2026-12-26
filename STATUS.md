# Status

Updated: 2026-12-26 (session 1, end of stage 3 and 4)

## Where we are
- Stages 0 to 4 are done, except for the stress set (E2, E6). It is still closed.
- Result on 145 real spectra with GABA from 11 experiments: the usual 90 % interval contains the true GABA/NAA in 11 %
  (on simulated spectra 89 %). NUTS with the same model: 11 %. With an uncertain gain, learned from the other experiments (D):
  85 % (64 to 97 %), five times as wide. Main figure: figures/repair.png.
- Two checks failed at their first run (check_after.py, check_worst.py). LOG.md says why and what happened then.
- Claude wrote the [ME] parts that the code needs. They wait for the student in exercises/.

## Next step
- Open the stress set, once: `python stress.py`.
- Stage 5: README, test from a fresh clone, fresh-eyes test.

## Open points
- The student has not yet answered the three questions of the stages 0 to 4 (exercises/questions.md).
- The student gave no prediction before the runs.
- The two pages of stage 5 are the student's.

## What blocks us
- Nothing.
