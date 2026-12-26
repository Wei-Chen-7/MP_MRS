# Status

Updated: 2026-12-26 (session 1, end of stage 2)

## Where we are
- Stage 2 is done. Checks (a) and (b) passed, PREREG.md was merged first, then came the first coverage on real spectra.
- Result: the usual 90 % interval contains the true GABA/NAA in 9 % (noise from the empty part) or 11 % (noise from
  the misfit) of 145 real spectra. On simulated spectra the same code gives 89 %.
- Why: the gain is not 1 (slope 0.58 to 1.31), and the fit repairs the creatine line with negative GABA (offset).
- Claude wrote the [ME] parts that the code needs. They wait for the student in exercises/.

## Next step
- Stage 3: NUTS (method C), then the uncertain gain (D) and offset (E). It is running.

## Open points
- The student has not yet answered the three questions of stage 0.
- The student gave no prediction before the first coverage.

## What blocks us
- Nothing.
