# Status

Updated: 2027-01-02 (session 1, Claude has explained exercises 2, 4 and 5 a second time)

## Where we are
- Stages 0 to 4 are done. Of stage 5: README, a run from a fresh clone, everything computed again, the fresh-eyes test.
- Result on 145 real spectra with GABA from 11 experiments: the usual 90 % interval contains the true GABA/NAA in 11 % (1 to 27 %), on
  simulated spectra in 89 %. NUTS with the same model: 11 %. With an uncertain gain, learned from the other experiments (D): 85 % (64 to 97 %), about
  five times as wide. Main set alone: 5 % before, 90 % after, 3.5 times as wide. Main figure: figures/repair.png.
- With all 11 experiments D is not certainly better than an interval that never looks at the spectrum. In the main set it is.
- Stress set, 90 % intervals of D: 4 of 14 in E2 (wrong pH), a clear failure. 8 of 9 in E6 (bad water suppression).
- Two checks failed at their first run. check_worst.py passes with more draws. check_after.py still fails in 1 of 10 spectra. LOG.md says why.
- The fresh-eyes test: the main claim held, the README had gaps. They are filled (LOG.md, "The fresh-eyes test").

## Next step: the student's part
1. Read `exercises/solutions.md`: Claude solved the five exercises and explains every step. Then do them again without it, above all exercise 2: "I can
   derive the Fisher matrix" is the last open line of "Done means". `exercises/reading_order.md` says how to read the rest of the code.
2. Write the two pages. Then Claude checks every number in them against `results/`.
3. If there is time: compare the GABA signal of the basis with an own J-coupling simulation (stage 1, optional).

## Decisions of the student
- The repository is public with all files, the working files included (2026-12-26).
- Claude merges its own pull requests (2026-12-26).
- Claude runs the whole project first, the [ME] parts come after (2026-12-26).
- Claude solves the five exercises and then explains them (2026-12-28). For them this replaces the rule "[ME] first" of CLAUDE.md. The two pages stay
  the student's own.

## Open questions for the student
- Which working files stay public at the end: CLAUDE.md, ANSWERS.md, LOG.md?
- Which licence should the code have? There is none yet, so by default nobody else may use it.
- The student gave no prediction before the runs. The questions in `exercises/questions.md` are open, they are a good test after the explanations.

## What blocks us
- Nothing.

## How to start a new session
`bash setup.sh && source .venv/bin/activate && python download_data.py`
