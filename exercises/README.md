# Exercises: the parts that belong to the student

CLAUDE.md marks some work with [ME]: the student does it first. The student asked Claude to run
the whole project first, and the code cannot run without some of these parts. So Claude wrote a
version for the code, and the parts wait here as exercises. Each script has hints and checks your answer.

On 2026-12-28 the student asked Claude to solve the exercises as well and to explain them. So these files are
**Claude's work**: `solutions.py` (the code), `solutions.md` (every step explained, in Chinese), `solutions.png` (one
picture for each exercise, drawn by `fig_solutions.py`), and three small examples by hand, each with its
picture: `fisher_by_hand.py` (the Fisher matrix on three points), `gain_by_hand.py` (how the unknown gain widens R) and
`how_many_by_hand.py` (how many experiments we need before we may promise 90 %). The scripts below are still empty, so that the student can do them later without help.

| Exercise | Stage | Claude's version in the code | Done by the student |
|---|---|---|---|
| `ex1_signal.py`: the function s(t) | 1 | `signal()` in mrs_model.py | not yet |
| `ex2_fisher.py`: the Fisher matrix | 2 | `covariance()` in mrs_model.py | not yet |
| `ex3_coverage.py`: the coverage function | 2 | `summary()` in coverage.py | not yet |
| `ex4_gain.py`: the gain only multiplies R | 3 | `repaired()` in gains.py, tested by check_after.py | not yet |
| `ex5_how_many.py`: how many experiments we need | 4 | `threshold()` in conformal.py | not yet |

Three more notes in Chinese: `reading_order.md` says in which order to read the code, `ideas.md` explains every new
idea of the project on one small example, and `questions.md` has three short questions for each stage.
