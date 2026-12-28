# Are GABA error bars honest? A test on real MRS spectra with known answers

Software for magnetic resonance spectroscopy (MRS) reports the ratio GABA/NAA with an error bar.
**How often does the 90 % interval contain the truth?** We test it on real scanner spectra of
phantoms: bottles and gels with a known content. Then we test which repair works, and how much
wider it makes the intervals.

Everything here is about these phantoms and these models. It says nothing about patients.

## The idea in five lines

One spectrum shows the *signal* of GABA, $a = c \cdot g$: the content $c$ times a gain $g$. The gain says
how much the real signal of 1 mM differs from the simulated one (relaxation, imperfect pulses).
The usual error bar knows the noise, but not the gain. So it can be too small, no matter how good the
spectrum is. To see this you need the true content, and that is what phantoms are for.

## The answer

![Coverage, width and score of all methods](figures/repair.png)

- On real spectra the usual 90 % interval (B) contained the true GABA/NAA in only **11 %** of 145 spectra.
  With whole experiments drawn at random, the 95 % range is 1 to 27 %. On simulated spectra the same code gives 89 %.
- A better sampler with the same model hardly helps (C: 11 %).
- An interval that also allows for a gain that changes from experiment to experiment, learned from the other
  experiments (D), contained the truth in **85 %** of the spectra (64 to 97 %).
- The price: it is **about 5 times as wide** (3.5 times in the main set, see below). Its typical width is 0.52, and the
  typical true value is 0.33.
- Is it better than an interval that never looks at the spectrum? With all 11 experiments this is **not certain**. In the eight
  experiments of the main set it is better.

| | method | 90 % interval contains the truth | median width | interval score | score - score of B |
|---|---|---|---|---|---|
| A | least squares, noise from the empty part | 9 % (1 to 21) | 0.07 | 2.88 | +0.26 (+0.20 to +0.33) |
| B | least squares, noise from the misfit | 11 % (1 to 27) | 0.11 | 2.62 | - |
| C | full posterior (NUTS) | 11 % (1 to 26) | 0.12 | 2.51 | -0.11 (-0.20 to -0.04) |
| D | C + uncertain gain | 85 % (64 to 97) | 0.52 | 0.92 | -1.70 (-3.27 to -0.03) |
| E | D + uncertain offset | 88 % (66 to 99) | 0.51 | 0.88 | -1.74 (-3.32 to -0.11) |
| F | B, stretched (conformal) | 96 % (84 to 100) | 0.92 | 1.10 | -1.52 (-2.95 to -0.28) |
| G | E, stretched (conformal) | 94 % (82 to 100) | 0.78 | 0.93 | -1.69 (-3.05 to -0.59) |

In brackets: 95 % ranges from drawing whole experiments. With so few experiments they are still a little too narrow: in a test with
made-up numbers they contained the truth in 91 % of 1000 trials (`python coverage.py`). The interval score adds a penalty for every
miss to the width; lower is better. The methods are explained below.

In the words that `PREREG.md` had fixed before: the error bars of A, B and C are **too small** (the whole range lies below 90 %). The repairs D to G
**work**: their range contains 90 %, and their score is better than the scores of A and B. That does not prove that they are honest,
because the ranges are wide.

### How sure is this?

| analysis | B contains the truth | D contains the truth | width of D | score of D - score of B |
|---|---|---|---|---|
| all 11 experiments (the main analysis) | 11 % (1 to 27) | 85 % (64 to 97) | 0.52 | -1.70 (-3.27 to -0.03) |
| main set alone, 8 experiments | 5 % (0 to 9) | 90 % (78 to 97) | 0.35 | -2.19 (-3.90 to -1.13) |
| without E10 | 10 % (1 to 26) | 87 % (61 to 99) | 0.54 | -1.68 (-3.33 to +0.09) |
| priors of D half as wide | 11 % (1 to 27) | 85 % (64 to 97) | 0.48 | -1.76 (-3.31 to -0.12) |
| priors of D twice as wide | 11 % (1 to 27) | 87 % (65 to 99) | 0.53 | -1.67 (-3.25 to +0.00) |
| without E5 | 5 % (1 to 11) | 89 % (77 to 97) | 0.35 | -2.36 (-3.70 to -1.30) |

The first five were planned before, the last one was added after we had seen the result.

- That the usual error bars are too small is certain in all of them, and with all four fits that we tried.
- That D is better than B is less certain. The range of the difference stays below zero only by a hair, and in two of the planned analyses it
  just contains zero. At the levels 50 and 80 % it contains zero, too. There the intervals contain the truth in 6 % and 8 % (B), and
  in 49 % and 79 % (D).
- One experiment is the reason: E5. Its score is worse with D than with B, in the ten others it is better. In the main set, and without
  E5, D is clearly better.
- If every experiment counts the same, no matter how many spectra it has: B 12 % (1 to 28), D 84 % (67 to 96).

### Is the repaired interval useful?

We asked this only after all results were seen (`rivals.py`). Two simple rivals, 90 % intervals:

- **No spectrum.** An interval that never looks at the spectrum: the middle 90 % of the true ratios in the other experiments. It contains the
  truth in 88 % (80 to 97 %), its width is 0.85 and its score 1.05 (the dashed line in the figure). The usual error bar B is
  clearly worse than this: score +1.57 (+0.64 to +2.65). For D the difference is -0.12 (-0.72 to +0.79): not certain. In the main set alone it is
  -0.61 (-1.24 to -0.23): there D is better.
- **Only correct the gain.** B, divided by the typical gain of the other experiments, with no extra width. It contains the truth in 53 %
  (26 to 75 %). So a correction alone is not enough.

## The spectra

159 spectra from 11 experiments, all from phantoms with NAA, creatine, GABA, Glu and Gln.

| | what | sequence, repetition time | spectra with GABA (without) | slope | B contains the truth | D contains the truth |
|---|---|---|---|---|---|---|
| E1 | solution | WIP, 2 s | 11 (2) | 0.83 | 1 | 11 |
| E3 | solution | WIP, 2 s | 14 (1) | 0.78 | 0 | 14 |
| E4 | gel, scanned four times | WIP, 2 s | 28 (4) | 0.69 | 3 | 26 |
| E7 | solution | CMRR, 3 s | 15 (1) | 0.58 | 0 | 12 |
| E8 | gel | CMRR, 3 s | 7 (1) | 0.77 | 0 | 7 |
| E9 | gel, scanned twice | CMRR, 3 s | 15 | 0.67 | 1 | 15 |
| E11 | gel | CMRR, 3 s | 7 (1) | 0.83 | 0 | 5 |
| E14 | gel | CMRR, 2 s | 10 (1) | 0.77 | 0 | 8 |
| E5 | solution, scanned twice | WIP, 2 s | 16 | 1.31 | 9 | 4 |
| E10 | gel | CMRR, 3 s | 4 (1) | 0.78 | 2 | 3 |
| E16 | solution | CMRR, 2 s | 18 (2) | 0.61 | 0 | 18 |

Slope: of estimate (B) against truth. It should be 1. "Main set" are the first eight.

- **Two versions of the MEGA-PRESS sequence**: WIP (Siemens) and CMRR (University of Minnesota). No method knows this. It may be one of
  the reasons why the gain changes.
- **E5 is special.** All its bottles have the same GABA and the same NAA. Only the glutamine changes, so there is no line, and the slope is estimate /
  truth. How much GABA we find there depends on the fit: 1.31 with the planned fit, 1.00 without the small shifts, 0.89 with a
  stiffer baseline. E5 gives 9 of the 16 hits of B and 12 of the 22 misses of D.
- **E5, E10 and E16 are not in the paper of the data.** It says that E5 and E10 were made "for other projects with additional metabolites"
  (https://arxiv.org/abs/2602.20289v2, Section 3.3), but the files of the data set name none.
- **The 14 samples without GABA** are not in the numbers above, as planned. Here the interval should contain 0. The 90 % intervals do this in
  A 4, B 5, C 8, D 8, E 9, F 14, G 14 of 14. In 6 samples even the upper limit of D lies below zero. The reason is the offset, see the next part.
- E16 has one more sample, without NAA. It has no ratio and is left out.

## Why the usual error bars miss

Noise is not the problem. The estimates are off in the same way again and again: in 122 of 145 spectra
the interval of B lies completely below the truth. Within one experiment, estimate against truth is almost a straight line. If we
take this line away, the same error bars contain the truth in 84 % (`python explore_errors.py`; this uses the truth, so it is no repair).
The line is wrong in two ways:

- **The gain.** The slope should be 1. It is 0.58 to 0.83 in ten of the experiments, all but E5. This is not only our fit: the paper of the
  data reports slopes below 1 for all seven of its methods, LCModel included (https://arxiv.org/abs/2602.20289v2, Section 7.2).
- **An offset.** Where there is no GABA the estimate should be 0. The lines say -0.16 to -0.01. The big line of
  creatine sits on the same place as GABA. Where our line shape does not match it perfectly, the fit repairs it with
  negative GABA:

![Fit of three samples without GABA](figures/why.png)

How bad it is depends on the fit. We tried four: the planned one, one without the small shifts between the signals, and two with a
softer and a stiffer baseline. B contains the truth in 11 %, 43 %, 15 % and 12 %. The error bars are too small in all of them. The fit
without the small shifts is the best one here, although it leaves more of the spectrum unexplained.

## When something goes wrong: the stress set

Two experiments were opened once, at the very end. In E2 the pH was wrong on purpose, in E6 the water
suppression was bad. All methods learned from the 11 normal experiments only. 90 % intervals that contain the truth:

| | E2, wrong pH | E6, bad water suppression |
|---|---|---|
| A | 1 of 14 (width 0.04) | 5 of 9 (width 0.08) |
| B | 2 of 14 (width 0.14) | 5 of 9 (width 0.14) |
| C | 3 of 14 (width 0.18) | 7 of 9 (width 0.20) |
| D | 4 of 14 (width 0.36) | 8 of 9 (width 0.81) |
| E | 4 of 14 (width 0.39) | 9 of 9 (width 0.76) |
| F | 12 of 14 (width 1.11) | 9 of 9 (width 1.11) |
| G | 7 of 14 (width 0.58) | 9 of 9 (width 1.13) |

![Intervals before and after the repair in the two stress experiments](figures/stress.png)

**E2 is a clear failure.** At the wrong pH the fit hardly sees the GABA: the slope of estimate against truth is 0.16, while it is
0.58 to 1.31 in the normal experiments. D and E contain the truth in the four samples with the least GABA and miss all ten others.
F contains nearly all, but only because its intervals are so wide. A repair only knows the mistakes that it has learned from. The
intervals give no warning, but the spectra do: here the misfit is 4.0 times the noise (median), in the normal experiments it is 1.2 to 2.7 times. We
saw this only after the result, and no method uses it.

**E6 is no problem for this fit.** The slope is 0.67, as in the normal experiments. Claude had guessed the opposite before the run
(`LOG.md`). Both are single cases, one experiment of each kind, so there are no error bars here.

## Run it

You need Python 3.12, git and 1 GB of free disk space. On Debian and Ubuntu you also need the package `python3.12-venv`. The two longer
runs need 8 GB of memory. Tested on Linux only.

```bash
git clone https://github.com/Wei-Chen-7/MP_MRS && cd MP_MRS && bash make_all.sh
```

This builds the environment, downloads the data (60 MB, they are not part of this repository) and draws
every figure from the tables in `results/`. It takes about 2 minutes with a fast network. Two longer runs:

| command | what it does | time on 4 cores |
|---|---|---|
| `bash make_all.sh full` | computes every table again from the spectra, then the figures | about 2.5 hours |
| `bash make_all.sh checks` | runs every check | about 4 hours |

## The checks

| script | question | result |
|---|---|---|
| `check_reader.py` | Can we read all files? | yes, all 22 series |
| `check_model.py` | Does the fit of a simulated spectrum give back what we put in? | yes |
| `check_gains.py` | Do we get the gains of the paper of the data (its Table 30) for E3 and E14? | yes, within 0.02, with the recipe and the export of the paper |
| `check_simulated.py` | Is the usual error bar honest when the model is right? | yes: 89 % of 1000 simulated spectra (B, 90 %) |
| `coverage.py`, `conformal.py` | Do the statistics give the known answer on made-up numbers? | yes |
| `check_nuts.py` | Is NUTS honest on simulated spectra? | yes: 88.5 % of 200, R-hat below 1.01 |
| `check_worst.py` | Do divergences of NUTS harm the result? | no, but the check failed at its first run |
| `check_after.py` | May the uncertain gain wait until after the fit? | yes, but the check fails in 1 of 10 spectra: its posterior has two valleys, and its lower end jumps from run to run |
| `check_repair.py` | Do the repairs work on simulated experiments? Do they peek at the tested one? | yes (D: 88 and 90 % in two kinds of simulated worlds), and no |

`LOG.md` has the details, also about the two checks that failed.

## The methods

| | method | what it learns from the other experiments |
|---|---|---|
| A | least squares, Cramer-Rao bound, noise from an empty part of the spectrum | nothing |
| B | least squares, Cramer-Rao bound, noise from the misfit | nothing |
| C | the full posterior (NUTS) with the same model | nothing |
| D | C, and the gain is uncertain | how big gains are and how much they vary |
| E | D, and an uncertain offset | also the size of the offset |
| F | B, stretched with a conformal method for groups | how far off the other experiments were |
| G | E, stretched in the same way | the same |

Whatever is learned from true contents is learned on the *other* experiments, never on the tested one.
The plan, PREREG.md, was in `main` before we computed any coverage on real spectra.

## What is where

| | |
|---|---|
| `PREREG.md` | the plan: spectra, fit, methods, numbers, and what we already knew |
| `LOG.md`, `STATUS.md` | what happened, in order; where we are |
| `LITERATURE.md` | who has tested the error bars of MRS before |
| `download_data.py`, `mrs_read.py`, `samples.py` | get the spectra, read them, list what is in the bottles |
| `mrs_model.py` | the model, the least-squares fit, the Fisher matrix |
| `fit_all.py`, `fit_nuts.py`, `parallel.py` | fit all spectra on all cores: A and B, then C |
| `gains.py`, `repair.py`, `conformal.py` | the repairs D to G |
| `intervals.py`, `coverage.py`, `score_all.py` | from fits to intervals to coverage, width and score |
| `rivals.py`, `explore_errors.py` | two simple rivals of the repairs, and what the errors look like (looks after the result, no method uses them) |
| `stress.py` | the stress set, opened once at the end |
| `check_*.py` | the checks, see the table above |
| `fig_*.py` | one script for each figure in `figures/` |
| `results/` | all tables that the scripts write |
| `exercises/` | the [ME] parts as exercises, and Claude's solutions with explanations |

## Who wrote what

- **The student**: the question, the plan and the rules of the project (`CLAUDE.md`), and the decisions noted in
  `LOG.md`. The interpretation and the final text are the student's and are not in this repository.
- **Before this repository**: `mrs_read.py` and `ANSWERS.md` came together with the plan. `CLAUDE.md` says that
  another Claude session had tested the data before.
- **Claude** (an AI model of Anthropic): all other code and figures, `PREREG.md`, `LITERATURE.md`, `LOG.md`,
  `STATUS.md` and this README.
- `CLAUDE.md` marks some parts [ME]: the student does them first. The student asked Claude to run the whole project
  first, so the code holds Claude's version of these parts. Later the student also asked Claude to solve the exercises and to
  explain them, so `exercises/solutions.md` with the derivations is Claude's work, too. The table in `exercises/README.md` says which of
  them the student has done since then.

## What changed after PREREG.md

The plan came into `main` at 07:56 UTC on 2026-12-26 (pull request 3). Nothing in it was edited after that. The last section
of `PREREG.md` lists every later change of a method, a check or an analysis. In short:

- **Longer chains**, after the first look at the result of C to G. `fit_nuts.py` now also asks for 400 effective draws, and
  `gains.py` takes four times as many draws, because the numbers jumped a little from one random seed to the next. The coverage of
  C, D and E stayed the same, G fell from 97 to 94 %.
- **Repairs of the code**: `fit_nuts.py` stopped with an error when the number of data points changed, and `parallel.py` waited for ever when
  a process died.
- **Added after the first result**: `explore_errors.py`, `fig_why.py`, `fig_stress.py`, `check_worst.py`, `rivals.py` and the analysis
  without E5. No method uses them.
- **Two checks failed at their first run**, and we made them sharper, with the same limits: `check_worst.py` and `check_after.py`.
  `LOG.md` tells the whole story.
- No model, no prior and no spectrum was changed.

**The fresh-eyes test.** At the end a new Claude agent, which had not seen the work, followed the README from a clean clone and tried to break
the main claim. The claim held. But it found that the README left out important things: the main set, the samples without GABA, the two sequences,
what is special in E5, and the comparison with an interval that never looks at the spectrum. They are in now. `LOG.md` has the list.

## Limits

- **11 experiments.** The unit is the experiment, not the spectrum: in the solution series one bottle was spiked step by step, and
  some samples were scanned several times. So all ranges are wide. (E10 and E11 follow the same recipe. The data set counts them as
  different gels. If they were the same ones after all, the analysis without E10 would be the right one.)
- **One scanner**: all spectra come from the same Siemens Skyra (3 T).
- **One fit.** We tested our own fit with two estimates of the noise and one sampler, not LCModel or another
  common program. Its small shifts and its line shape are part of the result (`figures/why.png`). We used the export of the data that the data
  set recommends. For E1 to E4 the paper used another one.
- **No correction for relaxation.** The gain of GABA against NAA stays in the estimate, because the data set gives no
  relaxation times. This is one of the things that the usual error bar leaves out.
- **The labels have errors too**: about +-4 % for GABA in E1 and +-10 % in E2 to E4, not documented for the others. They can't explain
  the result: even if every label were off by 10 %, always in the direction that helps, B would contain the truth in 18 % only.
- **Not blind**: Claude had seen an earlier test on the same data and some estimates while it wrote the fit
  (`PREREG.md`, section 2).
- **Phantoms**: no macromolecules, no movement, very narrow lines. A brain is harder.
- A repair that is learned from these experiments holds for a new experiment *like these*, not for any scanner.

## Data and sources

- Spectra: https://qyber.black/mrs/data-megapress-spectra, described in Ma et al. 2026,
  https://arxiv.org/abs/2602.20289 (version 2). Simulated signals:
  https://qyber.black/mrs/data-mrsnet-basis. Both are under the licence AGPL-3.0. They are not part of this
  repository; `download_data.py` fetches fixed versions and compares checksums.
- Conformal method for groups: Lee, Barber & Willett, https://arxiv.org/abs/2306.06342.
- Interval score: Gneiting & Raftery 2007, https://doi.org/10.1198/016214506000001437.
- Bootstrap interval for few groups: Hesterberg, https://arxiv.org/abs/1411.5279.
