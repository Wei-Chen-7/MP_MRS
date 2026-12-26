# The plan for the real spectra

Written on 2026-12-26, before any coverage on real spectra was computed. The date of the merge
into main is the proof. The code of all methods goes into main together with this file, so it was
fixed before the results too. Later changes go to the last section, nothing above it is edited.

## 1. The question

The fit of a spectrum gives an estimate of R = c_GABA / c_NAA and an error bar.
**How often does the 90 % interval contain the true R? Which repair helps, and how much wider does
it make the interval?** Every answer is about these phantoms and these models, not about patients.

## 2. What we already know (so this plan is not blind)

- Claude has read ANSWERS.md, results of an earlier test on the same data. It saved the file.
- The paper of the data gives the GABA gains of 14 series: 0.09 to 1.05, most of them below 1
  (Ma et al., https://arxiv.org/abs/2602.20289v2, Table 30). Check (b) repeated two of them.
- While writing the fit, Claude saw the estimate of one sample beside its true value (E3, 5 mM GABA).
- While it repaired the fit (section 4), Claude saw the estimates of about 45 more samples beside their
  names. Some names give the truth away: about ten were samples without GABA, and the names of E7
  and E8 contain the GABA content. So Claude knows that samples without GABA often get a value below
  zero (down to -0.14).
- Every choice in the model has a reason that needs no truth: the size and the shape of the misfit, simulated
  spectra, or a result that is impossible (E10 had a large negative amount of GABA). No coverage, no gain
  and no error was computed for a real sample.

## 3. Spectra

| | experiments | spectra | with GABA |
|---|---|---|---|
| main set | E1, E3, E4 (a to d), E7, E8, E9 (a, b), E11, E14 | 118 | 107 |
| extra set | E5 (a, b), E10, E16 | 41 | 38 |
| together | 11 | 159 | 145 |

- E16/RUN00 is left out: without NAA there is no ratio. No other spectrum is left out, whatever its
  fit looks like.
- The export is the one that info.json names. The truth is the label in info.json.
- **All 11 experiments together are the main analysis**, because the number of experiments limits everything:
  the error ranges of section 7 and what the methods D to G can learn. The main set alone is the second one.
- E10 stays in, although its authors call it "questionable". We also give the result without it. The paper says
  that E5 and E10 were made "with additional metabolites" (Section 3.3), but the files of the data set
  name none. The main set alone shows the result without them.
- In these two smaller analyses the methods D to G also learn only from the experiments that are left.
  The main set alone is too small for F and G at 90 % (exercise 5 asks why), so they are left out there.
- E2 (wrong pH) and E6 (bad water suppression) stay closed until the very end.

## 4. Fit

`mrs_model.py` as it is in main when this file is merged. In words:

- OFF and ON together, complex spectrum, 1.8 to 4.2 ppm, no zero filling.
- Six simulated signals: NAA, GABA, Glu, Gln, and creatine as two signals (3.0 and 3.9 ppm).
  Amplitudes may be negative.
- Line shape: a Lorentzian part with its own width for each signal (soft limit: ln(width / width of
  NAA) has sd 0.4, hard limit: 1), and a Gaussian part that all signals share. For the width of NAA and
  of the Gaussian part the soft limit is weak: ln(width / 1 Hz) has sd 1. Without the Gaussian part the
  misfit of E10 was twice as big, and its GABA came out negative.
- One small shift for each signal against NAA. Soft limit: sd 1.5 Hz. Hard limit: 4 Hz.
- Shift and phase of the whole spectrum, OFF and ON each.
- Baseline: cubic spline with knots every 0.4 ppm, complex, OFF and ON each.
- E14: the filter exp(-2.5 t) of the export is undone first.
- The misfit counts in units of its own size, not of the noise in the empty part. (With the empty part,
  and without the hard limits, GABA ran up to 8 Hz away in some spectra to repair the misfit of
  another signal. The hard limits come from creatine: its strong lines moved by 3 Hz at most.)
- Nine starting points, the lowest valley counts. Twelve other starting points find a lower valley in 1 of the
  159 spectra (in E10, R moves by 6 error bars). We leave that as it is.

## 5. Noise, two estimates

- *Empty*: differences of neighbouring points between -1.5 and 0.5 ppm.
- *Misfit*: what the fit leaves over, divided by the degrees of freedom.

## 6. The methods

Code: intervals.py (all methods), fit_all.py (A, B), fit_nuts.py (C), gains.py and repair.py (D, E),
conformal.py (F, G). score_all.py computes the numbers of section 7.

| | method | learns from other experiments |
|---|---|---|
| A | least squares, Cramer-Rao bound, noise *empty* | nothing |
| B | least squares, Cramer-Rao bound, noise *misfit* | nothing |
| C | NUTS with the same model, noise unknown | nothing |
| D | C, and the gain g_GABA/g_NAA is uncertain | how big gains are and how much they vary |
| E | D, and also an offset that does not depend on the GABA content | the size of the offset too |
| F | B, stretched by the conformal method for groups | how far off the other experiments were |
| G | E, stretched in the same way | the same |

"Before" is A and B. **"After" is D**, as planned in CLAUDE.md. E is an addition by Claude, because
a wrong baseline can add something even where there is no GABA. F and G belong to stage 4.

- A, B: estimate +- z times the error bar, with z = 0.674, 1.282, 1.645.
- C: from the 25th to the 75th, 10th to 90th, 5th to 95th percentile of the posterior. If R-hat of R is
  1.01 or more, that spectrum gets longer chains.
- D: the same for draws of rho / gain. rho is a draw of a_GABA/a_NAA from C, and the gain is drawn
  from what the other experiments teach.
- E: the same for draws of (rho - offset) / gain.
- What they teach: for every spectrum j with GABA or without, in every other experiment e,
  estimate_j ~ Normal(G_e R_j, s_j² + offset² + (scatter G_e R_j)²), ln G_e ~ Normal(mu, between²),
  with estimate_j and s_j = mean and sd of C. Priors: mu ~ Normal(0, 0.5), between and
  scatter ~ HalfNormal(0.5), offset ~ HalfNormal(0.05). A new spectrum gets
  ln gain = mu + between z1 + scatter z2, and offset z3, with z1, z2, z3 ~ Normal(0, 1).
- F: score = |true R - estimate| / error bar of B. Weights and threshold as in equation (6) of
  https://arxiv.org/abs/2306.06342v4 with all other experiments as calibration groups. Only spectra
  with GABA give scores.
- G: score = |true R - median| / half the width of the 90 % interval of E, learned without the experiment
  of the score and without the tested one. The interval is median +- threshold x this half width. The
  theorem of the paper does not cover this case exactly.
- D to G are first checked on simulated experiments with the design of ours (check_repair.py).

Whatever uses the truth is learned on the other experiments only, never on the tested one.

Checks before the real result counts: A and B on 1000 simulated spectra (check_simulated.py), C on 200
(check_nuts.py: R-hat below 1.01, coverage 86 to 94 %), and that the gain may wait until after the fit
(check_after.py, 10 spectra).

## 7. The numbers

For each method and for the levels 50, 80 and 90 %, over the 145 spectra with GABA:

1. **Coverage**: the share of spectra whose interval contains the true R.
2. The same with equal weight for every experiment (the guarantee of method F is about this one).
3. **Width**: the median of (upper - lower).
4. **Interval score**: the mean of width + (2/alpha) x (distance of the truth from the interval),
   alpha = 1 - level (Gneiting & Raftery 2007, https://doi.org/10.1198/016214506000001437). Lower is better.

5. The **difference between the score of each method and the score of B**, on the same spectra.

Their errors: 10,000 times we draw 11 experiments with replacement (seed 2026). With only 11 the
usual 2.5th and 97.5th percentile lie too close together: in our test with made-up numbers their range
had the truth inside in 85 % of 300 trials, not in 95 %. So we take the 0.97th and the 99.03rd percentile
("expanded percentile interval", Hesterberg, https://arxiv.org/abs/1411.5279, Section 5.3). With them it
was 91 % of 1000 trials: better, still a bit too narrow. For D to G the experiments are not quite independent,
because each of them helps to teach the others. This bootstrap ignores that.

Words that we will use:
- An error bar is **too small** if this 95 % range of its coverage lies below 90 %. If the range
  contains 90 %, the error bar **may be honest**: with 11 experiments the range is wide, so this is
  not a proof. If the range lies above 90 %, the error bar is **bigger than needed**.
- A repair **works** if the repaired error bar is not too small and its interval score is lower than the scores
  of A and B. If the 95 % range of its difference to B contains zero, we say that this is not certain.

## 8. Samples without GABA (14 spectra)

They are not in the numbers above. For them we give: how often the 90 % interval contains 0, and
the upper limit (estimate + 1.645 error bars; for C to E the 95th percentile).

## 9. What else we look at

- One thing changed at a time, for A and B: no small shifts; knots every 0.24 ppm; knots every 0.8 ppm.
- For D: all four priors half as wide, and twice as wide.
- Errors of the labels: the data set gives about +-4 % (E1) and +-10 % (E2 to E4) for GABA, nothing for
  the others. As an upper limit of their effect we count again, and an interval counts as a hit if
  it touches the range from 0.9 R to 1.1 R.
- Coverage of each experiment.

## 10. The end

The stress set E2 and E6 is opened once, with the methods A to G as they are then.

## Predictions of the student

Asked on 2026-12-26 for the coverage of A and B. They go to LOG.md.

## Changes after the merge

Merged into main on 2026-12-26, 07:56 UTC (pull request 3). Nothing above this line was edited since then.

- 2026-12-26, after the first coverage of A and B was seen: `explore_errors.py` and `fig_why.py` were added.
  They show what the errors look like (slope, offset, the creatine line). No method uses them.
- 2026-12-26, after the first coverage of A and B, before any result of C to G on real spectra:
  `fit_nuts.py` stopped with an error at the 37th spectrum, the first one with another number of data points (NumPyro
  can't use an old sampler for data of a new size). Now each size has its own sampler. Model, seeds and settings
  are the same. `gains.py` and `repair.py` now also write down the divergences of the sampler. No method changed.
- 2026-12-26, after the result of C to G: longer chains in two places. `fit_nuts.py` now asks for at least 400 effective draws, not only for
  R-hat below 1.01 (both are the advice of https://arxiv.org/abs/1903.08008, Section 2). That changed 3 of 159 spectra, the others are
  exactly the same. `gains.py` takes 4000 instead of 1000 draws per chain, because the width of D jumped by 4 % from one random seed
  to the next. Models, priors and all other settings are the same. LOG.md shows the results before and after.
- 2026-12-26: `check_after.py` failed in one of its ten spectra (E10/GEL02, 6.1 % of the width instead of less than 5 %). Now both ways get
  longer chains (2000 effective draws, at most 16000 draws per chain), and there is a second comparison without the noise of the draws.
  The limit is the same, and the check still fails in this spectrum. LOG.md says why, and why the gain may wait all the same.
- 2026-12-26: `check_worst.py` was added. It samples the NUTS runs with the most divergences again. Its first run failed (one of ten moved by
  5.4 % of the width, limit 5 %) because of too few draws. Now it takes 8000 effective draws, with the same limit, and passes.
- 2026-12-26: `parallel.py` stops with an error if a process dies (before, it waited for ever).
- 2026-12-26, after the stress set was opened: `fig_stress.py` was added, and `explore_errors.py` now also asks how much wrong labels could
  change the result of B. No method uses them.
- 2026-12-26, after the stress set, because of the fresh-eyes test (LOG.md): one more analysis in `repair.py` and `score_all.py`, "without E5". New script `rivals.py`: an
  interval that never looks at the spectrum, and B with only a corrected gain. All results were known when these were added. `fig_repair.py` shows the score of
  the first one as a dashed line. `explore_errors.py` no longer tests wrong labels (section 9 had planned this; it is in results/coverage.csv), but counts the
  hits of B when the line of each experiment is taken away. No method, prior or planned number changed: all rows that were in the tables before are the same.
