# Log

Facts only: commands, numbers, decisions. The newest entry is at the end.

## 2026-12-26, session 1

- Saved CLAUDE.md, ANSWERS.md and mrs_read.py from the first message, word for word.
  Check: the message put together again from the three files is identical to the upload,
  byte by byte.
- The GitHub repository was empty (no main branch) and its visibility was "public".
- Decision (student): the repository stays public from now on and all files are pushed,
  the working files included. CLAUDE.md had planned this for stage 5.
- Decision (student): main starts with one empty commit. Everything else comes into main
  through pull requests that the student merges.

### Stage 0: environment

- `bash setup.sh` in an empty folder, without a pip cache: 15.1 s, exit code 0. The folder .venv
  has 623 MB (not in git). Python 3.12.3, numpy 2.5.5, scipy 1.18.1, pydicom 3.0.2, nibabel 5.5.0,
  matplotlib 3.11.2, jax 0.12.2, numpyro 0.23.0. All 22 packages are pinned in requirements.txt.
  `pip check`: no broken requirements.
- Machine: 4 cores, 15 GB of memory. jax runs on the CPU.
- Test of NUTS on a posterior that we know on paper: 25 values from Normal(2, 1) with seed 1,
  sigma = 1 known, prior mu ~ Normal(0, 10); 4 chains, 500 warm-up and 2500 kept steps each.
  On paper: mean 2.0021, sd 0.2000. NUTS: mean 2.0045, sd 0.2026, R-hat 1.0007, 3.0 s.
  The two means differ by 0.67 times the expected sampling error.
- mrs_read.py can be imported (nibabel prints a warning about its DICOM readers). It is not
  yet tested on a file: stage 1.
- This machine changes the default font of matplotlib (/etc/matplotlib/matplotlibrc). Our figure
  scripts call `matplotlib.rcdefaults()`, so that a figure looks the same on every machine.

### Stage 0: literature

- Result: no paper found that counts how often the error bar contains the truth on real spectra
  of phantoms. Three papers count it on simulated spectra: Marjańska 2022, Clarke 2021 and
  Merkofer 2026. The first two were not in the list in CLAUDE.md. Table, searches and limits:
  LITERATURE.md (17 papers on MRS). Figure: `python fig_literature.py`.
- Blocked for this machine: the PhD thesis of M. Chandler (Cardiff 2019, same group, probably
  the same phantoms), Rizzo 2022 (MICCAI), the full text of Landheer & Juchem 2021. The links are in
  LITERATURE.md.

### Facts in the data paper that differ from CLAUDE.md or add to it

Source: Ma et al., https://arxiv.org/abs/2602.20289, version 2 of 11 Dec 2026.

- TR is not always 2 s. It is 2 s in E1 to E4, E6 and E14, but 3 s in E7, E8, E9 and E11
  (Table 1). TE is 68 ms (Section 3.3).
- E5 and E10 were "acquired for other projects with additional metabolites" (Section 3.3).
  CLAUDE.md says that they have the same five metabolites. To check in info.json in stage 1.
- Water suppression was poor in E6, and also in sample GEL02 of E11 (Section 3.3). E11 is in our
  main set.
- Errors of the GABA labels are documented only for E1 to E4: about 10 %/sqrt(n) after n steps
  plus less than 5 % from the stock, "a few percent over most of a series" (Appendix D.9). The
  other series have no documented error (Section 3.6).
- As in CLAUDE.md: without E2 and E6 there are 118 spectra from 8 experiments, 11 of them
  without GABA (counted from Table 1).

### How sharp is check (a) of stage 2?

Binomial calculation. The check passes if the 90 % interval contains the truth in 86 to 94 % of
n simulated spectra.

| n | SD of the coverage | a correct method fails | a method with only 85 % coverage passes |
|---|---|---|---|
| 200 (plan) | 2.12 points | 4.4 % | 39 % |
| 1000 | 0.95 points | 0.003 % | 20 % |

Open: the student decides whether we use 1000.

### For PREREG.md

- Claude has read ANSWERS.md, because it saved the file in session 1. The file holds results of
  a test on real data. So the choices in PREREG.md are not blind on Claude's side, and PREREG.md
  has to say so.

## 2026-12-26, session 1, second part

- The student merged pull request 1 (stage 0).
- Decision (student): from now on Claude merges its own pull requests. Stage 1 starts today, and
  Claude may run the whole project to the end. The checks and rules of CLAUDE.md stay.
- So Claude also writes a version of the [ME] parts that the code needs. Each one is marked in the
  code, and it waits as an exercise in exercises/. The derivations are not written down.
- The student fetched the blocked thesis (Chandler 2019, 174 pages). Read: the whole text searched,
  Chapter 3 read. It is about our phantoms E1 to E4 and holds no test of the error bar of a fit.
  Now line 18 of LITERATURE.md.

### Stage 1: data

- `python download_data.py`: 628 files, 60.5 MB, 49 s, no failure. Every file has a checksum in
  data_files.txt, and both sources are pinned to one commit. A second run finds all files.
  The 476 files of CLAUDE.md, plus 120 files of the paper's export for E1, E3 and E4a-d, 22 info.json
  and 10 basis files.
- `python check_reader.py`: all 596 spectrum files of the 22 series can be read. 2048 points of 0.8 ms
  (E1 to E3, E4a, E4c, E5a, E12b) or 0.5 ms (the others), and 4128 points of 0.25 ms (E14, E15).
- The labels of all used series match the folder names.
- E5, E10 and E16: info.json and the README of the data name no other metabolites. The mean
  misfit of the fit shows no unknown line either, except a weak one at 3.50 ppm in E7, E8, E9a
  and E10. The file E10/comments says: "This is dataset is questionable (student dataset)."
- Errors of the labels, from the files of the data set: phantoms.ods gives a lowest and a highest
  GABA content for E1 (about +-4 %), E2, E3 and E4 (about +-10 %). Glu was weighed with the wrong
  molar mass (169.11 instead of 187.13 g/mol), so the true Glu is about 10 % below its label.
- Noise: flat in time (white) in the exports named by info.json, except E14. There it shrinks like
  exp(-2.48 t) (`python fig_noise.py`), so a filter was applied. The reader function undoes it with
  exp(2.5 t). The paper's export for E1 to E4 has a filter too, we use it only for check (b).

### Stage 1: model

- Starting point: the formula in CLAUDE.md. Changes, chosen by the misfit, not by the truth:
  creatine counts as two signals (3.0 and 3.9 ppm), and every signal may sit up to a few Hz beside
  its simulated place (soft limit, sd 1.5 Hz). Each width may differ from NAA (soft limit, factor
  1.5). OFF and ON have their own shift and phase. The baseline is a cubic spline, knots every 0.4 ppm.
- Test on every third sample of the main and extra set (59 samples): with the small shifts, misfit /
  noise (median) falls from 1.97 to 1.59, and R moves by 2.3 error bars (median). A looser limit
  (3 Hz instead of 1.5 Hz) moves R by 0.01 error bars. Other knots (0.24 or 0.8 ppm) move it by
  0.7 to 0.9 error bars.
- What is left: the misfit has the same shape in all series, mostly at 2.45 to 2.8 ppm, where
  NAA has its CH2 group. So the simulated signals do not fit the phantoms perfectly.
- Not blind: while Claude wrote the first version of the fit, it saw the true content of one sample
  (E3, 5 mM GABA) beside the estimate.
- `python check_model.py`: with almost no noise all amplitudes come back within 0.04 %. With the
  noise of E3 (100 simulated spectra) error / error bar has a spread of 0.86 to 1.06.
- The first version of this check failed (95 % error): least squares ended in a wrong valley.
  Cause: only the best of nine first guesses was followed. Now the three best ones are.
- Figure: `python fig_e3.py`, one E3 sample (5 mM GABA, 15 mM NAA). Misfit / noise = 1.56.
- Not done: the student's own J-coupling simulation of GABA ("if there is time").

### Stage 2: the fit, repaired before any coverage was computed

- Test on all 159 spectra (main and extra set, no truth used): are nine starting points better than the
  three best ones? Yes: in 13 spectra the nine found a lower valley, and R moved by up to 34 error bars.
- What the wrong valleys looked like: GABA sat up to 8 Hz beside its place, or was 4 to 6 times wider than
  NAA. Then it repaired the misfit of other signals and was no longer GABA.
- Cause: the misfit is about 1.5 times bigger than the noise of the empty part. In units of that noise the
  soft limits looked too weak.
- Changes: (1) the misfit counts in units of its own size, (2) hard limits: a signal sits at most 4 Hz
  beside its place, and its width is within a factor 2.7 of NAA. In the strong creatine lines the largest
  values were 3.1 Hz and a factor 2.0. (3) All nine starts are followed: three widths times three places of GABA.
- Then E10 still looked wrong: a large negative amount of GABA in all five spectra (impossible), GABA at
  the hard limit, misfit / noise 5 to 7. The plot shows why: the creatine lines are narrower at the foot than a
  Lorentzian line, and creatine is about five times bigger than NAA there.
- Change (4): one more parameter, a Gaussian part of the line shape that all signals share. Misfit / noise in
  E10 falls to 2.4 to 3.2, and its GABA is no longer strongly negative. Where the lines are Lorentzian,
  nothing changes. All 159 spectra: misfit / noise (median) 1.55 -> 1.48.
- Test with 12 other starting points: a lower valley in 1 of 159 spectra (in E10).
- Then check (a) stopped: in one of the 1000 simulated spectra the Fisher matrix had no inverse. Cause: in
  one real spectrum of E11 the Gaussian part did all the work, and the Lorentzian width of NAA ran to
  e^-72 Hz. Nothing held it back. NUTS would have got lost there too.
- Change (5): ln(width of NAA / 1 Hz) gets the same weak soft limit as the Gaussian part (sd 1). Now that
  width is 0.2 Hz, with the same misfit / noise (1.37). In all 159 spectra the widths of both parts
  lie between 0.1 and 6 Hz. The fit is frozen now.
- Not blind any more: these tests printed about 50 estimates beside the names of the samples, and some
  names contain the GABA content. PREREG.md says so. From here on no estimate is printed beside a name.
- `python fit_all.py`: 159 spectra in 2.6 minutes.
- `python check_model.py` with the new model: with almost no noise 0.042 %, with noise a spread of 0.88 to 1.11
  (error / error bar, 100 simulated spectra). Passed.

### Stage 2: checks before the plan

- Check (a), `python check_simulated.py 1000` (each simulated spectrum copies a real one, R between 0
  and 0.8; 16 minutes; table in results/check_simulated.csv):

  | the interval that should contain the truth in | 50 % | 80 % | 90 % |
  |---|---|---|---|
  | noise from the empty part | 48.9 % | 80.7 % | 88.7 % |
  | noise from the misfit | 49.0 % | 80.7 % | 88.6 % |

  Sampling error at 90 %: 0.9 points. Allowed: 86 to 94 %. Passed. Mean error of R +0.0005, mean error
  bar 0.0281. CLAUDE.md asked for 200 spectra. We took 1000, because 200 are not sharp enough (see
  the table above, "How sharp is check (a)").

- Check (b), `python check_gains.py`, the recipe of the paper (magnitude of OFF, 1.0 to 4.2 ppm, true mixture
  fixed, one gain per metabolite and series, NAA = 1, loss "soft L1" as in the code of the paper), against
  its Table 30 (https://arxiv.org/abs/2602.20289v2):

  | | Cr | GABA | Glu |
  |---|---|---|---|
  | E3, paper | 1.12 | 0.84 | 1.09 |
  | E3, ours | 1.14 | 0.84 | 1.08 |
  | E14, paper | 0.94 | 0.70 | 0.85 |
  | E14, ours | 0.95 | 0.68 | 0.86 |

  Largest difference 0.02, allowed 0.10: passed. With plain least squares instead of soft L1 the same
  numbers are 1.19, 0.76, 1.07 and 1.03, 0.60, 0.91.
- `python coverage.py`: made-up numbers with known answers come out right (coverage 0.902 for 0.900 and 0.589 for
  0.589). The 95 % range from the bootstrap has the true coverage inside in 91 % of 1000 trials.
- `python conformal.py`: 4000 simulated data sets with 11 groups. The bars that were too small covered
  75.4 % instead of 90 %; stretched they cover 96.9 %, inside the bounds of the theorem (90 to 100 %).
- No peeking (part 1 of check_repair.py, tried on made-up estimates): with nonsense in the place of the
  true R of the tested experiment, its repaired intervals of D to G change by exactly 0.
- Added to the plan before the freeze: the difference of each score to the score of B with its own error range, and
  method D with narrower and wider priors.
- Changed before the freeze: method G measures the size of an interval by the half width of the 90 %
  interval, not by the standard deviation of the draws. In a simulation the standard deviation jumped by
  up to a factor 14 from run to run, the half width by about 2 %.
- PREREG.md is written. Student asked for a prediction of the coverage of A and B: no answer yet.

### Stage 2: the first coverage on real spectra

- PREREG.md and the code of all methods came into main at 07:56 UTC (pull request 3). After that:
  `python score_all.py`. The student gave no prediction before this run.
- 145 real spectra with GABA from 11 experiments (in brackets the 95 % range from whole experiments):

  | | 90 % interval contains the truth | median width | interval score |
  |---|---|---|---|
  | A, noise from the empty part | 9.0 % (1 to 21) | 0.073 | 2.88 |
  | B, noise from the misfit | 11.0 % (1 to 27) | 0.110 | 2.62 |

  On simulated spectra the same code gave 88.7 and 88.6 % (check (a)).
- One thing changed (A / B): main set alone 4.7 / 4.7 %, without E10 8.5 / 9.9 %, no small shifts
  26 / 43 %, knots every 0.24 ppm 13 / 15 %, every 0.8 ppm 11 / 12 %. If the labels may be 10 % off: 13 / 18 %.
- In the words of PREREG.md: both error bars are too small, in all six analyses.
- 14 samples without GABA: the 90 % interval contains 0 in 4 (A) and 5 (B) of them. The estimate is below
  zero in 11 of 14.

This is so low that we looked for three possible mistakes:

1. Wrong labels? No. In every experiment the estimates lie on a straight line against the labels
   (`python explore_errors.py`, figures/estimates.png), with a scatter of 0.02 to 0.10.
2. Wrong size of the simulated GABA signal? No. With the same signals check (b) gives the gains of the paper.
3. Does our fit add its own error? Yes, a part. The lines do not go through zero: offset -0.01 to -0.16
   (median -0.055), slope 0.58 to 1.31 (median 0.77). Without the small shifts the median offset is +0.004, but
   the spectra are fitted worse (misfit / noise 2.29 instead of 1.48). So the better fit has the worse GABA.
   The coverage is far below 90 % with and without them.

- Where the offset comes from (`python fig_why.py`): two of the 14 samples without GABA have no creatine either
  (one in E1, one in E16). They give +0.02 and +0.03. The 12 samples with creatine give -0.16 to +0.01, 11 of
  them below zero. There the fit uses negative GABA to repair the shape of the big creatine line, which sits
  on the same place.
- The main analysis stays as it was planned.
- Not only our fit gives too little GABA. The paper of the data (https://arxiv.org/abs/2602.20289v2, Section
  7.2) reports slopes below one for all seven of its methods, LCModel included. Relaxation was not modelled
  there, and we found no relaxation times for these phantoms.

### Stage 3: NUTS and the uncertain gain

- `fit_nuts.py` stopped at the 37th of 159 spectra. Cause: it was the first one (E4b) with another number of data
  points, and NumPyro can't use an old sampler for data of a new size. Fixed: each size has its own sampler. Tested
  with the three sizes back and forth. The 36 finished spectra were kept, the run went on from there.
- `python fit_nuts.py`: 159 spectra, about 55 minutes. Largest R-hat 1.0037, so every spectrum passes the limit of 1.01. Two
  needed longer chains (E8 with 1 mM GABA, E10/GEL02). 907 divergences in all, at most 75 of 4000 steps in one
  spectrum. `check_worst.py` samples the worst spectra again.
- NUTS against least squares (no true values needed): in most spectra the same estimate and the same error bar
  (median ratio 0.97 to 1.07 in each experiment). In about ten spectra with little GABA the error bar of NUTS is 1.3 to 2.3 times wider:
  the posterior has two hills (GABA a bit below or a bit above zero, at another place), and least squares sees only one.
  In E10/GEL02 NUTS leaves the wrong valley of least squares: +0.16 instead of -0.09.
- `python check_repair.py`, 60 data sets for each world. No peeking: the change is exactly 0. Coverage of the 90 %
  interval in the experiment left out, world 1 / world 2: D 88.7 +- 1.6 / 90.0 +- 2.7 %, E 89.9 +- 1.6 / 91.6 +- 2.6 %,
  F 96.9 +- 0.9 / 95.6 +- 1.6 %, G 98.4 +- 0.6 / 96.2 +- 2.0 %. So on simulated experiments the repairs do what they should.
- Before the first look at C to G on real spectra. The student gave no prediction. Claude's guess: C 15 %, D 75 % and three
  times as wide as B, E 80 %, F and G 95 % and very wide.
- `python repair.py` (180 times learned, largest R-hat 1.0094, one divergence), then `python score_all.py`.
  90 % intervals, 145 real spectra with GABA from 11 experiments (in brackets the 95 % range from whole experiments):

  | | contains the truth | median width | interval score | score minus score of B |
  |---|---|---|---|---|
  | B, least squares | 11 % (1 to 27) | 0.11 | 2.62 | - |
  | C, NUTS | 11 % (1 to 26) | 0.12 | 2.51 | -0.11 (-0.19 to -0.04) |
  | D, uncertain gain | 85 % (64 to 97) | 0.53 | 0.92 | -1.70 (-3.27 to -0.03) |
  | E, also an uncertain offset | 88 % (66 to 99) | 0.51 | 0.89 | -1.73 (-3.31 to -0.11) |

- The better sampler changes nothing: C has the same model as B, so it has the same blind spot. In 121 of 145
  spectra the interval of C lies completely below the truth.
- In the words of PREREG.md: D and E work. The error bar may be honest (the range contains 90 %), and the score is better than
  the scores of A and B. For D this is a close call: without E10, or with priors twice as wide, the range of the difference
  to B contains zero (-3.33 to +0.06 and -3.25 to +0.02), so there it is not certain.
- The price: the interval of D is five times as wide as that of B. The typical true value is 0.33, the typical width is 0.53.
- What D learns: gain about 0.64, spread of ln(gain) about 0.37. The width comes from this spread, not from the noise.
- Main set alone: D 90 % (78 to 97), width 0.35. E 94 % (83 to 99), width 0.38.
- D misses 12 of 16 spectra of E5. Its gain is the largest of all (slope 1.31, the others 0.58 to 0.83).
- Samples without GABA: the 90 % interval contains 0 in 4, 5, 8, 8, 9 of 14 (A, B, C, D, E).

Is this too good? Three ways it could be wrong:

1. The truth of the tested experiment leaks into the learning? No. Nonsense in its place changes nothing (check_repair.py).
2. Two experiments used the same bottles? By all that is written, no. The README of the data: "if the same set of phantoms was scanned
   repeatedly [...] the different scans are indicated by a letter (a,b,...) after the number". The paper, about its own experiments: "Different
   experiments scanned different objects" (https://arxiv.org/abs/2602.20289v2, Appendix B.1). But the five gels of E10 have the same
   names and contents as five gels of E11, scanned three weeks later. Test, done once without a script in the repository: leave out both at the same
   time when we learn. At 90 % D, E and F hit and miss exactly the same of their 11 spectra as before. At 50 % one spectrum changes from miss to hit for D
   (E10/GEL04) and one for F (E11/GEL03), at 80 % one for D (E11/GEL03). The planned analysis without E10 answers the same question.
   (An earlier version of this point said that E1 to E3 share a preparation history. Wrong: the paper means the steps within one series.)
3. The coverage is high only because E5 makes all other intervals wide? No. Without E5, D gives 89 % (77 to 97) with
   width 0.34, E 92 % (82 to 99) with 0.37. This was a look after the result, not a part of the plan.

- `python check_after.py` (may the gain wait until after the fit?): **failed** at the first run. In 9 of 10 spectra the two
  ways differ by 0.4 to 2.9 % of the width, in E10/GEL02 by 6.1 % (limit 5 %), and there the full run had R-hat 1.0102.
  Possible cause: this is the hardest of all spectra, with two valleys, and 400 effective draws are too few to see a difference of
  5 %. Test: longer chains on both sides, same limit. If the formula is wrong, the difference stays.

### Stage 3: longer chains, and the final table

- While we looked for the cause of that failure we checked how many effective draws every spectrum has. The advice of the
  authors of R-hat (https://arxiv.org/abs/1903.08008, Section 2) is R-hat below 1.01 *and* at least 400 effective draws. One spectrum had only 69
  (E14/GABA02), one 259 (E8 with 2 mM GABA). Now `fit_nuts.py` asks for both. It lets the chains go on, block after block, until
  they are long enough. Of 159 spectra 156 are exactly the same as before. Changed: these two, and E8 with 1 mM GABA (it stops earlier).
- Why in blocks: one long run of the sampler needs about 4 MB more every second and gives it back only at its end. The computer
  ran out of memory and killed the process. In blocks it needs at most 1.4 GB, and the draws are exactly the same.
- With the three new spectra `repair.py` gave D a width of 0.51 instead of 0.53 and G 94 % instead of 97 %. Too much for three spectra. The cause was
  chance in the learning step: one of the 180 learnings had an R-hat of 1.0103. With other random seeds the width of D was 0.512, 0.513,
  0.529 and 0.534, its coverage 84.8 % each time. So `gains.py` now takes 4000 instead of 1000 draws per chain. Model and priors are
  the same. Largest R-hat now 1.0029.
- **The final table** (90 % intervals, 145 real spectra with GABA, 11 experiments, in brackets the 95 % range from whole experiments):

  | | contains the truth | median width | interval score | score minus score of B |
  |---|---|---|---|---|
  | A, least squares, noise from the empty part | 9 % (1 to 21) | 0.07 | 2.88 | +0.26 (+0.20 to +0.33) |
  | B, least squares, noise from the misfit | 11 % (1 to 27) | 0.11 | 2.62 | - |
  | C, NUTS | 11 % (1 to 26) | 0.12 | 2.51 | -0.11 (-0.20 to -0.04) |
  | D, uncertain gain | 85 % (64 to 97) | 0.52 | 0.92 | -1.70 (-3.27 to -0.03) |
  | E, also an uncertain offset | 88 % (66 to 99) | 0.51 | 0.88 | -1.74 (-3.32 to -0.11) |
  | F, B stretched | 96 % (84 to 100) | 0.92 | 1.10 | -1.52 (-2.95 to -0.28) |
  | G, E stretched | 94 % (82 to 100) | 0.78 | 0.93 | -1.69 (-3.05 to -0.59) |

- Against the first run: C, D and E have the same coverage, only G fell from 97 to 94 %. Everything written above about D and E stays true.
- Other levels: the 50 and 80 % intervals contain the truth in 6 and 8 % (B), 49 and 79 % (D), 50 and 80 % (E). But at these two levels the range of
  the difference in the score between D and B contains zero (-0.56 to +0.20 and -1.59 to +0.18). So the better score of D is only certain
  at 90 %, and there by a hair (-0.03).
- Main set alone: D 90 % (78 to 97), width 0.35. E 93 % (82 to 99), width 0.38. Without E10: D 86 % (61 to 99), and the range of the
  difference in the score is -3.33 to +0.09, so there it is not certain. With priors twice as wide it is -3.25 to +0.004.
- Without E5 again (a look after the result, not a part of the plan): D 89 % (77 to 97), width 0.35. E 92 % (82 to 98), width 0.37. There the better
  score of D is certain at all three levels (difference to B at 50, 80, 90 %: -0.67 to -0.21, -1.82 to -0.61, -3.70 to -1.30). So E5 is the
  reason why it is not certain with all 11 experiments.
- Every experiment with the same weight: B 12 % (1 to 28), C 14 % (1 to 33), D 84 % (67 to 96), E 88 % (70 to 99). If the labels
  may be 10 % off: B 18 %, C 21 %, D 88 %, E 90 %. So label errors of this size do not explain the result of B.
- In 6 of the 14 samples without GABA even the upper limit of D is below zero, which is impossible: it is the negative GABA
  under the creatine line again, and an uncertain gain can't repair that. For E it is 5 of 14.

### Stage 4: the conformal method for groups

- `python conformal.py`, 4000 simulated data sets with 11 groups: the stretched 90 % interval has 96.9 % (the theorem says
  90 to 100 %), the interval that is not stretched 75.4 %.
- Real spectra: the lines F and G of the final table. In the words of PREREG.md both work: they are not too small, their score is better than
  that of B, and the range of the difference does not contain zero. But the scores of D and E are as good, with smaller intervals.
- Without E10 the ranges are 95 to 100 % (F) and 97 to 100 % (G): there the error bars are bigger than needed.
- Samples without GABA: both contain 0 in 14 of 14.

### Checks of NUTS

- `python check_nuts.py 200`: passed. Largest R-hat 1.0051. The 90 % interval contains the truth in 88.5 % of 200 simulated spectra (50 %: 49.0,
  80 %: 79.0). Least squares on the same spectra: 85.5 % (46.0, 78.5). With only 200 spectra the sampling error is 2 points; on
  1000 spectra least squares had 88.6 %.
- `python check_worst.py` (the ten spectra with the most divergences, sampled again with smaller steps): **failed** at the first run. In one of ten, E9b/GEL07,
  an end of the 90 % interval moved by 5.4 % of the width (limit 5 %). Two possible causes: too few draws in the second run (2161 effective),
  or a corner of the posterior that the usual sampler misses. Test on the two spectra with the largest moves (E9b/GEL07 and E4b/GABA02): both samplers with
  16000 draws per chain. Then the ends differ by 0.4 and 0.5 % of the width, although the usual sampler had 145 and 73 divergences. So it was
  too few draws, and the divergences do no harm. Now the second run takes at least 8000 effective draws, the limit is the same.
  Second run: **passed**, largest move 3.8 %, R-hat at most 1.0004.
- `python check_repair.py` again, with the longer chains of `gains.py`: no peeking, the change is exactly 0. Coverage of the 90 % interval,
  world 1 / world 2: D 88.3 +- 1.6 / 90.0 +- 2.7 %, E 89.9 +- 1.6 / 91.6 +- 2.5 %, F 96.9 +- 0.9 / 95.6 +- 1.6 %, G 98.6 +- 0.5 / 96.2 +- 2.0 %.
- `python check_after.py` again, now with longer chains on both sides: **failed again**, in the same spectrum. In 9 of 10 spectra the two ways differ by 0.4 to
  3.3 % of the width (limit 5 %). In E10/GEL02 the 5 % point differs by 21.6 %. So the chains were not the whole story. Two tests of the cause:
  1. Is the formula wrong? No. If way 1 starts from the same draws of rho as way 2, the difference in this spectrum is 0.5 % (at most 3.8 % in the others).
  2. Is the posterior different? No. It has two valleys, and the small one holds about 4 %, so the 5 % point sits at the edge between them. Both ways
     again with two other seeds (8 chains with 16000 draws for each way): the small valley holds 4.4 +- 0.8 % (way 1) and 4.3 +- 0.5 % (way 2), in single
     chains 1.5 to 9.2 %. Without the small valley all points from 5 to 95 % agree within 0.0005. (A one-time test, its script is not in the repository.)

  So the gain may wait until after the fit. But the chains seldom jump between the two valleys, and even all these draws give the 5 % point of this spectrum
  only to +- 0.02, a tenth of the width. So the check can't pass there. It stays as it is: failed in 1 of 10 spectra.
- What this means for the result: the lower end of C, D and E is uncertain in E10/GEL02. D misses the truth there by only 0.01. That is one of
  145 spectra, 0.7 points of coverage.
- All 159 spectra come from one scanner, a Siemens Skyra (3 T). The file headers say so, with the same serial number in every series except E14,
  whose files have no header. For E14 the paper says it (https://arxiv.org/abs/2602.20289v2, Section 3.3).

### The stress set (E2: wrong pH, E6: bad water suppression)

- Before the run: the part of `stress.py` that comes after the fits was tried out in a copy, with E10 and E11 in the place of the stress set and
  left out of the learning. It gives the same hits for A, B and C as the normal tables. E2 and E6 were still closed.
- Claude's guess, written down and pushed before the run (90 % intervals, samples with GABA). The student gave no prediction.
  A, B and C: almost none. E2: the paper gives GABA a gain of 0.09 there (https://arxiv.org/abs/2602.20289v2, Table 30), far below everything that
  the other experiments teach. So D and E contain the truth in less than 10 %, F and G only where there is little GABA.
  E6: the gain there is 0.32 (same table), at the lower edge of what is learned. So D and E contain the truth in about half of the spectra, F and G in most.
- `python stress.py`, run once on 2026-12-26 from 19:25 to 20:21 UTC. 90 % intervals that contain the truth, samples with GABA (median width):

  | | A | B | C | D | E | F | G |
  |---|---|---|---|---|---|---|---|
  | E2, 14 spectra | 1 (0.04) | 2 (0.14) | 3 (0.18) | 4 (0.36) | 4 (0.39) | 12 (1.11) | 7 (0.58) |
  | E6, 9 spectra | 5 (0.08) | 5 (0.14) | 7 (0.20) | 8 (0.81) | 9 (0.76) | 9 (1.11) | 9 (1.13) |

- The three samples without GABA: 0 lies in the interval of A in 0, of B, C, D and E in 1, of F and G in 3 of them.
- The sampler: in one of the 26 spectra, E2/GABA00 without creatine, the chains never agreed (R-hat 1.44, 4 effective draws after 16000 draws per chain). So its
  intervals of C, D, E and G mean nothing. It has no GABA and is not in the table above. All others: R-hat at most 1.0034, at least 604 effective draws.
- The guess was mostly wrong. Right: A, B and C contain almost nothing in E2, G finds only samples with little GABA there (true R up to 0.27), and F and G
  contain all of E6. Wrong: A, B and C contain more than half of E6. D and E contain 4 of 14 in E2, not less than one in ten. F contains nearly all
  of E2, not only the samples with little GABA. D and E contain nearly all of E6, not half.
- After the result, to understand it (no method uses this): the slope of estimate against truth (least squares) is 0.16 in E2 and 0.67 in E6. In the
  normal experiments it is 0.58 to 1.31. So in E6 our fit sees GABA as well as elsewhere. The 0.32 of the paper comes from another recipe (magnitude of OFF,
  1.0 to 4.2 ppm). In E2, D and E contain the truth in the four samples with the least GABA (true R 0.03 to 0.13) and in none of the ten others.
- A warning that needs no truth, also seen only after the result: in E2 the misfit is 4.0 times the noise (median), in the normal experiments 1.2 to 2.7
  times (medians), in E6 1.7 times.

### Stage 5

- A clone from GitHub and `bash make_all.sh`: 1 min 47 s, environment and download included. All figures and tables have the same bytes as in the
  repository.
- Could wrong labels be the reason (planned in PREREG.md, section 9; column coverage_labels_10_percent_off in results/coverage.csv)? If every label is
  off by 10 %, always in the direction that helps, the 90 % interval of B contains the truth in 18 % of the spectra instead of 11 %. So no. D learns the
  gain from the same kind of labels, so an error that all labels share changes nothing for D.
- GitHub shows the formula `c\,g` as "c,g". Now it is written with a dot.
- **Everything computed again** in a clone of the commit before pull request 5: the four tables of fits, all 159 rows of nuts.csv, repaired.csv, coverage.csv,
  intervals.csv, per_experiment.csv and without_gaba.csv have the same bytes as in the repository.

### The fresh-eyes test

A new Claude agent that had not seen the work got the address of the repository and one task: follow the README from a clean clone and try to break the
main claim. **The main claim held.**

What it did with its own code (its code is not in the repository, and Claude did not compute these numbers again):
- Its own fit of all 159 raw spectra: B 10.3 % (3 to 19), width 0.122. Its own version of D: 86.9 % (64 to 99), width 0.62, score minus B
  -1.67 (-3.18 to -0.14). D on top of its own fit: 85.5 % (61 to 97).
- 21 other fits (window, baseline, line shape, OFF only, DIFF only): B between 2 and 48 %, D between 83 and 98 %.
- With the export of the paper for E1, E3 and E4, B falls from 9.4 to 7.5 % (in these three).
- It looked for a leak of the truth and found none. The commit times agree: the plan is older than every result on real spectra.
- With 1 of 40 other random seeds of the bootstrap, the range of D minus B contains zero. D is better than B in 10 of 11 experiments.
- It did not run `make_all.sh full` and `make_all.sh checks`, and it did not check NUTS itself.

What it found, and what happened then. Claude checked every point first; all were right.
1. The README did not show some of the planned results: the main set alone, the samples without GABA, the same weight for every experiment. Now it does.
2. The README said that all bottles of E5 have the same content. Wrong: the glutamine goes from 0 to 7.1 mM. Estimate / truth is 0.95 in the bottle without
   glutamine and 1.77 in the one with the most (8 bottles, r = 0.73, p = 0.04; by ranks 0.45, p = 0.26). The gain of 1.31 depends on the fit: 1.31 (knots 0.24 ppm),
   1.00 (no small shifts), 0.89 (knots 0.8 ppm). E5 gives 9 of the 16 hits of B and 12 of the 22 misses of D.
3. "About five times as wide" holds for all 11 experiments. In the main set it is 3.5 times, without E5 3.3 times.
4. **A yardstick was missing.** An interval that never looks at the spectrum (the middle 90 % of the true ratios in the other experiments) contains the truth
   in 88 % (80 to 97), width 0.85, score 1.05. Score minus this one: B +1.57 (+0.64 to +2.65), D -0.12 (-0.72 to +0.79), E -0.17 (-0.77 to +0.70),
   F +0.05 (-0.42 to +0.49), G -0.12 (-0.49 to +0.13). So with all 11 experiments no repair is certainly better than not looking at all. In the main set D is
   better: -0.61 (-1.24 to -0.23), and without E5 too: -0.55 (-0.92 to -0.31). New script: `rivals.py`.
5. A rival for the wide intervals was missing: B divided by the typical gain of the other experiments, with no extra width. It contains the truth in 53 %
   (26 to 75). So a correction alone is not enough. Also in `rivals.py`.
   Do the two rivals peek? No: nonsense in the place of the truth of the tested experiment changes nothing in its intervals (one-time test).
6. The analysis without E5 had no script. Now it is in `repair.py` and `score_all.py`, marked as added after the result: B 5.4 % (1 to 11), D 89.1 % (77 to 97), score
   minus B -2.36 (-3.70 to -1.30).
7. The spectra come from two versions of the sequence, WIP (E1 to E5) and CMRR (E7 to E16), with TR 2 or 3 s. The README did not say it. Median gain
   (estimate / truth, median in each experiment, geometric mean over experiments): WIP is 1.51 times CMRR (p = 0.015 when the names are shuffled in all 330 ways),
   without E5 1.27 times (p = 0.07). No method uses it.
8. The README did not say that we use another export than the paper for E1 to E4, and that the check of the gains uses the paper's.
9. The 95 % ranges are a bit too narrow. Its simulation: 88 to 90 % instead of 95 %. Our own test: 91 %. The README now says so.
10. The sentence in this log about E10 and E11 was too strong. Corrected above ("Is this too good?", point 2).
11. `explore_errors.py` tested wrong labels, although the plan had this number already. Taken out. In its place: if the line of each experiment is taken away (with the help of
    the truth), the same error bars of B contain the truth in 84 %.
12. STATUS.md was out of date, and Debian and Ubuntu need the package python3.12-venv. Both are done. There is no licence file: that is a decision of the student.

After these fixes (pull request 8), again from a clean clone from GitHub:
- `bash make_all.sh`: 1 min 46 s, all tables and figures have the same bytes.
- The stress set fitted again, only to test the code: 40 minutes, its tables and its figure have the same bytes. So every table of fits
  (least squares, NUTS, stress set) has been computed twice, with the same result.
- The five exercises: a right answer passes, a wrong one does not.

## 2026-12-28, session 1, third part

- Decision (student): Claude solves the five exercises directly and explains them. Before that the student had started exercise 1, without an attempt so far.
- New: `exercises/solutions.py`, `solutions.md` (Chinese), `fig_solutions.py` and `solutions.png`. All of this is Claude's work. The empty exercises stay.
- `python exercises/solutions.py`: the solutions pass all five tests.
- The formula of exercise 2 tested in a second way: the mean of the second derivatives of -ln L over 100 noisy signals agrees with F within 1.1 %.
- 1000 noisy signals, really fitted: 88 % lie inside the 90 % ellipse of the Fisher matrix. By chance: in 20,000 other fits it is 90.0 +- 0.2 % (one-time test).
- Exercise 3, the question at the end: with honest 90 % bars the counted coverage of 143 independent spectra is 90 +- 2.5 %, of 11 experiments with 13 spectra and a shared
  error 90 +- 5.2 % (20,000 trials).
- Exercise 5, on our data: at 90 % the stretch of method F is 14.0 for ten of the eleven tested experiments. It comes from one spectrum of E7, and only one score is
  larger. When E7 itself is tested it is 11.8, from E16. The usual interval has 1.645.
- The student asked to hear exercise 2 again. New: `exercises/fisher_by_hand.py` with a picture: three points and two unknowns, all by hand. The error bar of the height is 0.100
  if the background is known and 0.367 if not; the spread of 100,000 fits is 0.100 and 0.368. `solutions.md` now also says why the error bar is 1 / sqrt(F) and where the sqrt(2) comes from.
- What makes the error bar of GABA large (one-time test with covariance(), all 145 spectra with GABA): it is 1.74 times (median, middle 80 %: 1.30 to 2.09) what it would be if the
  other 21 numbers were known. Most of this is GABA's own width: if only this width is known, 1.18 times. With only the heights of GABA and creatine unknown it is 1.03 times. So the
  first version of `solutions.md`, which gave creatine as the example, was corrected.
- The student asked to hear exercise 4 as well. New: `exercises/gain_by_hand.py` with a picture: the width of the interval of R by hand (0.082, 0.203, 0.185 for: gain known, gain
  uncertain, gain uncertain without noise) and from a million draws (0.082, 0.204, 0.187).
- Method D without the noise of the tested spectrum (one-time test, 145 spectra with GABA, the 11 learned gains computed again and the same as in `results/repaired.csv`): the median
  width of the 90 % interval is 0.52 as it is, 0.46 with half of the noise, 0.44 without noise, and 0.18 with the noise but with the gain known exactly (set to its median).
  Relative errors: the noise (error bar of rho, divided by learned gain times true R) is 15 % (median, middle 80 %: 7 to 44 %), the spread of ln(gain) is 0.22 to 0.38, depending on
  the experiment that is left out. In 32 of the 145 spectra the noise is the larger one.

## 2027-01-02, session 1, fourth part

- The student asked to hear exercise 5 again. New: `exercises/how_many_by_hand.py` with a picture. The new experiment is worse than all of 9 others in 10.0 % of the cases by hand and
  10.0 % counted (200,000 trials), worse than all but one of 19 others in 10.0 % and 9.9 %. So for 90 % we need 9 other experiments, 19 if the worst one may be ignored, 29 for the two
  worst. `threshold()` with made-up scores of crazy experiments changes at exactly these numbers (one-time test).
- Spectra instead of experiments as units (one-time test): in the simulated worlds of `conformal.py` the stretched 90 % interval contains the truth in 87.6 +- 0.4 % instead of
  97.0 +- 0.2 % (3000 worlds). On our data it is 88 % instead of 96 %.
- All 6 spectra that F misses at 90 % are in E7 (6 of 15). In the other ten experiments F misses none of 130. E7 has the two largest scores (both 14.0). When it is tested, the others give
  a stretch of only 11.8. When another experiment is tested, one spectrum of E7 weighs 1/11/15 = 0.006 and the weights reach 10/11 = 0.909: one spectrum can be dropped, not two.
