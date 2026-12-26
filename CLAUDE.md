# Are GABA error bars honest? A test on real MRS spectra with known answers

## Goal
Software for magnetic resonance spectroscopy reports GABA/NAA with an error bar. How
often does the 90 % interval contain the truth? We test this on real scanner spectra of
phantoms with known concentrations. Then we test which repair works, and how much wider
it makes the intervals.
The least we need by Apr 30 is one figure: coverage and width of the intervals, before
and after the repair. Every claim is about these phantoms and these models, not about
patients. I have 6 to 8 hours a week.

## How we work
- Talk to me in simple Chinese and short sentences, as if we sat at one table. Write
  formulas in LaTeX. Code, comments, figures and the README are in English.
- I am in my second year of physics and maths. In the end I must be able to explain
  every line of the code to a professor. Before you use a new idea, show it to me on one
  small example.
- [ME] marks work that I do first. Review my attempt, and give a hint before you give a
  solution. Never fill it in silently.
- Before a run that can teach me something, ask for my prediction and note it in LOG.md.
  ANSWERS.md is there for your checks. Open it after my prediction, never quote it
  before.
- We do one stage at a time. A stage ends like this: run its check, show me the numbers
  and one figure, ask me 3 short questions (if I can't answer, teach me and ask again in
  another way), update STATUS.md and LOG.md, commit, push, open a pull request into
  main, ask me to merge it, stop.
- Every later session starts from main. Read STATUS.md and the end of LOG.md first, then
  tell me in 3 lines where we are.
- A run longer than 10 minutes goes to the background and saves its results as it goes.
  Push small result tables. Never commit raw data, environments or files over 5 MB.

## Honest results
- If a check fails, say so and look for the cause. Never loosen a check, drop a point or
  put simulated data in the place of real data to make it pass.
- If a result looks too good, name 3 ways it could be wrong and test them.
- Never write a published number from memory. Open the source and note its DOI and
  table. If a page or a file is blocked, stop and give me the exact link; I'll fetch it.
- Change one thing at a time. Fix the random seeds and pin the versions. Every figure
  comes from one script that runs from a fresh clone.
- A result that goes against us counts too. Claim only what we tested.
- LOG.md holds facts. The interpretation and the final text are mine. Write nothing for
  my applications or my personal statement: AAPM's summer programs forbid AI text there.
- The last step is the fresh-eyes test: a new session that has not seen the work follows
  the README from a clean clone and tries to break the main claim. We fix what it finds.

## The model
s(t) = sum_m c_m g_m b_m(t) exp(-t/T2*_m) exp(i(2 pi df t + phi)) + B(t) + noise,
m = NAA, Cr, GABA, Glu, Gln. c_m is the concentration, b_m the simulated signal of 1 mM,
g_m how much the real signal per mM differs from the simulated one (relaxation at TR 2 s
and TE 68 ms, imperfect pulses), B a smooth background. One spectrum only gives the
product c_m g_m, never c_m alone. This is the heart of the project.
The number we want is R = c_GABA / c_NAA. Coverage is the share of spectra whose 90 %
interval contains the true R.

## Data (another Claude session tested all of this for me on 26 Dec 2026)
- https://qyber.black/mrs/data-megapress-spectra, with the paper Ma et al. 2026,
  https://arxiv.org/abs/2602.20289 (v2). Licence AGPL-3.0. Never commit the data. Commit
  a script that downloads them.
- About 32,000 files; we need 476 (45 MB, under a minute with 8 downloads at a time).
  List: git clone --depth 1 --filter=blob:none --no-checkout URL (with
  GIT_LFS_SKIP_SMUDGE=1), then git ls-tree -r HEAD --name-only. Never add -l: it
  fetches every file. One file: URL/-/raw/main/<path>.
- <series>/info.json gives the true concentrations in mM for every sample (missing means
  0) and names the export to use (`dicom_folder`). The spectra are
  <series>/<that export>/<sample>/MP_EDIT_OFF.* and MP_EDIT_ON.*.
- For E1 to E4 the paper used another export, MEGA_RAW_Combi_WS_ON. We need both: the
  one from info.json for our analysis, the paper's one for the check in stage 2.
- Three file formats. mrs_read.py reads all of them (tested on one file from each of the
  22 series). spec2nii crashes on these files.
- Basis (the b_m): https://qyber.black/mrs/data-mrsnet-basis, folder
  fid-a-2d/basis_files, files
  FIDA2D_<NAA|Cr|GABA|Glu|Gln>_MEGAPRESS_EDIT<OFF|ON>_1.00_2000_4096_123.23.mat
  (fields fid, t, nu; 4096 points, 0.5 ms apart, centre at 3.0 ppm). Don't take the
  folder fid-a: with its simpler pulses the GABA gain came out 0.2 lower in the test.
- One common axis: multiply the data by exp(2 pi i (4.8 - 3.0) f0 t), f0 in MHz. After
  that NAA lies near 1.9 to 2.05 ppm, so each sample needs a small shift of its own.
  Bring the basis to the time step of the data with a cubic spline; linear
  interpolation costs about 1 % of NAA.
- A joint fit of OFF and ON between 1.8 and 4.2 ppm takes about 1 s per spectrum.

## Which spectra (22 series from 16 experiments)
- Main set, used in the paper: E1, E3, E4a-d, E7, E8, E9a-b, E11, E14. 118 spectra from
  8 experiments.
- Extra set, same five metabolites, not used in the paper: E5a-b, E10, E16. 42 spectra
  from 3 experiments. Read the README and the comments before we use them. E16/RUN00
  has no NAA, so it has no ratio: leave it out.
- Stress set: E2 (wrong pH on purpose) and E6 (bad water suppression). 26 spectra. We
  open them once, at the very end.
- Not used: E12, E13, E15 (other metabolites in the mix).
- The unit is the experiment, not the spectrum. In the solution series one bottle is
  spiked step by step; E4a-d, E5a-b and E9a-b are repeated scans of the same samples.

## Traps
- DIFF is ON minus OFF. It is not extra data. Fit OFF and ON together.
- Samples without GABA (11 in the main set): if the model only allows positive values, a
  two-sided interval can never contain 0. Report them on their own, as upper limits.
- E14 and E15: keep all 4128 points. The signal peaks at point 34 because two lines beat
  against each other, not because the echo starts there.
- The labels have errors too. Find what the paper says about them and use it.
- Test every fitting tool on a simulated spectrum with known content first. FSL-MRS
  missed creatine by up to 22 % in the test, depending on window and baseline. Its
  licence is for non-commercial use only.

## Rules for the statistics
- Before we compute any coverage on real data we write PREREG.md: series, export, ppm
  window, baseline, how the noise is estimated, levels (50, 80, 90 %), what happens with
  samples without GABA. If we change something later, we list it as a change.
- Show coverage AND width, always, and the interval score. A very wide bar is honest and
  useless.
- Error of the coverage: bootstrap whole experiments, not spectra. With 11 experiments
  expect roughly +-10 points. (Testing calibration with few cases:
  https://arxiv.org/abs/2610.04790.)
- Everything that uses the truth (gains, priors for g, calibration scores) is learned on
  the OTHER experiments only, never on the one we test.

## Stages
Stage 0, first session (about Feb 10): tools and literature. A setup.sh builds the
  environment in each session: Python 3.12 with numpy, scipy, pydicom, nibabel,
  matplotlib, numpyro. Then search again: has anyone measured the coverage of MRS error
  bars on real phantoms with known truth? A search in December 2026 found nobody. The
  closest papers:
  https://doi.org/10.1002/nbm.4521 (error bars against simulated truth),
  https://arxiv.org/abs/2505.03590 (posteriors on simulated spectra),
  https://doi.org/10.64898/2026.11.05.764591 (error bars against repeated scans, which
  show noise but not bias),
  https://arxiv.org/abs/1909.02163 (earlier phantoms of the group that made our data).
  If someone did it, stop and tell me.
  Check: LITERATURE.md, one line per paper: what they did, what they left open.

Stage 1, Feb 10 to 21: download, read, look at one spectrum. [ME] I write the function
  for s(t). Checks: the reader works on all 22 series; the fit of a simulated spectrum
  gives back what I put in; for one E3 sample with GABA, a figure of data, fit and
  difference, OFF and ON. If there is time: I compare the GABA signal of the basis with
  my own J-coupling simulation.

Stage 2, Feb 22 to Mar 5: least squares with the usual error bar (Cramer-Rao bound) for
  all spectra. [ME] I derive the Fisher matrix and write the coverage function.
  Checks, in this order: (a) 200 simulated spectra: the 90 % interval contains the truth
  in 86 to 94 % of them; (b) for E3 and E14 we get the gains of the paper (its Table 30,
  OFF spectra) within 0.10, with the paper's own recipe: magnitude of OFF, 1.0 to 4.2
  ppm, true mixture fixed, one gain per metabolite and series, NAA = 1; (c) PREREG.md is
  merged; only then (d) the first coverage figure on real data, with two estimates of
  the noise: from an empty part of the spectrum, and from the residual of the fit.
  Mar 5 is the checkpoint. If we can't read or fit the data by then, stop: I switch to
  my backup project.

Stage 3, Mar 15 to Apr 4: does a better method help? First NUTS (NumPyro) with the same
  model. I predict whether the coverage changes. Then with uncertain gains: g gets a
  prior learned from the other experiments. [ME] I show on paper that g_GABA/g_NAA only
  multiplies R, so the prior can be applied after the fit; we test this on 10 spectra
  against a full run. Check: on simulated spectra NUTS has R-hat below 1.01 and the
  right coverage. Result: the before/after figure. This is the minimum we need.

Stage 4, Apr 5 to 18: leave one experiment out. Calibrate the intervals on the other
  experiments with a conformal method for groups (https://arxiv.org/abs/2306.06342), so
  every experiment has the same weight. [ME] I work out how many experiments we need for
  a finite 90 % interval. Check the code on simulated groups first. At the end, once:
  the stress set.

Stage 5, Apr 19 to 30: I write two pages. You check every number against the result
  files. Then the fresh-eyes test, and the repository goes public. Before that, ask me
  which working files (CLAUDE.md, ANSWERS.md, LOG.md) stay in it.
  Only if we are ahead: neural posterior estimation with sbi, trained on simulations,
  and https://arxiv.org/abs/2405.08719 for its calibration.

## Done means
- One script makes each figure from a fresh clone, download included.
- The main figure shows coverage and width, before and after, with error bars from whole
  experiments.
- The README says what Claude wrote, what I wrote, and what changed after PREREG.md.
- I can derive the Fisher matrix and explain every choice without notes.
