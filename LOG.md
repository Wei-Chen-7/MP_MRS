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
