# Literature: who has tested the error bars of MRS?

Searched on 2026-12-26 (session 1). Line 18 came later on the same day: the page blocks our
machine, the student fetched the file.

**Question.** Has anyone counted how often the error bar of an MRS fit contains the true
content, on real spectra of phantoms with known content?

**Answer.** We found no such paper. But three papers counted it on *simulated* spectra
(lines 1 to 3), also for common fit programs such as LCModel and FSL-MRS.

## One line per paper

The words in the columns *Simulated*, *People* and *Phantoms*:

- **counted**: the paper gives the share of error bars that contain the truth
- **compared**: the paper puts the error bar beside the true error, or beside the spread of
  repeated measurements, but gives no share
- **no test**: the paper compares only the estimates with the truth
- `-`: not part of the paper, or not about error bars

*Read*: `full` = full text opened and searched, `abstract` = only the abstract.
The outcomes of lines 1 to 3 are left out on purpose, because the student makes a
prediction first (stage 2). The table names the place where they are.

| # | Paper | What they did | What they left open | Simulated | People | Phantoms | Read |
|---|---|---|---|---|---|---|---|
| 1 | [Marjańska et al. 2022](https://doi.org/10.1002/mrm.28942) | Fitting challenge: 28 simulated spectra, 26 submissions with common fit programs. Counted how often the truth lies outside estimate ± 2 error bars (Table 3). | Real spectra. Ratios: most submissions gave no error bar for them. | counted | - | - | full |
| 2 | [Clarke et al. 2021](https://doi.org/10.1002/mrm.28630) | FSL-MRS. Counted the true values between the 5th and 95th percentile of the posterior: one number for 21 spectra of the same challenge (Section 3.2.1). One real phantom without GABA: error bars drawn beside the truth (Fig. 5). | A count on real spectra, more than one phantom, GABA. | counted | - | compared | full |
| 3 | [Merkofer et al. 2026](https://arxiv.org/abs/2505.03590) | Posteriors from a neural network (normalizing flow). Coverage curves for 20 metabolites on 1000 simulated 7 T spectra, also for LCModel (version 2, Fig. 3). | Real spectra with known content. | counted | - | - | full |
| 4 | [Landheer & Juchem 2021](https://doi.org/10.1002/nbm.4521) | Cramer-Rao bound against the standard deviation over simulated 3 T spectra, with a right and with a wrong macromolecule signal in the model. | A standard deviation shows spread, not bias. Real spectra. | compared | - | - | abstract |
| 5 | [Zöllner et al. 2024](https://doi.org/10.1002/mrm.30110) | 2500 simulated spectra per condition for two molecules, one of them GABA: bias, standard deviation and Cramer-Rao bound of two ways to fit. | Real spectra. | compared | - | - | abstract |
| 6 | [Elster et al. 2005](https://doi.org/10.1002/mrm.20500) | Bayesian error bar that includes an unknown baseline, on simulated and measured spectra, against the Cramer-Rao bound. | The abstract names no test on spectra with known content other than simulated ones. | compared | - | - | abstract |
| 7 | [Lee & Kim 2022](https://doi.org/10.1002/mrm.29214) | Neural network with Monte Carlo dropout: correlation between its uncertainty and the true error on simulated spectra. | A correlation does not say whether the bar has the right length. Real spectra with known content. | compared | - | - | abstract |
| 8 | [Rizzo et al. 2022](https://doi.org/10.58530/2022/2617) | Uncertainty and bias of a neural network on simulated spectra with known content (ISMRM abstract). | Real spectra. | compared | - | - | abstract |
| 9 | [Yang et al. 2026](https://doi.org/10.1002/mrm.70613) | Small wrong frequencies in the model: error and Cramer-Rao bound in simulated spectra, then in 31 brain spectra. | Phantoms. | compared | - | - | abstract |
| 10 | [Riemann et al. 2022](https://doi.org/10.1002/mrm.29034) | Repeated 7 T scans of people: how much of the variance does the Cramer-Rao bound explain? | The truth is unknown, so a bias stays hidden. | - | compared | - | abstract |
| 11 | [Lyu et al. 2026](https://doi.org/10.64898/2026.11.05.764591) | Error bars for the SPICE reconstruction against repeated 7 T brain scans. | The truth is unknown, so a bias stays hidden. | - | compared | - | abstract |
| 12 | [Emeliyanova et al. 2026](https://doi.org/10.1002/nbm.70230) | One phantom with known content at 3 T, plus simulated and brain spectra: bias and Cramer-Rao bound side by side for nine basis sets. | The two are not put together as an interval. One phantom, no result for GABA. | compared | - | compared | full |
| 13 | [Henry et al. 2011](https://doi.org/10.1016/j.jmr.2010.11.003) | Five phantoms with known GABA, Glu and Gln at 4 T: correlation of measured and true content. | Their error bars are the spread of repeated scans, not the error bar of a fit. | - | - | no test | full |
| 14 | [Sanaei Nezhad et al. 2018](https://doi.org/10.1002/nbm.3847) | Phantoms with known GABA, Glu, Gln and NAA at 3 T: correlation of measured and true content. | The Cramer-Rao bound is only used to sort out bad brain spectra. | - | - | no test | full |
| 15 | [Jenkins et al. 2021](https://arxiv.org/abs/1909.02163) | Our phantoms E1 to E4: GABA/NAA from common programs (TARQUIN, LCModel, jMRUI, Gannet) against the truth. | They write: "The fit error is one aspect that was not approached in this study." | - | - | no test | full |
| 16 | [Ma et al. 2026](https://arxiv.org/abs/2602.20289) | The paper of our data: error of seven neural networks and LCModel on 144 phantom spectra. | No error bars of single estimates. The errors of the labels are not included (Section 3.6). | - | - | no test | full |
| 17 | [Xu et al. 2026](https://arxiv.org/abs/2612.17875) | The same 144 spectra: neural networks trained on more realistic simulated spectra. Slope and error of GABA. | No error bars of single estimates. | - | - | no test | full |
| 18 | [Chandler 2019](https://orca.cardiff.ac.uk/id/eprint/131875/) | PhD thesis with the work of line 15, our phantoms E1 to E4: GABA/NAA from TARQUIN, LCModel, jMRUI, LWFIT and Gannet against the truth (slope, intercept with 95 % interval, R², Chapter 3). | The error bar of a fit is not tested. | - | - | no test | full |

Lines 13 to 18 are the phantom studies closest to ours. There are more phantom studies
without a test of the error bars, for example for other molecules.

## Background

- [Kreis 2016](https://doi.org/10.1002/mrm.25568): the Cramer-Rao bound is a lower limit of
  the error. Throwing away spectra with a large relative bound causes bias.
- [Instrella & Juchem 2024](https://doi.org/10.1002/mrm.29903): adds the errors of the
  relaxation times and other corrections to the Cramer-Rao bound. A calculation, not a test
  against known content.

## Neighbours outside our field

- [Wilson et al. 2014](https://arxiv.org/abs/1402.3580): laboratory NMR, the closest work
  outside our field. Coverage of 68 % and 95 % intervals on simulated signals (Table 2). For
  real weighed mixtures the error bars are only drawn beside the truth (Figs 11 and 12).
- [Toner et al. 2026](https://doi.org/10.1002/mrm.70459): T1 and T2 maps. Coverage in
  simulations; phantoms only against a reference scan.
- [Meneses et al. 2026](https://doi.org/10.1016/j.media.2025.103811): fat fraction of the
  liver. Uncertainty against the observed error, with one fat-water phantom.
- [Group-conformal calibration of near-infrared spectra](https://doi.org/10.1016/j.talanta.2026.130941)
  (Talanta, volume 314): the same kind of repair that we plan for stage 4, for another kind
  of spectra. **Careful:** its abstract gives away the answer to the [ME] question of stage 4.
  Do that calculation first.

## Not read, because the page was blocked

- Rizzo et al. 2022, conference paper behind line 8:
  <https://link.springer.com/chapter/10.1007/978-3-031-16452-1_68>
- Full text of line 4: <https://onlinelibrary.wiley.com/doi/10.1002/nbm.4521>
- Jiru et al. 2006, error bars of LCModel, tested on simulated spectra according to a search
  engine: <https://doi.org/10.1007/s10334-005-0018-7>
- Zatezalo et al., ISMRM 2026, uncertainty of neural networks (public from May 2028):
  <https://echo.ismrm.org/abstracts/view/8445f14d-7cea-4de2-b5f2-9642012adbc2>

## How we searched

- Where: PubMed, PubMed Central and Europe PMC (full texts), OpenAlex, arXiv and bioRxiv
  (through alphaXiv), ISMRM abstracts from 2022 to 2025 (through OpenAlex and Crossref), and
  a web search.
- Two of the searches in PubMed Central, word for word:
  - `("MR spectroscopy" OR "magnetic resonance spectroscopy") AND phantom AND metabolite AND
    ("coverage probability" OR "empirical coverage" OR "nominal coverage" OR "interval coverage")`:
    1 hit, on another topic (<https://doi.org/10.1002/nbm.3754>).
  - `("magnetic resonance spectroscopy"[Body - All Words] OR "MR spectroscopy"[Body - All Words])
    AND ("fitting uncertainty" OR "fitting uncertainties") AND phantom AND ("true concentration"
    OR "true concentrations" OR "ground truth" OR "known concentrations")`: 4 hits, namely
    lines 1, 2 and 12 and one paper on another topic.
- Papers that cite line 1 (64), line 2 (134) and Kreis 2016 (287): titles and abstracts
  searched for words such as phantom, uncertainty, coverage and confidence interval.
- Limits: we cannot search full texts behind a paywall. ISMRM abstracts before 2022 only
  came in through the web search. "We found none" does not mean "there is none".
