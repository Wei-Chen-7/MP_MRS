# Answers for Claude. The student predicts first.
From test runs of another Claude session on 26 Dec 2026, unless a source is given. The
real-data numbers are quick tests, not results: get them again with our own code.

Stage 1
- E3 line distances: Cr(CH3) to NAA 125.1 Hz in the data, 125.6 Hz in the basis; Cr(CH2)
  to NAA 235.4 and 234.8 Hz. They differ in opposite directions, so no shift removes the
  small differences next to the big lines. The basis is a little wrong. That is normal.
- Joint fit of OFF and ON, 1.8 to 4.2 ppm: chi^2/dof is about 6 for E3 and E14, not 1.

Stage 2
- Gains relative to NAA (Cr / GABA / Glu), OFF spectra:
    E3   paper 1.12 / 0.84 / 1.09   test 1.19 / 0.76 / 1.07  (MEGA_RAW_Combi_WS_ON)
    E14  paper 0.94 / 0.70 / 0.85   test 1.03 / 0.60 / 0.91  (the only export)
  With the export of info.json (MEGA_Combi_WS_ON) E3 gives 1.24 / 0.66 / 0.91.
- GABA gains in the paper: E1 1.05, E2 0.09, E3 0.84, E4a-d 0.99 to 1.03, E6 0.32,
  E7 0.53, E8 0.83, E9a 0.83, E9b 0.86, E11 0.85, E14 0.70. So the same concentration
  gives a very different signal from one experiment to the next.
- E3, export of info.json: fitted R is about 0.71 x true R + 0.02, the error bar about
  0.013. For the sample with the most GABA the fit misses the truth by some 20 error
  bars. Expect a coverage far below 50 % for nominal 90 %.
- The residual-based noise makes the bars about 2.5 times wider. Still far too narrow.

Stage 3
- Expected, not tested on real data: NUTS with the same model gives almost the same
  narrow bars. A better sampler does not repair a wrong model.
- Speed: 2048 points, 4 chains of 700 steps, about 9 s per spectrum on 4 cores.
- Toy test with simulated spectra: right model 90 % coverage; gains off by 10 % gives
  65 %, off by 20 % gives 47 %; an unmodelled background of 3 % of the highest line
  gives 42 %. The residuals looked normal in most of these cases.
- Rough estimate from the spread of the paper's GABA gains (without E2 and E6): in a new
  experiment an honest 90 % bar for GABA is about +-35 to 40 %.

Stage 4
- Conformal with groups: each of the K other experiments weighs 1/(K+1), the unknown new
  one also 1/(K+1). A finite 90 % interval needs K/(K+1) >= 0.90, so K >= 9. The main
  set alone (8 experiments, K = 7) only reaches 87.5 %. With the extra set we have 11
  experiments, K = 10. Even then the 90 % limit is close to the worst error seen in any
  experiment, so show 80 % next to it.
