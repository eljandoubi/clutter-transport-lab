# clutter-transport-lab

A numerical study of a detector whose threshold comes from a learned transport map. A small network is trained by flow matching on clutter vectors alone, with no target and no covariance. Its inverse flow sends an observation to a reference space where the squared norm of a clutter vector has a known gamma law, and the detection threshold is the gamma quantile of the nominal false-alarm rate.

The study measures how far the false-alarm rate of that detector is from its nominal value, and how the gap moves with the number of training vectors, the number of training steps, the tail level and the clutter model. Every false-alarm rate is a count on a fixed held-out stream, with a Clopper-Pearson interval. It is set against the exact law of the clutter model and against sample-covariance plug-in detectors built from the same training vectors.

## Findings

Numbers are the learned detector's measured false-alarm rate divided by the nominal rate on a fixed held-out clutter stream, unless stated. The tables below carry the counts, the seed ranges and the intervals.

- Training size. In Gaussian clutter the ratio at 1e-3 is 717, 4.64 and 1.16 for 1,000, 10,000 and 100,000 training vectors after 32,000 steps (E1). At 100,000 vectors it is 0.98, 1.03, 1.16 and 1.41 at 1e-1, 1e-2, 1e-3 and 1e-4, against 1.00, 1.00, 0.98 and 0.88 for the sample-covariance plug-in.
- Tail depth and clutter model. At 100,000 vectors the ratio at 1e-4 is 1.41 in Gaussian clutter, 0.66 in K clutter of shape 2 and 2.60 at shape 0.5, against 0.88, 1.04 and 0.97 for the plug-in that knows the family (the exact detector measures 0.88, 1.08 and 0.96). Shape 0.5 is the farthest from nominal at 1e-2, 1e-3 and 1e-4. At 1,000 and 10,000 vectors the error grows with the depth of the tail in every model, and in E1 no learned cell has more than 2 of 5 seeds whose interval contains the nominal rate.
- Against plug-ins. In K clutter of shape 2 the Gaussian plug-in measures 60.3 and 363 times nominal at 1e-3 and 1e-4, and the learned detector 0.97 and 0.66 without knowing the family. A plug-in that knows the family stays between 0.97 and 1.04 times nominal at 100,000 vectors.
- Training budget (E2). The checkpoint of lowest validation loss measures 2.04, 3.55 and 7.33 times nominal at 1e-3 for 10,000 vectors (Gaussian, shape 2, shape 0.5), against 1.00, 0.99 and 0.98 for the plug-in that knows the family. The loss ranks flows and checkpoints, with a Spearman correlation of 0.91 to 0.97 with the error over all sizes and 0.64 to 0.99 inside one size, but its minimum is not always the calibration minimum.
- Power (E3). The learned energy does not rank targets like the exact energy, and the difference depends on the target direction. In Gaussian clutter with 100,000 vectors it detects 0.678 at 12 dB and a nominal rate of 1e-3 for a target on the clutter ridge and 0.763 at Doppler 1, against 0.739 for the exact energy at every Doppler (0.735 to 0.740 over the six): a gap of -0.060 at the ridge and +0.024 at Doppler 1. In K clutter of shape 2 the gap at 16 dB runs from -0.247 to +0.247 over six Dopplers.
- Shifts (E4). In shape 2 scenes with the covariance shifted to 0.7 the AUROC is 0.985 for the learned statistic, 0.943 for the compound plug-in, 0.942 for the exact energy and 0.429 for the Gaussian plug-in. In shape 0.5 scenes the learned statistic is above the exact energy for the covariance shifts (0.863 against 0.720 at 0.7) and below it when the texture changes to shape 2 (0.893 against 1.000, with 0.882 to 0.915 over the five seeds). For targets on the clutter ridge in shape 0.5 clutter the learned energy has an AUROC of 0.565 at 16 dB, against 0.794 for the exact energy.
- Density (E5). The divergence from the exact law at 100,000 vectors and 32,000 steps, with 16 RK4 steps, is 0.014 nats in Gaussian clutter and 0.051 nats in K clutter of shape 2. With 8 steps the same flows read 0.0004 and 0.0034 nats lower.
- Coupling and width (E6). At 10,000 vectors and 8,000 steps no variant is a clear improvement on the baseline at 1e-3 or 1e-4. The optimal-transport coupling measures 5.68 times nominal at 1e-3 in Gaussian clutter, against 1.90 for independent coupling at the same batch, and the wider network 4.46 against 2.20 in K clutter of shape 2.
- Larger training set. With 1,000,000 vectors the ratios at 1e-3 and 1e-4 are 1.06 and 1.13 in Gaussian clutter, against 1.16 and 1.41 at 100,000. At shape 2 they are 0.90 and 0.55, against 0.97 and 0.66, so that tail moves away from nominal. The plug-in that knows the family measures 0.98 and 0.88 in Gaussian clutter and 1.03 and 1.09 at shape 2 with 1,000,000 vectors.
- Sixteen cells. At 100,000 vectors the learned ratios at 1e-3 and 1e-4 are 1.08 and 1.27 in Gaussian clutter, against 1.16 and 1.41 at eight cells, and 1.75 and 1.69 in K clutter of shape 2, against 0.97 and 0.66. At sixteen cells the plug-in that knows the family measures 1.04 and 1.13 in Gaussian clutter and 1.00 and 0.97 at shape 2.

## Setup

| Item | Value |
|---|---|
| Observation | complex vector of d = 8 cells, stored as 2d real numbers, unit mean power per cell. A d = 16 side run covers two models. |
| Covariance | Toeplitz, $\Sigma_{ij} = 0.8^{\lvert i-j \rvert}$ |
| Clutter models | `gauss`: circular complex Gaussian. `k2`, `k05`: compound Gaussian $x = \sqrt{\tau}\, g$ with $g \sim \mathcal{CN}(0, \Sigma)$ and $\tau$ gamma distributed with unit mean and shape 2 or 0.5 (K-distributed amplitude). |
| Reference law | standard complex Gaussian, so $\|z\|^2$ has the $\mathrm{Gamma}(d, 1)$ law |
| Velocity field | MLP with 3 hidden layers of 128 units, SiLU, input $[x, t, \sin(2\pi k t), \cos(2\pi k t)]$ for $k = 1, \dots, 8$ |
| Training | flow matching on linear paths, independent coupling, AdamW without weight decay, learning rate 0.002 after 100 warm-up steps, batch 512, EMA of the weights with decay $\min(0.999, (1 + t)/(10 + t))$ at step $t$, which reaches 0.999 near step 9,000; weights saved at 250 to 32,000 steps |
| Training sizes, seeds | 1,000, 10,000 and 100,000 clutter vectors; seeds 0 to 4 (a seed changes the training sample and the initialisation) |
| Solver | fixed-step RK4 from $t = 1$ to $t = 0$: 16 steps in E1, E5 and the side runs, 8 steps in E2, E3, E4 and E6 |
| Hold-out data | fixed clutter-only test, validation and calibration streams per model, never used for training. A stream is a list of chunks of 100,000 vectors, each drawn from its own seed, so the first $n$ vectors of a stream are the same for every $n$. The pilot and E2 read the validation stream: it chose the learning rate, the width and the E2 checkpoints. E3 reads the calibration stream: it sets the E3 thresholds. The test stream only scores: it chose nothing and set no threshold |
| Target (E3, E4) | steering vector $p_k = e^{i \omega k}/\sqrt{d}$ with $\omega$ in radians per cell, a uniform random phase, and an amplitude that sets the output SNR $\lvert a \rvert^2 p^H \Sigma^{-1} p$. The clutter power along the steering vector, $p^H \Sigma p$, is 4.84 at $\omega = 0$ (the clutter ridge), 3.97 at 0.25, 2.25 at 0.5, 0.69 at 1, 0.26 at 2 and 0.16 at $\pi$ for $d = 8$ |

The learning rate and the width came from `scripts/pilot_validation.py`: two models (`gauss`, `k2`), training sizes 10,000 and 100,000, three learning rates and two widths, one flow per setting trained with seed 100 and scored at 2,000 and 8,000 steps on the validation stream. The table gives the mean absolute log10 of the measured over nominal rate at 1e-1, 1e-2 and 1e-3, averaged over the four model and size pairs.

**Pilot at 8000 steps, mean over models and sizes**

| learning rate | width | cells | mean abs log10 ratio |
|---|---|---|---|
| 0.0005 | 128 | 4 | 0.475 |
| 0.0005 | 256 | 4 | 0.281 |
| 0.001 | 128 | 4 | 0.243 |
| 0.001 | 256 | 4 | 0.211 |
| 0.002 | 128 | 4 | 0.174 |
| 0.002 | 256 | 4 | 0.191 |

Learning rate 0.002 with width 128 had the lowest mean error, 0.174 against 0.191 for width 256. E6 compares the two widths again on the test stream.

## Results

Tables are copied from `results/tables/tables.md` (and from the tables of `results/d16` and `results/n1e6` for the side runs) by `scripts/update_readme.py`, and a test checks that they still match; CSV files and figures are in `results/`. A false-alarm cell is the measured rate divided by the nominal rate, written `mean (range over seeds) k/n`, where `k` of the `n` seeds have a 95 percent Clopper-Pearson interval that contains the nominal rate. Intervals over seeds are 95 percent Student-t intervals of the mean of the per-seed values, which assume roughly normal seed-to-seed differences. Every seed is scored on the same test stream, so those intervals leave out the sampling noise of the stream.

Re-runs. The pilot and E2 to E6 ran in full on the final code, E3 ran again with thresholds from a separate calibration stream, and E4 ran again to record the nominal scene distances, with unchanged AUROC values. E1 and the two side runs were scored again on their saved flows: all 45 flows of E1 and the 12 flows of the side runs. Their counts and integration checks are identical to the first scoring, as expected, since their test streams of 2,000,000 vectors are bit-for-bit the same under the final generator (that length is a multiple of the chunk size of 100,000). The generator change did alter the 20,000 and 50,000 vector sets. E5, the held-out losses of the pilot, E2 and E6, and the E3 target vectors were redone.

### E1 calibration at 32,000 steps

Protocol: 45 flows (three models, training sizes 1,000, 10,000 and 100,000, five seeds), the 32,000-step weights, 2,000,000 held-out clutter vectors per model and RK4 with 16 steps. `learned` takes the gamma threshold of the reference space. `plugin_gauss` and `plugin_compound` use the sample covariance of the same training vectors, the second one with a fitted texture shape. `oracle` uses the exact covariance and the exact law of the model, so one row serves every training size. `plugin_exact` is the mean rate of `plugin_gauss` over training draws in Gaussian clutter.

**E1 measured over nominal false-alarm rate: gauss**

| n_train | detector | 1e-1 | 1e-2 | 1e-3 | 1e-4 |
|---|---|---|---|---|---|
| any | oracle | 1.00 (1.00) 5/5 | 1.00 (1.00) 5/5 | 0.98 (0.98) 5/5 | 0.88 (0.88) 5/5 |
| 1000 | learned | 8.46 (8.31 to 8.56) 0/5 | 77.1 (75.4 to 78.4) 0/5 | 717 (699 to 731) 0/5 | 6754 (6575 to 6892) 0/5 |
| 1000 | plugin_gauss | 0.98 (0.86 to 1.05) 0/5 | 0.98 (0.80 to 1.10) 0/5 | 0.97 (0.73 to 1.15) 1/5 | 0.88 (0.57 to 1.12) 2/5 |
| 1000 | plugin_exact | 1.05 | 1.12 | 1.19 | 1.27 |
| 10000 | learned | 1.23 (1.18 to 1.28) 0/5 | 2.09 (1.90 to 2.34) 0/5 | 4.64 (3.94 to 5.66) 0/5 | 12.8 (10.0 to 17.4) 0/5 |
| 10000 | plugin_gauss | 1.00 (0.98 to 1.04) 1/5 | 1.01 (0.97 to 1.07) 1/5 | 1.00 (0.94 to 1.10) 3/5 | 0.88 (0.82 to 0.95) 3/5 |
| 10000 | plugin_exact | 1.01 | 1.01 | 1.02 | 1.02 |
| 100000 | learned | 0.98 (0.96 to 0.99) 0/5 | 1.03 (0.99 to 1.08) 1/5 | 1.16 (1.08 to 1.27) 0/5 | 1.41 (1.21 to 1.73) 0/5 |
| 100000 | plugin_gauss | 1.00 (1.00) 3/5 | 1.00 (0.99 to 1.01) 5/5 | 0.98 (0.97 to 0.98) 5/5 | 0.88 (0.88 to 0.90) 5/5 |
| 100000 | plugin_exact | 1.00 | 1.00 | 1.00 | 1.00 |

**E1 measured over nominal false-alarm rate: k2**

| n_train | detector | 1e-1 | 1e-2 | 1e-3 | 1e-4 |
|---|---|---|---|---|---|
| any | oracle | 1.00 (1.00) 5/5 | 1.00 (1.00) 5/5 | 1.02 (1.02) 5/5 | 1.08 (1.08) 5/5 |
| 1000 | learned | 6.56 (6.43 to 6.66) 0/5 | 55.2 (53.5 to 56.5) 0/5 | 489 (472 to 504) 0/5 | 4471 (4293 to 4616) 0/5 |
| 1000 | plugin_gauss | 2.11 (1.95 to 2.26) 0/5 | 10.8 (9.77 to 11.9) 0/5 | 61.9 (54.7 to 68.9) 0/5 | 375 (326 to 423) 0/5 |
| 1000 | plugin_compound | 1.03 (0.91 to 1.11) 0/5 | 1.11 (0.86 to 1.29) 0/5 | 1.22 (0.83 to 1.51) 1/5 | 1.40 (0.84 to 1.89) 1/5 |
| 10000 | learned | 1.42 (1.39 to 1.47) 0/5 | 3.24 (2.94 to 3.40) 0/5 | 9.84 (7.89 to 10.6) 0/5 | 37.8 (26.0 to 45.0) 0/5 |
| 10000 | plugin_gauss | 2.08 (2.03 to 2.11) 0/5 | 10.6 (10.2 to 10.8) 0/5 | 60.4 (57.9 to 61.8) 0/5 | 363 (346 to 373) 0/5 |
| 10000 | plugin_compound | 0.99 (0.97 to 1.02) 2/5 | 0.98 (0.96 to 1.04) 1/5 | 0.99 (0.95 to 1.07) 3/5 | 1.01 (0.95 to 1.09) 5/5 |
| 100000 | learned | 1.09 (1.08 to 1.10) 0/5 | 1.17 (1.13 to 1.22) 0/5 | 0.97 (0.87 to 1.06) 2/5 | 0.66 (0.55 to 0.78) 0/5 |
| 100000 | plugin_gauss | 2.08 (2.07 to 2.08) 0/5 | 10.6 (10.6) 0/5 | 60.3 (60.0 to 60.5) 0/5 | 363 (361 to 364) 0/5 |
| 100000 | plugin_compound | 0.99 (0.99 to 1.00) 2/5 | 0.99 (0.98 to 1.00) 2/5 | 1.00 (0.97 to 1.02) 5/5 | 1.04 (0.99 to 1.07) 5/5 |

**E1 measured over nominal false-alarm rate: k05**

| n_train | detector | 1e-1 | 1e-2 | 1e-3 | 1e-4 |
|---|---|---|---|---|---|
| any | oracle | 1.00 (1.00) 5/5 | 1.00 (1.00) 5/5 | 0.99 (0.99) 5/5 | 0.96 (0.96) 5/5 |
| 1000 | learned | 5.11 (4.92 to 5.20) 0/5 | 42.2 (40.5 to 43.1) 0/5 | 373 (360 to 383) 0/5 | 3413 (3272 to 3504) 0/5 |
| 1000 | plugin_gauss | 2.22 (2.11 to 2.32) 0/5 | 15.8 (14.8 to 16.7) 0/5 | 121 (112 to 128) 0/5 | 953 (874 to 1022) 0/5 |
| 1000 | plugin_compound | 1.05 (0.96 to 1.13) 0/5 | 1.12 (0.87 to 1.33) 0/5 | 1.20 (0.80 to 1.56) 0/5 | 1.34 (0.74 to 1.90) 1/5 |
| 10000 | learned | 1.49 (1.48 to 1.51) 0/5 | 4.22 (4.11 to 4.34) 0/5 | 16.1 (15.0 to 17.3) 0/5 | 73.3 (64.1 to 83.6) 0/5 |
| 10000 | plugin_gauss | 2.14 (2.12 to 2.16) 0/5 | 15.1 (14.9 to 15.2) 0/5 | 114 (112 to 115) 0/5 | 895 (877 to 905) 0/5 |
| 10000 | plugin_compound | 1.00 (0.98 to 1.01) 0/5 | 0.99 (0.97 to 1.01) 2/5 | 0.98 (0.94 to 1.01) 4/5 | 0.95 (0.91 to 1.00) 5/5 |
| 100000 | learned | 1.09 (1.08 to 1.09) 0/5 | 1.35 (1.33 to 1.39) 0/5 | 1.86 (1.70 to 2.04) 0/5 | 2.60 (2.17 to 3.11) 0/5 |
| 100000 | plugin_gauss | 2.16 (2.15 to 2.17) 0/5 | 15.2 (15.1 to 15.3) 0/5 | 115 (115 to 116) 0/5 | 905 (897 to 913) 0/5 |
| 100000 | plugin_compound | 1.01 (1.00 to 1.01) 2/5 | 1.00 (0.98 to 1.02) 3/5 | 0.99 (0.96 to 1.01) 5/5 | 0.97 (0.94 to 1.00) 5/5 |

**E1 learned minus plug-in, log10 of measured over nominal, paired over seeds (95 percent t interval over seeds)**

| model | baseline | n_train | 1e-1 | 1e-2 | 1e-3 | 1e-4 |
|---|---|---|---|---|---|---|
| gauss | plugin_gauss | 1000 | +0.94 (+0.90 to +0.98) | +1.90 (+1.83 to +1.96) | +2.87 (+2.78 to +2.96) | +3.90 (+3.75 to +4.05) |
| gauss | plugin_gauss | 10000 | +0.09 (+0.07 to +0.11) | +0.31 (+0.26 to +0.37) | +0.66 (+0.56 to +0.76) | +1.15 (+1.00 to +1.29) |
| gauss | plugin_gauss | 100000 | -0.01 (-0.01 to -0.00) | +0.01 (-0.00 to +0.03) | +0.07 (+0.04 to +0.11) | +0.20 (+0.12 to +0.27) |
| k2 | plugin_compound | 1000 | +0.80 (+0.76 to +0.85) | +1.70 (+1.61 to +1.79) | +2.62 (+2.48 to +2.75) | +3.52 (+3.35 to +3.69) |
| k2 | plugin_compound | 10000 | +0.15 (+0.15 to +0.16) | +0.52 (+0.49 to +0.54) | +1.00 (+0.94 to +1.05) | +1.56 (+1.46 to +1.66) |
| k2 | plugin_compound | 100000 | +0.04 (+0.04 to +0.05) | +0.07 (+0.05 to +0.09) | -0.01 (-0.05 to +0.02) | -0.20 (-0.26 to -0.14) |
| k05 | plugin_compound | 1000 | +0.69 (+0.65 to +0.72) | +1.58 (+1.50 to +1.67) | +2.50 (+2.36 to +2.65) | +3.43 (+3.23 to +3.64) |
| k05 | plugin_compound | 10000 | +0.18 (+0.17 to +0.18) | +0.63 (+0.62 to +0.64) | +1.22 (+1.18 to +1.25) | +1.88 (+1.82 to +1.95) |
| k05 | plugin_compound | 100000 | +0.03 (+0.03 to +0.04) | +0.13 (+0.11 to +0.15) | +0.27 (+0.22 to +0.33) | +0.42 (+0.34 to +0.51) |

In Gaussian clutter the plug-in detector follows the oracle row from 10,000 vectors on, as the `plugin_exact` row predicts. At 1,000 vectors the five seeds of `plugin_gauss` give 0.57 to 1.12 at 1e-4, all below the 1.27 of `plugin_exact`, and the oracle row shows that the test stream is 11.5 percent light at that level (177 counts against 200 expected). At 100,000 vectors the learned detector measures 0.98, 1.03, 1.16 and 1.41 times the nominal rate at 1e-1, 1e-2, 1e-3 and 1e-4. On the same test stream its excess over the plug-in is +0.07 in log10 at 1e-3 and +0.20 at 1e-4, so it gives 1.2 and 1.6 times the false alarms of the plug-in. At 10,000 vectors the learned ratios are 1.23, 2.09, 4.64 and 12.8. At 1,000 vectors the 32,000-step flow has overfit its training set, with a held-out loss far above the optimum (E2), and the ratios run from 8.46 to 6754.

In K-distributed clutter of shape 2 the Gaussian plug-in measures 2.08, 10.6, 60.3 and 363 times nominal from 10,000 vectors on, because its threshold assumes the wrong law. The compound plug-in knows the family and measures 0.99, 0.99, 1.00 and 1.04 at 100,000 vectors. The learned detector knows neither the family nor the covariance and measures 1.09, 1.17, 0.97 and 0.66. Its rate is off by a factor of 1.03 at 1e-3 and 1.5 at 1e-4, against 60 and 363 for the Gaussian plug-in, and at 1e-4 it is below nominal, so the learned tail is lighter than the clutter tail.

At shape 0.5 the Gaussian plug-in measures 2.16, 15.2, 115 and 905 at 100,000 vectors, the compound plug-in 1.01, 1.00, 0.99 and 0.97, and the learned detector 1.09, 1.35, 1.86 and 2.60. The excess of the learned detector over the compound plug-in is +0.27 in log10 at 1e-3 and +0.42 at 1e-4, against -0.01 and -0.20 at shape 2. At 10,000 vectors the learned ratios at shape 0.5 are 1.49, 4.22, 16.1 and 73.3.

In every model the learned error shrinks with the training size and, at 1,000 and 10,000 vectors, grows with the depth of the tail. At 100,000 vectors it still grows with the depth in Gaussian clutter and at shape 0.5, while at shape 2 the ratio crosses 1 between 1e-2 and 1e-3, with 1.17, 0.97 and 0.66 at 1e-2, 1e-3 and 1e-4. No learned cell has more than 2 of 5 seeds whose interval contains the nominal rate. At 100,000 vectors the plug-in with the right family has 5 of 5 at 1e-3 and 1e-4 in all three models.

Integration. On the seed-0 flow of each model and size, RK4 with 16 steps matches a 64-step solution to a median relative error of 1e-4 to 2e-4 in the squared norm for 10,000 and 100,000 training vectors. The counts at 1e-3 on 100,000 test vectors differ by at most 6 of about 200 (shape 0.5, 100,000 training vectors: 194 against 200). With 8 steps, as in E2 to E6, the counts at 1e-3 for 100,000 training vectors are 131 against 132 (Gaussian), 93 against 91 (shape 2) and 191 against 200 (shape 0.5). The 1,000-vector flows are rougher, with a largest tail error of 0.1 at 16 steps. The full table is in `results/tables/tables.md`.

![E1 calibration](results/fig_e1_calibration.png)

The figure shows the mean over seeds with the range as a bar. Solid lines are the learned detector at each training size, and the grey dashed and black dotted lines are the two plug-in detectors at the largest size.

### E2 training budget

Protocol: the same 45 flows at eight checkpoints from 250 to 32,000 steps, 200,000 test vectors per checkpoint (a rate of 1e-4 rests on about 20 counts) and RK4 with 8 steps. Validation vectors, 50,000 per model (the first 50,000 of the validation stream), give the held-out flow-matching loss. For each run the table keeps the checkpoint with the lowest validation loss, a rule that uses clutter only and no false-alarm counts, and its last column lists the checkpoint each seed picked. Every checkpoint is tabulated in `results/tables/tables.md`.

**E2 checkpoint of the lowest validation loss**

| model | n_train | 1e-1 | 1e-2 | 1e-3 | 1e-4 | steps picked per seed |
|---|---|---|---|---|---|---|
| gauss | 1000 | 2.09 (1.89 to 2.33) 0/5 | 5.33 (4.39 to 6.61) 0/5 | 15.5 (11.7 to 20.7) 0/5 | 51.5 (34.6 to 73.2) 0/5 | 2000 2000 2000 2000 2000 |
| gauss | 10000 | 1.14 (1.11 to 1.18) 0/5 | 1.43 (1.32 to 1.56) 0/5 | 2.04 (1.77 to 2.48) 0/5 | 3.12 (2.60 to 4.00) 0/5 | 8000 8000 8000 8000 8000 |
| gauss | 100000 | 0.99 (0.98 to 1.01) 4/5 | 1.01 (0.98 to 1.06) 4/5 | 1.16 (1.04 to 1.27) 1/5 | 1.44 (1.20 to 1.65) 2/5 | 32000 32000 32000 32000 32000 |
| k2 | 1000 | 2.75 (2.58 to 2.93) 0/5 | 11.7 (10.6 to 12.7) 0/5 | 54.6 (48.2 to 60.5) 0/5 | 274 (238 to 312) 0/5 | 2000 2000 2000 2000 2000 |
| k2 | 10000 | 1.33 (1.29 to 1.37) 0/5 | 2.21 (2.09 to 2.34) 0/5 | 3.55 (3.08 to 3.87) 0/5 | 5.81 (5.15 to 6.90) 0/5 | 16000 16000 16000 16000 16000 |
| k2 | 100000 | 1.09 (1.09 to 1.10) 0/5 | 1.17 (1.12 to 1.23) 0/5 | 0.96 (0.90 to 1.06) 5/5 | 0.59 (0.30 to 0.75) 3/5 | 32000 32000 32000 32000 32000 |
| k05 | 1000 | 2.85 (2.65 to 3.12) 0/5 | 14.7 (13.5 to 16.6) 0/5 | 82.6 (74.7 to 95.9) 0/5 | 495 (436 to 587) 0/5 | 1000 1000 1000 1000 2000 |
| k05 | 10000 | 1.41 (1.40 to 1.43) 0/5 | 2.96 (2.86 to 3.04) 0/5 | 7.33 (6.17 to 8.04) 0/5 | 19.6 (14.9 to 23.3) 0/5 | 16000 16000 16000 16000 16000 |
| k05 | 100000 | 1.08 (1.07 to 1.09) 0/5 | 1.35 (1.32 to 1.38) 0/5 | 1.89 (1.63 to 2.15) 0/5 | 2.60 (1.90 to 3.15) 0/5 | 32000 32000 32000 32000 32000 |

**E2 Spearman correlation of held-out loss and mean absolute log10 ratio over the levels 1e-1, 1e-2, 1e-3**

| model | pairs | all sizes | n_train 1000 | n_train 10000 | n_train 100000 |
|---|---|---|---|---|---|
| gauss | 120 | 0.91 | 0.64 | 0.85 | 0.97 |
| k2 | 120 | 0.97 | 0.95 | 0.94 | 0.99 |
| k05 | 120 | 0.97 | 0.89 | 0.85 | 0.97 |

Gaussian clutter. At 1,000 vectors the calibration error at 1e-3 is smallest after 500 steps (+0.89 in log10, a factor 7.8) and rises at every later checkpoint, to +2.87 after 32,000 steps. The held-out loss is lowest at 2,000 steps. At 10,000 vectors the error is smallest at 8,000 steps (+0.31, a factor 2.0) and rises to +0.65 after 32,000 steps, while the mean loss is lowest at 8,000 steps as well. At 100,000 vectors the error is +0.08 at 8,000 steps, +0.04 at 16,000 steps and +0.06 at 32,000 steps, where the loss is lowest. The checkpoint chosen by the loss measures 15.5, 2.04 and 1.16 times nominal at 1e-3 for 1,000, 10,000 and 100,000 vectors, against 717, 4.64 and 1.16 at 32,000 steps in E1. The sample-covariance plug-in measures 0.97, 1.00 and 0.98 at those three sizes.

K-distributed clutter of shape 2. At 10,000 vectors the error at 1e-3 is smallest at 8,000 steps (+0.36, a factor 2.3) and the loss picks 16,000 steps, which measure 3.55 times nominal. At 100,000 vectors the error at 1e-3 stays within 0.08 from 8,000 steps on, and the checkpoint picked by the loss, 32,000 steps, measures 0.96 times nominal with all five seeds covering. On about 20 counts, the rate at 1e-4 falls below nominal as training goes on, from +0.05 in log10 at 8,000 steps to -0.23 at 32,000 steps, in line with the lighter learned tail seen in E1. The Spearman correlation of loss and error is 0.97 over the 120 flow and checkpoint pairs.

K-distributed clutter of shape 0.5. At 10,000 vectors the error at 1e-3 is smallest at 8,000 steps (+0.69, a factor 4.9) and the loss picks 16,000 steps, which measure 7.33 times nominal. At 100,000 vectors the error stops improving after 16,000 steps (+0.27 at 16,000 and +0.28 at 32,000), and the checkpoint picked by the loss, 32,000 steps, measures 1.89 and 2.60 times nominal at 1e-3 and 1e-4.

Across the three models the best checkpoint at 1e-3 comes after 500 to 1,000 steps for 1,000 vectors and after 8,000 steps for 10,000 vectors, and between 8,000 and 32,000 steps for 100,000 vectors. The useful budget grows with the sample size and steps beyond it raise the error. The held-out loss has a Spearman correlation of 0.91, 0.97 and 0.97 (Gaussian, shape 2, shape 0.5) with the mean absolute log ratio. Each model has 120 flow and checkpoint pairs, pooled over the three training sizes and over the levels 1e-1, 1e-2 and 1e-3 (1e-4 is left out, it rests on about 20 counts). Inside one training size the correlation is lower, from 0.64 to 0.99. In Gaussian clutter it is 0.64, 0.85 and 0.97 for 1,000, 10,000 and 100,000 vectors. At shape 2 it is 0.95, 0.94 and 0.99, and at shape 0.5 it is 0.89, 0.85 and 0.97. Part of the pooled value therefore comes from the training size. The loss ranks flows and checkpoints, and its minimum is not always the calibration minimum. At 100,000 vectors in Gaussian clutter the loss keeps falling from 16,000 to 32,000 steps while the error at 1e-4 grows from +0.10 to +0.16. At 10,000 vectors in K clutter it picks 16,000 steps where the error is smallest at 8,000. It cannot replace a count on held-out clutter.

![E2 budget](results/fig_e2_budget.png)

![E2 loss against error](results/fig_e2_loss_vs_error.png)

The first figure plots the mean log10 ratio at 1e-3 against the steps, with a star at the checkpoint of lowest mean loss. The second plots every flow and checkpoint, with the loss above its floor on the horizontal axis. In the Gaussian model the floor is the closed-form optimum. For the K models it is the lowest loss seen minus 0.001, so the lowest point sits at 1e-3 on the logarithmic axis.

### E3 detection power

Protocol: flows at 32,000 steps with training sizes 10,000 and 100,000, five seeds. Every detector gets its threshold from the empirical quantile of 400,000 clutter-only vectors of a calibration stream, at the nominal rate 1e-2 or 1e-3. The calibration error of E1 therefore does not enter, and the tables compare how well each statistic ranks targets above clutter. The calibration stream is independent of the test stream and of the target vectors, and the realised false-alarm rate is counted on the first 400,000 vectors of the test stream (last table of this section). A target with a steering vector of Doppler $\omega$ and a uniform random phase (see Setup) is added to the same 50,000 clutter vectors at each SNR. The six Dopplers are 0 (the clutter ridge), 0.25, 0.5, 1, 2 and $\pi$ radians per cell. `oracle_mf` and `oracle_nmf` are coherent matched filters with the exact covariance, a reference for a detector that knows the steering vector. None of the three energy detectors uses a steering vector. The exact energy $x^H \Sigma^{-1} x$ depends on the target only through the output SNR, so its power is the same at every Doppler. So is the power of any monotone function of it, such as the squared norm of an exact map in Gaussian clutter. A difference between `learned_energy`, the squared norm in the reference space, and `oracle_energy` that changes with the Doppler therefore shows that the learned squared norm is not a function of the exact energy alone. Three tables give the detection probability at the nominal rate 1e-3 for 100,000 training vectors at the clutter ridge. Their last columns give the partial area under the ROC curve up to a rate of 1e-2, divided by 1e-2, at 8 and 12 dB, with the calibration vectors as the clutter sample. Three more give the detection probability of `learned_energy` minus that of `oracle_energy` for every Doppler, with a 95 percent t interval over the five seeds. `results/tables/tables.md` and `results/tables/e3_power.csv` hold the other Dopplers, the other size and the plug-in detectors.

**E3 gauss n_train=100000, Doppler 0.00: Pd at nominal rate 0.001**

| detector | 0 dB | 4 dB | 8 dB | 12 dB | 16 dB | 20 dB | 24 dB | pAUC at 8 dB | pAUC at 12 dB |
|---|---|---|---|---|---|---|---|---|---|
| learned_energy | 0.004 | 0.015 | 0.112 | 0.678 | 1.000 | 1.000 | 1.000 | 0.218 | 0.803 |
| oracle_energy | 0.004 | 0.016 | 0.127 | 0.739 | 1.000 | 1.000 | 1.000 | 0.232 | 0.838 |
| oracle_mf | 0.019 | 0.095 | 0.489 | 0.979 | 1.000 | 1.000 | 1.000 | 0.638 | 0.989 |
| oracle_nmf | 0.009 | 0.036 | 0.206 | 0.754 | 0.999 | 1.000 | 1.000 | 0.395 | 0.883 |
| plugin_energy | 0.004 | 0.016 | 0.127 | 0.739 | 1.000 | 1.000 | 1.000 | 0.232 | 0.838 |
| plugin_mf | 0.019 | 0.096 | 0.490 | 0.979 | 1.000 | 1.000 | 1.000 | 0.638 | 0.989 |
| plugin_nmf | 0.009 | 0.036 | 0.206 | 0.754 | 0.999 | 1.000 | 1.000 | 0.395 | 0.883 |

**E3 k2 n_train=100000, Doppler 0.00: Pd at nominal rate 0.001**

| detector | 0 dB | 4 dB | 8 dB | 12 dB | 16 dB | 20 dB | 24 dB | pAUC at 8 dB | pAUC at 12 dB |
|---|---|---|---|---|---|---|---|---|---|
| learned_energy | 0.001 | 0.001 | 0.002 | 0.008 | 0.186 | 1.000 | 1.000 | 0.009 | 0.031 |
| oracle_energy | 0.001 | 0.002 | 0.003 | 0.017 | 0.370 | 1.000 | 1.000 | 0.017 | 0.078 |
| oracle_mf | 0.004 | 0.012 | 0.086 | 0.796 | 0.999 | 1.000 | 1.000 | 0.287 | 0.906 |
| oracle_nmf | 0.040 | 0.141 | 0.390 | 0.754 | 0.968 | 0.999 | 1.000 | 0.532 | 0.848 |
| plugin_energy | 0.001 | 0.002 | 0.003 | 0.017 | 0.367 | 1.000 | 1.000 | 0.017 | 0.078 |
| plugin_mf | 0.004 | 0.012 | 0.086 | 0.796 | 0.999 | 1.000 | 1.000 | 0.286 | 0.906 |
| plugin_nmf | 0.040 | 0.141 | 0.390 | 0.754 | 0.968 | 0.999 | 1.000 | 0.532 | 0.848 |

**E3 k05 n_train=100000, Doppler 0.00: Pd at nominal rate 0.001**

| detector | 0 dB | 4 dB | 8 dB | 12 dB | 16 dB | 20 dB | 24 dB | pAUC at 8 dB | pAUC at 12 dB |
|---|---|---|---|---|---|---|---|---|---|
| learned_energy | 0.001 | 0.001 | 0.001 | 0.002 | 0.007 | 0.176 | 1.000 | 0.005 | 0.007 |
| oracle_energy | 0.001 | 0.001 | 0.002 | 0.003 | 0.012 | 0.403 | 1.000 | 0.008 | 0.015 |
| oracle_mf | 0.002 | 0.003 | 0.010 | 0.090 | 0.976 | 1.000 | 1.000 | 0.056 | 0.590 |
| oracle_nmf | 0.259 | 0.397 | 0.577 | 0.775 | 0.928 | 0.991 | 1.000 | 0.653 | 0.836 |
| plugin_energy | 0.001 | 0.001 | 0.002 | 0.003 | 0.012 | 0.407 | 1.000 | 0.008 | 0.015 |
| plugin_mf | 0.002 | 0.003 | 0.010 | 0.089 | 0.976 | 1.000 | 1.000 | 0.056 | 0.590 |
| plugin_nmf | 0.259 | 0.397 | 0.577 | 0.775 | 0.928 | 0.991 | 1.000 | 0.653 | 0.836 |

**E3 gauss n_train=100000: Pd of learned_energy minus oracle_energy at nominal rate 0.001 (95 percent t interval)**

| Doppler | 0 dB | 4 dB | 8 dB | 12 dB | 16 dB | 20 dB | 24 dB |
|---|---|---|---|---|---|---|---|
| 0.00 | -0.000 (-0.000 to -0.000) | -0.001 (-0.003 to +0.001) | -0.015 (-0.026 to -0.004) | -0.060 (-0.096 to -0.025) | -0.000 (-0.001 to -0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |
| 0.25 | -0.000 (-0.001 to +0.000) | -0.001 (-0.003 to +0.001) | -0.009 (-0.022 to +0.004) | -0.026 (-0.057 to +0.006) | -0.000 (-0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |
| 0.50 | -0.000 (-0.000 to -0.000) | -0.001 (-0.002 to +0.001) | -0.007 (-0.017 to +0.004) | -0.016 (-0.039 to +0.007) | -0.000 (-0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |
| 1.00 | +0.000 (+0.000 to +0.000) | +0.001 (+0.001 to +0.002) | +0.012 (+0.006 to +0.019) | +0.024 (+0.009 to +0.038) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |
| 2.00 | +0.000 (-0.000 to +0.000) | +0.001 (-0.000 to +0.001) | +0.005 (-0.003 to +0.013) | +0.006 (-0.010 to +0.022) | +0.000 (-0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |
| 3.14 | -0.000 (-0.000 to +0.000) | -0.000 (-0.001 to +0.001) | +0.002 (-0.007 to +0.011) | +0.008 (-0.013 to +0.028) | -0.000 (-0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |

**E3 k2 n_train=100000: Pd of learned_energy minus oracle_energy at nominal rate 0.001 (95 percent t interval)**

| Doppler | 0 dB | 4 dB | 8 dB | 12 dB | 16 dB | 20 dB | 24 dB |
|---|---|---|---|---|---|---|---|
| 0.00 | -0.000 (-0.000 to -0.000) | -0.001 (-0.001 to -0.000) | -0.001 (-0.001 to -0.001) | -0.009 (-0.011 to -0.007) | -0.184 (-0.258 to -0.110) | -0.000 (-0.001 to -0.000) | +0.000 (+0.000 to +0.000) |
| 0.25 | -0.000 (-0.000 to -0.000) | -0.000 (-0.000 to -0.000) | -0.002 (-0.002 to -0.002) | -0.011 (-0.012 to -0.009) | -0.239 (-0.297 to -0.180) | -0.001 (-0.004 to +0.001) | +0.000 (+0.000 to +0.000) |
| 0.50 | -0.000 (-0.000 to -0.000) | -0.000 (-0.001 to -0.000) | -0.001 (-0.001 to -0.001) | -0.012 (-0.013 to -0.010) | -0.247 (-0.281 to -0.213) | -0.003 (-0.009 to +0.003) | +0.000 (+0.000 to +0.000) |
| 1.00 | -0.000 (-0.000 to -0.000) | -0.000 (-0.000 to -0.000) | -0.001 (-0.001 to -0.001) | -0.004 (-0.006 to -0.001) | -0.092 (-0.142 to -0.042) | -0.000 (-0.000 to -0.000) | +0.000 (+0.000 to +0.000) |
| 2.00 | +0.000 (-0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.002 (+0.001 to +0.002) | +0.015 (+0.009 to +0.021) | +0.096 (-0.034 to +0.226) | -0.053 (-0.128 to +0.022) | +0.000 (+0.000 to +0.000) |
| 3.14 | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.003 (+0.002 to +0.004) | +0.035 (+0.025 to +0.044) | +0.247 (+0.134 to +0.360) | -0.054 (-0.132 to +0.023) | +0.000 (+0.000 to +0.000) |

**E3 k05 n_train=100000: Pd of learned_energy minus oracle_energy at nominal rate 0.001 (95 percent t interval)**

| Doppler | 0 dB | 4 dB | 8 dB | 12 dB | 16 dB | 20 dB | 24 dB |
|---|---|---|---|---|---|---|---|
| 0.00 | -0.000 (-0.000 to -0.000) | -0.000 (-0.000 to -0.000) | -0.000 (-0.000 to -0.000) | -0.001 (-0.002 to -0.000) | -0.005 (-0.008 to -0.003) | -0.226 (-0.316 to -0.137) | -0.000 (-0.000 to +0.000) |
| 0.25 | -0.000 (-0.000 to +0.000) | -0.000 (-0.000 to -0.000) | -0.000 (-0.001 to -0.000) | -0.001 (-0.002 to -0.001) | -0.005 (-0.008 to -0.002) | -0.217 (-0.401 to -0.033) | -0.000 (-0.000 to +0.000) |
| 0.50 | -0.000 (-0.000 to -0.000) | -0.000 (-0.000 to +0.000) | -0.000 (-0.001 to -0.000) | -0.001 (-0.001 to -0.001) | -0.005 (-0.007 to -0.003) | -0.252 (-0.331 to -0.174) | -0.000 (-0.000 to -0.000) |
| 1.00 | -0.000 (-0.000 to +0.000) | -0.000 (-0.000 to +0.000) | -0.000 (-0.000 to +0.000) | +0.000 (-0.000 to +0.001) | +0.003 (-0.000 to +0.006) | +0.369 (+0.271 to +0.467) | -0.000 (-0.000 to +0.000) |
| 2.00 | +0.000 (-0.000 to +0.000) | -0.000 (-0.000 to +0.000) | +0.001 (+0.000 to +0.001) | +0.012 (-0.008 to +0.031) | +0.126 (-0.002 to +0.253) | +0.200 (-0.086 to +0.486) | -0.045 (-0.127 to +0.036) |
| 3.14 | +0.001 (-0.002 to +0.004) | +0.014 (-0.007 to +0.034) | +0.051 (+0.004 to +0.098) | +0.172 (+0.047 to +0.297) | +0.504 (+0.247 to +0.760) | +0.445 (+0.244 to +0.646) | -0.027 (-0.060 to +0.005) |

**E3 oracle Pd against the closed form in Gaussian clutter**

| detector | false-alarm rate | largest absolute gap |
|---|---|---|
| oracle_energy | 0.001 | 0.0045 |
| oracle_energy | 0.01 | 0.0040 |
| oracle_mf | 0.001 | 0.0108 |
| oracle_mf | 0.01 | 0.0027 |

**E3 realised over nominal false-alarm rate on the test stream, n_train=100000**

| detector | gauss 0.01 | gauss 0.001 | k2 0.01 | k2 0.001 | k05 0.01 | k05 0.001 |
|---|---|---|---|---|---|---|
| learned_energy | 1.01 (0.99 to 1.02) | 0.97 (0.92 to 1.05) | 0.99 (0.98 to 1.00) | 0.99 (0.97 to 1.00) | 1.00 (0.98 to 1.01) | 1.00 (0.94 to 1.03) |
| oracle_energy | 1.01 (1.01) | 0.97 (0.97) | 0.99 (0.99) | 0.98 (0.98) | 0.99 (0.99) | 0.94 (0.94) |
| oracle_mf | 1.01 (0.98 to 1.03) | 1.03 (1.00 to 1.05) | 1.01 (0.98 to 1.03) | 0.98 (0.89 to 1.02) | 0.99 (0.97 to 1.00) | 1.00 (0.91 to 1.05) |
| oracle_nmf | 1.00 (0.98 to 1.04) | 1.03 (0.90 to 1.10) | 1.02 (1.00 to 1.04) | 1.05 (0.94 to 1.15) | 0.99 (0.98 to 1.03) | 0.99 (0.86 to 1.09) |
| plugin_energy | 1.01 (1.01) | 0.95 (0.94 to 0.97) | 1.00 (0.99 to 1.00) | 0.98 (0.98 to 0.99) | 1.00 (0.99 to 1.00) | 0.94 (0.93 to 0.95) |
| plugin_mf | 1.01 (0.98 to 1.03) | 1.03 (0.99 to 1.07) | 1.01 (0.98 to 1.03) | 0.98 (0.89 to 1.03) | 0.99 (0.96 to 1.00) | 0.99 (0.88 to 1.05) |
| plugin_nmf | 1.00 (0.97 to 1.05) | 1.03 (0.89 to 1.11) | 1.02 (1.00 to 1.04) | 1.05 (0.93 to 1.17) | 0.99 (0.97 to 1.03) | 0.99 (0.83 to 1.09) |

At these thresholds the realised false-alarm rate on the first 400,000 test vectors is between 0.96 and 1.05 times nominal at 1e-2 and between 0.83 and 1.17 at 1e-3. This holds for every detector, Doppler, seed and training size, and the table shows the flows of 100,000 vectors. The exact detectors have one threshold for all seeds, so the noise of that threshold, about 5 percent ($1/\sqrt{400}$) of the rate at 1e-3, enters their power in the same way for every seed. At shape 0.5 the exact energy realises 0.94 times nominal at 1e-3.

In Gaussian clutter with 100,000 training vectors the exact and the sample-covariance energy detectors have the same power: at the ridge 0.127 and 0.127 at 8 dB, and 0.739 and 0.739 at 12 dB. `learned_energy` does not. At the ridge it has 0.112 at 8 dB and 0.678 at 12 dB, which is 0.015 and 0.060 below `oracle_energy` (t intervals -0.026 to -0.004 and -0.096 to -0.025, and all five seeds are below). At Doppler 1 it has 0.141 and 0.763, which is 0.012 and 0.024 above, and at Doppler 2 and $\pi$ the gap is within 0.01 of zero. The sign of the gap therefore depends on the direction: the gain at Doppler 1 comes with a loss at the clutter ridge, where the clutter power is the largest. With 10,000 training vectors the gap at 12 dB runs from +0.043 at the ridge to -0.122 at Doppler 2. At the ridge the matched filter reaches 0.489 at 8 dB and 0.979 at 12 dB, and its normalised version 0.206 and 0.754.

In K clutter of shape 2 the energy detectors are weak at this rate: at 16 dB `oracle_energy` has 0.370 against 0.999 for the matched filter, and at 12 dB 0.017 against 0.796. The normalised matched filter leads up to 8 dB (0.390 against 0.086 for the matched filter) and the matched filter leads from 12 dB. `learned_energy` moves further from the exact energy than in Gaussian clutter, in both directions. At 16 dB it has 0.186 at the ridge, 0.123 at Doppler 0.5, 0.277 at Doppler 1, 0.464 at Doppler 2 and 0.614 at $\pi$, a gap to `oracle_energy` from -0.247 to +0.247. With 10,000 vectors the gap at 16 dB runs from +0.361 at the ridge to -0.351 at Doppler 2.

At shape 0.5 the exact energy is almost blind below 20 dB (0.012 at 16 dB and 0.403 at 20 dB), and the normalised matched filter reaches 0.577 at 8 dB where the matched filter has 0.010. At 20 dB `learned_energy` has 0.176 at the ridge, 0.773 at Doppler 1 and 0.846 at $\pi$, a gap to `oracle_energy` from -0.252 to +0.445, and at 16 dB it has 0.516 at $\pi$ against 0.012.

The learned energy does not rank targets like the exact energy in any of the three models. Its power depends on the direction of the target, by up to 0.08 in Gaussian clutter at 100,000 vectors (0.678 to 0.763 at 12 dB), 0.49 at shape 2 (16 dB) and 0.70 at shape 0.5 (20 dB). A single direction can show a gain or a loss. A detector built on it would need its power checked on the directions of interest. The exact energy has the same power in every direction up to sampling noise (0.735 to 0.740 at 12 dB in Gaussian clutter). The oracle detectors agree with the closed forms in Gaussian clutter to within 0.011 at every Doppler, with 400,000 calibration vectors fixing each threshold.

![E3 power](results/fig_e3_power.png)

The figure shows the detection probability at the nominal rate of 1e-3 against the SNR for 100,000 training vectors, at the clutter ridge (top row) and at Doppler 1 (bottom row). The sample-covariance detectors overlap the exact ones and are left out.

### E4 contaminated windows and shifted scenes

Protocol: the same flows. A window has 16 cells. Two of them carry a target of 8, 12 or 16 dB, steered at Doppler 1 (`target` columns) or at Doppler 0, the clutter ridge (`ridge` columns), or a power outlier four times the clutter power. The score of a window is the largest cell statistic, with 2,000 windows per case. In the patch columns `plugin_energy` is the energy with the sample covariance, and an AUROC does not depend on the law that the energy is compared with. A scene has 64 cells and its score is the Kolmogorov-Smirnov distance of the cell statistics to the reference law of the detector. That law is $\mathrm{Gamma}(d, 1)$ for the learned statistic and for `plugin_gauss`, the exact law of the model for `oracle_energy`, and, in K clutter only, the compound law at a shape fitted on the training vectors for `plugin_compound`. The shifted scenes change the correlation to 0.7 or 0.9 or the texture shape. The tables give the AUROC of the clean case against each contaminated or shifted case, 500 scenes per case, for 100,000 training vectors. Each table ends with the median KS distance of the nominal scenes of each detector, averaged over the five seeds. Every seed draws its own windows and scenes. `results/tables/tables.md` holds the tables for 10,000 vectors.

**E4 gauss n_train=100000: AUROC**

| detector | patch: target_8db | patch: target_12db | patch: target_16db | patch: ridge_8db | patch: ridge_12db | patch: ridge_16db | patch: power_x4 | scene: rho_0.7 | scene: rho_0.9 | scene: texture_k05 | scene: texture_k2 | scene: nominal KS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| learned_energy | 0.824 | 0.995 | 1.000 | 0.809 | 0.991 | 1.000 | 0.998 | 1.000 | 1.000 | 1.000 | 0.999 | 0.101 |
| oracle_energy | 0.817 | 0.994 | 1.000 | 0.814 | 0.994 | 1.000 | 0.999 | 1.000 | 1.000 | 1.000 | 0.999 | 0.101 |
| plugin_energy | 0.818 | 0.994 | 1.000 | 0.815 | 0.994 | 1.000 | 0.999 |  |  |  |  |  |
| oracle_mf | 0.971 | 1.000 | 1.000 | 0.970 | 1.000 | 1.000 |  |  |  |  |  |  |
| plugin_gauss |  |  |  |  |  |  |  | 1.000 | 1.000 | 1.000 | 0.999 | 0.102 |

**E4 k2 n_train=100000: AUROC**

| detector | patch: target_8db | patch: target_12db | patch: target_16db | patch: ridge_8db | patch: ridge_12db | patch: ridge_16db | patch: power_x4 | scene: rho_0.7 | scene: rho_0.9 | scene: texture_gauss | scene: texture_k05 | scene: nominal KS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| learned_energy | 0.551 | 0.732 | 0.977 | 0.512 | 0.605 | 0.945 | 0.826 | 0.985 | 1.000 | 0.993 | 0.999 | 0.104 |
| oracle_energy | 0.554 | 0.735 | 0.985 | 0.552 | 0.734 | 0.985 | 0.836 | 0.942 | 0.997 | 1.000 | 0.999 | 0.102 |
| plugin_energy | 0.554 | 0.734 | 0.985 | 0.552 | 0.734 | 0.984 | 0.836 |  |  |  |  |  |
| oracle_mf | 0.896 | 0.995 | 1.000 | 0.893 | 0.997 | 1.000 |  |  |  |  |  |  |
| plugin_compound |  |  |  |  |  |  |  | 0.943 | 0.997 | 1.000 | 0.999 | 0.102 |
| plugin_gauss |  |  |  |  |  |  |  | 0.429 | 0.998 | 0.001 | 0.993 | 0.299 |

**E4 k05 n_train=100000: AUROC**

| detector | patch: target_8db | patch: target_12db | patch: target_16db | patch: ridge_8db | patch: ridge_12db | patch: ridge_16db | patch: power_x4 | scene: rho_0.7 | scene: rho_0.9 | scene: texture_gauss | scene: texture_k2 | scene: nominal KS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| learned_energy | 0.506 | 0.573 | 0.857 | 0.489 | 0.491 | 0.565 | 0.659 | 0.863 | 0.997 | 0.999 | 0.893 | 0.127 |
| oracle_energy | 0.513 | 0.563 | 0.793 | 0.515 | 0.564 | 0.794 | 0.674 | 0.720 | 0.873 | 1.000 | 1.000 | 0.099 |
| plugin_energy | 0.513 | 0.563 | 0.794 | 0.515 | 0.565 | 0.794 | 0.674 |  |  |  |  |  |
| oracle_mf | 0.770 | 0.957 | 0.998 | 0.772 | 0.958 | 0.998 |  |  |  |  |  |  |
| plugin_compound |  |  |  |  |  |  |  | 0.721 | 0.871 | 1.000 | 1.000 | 0.099 |
| plugin_gauss |  |  |  |  |  |  |  | 0.211 | 0.912 | 0.000 | 0.007 | 0.507 |

Patches. In Gaussian clutter with 100,000 training vectors the three energy detectors are within 0.007 of each other. A target of 8 dB at Doppler 1 gives 0.824 for `learned_energy`, 0.817 for `oracle_energy` and 0.818 for `plugin_energy`, and at the ridge 0.809, 0.814 and 0.815. In K clutter of shape 2 `learned_energy` is below the exact energy by up to 0.010 for targets at Doppler 1 and for the power outlier (0.977 against 0.985 at 16 dB, 0.826 against 0.836). Targets at the ridge widen the gap to 0.129 (0.605 against 0.734 at 12 dB). At shape 0.5 `learned_energy` is above the exact energy for a target of 16 dB at Doppler 1 (0.857 against 0.793), and far below it at the ridge (0.565 against 0.794). There it is at chance level at 8 and 12 dB (0.489 and 0.491). With 10,000 vectors the gap at shape 2 reaches 0.037 at Doppler 1 (0.948 against 0.985 at 16 dB) and changes sign at the ridge (0.995 against 0.985). The matched filter is far ahead at 8 dB, with 0.971, 0.896 and 0.770 for the three models.

Scenes. In Gaussian clutter every detector has an AUROC of at least 0.999 for the four shifts. In K clutter the Gaussian plug-in reaches 0.429 and 0.001 at shape 2 (covariance shift to 0.7 and a Gaussian texture) and 0.211 and 0.000 at shape 0.5. Its nominal scenes already sit far from its reference law, with a median KS distance of 0.299 at shape 2 and 0.507 at shape 0.5. The compound plug-in, which has the right family, stays within 0.002 of the exact energy (0.943 and 1.000 against 0.942 and 1.000 at shape 2, 0.721 and 1.000 against 0.720 and 1.000 at shape 0.5). `learned_energy` is above the exact energy for the covariance shifts and below it for the texture shifts, with one tie. At shape 2 it has 0.985 and 1.000 for the covariance shifts to 0.7 and 0.9, against 0.942 and 0.997 for the exact energy. For the Gaussian and shape 0.5 textures it has 0.993 and 0.999, against 1.000 and 0.999. At shape 0.5 it has 0.863 and 0.997 for the covariance shifts, against 0.720 and 0.873, and the best baseline there is the Gaussian plug-in with 0.912 at 0.9. For the Gaussian and shape 2 textures it has 0.999 and 0.893, against 1.000 and 1.000. The shape 2 texture at shape 0.5 is the largest deficit: 0.893 (0.882 to 0.915 over the five seeds) against 1.000 for the exact energy and for the compound plug-in. The learned statistic is not calibrated in K clutter (E1), so its nominal scenes sit further from its reference law than those of the exact energy. Their median distance, in the last column of the tables, is 0.104 against 0.102 at shape 2 and 0.127 against 0.099 at shape 0.5. Its AUROC therefore mixes the effect of the shift with that offset, which is larger at shape 0.5.

### E5 density

Protocol: flows at 4,000 and 32,000 steps with training sizes 10,000 and 100,000, five seeds, Gaussian clutter and K clutter of shape 2. The error is the Kullback-Leibler divergence in nats from the exact clutter law to the learned law, estimated on the first 20,000 vectors of the test stream with the change-of-variables log-density, integrated with 16 RK4 steps. The `mean s.e.` column is the mean over seeds of the standard error of that estimate over the test vectors. `density` thresholds the negative learned log-density at quantiles of 20,000 samples of the model itself, and `latent` is the reference-space norm of E1. At 1e-3 the `density` threshold sits near the 20th largest of those 20,000 samples, so the rate it gives is uncertain by about 22 percent ($1/\sqrt{20}$) on top of the noise of the test set, and its 1e-3 column is a rough guide. A last table compares 4, 8, 16 and 32 RK4 steps on the 100,000-vector flows at 32,000 steps, on the first 5,000 test vectors.

**E5 density error**

| model | n_train | steps | KL mean (nats) | range over seeds | mean s.e. |
|---|---|---|---|---|---|
| gauss | 10000 | 4000 | 0.055 | 0.050 to 0.064 | 0.002 |
| gauss | 100000 | 4000 | 0.022 | 0.020 to 0.024 | 0.002 |
| k2 | 10000 | 4000 | 0.296 | 0.276 to 0.308 | 0.008 |
| k2 | 100000 | 4000 | 0.244 | 0.235 to 0.248 | 0.008 |
| gauss | 10000 | 32000 | 0.126 | 0.108 to 0.155 | 0.004 |
| gauss | 100000 | 32000 | 0.014 | 0.012 to 0.016 | 0.001 |
| k2 | 10000 | 32000 | 0.276 | 0.254 to 0.287 | 0.007 |
| k2 | 100000 | 32000 | 0.051 | 0.049 to 0.052 | 0.003 |

**E5 steps=32000, measured over nominal: gauss**

| n_train | detector | 1e-1 | 1e-2 | 1e-3 |
|---|---|---|---|---|
| any | oracle | 1.00 (1.00) 5/5 | 1.01 (1.01) 5/5 | 0.95 (0.95) 5/5 |
| 10000 | latent | 1.24 (1.19 to 1.30) 0/5 | 2.10 (1.76 to 2.45) 0/5 | 4.73 (3.90 to 5.95) 0/5 |
| 10000 | density | 1.26 (1.21 to 1.33) 0/5 | 2.10 (1.80 to 2.44) 0/5 | 4.75 (3.85 to 5.95) 0/5 |
| 100000 | latent | 0.99 (0.97 to 1.00) 5/5 | 1.03 (0.99 to 1.07) 5/5 | 1.11 (1.00 to 1.20) 5/5 |
| 100000 | density | 0.99 (0.95 to 1.02) 4/5 | 1.00 (0.90 to 1.09) 5/5 | 1.03 (0.90 to 1.15) 5/5 |

**E5 steps=32000, measured over nominal: k2**

| n_train | detector | 1e-1 | 1e-2 | 1e-3 |
|---|---|---|---|---|
| any | oracle | 0.98 (0.98) 5/5 | 0.86 (0.86) 5/5 | 0.70 (0.70) 5/5 |
| 10000 | latent | 1.41 (1.38 to 1.47) 0/5 | 3.03 (2.71 to 3.23) 0/5 | 9.05 (7.35 to 10.0) 0/5 |
| 10000 | density | 1.32 (1.27 to 1.39) 0/5 | 2.74 (2.37 to 2.99) 0/5 | 7.31 (6.60 to 8.65) 0/5 |
| 100000 | latent | 1.08 (1.07 to 1.08) 0/5 | 1.07 (0.98 to 1.13) 5/5 | 0.76 (0.65 to 0.95) 5/5 |
| 100000 | density | 1.05 (1.03 to 1.08) 2/5 | 0.94 (0.84 to 1.09) 4/5 | 0.53 (0.25 to 0.80) 2/5 |

**E5 log-density against the RK4 step count**

| model | n_train | RK4 steps | KL mean (nats) | KL minus finest | range over seeds | mean abs gap | max abs gap |
|---|---|---|---|---|---|---|---|
| gauss | 100000 | 4 | 0.0110 | -0.0027 | -0.0036 to -0.0021 | 0.0250 | 0.3189 |
| gauss | 100000 | 8 | 0.0133 | -0.0004 | -0.0004 to -0.0003 | 0.0067 | 0.0707 |
| gauss | 100000 | 16 | 0.0136 | -0.0000 | -0.0000 | 0.0005 | 0.0053 |
| gauss | 100000 | 32 | 0.0137 | +0.0000 | 0.0000 | 0.0000 | 0.0000 |
| k2 | 100000 | 4 | 0.0165 | -0.0367 | -0.0383 to -0.0355 | 0.0418 | 0.4764 |
| k2 | 100000 | 8 | 0.0499 | -0.0034 | -0.0035 to -0.0032 | 0.0118 | 0.1539 |
| k2 | 100000 | 16 | 0.0532 | -0.0001 | -0.0002 to -0.0000 | 0.0006 | 0.0062 |
| k2 | 100000 | 32 | 0.0533 | +0.0000 | 0.0000 | 0.0000 | 0.0000 |

In Gaussian clutter the divergence from the exact law falls from 0.022 to 0.014 nats between 4,000 and 32,000 steps at 100,000 vectors. At 10,000 vectors it rises from 0.055 to 0.126, so the density error follows the overfitting seen in E2. At 100,000 vectors and 32,000 steps the `latent` statistic measures 0.99, 1.03 and 1.11 times nominal at 1e-1, 1e-2 and 1e-3, and the `density` statistic 0.99, 1.00 and 1.03. The test set has 20,000 vectors, so 1e-3 rests on about 20 counts (the exact detector measures 0.95 there) and the five seeds cannot separate the two statistics. At 10,000 vectors both are far above nominal, with 4.73 and 4.75 at 1e-3.

In K clutter of shape 2 the divergence is larger: 0.296 and 0.244 nats at 4,000 steps for 10,000 and 100,000 vectors, and 0.276 and 0.051 at 32,000 steps. The `density` statistic is closer to nominal than `latent` at 10,000 vectors (7.31 against 9.05 at 1e-3) and at 1e-2 for 100,000 vectors (0.94 against 1.07). At 1e-3 and 100,000 vectors both fall below nominal, `latent` at 0.76 and `density` at 0.53, on about 20 counts, where the exact detector measures 0.70 on this test set.

Integration. The step table gives the divergence and its difference to the 32-step value, with the range of that difference over seeds. It also gives the mean and the largest absolute difference of the log-density to the 32-step value. Against 32 steps, 8 steps put the divergence 0.0004 nats too low in Gaussian clutter and 0.0034 nats too low at shape 2 (0.0133 against 0.0137 and 0.0499 against 0.0533). The second is more than the seed error of 0.003. With 16 steps the divergence is within 0.0001 of the 32-step value. The mean absolute difference of the log-density is then 0.0005 and 0.0006 nats (largest 0.0053 and 0.0062), so the numbers above are converged for the flows of 100,000 vectors, the only size this table covers.

### E6 coupling and width

Protocol: 10,000 training vectors, 8,000 steps, three seeds, 200,000 test vectors, RK4 with 8 steps. `main` is the flow of the grid above with the same size and seed, taken at 8,000 steps. The other variants halve the batch to 256 with independent coupling (`independent_b256`), use the minibatch optimal-transport coupling at batch 256 (`ot_b256`), or widen the hidden layers to 256 (`width_256`). The last column is the flow-matching loss on 50,000 vectors of the test stream, with independent pairing of reference and data for every variant.

**E6 gauss**

| variant | 1e-1 | 1e-2 | 1e-3 | 1e-4 | held-out loss |
|---|---|---|---|---|---|
| main | 1.14 (1.12 to 1.17) 0/3 | 1.42 (1.34 to 1.56) 0/3 | 2.01 (1.77 to 2.48) 0/3 | 2.88 (2.60 to 3.40) 0/3 | 10.0556 |
| independent_b256 | 1.13 (1.11 to 1.15) 0/3 | 1.37 (1.31 to 1.50) 0/3 | 1.90 (1.64 to 2.34) 0/3 | 2.70 (2.10 to 3.30) 0/3 | 10.0614 |
| ot_b256 | 1.26 (1.22 to 1.29) 0/3 | 2.40 (2.19 to 2.62) 0/3 | 5.68 (4.62 to 6.71) 0/3 | 15.9 (12.0 to 20.1) 0/3 | 11.6032 |
| width_256 | 1.13 (1.09 to 1.17) 0/3 | 1.54 (1.40 to 1.70) 0/3 | 2.55 (2.12 to 3.02) 0/3 | 4.80 (3.15 to 6.25) 0/3 | 10.0573 |

**E6 k2**

| variant | 1e-1 | 1e-2 | 1e-3 | 1e-4 | held-out loss |
|---|---|---|---|---|---|
| main | 1.32 (1.27 to 1.34) 0/3 | 1.78 (1.58 to 1.99) 0/3 | 2.20 (1.53 to 2.67) 0/3 | 2.88 (1.85 to 3.55) 0/3 | 9.8226 |
| independent_b256 | 1.34 (1.30 to 1.38) 0/3 | 1.92 (1.79 to 2.03) 0/3 | 2.72 (2.11 to 3.25) 0/3 | 4.05 (2.50 to 5.50) 0/3 | 9.8316 |
| ot_b256 | 1.26 (1.24 to 1.28) 0/3 | 2.05 (1.96 to 2.18) 0/3 | 3.22 (2.84 to 3.78) 0/3 | 5.37 (4.35 to 6.70) 0/3 | 11.3527 |
| width_256 | 1.33 (1.28 to 1.37) 0/3 | 2.43 (2.28 to 2.55) 0/3 | 4.46 (4.23 to 4.71) 0/3 | 8.90 (8.20 to 9.50) 0/3 | 9.8244 |

In Gaussian clutter `main` measures 2.01 and 2.88 times nominal at 1e-3 and 1e-4. Halving the batch with independent coupling gives 1.90 and 2.70, inside the seed range of `main`. Widening to 256 units gives 2.55 and 4.80, a little above the baseline, which agrees with the pilot on the validation stream, although the seed ranges overlap. The optimal-transport coupling is the worst variant, with 5.68 at 1e-3 and 15.9 at 1e-4, and its ranges do not overlap those of `independent_b256`, which has the same batch.

In K clutter of shape 2 `main` measures 2.20 and 2.88. The batch of 256 gives 2.72 and 4.05 and the optimal-transport coupling 3.22 and 5.37, with overlapping seed ranges for the two. The wider network is the worst, with 4.46 and 8.90 and ranges that do not overlap those of `main`.

No variant is a clear improvement on `main` at 1e-3 or 1e-4: the only lower values are those of `independent_b256` in Gaussian clutter, inside the seed range of `main`. The held-out loss does not separate the independent-coupling variants. In K clutter `width_256` has a loss of 9.8244 against 9.8226 for `main`, and a ratio at 1e-4 of 8.90 against 2.88. The 11.6032 and 11.3527 of `ot_b256` are measured with independent pairing, whose minimiser is the independent-coupling field, so they do not rank the optimal-transport flow against the others. Three seeds per variant are few, and a single training size and step count were tried.

### Side runs

Protocol: the E1 protocol with three seeds, 32,000 steps, 2,000,000 test vectors and RK4 with 16 steps, for `gauss` and `k2`. The first side run uses 16 cells and 100,000 training vectors. The second uses 8 cells and 1,000,000 training vectors, ten times the largest size of the grid. Their tables, with the paired differences and the integration check, are in `results/d16/tables/tables.md` and `results/n1e6/tables/tables.md`.

Sixteen cells, 100,000 training vectors.

**E1 measured over nominal false-alarm rate: gauss (d = 16)**

| n_train | detector | 1e-1 | 1e-2 | 1e-3 | 1e-4 |
|---|---|---|---|---|---|
| any | oracle | 1.00 (1.00) 3/3 | 1.01 (1.01) 3/3 | 1.02 (1.02) 3/3 | 1.09 (1.09) 3/3 |
| 100000 | learned | 1.00 (0.99 to 1.01) 0/3 | 1.02 (0.99 to 1.04) 1/3 | 1.08 (1.01 to 1.15) 1/3 | 1.27 (1.19 to 1.40) 0/3 |
| 100000 | plugin_gauss | 1.01 (1.00 to 1.01) 1/3 | 1.01 (1.01 to 1.02) 2/3 | 1.04 (1.03 to 1.05) 2/3 | 1.13 (1.12 to 1.15) 2/3 |
| 100000 | plugin_exact | 1.00 | 1.00 | 1.00 | 1.01 |

**E1 measured over nominal false-alarm rate: k2 (d = 16)**

| n_train | detector | 1e-1 | 1e-2 | 1e-3 | 1e-4 |
|---|---|---|---|---|---|
| any | oracle | 1.00 (1.00) 3/3 | 1.01 (1.01) 3/3 | 1.02 (1.02) 3/3 | 0.97 (0.97) 3/3 |
| 100000 | learned | 1.24 (1.23 to 1.25) 0/3 | 1.61 (1.61 to 1.62) 0/3 | 1.75 (1.68 to 1.80) 0/3 | 1.69 (1.58 to 1.81) 0/3 |
| 100000 | plugin_gauss | 2.51 (2.50 to 2.52) 0/3 | 15.7 (15.6 to 15.8) 0/3 | 106 (105 to 107) 0/3 | 746 (740 to 752) 0/3 |
| 100000 | plugin_compound | 0.99 (0.99 to 1.00) 2/3 | 0.99 (0.98 to 1.00) 2/3 | 1.00 (0.98 to 1.01) 3/3 | 0.97 (0.96 to 0.98) 3/3 |

At sixteen cells in Gaussian clutter the learned ratios are 1.00, 1.02, 1.08 and 1.27 at 1e-1, 1e-2, 1e-3 and 1e-4, against 0.98, 1.03, 1.16 and 1.41 at eight cells. Its excess over the plug-in is +0.02 and +0.05 in log10 at 1e-3 and 1e-4, against +0.07 and +0.20 at eight cells, so the Gaussian gap is no larger at the higher dimension.

In K clutter of shape 2 the learned ratios are 1.24, 1.61, 1.75 and 1.69, against 1.09, 1.17, 0.97 and 0.66 at eight cells. The detector is above nominal at every level, and its excess over the compound plug-in is +0.10, +0.21, +0.24 and +0.24. With RK4 at 16 steps against 64 steps the counts at 1e-3 are 118 against 118 in Gaussian clutter and 190 against 191 at shape 2. The same network, training size and step count were used at both dimensions, and no other number of cells was tried.

Eight cells, 1,000,000 training vectors.

**E1 measured over nominal false-alarm rate: gauss (1,000,000 training vectors)**

| n_train | detector | 1e-1 | 1e-2 | 1e-3 | 1e-4 |
|---|---|---|---|---|---|
| any | oracle | 1.00 (1.00) 3/3 | 1.00 (1.00) 3/3 | 0.98 (0.98) 3/3 | 0.88 (0.88) 3/3 |
| 1000000 | learned | 0.97 (0.96 to 0.98) 0/3 | 0.99 (0.97 to 1.00) 2/3 | 1.06 (1.03 to 1.08) 1/3 | 1.13 (1.12 to 1.15) 2/3 |
| 1000000 | plugin_gauss | 1.00 (1.00) 3/3 | 1.00 (1.00) 3/3 | 0.98 (0.97 to 0.98) 3/3 | 0.88 (0.87 to 0.89) 3/3 |
| 1000000 | plugin_exact | 1.00 | 1.00 | 1.00 | 1.00 |

**E1 measured over nominal false-alarm rate: k2 (1,000,000 training vectors)**

| n_train | detector | 1e-1 | 1e-2 | 1e-3 | 1e-4 |
|---|---|---|---|---|---|
| any | oracle | 1.00 (1.00) 3/3 | 1.00 (1.00) 3/3 | 1.02 (1.02) 3/3 | 1.08 (1.08) 3/3 |
| 1000000 | learned | 1.08 (1.08 to 1.09) 0/3 | 1.14 (1.10 to 1.19) 0/3 | 0.90 (0.83 to 1.04) 1/3 | 0.55 (0.43 to 0.67) 0/3 |
| 1000000 | plugin_gauss | 2.08 (2.08 to 2.09) 0/3 | 10.6 (10.6 to 10.7) 0/3 | 60.5 (60.4 to 60.7) 0/3 | 364 (364 to 366) 0/3 |
| 1000000 | plugin_compound | 1.00 (1.00) 2/3 | 1.01 (1.00 to 1.02) 2/3 | 1.03 (1.02 to 1.05) 2/3 | 1.09 (1.08 to 1.11) 3/3 |

In Gaussian clutter the learned ratios are 0.97, 0.99, 1.06 and 1.13 at 1e-1, 1e-2, 1e-3 and 1e-4, against 0.98, 1.03, 1.16 and 1.41 at 100,000 vectors. Its excess over the plug-in falls from +0.07 and +0.20 in log10 at 1e-3 and 1e-4 to +0.03 and +0.11. The seed coverage counts, 2 of 3 at 1e-2 and at 1e-4, say little here. The stream is 11.5 percent light at 1e-4 (the oracle count is 177 against 200 expected), and the learned counts at 1e-4 are 224 to 230, about 1.3 times those of the plug-in.

In K clutter of shape 2 the ratios are 1.08, 1.14, 0.90 and 0.55, against 1.09, 1.17, 0.97 and 0.66 at 100,000 vectors. The values at 1e-3 and 1e-4 move away from nominal rather than towards it, and the difference with the compound plug-in goes from -0.01 and -0.20 to -0.06 and -0.31. Ten times more training vectors narrow the Gaussian gap and do not bring the shape 2 tail to nominal. With 16 against 64 steps the counts at 1e-3 are 114 against 114 in Gaussian clutter and 87 against 88 at shape 2, so the solver does not explain it. The cause of the lighter tail was not tested.

## What is in the repo

| Path | Content |
|---|---|
| `src/clutter_transport/clutter.py` | clutter models, chunked reproducible streams, target injection |
| `src/clutter_transport/runs.py`, `cli.py` | model registry, named hold-out streams (test, validation, calibration, target, scene), resumable training runs, option helpers of the scripts, and the check that a resumed result file was written with the same options |
| `src/clutter_transport/references.py` | exact false-alarm laws of the oracle, the matched filters and the sample-covariance plug-in, and the exact clutter log-density |
| `src/clutter_transport/flow.py` | velocity network, flow matching, RK4 maps, change-of-variables log-density, closed-form Gaussian field |
| `src/clutter_transport/detectors.py`, `calibration.py` | detector statistics, plug-in estimators, exceedance counts for every detector |
| `src/clutter_transport/stats.py`, `summary.py` | Clopper-Pearson and Student-t intervals, AUROC, the summary rows behind the tables |
| `scripts/` | `pilot_validation.py`, `train_flows.py`, `e1_calibration.py` to `e6_ablation.py` (each takes `--quick` for tiny sizes), `e5_rk_check.py`, `report.py` and `update_readme.py` |
| `tests/` | unit tests with expected values from closed forms or hand calculations, a quick run of every script, and a check that the README tables match `results/` |
| `Makefile`, `.github/workflows/ci.yml` | one target per step; lint and tests on Python 3.11 and 3.12 |
| `results/` | the JSON files the scripts wrote, `tables/` with CSV files and `tables.md`, the figures, and the folders `d16/` and `n1e6/` of the side runs |

## Reproduce

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest -q
python scripts/pilot_validation.py --out results
python scripts/train_flows.py --runs-dir runs --out results
python scripts/e1_calibration.py --runs-dir runs --out results
python scripts/e2_budget.py --runs-dir runs --out results
python scripts/e3_power.py --runs-dir runs --out results
python scripts/e4_shift.py --runs-dir runs --out results
python scripts/e5_density.py --runs-dir runs --out results
python scripts/e5_rk_check.py --runs-dir runs --out results
python scripts/e6_ablation.py --runs-dir runs --out results
python scripts/report.py --results results --figures
python scripts/update_readme.py
```

`runs/` holds the saved weights and is not tracked. A script that finds a result file written with other sizes, step counts or solver steps stops with an error instead of mixing the two settings: write to another `--out`. The side runs use the same scripts with other options: `--d 16 --models gauss,k2 --n-train 100000 --seeds 0,1,2` for `train_flows.py` and `e1_calibration.py` with `--out results/d16`, and `--models gauss,k2 --n-train 1000000 --seeds 0,1,2` with `--out results/n1e6`. The Makefile has one target per step: `make pilot`, `train`, `e1` to `e6`, `side` and `report`.

## Method notes

Reference-space detector. The inverse flow maps an observation $x$ to $z = F_\theta(x)$ by integrating $\dot x = v_\theta(x, t)$ from $t = 1$ to $t = 0$. If the learned law equals the clutter law, $\|z\|^2 \sim \mathrm{Gamma}(d, 1)$ for every clutter law, and the threshold $\gamma_\alpha = Q^{-1}(d, \alpha)$, with $Q$ the regularised upper incomplete gamma function, gives the false-alarm rate $\alpha$. E1 and E2 measure how far the measured rate is from $\alpha$ when the law is learned.

Oracle. With the covariance known, $T = x^H \Sigma^{-1} x$. In Gaussian clutter $T \sim \mathrm{Gamma}(d, 1)$. In compound Gaussian clutter $P(T > t) = E_\tau\, Q(d, t/\tau)$. For integer $d$ this is the finite sum $\frac{2\nu^\nu}{\Gamma(\nu)} \sum_{k<d} \frac{t^k}{k!} (t/\nu)^{(\nu-k)/2} K_{\nu-k}(2\sqrt{\nu t})$, with $K$ the modified Bessel function of the second kind. The tests compare each law with quadrature and with Monte Carlo counts inside Clopper-Pearson intervals.

Plug-in detectors. They use the zero-mean sample covariance $\hat\Sigma$ of the same $n$ training vectors and the statistic $\hat T = x^H \hat\Sigma^{-1} x$. `plugin_gauss` takes the $\mathrm{Gamma}(d, 1)$ threshold. `plugin_compound` takes the compound-law threshold at a shape $\hat\nu$ solved from $E \log T = \psi(d) + \psi(\nu) - \log \nu$, so it knows the family of the clutter. The same training vectors give $\hat\Sigma$ and $\hat\nu$, so the shape is fitted in sample. In Gaussian clutter the mean false-alarm rate of `plugin_gauss` over training draws is exact, $P(\hat T > \eta) = I_{n/(n+\eta)}(n - d + 1, d)$ with $I$ the regularised incomplete beta function; the row `plugin_exact` prints it.

Matched filters. For a steering vector $p$, $\mathrm{MF} = |p^H \Sigma^{-1} x|^2 / (p^H \Sigma^{-1} p)$ and $\mathrm{NMF} = \mathrm{MF} / T$. In Gaussian clutter $P(\mathrm{MF} > \eta) = e^{-\eta}$, and $P(\mathrm{NMF} > \eta) = (1 - \eta)^{d-1}$ for every texture. A target of output SNR $|a|^2\, p^H \Sigma^{-1} p$ is added with a uniform random phase.

Intervals. Every empirical rate carries the 95 percent Clopper-Pearson interval of its count. A seed counts as covering the nominal rate when that interval contains it.

Paired difference. For each seed the learned and the plug-in counts on the same test stream give $\log_{10} \frac{c + 0.5}{n_\mathrm{test}\, \alpha}$. The table shows the mean difference over seeds with a 95 percent Student-t interval, which has its stated coverage when the per-seed differences are normal. It covers the training seeds only, since all seeds share one test stream. With three or five seeds it is wide and rests on that normality.

Density. The model log-density is $\log \mathcal{N}(z) - \int_0^1 \operatorname{div} v_\theta\, dt$ along the same RK4 path, with the exact trace of the Jacobian. The test sets of E5 are smaller because the trace costs one backward pass per coordinate. E5 integrates with 16 RK4 steps, and `scripts/e5_rk_check.py` compares 4, 8, 16 and 32 steps on the flows of 100,000 vectors.

Coupling. The default draws the reference sample of each pair independently of the data sample. The `ot` variant of E6 reorders the reference batch by the minimum-cost assignment on the squared Euclidean distance, computed with the Hungarian algorithm for every batch.

## Limits

- The data are synthetic: one Toeplitz covariance with $\rho = 0.8$, eight cells in the main grid and sixteen in one side run, two K-distributed shapes and a point target with a known steering vector, taken at six Doppler values in E3 and two in E4. Nothing here uses measured returns.
- Where the learned map loses. With 1,000 and 10,000 training vectors it is far from nominal in every model: 717 and 4.64 times nominal at 1e-3 in Gaussian clutter, against 0.97 and 1.00 for the sample-covariance plug-in. With 100,000 vectors the plug-in that knows the family is nearer to nominal at 1e-3 and 1e-4 in all three models: 0.98 and 0.88 against 1.16 and 1.41 in Gaussian clutter, 1.00 and 1.04 against 0.97 and 0.66 at shape 2, and 0.99 and 0.97 against 1.86 and 2.60 at shape 0.5. From 10,000 vectors on, the only plug-in it beats is the one that assumes the wrong family (60.3 and 363 times nominal at shape 2 with 100,000 vectors). At 1,000 vectors even that plug-in is nearer to nominal (61.9 against 489 at 1e-3 at shape 2). Its power depends on the target direction: in Gaussian clutter at 12 dB the learned power is 0.060 below the exact energy at the clutter ridge (t interval -0.096 to -0.025) and 0.024 above it at Doppler 1, and in K clutter of shape 2 at 16 dB the gap runs from -0.247 to +0.247 over the six Dopplers. In E4 its AUROC for ridge targets at shape 0.5 is at chance level at 8 and 12 dB (0.489 and 0.491), and it is 0.893 against 1.000 for the shape 2 texture shift.
- Counts and seeds. The E1 test stream holds 2,000,000 vectors per model, so a rate of 1e-4 rests on about 200 counts. Levels below 1e-4 are out of scope: a rate of 1e-5 would rest on about 20 counts on this stream. E2 uses the first 200,000 vectors, so 1e-4 rests on about 20 counts there. The Gaussian stream is 11.5 percent light at 1e-4 (the exact detector counts 177 against 200 expected), so Gaussian rates at that level are read on a light stream. The E5 `density` threshold at 1e-3 comes from about the 20th largest of 20,000 model samples, which makes the rate it realises uncertain by about 22 percent ($1/\sqrt{20}$) before the 20,000 test vectors add their own noise. An E3 threshold at 1e-3 comes from about 400 of the 400,000 calibration vectors. The main grid has five seeds per cell and the side runs have three. E1, E2, E3, E5 and E6 score every seed on the same held-out streams, so the spread over seeds leaves out the sampling noise of those streams, and the oracle rows repeat the same counts for every seed. E4 draws new windows and scenes for each seed. Intervals over three or five seeds are wide and assume normal differences.
- One architecture, one optimiser setting and one solver. The learning rate and the width were chosen in `scripts/pilot_validation.py` on one validation seed, and the pilot and E2 read the same validation stream. Neither reads the test stream, so the test counts are not tuned, but separate validation streams would be cleaner. There is no Student-t clutter and no rectified-flow second stage, and the coupling is independent except in the optimal-transport variant of E6.
- The plug-in detectors use the zero-mean sample covariance, with no shrinkage and no other estimator such as Tyler's or the normalised sample covariance, and no threshold set from held-out clutter. E3 does set every threshold from a separate calibration stream of 400,000 clutter vectors, so its power numbers do not depend on the calibration error measured in E1. The shift cases of E4 are independent cells with a changed covariance or texture, not a simulated scene.
- The cause of the lighter shape 2 tail at 1,000,000 vectors, and of the heavier one at 16 cells, is not settled. The solver is ruled out (16 steps against 64), and in E6 a wider network or a half batch did not improve calibration at 10,000 vectors. Network capacity, the optimisation budget (32,000 steps cover ten times fewer epochs of 1,000,000 vectors than of 100,000) and the unweighted flow-matching loss on heavy radial tails are confounded in these runs. E2, E3, E4 and E6 use 8 RK4 steps. In the E1 integration check on the seed-0 flows, 8 steps against 64 change the counts at 1e-3 by +1.4 to +2.5 percent for the 1,000-vector flows, by -0.4 to +1.2 percent for 10,000 vectors and by -4.5 to +2.2 percent for 100,000 vectors (shape 0.5: 191 against 200). The largest relative error of the squared norm among the vectors beyond the 1e-3 threshold is 0.3 to 1.6 at 8 steps for the 1,000-vector flows and 0.004 to 0.015 for the larger ones.

## License

Apache License 2.0, see `LICENSE`.
