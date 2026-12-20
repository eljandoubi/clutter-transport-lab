# clutter-transport-lab

A numerical study of a detector whose threshold comes from a learned transport map. A small network is trained by flow matching on clutter vectors alone, with no target and no covariance. Its inverse flow sends an observation to a reference space where the squared norm of a clutter vector has a known gamma law, and the detection threshold is the gamma quantile of the nominal false-alarm rate.

The study measures how far the false-alarm rate of that detector is from its nominal value, and how the gap moves with the number of training vectors, the number of training steps, the tail level and the clutter model. Every false-alarm rate is a count on a fixed held-out stream, with a Clopper-Pearson interval. It is set against the exact law of the clutter model and against sample-covariance plug-in detectors built from the same training vectors.

## Findings

Numbers are the learned detector's measured false-alarm rate divided by the nominal rate on a fixed held-out clutter stream, unless stated. The tables below carry the counts, the seed ranges and the intervals.

- Training size. In Gaussian clutter the ratio at 1e-3 is 717, 4.64 and 1.16 for 1,000, 10,000 and 100,000 training vectors after 32,000 steps (E1). At 100,000 vectors it is 0.98, 1.03, 1.16 and 1.41 at 1e-1, 1e-2, 1e-3 and 1e-4, against 1.00, 1.00, 0.98 and 0.88 for the sample-covariance plug-in.
- Tail depth and clutter model. At 100,000 vectors the ratio at 1e-4 is 1.41 in Gaussian clutter, 0.66 in K clutter of shape 2 and 2.60 at shape 0.5, and shape 0.5 is the farthest from nominal at 1e-2, 1e-3 and 1e-4. At 1,000 and 10,000 vectors the error grows with the depth of the tail in every model, and in E1 no learned cell has more than 2 of 5 seeds whose interval contains the nominal rate.
- Against plug-ins. In K clutter of shape 2 the Gaussian plug-in measures 60.3 and 363 times nominal at 1e-3 and 1e-4, and the learned detector 0.97 and 0.66 without knowing the family. A plug-in that knows the family stays between 0.97 and 1.04 times nominal at 100,000 vectors.
- Training budget (E2). The checkpoint of lowest validation loss measures 2.31, 3.55 and 7.33 times nominal at 1e-3 for 10,000 vectors (Gaussian, shape 2, shape 0.5). The loss ranks flows and checkpoints well, with a Spearman correlation of 0.91 to 0.97 with the error, but its minimum is not the calibration minimum.
- Power and shifts (E3, E4). In Gaussian clutter with 100,000 vectors the learned energy detects 0.765 at 12 dB and a measured rate of 1e-3, against 0.742 for the exact energy. In shape 2 scenes with the covariance shifted to 0.7 the AUROC is 0.985 for the learned statistic, 0.942 for the exact energy and 0.429 for the Gaussian plug-in.
- Density (E5). The divergence from the exact law at 100,000 vectors and 32,000 steps is 0.014 nats in Gaussian clutter and 0.046 nats in K clutter of shape 2.
- Coupling and width (E6). At 10,000 vectors and 8,000 steps no variant is a clear improvement on the baseline at 1e-3 or 1e-4. The optimal-transport coupling measures 5.68 times nominal at 1e-3 in Gaussian clutter, against 1.90 for independent coupling at the same batch, and the wider network 4.46 against 2.20 in K clutter of shape 2.
- Larger training set. With 1,000,000 vectors the ratios at 1e-3 and 1e-4 are 1.06 and 1.13 in Gaussian clutter, against 1.16 and 1.41 at 100,000. At shape 2 they are 0.90 and 0.55, against 0.97 and 0.66, so that tail moves away from nominal.
- Sixteen cells. At 100,000 vectors the learned ratios at 1e-3 and 1e-4 are 1.08 and 1.27 in Gaussian clutter, against 1.16 and 1.41 at eight cells, and 1.75 and 1.69 in K clutter of shape 2, against 0.97 and 0.66.

## Setup

| Item | Value |
|---|---|
| Observation | complex vector of d = 8 cells, stored as 2d real numbers, unit mean power per cell. A d = 16 side run covers two models. |
| Covariance | Toeplitz, $\Sigma_{ij} = 0.8^{\lvert i-j \rvert}$ |
| Clutter models | `gauss`: circular complex Gaussian. `k2`, `k05`: compound Gaussian $x = \sqrt{\tau}\, g$ with $g \sim \mathcal{CN}(0, \Sigma)$ and $\tau$ gamma distributed with unit mean and shape 2 or 0.5 (K-distributed amplitude). |
| Reference law | standard complex Gaussian, so $\|z\|^2$ has the $\mathrm{Gamma}(d, 1)$ law |
| Velocity field | MLP with 3 hidden layers of 128 units, SiLU, input $[x, t, \sin(2\pi k t), \cos(2\pi k t)]$ for $k = 1, \dots, 8$ |
| Training | flow matching on linear paths, independent coupling, AdamW without weight decay, learning rate 0.002 after 100 warm-up steps, batch 512, EMA 0.999 of the weights; weights saved at 250 to 32,000 steps |
| Training sizes, seeds | 1,000, 10,000 and 100,000 clutter vectors; seeds 0 to 4 (a seed changes the training sample and the initialisation) |
| Solver | fixed-step RK4 from $t = 1$ to $t = 0$: 16 steps in E1, 8 steps elsewhere |
| Hold-out data | fixed clutter-only test and validation streams per model, never used for training. The validation stream chose the learning rate, the width and the E2 checkpoints; the test stream chose nothing |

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

Tables are copied from `results/tables/tables.md`; CSV files and figures are in `results/`. A false-alarm cell is the measured rate divided by the nominal rate, written `mean (range over seeds) k/n`, where `k` of the `n` seeds have a 95 percent Clopper-Pearson interval that contains the nominal rate.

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

**E1 learned minus plug-in, log10 of measured over nominal, paired over seeds (95 percent bootstrap interval)**

| model | baseline | n_train | 1e-1 | 1e-2 | 1e-3 | 1e-4 |
|---|---|---|---|---|---|---|
| gauss | plugin_gauss | 1000 | +0.94 (+0.92 to +0.97) | +1.90 (+1.86 to +1.94) | +2.87 (+2.82 to +2.94) | +3.90 (+3.81 to +3.99) |
| gauss | plugin_gauss | 10000 | +0.09 (+0.08 to +0.10) | +0.31 (+0.28 to +0.35) | +0.66 (+0.61 to +0.73) | +1.15 (+1.06 to +1.25) |
| gauss | plugin_gauss | 100000 | -0.01 (-0.01) | +0.01 (+0.00 to +0.02) | +0.07 (+0.06 to +0.10) | +0.20 (+0.16 to +0.25) |
| k2 | plugin_compound | 1000 | +0.80 (+0.77 to +0.84) | +1.70 (+1.65 to +1.76) | +2.62 (+2.54 to +2.71) | +3.52 (+3.42 to +3.64) |
| k2 | plugin_compound | 10000 | +0.15 (+0.15 to +0.16) | +0.52 (+0.50 to +0.53) | +1.00 (+0.96 to +1.03) | +1.56 (+1.50 to +1.62) |
| k2 | plugin_compound | 100000 | +0.04 (+0.04) | +0.07 (+0.06 to +0.08) | -0.01 (-0.03 to +0.01) | -0.20 (-0.24 to -0.16) |
| k05 | plugin_compound | 1000 | +0.69 (+0.67 to +0.71) | +1.58 (+1.53 to +1.64) | +2.50 (+2.42 to +2.59) | +3.43 (+3.31 to +3.56) |
| k05 | plugin_compound | 10000 | +0.18 (+0.17 to +0.18) | +0.63 (+0.62 to +0.64) | +1.22 (+1.19 to +1.24) | +1.88 (+1.84 to +1.92) |
| k05 | plugin_compound | 100000 | +0.03 (+0.03 to +0.04) | +0.13 (+0.12 to +0.14) | +0.27 (+0.24 to +0.31) | +0.42 (+0.37 to +0.48) |

In Gaussian clutter the plug-in detector follows the oracle row from 10,000 vectors on, as the `plugin_exact` row predicts. At 100,000 vectors the learned detector measures 0.98, 1.03, 1.16 and 1.41 times the nominal rate at 1e-1, 1e-2, 1e-3 and 1e-4. On the same test stream its excess over the plug-in is +0.07 in log10 at 1e-3 and +0.20 at 1e-4, so it gives 1.2 and 1.6 times the false alarms of the plug-in. At 10,000 vectors the learned ratios are 1.23, 2.09, 4.64 and 12.8. At 1,000 vectors the 32,000-step flow has overfit its training set, with a held-out loss far above the optimum (E2), and the ratios run from 8.46 to 6754.

In K-distributed clutter of shape 2 the Gaussian plug-in measures 2.08, 10.6, 60.3 and 363 times nominal from 10,000 vectors on, because its threshold assumes the wrong law. The compound plug-in knows the family and measures 0.99, 0.99, 1.00 and 1.04 at 100,000 vectors. The learned detector knows neither the family nor the covariance and measures 1.09, 1.17, 0.97 and 0.66. Its rate is off by a factor of 1.03 at 1e-3 and 1.5 at 1e-4, against 60 and 363 for the Gaussian plug-in, and at 1e-4 it is below nominal, so the learned tail is lighter than the clutter tail.

At shape 0.5 the Gaussian plug-in measures 2.16, 15.2, 115 and 905 at 100,000 vectors, the compound plug-in 1.01, 1.00, 0.99 and 0.97, and the learned detector 1.09, 1.35, 1.86 and 2.60. The excess of the learned detector over the compound plug-in is +0.27 in log10 at 1e-3 and +0.42 at 1e-4, against -0.01 and -0.20 at shape 2. At 10,000 vectors the learned ratios at shape 0.5 are 1.49, 4.22, 16.1 and 73.3.

In every model the learned error shrinks with the training size and, at 1,000 and 10,000 vectors, grows with the depth of the tail. At 100,000 vectors it still grows with the depth in Gaussian clutter and at shape 0.5, while at shape 2 the ratio crosses 1 between 1e-2 and 1e-3, with 1.17, 0.97 and 0.66 at 1e-2, 1e-3 and 1e-4. No learned cell has more than 2 of 5 seeds whose interval contains the nominal rate. At 100,000 vectors the plug-in with the right family has 5 of 5 at 1e-3 and 1e-4 in all three models.

Integration. RK4 with 16 steps matches a 64-step solution to a median relative error of 1e-4 to 2e-4 in the squared norm for 10,000 and 100,000 training vectors. The counts at 1e-3 on 100,000 test vectors differ by at most 6 of about 200 (shape 0.5, 100,000 training vectors: 194 against 200). With 8 steps, as in E2 to E6, the counts at 1e-3 for 100,000 training vectors are 131 against 132 (Gaussian), 93 against 91 (shape 2) and 191 against 200 (shape 0.5). The 1,000-vector flows are rougher, with a largest tail error of 0.1 at 16 steps. The full table is in `results/tables/tables.md`.

![E1 calibration](results/fig_e1_calibration.png)

The figure shows the mean over seeds with the range as a bar. Solid lines are the learned detector at each training size, and the grey dashed and black dotted lines are the two plug-in detectors at the largest size.

### E2 training budget

Protocol: the same 45 flows at eight checkpoints from 250 to 32,000 steps, 200,000 test vectors per checkpoint (a rate of 1e-4 rests on about 20 counts) and RK4 with 8 steps. Validation vectors, 50,000 per model, give the held-out flow-matching loss. For each run the table keeps the checkpoint with the lowest validation loss, a rule that uses clutter only and no false-alarm counts, and its last column lists the checkpoint each seed picked. Every checkpoint is tabulated in `results/tables/tables.md`.

**E2 checkpoint of the lowest validation loss**

| model | n_train | 1e-1 | 1e-2 | 1e-3 | 1e-4 | steps picked per seed |
|---|---|---|---|---|---|---|
| gauss | 1000 | 2.09 (1.89 to 2.33) 0/5 | 5.33 (4.39 to 6.61) 0/5 | 15.5 (11.7 to 20.7) 0/5 | 51.5 (34.6 to 73.2) 0/5 | 2000 2000 2000 2000 2000 |
| gauss | 10000 | 1.15 (1.12 to 1.20) 0/5 | 1.50 (1.34 to 1.80) 0/5 | 2.31 (1.77 to 3.26) 0/5 | 4.00 (2.60 to 7.00) 0/5 | 8000 8000 8000 16000 16000 |
| gauss | 100000 | 0.99 (0.98 to 1.01) 4/5 | 1.01 (0.98 to 1.06) 4/5 | 1.16 (1.04 to 1.27) 1/5 | 1.44 (1.20 to 1.65) 2/5 | 32000 32000 32000 32000 32000 |
| k2 | 1000 | 2.75 (2.58 to 2.93) 0/5 | 11.7 (10.6 to 12.7) 0/5 | 54.6 (48.2 to 60.5) 0/5 | 274 (238 to 312) 0/5 | 2000 2000 2000 2000 2000 |
| k2 | 10000 | 1.33 (1.29 to 1.37) 0/5 | 2.21 (2.09 to 2.34) 0/5 | 3.55 (3.08 to 3.87) 0/5 | 5.81 (5.15 to 6.90) 0/5 | 16000 16000 16000 16000 16000 |
| k2 | 100000 | 1.09 (1.09 to 1.10) 0/5 | 1.17 (1.12 to 1.23) 0/5 | 0.96 (0.90 to 1.06) 5/5 | 0.59 (0.30 to 0.75) 3/5 | 32000 32000 32000 32000 32000 |
| k05 | 1000 | 2.85 (2.65 to 3.12) 0/5 | 14.7 (13.5 to 16.6) 0/5 | 82.6 (74.7 to 95.9) 0/5 | 495 (436 to 587) 0/5 | 1000 1000 1000 1000 2000 |
| k05 | 10000 | 1.41 (1.40 to 1.43) 0/5 | 2.96 (2.86 to 3.04) 0/5 | 7.33 (6.17 to 8.04) 0/5 | 19.6 (14.9 to 23.3) 0/5 | 16000 16000 16000 16000 16000 |
| k05 | 100000 | 1.08 (1.07 to 1.09) 0/5 | 1.35 (1.32 to 1.38) 0/5 | 1.89 (1.63 to 2.15) 0/5 | 2.60 (1.90 to 3.15) 0/5 | 32000 32000 32000 32000 32000 |

Gaussian clutter. At 1,000 vectors the calibration error at 1e-3 is smallest after 500 steps (+0.89 in log10, a factor 7.8) and rises at every later checkpoint, to +2.87 after 32,000 steps. The held-out loss is lowest at 2,000 steps. At 10,000 vectors the error is smallest at 8,000 steps (+0.31, a factor 2.0) and rises to +0.65 after 32,000 steps, while the mean loss is lowest at 16,000 steps. At 100,000 vectors the error is +0.08 at 8,000 steps, +0.04 at 16,000 steps and +0.06 at 32,000 steps, where the loss is lowest. The checkpoint chosen by the loss measures 15.5, 2.31 and 1.16 times nominal at 1e-3 for 1,000, 10,000 and 100,000 vectors, against 717, 4.64 and 1.16 at 32,000 steps in E1.

K-distributed clutter of shape 2. At 10,000 vectors the error at 1e-3 is smallest at 8,000 steps (+0.36, a factor 2.3) and the loss picks 16,000 steps, which measure 3.55 times nominal. At 100,000 vectors the error at 1e-3 stays within 0.08 from 8,000 steps on, and the checkpoint picked by the loss, 32,000 steps, measures 0.96 times nominal with all five seeds covering. On about 20 counts, the rate at 1e-4 falls below nominal as training goes on, from +0.05 in log10 at 8,000 steps to -0.23 at 32,000 steps, in line with the lighter learned tail seen in E1. The Spearman correlation of loss and error is 0.97 over the 120 flow and checkpoint pairs.

K-distributed clutter of shape 0.5. At 10,000 vectors the error at 1e-3 is smallest at 8,000 steps (+0.69, a factor 4.9) and the loss picks 16,000 steps, which measure 7.33 times nominal. At 100,000 vectors the error stops improving after 16,000 steps (+0.27 at 16,000 and +0.28 at 32,000), and the checkpoint picked by the loss, 32,000 steps, measures 1.89 and 2.60 times nominal at 1e-3 and 1e-4.

Across the three models the best checkpoint at 1e-3 comes after 500 to 1,000 steps for 1,000 vectors and after 8,000 steps for 10,000 vectors, and between 8,000 and 32,000 steps for 100,000 vectors. The useful budget grows with the sample size and steps beyond it raise the error. The held-out loss has a Spearman correlation of 0.91, 0.97 and 0.97 (Gaussian, shape 2, shape 0.5) with the mean absolute log ratio over the 120 flow and checkpoint pairs of each model, so it ranks flows and checkpoints well. Its minimum is not the calibration minimum. At 100,000 vectors in Gaussian clutter the loss keeps falling from 16,000 to 32,000 steps while the error at 1e-4 grows from +0.10 to +0.16. At 10,000 vectors in K clutter it picks 16,000 steps where the error is smallest at 8,000. It cannot replace a count on held-out clutter.

![E2 budget](results/fig_e2_budget.png)

![E2 loss against error](results/fig_e2_loss_vs_error.png)

The first figure plots the mean log10 ratio at 1e-3 against the steps, with a star at the checkpoint of lowest mean loss. The second plots every flow and checkpoint, with the loss above its floor on the horizontal axis; the floor is the closed-form optimum for the Gaussian model and the lowest loss seen for the K models.

### E3 detection power

Protocol: flows at 32,000 steps with training sizes 10,000 and 100,000, five seeds. Every detector gets its threshold from 400,000 clutter-only vectors at the measured false-alarm rate, so calibration error does not enter and the table compares how well each statistic ranks targets above clutter. A target with a known steering vector and a uniform random phase is added to the same 50,000 clutter vectors at each SNR. `oracle_mf` and `oracle_nmf` are coherent matched filters with the exact covariance, a reference for a detector that knows the steering vector. The three energy detectors use no steering vector. `learned_energy` is the squared norm in the reference space. The tables give the detection probability at a measured false-alarm rate of 1e-3 for 100,000 training vectors, and the partial area under the ROC curve up to a rate of 1e-2, divided by 1e-2, at 8 and 12 dB; the other sizes are in `results/tables/tables.md`.

**E3 gauss n_train=100000: Pd at measured Pfa 0.001**

| detector | 0 dB | 4 dB | 8 dB | 12 dB | 16 dB | 20 dB | 24 dB | pAUC at 8 dB | pAUC at 12 dB |
|---|---|---|---|---|---|---|---|---|---|
| learned_energy | 0.004 | 0.018 | 0.142 | 0.765 | 1.000 | 1.000 | 1.000 | 0.249 | 0.850 |
| oracle_energy | 0.004 | 0.017 | 0.130 | 0.742 | 1.000 | 1.000 | 1.000 | 0.236 | 0.836 |
| oracle_mf | 0.019 | 0.099 | 0.502 | 0.979 | 1.000 | 1.000 | 1.000 | 0.645 | 0.988 |
| oracle_nmf | 0.009 | 0.039 | 0.216 | 0.762 | 0.999 | 1.000 | 1.000 | 0.404 | 0.884 |
| plugin_energy | 0.004 | 0.017 | 0.130 | 0.743 | 1.000 | 1.000 | 1.000 | 0.237 | 0.837 |
| plugin_mf | 0.019 | 0.099 | 0.502 | 0.979 | 1.000 | 1.000 | 1.000 | 0.645 | 0.988 |
| plugin_nmf | 0.009 | 0.039 | 0.216 | 0.762 | 0.999 | 1.000 | 1.000 | 0.404 | 0.884 |

**E3 k2 n_train=100000: Pd at measured Pfa 0.001**

| detector | 0 dB | 4 dB | 8 dB | 12 dB | 16 dB | 20 dB | 24 dB | pAUC at 8 dB | pAUC at 12 dB |
|---|---|---|---|---|---|---|---|---|---|
| learned_energy | 0.001 | 0.002 | 0.003 | 0.014 | 0.279 | 1.000 | 1.000 | 0.016 | 0.070 |
| oracle_energy | 0.002 | 0.002 | 0.004 | 0.018 | 0.373 | 1.000 | 1.000 | 0.018 | 0.079 |
| oracle_mf | 0.004 | 0.012 | 0.087 | 0.797 | 0.999 | 1.000 | 1.000 | 0.284 | 0.904 |
| oracle_nmf | 0.039 | 0.137 | 0.384 | 0.747 | 0.966 | 0.999 | 1.000 | 0.528 | 0.844 |
| plugin_energy | 0.002 | 0.002 | 0.004 | 0.018 | 0.370 | 1.000 | 1.000 | 0.018 | 0.079 |
| plugin_mf | 0.004 | 0.012 | 0.087 | 0.796 | 0.999 | 1.000 | 1.000 | 0.284 | 0.903 |
| plugin_nmf | 0.039 | 0.137 | 0.383 | 0.746 | 0.966 | 0.999 | 1.000 | 0.528 | 0.844 |

**E3 k05 n_train=100000: Pd at measured Pfa 0.001**

| detector | 0 dB | 4 dB | 8 dB | 12 dB | 16 dB | 20 dB | 24 dB | pAUC at 8 dB | pAUC at 12 dB |
|---|---|---|---|---|---|---|---|---|---|
| learned_energy | 0.001 | 0.001 | 0.002 | 0.002 | 0.015 | 0.775 | 1.000 | 0.007 | 0.015 |
| oracle_energy | 0.001 | 0.001 | 0.002 | 0.003 | 0.012 | 0.438 | 1.000 | 0.008 | 0.015 |
| oracle_mf | 0.002 | 0.003 | 0.010 | 0.087 | 0.976 | 1.000 | 1.000 | 0.057 | 0.601 |
| oracle_nmf | 0.264 | 0.402 | 0.581 | 0.774 | 0.929 | 0.991 | 1.000 | 0.660 | 0.838 |
| plugin_energy | 0.001 | 0.001 | 0.002 | 0.003 | 0.012 | 0.447 | 1.000 | 0.008 | 0.015 |
| plugin_mf | 0.001 | 0.003 | 0.010 | 0.086 | 0.976 | 1.000 | 1.000 | 0.057 | 0.601 |
| plugin_nmf | 0.264 | 0.402 | 0.580 | 0.774 | 0.929 | 0.991 | 1.000 | 0.660 | 0.838 |

**E3 oracle Pd against the closed form in Gaussian clutter**

| detector | false-alarm rate | largest absolute gap |
|---|---|---|
| oracle_energy | 0.001 | 0.0066 |
| oracle_energy | 0.01 | 0.0045 |
| oracle_mf | 0.001 | 0.0117 |
| oracle_mf | 0.01 | 0.0027 |

In Gaussian clutter with 100,000 training vectors the three energy detectors have close power at a measured rate of 1e-3: 0.142 for `learned_energy`, 0.130 for `oracle_energy` and 0.130 for `plugin_energy` at 8 dB, and 0.765, 0.742 and 0.743 at 12 dB. With 10,000 training vectors `learned_energy` falls to 0.102 and 0.661. The matched filter reaches 0.502 at 8 dB and 0.979 at 12 dB, and its normalised version 0.216 and 0.762.

In K clutter of shape 2 the energy detectors are weak at this rate, with 0.014 for `learned_energy` and 0.018 for `oracle_energy` at 12 dB, and at 16 dB `learned_energy` has 0.279 against 0.373. The normalised matched filter leads up to 8 dB (0.384 against 0.087 for the matched filter) and the matched filter leads from 12 dB. At shape 0.5 `learned_energy` is above `oracle_energy` at 20 dB (0.775 against 0.438), and the normalised matched filter reaches 0.581 at 8 dB where the matched filter has 0.010.

The learned energy ranks targets about as well as the exact energy in Gaussian clutter at 100,000 vectors and differs from it in K clutter, in both directions. The oracle detectors agree with the closed forms in Gaussian clutter to within 0.012, with 400,000 clutter vectors fixing each threshold.

![E3 power](results/fig_e3_power.png)

The figure shows the detection probability at a measured false-alarm rate of 1e-3 against the SNR for 100,000 training vectors; `plugin_energy` and `oracle_energy` overlap.

### E4 contaminated windows and shifted scenes

Protocol: the same flows. A window has 16 cells and two of them carry a target of 8, 12 or 16 dB or a power outlier four times the clutter power; the score of a window is the largest cell statistic, 2,000 windows per case. A scene has 64 cells and its score is the Kolmogorov-Smirnov distance of the cell statistics to the reference law of the detector; the shifted scenes change the correlation to 0.7 or 0.9 or the texture shape. The table gives the AUROC of the clean case against each contaminated or shifted case, 500 scenes per case, for 100,000 training vectors.

**E4 gauss n_train=100000: AUROC**

| detector | patch: target_8db | patch: target_12db | patch: target_16db | patch: power_x4 | scene: rho_0.7 | scene: rho_0.9 | scene: texture_k05 | scene: texture_k2 |
|---|---|---|---|---|---|---|---|---|
| learned_energy | 0.824 | 0.995 | 1.000 | 0.998 | 1.000 | 1.000 | 1.000 | 0.999 |
| oracle_energy | 0.817 | 0.994 | 1.000 | 0.999 | 1.000 | 1.000 | 1.000 | 0.999 |
| plugin_energy | 0.818 | 0.994 | 1.000 | 0.999 | 1.000 | 1.000 | 1.000 | 0.999 |
| oracle_mf | 0.971 | 1.000 | 1.000 |  |  |  |  |  |

**E4 k2 n_train=100000: AUROC**

| detector | patch: target_8db | patch: target_12db | patch: target_16db | patch: power_x4 | scene: rho_0.7 | scene: rho_0.9 | scene: texture_gauss | scene: texture_k05 |
|---|---|---|---|---|---|---|---|---|
| learned_energy | 0.551 | 0.732 | 0.977 | 0.826 | 0.985 | 1.000 | 0.993 | 0.999 |
| oracle_energy | 0.554 | 0.735 | 0.985 | 0.836 | 0.942 | 0.997 | 1.000 | 0.999 |
| plugin_energy | 0.554 | 0.734 | 0.985 | 0.836 | 0.429 | 0.998 | 0.001 | 0.993 |
| oracle_mf | 0.896 | 0.995 | 1.000 |  |  |  |  |  |

**E4 k05 n_train=100000: AUROC**

| detector | patch: target_8db | patch: target_12db | patch: target_16db | patch: power_x4 | scene: rho_0.7 | scene: rho_0.9 | scene: texture_gauss | scene: texture_k2 |
|---|---|---|---|---|---|---|---|---|
| learned_energy | 0.506 | 0.573 | 0.857 | 0.659 | 0.863 | 0.997 | 0.999 | 0.893 |
| oracle_energy | 0.513 | 0.563 | 0.793 | 0.674 | 0.720 | 0.873 | 1.000 | 1.000 |
| plugin_energy | 0.513 | 0.563 | 0.794 | 0.674 | 0.211 | 0.912 | 0.000 | 0.007 |
| oracle_mf | 0.770 | 0.957 | 0.998 |  |  |  |  |  |

Patches. In Gaussian clutter with 100,000 training vectors the three energy detectors are within 0.007 of each other, with 0.824 for `learned_energy`, 0.817 for `oracle_energy` and 0.818 for `plugin_energy` at 8 dB. In K clutter of shape 2 `learned_energy` is below the exact energy by up to 0.010 (0.826 against 0.836 for the power outlier). At shape 0.5 it is above it at 16 dB (0.857 against 0.793) and below it for the outlier (0.659 against 0.674). With 10,000 vectors the gap at shape 2 reaches 0.037 (0.948 against 0.985 at 16 dB). The matched filter is far ahead at 8 dB, with 0.971, 0.896 and 0.770 for the three models.

Scenes. In Gaussian clutter every detector has an AUROC of at least 0.999 for the four shifts. In K clutter the Gaussian plug-in reaches 0.429 and 0.001 at shape 2 (covariance shift to 0.7 and a Gaussian texture) and 0.211 and 0.000 at shape 0.5, because its nominal scenes already sit far from its reference law. `learned_energy` has 0.985 and 0.993 at shape 2 and 0.863 and 0.999 at shape 0.5, against 0.942 and 1.000 at shape 2 and 0.720 and 1.000 at shape 0.5 for `oracle_energy`.

### E5 density

Protocol: flows at 4,000 and 32,000 steps with training sizes 10,000 and 100,000, five seeds, Gaussian clutter and K clutter of shape 2. The error is the Kullback-Leibler divergence in nats from the exact clutter law to the learned law, estimated on 20,000 held-out vectors with the change-of-variables log-density. `density` thresholds the negative learned log-density at quantiles of 20,000 samples of the model itself, and `latent` is the reference-space norm of E1.

**E5 density error**

| model | n_train | steps | KL mean (nats) | range over seeds | mean s.e. |
|---|---|---|---|---|---|
| gauss | 10000 | 4000 | 0.056 | 0.045 to 0.062 | 0.002 |
| gauss | 100000 | 4000 | 0.022 | 0.019 to 0.027 | 0.002 |
| k2 | 10000 | 4000 | 0.283 | 0.264 to 0.296 | 0.008 |
| k2 | 100000 | 4000 | 0.231 | 0.221 to 0.235 | 0.007 |
| gauss | 10000 | 32000 | 0.125 | 0.111 to 0.149 | 0.004 |
| gauss | 100000 | 32000 | 0.014 | 0.012 to 0.015 | 0.001 |
| k2 | 10000 | 32000 | 0.276 | 0.254 to 0.291 | 0.007 |
| k2 | 100000 | 32000 | 0.046 | 0.044 to 0.048 | 0.003 |

**E5 steps=32000, measured over nominal: gauss**

| n_train | detector | 1e-1 | 1e-2 | 1e-3 |
|---|---|---|---|---|
| any | oracle | 0.99 (0.99) 5/5 | 0.95 (0.95) 5/5 | 0.75 (0.75) 5/5 |
| 10000 | latent | 1.23 (1.18 to 1.27) 0/5 | 1.94 (1.75 to 2.16) 0/5 | 4.40 (3.55 to 5.30) 0/5 |
| 10000 | density | 1.26 (1.21 to 1.32) 0/5 | 1.95 (1.67 to 2.27) 0/5 | 4.37 (3.70 to 5.05) 0/5 |
| 100000 | latent | 0.98 (0.96 to 0.99) 5/5 | 0.97 (0.94 to 1.01) 5/5 | 1.03 (0.90 to 1.15) 5/5 |
| 100000 | density | 0.99 (0.94 to 1.03) 4/5 | 0.93 (0.84 to 1.02) 4/5 | 0.97 (0.75 to 1.10) 5/5 |

**E5 steps=32000, measured over nominal: k2**

| n_train | detector | 1e-1 | 1e-2 | 1e-3 |
|---|---|---|---|---|
| any | oracle | 1.00 (1.00) 5/5 | 1.02 (1.02) 5/5 | 0.85 (0.85) 5/5 |
| 10000 | latent | 1.44 (1.41 to 1.48) 0/5 | 3.24 (2.90 to 3.40) 0/5 | 9.78 (7.80 to 10.8) 0/5 |
| 10000 | density | 1.35 (1.31 to 1.41) 0/5 | 2.97 (2.56 to 3.18) 0/5 | 7.96 (7.35 to 9.30) 0/5 |
| 100000 | latent | 1.10 (1.10 to 1.11) 0/5 | 1.16 (1.12 to 1.18) 2/5 | 0.99 (0.90 to 1.10) 5/5 |
| 100000 | density | 1.08 (1.05 to 1.12) 0/5 | 1.05 (0.97 to 1.09) 5/5 | 0.61 (0.45 to 0.85) 3/5 |

In Gaussian clutter the divergence from the exact law falls from 0.022 to 0.014 nats between 4,000 and 32,000 steps at 100,000 vectors. At 10,000 vectors it rises from 0.056 to 0.125, so the density error follows the overfitting seen in E2. At 100,000 vectors and 32,000 steps the `latent` statistic measures 0.98, 0.97 and 1.03 times nominal at 1e-1, 1e-2 and 1e-3, and the `density` statistic 0.99, 0.93 and 0.97. The test set has 20,000 vectors, so 1e-3 rests on about 20 counts and the five seeds cannot separate the two statistics. At 10,000 vectors both are far above nominal, with 4.40 and 4.37 at 1e-3.

In K clutter of shape 2 the divergence is larger: 0.283 and 0.231 nats at 4,000 steps for 10,000 and 100,000 vectors, and 0.276 and 0.046 at 32,000 steps. The `density` statistic is closer to nominal than `latent` at 10,000 vectors (7.96 against 9.78 at 1e-3) and at 1e-2 for 100,000 vectors (1.05 against 1.16). At 1e-3 and 100,000 vectors it falls below nominal (0.61 against 0.99), on about 20 counts.

### E6 coupling and width

Protocol: 10,000 training vectors, 8,000 steps, three seeds, 200,000 test vectors, RK4 with 8 steps. `main` is the flow of the grid above with the same size and seed, taken at 8,000 steps. The other variants halve the batch to 256 with independent coupling (`independent_b256`), use the minibatch optimal-transport coupling at batch 256 (`ot_b256`), or widen the hidden layers to 256 (`width_256`). The last column is the flow-matching loss on 50,000 vectors of the test stream, with independent pairing of reference and data for every variant.

**E6 gauss**

| variant | 1e-1 | 1e-2 | 1e-3 | 1e-4 | held-out loss |
|---|---|---|---|---|---|
| main | 1.14 (1.12 to 1.17) 0/3 | 1.42 (1.34 to 1.56) 0/3 | 2.01 (1.77 to 2.48) 0/3 | 2.88 (2.60 to 3.40) 0/3 | 10.0656 |
| independent_b256 | 1.13 (1.11 to 1.15) 0/3 | 1.37 (1.31 to 1.50) 0/3 | 1.90 (1.64 to 2.34) 0/3 | 2.70 (2.10 to 3.30) 0/3 | 10.0702 |
| ot_b256 | 1.26 (1.22 to 1.29) 0/3 | 2.40 (2.19 to 2.62) 0/3 | 5.68 (4.62 to 6.71) 0/3 | 15.9 (12.0 to 20.1) 0/3 | 11.6089 |
| width_256 | 1.13 (1.09 to 1.17) 0/3 | 1.54 (1.40 to 1.70) 0/3 | 2.55 (2.12 to 3.02) 0/3 | 4.80 (3.15 to 6.25) 0/3 | 10.0679 |

**E6 k2**

| variant | 1e-1 | 1e-2 | 1e-3 | 1e-4 | held-out loss |
|---|---|---|---|---|---|
| main | 1.32 (1.27 to 1.34) 0/3 | 1.78 (1.58 to 1.99) 0/3 | 2.20 (1.53 to 2.67) 0/3 | 2.88 (1.85 to 3.55) 0/3 | 9.8389 |
| independent_b256 | 1.34 (1.30 to 1.38) 0/3 | 1.92 (1.79 to 2.03) 0/3 | 2.72 (2.11 to 3.25) 0/3 | 4.05 (2.50 to 5.50) 0/3 | 9.8492 |
| ot_b256 | 1.26 (1.24 to 1.28) 0/3 | 2.05 (1.96 to 2.18) 0/3 | 3.22 (2.84 to 3.78) 0/3 | 5.37 (4.35 to 6.70) 0/3 | 11.3690 |
| width_256 | 1.33 (1.28 to 1.37) 0/3 | 2.43 (2.28 to 2.55) 0/3 | 4.46 (4.23 to 4.71) 0/3 | 8.90 (8.20 to 9.50) 0/3 | 9.8392 |

In Gaussian clutter `main` measures 2.01 and 2.88 times nominal at 1e-3 and 1e-4. Halving the batch with independent coupling gives 1.90 and 2.70, inside the seed range of `main`. Widening to 256 units gives 2.55 and 4.80, a little above the baseline, which agrees with the pilot on the validation stream, although the seed ranges overlap. The optimal-transport coupling is the worst variant, with 5.68 at 1e-3 and 15.9 at 1e-4, and its ranges do not overlap those of `independent_b256`, which has the same batch.

In K clutter of shape 2 `main` measures 2.20 and 2.88. The batch of 256 gives 2.72 and 4.05 and the optimal-transport coupling 3.22 and 5.37, with overlapping seed ranges for the two. The wider network is the worst, with 4.46 and 8.90 and ranges that do not overlap those of `main`.

No variant is a clear improvement on `main` at 1e-3 or 1e-4: the only lower values are those of `independent_b256` in Gaussian clutter, inside the seed range of `main`. The held-out loss does not separate the independent-coupling variants. In K clutter `width_256` has a loss of 9.8392 against 9.8389 for `main`, and a ratio at 1e-4 of 8.90 against 2.88. The 11.6089 and 11.3690 of `ot_b256` are measured with independent pairing, whose minimiser is the independent-coupling field, so they do not rank the optimal-transport flow against the others. Three seeds per variant are few, and a single training size and step count were tried.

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

In Gaussian clutter the learned ratios are 0.97, 0.99, 1.06 and 1.13 at 1e-1, 1e-2, 1e-3 and 1e-4, against 0.98, 1.03, 1.16 and 1.41 at 100,000 vectors. Its excess over the plug-in falls from +0.07 and +0.20 in log10 at 1e-3 and 1e-4 to +0.03 and +0.11, and 2 of 3 seeds cover the nominal rate at 1e-2 and at 1e-4.

In K clutter of shape 2 the ratios are 1.08, 1.14, 0.90 and 0.55, against 1.09, 1.17, 0.97 and 0.66 at 100,000 vectors. The values at 1e-3 and 1e-4 move away from nominal rather than towards it, and the difference with the compound plug-in goes from -0.01 and -0.20 to -0.06 and -0.31. Ten times more training vectors narrow the Gaussian gap and do not bring the shape 2 tail to nominal. With 16 against 64 steps the counts at 1e-3 are 114 against 114 in Gaussian clutter and 87 against 88 at shape 2, so the solver does not explain it. The cause of the lighter tail was not tested.

## What is in the repo

| Path | Content |
|---|---|
| `src/clutter_transport/clutter.py` | clutter models, chunked reproducible streams, target injection |
| `src/clutter_transport/runs.py`, `cli.py` | model registry, named hold-out streams, resumable training runs, option helpers of the scripts |
| `src/clutter_transport/references.py` | exact false-alarm laws of the oracle, the matched filters and the sample-covariance plug-in, and the exact clutter log-density |
| `src/clutter_transport/flow.py` | velocity network, flow matching, RK4 maps, change-of-variables log-density, closed-form Gaussian field |
| `src/clutter_transport/detectors.py`, `calibration.py` | detector statistics, plug-in estimators, exceedance counts for every detector |
| `src/clutter_transport/stats.py`, `summary.py` | Clopper-Pearson and bootstrap intervals, AUROC, the summary rows behind the tables |
| `scripts/` | `pilot_validation.py`, `train_flows.py`, `e1_calibration.py` to `e6_ablation.py` (each takes `--quick` for tiny sizes) and `report.py` |
| `tests/` | unit tests with expected values from closed forms or hand calculations, and a quick run of every script |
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
python scripts/e6_ablation.py --runs-dir runs --out results
python scripts/report.py --results results --figures
```

`runs/` holds the saved weights and is not tracked. The side runs use the same scripts with other options: `--d 16 --models gauss,k2 --n-train 100000 --seeds 0,1,2` for `train_flows.py` and `e1_calibration.py` with `--out results/d16`, and `--models gauss,k2 --n-train 1000000 --seeds 0,1,2` with `--out results/n1e6`. The Makefile has one target per step: `make pilot`, `train`, `e1` to `e6`, `side` and `report`.

## Method notes

Reference-space detector. The inverse flow maps an observation $x$ to $z = F_\theta(x)$ by integrating $\dot x = v_\theta(x, t)$ from $t = 1$ to $t = 0$. If the learned law equals the clutter law, $\|z\|^2 \sim \mathrm{Gamma}(d, 1)$ for every clutter law, and the threshold $\gamma_\alpha = Q^{-1}(d, \alpha)$, with $Q$ the regularised upper incomplete gamma function, gives the false-alarm rate $\alpha$. E1 and E2 measure how far the measured rate is from $\alpha$ when the law is learned.

Oracle. With the covariance known, $T = x^H \Sigma^{-1} x$. In Gaussian clutter $T \sim \mathrm{Gamma}(d, 1)$. In compound Gaussian clutter $P(T > t) = E_\tau\, Q(d, t/\tau)$. For integer $d$ this is the finite sum $\frac{2\nu^\nu}{\Gamma(\nu)} \sum_{k<d} \frac{t^k}{k!} (t/\nu)^{(\nu-k)/2} K_{\nu-k}(2\sqrt{\nu t})$, with $K$ the modified Bessel function of the second kind. The tests compare each law with quadrature and with Monte Carlo counts inside Clopper-Pearson intervals.

Plug-in detectors. They use the zero-mean sample covariance $\hat\Sigma$ of the same $n$ training vectors and the statistic $\hat T = x^H \hat\Sigma^{-1} x$. `plugin_gauss` takes the $\mathrm{Gamma}(d, 1)$ threshold. `plugin_compound` takes the compound-law threshold at a shape $\hat\nu$ solved from $E \log T = \psi(d) + \psi(\nu) - \log \nu$, so it knows the family of the clutter. In Gaussian clutter the mean false-alarm rate of `plugin_gauss` over training draws is exact, $P(\hat T > \eta) = I_{n/(n+\eta)}(n - d + 1, d)$ with $I$ the regularised incomplete beta function; the row `plugin_exact` prints it.

Matched filters. For a steering vector $p$, $\mathrm{MF} = |p^H \Sigma^{-1} x|^2 / (p^H \Sigma^{-1} p)$ and $\mathrm{NMF} = \mathrm{MF} / T$. In Gaussian clutter $P(\mathrm{MF} > \eta) = e^{-\eta}$, and $P(\mathrm{NMF} > \eta) = (1 - \eta)^{d-1}$ for every texture. A target of output SNR $|a|^2\, p^H \Sigma^{-1} p$ is added with a uniform random phase.

Intervals. Every empirical rate carries the 95 percent Clopper-Pearson interval of its count. A seed counts as covering the nominal rate when that interval contains it.

Paired difference. For each seed the learned and the plug-in counts on the same test stream give $\log_{10} \frac{c + 0.5}{n_\mathrm{test}\, \alpha}$, and the table shows the mean difference over seeds with a 2,000-resample percentile bootstrap interval. With five seeds that interval is a rough guide.

Density. The model log-density is $\log \mathcal{N}(z) - \int_0^1 \operatorname{div} v_\theta\, dt$ along the same RK4 path, with the exact trace of the Jacobian. The test sets of E5 are smaller because the trace costs one backward pass per coordinate.

Coupling. The default draws the reference sample of each pair independently of the data sample. The `ot` variant of E6 reorders the reference batch by the minimum-cost assignment on the squared Euclidean distance, computed with the Hungarian algorithm for every batch.

## Limits

- The data are synthetic: one Toeplitz covariance with $\rho = 0.8$, eight cells in the main grid and sixteen in one side run, two K-distributed shapes and a point target with a known steering vector. Nothing here uses measured returns.
- The E1 test stream holds 2,000,000 vectors per model, so a rate of 1e-4 rests on about 200 counts. Levels below 1e-4 are out of scope: a rate of 1e-5 would rest on about 20 counts on this stream. E2 uses the first 200,000 vectors, so 1e-4 rests on about 20 counts there.
- The main grid has five seeds per cell and the side runs have three. All seeds are scored on the same held-out stream, so the spread over seeds leaves out the sampling noise of that stream, and the oracle rows repeat the same counts for every seed.
- One architecture, one optimiser setting and one solver. The learning rate and the width were chosen in `scripts/pilot_validation.py` on one validation seed. There is no Student-t clutter and no rectified-flow second stage, and the coupling is independent except in the optimal-transport variant of E6.
- The shift cases of E4 are independent cells with a changed covariance or texture, not a simulated scene. The plug-in detectors use the zero-mean sample covariance, with no shrinkage and no other estimator.
- E2 to E6 use 8 RK4 steps. In the E1 integration check this changes the counts at 1e-3 by up to 4.5 percent for the flows of 100,000 vectors, and by more for the 1,000-vector flows.

## License

Apache License 2.0, see `LICENSE`.
