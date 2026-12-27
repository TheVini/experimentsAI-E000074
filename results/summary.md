Test set (10k), 10 seeds per arm, mean +- std. ECE in points (equal-mass, 15 bins), NLL in nats, Brier summed over classes; `ts` = after temperature scaling fitted on the 5k calibration partition (exploratory); Temp. > 1 means overconfident before scaling

| Head | Acc. (%) | ECE | NLL | Brier | ECE ts | NLL ts | Train acc. | Temp. | Head params | s / run | Diverged | Tuning best val / median val |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 89.01 +- 0.24 | 3.82 +- 0.16 | 0.351 +- 0.006 | 0.164 +- 0.002 | 0.64 +- 0.08 | 0.324 +- 0.004 | 96.8 | 1.40 | 99840 | 60 | 0 | 89.55 / 87.89 |
| dense_tern | 89.19 +- 0.12 | 3.64 +- 0.16 | 0.344 +- 0.008 | 0.161 +- 0.002 | 0.60 +- 0.14 | 0.320 +- 0.006 | 96.4 | 1.37 | 99840 | 60 | 0 | 89.27 / 88.45 |
| wht2 | 87.76 +- 0.12 | 3.68 +- 0.24 | 0.381 +- 0.006 | 0.181 +- 0.002 | 0.67 +- 0.18 | 0.359 +- 0.004 | 94.9 | 1.35 | 3072 | 62 | 0 | 88.11 / 85.57 |
| wht2_tern | 87.66 +- 0.28 | 3.93 +- 0.26 | 0.393 +- 0.010 | 0.183 +- 0.004 | 0.71 +- 0.25 | 0.366 +- 0.007 | 94.3 | 1.37 | 3072 | 64 | 0 | 87.59 / 86.11 |

Confirmatory contrasts (Holm over 3): ECE(X) - ECE(dense) equivalent to 0 within +-1.0 points (TOST)

| Contrast | Estimate [95% CI] (points) | 90% CI | p (TOST) | p (Holm) | Equivalent? |
|---|---|---|---|---|---|
| ECE(wht2) - ECE(dense) | -0.14 [-0.33, +0.06] | [-0.30, +0.02] | 4.06e-08 | 8.12e-08 | yes |
| ECE(dense_tern) - ECE(dense) | -0.18 [-0.33, -0.03] | [-0.30, -0.06] | 4.361e-10 | 1.308e-09 | yes |
| ECE(wht2_tern) - ECE(dense) | +0.11 [-0.09, +0.31] | [-0.06, +0.28] | 6.5e-08 | 8.12e-08 | yes |

H1 (all three equivalences shown): **supported**

Exploratory (uncorrected): difference to `dense` in each metric, estimate [95% CI]

| Head | acc | ece | nll | brier | ece_ts | temperature |
|---|---|---|---|---|---|---|
| wht2 | -1.25 [-1.43, -1.07] | -0.14 [-0.33, +0.06] | +0.03 [+0.03, +0.04] | +0.02 [+0.01, +0.02] | +0.04 [-0.10, +0.17] | -0.05 [-0.07, -0.04] |
| dense_tern | +0.17 [-0.01, +0.36] | -0.18 [-0.33, -0.03] | -0.01 [-0.01, +0.00] | -0.00 [-0.00, -0.00] | -0.04 [-0.15, +0.07] | -0.03 [-0.04, -0.02] |
| wht2_tern | -1.36 [-1.60, -1.11] | +0.11 [-0.09, +0.31] | +0.04 [+0.03, +0.05] | +0.02 [+0.02, +0.02] | +0.07 [-0.11, +0.26] | -0.03 [-0.05, -0.01] |
