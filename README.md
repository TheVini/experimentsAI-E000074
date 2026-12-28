# E000074 — Calibration of alternative heads (Walsh-Hadamard, ternary dense, ternary Walsh-Hadamard) against the dense head on CIFAR-10

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000074 |
| Techniques | Walsh-Hadamard (ACDC-style) head, absmean ternary weights (BitNet b1.58), expected calibration error (equal-mass bins), equivalence test (TOST), independent tuning draws per arm, same-length tuning |
| References | [1], [2], [3] |
| Pros / cons | + Pre-registered thresholds and full protocol: four arms each tuned with 12 independent trials of 3 tuning seeds at the final length, 10 final seeds, equivalence tested with TOST and Holm over three contrasts; margin of 1.0 point stated before the run; Shows that replacing a 99 840-weight dense head by a 3 072-entry Walsh-Hadamard head, or by ternary weights, leaves the ECE within 0.2 points of the dense head, with narrow intervals (about +-0.2 points); Reports NLL, Brier, fitted temperature and ECE after temperature scaling next to ECE, which shows that the equal ECE hides a worse probability estimate for the Walsh-Hadamard heads / − Only the head varies on a full-precision trunk and the model is a small CNN on one dataset; no claim about other trunks, larger heads, other datasets or the hyperbolic and max-plus heads; Each arm was tuned for accuracy and the selected learning rate and weight decay differ strongly (weight decay 2e-5 to 0.049), so an ECE difference mixes the head with its tuned configuration; calibration was never tuned; The margin of 1.0 point is a judgement against ECE values of about 4 points; it is wide enough to hide differences that matter in applications, and ECE can be low without good per-bin reliability |
| Potential benefits | Evidence that a very small Walsh-Hadamard or ternary classification head does not make a CIFAR-10 CNN worse calibrated as measured by ECE (equal within 0.2 points), while it does cost 1.3 pp of accuracy and some NLL, which helps to choose heads for low-memory models |
| Processing time | 03:10:21 |
| Conclusion | H1 is supported, against my expectation of about 20%: on CIFAR-10 with a shared full-precision CNN trunk, the equal-mass ECE (15 bins, as trained) of the Walsh-Hadamard head (wht2), the ternary dense head (dense_tern) and the ternary Walsh-Hadamard head (wht2_tern) is equivalent to that of the dense head within +-1.0 point, with 10 seeds per arm and each arm tuned with 12 independent trials of 3 tuning seeds: differences -0.14 [-0.33, +0.06], -0.18 [-0.33, -0.03] and +0.11 [-0.09, +0.31] points (TOST Holm p <= 8e-8 for all three; dense ECE 3.82 +- 0.16). Equivalence is confirmed for calibration but not for accuracy: the Walsh-Hadamard heads are 1.25 pp (wht2) and 1.36 pp (wht2_tern) less accurate than the dense head (89.01%), and their NLL and Brier score are worse (+0.03 to +0.04 nats), so the equal ECE comes with a worse probability estimate; every arm is overconfident before temperature scaling (fitted temperature 1.35 to 1.40) and after it the ECE of all four is 0.6 to 0.7 points. Limits: the tuned learning rates and weight decays differ strongly between arms (weight decay from 2e-5 to 0.049), so each arm's ECE mixes the head with its configuration; calibration was not tuned; one small CNN with a full-precision trunk, one dataset; the hyperbolic and max-plus heads of the queue entry are not included. |
| Concluded on | 2026-12-27 |
| Fields that may benefit | image classification, low-bit neural networks, calibration |
| Relevance at conclusion | 2.30N 2 · E 3 · R 3 · T 1.25 · A 1.5 · C 2.5 |
| Relevance at last commit | 2.30N 2 · E 3 · R 3 · T 1.25 · A 1.5 · C 2.5 |
| DOI (Zenodo) | [10.5281/zenodo.25701658](https://doi.org/10.5281/zenodo.25701658) (all versions); v1.0.0: [10.5281/zenodo.25701659](https://doi.org/10.5281/zenodo.25701659) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000074](https://huggingface.co/datasets/Vigomba/experimentsAI-E000074) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-27 · ERS at conclusion: 2.30 · ERS at last commit: 2.30 · Total processing time: 03:10:20 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · Queue of 2026-12-23 (completing the count) · Plan pre-registered by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000074` before the first tuning run. `derived_from`: E000013.

## 1. Intention and hypothesis

E000013 compared a dense head with ternary and Walsh-Hadamard (WHT) heads on accuracy; a head that is cheaper in parameters or bits may still be less (or more) trustworthy in its confidence. Restricting the adaptation space acted as a regulariser that lowered ECE in LoRA-adapted language models [1], and the smallest models in a tiny-network study had the lowest ECE, which the authors attribute to a global match of mean confidence and accuracy rather than to good per-bin reliability [2]. The two searches of 2026-12-27 found no calibration study of Walsh-Hadamard or ternary classification heads. E000082 showed that, on the same kind of CNN, the ternary network without a regulariser was better calibrated than the dense one (ECE 2.98 against 4.44), which is a reason to expect differences larger than 1 point here.

- **Data and models:** CIFAR-10 (50 000 training and 10 000 test images, per-channel normalisation, flip-and-crop augmentation); the full-precision trunk of E000013 (conv 64-64-128-128 with batch norm and max-pooling, global average pooling), a 2-layer head of width 256 (`layer -> batch norm -> ReLU`) and a full-precision linear classifier. Head arms: `dense` (full precision), `dense_tern` (absmean ternary weights, STE), `wht2` (`D3 H D2 H D1` with fixed orthonormal Hadamard H and full-precision diagonals, 768 entries per layer), `wht2_tern` (ternary diagonals). Training: AdamW, one-cycle schedule (15% warm-up), batch 256, bf16 autocast, 30 epochs.
- **Tuning (equal budget per arm, same length as the final run):** 12 independent random-search trials per arm (own random stream; lr log-U[3e-4, 1e-2], weight decay log-U[1e-5, 0.1], head-initialization multiplier log-U[0.1, 3]), each trained for 30 epochs with 3 tuning seeds (1000, 1001, 1002) on the fixed 45 000/5 000 split (permutation seed 12345); score = mean validation ACCURACY; calibration is never tuned. 4 x 12 x 3 = 144 tuning runs.
- **Final runs:** 10 seeds per arm (0 to 9), 30 epochs, trained on the same 45 000 images; the 5 000-image hold-out is the calibration partition (used only to fit a temperature, exploratory); the test set has 10 000 images; 40 final runs. A diverged run is scored at chance accuracy and a missing calibration, and counted.
- **Metrics:** ECE with 15 equal-mass bins in percentage points (primary), NLL, Brier (summed over the 10 classes), accuracy, fitted temperature, ECE after temperature scaling.
- **Confirmatory (Holm over 3):** for X in {wht2, dense_tern, wht2_tern}: ECE(X) - ECE(dense) is equivalent to 0 within +-1.0 point (two one-sided Welch-Satterthwaite tests, alpha 0.05, p = the larger one-sided p). **H1** = all three equivalences shown. The margin of 1.0 point is the one I judge as small against ECE values of 3 to 5 points; it is stated here before any run.
- **Exploratory (uncorrected):** the differences to the dense head in accuracy, ECE, NLL, Brier, temperature and ECE after temperature scaling with 95% intervals; train accuracy; direction of miscalibration (temperature above or below 1).
- **Adaptation of the queue entry:** the queue entry also names a hyperbolic and a max-plus head; they need their own architectures and tuned settings (E000057, E000040) and are left for a later experiment; the four arms of E000013 are used here (logged in the approval log of the queue).
- **Expectation written before the run:** the dense head (about 98 000 weights) overfits most (train accuracy about 97%) and I expect the dense ECE of about 4 to 5 points and temperature about 1.5 (as in E000082); the WHT heads with 768 entries per layer fit less and I expect lower ECE (about 2 to 4); a ternary dense head about 3. All three differences within +-1.0 point is unlikely: I put H1 at about 20%, with the likeliest failure that at least one of the WHT heads differs by more than 1 point.
- **Disclosure:** the analysis was tested on synthetic data; after the pre-registration commit and before any tuning or final run I ran a 2-epoch test of each arm with one fixed untuned configuration (logged, not used for any decision); I know the E000082 results.
- **Literature (two real searches, 2026-12-27):** calibration of Walsh-Hadamard or low-rank structured layers and parameter-efficient heads [1]; calibration against model size and quantization of the classifier [2]; no study of the calibration of WHT or ternary heads was found.

## 2. Methodology

### 2.1 Data
CIFAR-10 (about 170 MB), downloaded by torchvision on first use.

### 2.2 Models and schedule
As described above (`src/model.py`, `src/data.py`, `src/main.py`).

### 2.3 Reproduce
```bash
cd experiments/E000074-head-calibration-alternative-heads
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.4 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`). 40 final runs (10 seeds in each of 4 arms), 0 diverged; 4 arms x 12 trials x 3 tuning seeds = 144 tuning runs at 30 epochs; tuned configurations in `configs/best_*_none.yaml`.

### 3.1 Calibration, accuracy and the confirmatory contrasts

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


**Reading by the pre-registered rule:** the three equivalences are **shown** (Holm p <= 8.1e-8), so **H1 is supported**: the ECE of the Walsh-Hadamard head, of the ternary dense head and of the ternary Walsh-Hadamard head differs from that of the dense head by -0.14, -0.18 and +0.11 points, with 95% intervals of about +-0.2 points and 90% intervals inside +-1.0. My expectation was H1 at about 20%, with the likeliest failure that at least one Walsh-Hadamard head differs by more than 1 point; this was wrong.

### 3.2 Exploratory comparisons (uncorrected)
- Accuracy: the Walsh-Hadamard heads are 1.25 pp (wht2) and 1.36 pp (wht2_tern) less accurate than the dense head (89.01%); the ternary dense head is equal to it (+0.17 pp [-0.01, +0.36]).
- NLL and Brier: the Walsh-Hadamard heads are worse (NLL +0.03 and +0.04 nats, Brier +0.02), the ternary dense head slightly better (NLL -0.007, Brier -0.003); so equal ECE does not mean equal probability quality.
- All four heads are overconfident before temperature scaling (fitted temperature 1.35 to 1.40); after temperature scaling on the 5 000-image calibration partition the ECE of all four is 0.60 to 0.71 points, with differences to the dense head of -0.04 to +0.07 points (intervals include 0).
- Train accuracy: 96.8% (dense), 96.4% (dense_tern), 94.9% (wht2), 94.3% (wht2_tern); the heads with fewer parameters fit the training set less but are not better calibrated.
- Tuned configurations: weight decay 0.049 (dense), 0.043 (dense_tern), 0.00055 (wht2) and 0.00002 (wht2_tern); learning rate 0.0051 to 0.0092; head multiplier 0.12 to 1.54.
- Seconds per run: 60 (dense), 60 (dense_tern), 62 (wht2), 64 (wht2_tern): the heads do not change the training time, since the Walsh-Hadamard transform is done as a dense matrix product.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 10 final seeds vary the initialization, the order of the training batches and the augmentation draws; the train/test split is the fixed CIFAR-10 split, so the intervals do not cover other splits or datasets. The tuning seeds vary the same things on the fixed hold-out of 5 000 training images.
- **Tuning.** Each arm has its own 12 independent tuning draws with 3 tuning seeds at the same length as its final run, tuned for accuracy; the selected learning rate and weight decay differ between arms and affect calibration (E000082 showed that they confound ECE differences), so an ECE difference mixes the head with its tuned configuration; calibration was never tuned.
- **Scope.** One small CNN, one dataset, one training length, the trunk in full precision and only the head varied; no claim about other trunks, larger heads, other datasets or other calibration methods; the hyperbolic and max-plus heads are not included.
- **Metric.** ECE is a single summary and can be low for a model that is uncertain about everything [2]; NLL, Brier and the fitted temperature are reported next to it.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Results-time caveats.** The weight decay selected for accuracy differs by a factor of 2 000 between arms, so an ECE difference mixes the head with its configuration; the equivalence is for ECE with 15 equal-mass bins on 10 000 test images, and a margin of 1.0 point is wide; the full-precision trunk dominates the network and may hide differences that a head-only difference does not show; one dataset.

### 3.5 Findings registered
- **F-207 (positive):** the ECE of the Walsh-Hadamard head, of the ternary dense head and of the ternary Walsh-Hadamard head is equivalent to that of the dense head within +-1.0 point on CIFAR-10 (differences -0.14, -0.18 and +0.11 points; H1 supported).
- **F-208 (negative):** the Walsh-Hadamard heads lose 1.3 pp of accuracy and some NLL against the dense head although their ECE is equal; all four heads are overconfident before temperature scaling and equally calibrated after it.

## 4. Paper draft

**Abstract.** Structured and low-bit classification heads reduce parameters and bits, but their effect on confidence calibration is not documented. On CIFAR-10 we compared a dense two-layer head with a ternary dense head, a Walsh-Hadamard head and a ternary Walsh-Hadamard head on a shared full-precision CNN trunk, each arm tuned for accuracy with 12 independent trials of 3 tuning seeds and run on 10 seeds. The equal-mass expected calibration error of every alternative head was equivalent to that of the dense head within +-1 point (differences -0.18 to +0.11 points, intervals about +-0.2, TOST Holm p below 1e-7). The Walsh-Hadamard heads were 1.3 pp less accurate and had worse negative log-likelihood, and all four were overconfident before temperature scaling and equally calibrated after it. Scope is one small CNN, one dataset and tuning for accuracy rather than calibration.

**Discussion.** The result answers a narrow question: with the trunk fixed and the head tuned for accuracy, the head type does not move ECE by more than about 0.2 points. The Walsh-Hadamard heads, with 3 072 entries instead of 99 840 weights, are less accurate and have a worse log-likelihood, so a user who judges calibration only by ECE would miss a loss in probability quality. The temperature fitted on a calibration partition brings all four heads to about the same ECE, which means the confidence of these heads can be repaired post hoc at no cost in this setting. The weight decay selected for accuracy varies by a factor of 2 000 between arms; a joint tuning of calibration could change the picture.

**Conclusion.** Calibration, measured by ECE, is not affected by replacing a dense head with a ternary, a Walsh-Hadamard or a ternary Walsh-Hadamard head on this CIFAR-10 CNN (within +-1 point, observed differences below 0.2 points); the Walsh-Hadamard heads lose accuracy and NLL.

## 5. Relevance score

Both dates: 2026-12-27. Scored from scratch for this experiment against the rubric anchors, re-read before scoring (N: "known method on a new dataset" = 1 and "combination not found in a documented literature search" = 3; ECE is a routine metric applied to known heads that have not been studied for calibration, so 2.0; E: full protocol with confirmed equivalence (TOST, confirmed negative scores 3), intervals far inside the margin, but one small CNN and one dataset, so 3.0; R: "one-command reproduction, pinned environment" = 3, no clean-clone run, so 3.0; A: "gain only in a narrow toy setting" = 1 and "10% gain on a standard benchmark" = 3; a design hint on one small CNN with a cost of 1.3 pp in accuracy for the Walsh-Hadamard heads, scored 1.5; C: "active topic" = 3; the topic is active but these heads are niche, scored 2.5). Hand computation: 0.25·2.0 + 0.25·3.0 + 0.15·3.0 + 0.10·1.25 + 0.15·1.5 + 0.10·2.5 = 0.500 + 0.750 + 0.450 + 0.125 + 0.225 + 0.250 = 2.300. ERS = **2.30** (N 2.0, E 3.0, R 3.0, T 1.25, A 1.5, C 2.5; the same total as E000082 by coincidence of different components).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.0 | The two 2026-12-27 searches (snippet level) found calibration studies of LoRA and Hadamard adapters and of small models, but none of the calibration of Walsh-Hadamard or ternary classification heads; ECE is a routine metric applied to known heads, so the combination is new for these heads but not a new method: 2.0. |
| E evidence | 3.0 | Full protocol (10 seeds, 12 trials x 3 tuning seeds per arm); equivalence confirmed (TOST Holm p <= 8e-8, confirmed negative scores 3 in the rubric), intervals about +-0.2 points against a +-1.0 margin; limited to one small CNN with a full-precision trunk and one dataset, so 3.0. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first run (commit d1650387); one-command script; CIFAR-10 downloads from the standard source; 03:10:20 of summed run time; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory experiment on a small CNN; no application. |
| A applicability | 1.5 | A hint for choosing low-memory heads: a ternary or Walsh-Hadamard head does not worsen ECE on this CNN, but the Walsh-Hadamard heads lose 1.3 pp of accuracy and some NLL; one small CNN, one dataset, no deployment evidence, so a design hint, not a validated rule. |
| C timeliness | 2.5 | Calibration of compressed and adapted networks is an active topic (the searches returned 2025 and 2026 papers), but Walsh-Hadamard and ternary heads are a niche within it: 2.5. |

Search queries: "calibration of networks with structured Walsh-Hadamard or low-rank layers expected calibration error parameter-efficient heads"; "does model size or parameter count affect confidence calibration: smaller networks and ternary quantized classifier heads overconfidence ECE".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-27: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000050 | 2.5 | 3.5 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.60 |
| E000051 | 2.0 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 2.35 |
| E000052 | 1.0 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.15 |
| E000057 | 2.0 | 4.0 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.60 |
| E000061 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 4.0 | 2.25 |
| **E000074 (this)** | 2.0 | 3.0 | 3.0 | 3 | 1.25 | 1.5 | 2.5 | 2.30 |

- WARN: R: sentence identical to E000050: "no clean-clone run and no third-party reproduction...."  [+2 more previous experiments]

<!-- END:ers-validation -->

## 6. References
1. LoRA calibration studies (e.g. arXiv:2603.19278), found in the 2026-12-27 search.
2. Scaling Laws in the Tiny Regime: How Small Models Change Their Mistakes (arXiv:2603.07365).
3. E000013 (this repository), parent.
