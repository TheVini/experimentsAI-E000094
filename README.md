# E000094 — minGRU (parallel scan) against a cuDNN GRU of the same hidden size on Mackey-Glass, Lorenz-63 and NARMA-10

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000094 |
| Techniques | minGRU, GRU, parallel scan, non-inferiority test, independent tuning draws, timing benchmark |
| References | [1], [2], [3] |
| Pros / cons | + Pre-registered joint claim with equal tuning budget (12 independent trials of 3 tuning seeds per task and arm), 10 seeds each on a newly generated sequence and a speed benchmark measured alone on the GPU against the strongest baseline (cuDNN GRU); effects are very large (Cohen's d 3.6 to 27.9) so the verdict does not depend on tuning noise; Shows that for small synthetic forecasting problems (hidden 64, 100-step windows, batch 32) the minGRU claims of competitive quality and much faster training do not hold: 3.9 to 9.4 times worse nRMSE and a 1.6 times slower step than cuDNN, which is a usable warning against swapping a GRU for a minGRU without a check; The result was predicted by the expectation written before the run and by the untuned smoke test, and all components (three ratios, speed at two windows) are reported separately / − One hidden size (64), one optimizer, 1 500 steps, three synthetic tasks with short memory needs; the minGRU claims were made for language and long-range tasks, and larger models or minLSTM are not tested; The minGRU has 20 to 40 times fewer parameters (321 to 577 against 12.9 to 13.3 thousand), so quality is compared at the same hidden size, not at the same parameter count; The speed is measured for a Python-level log-space scan without a fused kernel, at window 100 and 1 000 and batch 32; a fused implementation or longer windows could change the ratio |
| Potential benefits | A caution for replacing GRUs with minGRUs on short sequences: at hidden size 64 and window 100 it was worse and slower in this setting, so any use should be justified by long sequences or a fused scan |
| Processing time | 00:22:34 |
| Conclusion | H1 is not supported: the minGRU is non-inferior to the cuDNN GRU on none of the three tasks and its training step is slower, not faster. Test nRMSE ratio minGRU / GRU (geometric mean, 10 seeds each on a new sequence, 95% CI): Mackey-Glass 9.36 [8.67, 10.1], Lorenz-63 3.88 [2.66, 5.65], NARMA-10 6.84 [4.92, 9.51]; one-sided Holm p = 1.0 for all three (H0 ratio >= 1.15 not rejected), median nRMSE 0.077, 0.47 and 0.61 against 0.0081, 0.13 and 0.076 for the GRU. Speed at window 100 (batch 32, measured alone on the GPU): 3.44 ms per step for the minGRU against 2.10 ms for the GRU, ratio GRU / minGRU 0.61 [0.54, 0.70], so the pre-registered claim of at least 5 times faster is refuted (exploratory at window 1 000: 0.49). No run diverged in 60 final runs. The minGRU has 321 to 577 parameters against 12 929 to 13 313 for the GRU and was tuned with the same budget (12 independent trials of 3 tuning seeds); even its best tuning trial is worse than the GRU's (validation nRMSE 0.0805 against 0.0083, 0.489 against 0.164, 0.575 against 0.093). The expectation written before the run (quality claim likely fails, speed claim likely refuted at window 100) is confirmed. During the first part of the run another job (the end of E000090 and a speed smoke test of E000093) shared the GPU, so the seconds per run of the tuning and final stages are not controlled (as pre-registered); the speed benchmark ran alone. |
| Concluded on | 2026-12-25 |
| Fields that may benefit | recurrent networks, sequence models |
| Relevance at conclusion | 2.55 |
| Relevance at last commit | 2.55 |
| DOI (Zenodo) | [10.5281/zenodo.25664477](https://doi.org/10.5281/zenodo.25664477) (all versions); v1.0.0: [10.5281/zenodo.25664478](https://doi.org/10.5281/zenodo.25664478) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000094](https://huggingface.co/datasets/Vigomba/experimentsAI-E000094) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-25 · ERS at conclusion: 2.55 · ERS at last commit: 2.55 · Total processing time: 00:22:34 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · New experiment (queue of 2026-12-25) · Plan pre-registered by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000094` before the first tuning run.

## 1. Intention and hypothesis

minGRU (Feng et al.) removes the dependence of the update gate and the candidate state on the previous hidden state and drops the reset gate, so training can use a parallel scan; it is reported as competitive with recent sequence models and much faster to train [1]. The speedup numbers (175x at length 512) are measured against non-cuDNN baselines [2], and the two real searches of 2026-12-25 found no comparison of minGRU with a GRU on Mackey-Glass, Lorenz or NARMA-10 and no benchmark against the cuDNN GRU at matched batch, hidden size and length. This experiment asks whether the quality and speed claims hold for small synthetic forecasting problems against the strongest GRU baseline.

- **Arms:** `gru` (cuDNN GRU, hidden 64, linear head, AdamW; baseline; 12 929 to 13 313 parameters) and `mingru` (hidden 64, one linear map to the update gate and the candidate (`g(x) = x + 0.5` for x >= 0, sigmoid otherwise), constant initial state 0.5, linear head; treatment; 321 to 577 parameters). Same optimizer, schedule (cosine, 1 500 steps), batch of 32 windows of 100 steps, loss on steps 20 to 100, gradient clipping. minGRU trains with a log-space parallel scan on the windows and is evaluated with the exact sequential recurrence on the whole sequence (the scan over 10 000 steps loses float32 precision); the two agree to 3.4e-6 on a random window (smoke test).
- **Tasks:** `mackey_glass` (tau 17, horizon 40), `lorenz` (Lorenz-63, horizon 16) and `narma10` as in E000041 and E000018-r2 (10 000 steps, train / validation / test 5 000 / 2 000 / 3 000, inputs standardized with train statistics).
- **Primary metric:** test nRMSE after 1 500 steps; 10 final seeds, each on a **newly generated sequence** (data seed 300 + seed; a sequence with a non-finite value is replaced by data seed + 50, fixed in advance; the smoke test shows NARMA-10 seed 301 overflows, so seed 351 is used for that run).
- **Tuning (symmetric, fixed before the first run):** 12 random-search trials per (task, arm) with **independent** draws, each run with 3 tuning seeds (initialization) on the tuning sequence, scored by the mean validation nRMSE; both arms tune learning rate [1e-3, 3e-2], weight decay [1e-6, 0.1] and clip norm [0.1, 10] (log-uniform).
- **Confirmatory (Holm over 3 one-sided non-inferiority tests):** per task, ratio = geometric mean nRMSE of minGRU / GRU, Welch on log nRMSE, H0: ratio >= 1.15; non-inferior if Holm p < 0.05 (the one-sided 95% upper bound is also reported).
- **Speed (confirmatory, one test):** seconds per training step (batch 32, AdamW, clipping, window 100, 3 inputs) from `--stage bench` (20 repetitions of 50 steps after 20 warm-up steps, run alone on the GPU); ratio of medians GRU / minGRU with a bootstrap over repetitions; "at least 5x" supported if the lower 95% limit >= 5, refuted if the upper limit < 5, inconclusive otherwise.
- **H1 (joint):** supported only if all three tasks are non-inferior and the speed claim is supported; the components are always reported separately.
- **Divergence is an outcome:** a run with a non-finite nRMSE is scored 1.0 and counted per arm and task.
- **Exploratory (no correction):** two-sided difference tests, speed at window 1 000, seconds per final run (not controlled: runs share the machine), medians and ranges, tuning summaries.
- **Expectation written before the run:** the quality claim is likely to fail on at least one task: minGRU has 20 to 40 times fewer parameters, its state is non-negative and its gates cannot depend on the state, and the untuned smoke run is far worse than the GRU (nRMSE 0.41 against 0.010 on Mackey-Glass, a single untuned configuration, not a result); the speed claim is likely refuted at window 100, because cuDNN is fast and the scan has fixed overhead (smoke runs took 5.6 to 6.0 s for minGRU against 3.8 s for the GRU).
- **Literature (two real searches, 2026-12-25):** the minGRU paper [1] and a follow-up noting that its speedups are against non-cuDNN baselines [2]; no minGRU against GRU comparison on these tasks, and no matched cuDNN benchmark, was found.

## 2. Methodology

### 2.1 Reproduce
```bash
cd experiments/E000094-mingru-vs-gru
uv sync --frozen && bash scripts/reproduce.sh
```
No download (synthetic data). The benchmark stage must run alone on the GPU.

### 2.2 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. GPU training is not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`) and `--stage bench` (`logs/bench.out`). 60 final runs (30 per arm), 0 diverged.

### 3.1 Quality, non-inferiority and speed

| Task | Arm | n | test nRMSE median [min, max] | geometric mean | Diverged | Train s / run | Tuning: best val / median val (12 trials), trials with a diverged seed |
|---|---|---|---|---|---|---|---|
| mackey_glass | gru | 10 | 0.0081 [0.0073, 0.0102] | 0.0082 | 0 | 5 | 0.0083 / 0.0185, 0 |
| mackey_glass | mingru | 10 | 0.0767 [0.0687, 0.0825] | 0.0769 | 0 | 6 | 0.0805 / 0.2157, 0 |
| lorenz | gru | 10 | 0.1304 [0.0497, 0.2684] | 0.1221 | 0 | 4 | 0.1637 / 0.1721, 0 |
| lorenz | mingru | 10 | 0.4735 [0.4586, 0.4905] | 0.4734 | 0 | 6 | 0.4888 / 0.5303, 0 |
| narma10 | gru | 10 | 0.0759 [0.0580, 0.2764] | 0.0895 | 0 | 4 | 0.0926 / 0.2424, 0 |
| narma10 | mingru | 10 | 0.6080 [0.6018, 0.6283] | 0.6122 | 0 | 6 | 0.5748 / 0.6073, 0 |

Ratio of test nRMSE mingru / gru (geometric mean; < 1 = minGRU better); confirmatory non-inferiority H0: ratio >= 1.15 (one-sided Welch on log nRMSE, Holm over 3)

| Task | ratio (95% CI) | one-sided 95% upper bound | Cohen's d | p (non-inferiority, raw) | p (Holm) | non-inferior | p (two-sided, exploratory) |
|---|---|---|---|---|---|---|---|
| mackey_glass | 9.358 [8.665, 10.107] | 9.969 | +27.88 | 1.0000 | 1.0000 | no | 0.0000 |
| lorenz | 3.876 [2.660, 5.648] | 5.259 | +3.64 | 1.0000 | 1.0000 | no | 0.0000 |
| narma10 | 6.837 [4.916, 9.508] | 8.932 | +5.89 | 1.0000 | 1.0000 | no | 0.0000 |

Speed: seconds per training step (batch 32, AdamW, clipping), median of 20 repetitions of 50 steps; ratio gru / mingru (> 1 = minGRU faster); bootstrap over repetitions

| Window | gru ms/step | mingru ms/step | ratio gru / mingru (95% CI) | role |
|---|---|---|---|---|
| 100 | 2.10 | 3.44 | 0.61 [0.54, 0.70] | confirmatory (the window used in training) |
| 1000 | 2.92 | 5.97 | 0.49 [0.49, 0.49] | exploratory |

Non-inferior on 0 of 3 tasks; speed claim (at least 5x at window 100): **refuted**; joint H1: **not supported**


**Reading by the pre-registered rule:** non-inferiority is not shown on any task (the minGRU is 3.9 to 9.4 times worse), the speed ratio at window 100 is 0.61 (the minGRU is slower, so the 5 times claim is refuted: upper limit 0.70 < 5), and the joint H1 is **not supported**. The expectation written before the run (the quality claim fails on at least one task and the speed claim is refuted at window 100) was right, and stronger than I expected: it fails on all three.

### 3.2 Exploratory comparisons (uncorrected)
- Two-sided tests: all three differences are significant (p < 0.0001) in favour of the GRU.
- Speed at window 1 000: 5.97 ms for the minGRU against 2.92 ms for the GRU (0.49 [0.49, 0.49]): the scan does not overtake cuDNN at this length either, at hidden size 64 and batch 32.
- Tuning: the best of 12 trials of the minGRU is worse than the GRU's best on every task (validation nRMSE 0.0805 against 0.0083, 0.489 against 0.164, 0.575 against 0.093).

#### Exploratory and unexpected findings
- The minGRU median nRMSE on NARMA-10 (0.61) is 0.61 against 1.0 for predicting the mean, so it learns part of the 10-step dependence; I did not test why (a one-layer hidden-state-independent gate is a possible reason, not a result).
- Seconds per run of the tuning and final stages are not controlled: other jobs (the end of E000090 and a 5-arm speed test of E000093) shared the GPU during part of them; the speed benchmark itself ran alone.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 10 final seeds vary the initialization and the training windows, and each seed generates a newly generated sequence, so there is no fixed split; the intervals describe variation over sequences of three synthetic processes only.
- **Tuning.** Both arms get 12 trials with independent draws on the same three hyperparameters, each trial scored on 3 tuning seeds (initialization) on one fixed tuning sequence, so a configuration can overfit it; the two arms differ in parameters (321 to 577 against about 13 000), so a hidden-size-matched comparison is not a parameter-matched one.
- **Speed measurement.** One GPU, one framework version, a Python-level scan (no fused kernel), a cuDNN GRU baseline, batch 32 and window 100 and 1 000; larger batches, longer windows, a fused kernel or CPU could give other ratios; the benchmark is repeated 20 times, not across machines.
- **Non-inferiority margin.** 15% on the geometric mean ratio, chosen in the queue before the run; the GRU itself has seed-to-seed variation of the same order on some tasks.
- **Task choice.** Three synthetic tasks with short memory needs; results do not carry to language or long-range tasks, where minGRU was reported.
- **Multiple comparisons.** Holm over 3 tasks; speed is a single separate test; everything else is exploratory.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`; the code was tested only on the smoke run (one untuned configuration per cell).
- **Scope.** Hidden 64, one optimizer, 1 500 steps; minLSTM and larger models are not tested.
- **Results-time caveats.** The minGRU has 20 to 40 times fewer parameters, so the comparison is at equal hidden size, not at equal parameter count; the scan is Python-level (no fused kernel); the tuning ranges are shared by both arms and might not suit the minGRU.

### 3.5 Findings registered
- **F-170 (negative):** minGRU non-inferior on 0 of 3 tasks (ratios 9.36, 3.88, 6.84).
- **F-171 (negative):** minGRU step 1.6 times slower than cuDNN GRU at window 100 (ratio GRU / minGRU 0.61), speed claim refuted.
- **F-172 (null):** the failure is not a tuning artefact: the best tuned minGRU trial is worse than the best GRU trial on every task.

## 4. Paper draft

**Abstract.** The minGRU drops the dependence of its gates on the hidden state so that it can be trained with a parallel scan, and is reported as competitive and much faster to train, with speedups measured against non-cuDNN baselines. We compared a minGRU and a cuDNN GRU of hidden size 64 on Mackey-Glass, Lorenz-63 and NARMA-10 with 10 seeds on newly generated sequences and 12 independent tuning trials of 3 tuning seeds per task and arm, and measured the training step alone on the GPU. The pre-registered claim (non-inferior within 15% on all three tasks and at least 5 times faster at window 100) is not supported: the test nRMSE ratio minGRU / GRU is 9.36 [8.67, 10.1] on Mackey-Glass, 3.88 [2.66, 5.65] on Lorenz-63 and 6.84 [4.92, 9.51] on NARMA-10, and the minGRU step is 1.6 times slower (ratio GRU / minGRU 0.61 [0.54, 0.70]). Scope is hidden size 64, short windows, three synthetic tasks and a Python-level scan.

**Discussion.** At hidden size 64 on short windows, a minGRU with 321 to 577 parameters does not reach the accuracy of a 13 000-parameter cuDNN GRU on three chaotic or nonlinear forecasting tasks, and its Python-level log-space scan is slower than cuDNN, so neither side of the claim holds here. The claims of the minGRU paper concern language and long-range tasks, which are not tested.

**Conclusion.** The pre-registered claim is not supported: non-inferiority fails on all three tasks and the training step is 1.6 times slower, not 5 times faster.

## 5. Relevance score

Both dates: 2026-12-25. Scored from scratch for this experiment against the rubric anchors, re-read before scoring (N: "known method on a new dataset" = 1 and "combination not found in a documented literature search" = 3; the searches found no minGRU against GRU comparison on these tasks, a known method in a new controlled setting, scored 2.0; E: anchor 3 is |d| >= 0.5 with p < 0.05 or equivalence and anchor 5 needs 10 seeds and 2+ datasets; 10 seeds, 3 tasks, very large effects, but one hidden size, scored 4.0; A: "gain only in a narrow toy setting" = 1 and "10% gain on a standard benchmark" = 3, a practical warning without a gain, scored 1.5; C: "active topic" = 3 and "niche" lower, a recent topic with limited follow-up, scored 2.5). Hand computation: 0.25·2.0 + 0.25·4.0 + 0.15·3.0 + 0.10·1.25 + 0.15·1.5 + 0.10·2.5 = 0.500 + 1.000 + 0.450 + 0.125 + 0.225 + 0.250 = 2.550. ERS = **2.55** (N 2.0, E 4.0, R 3.0, T 1.25, A 1.5, C 2.5).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.0 | The two 2026-12-25 searches (snippet-level) found the minGRU paper and a follow-up noting that its speedups are against non-cuDNN baselines, but no minGRU against GRU comparison on these forecasting tasks and no matched cuDNN benchmark: a known method tested in a new, controlled setting. |
| E evidence | 4.0 | The pre-registered claim is not confirmed: 10 seeds on newly generated sequences, 3 tasks, Cohen's d 3.6 to 27.9 on nRMSE ratios of 3.9 to 9.4 with narrow intervals, and a speed ratio of 0.61 [0.54, 0.70] measured alone; no divergence in 60 final runs; but one hidden size and short synthetic tasks. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first run (commit 70db912); one-command script including the speed benchmark; no download; 00:22:34 of summed run time; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory comparison on synthetic series; no application. |
| A applicability | 1.5 | Practical warning for choosing a recurrent layer: at hidden size 64 and window 100 the minGRU was 3.9 to 9.4 times worse and 1.6 times slower than a cuDNN GRU, so it should not replace a GRU on short series without a check; no gain. |
| C timeliness | 2.5 | Parallelizable recurrent networks (minGRU, minLSTM) are a recent topic of the 2026 papers returned by the searches, but with limited follow-up. |

Search queries: "minGRU minLSTM parallel scan were RNNs all we needed time series forecasting chaotic Lorenz Mackey-Glass NARMA comparison with GRU"; "minimal gated recurrent unit hidden-state-independent gates parallel training speedup versus cuDNN GRU benchmark sequence length".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-25: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000052 | 1.0 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.15 |
| E000057 | 2.0 | 4.0 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.60 |
| E000061 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 4.0 | 2.25 |
| E000088 | 1.5 | 1.5 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 1.73 |
| E000089 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.23 |
| **E000094 (this)** | 2.0 | 4.0 | 3.0 | 3 | 1.25 | 1.5 | 2.5 | 2.55 |

- WARN: R: sentence identical to E000061: "no clean-clone run and no third-party reproduction...."  [+2 more previous experiments]

<!-- END:ers-validation -->

## 6. References
1. Feng, Tung, Ahmed, Bengio, Hajimirsadeghi (2024), Were RNNs All We Needed? (arXiv:2410.01201).
2. MinGRU-Based Encoder for Turbo Autoencoder Frameworks (arXiv:2503.08451).
3. E000041 and E000018-r2 (this repository), parents.
