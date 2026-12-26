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
