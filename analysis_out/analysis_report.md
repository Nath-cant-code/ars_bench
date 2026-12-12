# Analysis report (auto-generated 2026-12-12 22:23)


# Pendulum-v1

R_random=-1253.6, R_ref=-166.9 (R_ref_last20); convergence threshold = 90% of mean static final = 89.4 normalised points
runs found (complete): {'online': 5, 'static': 5, 'road': 5, 'road_norm': 5, 'td': 5, 'td_inv': 5, 'td_nosmooth': 5}
WARNING ceiling: mean post-pretrain score 98.0 >= 90 normalised points -> convergence speed and RQ2 are largely uninformative here
machines/versions (host, cpu, device, threads, python, torch): [('nnefus-MacBook-Pro.local', 'Apple M1 Pro', 'cpu', 4, '3.12.7', '2.15.0')]

## RQ1 - training time (hybrid methods, non-resumed runs)

| method | n | online total s | update s | mixer s | mixer % of total | post-pretrain norm |
|---|---|---|---|---|---|---|
| Online SAC | 5 | 111 +- 1 | 107 +- 1 | 0.00 +- 0.00 | 0.00 | n/a |
| Static 50/50 | 5 | 101 +- 12 | 98 +- 11 | 0.06 +- 0.01 | 0.06 | 98.0 |
| ROAD (faithful) | 5 | 100 +- 10 | 97 +- 10 | 0.28 +- 0.04 | 0.28 | 98.0 |
| ROAD-norm (sensitivity) | 5 | 83 +- 3 | 80 +- 3 | 0.23 +- 0.01 | 0.28 | 98.0 |
| TD (proposed) | 5 | 106 +- 14 | 103 +- 13 | 0.58 +- 0.11 | 0.54 | 98.0 |
| TD-inverted | 5 | 105 +- 12 | 101 +- 12 | 0.56 +- 0.09 | 0.53 | 98.0 |
| TD-no-smoothing | 5 | 102 +- 16 | 99 +- 15 | 0.55 +- 0.12 | 0.53 | 98.0 |

Overhead vs static 50/50, paired by seed, % of static time (mean [95% CI]):

| method | n | total time | update time |
|---|---|---|---|
| ROAD (faithful) | 5 | -0.47 [-2.97, 2.02] | -0.40 [-2.90, 2.09] |
| ROAD-norm (sensitivity) | 5 | -17.24 [-27.82, -6.67] | -16.95 [-27.29, -6.61] |
| TD (proposed) | 5 | 5.70 [-11.43, 22.83] | 5.64 [-11.10, 22.38] |
| TD-inverted | 5 | 4.20 [-7.13, 15.53] | 4.19 [-6.93, 15.31] |
| TD-no-smoothing | 5 | 0.97 [-5.06, 7.01] | 1.02 [-5.06, 7.10] |

TD vs ROAD, time reduction = (ROAD - TD)/ROAD in %, paired by seed (hypothesis: >= 20%):

- vs ROAD (faithful), online total: -6.23 [-23.57, 11.11]% (n=5) -> NOT SUPPORTED: CI upper bound < 20% -> no detectable difference (CI includes 0)
- vs ROAD (faithful), update only: -6.10 [-23.07, 10.87]% (n=5) -> (descriptive)
- vs ROAD (faithful), mixer logic only: -103.90 [-150.69, -57.12]% (n=5) -> (descriptive)
- vs ROAD-norm (sensitivity), online total: -28.54 [-51.18, -5.91]% (n=5) -> NOT SUPPORTED: CI upper bound < 20% -> TD slower than ROAD
- vs ROAD-norm (sensitivity), update only: -27.98 [-50.13, -5.83]% (n=5) -> (descriptive)
- vs ROAD-norm (sensitivity), mixer logic only: -152.22 [-215.49, -88.95]% (n=5) -> (descriptive)

## RQ2 - reward and convergence

| method | n | final norm | average norm | best norm | converged (n reached) | median conv. step |
|---|---|---|---|---|---|---|
| Online SAC | 5 | 98.4 +- 0.3 | 79.3 +- 1.7 | 98.6 +- 0.4 | 5/5 | 6000 |
| Static 50/50 | 5 | 99.4 +- 0.3 | 98.9 +- 0.3 | 99.5 +- 0.3 | 5/5 | 2000 |
| ROAD (faithful) | 5 | 99.4 +- 0.5 | 99.0 +- 0.3 | 99.7 +- 0.1 | 5/5 | 2000 |
| ROAD-norm (sensitivity) | 5 | 99.4 +- 0.4 | 99.0 +- 0.3 | 99.6 +- 0.3 | 5/5 | 2000 |
| TD (proposed) | 5 | 99.5 +- 0.3 | 98.9 +- 0.4 | 99.6 +- 0.3 | 5/5 | 2000 |
| TD-inverted | 5 | 99.4 +- 0.3 | 99.0 +- 0.2 | 99.5 +- 0.3 | 5/5 | 2000 |
| TD-no-smoothing | 5 | 99.4 +- 0.3 | 99.0 +- 0.3 | 99.6 +- 0.2 | 5/5 | 2000 |

Equivalence of final normalised score, paired differences (A - B), 90% CI vs +-5:

| A vs B | n | final: mean diff [90% CI] | verdict | average reward: mean diff [90% CI] |
|---|---|---|---|---|
| TD (proposed) vs Static 50/50 | 5 | 0.1 [-0.0, 0.3] | EQUIVALENT (90% CI inside +-5) | -0.0 [-0.3, 0.2] |
| TD (proposed) vs ROAD (faithful) | 5 | 0.1 [-0.1, 0.3] | EQUIVALENT (90% CI inside +-5) | -0.0 [-0.2, 0.1] |
| TD (proposed) vs ROAD-norm (sensitivity) | 5 | 0.1 [-0.0, 0.3] | EQUIVALENT (90% CI inside +-5) | -0.1 [-0.3, 0.1] |
| ROAD (faithful) vs Static 50/50 | 5 | 0.0 [-0.2, 0.3] | EQUIVALENT (90% CI inside +-5) | 0.0 [-0.1, 0.1] |
| ROAD-norm (sensitivity) vs Static 50/50 | 5 | -0.0 [-0.2, 0.2] | EQUIVALENT (90% CI inside +-5) | 0.1 [-0.0, 0.2] |
| TD-inverted vs TD (proposed) | 5 | -0.1 [-0.2, 0.1] | EQUIVALENT (90% CI inside +-5) | 0.1 [-0.1, 0.3] |
| TD-no-smoothing vs TD (proposed) | 5 | -0.1 [-0.2, 0.1] | EQUIVALENT (90% CI inside +-5) | 0.1 [-0.0, 0.2] |
| Static 50/50 vs Online SAC | 5 | 0.9 [0.4, 1.4] | EQUIVALENT (90% CI inside +-5) | 19.7 [18.1, 21.2] |
| TD (proposed) vs Online SAC | 5 | 1.1 [0.7, 1.4] | EQUIVALENT (90% CI inside +-5) | 19.6 [18.3, 21.0] |

(Equivalence is only supportable where the CI is narrower than the margin; with 2 seeds it never is. No formal margin was set in advance for convergence speed: it is descriptive.)

Per-run rows: results_runs.csv

## Mixer diagnostics

- TD (proposed): mean offline ratio 0.222 +- 0.002
- TD-inverted: mean offline ratio 0.369 +- 0.003
- TD-no-smoothing: mean offline ratio 0.223 +- 0.003
- ROAD (faithful) s0: periods=95, counts={0.1: 18, 0.2: 17, 0.3: 18, 0.4: 26, 0.5: 16}, modal share after warm-up=0.28, mean R_q/arm={0.1: 1.343, 0.2: 1.363, 0.3: 1.335, 0.4: 1.478, 0.5: 1.314}, gap=0.164, 2SE=0.186 -> arms not separated by R_q (gap < 2 SE)
- ROAD (faithful) s1: periods=95, counts={0.1: 17, 0.2: 26, 0.3: 18, 0.4: 20, 0.5: 14}, modal share after warm-up=0.28, mean R_q/arm={0.1: 1.294, 0.2: 1.487, 0.3: 1.331, 0.4: 1.396, 0.5: 1.269}, gap=0.218, 2SE=0.197 -> arms separated by R_q
- ROAD (faithful) s2: periods=95, counts={0.1: 15, 0.2: 16, 0.3: 20, 0.4: 20, 0.5: 24}, modal share after warm-up=0.26, mean R_q/arm={0.1: 1.257, 0.2: 1.319, 0.3: 1.426, 0.4: 1.425, 0.5: 1.453}, gap=0.196, 2SE=0.155 -> arms separated by R_q
- ROAD (faithful) s3: periods=95, counts={0.1: 18, 0.2: 18, 0.3: 22, 0.4: 24, 0.5: 13}, modal share after warm-up=0.26, mean R_q/arm={0.1: 1.393, 0.2: 1.396, 0.3: 1.462, 0.4: 1.476, 0.5: 1.238}, gap=0.238, 2SE=0.201 -> arms separated by R_q
- ROAD (faithful) s4: periods=95, counts={0.1: 17, 0.2: 29, 0.3: 16, 0.4: 17, 0.5: 16}, modal share after warm-up=0.31, mean R_q/arm={0.1: 1.336, 0.2: 1.505, 0.3: 1.327, 0.4: 1.336, 0.5: 1.328}, gap=0.179, 2SE=0.169 -> arms separated by R_q
- ROAD-norm (sensitivity) s0: periods=95, counts={0.1: 42, 0.2: 13, 0.3: 7, 0.4: 11, 0.5: 22}, modal share after warm-up=0.46, mean R_q/arm={0.1: 1.451, 0.2: 1.312, 0.3: 1.222, 0.4: 1.291, 0.5: 1.367}, gap=0.230, 2SE=0.258 -> arms not separated by R_q (gap < 2 SE)
- ROAD-norm (sensitivity) s1: periods=95, counts={0.1: 11, 0.2: 13, 0.3: 41, 0.4: 13, 0.5: 17}, modal share after warm-up=0.44, mean R_q/arm={0.1: 1.389, 0.2: 1.412, 0.3: 1.546, 0.4: 1.415, 0.5: 1.462}, gap=0.157, 2SE=0.203 -> arms not separated by R_q (gap < 2 SE)
- ROAD-norm (sensitivity) s2: periods=95, counts={0.1: 17, 0.2: 19, 0.3: 23, 0.4: 27, 0.5: 9}, modal share after warm-up=0.29, mean R_q/arm={0.1: 1.417, 0.2: 1.402, 0.3: 1.484, 0.4: 1.443, 0.5: 1.329}, gap=0.155, 2SE=0.214 -> arms not separated by R_q (gap < 2 SE)
- ROAD-norm (sensitivity) s3: periods=95, counts={0.1: 26, 0.2: 24, 0.3: 19, 0.4: 13, 0.5: 13}, modal share after warm-up=0.28, mean R_q/arm={0.1: 1.399, 0.2: 1.367, 0.3: 1.342, 0.4: 1.269, 0.5: 1.273}, gap=0.130, 2SE=0.184 -> arms not separated by R_q (gap < 2 SE)
- ROAD-norm (sensitivity) s4: periods=95, counts={0.1: 8, 0.2: 29, 0.3: 6, 0.4: 13, 0.5: 39}, modal share after warm-up=0.42, mean R_q/arm={0.1: 1.235, 0.2: 1.402, 0.3: 1.172, 0.4: 1.336, 0.5: 1.487}, gap=0.315, 2SE=0.272 -> arms separated by R_q

# BipedalWalker-v3

R_random=-99.0, R_ref=281.2 (R_ref_last100); convergence threshold = 90% of mean static final = 96.2 normalised points
runs found (complete): {'online': 2, 'static': 2, 'road': 2, 'road_norm': 2, 'td': 2}
WARNING only 2 seed(s) for some methods: no significance claim is supportable; intervals are very wide
machines/versions (host, cpu, device, threads, python, torch): [('nnefus-MacBook-Pro.local', 'Apple M1 Pro', 'cpu', 4, '3.12.7', '2.15.0')]

## RQ1 - training time (hybrid methods, non-resumed runs)

| method | n | online total s | update s | mixer s | mixer % of total | post-pretrain norm |
|---|---|---|---|---|---|---|
| Online SAC | 2 | 718 +- 54 | 682 +- 51 | 0.00 +- 0.00 | 0.00 | n/a |
| Static 50/50 | 2 | 783 +- 4 | 746 +- 3 | 0.37 +- 0.01 | 0.05 | 38.7 |
| ROAD (faithful) | 2 | 748 +- 3 | 714 +- 4 | 2.06 +- 0.02 | 0.28 | 38.7 |
| ROAD-norm (sensitivity) | 2 | 839 +- 176 | 802 +- 172 | 2.49 +- 0.59 | 0.30 | 38.7 |
| TD (proposed) | 2 | 754 +- 8 | 720 +- 8 | 3.35 +- 0.09 | 0.44 | 38.7 |

Overhead vs static 50/50, paired by seed, % of static time (mean [95% CI]):

| method | n | total time | update time |
|---|---|---|---|
| ROAD (faithful) | 2 | -4.44 [-4.94, -3.93] | -4.36 [-5.05, -3.67] |
| ROAD-norm (sensitivity) | 2 | 7.14 [-190.08, 204.36] | 7.46 [-195.41, 210.33] |
| TD (proposed) | 2 | -3.66 [-8.51, 1.20] | -3.54 [-9.60, 2.53] |

TD vs ROAD, time reduction = (ROAD - TD)/ROAD in %, paired by seed (hypothesis: >= 20%):

- vs ROAD (faithful), online total: -0.81 [-6.43, 4.80]% (n=2) -> NOT SUPPORTED: CI upper bound < 20% -> no detectable difference (CI includes 0)
- vs ROAD (faithful), update only: -0.86 [-6.47, 4.75]% (n=2) -> (descriptive)
- vs ROAD (faithful), mixer logic only: -62.58 [-118.96, -6.20]% (n=2) -> (descriptive)
- vs ROAD-norm (sensitivity), online total: 8.20 [-156.24, 172.65]% (n=2) -> INCONCLUSIVE (CI spans 20%)
- vs ROAD-norm (sensitivity), update only: 8.28 [-159.23, 175.79]% (n=2) -> (descriptive)
- vs ROAD-norm (sensitivity), mixer logic only: -38.80 [-366.74, 289.13]% (n=2) -> (descriptive)

## RQ2 - reward and convergence

| method | n | final norm | average norm | best norm | converged (n reached) | median conv. step |
|---|---|---|---|---|---|---|
| Online SAC | 2 | 69.0 +- 39.1 | 22.3 +- 18.6 | 75.3 +- 31.2 | 1/2 | 145000 |
| Static 50/50 | 2 | 106.9 +- 1.7 | 100.9 +- 1.8 | 108.8 +- 0.3 | 2/2 | 32500 |
| ROAD (faithful) | 2 | 98.7 +- 14.3 | 97.9 +- 0.4 | 109.4 +- 0.9 | 1/2 | 55000 |
| ROAD-norm (sensitivity) | 2 | 108.2 +- 2.7 | 105.3 +- 0.6 | 109.9 +- 0.8 | 2/2 | 20000 |
| TD (proposed) | 2 | 101.9 +- 9.8 | 99.4 +- 2.3 | 109.6 +- 0.3 | 1/2 | 35000 |

Equivalence of final normalised score, paired differences (A - B), 90% CI vs +-5:

| A vs B | n | final: mean diff [90% CI] | verdict | average reward: mean diff [90% CI] |
|---|---|---|---|---|
| TD (proposed) vs Static 50/50 | 2 | -5.0 [-41.3, 31.3] | inconclusive (90% CI wider than +-5) | -1.5 [-3.6, 0.5] |
| TD (proposed) vs ROAD (faithful) | 2 | 3.1 [-104.5, 110.8] | inconclusive (90% CI wider than +-5) | 1.5 [-6.8, 9.8] |
| TD (proposed) vs ROAD-norm (sensitivity) | 2 | -6.3 [-62.0, 49.4] | inconclusive (90% CI wider than +-5) | -5.9 [-18.9, 7.1] |
| ROAD (faithful) vs Static 50/50 | 2 | -8.1 [-79.5, 63.2] | inconclusive (90% CI wider than +-5) | -3.0 [-9.3, 3.3] |
| ROAD-norm (sensitivity) vs Static 50/50 | 2 | 1.3 [-18.1, 20.7] | inconclusive (90% CI wider than +-5) | 4.4 [-6.6, 15.3] |
| Static 50/50 vs Online SAC | 2 | 37.8 [-144.2, 219.9] | inconclusive (90% CI wider than +-5) | 78.7 [-12.5, 169.8] |
| TD (proposed) vs Online SAC | 2 | 32.8 [-185.6, 251.3] | inconclusive (90% CI wider than +-5) | 77.1 [-16.0, 170.3] |

(Equivalence is only supportable where the CI is narrower than the margin; with 2 seeds it never is. No formal margin was set in advance for convergence speed: it is descriptive.)

Per-run rows: results_runs.csv

## Mixer diagnostics

- TD (proposed): mean offline ratio 0.283 +- 0.005
- ROAD (faithful) s0: periods=745, counts={0.1: 151, 0.2: 152, 0.3: 152, 0.4: 146, 0.5: 144}, modal share after warm-up=0.20, mean R_q/arm={0.1: 0.142, 0.2: 0.143, 0.3: 0.143, 0.4: 0.137, 0.5: 0.135}, gap=0.008, 2SE=0.009 -> arms not separated by R_q (gap < 2 SE)
- ROAD (faithful) s1: periods=745, counts={0.1: 149, 0.2: 152, 0.3: 149, 0.4: 145, 0.5: 150}, modal share after warm-up=0.20, mean R_q/arm={0.1: 0.169, 0.2: 0.171, 0.3: 0.169, 0.4: 0.164, 0.5: 0.169}, gap=0.007, 2SE=0.009 -> arms not separated by R_q (gap < 2 SE)
- ROAD-norm (sensitivity) s0: periods=745, counts={0.1: 51, 0.2: 51, 0.3: 70, 0.4: 513, 0.5: 60}, modal share after warm-up=0.69, mean R_q/arm={0.1: 0.116, 0.2: 0.116, 0.3: 0.12, 0.4: 0.144, 0.5: 0.118}, gap=0.028, 2SE=0.015 -> arms separated by R_q
- ROAD-norm (sensitivity) s1: periods=745, counts={0.1: 318, 0.2: 51, 0.3: 74, 0.4: 266, 0.5: 36}, modal share after warm-up=0.43, mean R_q/arm={0.1: 0.181, 0.2: 0.159, 0.3: 0.163, 0.4: 0.174, 0.5: 0.153}, gap=0.028, 2SE=0.018 -> arms separated by R_q
