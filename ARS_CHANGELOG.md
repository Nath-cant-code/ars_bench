# ARS Task 3 - engineering and experiment log

Commits are made through GitHub Desktop (not the terminal).
Source: reconstructed from the delivery of steps 1-4 and the output pasted back after each step.
Result numbers are as pasted by the author from the runs; they have not been re-computed.
Authoritative records: per-run `*_metrics.json` (args, timing, machine/version sessions, mixer logs),
`step*.log` files, and git history. Add the git commit hash of the final code to the report.

## 1. Step history

| Step | Script | Machine | What changed / was produced |
|---|---|---|---|
| 1 | `step1_audit_fixes.py` | Mac | Verified both v1 folders byte-identical and equal to the original files (SHA-256 embedded in the script). Patched `utils.py`, `sac_agent.py`, `train.py`, `data_collector.py` (details in 1.1). Wrote `.gitignore`. 28-check smoke test on Pendulum. |
| 2 | `step2_pendulum_data.py` | Mac (+ Colab T4) | Added `norm_refs.py`. Renamed the old 5k Pendulum dataset to `offline_dataset_Pendulum-v1_5k_old.pkl`. Regenerated the Pendulum dataset (20k steps, seed 0). Measured R_random and R_ref. Ran the Pendulum online baseline (5 seeds x 20k). Colab: CQL pretrain, 5 seeds x 30k gradient steps (T4). |
| 3 | `step3_mixers.py` | Mac (+ Colab T4) | Added `mixers.py`; `sac_agent.update()` now also returns per-sample `td_abs`; `train.py` got `--mix` and its parameters. Mixer unit tests and short runs for all 5 mixers incl. disconnect/resume. Ran 25 Pendulum hybrid runs (5 methods x 5 seeds). Colab: CQL pretrain for BipedalWalker, 2 seeds x 50k. |
| 4 | `step4_bpw_runs.py` | Mac | No code change. BipedalWalker: online, hybrid static, ROAD, TD; 2 seeds x 150k steps; serial, interleaved by seed block. |
| 5 | `step5_road_norm_analysis.py` + `analyze.py` | Mac | Added `--mix road_norm` (ROAD with rewards divided by the running std of R_q; c=2 unchanged) in `mixers.py` / `train.py`; wrote `analyze.py` (RQ1/RQ2 tables, paired CIs, figures). Ran road_norm: BipedalWalker s0-1, Pendulum s0-4. |

Code versions (SHA-256 prefixes):
- after step 1: utils `0f4e46c7be1c4dcd`, sac_agent `ed64c3bb34928832`, train `9a836d00263c806e`, data_collector `9051002348eb1842`
- after step 2: + norm_refs `81b181190960eaee`
- after step 3: sac_agent `ee903a30363c4e26`, train `1858aecb2228ace6`, + mixers `284e5cbc6bc96d25` (utils, data_collector, norm_refs unchanged)
- after step 5: mixers `251a8adfca49693f`, train `c9a380e0137a6e10`; `analyze.py` lives in `ars_bench/` (not in the env folders)
- `buffer.py`, `networks.py`, `bench.py`, `requirements.txt` were never modified.

### 1.1 Step 1 changes (audit fixes)
- Checkpoint interval fits run length (Pendulum 2k, BipedalWalker 10k).
- `--outdir`; seed in all output names (`<env>_<mode>_s<seed>_*`); fresh runs refuse to replace existing outputs without `--overwrite`; dataset save is atomic.
- CQL penalty: all 3n actions evaluated at s with one batched critic call (unit-tested against a naive loop).
- Timers cover only sampling + mixing + `update()` (device-synchronised) and env stepping; evaluation, checkpoint I/O and pauses excluded.
- RNG states saved in checkpoints and restored on resume; the episode in progress is lost on resume.
- Fixed evaluation seeds (100000 + i), 10 evaluation episodes, sustained-threshold convergence metric.
- Full-state pretrain file (weights, target critic, optimisers) via `--mode pretrain`, shared by all hybrids of a seed; loads with `map_location` (T4 file loads on the CPU-only Mac).
- `update()` returns tensors (no `.item()` syncs). New `--device` and `--threads` (default 4, logged). Every metrics file records host, device, threads, Python/torch/numpy/gymnasium versions.
- Preset changes: Pendulum pretrain 30k, eval every 1k; BipedalWalker online 150k, pretrain 50k; 10 eval episodes.

### 1.2 Step 3 mixers (hybrid fine-tuning)
- `static`: 50/50 (128/128).
- `td` (proposed): offline ratio = 0.1 + 0.4 * d_on / (d_on + d_off); d = moving average (beta 0.99) of the mean per-sample |TD| of the online / offline part of the batch; |TD| = mean of the two critics' |TD| computed in the critic update; first update uses 0.3. Hyperparameters: min, max, beta.
- `td_inv`: d_on and d_off swapped (ablation). `td_nosmooth`: beta = 0 (ablation).
- `road` (baseline): sliding-window UCB over {0.1..0.5}; period 200 env steps; c = 2.0, kappa = 1, tau = 1000 (never slides: 95 periods Pendulum, 745 BipedalWalker); R_q = Delta_off - kappa * Delta_on with min of twin critics, 256 samples per buffer; each untried arm played once first; N windowed. Hyperparameters: arms, c, kappa, tau, period, R_q batch. Arm and R_q logged for every period.
- Mixer time logged separately (`timing.mixer_s`) inside `online_update_s`.

## 2. Decisions and deviations to state in the paper
- Pendulum R_ref = collector last-20 mean (-166.9), because last-100 covers the whole 100-episode collection including random warm-up; BipedalWalker R_ref = last-100 mean (281.2). R_random measured on 100 episodes with the fixed eval seeds (Pendulum -1253.6, BipedalWalker -99.0). Normalised = 100 (R - R_random) / (R_ref - R_random).
- CQL pretraining on Colab T4, fine-tuning on the Mac: float results differ slightly between devices. Evaluating the same BipedalWalker pretrain files gave different post-pretrain scores on Colab and on the Mac (see 3.4).
- Self-collected SAC replay datasets, not D4RL; the BipedalWalker dataset (300k steps) is twice the 150k online budget and shares algorithm/seed with the online baseline.
- SAC backbone with CQL in pretraining only (preset weights 1.0 / 0.5, not 5.0); 2x256 critic; lr 3e-4; no orthogonal init; 20k / 150k steps, not 1M; 5 / 2 seeds.
- ROAD: period 200 env steps, min of twin critics, windowed N, tau untuned (never slides), R_q unnormalised.
- ROAD-norm (sensitivity variant, fixed in advance, no sweep over c): R_q divided by the std of all R_q recorded so far, c = 2 unchanged. Reported next to faithful ROAD whatever the outcome; its timing is not part of the interleaved RQ1 blocks.
- Analysis rules (analyze.py): R_ref Pendulum last-20 / BipedalWalker last-100; convergence = trailing 3-eval mean stays >= 90% of the mean static final (per environment); RQ1 verdict from the paired 95% CI of (ROAD - TD)/ROAD against 20%; RQ2 equivalence = paired 90% CI of the final-score difference inside +-5 points; resumed runs excluded from timing; no formal margin for convergence speed (descriptive).
- No 25/75 or 75/25 mixes, no BipedalWalker ablations, no meta-gradient baseline.
- RQ1 timing: Mac only, serial, interleaved seed blocks, 4 threads; resumed runs flagged.

## 3. Results as reported

### 3.1 Datasets and references
- Pendulum dataset: 100 episodes, last-100 mean -412.6, median -230.3, max -0.6, fraction >= target (-250) 0.64; 207 updates/s on the Mac.
- References: Pendulum R_random -1253.6, R_ref last-100 -412.6 / last-20 -166.9. BipedalWalker R_random -99.0, R_ref last-100 281.2 / last-20 287.5.

### 3.2 Pendulum online baseline (5 seeds, 20k steps)
| seed | final | best | first >= -250 | sustained | online_total_s |
|---|---|---|---|---|---|
| 0 | -179.9 | -175.6 | 4000 | 6000 | 113 |
| 1 | -186.2 | -185.3 | 5000 | 6000 | 111 |
| 2 | -185.3 | -184.1 | 5000 | 6000 | 110 |
| 3 | -180.4 | -177.2 | 4000 | 6000 | 110 |
| 4 | -186.9 | -185.8 | 5000 | 12000 | 111 |

Colab post-pretrain (seeds 0-4): -187.5, -187.8, -188.5, -188.6, -188.1.

### 3.3 Pendulum hybrids (5 seeds, 20k steps; mean +- sd over seeds)
| method | final norm | post-pretrain norm | online_total_s | mixer_s | mean offline ratio |
|---|---|---|---|---|---|
| static | 99.4 +- 0.3 | 98.0 | 101 +- 11.9 | 0.06 | 0.5 |
| road | 99.4 +- 0.5 | 98.0 | 100 +- 10.5 | 0.28 | - |
| td | 99.5 +- 0.3 | 98.0 | 106 +- 13.7 | 0.58 | 0.222 |
| td_inv | 99.4 +- 0.3 | 98.0 | 105 +- 12.3 | 0.56 | 0.369 |
| td_nosmooth | 99.4 +- 0.3 | 98.0 | 102 +- 15.7 | 0.55 | 0.223 |

ROAD arm selection (5 seeds): about 15-29 periods per arm out of 95, modal-arm share 0.26-0.31, R_q range roughly 0.5-2.5.
Reading: all methods start at about 98 normalised points (ceiling), so Pendulum cannot separate the methods; time differences are within run-to-run noise.

### 3.4 BipedalWalker (2 seeds, 150k steps)
Colab post-pretrain (T4): seed 0 -22.4, seed 1 62.9. Post-pretrain as evaluated on the Mac when loaded by the hybrids: seed 0 -5.8, seed 1 102.2.

| method | seed | final | best | norm final | first >= 200 | sustained | online_total_s | mixer_s | ratio |
|---|---|---|---|---|---|---|---|---|---|
| online | 0 | 58.3 | 103.4 | 41.4 | none | none | 756 | 0 | - |
| online | 1 | 268.6 | 271.1 | 96.7 | 115000 | 120000 | 679 | 0 | - |
| static | 0 | 311.7 | 313.9 | 108.0 | 15000 | 25000 | 786 | 0.4 | - |
| static | 1 | 302.8 | 315.5 | 105.7 | 10000 | 30000 | 780 | 0.4 | - |
| road | 0 | 237.9 | 314.3 | 88.6 | 20000 | 25000 | 751 | 2.1 | - |
| road | 1 | 314.9 | 319.3 | 108.9 | 15000 | 25000 | 746 | 2.0 | - |
| td | 0 | 314.6 | 318.7 | 108.8 | 15000 | 25000 | 760 | 3.3 | 0.279 |
| td | 1 | 262.0 | 316.9 | 95.0 | 10000 | 20000 | 749 | 3.4 | 0.286 |

ROAD arm selection: 745 periods per seed, counts about 145-152 per arm, modal share 0.20 (uniform), mean R_q per arm 0.13-0.14 (seed 0) and 0.16-0.17 (seed 1), i.e. no separation between arms.

## 4. Caveats and limits to state
- Two BipedalWalker seeds support no significance claim; seed-to-seed spread is large (online 58.3 vs 268.6).
- Final score is the mean of the last 3 evaluations; the gaps between `final` and `best` for road s0 and td s1 come from late dips, not from a systematic difference.
- RQ1: mixer time is about 0.3-0.6% of online time for all adaptive methods; the 20% hypothesis is not supported by these runs. Time differences between methods (about 4% on BipedalWalker) are inside run-to-run variation until a paired analysis says otherwise.
- ROAD with c = 2 and unnormalised R_q behaves like uniform arm selection in this setting; whether a rescaled c changes this has not been tested.
- Pendulum is at ceiling from the start (post-pretrain about 98 normalised points).

## 5. Reproduce (Mac, venv active, in ars_bench/)
1. `python step1_audit_fixes.py` -> `python step2_pendulum_data.py --only dataset refs` -> (Colab Pendulum pretrain, 5 seeds) -> `python step2_pendulum_data.py --only online`
2. `python step3_mixers.py` -> (Colab BipedalWalker pretrain, 2 seeds) -> `python step3_mixers.py --only hybrids`
3. `python step4_bpw_runs.py --smoke` -> `python step4_bpw_runs.py`
Steps 1-2 cannot be re-run after step 3 (they check for the older code).

## 6. AI-use declaration (current)
"I used Claude (Anthropic) for code auditing and modification, a benchmarking script, literature checking, experiment planning and draft paper wording. I reviewed the outputs and take responsibility for the submitted work."

## 7. Open items
- Verify the submission date on Moodle (plan for 16 Dec).
- Verify the IJCAI 2026 acceptance of ROAD before citing it as such.
- Run `python analyze.py`, read `analysis_out/analysis_report.md`, then fix the paper's claims (Option B wording).
- Remaining work: paper (4 pages), demo script, repo README/cleanup, final submission checklist.
