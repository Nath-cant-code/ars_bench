#!/usr/bin/env python3
"""STEP 5 - ROAD sensitivity variant (road_norm) + analysis framework.

Run from ars_bench/ with the venv python:
  python step5_road_norm_analysis.py                  # apply code + tests              (~2 min)
  python step5_road_norm_analysis.py --only runs      # road_norm: BipedalWalker s0,s1 then Pendulum s0-4 (~45 min)
  python analyze.py                                   # tables, verdicts, figures -> analysis_out/
Options: --check-only | --only apply smoke runs | --seeds-bpw 0 1 | --seeds-pen 0 1 2 3 4

ROAD sensitivity variant, fixed in advance (no sweep over c): road_norm divides the recorded R_q by
their running standard deviation before the UCB step, so the exploration bonus (c = 2, unchanged)
is commensurate with the reward scale. It is reported as a sensitivity run next to the faithful
ROAD, whatever the outcome; it is not part of the original ROAD paper. Its timing is NOT part of the
interleaved timing blocks (different time of day / thermal state): use the faithful ROAD runs for RQ1.

Code: patches mixers.py and train.py (--mix road_norm) in both folders (byte-identity checked) and
writes analyze.py into ars_bench/. Step 3's code must be present. Never re-run steps 1-4 after this.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

FOLDERS = ("ARS_DEMO2_PEN_v1", "ARS_DEMO2_BPW_v1")
PREV = {
    "utils.py": "0f4e46c7be1c4dcd25585d0f7e1ed428baa83bf931586dfacbc15fe8e764828e",
    "sac_agent.py": "ee903a30363c4e2616dd864f830a428c20a6d40505e965a975e41560e831a048",
    "train.py": "1858aecb2228ace6ece6819e818d005773df09e70c671cad3adfc2ee2c600903",
    "mixers.py": "284e5cbc6bc96d25bff480293e6e4bda161d431022738db8d08920b1c9008249",
    "data_collector.py": "9051002348eb18423925b71ac06430603cb44a09b298591760992bd131bf0c2e",
    "norm_refs.py": "81b181190960eaeeec247a80a7cda9aa5b236608cd0ae7fa12af8c17353202a8",
}
NEW = {}
NEW["mixers.py"] = r'''"""Offline/online batch-mix controllers for hybrid fine-tuning (TASK 3).
Every controller picks n_off, the number of offline transitions in the next batch of B
(the other B - n_off come from the online buffer), and is updated after each gradient step.
  static      : fixed ratio (default 0.5 = the 50/50 baseline)
  td          : ratio = lo + (hi - lo) * d_on / (d_on + d_off), d_* = moving average (beta) of the
                mean |TD error| of the online / offline part of the batch   [proposed heuristic]
  td_inv      : same with d_on and d_off swapped                            [ablation]
  td_nosmooth : td with beta = 0 (no moving average)                        [ablation]
  road        : faithful ROAD (Yang et al., 2026): sliding-window UCB over ratios Lambda, reward
                R_q = Delta_off - kappa * Delta_on (Eq. 6, 7); one arm per period of env steps
  road_norm   : road with the rewards divided by the std of all R_q recorded so far, so the UCB
                bonus (c = 2, unchanged) is commensurate with the reward scale. Sensitivity variant
                chosen in advance (no tuning of c); NOT part of the original ROAD paper.
"""
import math
from collections import deque
import numpy as np
import torch


class Mixer:
    name = "base"

    def __init__(self, batch_size):
        self.B = int(batch_size)

    def _n(self, ratio):
        return int(min(max(round(ratio * self.B), 1), self.B - 1))

    def n_off(self, t):
        raise NotImplementedError

    def observe(self, t, out, n_off, agent, off_buf, on_buf):
        pass

    def state(self):
        return {}

    def load(self, s):
        pass

    def report(self):
        return {"name": self.name}


class StaticMixer(Mixer):
    name = "static"

    def __init__(self, batch_size, ratio=0.5):
        super().__init__(batch_size)
        self.ratio = ratio

    def n_off(self, t):
        return self._n(self.ratio)

    def report(self):
        return {"name": self.name, "ratio": self.ratio}


class TDMixer(Mixer):
    def __init__(self, batch_size, lo=0.1, hi=0.5, beta=0.99, invert=False, name="td",
                 log_every=200):
        super().__init__(batch_size)
        self.lo, self.hi, self.beta, self.invert, self.name, self.log_every = lo, hi, beta, invert, name, log_every
        self.d_off = self.d_on = None
        self.ratio = 0.5 * (lo + hi)          # used for the first update only
        self.ratio_sum, self.count, self.trace = 0.0, 0, []

    def n_off(self, t):
        return self._n(self.ratio)

    def observe(self, t, out, n_off, agent, off_buf, on_buf):
        td = out["td_abs"]
        d_off, d_on = torch.stack([td[:n_off].mean(), td[n_off:].mean()]).tolist()
        b = self.beta
        self.d_off = d_off if self.d_off is None else b * self.d_off + (1 - b) * d_off
        self.d_on = d_on if self.d_on is None else b * self.d_on + (1 - b) * d_on
        num = self.d_off if self.invert else self.d_on
        self.ratio_sum += self.ratio
        self.count += 1
        self.ratio = self.lo + (self.hi - self.lo) * num / (self.d_on + self.d_off + 1e-12)
        if t % self.log_every == 0:
            self.trace.append([t, self.ratio, self.d_on, self.d_off])

    def state(self):
        return dict(d_off=self.d_off, d_on=self.d_on, ratio=self.ratio, ratio_sum=self.ratio_sum,
                    count=self.count, trace=self.trace)

    def load(self, s):
        self.d_off, self.d_on, self.ratio = s["d_off"], s["d_on"], s["ratio"]
        self.ratio_sum, self.count, self.trace = s["ratio_sum"], s["count"], s["trace"]

    def report(self):
        return dict(name=self.name, lo=self.lo, hi=self.hi, beta=self.beta, invert=self.invert,
                    mean_ratio=self.ratio_sum / max(self.count, 1), trace=self.trace)


class RoadMixer(Mixer):
    name = "road"

    def __init__(self, batch_size, start, arms=(0.1, 0.2, 0.3, 0.4, 0.5), period=200, c=2.0,
                 kappa=1.0, tau=1000, rq_batch=256, norm=False):
        super().__init__(batch_size)
        self.norm, self.name = norm, ("road_norm" if norm else "road")
        self.start, self.arms, self.period, self.c = start, list(arms), period, c
        self.kappa, self.tau, self.rq_batch = kappa, tau, rq_batch
        self.records = deque(maxlen=tau)      # sliding window: (arm index, R_q) of the last tau periods
        self.cur, self.k_done, self.log = None, 0, []

    def _select(self):
        counts, sums = np.zeros(len(self.arms)), np.zeros(len(self.arms))
        for a, r in self.records:
            counts[a] += 1
            sums[a] += r
        untried = np.flatnonzero(counts == 0)
        if untried.size:                       # each untried arm is played once first
            return int(untried[0])
        k = self.k_done + 1
        scale = 1.0
        if self.norm and len(self.records) > 1:
            scale = float(np.std([r for _, r in self.records]))
            scale = scale if scale > 1e-8 else 1.0
        ucb = sums / counts / scale + np.sqrt(self.c * math.log(min(k, self.tau)) / counts)
        return int(np.argmax(ucb))

    def n_off(self, t):
        if self.cur is None or (t - self.start) % self.period == 0:
            self.cur = self._select()
        return self._n(self.arms[self.cur])

    @torch.no_grad()
    def _rq(self, agent, off_buf, on_buf):
        def delta(buf):                        # E_{s~D, a~pi} Q(s,a) - E_{(s,a)~D} Q(s,a), Q = min of twins
            s, a, _, _, _ = buf.sample(self.rq_batch)
            pa, _ = agent.actor(s, with_logprob=False)
            q_pi = torch.min(*agent.critic(s, pa))
            q_d = torch.min(*agent.critic(s, a))
            return (q_pi - q_d).mean()
        return (delta(off_buf) - self.kappa * delta(on_buf)).item()

    def observe(self, t, out, n_off, agent, off_buf, on_buf):
        if (t - self.start + 1) % self.period == 0:       # period finished
            r = self._rq(agent, off_buf, on_buf)
            self.records.append((self.cur, r))
            self.k_done += 1
            self.log.append([self.k_done, t, self.arms[self.cur], r])

    def state(self):
        return dict(records=list(self.records), cur=self.cur, k_done=self.k_done, log=self.log)

    def load(self, s):
        self.records = deque(s["records"], maxlen=self.tau)
        self.cur, self.k_done, self.log = s["cur"], s["k_done"], s["log"]

    def report(self):
        return dict(name=self.name, norm=self.norm, arms=self.arms, period=self.period, c=self.c,
                    kappa=self.kappa,
                    tau=self.tau, rq_batch=self.rq_batch, log=self.log)


def make_mixer(args, update_after):
    B = args.batch_size
    if args.mix == "static":
        return StaticMixer(B)
    if args.mix in ("td", "td_inv", "td_nosmooth"):
        return TDMixer(B, args.mix_min, args.mix_max,
                       0.0 if args.mix == "td_nosmooth" else args.td_beta,
                       invert=args.mix == "td_inv", name=args.mix)
    if args.mix in ("road", "road_norm"):
        return RoadMixer(B, update_after, period=args.road_period, c=args.road_c,
                         kappa=args.road_kappa, tau=args.road_tau, rq_batch=args.road_rq_batch,
                         norm=args.mix == "road_norm")
    raise ValueError(args.mix)
'''

NEW["train.py"] = r'''"""Modes: online | offline | pretrain | hybrid.
  online   : SAC from scratch (environment interaction only).
  offline  : CQL-SAC on the offline dataset, evaluated every --eval_every gradient steps.
  pretrain : CQL-SAC on the offline dataset for --pretrain_steps; saves the FULL training state
             (weights, target critic, optimisers) to <outdir>/<env>_pretrain_s<seed>.pt, shared by
             every hybrid run of that seed (load it with --pretrained).
  hybrid   : offline pretrain (or --pretrained <file>), then online fine-tuning; the offline/online
             batch mix is set by --mix {static (50/50), td, td_inv, td_nosmooth, road, road_norm}
             (see mixers.py).
Outputs: <outdir>/<env>_<mode>_s<seed>_{ckpt.pt, metrics.json, curve.png, sac.pt}; hybrid runs use
<env>_hybrid_<mix>_s<seed>_*.
Checkpoints every --ckpt_every steps (env steps online, gradient steps offline/pretrain);
--resume continues after a disconnect. A fresh run refuses to replace existing outputs unless
--overwrite is given.
Timers (metrics["timing"]) cover only batch sampling + mixing + update() (device-synchronised) and
environment interaction; evaluation, checkpoint I/O and pauses between sessions are excluded.
Example: python train.py --env Pendulum-v1 --mode hybrid --pretrained pretrained/Pendulum-v1_pretrain_s0.pt"""
import argparse
import os
import sys
import time
import numpy as np
import torch

from utils import (configure, sync, run_info, set_seed, rng_state, set_rng_state, make_env,
                   env_dims, check_dims, evaluate, plot_curve, steps_to_target,
                   steps_to_sustained, get_preset, atomic_save, atomic_json, atomic_buffer_save,
                   restore_buffer, EVAL_SEED_BASE)
from buffer import ReplayBuffer
from mixers import make_mixer
from sac_agent import SACAgent


def update_after_steps(args, hybrid):
    return (max(args.hybrid_update_after, args.batch_size - args.batch_size // 2) if hybrid
            else max(args.update_after, args.batch_size))


def cat_batches(b1, b2):
    return tuple(torch.cat([x, y], dim=0) for x, y in zip(b1, b2))


def log_eval(hist, x, ret, t0, tag):
    hist["x"].append(x); hist["ret"].append(ret)
    print(f"[{tag}] step {x:>7} | avg reward {ret:9.1f} | time {time.time() - t0:6.0f}s", flush=True)


def run_eval(agent, args, lim):
    return evaluate(agent, args.env, lim, args.eval_episodes, seed_base=args.eval_seed_base)


def run_offline_phase(agent, offline_buf, args, lim, hist, t0, steps, tag, dev, timing,
                      record=True, start=0, on_ckpt=None):
    for g in range(start + 1, steps + 1):
        sync(dev); tu = time.perf_counter()
        agent.update(offline_buf.sample(args.batch_size), cql_alpha=args.cql_alpha)
        sync(dev); timing[f"{tag}_update_s"] += time.perf_counter() - tu
        timing[f"{tag}_updates"] += 1
        if record and g % args.eval_every == 0:
            log_eval(hist, g, run_eval(agent, args, lim), t0, tag)
        if on_ckpt and g % args.ckpt_every == 0:
            on_ckpt(g)


def run_online_phase(agent, args, lim, hist, t0, dev, timing, offline_buf=None, start=0,
                     online_buf=None, on_ckpt=None, act_rng=None, mixer=None):
    env = make_env(args.env, args.seed, render_mode=None)
    if act_rng is not None:  # resume: continue the random-warm-up action stream
        env.action_space.np_random.bit_generator.state = act_rng
    obs_dim, act_dim, _ = env_dims(env)
    if online_buf is None:
        online_buf = ReplayBuffer(obs_dim, act_dim, max(args.replay_size, args.online_steps), dev)
    hybrid = offline_buf is not None
    update_after = update_after_steps(args, hybrid)
    tag = "hybrid-online" if hybrid else "online"

    o, _ = env.reset(seed=args.seed + start)
    for t in range(start + 1, args.online_steps + 1):
        te = time.perf_counter()
        if not hybrid and t <= args.start_steps:
            a = env.action_space.sample() / lim
        else:
            a = agent.act(o)
        o2, r, term, trunc, _ = env.step(a * lim)
        online_buf.add(o, a, r, o2, float(term))
        o = o2
        if term or trunc:
            o, _ = env.reset()
        timing["online_env_s"] += time.perf_counter() - te
        timing["online_env_steps"] += 1

        if t >= update_after:
            sync(dev); tu = time.perf_counter()
            if hybrid:
                n_off = mixer.n_off(t)
                tm = time.perf_counter() - tu
                batch = cat_batches(offline_buf.sample(n_off),
                                    online_buf.sample(args.batch_size - n_off))
                out = agent.update(batch, cql_alpha=args.finetune_cql_alpha)
                sync(dev); tm2 = time.perf_counter()
                mixer.observe(t, out, n_off, agent, offline_buf, online_buf)
                sync(dev)
                timing["mixer_s"] = timing.get("mixer_s", 0.0) + tm + time.perf_counter() - tm2
            else:
                agent.update(online_buf.sample(args.batch_size), cql_alpha=args.finetune_cql_alpha)
            sync(dev); timing["online_update_s"] += time.perf_counter() - tu
            timing["online_updates"] += 1

        if t % args.eval_every == 0:
            log_eval(hist, t, run_eval(agent, args, lim), t0, tag)
        if on_ckpt and t % args.ckpt_every == 0:
            on_ckpt(t, online_buf, env)
    env.close()
    return online_buf


# argparse manages the configurations; defaults come from the per-env preset in
# utils.ENV_PRESETS and can be overridden on the command line.
def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--env", default="Pendulum-v1")
    cfg = get_preset(pre.parse_known_args()[0].env)

    p = argparse.ArgumentParser(parents=[pre])
    p.add_argument("--mode", default="hybrid", choices=["online", "offline", "hybrid", "pretrain"])
    p.add_argument("--dataset", default=None, help="default: ./offline_dataset_<env>.pkl")
    p.add_argument("--online_steps", type=int, default=cfg["online_steps"])
    p.add_argument("--offline_steps", type=int, default=cfg["offline_steps"], help="grad steps (offline mode)")
    p.add_argument("--pretrain_steps", type=int, default=cfg["pretrain_steps"],
                   help="grad steps (pretrain mode / hybrid pretrain)")
    p.add_argument("--start_steps", type=int, default=cfg["start_steps"])
    p.add_argument("--update_after", type=int, default=cfg["update_after"])
    p.add_argument("--hybrid_update_after", type=int, default=cfg["hybrid_update_after"])
    p.add_argument("--batch_size", type=int, default=cfg["batch_size"])
    p.add_argument("--replay_size", type=int, default=cfg["replay_size"],
                   help="online buffer capacity (effective: max(replay_size, online_steps))")
    p.add_argument("--cql_alpha", type=float, default=cfg["cql_alpha"],
                   help="CQL weight in offline/pretrain phase (0 = plain SAC)")
    p.add_argument("--finetune_cql_alpha", type=float, default=cfg["finetune_cql_alpha"])
    p.add_argument("--eval_every", type=int, default=cfg["eval_every"])
    p.add_argument("--eval_episodes", type=int, default=cfg["eval_episodes"])
    p.add_argument("--eval_seed_base", type=int, default=EVAL_SEED_BASE,
                   help="evaluation episode i starts from reset(seed=eval_seed_base+i), all runs")
    p.add_argument("--target_return", type=float, default=cfg["target_return"])
    p.add_argument("--solved_return", type=float, default=cfg["solved_return"])
    p.add_argument("--ckpt_every", type=int, default=cfg["ckpt_every"])
    p.add_argument("--resume", action="store_true",
                   help="continue from <outdir>/<env>_<mode>_s<seed>_ckpt.pt")
    p.add_argument("--overwrite", action="store_true",
                   help="allow a fresh run to replace existing outputs of the same run name")
    p.add_argument("--pretrained", default=None,
                   help="hybrid only: a pretrain-mode file (full state) or an older *_sac.pt "
                        "(weights only); skips pretraining")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mix", default="static",
                   choices=["static", "td", "td_inv", "td_nosmooth", "road", "road_norm"],
                   help="hybrid only: offline/online batch-mix controller (mixers.py)")
    p.add_argument("--mix_min", type=float, default=0.1, help="td*: minimum offline ratio")
    p.add_argument("--mix_max", type=float, default=0.5, help="td*: maximum offline ratio")
    p.add_argument("--td_beta", type=float, default=0.99, help="td/td_inv: moving-average factor")
    p.add_argument("--road_period", type=int, default=200, help="road: env steps per bandit period")
    p.add_argument("--road_c", type=float, default=2.0)
    p.add_argument("--road_kappa", type=float, default=1.0)
    p.add_argument("--road_tau", type=int, default=1000, help="road: sliding window (periods)")
    p.add_argument("--road_rq_batch", type=int, default=256, help="road: R_q batch per buffer")
    p.add_argument("--outdir", default=".", help="all outputs are written here")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--threads", type=int, default=4, help="torch CPU threads (logged)")
    p.add_argument("--stop_at", type=int, default=None, help=argparse.SUPPRESS)  # tests: exit 3 after this checkpoint
    args = p.parse_args()

    target, solved = args.target_return, args.solved_return
    dataset = args.dataset or f"./offline_dataset_{args.env}.pkl"
    os.makedirs(args.outdir, exist_ok=True)
    run_tag = f"hybrid_{args.mix}" if args.mode == "hybrid" else args.mode
    stem = os.path.join(args.outdir, f"{args.env}_{run_tag}_s{args.seed}")
    ckpt_path, buf_ckpt = f"{stem}_ckpt.pt", f"{stem}_ckpt_online_buf.pkl"
    metrics_path = f"{stem}_metrics.json"
    existing = [f for f in (ckpt_path, metrics_path) if os.path.exists(f)]
    if existing and not args.resume and not args.overwrite:
        sys.exit(f"[stop] outputs already exist for this run: {existing}\n"
                 f"       use --resume to continue it, or --overwrite to start again")

    dev = configure(args.device, args.threads)
    set_seed(args.seed)
    info = run_info(dev)
    print(f"Device: {dev} | threads: {info['threads']} | host: {info['host']} | env: {args.env} "
          f"| mode: {args.mode}{'/' + args.mix if args.mode == 'hybrid' else ''} | seed: {args.seed} "
          f"| outdir: {args.outdir}")

    probe = make_env(args.env, args.seed, render_mode=None)
    obs_dim, act_dim, lim = env_dims(probe)
    probe.close()
    check_dims(args.env, obs_dim, act_dim, lim)
    print(f"obs_dim={obs_dim} act_dim={act_dim} act_limit={lim} | target={target} solved={solved} "
          f"| cql_alpha={args.cql_alpha}")
    agent = SACAgent(obs_dim, act_dim, dev)

    hist = {"x": [], "ret": []}
    state = {"phase": "pretrain" if args.mode in ("hybrid", "pretrain") else args.mode, "step": 0}
    timing = dict(pretrain_update_s=0.0, pretrain_updates=0, offline_update_s=0.0,
                  offline_updates=0, online_update_s=0.0, online_updates=0,
                  online_env_s=0.0, online_env_steps=0)
    sessions, pretrained_from, saved_act_rng, saved_mixer, elapsed = [info], None, None, None, 0.0
    mixer = (make_mixer(args, update_after_steps(args, True)) if args.mode == "hybrid" else None)
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        if ck["state"]["phase"] == "done":
            print(f"Run already complete ({ckpt_path}); nothing to do.")
            return
        agent.load_state(ck["agent"])
        hist, state, elapsed = ck["hist"], ck["state"], ck["elapsed"]
        timing.update(ck.get("timing", {}))
        sessions = ck.get("sessions", []) + [info]
        pretrained_from = ck.get("pretrained_from")
        saved_act_rng = ck.get("act_rng")
        if mixer is not None and ck.get("mixer") is not None:
            mixer.load(ck["mixer"])
        set_rng_state(ck.get("rng"))
        print(f"Resumed {ckpt_path}: phase={state['phase']} step={state['step']}")
        if len({s["host"] for s in sessions}) > 1:
            print("[warn] this run now spans several machines: its timing is not comparable")
    elif args.resume:
        print("No checkpoint found; starting fresh")
    t0 = time.time() - elapsed

    xlabel = {"online": "Env steps",
              "offline": "Gradient steps (no env interaction in training)",
              "pretrain": "Gradient steps (no env interaction in training)",
              "hybrid": "Online env steps (after offline pretrain)"}[args.mode]

    def write_progress(phase, step, complete=False):
        conv = steps_to_target(hist["x"], hist["ret"], target) if target is not None else None
        sustained = steps_to_sustained(hist["x"], hist["ret"], target) if target is not None else None
        solved_step = steps_to_target(hist["x"], hist["ret"], solved) if solved is not None else None
        final_avg = float(np.mean(hist["ret"][-3:])) if hist["ret"] else None
        best = float(max(hist["ret"])) if hist["ret"] else None
        if hist["x"]:
            plot_curve(hist["x"], hist["ret"], f"{stem}_curve.png",
                       f"{args.env} - {args.mode} SAC (seed {args.seed})", xlabel, target, solved)
        tim = dict(timing, online_total_s=timing["online_update_s"] + timing["online_env_s"])
        atomic_json(dict(history=hist, convergence_step=conv, sustained_convergence_step=sustained,
                         solved_step=solved_step, final_avg_reward=final_avg, best_reward=best,
                         target=target, solved_return=solved,
                         eval_seeds=list(range(args.eval_seed_base,
                                               args.eval_seed_base + args.eval_episodes)),
                         timing=tim, sessions=sessions, pretrained_from=pretrained_from,
                         mixer=(mixer.report() if mixer is not None else None),
                         progress=dict(phase=phase, step=step, complete=complete),
                         args=vars(args)), metrics_path)
        return conv, solved_step, final_avg, best

    def checkpoint(phase, step, online_buf=None, env=None):
        if online_buf is not None:  # buffer first, ckpt second (ckpt = commit marker)
            atomic_buffer_save(online_buf, buf_ckpt)
        atomic_save(dict(agent=agent.state(), state=dict(phase=phase, step=step), hist=hist,
                         elapsed=time.time() - t0, timing=timing, rng=rng_state(),
                         act_rng=(env.action_space.np_random.bit_generator.state
                                  if env is not None else None),
                         sessions=sessions, pretrained_from=pretrained_from,
                         mixer=(mixer.state() if mixer is not None else None)), ckpt_path)
        write_progress(phase, step)
        print(f"[ckpt] {phase} step {step} -> {ckpt_path}", flush=True)
        if args.stop_at is not None and step == args.stop_at and phase != "done":
            print(f"[test] simulated disconnect after {phase} step {step}")
            sys.exit(3)

    offline_buf = None
    if args.mode != "online":
        offline_buf = ReplayBuffer.load(dataset, dev)
        print(f"Loaded {offline_buf.size} offline transitions from {dataset}")

    if state["phase"] == "offline":
        run_offline_phase(agent, offline_buf, args, lim, hist, t0, args.offline_steps, "offline",
                          dev, timing, start=state["step"],
                          on_ckpt=lambda g: checkpoint("offline", g))
        state = {"phase": "done", "step": 0}

    if state["phase"] == "pretrain":
        if args.mode == "hybrid" and args.pretrained:
            kind, meta = agent.load_any(args.pretrained)
            if meta.get("env") not in (None, args.env):
                sys.exit(f"[stop] {args.pretrained} was pretrained on {meta['env']}, not {args.env}")
            if meta.get("seed") not in (None, args.seed):
                print(f"[warn] {args.pretrained} has seed {meta['seed']} but this run uses seed {args.seed}")
            pretrained_from = dict(path=args.pretrained, kind=kind,
                                   meta={k: v for k, v in meta.items() if k != "rng"})
            print(f"Loaded pretrained {kind} state from {args.pretrained} (pretraining skipped)")
        else:
            run_offline_phase(agent, offline_buf, args, lim, hist, t0, args.pretrain_steps,
                              "pretrain", dev, timing, record=False, start=state["step"],
                              on_ckpt=lambda g: checkpoint("pretrain", g))
        log_eval(hist, 0, run_eval(agent, args, lim), t0, "post-pretrain")
        if args.mode == "pretrain":
            atomic_save(dict(agent=agent.state(),
                             meta=dict(env=args.env, seed=args.seed, pretrain_steps=args.pretrain_steps,
                                       cql_alpha=args.cql_alpha, batch_size=args.batch_size,
                                       dataset=os.path.basename(dataset), dataset_size=offline_buf.size,
                                       post_pretrain_eval=hist["ret"][-1],
                                       pretrain_update_s=timing["pretrain_update_s"],
                                       sessions=sessions)), f"{stem}.pt")
            print(f"Saved full pretrain state -> {stem}.pt")
            state = {"phase": "done", "step": 0}
        else:
            agent.save(f"{stem}_pretrained_sac.pt")
            state = {"phase": "online", "step": 0}
            checkpoint("online", 0)

    if state["phase"] == "online":
        online_buf = None
        if state["step"] > 0:
            if os.path.exists(buf_ckpt):
                online_buf = restore_buffer(buf_ckpt, max(args.replay_size, args.online_steps),
                                            n=state["step"], dev=dev)
                print(f"Restored online buffer ({online_buf.size} transitions)")
            else:
                print("[warn] online buffer checkpoint missing; continuing with an empty buffer")
        run_online_phase(agent, args, lim, hist, t0, dev, timing,
                         offline_buf=offline_buf if args.mode == "hybrid" else None,
                         start=state["step"], online_buf=online_buf,
                         on_ckpt=lambda t, b, e: checkpoint("online", t, b, e),
                         act_rng=saved_act_rng, mixer=mixer)
        state = {"phase": "done", "step": 0}

    checkpoint("done", 0)
    conv, solved_step, final_avg, best = write_progress("done", 0, complete=True)
    print("=" * 50)
    print(f"Convergence Speed (first step reaching {target}): "
          f"{conv if conv is not None else 'not reached'}")
    if solved is not None:
        print(f"Solved (first step reaching {solved}): "
              f"{solved_step if solved_step is not None else 'not reached'}")
    if final_avg is not None:
        print(f"Average Reward (last 3 evals): {final_avg:.1f} | best: {best:.1f}")
    print(f"Timing (s): " + ", ".join(f"{k}={v:.1f}" for k, v in timing.items() if k.endswith("_s")))
    if mixer is not None and "mean_ratio" in mixer.report():
        print(f"Mean offline ratio: {mixer.report()['mean_ratio']:.3f}")
    print("=" * 50)

    if args.mode != "pretrain":
        agent.save(f"{stem}_sac.pt")
    print(f"Saved outputs with prefix {stem}_")


if __name__ == "__main__":
    main()
'''

ROOT_FILES = {}
ROOT_FILES["analyze.py"] = r'''#!/usr/bin/env python3
"""Analysis of the Task 3 experiments (RQ1 training time, RQ2 reward / convergence).

Reads  <root>/ARS_DEMO2_PEN_v1/results and <root>/ARS_DEMO2_BPW_v1/results (+ norm_refs_*.json).
Writes <root>/analysis_out/: analysis_report.md (all tables and verdicts), results_runs.csv,
fig_*.png.  Usage:  python analyze.py [--root PATH] [--out DIR]

Definitions (fixed in advance):
  normalised score = 100 * (R - R_random) / (R_ref - R_random); R_ref = collector last-20 mean for
    Pendulum, last-100 mean for BipedalWalker (norm_refs_<env>.json)
  final reward = mean of the last 3 evaluations (10 fixed-seed episodes each)
  average reward = mean normalised evaluation score over the online phase (x > 0)
  convergence = first evaluation step from which the trailing 3-eval mean stays >= 90% of the
    mean static-50/50 final normalised score of that environment
  RQ1 time = online-phase wall-clock (update + sampling/mixing incl. mixer logic, + env stepping;
    evaluation / checkpoint I/O / pauses excluded). Resumed runs are excluded from timing.
  RQ1 hypothesis: TD takes >= 20% less time than ROAD (paired by seed; 95% t-interval).
  RQ2 equivalence: paired difference of final normalised score; 90% t-interval inside +-5 points.
Pure numpy + matplotlib (no scipy): t quantiles are tabulated for df <= 10 (normal beyond).
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MARGIN = 5.0
HYP = 20.0
ENVS = {
    "Pendulum-v1": dict(folder="ARS_DEMO2_PEN_v1", ref="R_ref_last20", steps=20000,
                        methods=["online", "static", "road", "road_norm", "td", "td_inv", "td_nosmooth"]),
    "BipedalWalker-v3": dict(folder="ARS_DEMO2_BPW_v1", ref="R_ref_last100", steps=150000,
                             methods=["online", "static", "road", "road_norm", "td"]),
}
LABEL = {"online": "Online SAC", "static": "Static 50/50", "road": "ROAD (faithful)",
         "road_norm": "ROAD-norm (sensitivity)", "td": "TD (proposed)", "td_inv": "TD-inverted",
         "td_nosmooth": "TD-no-smoothing"}
COLOR = {"online": "tab:gray", "static": "tab:blue", "road": "tab:red", "road_norm": "tab:orange",
         "td": "tab:green", "td_inv": "tab:olive", "td_nosmooth": "tab:purple"}
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
T95 = {1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895, 8: 1.860, 9: 1.833, 10: 1.812}


def tag(env, m, s):
    return f"{env}_online_s{s}" if m == "online" else f"{env}_hybrid_{m}_s{s}"


def mean_ci(v, level):
    v = np.asarray(v, float)
    n = len(v)
    if n == 0:
        return None, None, None
    if n == 1:
        return float(v[0]), None, None
    t = (T975 if level == 0.95 else T95).get(n - 1, 1.96 if level == 0.95 else 1.645)
    h = t * v.std(ddof=1) / math.sqrt(n)
    return float(v.mean()), float(v.mean() - h), float(v.mean() + h)


def fmt(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def fci(m, lo, hi, d=1):
    return f"{fmt(m, d)} [{fmt(lo, d)}, {fmt(hi, d)}]" if lo is not None else f"{fmt(m, d)} [n/a]"


def msd(v, d=1):
    v = np.asarray(v, float)
    if len(v) == 0:
        return "n/a"
    return f"{v.mean():.{d}f} +- {(v.std(ddof=1) if len(v) > 1 else 0.0):.{d}f}"


def sustained(xs, ys, thr, window=3):
    if len(ys) < window:
        return None
    ma = np.convolve(np.asarray(ys, float), np.ones(window) / window, mode="valid")
    bad = np.flatnonzero(ma < thr)
    start = 0 if bad.size == 0 else int(bad[-1]) + 1
    return None if start >= ma.size else int(xs[start + window - 1])


def load_env(root, env, cfg, notes):
    d = os.path.join(root, cfg["folder"])
    rp = os.path.join(d, f"norm_refs_{env}.json")
    if not os.path.exists(rp):
        notes.append(f"{env}: norm_refs missing -> skipped")
        return None
    q = json.load(open(rp))
    Rr, Rf = q["R_random"], q[cfg["ref"]]
    nrm = lambda x: 100.0 * (np.asarray(x, float) - Rr) / (Rf - Rr)
    runs = {}
    for m in cfg["methods"]:
        for p in sorted(glob.glob(os.path.join(d, "results", tag(env, m, "*") + "_metrics.json"))):
            s = int(re.search(r"_s(\d+)_metrics", p).group(1))
            j = json.load(open(p))
            if not j["progress"]["complete"]:
                notes.append(f"{env} {m} s{s}: INCOMPLETE run ignored")
                continue
            x, ret = np.array(j["history"]["x"]), nrm(j["history"]["ret"])
            tm = j["timing"]
            runs[(m, s)] = dict(
                env=env, method=m, seed=s, x=x, ret=ret, final=float(nrm(j["final_avg_reward"])),
                best=float(nrm(j["best_reward"])), avg=float(ret[x > 0].mean()),
                pre=float(ret[0]) if m != "online" else None,
                total=tm["online_update_s"] + tm["online_env_s"], upd=tm["online_update_s"],
                mixer=tm.get("mixer_s", 0.0), resumed=len(j["sessions"]) > 1, mixrep=j.get("mixer"),
                sessions=j["sessions"], raw_final=j["final_avg_reward"])
    thr_runs = [r["final"] for (m, s), r in runs.items() if m == "static"]
    thr = 0.9 * float(np.mean(thr_runs)) if thr_runs else None
    for r in runs.values():
        r["conv"] = sustained(r["x"], r["ret"], thr) if thr is not None else None
    return dict(runs=runs, Rr=Rr, Rf=Rf, thr=thr, cfg=cfg)


def seeds_of(E, m):
    return sorted(s for (mm, s) in E["runs"] if mm == m)


def paired(E, a, b, key, pct=False, skip_resumed=False):
    """per-seed values of key(a) - key(b) (or % of b)."""
    out = []
    for s in sorted(set(seeds_of(E, a)) & set(seeds_of(E, b))):
        ra, rb = E["runs"][(a, s)], E["runs"][(b, s)]
        if skip_resumed and (ra["resumed"] or rb["resumed"]):
            continue
        d = ra[key] - rb[key]
        out.append(100.0 * d / rb[key] if pct else d)
    return out


def verdict_rq1(lo, hi):
    if lo is None:
        return "INCONCLUSIVE (n < 2)"
    if lo >= HYP:
        return f"SUPPORTED (95% CI lower bound >= {HYP:.0f}%)"
    if hi < HYP:
        kind = ("TD slower than ROAD" if hi < 0 else "no detectable difference (CI includes 0)"
                if lo <= 0 else "TD faster but by less than 20%")
        return f"NOT SUPPORTED: CI upper bound < {HYP:.0f}% -> {kind}"
    return f"INCONCLUSIVE (CI spans {HYP:.0f}%)"


def verdict_rq2(lo, hi):
    if lo is None:
        return "inconclusive (n < 2)"
    if lo > -MARGIN and hi < MARGIN:
        return f"EQUIVALENT (90% CI inside +-{MARGIN:.0f})"
    if lo > MARGIN or hi < -MARGIN:
        return f"DIFFERENT (90% CI beyond +-{MARGIN:.0f})"
    return f"inconclusive (90% CI wider than +-{MARGIN:.0f})"


# ------------------------------------------------------------------------------ figures
def fig_curves(E, env, out):
    plt.figure(figsize=(7.5, 4.2))
    for m in E["cfg"]["methods"]:
        rs = [E["runs"][(m, s)] for s in seeds_of(E, m)]
        if not rs:
            continue
        x = rs[0]["x"]
        Y = np.array([r["ret"] for r in rs if len(r["ret"]) == len(x)])
        plt.plot(x, Y.mean(0), color=COLOR[m], label=f"{LABEL[m]} (n={len(Y)})", lw=1.6)
        if len(Y) > 1:
            plt.fill_between(x, Y.min(0), Y.max(0), color=COLOR[m], alpha=0.12)
    if E["thr"] is not None:
        plt.axhline(E["thr"], color="k", ls=":", lw=1, label="90% of static final")
    plt.xlabel("Online env steps"); plt.ylabel("Normalised score")
    plt.title(f"{env}: evaluation score (mean, band = min-max over seeds)")
    plt.legend(fontsize=7); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(out, f"fig_curves_{env}.png"), dpi=150); plt.close()


def fig_time(E, env, out):
    ms = [m for m in E["cfg"]["methods"] if m != "online" and seeds_of(E, m)]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for k, (key, ttl) in enumerate((("total", "Online-phase time (s)"), ("mixer", "Mixer logic time (s)"))):
        for i, m in enumerate(ms):
            v = [E["runs"][(m, s)][key] for s in seeds_of(E, m) if not E["runs"][(m, s)]["resumed"]]
            if v:
                ax[k].bar(i, np.mean(v), color=COLOR[m], alpha=0.6)
                ax[k].scatter([i] * len(v), v, color="k", s=12, zorder=3)
        ax[k].set_xticks(range(len(ms))); ax[k].set_xticklabels([LABEL[m].split(" (")[0] for m in ms], rotation=30, ha="right", fontsize=7)
        ax[k].set_title(f"{env}: {ttl}", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(out, f"fig_time_{env}.png"), dpi=150); plt.close()


def fig_mixers(E, env, out):
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for m in ("td", "td_inv", "td_nosmooth"):
        tr = [np.array(E["runs"][(m, s)]["mixrep"]["trace"]) for s in seeds_of(E, m)
              if E["runs"][(m, s)]["mixrep"] and E["runs"][(m, s)]["mixrep"].get("trace")]
        if tr:
            L = min(len(t) for t in tr)
            ax[0].plot(tr[0][:L, 0], np.mean([t[:L, 1] for t in tr], 0), color=COLOR[m], label=LABEL[m], lw=1.2)
    ax[0].axhline(0.5, color=COLOR["static"], ls=":", label="Static 50/50")
    ax[0].set_title(f"{env}: offline ratio of TD variants (mean over seeds)", fontsize=9)
    ax[0].set_xlabel("Online env steps"); ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3)
    for m in ("road", "road_norm"):
        for s in seeds_of(E, m):
            mr = E["runs"][(m, s)]["mixrep"]
            if mr and mr.get("log"):
                r = np.array([l[2] for l in mr["log"]])
                w = min(20, len(r))
                ax[1].plot(np.convolve(r, np.ones(w) / w, mode="valid"), color=COLOR[m], alpha=0.7, lw=1,
                           label=LABEL[m] if s == seeds_of(E, m)[0] else None)
    ax[1].axhline(0.3, color="k", ls=":", lw=1, label="uniform arm choice (0.3)")
    ax[1].set_title("ROAD: chosen offline ratio (rolling mean, 20 periods)", fontsize=9)
    ax[1].set_xlabel("Bandit period"); ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(out, f"fig_mixers_{env}.png"), dpi=150); plt.close()


# ------------------------------------------------------------------------------ report
def road_diag(E, m, L):
    for s in seeds_of(E, m):
        mr = E["runs"][(m, s)]["mixrep"]
        if not mr or not mr.get("log"):
            continue
        arms = mr["arms"]
        a = [l[2] for l in mr["log"]]
        R = np.array([l[3] for l in mr["log"]])
        rest = a[len(arms):]
        modal = (max(rest.count(x) for x in set(rest)) / len(rest)) if rest else 0.0
        means = {x: float(np.mean([l[3] for l in mr["log"] if l[2] == x])) for x in arms if x in a}
        gap = max(means.values()) - min(means.values())
        se = R.std() / math.sqrt(max(1, min(a.count(x) for x in means)))
        flag = ("NO EXPLORATION" if modal > 0.9 else
                "arms not separated by R_q (gap < 2 SE)" if gap < 2 * se else "arms separated by R_q")
        L.append(f"- {LABEL[m]} s{s}: periods={len(a)}, counts={ {x: a.count(x) for x in arms} }, modal share after warm-up={modal:.2f}, "
                 f"mean R_q/arm={ {x: round(v, 3) for x, v in means.items()} }, gap={gap:.3f}, 2SE={2 * se:.3f} -> {flag}")


def report(Es, out):
    L, notes = [], Es.pop("_notes")
    L.append(f"# Analysis report (auto-generated {time.strftime('%Y-%m-%d %H:%M')})\n")
    for env, E in Es.items():
        runs, cfg = E["runs"], E["cfg"]
        L.append(f"\n# {env}\n")
        L.append(f"R_random={E['Rr']:.1f}, R_ref={E['Rf']:.1f} ({cfg['ref']}); convergence threshold = 90% of mean static final = {fmt(E['thr'])} normalised points")
        counts = {m: len(seeds_of(E, m)) for m in cfg["methods"]}
        L.append(f"runs found (complete): {counts}")
        res = sorted(f"{m} s{s}" for (m, s), r in runs.items() if r["resumed"])
        if res:
            L.append(f"WARNING resumed runs (excluded from timing): {res}")
        pre = [r["pre"] for r in runs.values() if r["pre"] is not None]
        if pre and np.mean(pre) >= 90:
            L.append(f"WARNING ceiling: mean post-pretrain score {np.mean(pre):.1f} >= 90 normalised points -> convergence speed and RQ2 are largely uninformative here")
        nmin = min([c for c in counts.values() if c] or [0])
        if nmin < 3:
            L.append(f"WARNING only {nmin} seed(s) for some methods: no significance claim is supportable; intervals are very wide")
        hosts = sorted({(r["sessions"][-1]["host"], r["sessions"][-1].get("cpu", r["sessions"][-1]["machine"]), r["sessions"][-1]["device"],
                         r["sessions"][-1]["threads"], r["sessions"][-1]["python"], r["sessions"][-1]["torch"]) for r in runs.values()})
        L.append(f"machines/versions (host, cpu, device, threads, python, torch): {hosts}")

        L.append("\n## RQ1 - training time (hybrid methods, non-resumed runs)\n")
        L.append("| method | n | online total s | update s | mixer s | mixer % of total | post-pretrain norm |")
        L.append("|---|---|---|---|---|---|---|")
        for m in cfg["methods"]:
            rs = [r for (mm, s), r in runs.items() if mm == m and not r["resumed"]]
            if not rs:
                continue
            L.append(f"| {LABEL[m]} | {len(rs)} | {msd([r['total'] for r in rs], 0)} | {msd([r['upd'] for r in rs], 0)} | "
                     f"{msd([r['mixer'] for r in rs], 2)} | {np.mean([100 * r['mixer'] / r['total'] for r in rs]):.2f} | "
                     f"{fmt(np.mean([r['pre'] for r in rs]) if rs[0]['pre'] is not None else None)} |")
        L.append("\nOverhead vs static 50/50, paired by seed, % of static time (mean [95% CI]):\n")
        L.append("| method | n | total time | update time |")
        L.append("|---|---|---|---|")
        for m in [x for x in cfg["methods"] if x not in ("online", "static")]:
            a = paired(E, m, "static", "total", True, True)
            b = paired(E, m, "static", "upd", True, True)
            if a:
                L.append(f"| {LABEL[m]} | {len(a)} | {fci(*mean_ci(a, .95), d=2)} | {fci(*mean_ci(b, .95), d=2)} |")
        L.append("\nTD vs ROAD, time reduction = (ROAD - TD)/ROAD in %, paired by seed (hypothesis: >= 20%):\n")
        for rb in ("road", "road_norm"):
            for key, nm in (("total", "online total"), ("upd", "update only"), ("mixer", "mixer logic only")):
                v = paired(E, rb, "td", key, False, True)
                base = [E["runs"][(rb, s)][key] for s in sorted(set(seeds_of(E, rb)) & set(seeds_of(E, "td")))
                        if not E["runs"][(rb, s)]["resumed"] and not E["runs"][("td", s)]["resumed"]]
                if v and all(b > 0 for b in base):
                    red = [100 * x / b for x, b in zip(v, base)]
                    mu, lo, hi = mean_ci(red, .95)
                    L.append(f"- vs {LABEL[rb]}, {nm}: {fci(mu, lo, hi, 2)}% (n={len(red)}) -> {verdict_rq1(lo, hi) if key == 'total' else '(descriptive)'}")

        L.append("\n## RQ2 - reward and convergence\n")
        L.append("| method | n | final norm | average norm | best norm | converged (n reached) | median conv. step |")
        L.append("|---|---|---|---|---|---|---|")
        for m in cfg["methods"]:
            rs = [r for (mm, s), r in runs.items() if mm == m]
            if not rs:
                continue
            cs = [r["conv"] for r in rs if r["conv"] is not None]
            L.append(f"| {LABEL[m]} | {len(rs)} | {msd([r['final'] for r in rs])} | {msd([r['avg'] for r in rs])} | "
                     f"{msd([r['best'] for r in rs])} | {len(cs)}/{len(rs)} | {fmt(float(np.median(cs)) if cs else None, 0)} |")
        L.append(f"\nEquivalence of final normalised score, paired differences (A - B), 90% CI vs +-{MARGIN:.0f}:\n")
        L.append("| A vs B | n | final: mean diff [90% CI] | verdict | average reward: mean diff [90% CI] |")
        L.append("|---|---|---|---|---|")
        pairs = [("td", "static"), ("td", "road"), ("td", "road_norm"), ("road", "static"), ("road_norm", "static"),
                 ("td_inv", "td"), ("td_nosmooth", "td"), ("static", "online"), ("td", "online")]
        for a, b in pairs:
            d = paired(E, a, b, "final")
            if d:
                da = paired(E, a, b, "avg")
                mu, lo, hi = mean_ci(d, .90)
                L.append(f"| {LABEL[a]} vs {LABEL[b]} | {len(d)} | {fci(mu, lo, hi)} | {verdict_rq2(lo, hi)} | {fci(*mean_ci(da, .90))} |")
        L.append("\n(Equivalence is only supportable where the CI is narrower than the margin; with 2 seeds it never is. "
                 "No formal margin was set in advance for convergence speed: it is descriptive.)")
        L.append("\nPer-run rows: results_runs.csv\n\n## Mixer diagnostics\n")
        for m in ("td", "td_inv", "td_nosmooth"):
            mr = [r["mixrep"]["mean_ratio"] for r in runs.values() if r["method"] == m and r["mixrep"]]
            if mr:
                L.append(f"- {LABEL[m]}: mean offline ratio {msd(mr, 3)}")
        for m in ("road", "road_norm"):
            road_diag(E, m, L)
    if notes:
        L.append("\n# Notes\n" + "\n".join(f"- {n}" for n in notes))
    open(os.path.join(out, "analysis_report.md"), "w").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    out = a.out or os.path.join(root, "analysis_out")
    os.makedirs(out, exist_ok=True)
    notes, Es = [], {}
    for env, cfg in ENVS.items():
        E = load_env(root, env, cfg, notes)
        if E and E["runs"]:
            Es[env] = E
    if not Es:
        raise SystemExit("[abort] no completed runs found")
    with open(os.path.join(out, "results_runs.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["env", "method", "seed", "final_norm", "avg_norm", "best_norm", "post_pretrain_norm",
                    "conv_step", "online_total_s", "update_s", "mixer_s", "resumed"])
        for E in Es.values():
            for (m, s), r in sorted(E["runs"].items()):
                w.writerow([r["env"], m, s, f"{r['final']:.3f}", f"{r['avg']:.3f}", f"{r['best']:.3f}",
                            "" if r["pre"] is None else f"{r['pre']:.3f}", r["conv"] if r["conv"] is not None else "",
                            f"{r['total']:.1f}", f"{r['upd']:.1f}", f"{r['mixer']:.3f}", int(r["resumed"])])
    for env, E in Es.items():
        fig_curves(E, env, out); fig_time(E, env, out); fig_mixers(E, env, out)
    Es["_notes"] = notes
    report(Es, out)
    print(f"wrote {out}/analysis_report.md, results_runs.csv and fig_*.png")
    print("Paste back: analysis_report.md")


if __name__ == "__main__":
    main()
'''

NEW_SHA = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in NEW.items()}
HOW = ["--device", "cpu", "--threads", "4"]
EXTRA = {"Pendulum-v1": [], "BipedalWalker-v3": []}      # empty for real runs


def sha(p):
    if not os.path.isfile(p):
        return None
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def put(path, text):
    tmp = path + ".step5tmp"
    with open(tmp, "w", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def apply(root, dirs, write):
    print("== 1. code check / apply ==")
    for name, h in sorted(PREV.items()):
        for d in dirs:
            g = sha(os.path.join(d, name))
            if not (g == h or (name in NEW and g == NEW_SHA[name])):
                sys.exit(f"[abort] {os.path.basename(d)}/{name} is neither the step-3 nor the step-5 version (nothing written)")
    for name, text in NEW.items():
        for d in dirs:
            if sha(os.path.join(d, name)) == NEW_SHA[name]:
                print(f"  {os.path.basename(d)}/{name}: up to date")
            elif write:
                put(os.path.join(d, name), text)
                print(f"  {os.path.basename(d)}/{name}: patched")
            else:
                print(f"  {os.path.basename(d)}/{name}: would be patched")
    for name, text in ROOT_FILES.items():
        p = os.path.join(root, name)
        same = sha(p) == hashlib.sha256(text.encode()).hexdigest()
        if write and not same:
            put(p, text)
        print(f"  ars_bench/{name}: {'up to date' if same else ('written' if write else 'would be written')}")
    if write:
        for name in list(PREV) + list(NEW):
            want = NEW_SHA.get(name, PREV.get(name))
            if [sha(os.path.join(d, name)) for d in dirs] != [want, want]:
                sys.exit(f"[abort] verification failed for {name}")
        for d in dirs:
            for f in sorted(os.listdir(d)):
                if f.endswith(".py"):
                    with open(os.path.join(d, f)) as fh:
                        compile(fh.read(), f, "exec")
        print("  both folders byte-identical; all .py compile")


UNIT = r'''
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
from mixers import RoadMixer
rng = np.random.default_rng(0)
vals = rng.normal(0.14, 0.1, 80) + np.tile([0.0, 0.05, 0.0, 0.0, 0.0], 16)   # arm 1 slightly better
def picks(scale, norm):
    it = iter(vals * scale)
    r = RoadMixer(256, start=0, period=1, norm=norm); r._rq = lambda *a: next(it)
    out = []
    for t in range(80):
        r.n_off(t); out.append(r.cur); r.observe(t, None, 0, None, None, None)
    return out
assert picks(1.0, True) == picks(1000.0, True), "road_norm must be scale invariant"
assert picks(1.0, False) != picks(1000.0, False), "faithful road is scale dependent"
assert RoadMixer(256, 0, norm=True).report()["name"] == "road_norm"
assert RoadMixer(256, 0).report()["name"] == "road"
print("UNIT_OK")
'''


class SmokeFail(Exception):
    pass


def smoke(pen, keep):
    print("== 2. tests ==")
    T = tempfile.mkdtemp(prefix="ars_step5_smoke_")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
    n = [0]

    def run(label, argv, expect=0):
        n[0] += 1
        t = time.time()
        r = subprocess.run([sys.executable] + argv, cwd=T, env=env, capture_output=True, text=True, timeout=900)
        out = r.stdout + r.stderr
        with open(os.path.join(T, f"{n[0]:02d}_{re.sub(r'[^A-Za-z0-9]+', '_', label).strip('_')}.log"), "w") as f:
            f.write(out)
        ok = r.returncode == expect
        print(f"  [{'PASS' if ok else 'FAIL'}] {label:<34} exit {r.returncode} ({time.time() - t:.0f}s)")
        if not ok:
            print("\n".join("      | " + l for l in out.strip().splitlines()[-25:]))
            raise SmokeFail(label)
        return out

    TR, DC = os.path.join(pen, "train.py"), os.path.join(pen, "data_collector.py")
    common = ["--env", "Pendulum-v1", "--device", "cpu", "--threads", "4", "--batch_size", "64", "--eval_episodes", "2"]
    try:
        open(os.path.join(T, "unit.py"), "w").write(UNIT)
        if "UNIT_OK" not in run("road_norm unit test", ["unit.py", pen]):
            raise SmokeFail("unit")
        run("collect (tiny)", [DC, "--env", "Pendulum-v1", "--device", "cpu", "--threads", "4", "--batch_size", "64",
                               "--steps", "1500", "--start_steps", "500", "--ckpt_every", "500", "--outdir", "out"])
        run("pretrain (tiny)", [TR] + common + ["--mode", "pretrain", "--dataset", "out/offline_dataset_Pendulum-v1.pkl",
                                                "--pretrain_steps", "200", "--ckpt_every", "100", "--outdir", "out"])
        hyb = [TR] + common + ["--mode", "hybrid", "--mix", "road_norm", "--dataset", "out/offline_dataset_Pendulum-v1.pkl",
                               "--pretrained", "out/Pendulum-v1_pretrain_s0.pt", "--online_steps", "1000",
                               "--hybrid_update_after", "256", "--eval_every", "500", "--ckpt_every", "250",
                               "--road_period", "100", "--outdir", "out"]
        run("road_norm: disconnect at 500", hyb + ["--stop_at", "500"], expect=3)
        run("road_norm: --resume", hyb + ["--resume"])
        m = json.load(open(os.path.join(T, "out/Pendulum-v1_hybrid_road_norm_s0_metrics.json")))
        ks = [r[0] for r in m["mixer"]["log"]]
        if not (ks == list(range(1, 8)) and m["mixer"]["name"] == "road_norm" and m["mixer"]["norm"]):
            raise SmokeFail(f"road_norm log {ks}")
        print("  [PASS] road_norm log contiguous across resume, flagged norm=True")
    except SmokeFail as e:
        print(f"TESTS FAILED at: {e}\n  logs kept in {T}")
        sys.exit(1)
    print("  all tests passed")
    if not keep:
        shutil.rmtree(T, ignore_errors=True)


def runs(root, seeds_bpw, seeds_pen):
    print("== 3. road_norm runs (serial, CPU, 4 threads; not part of the RQ1 timing blocks) ==")
    plan = [("BipedalWalker-v3", FOLDERS[1], s) for s in seeds_bpw] + [("Pendulum-v1", FOLDERS[0], s) for s in seeds_pen]
    for env, folder, s in plan:
        d = os.path.join(root, folder)
        pt = f"pretrained/{env}_pretrain_s{s}.pt"
        if not os.path.exists(os.path.join(d, pt)):
            sys.exit(f"[abort] {folder}/{pt} missing")
        mp = os.path.join(d, "results", f"{env}_hybrid_road_norm_s{s}_metrics.json")
        if os.path.exists(mp) and json.load(open(mp))["progress"]["complete"]:
            print(f"  {env} road_norm s{s}: complete; skipping")
            continue
        cmd = ([sys.executable, "train.py", "--env", env, "--mode", "hybrid", "--mix", "road_norm", "--seed", str(s),
                "--pretrained", pt, "--outdir", "results", "--resume"] + HOW + EXTRA[env])
        t = time.time()
        with open(os.path.join(d, "step5.log"), "a") as lf:
            lf.write(f"\n$ {' '.join(cmd)}\n")
            r = subprocess.run(cmd, cwd=d, stdout=lf, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUNBUFFERED="1"))
        if r.returncode != 0:
            sys.exit(f"[abort] {env} s{s} exit {r.returncode}; see {folder}/step5.log")
        m = json.load(open(mp))
        mr = m["mixer"]
        arms = [l[2] for l in mr["log"]]
        print(f"  {env} road_norm s{s}: final {m['final_avg_reward']:.1f} best {m['best_reward']:.1f} | "
              f"arm counts { {a: arms.count(a) for a in mr['arms']} } | {(time.time() - t) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--only", nargs="+", default=["apply", "smoke"], choices=["apply", "smoke", "runs"])
    ap.add_argument("--seeds-bpw", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--seeds-pen", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--keep-smoke", action="store_true")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    pen, bpw = (os.path.join(root, d) for d in FOLDERS)
    for d in (pen, bpw):
        if not os.path.isdir(d):
            sys.exit(f"[abort] folder not found: {d}")
    print(f"root: {root} | python: {sys.executable}")
    apply(root, (pen, bpw), write=(not a.check_only) and "apply" in a.only)
    if a.check_only:
        print("check-only: nothing written")
        return
    if any(sha(os.path.join(d, n)) != NEW_SHA[n] for d in (pen, bpw) for n in NEW):
        sys.exit("[abort] step-5 code not applied: run without --only first")
    if "smoke" in a.only:
        smoke(pen, a.keep_smoke)
    if "runs" in a.only:
        runs(root, a.seeds_bpw, a.seeds_pen)
    print("STEP 5 OK (" + " ".join(a.only) + ")")


if __name__ == "__main__":
    main()
