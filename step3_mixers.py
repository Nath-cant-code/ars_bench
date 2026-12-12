#!/usr/bin/env python3
"""STEP 3 - batch-mix controllers (static / TD / TD-inverted / TD-no-smoothing / ROAD) + Pendulum hybrids.

Run from ars_bench/ with the venv python:
  python step3_mixers.py                      # apply code + unit/smoke tests   (~2-3 min)
  python step3_mixers.py --only hybrids       # 5 methods x 5 seeds, serial     (~1 h, Mac only)
Options: --check-only | --only apply smoke hybrids | --seeds 0 1 2 3 4

Code: requires the step-1/2 code in both folders; patches sac_agent.py (update() also returns the
per-sample |TD error|) and train.py (--mix and its parameters; hybrid outputs are named
<env>_hybrid_<mix>_s<seed>_*; mixer time is logged as timing.mixer_s) and adds mixers.py, with a
byte-identity check across both folders. Steps 1 and 2 must NOT be re-run after this step.
Hybrid runs: results/ inside ARS_DEMO2_PEN_v1; interleaved by seed block (method order rotates
with the seed so slow drift is spread over methods), one process at a time, 4 CPU threads.
Finished runs are skipped; an interrupted run resumes (and is marked 'resumed': exclude it from
timing comparisons or rerun it).
"""
import argparse
import hashlib
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import time

FOLDERS = ("ARS_DEMO2_PEN_v1", "ARS_DEMO2_BPW_v1")
PREV = {
    "utils.py": "0f4e46c7be1c4dcd25585d0f7e1ed428baa83bf931586dfacbc15fe8e764828e",
    "sac_agent.py": "ed64c3bb34928832fd3e469183cf1e838fb97c67d84d9580955aa997475e8101",
    "train.py": "9a836d00263c806ee86b6bb861d0aaee35f53752b32404415c87a24925cb9d47",
    "data_collector.py": "9051002348eb18423925b71ac06430603cb44a09b298591760992bd131bf0c2e",
    "norm_refs.py": "81b181190960eaeeec247a80a7cda9aa5b236608cd0ae7fa12af8c17353202a8",
}          # step-1/2 versions that must be present before this step
NEW = {}
NEW["sac_agent.py"] = r'''import copy
import math
import torch
import torch.nn.functional as F

from networks import Actor, TwinCritic


# Automatically adjusts temperature, alpha, via self.target_entropy = -float(act_dim) to balance
# exploration and exploitation. With cql_alpha > 0 the critic loss adds the CQL(H) penalty
# (used only for offline training / pretraining).
class SACAgent:
    def __init__(self, obs_dim, act_dim, device, hidden=256, lr=3e-4,
                 gamma=0.99, tau=0.005):
        self.device, self.gamma, self.tau, self.act_dim = device, gamma, tau, act_dim
        self.actor = Actor(obs_dim, act_dim, hidden).to(device)
        self.critic = TwinCritic(obs_dim, act_dim, hidden).to(device)
        self.critic_targ = copy.deepcopy(self.critic)
        for p in self.critic_targ.parameters():
            p.requires_grad = False
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.target_entropy = -float(act_dim)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        a, _ = self.actor(o, deterministic=deterministic, with_logprob=False)
        return a.cpu().numpy()[0]

    def _cql_penalty(self, s, s2, q1_data, q2_data, n=10):
        """CQL(H) (Kumar et al., 2020): logsumexp over n uniform-random, n current-policy and
        n next-state-policy actions, ALL evaluated at the current state s (importance-corrected
        by their log-densities), minus the dataset Q. One batched critic call for all 3n actions."""
        B = s.shape[0]
        s_r = s.repeat_interleave(n, dim=0)                       # (B*n, obs), state b in rows b*n..
        rand_a = torch.rand(B * n, self.act_dim, device=s.device) * 2 - 1
        with torch.no_grad():
            pa, plogp = self.actor(s_r)
            na, nlogp = self.actor(s2.repeat_interleave(n, dim=0))
        q1, q2 = self.critic(s_r.repeat(3, 1), torch.cat([rand_a, pa, na], dim=0))
        rand_logp = torch.full_like(plogp, self.act_dim * math.log(0.5))  # uniform on [-1, 1]^d
        corr = torch.stack([rand_logp, plogp, nlogp]).view(3, B, n)

        def pen(q, q_data):
            q = (q.view(3, B, n) - corr).permute(1, 0, 2).reshape(B, 3 * n)
            return (torch.logsumexp(q, dim=1) - q_data).mean()

        return pen(q1, q1_data) + pen(q2, q2_data)

    def update(self, batch, cql_alpha=0.0):
        """One SAC (+ optional CQL) gradient step. Returns detached tensors (no .item() GPU syncs)."""
        s, a, r, s2, d = batch
        alpha = self.log_alpha.exp().detach()

        # critic
        with torch.no_grad():
            a2, logp2 = self.actor(s2)
            tq = torch.min(*self.critic_targ(s2, a2)) - alpha * logp2
            y = r + self.gamma * (1 - d) * tq
        q1, q2 = self.critic(s, a)
        critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        if cql_alpha > 0:
            critic_loss = critic_loss + cql_alpha * self._cql_penalty(s, s2, q1, q2)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # actor
        an, logp = self.actor(s)
        q_pi = torch.min(*self.critic(s, an))
        actor_loss = (alpha * logp - q_pi).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # temperature
        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        # target
        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_targ.parameters()):
                pt.mul_(1 - self.tau).add_(self.tau * p)

        # per-sample |TD error| (mean of the twin critics, pre-update): free by-product used by the TD mixer
        td_abs = (0.5 * ((q1 - y).abs() + (q2 - y).abs())).detach()
        return dict(critic_loss=critic_loss.detach(), actor_loss=actor_loss.detach(), alpha=alpha,
                    td_abs=td_abs)

    def save(self, path):
        """Weights only (actor, critic, log_alpha)."""
        torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                    "log_alpha": self.log_alpha.detach().cpu()}, path)

    # ---- full training state (resume after a disconnect; shared pretrain file)
    def state(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                "critic_targ": self.critic_targ.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(),
                "actor_opt": self.actor_opt.state_dict(),
                "critic_opt": self.critic_opt.state_dict(),
                "alpha_opt": self.alpha_opt.state_dict()}

    def load_state(self, s):
        self.actor.load_state_dict(s["actor"])
        self.critic.load_state_dict(s["critic"])
        self.critic_targ.load_state_dict(s["critic_targ"])
        with torch.no_grad():
            self.log_alpha.copy_(s["log_alpha"].to(self.device))
        self.actor_opt.load_state_dict(s["actor_opt"])
        self.critic_opt.load_state_dict(s["critic_opt"])
        self.alpha_opt.load_state_dict(s["alpha_opt"])

    def _load_weights(self, s):
        self.actor.load_state_dict(s["actor"])
        self.critic.load_state_dict(s["critic"])
        self.critic_targ.load_state_dict(s["critic"])
        with torch.no_grad():
            self.log_alpha.copy_(s["log_alpha"].to(self.device))

    def load(self, path):
        """Load weights written by save() (e.g. *_offline_sac.pt); target critic synced."""
        self._load_weights(torch.load(path, map_location=self.device))

    def load_any(self, path):
        """Load a pretrain-mode file (full state incl. target critic and optimisers) or a
        weights-only save() file. map_location makes a CUDA (T4) file load on a CPU-only Mac.
        Returns (kind, meta)."""
        s = torch.load(path, map_location=self.device, weights_only=False)
        meta = s.get("meta", {}) if isinstance(s, dict) else {}
        st = s["agent"] if "agent" in s else s
        if "critic_targ" in st and "actor_opt" in st:
            self.load_state(st)
            return "full", meta
        self._load_weights(st)
        return "weights", meta
'''

NEW["train.py"] = r'''"""Modes: online | offline | pretrain | hybrid.
  online   : SAC from scratch (environment interaction only).
  offline  : CQL-SAC on the offline dataset, evaluated every --eval_every gradient steps.
  pretrain : CQL-SAC on the offline dataset for --pretrain_steps; saves the FULL training state
             (weights, target critic, optimisers) to <outdir>/<env>_pretrain_s<seed>.pt, shared by
             every hybrid run of that seed (load it with --pretrained).
  hybrid   : offline pretrain (or --pretrained <file>), then online fine-tuning; the offline/online
             batch mix is set by --mix {static (50/50), td, td_inv, td_nosmooth, road}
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
                   choices=["static", "td", "td_inv", "td_nosmooth", "road"],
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
                 kappa=1.0, tau=1000, rq_batch=256):
        super().__init__(batch_size)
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
        ucb = sums / counts + np.sqrt(self.c * math.log(min(k, self.tau)) / counts)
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
        return dict(name=self.name, arms=self.arms, period=self.period, c=self.c, kappa=self.kappa,
                    tau=self.tau, rq_batch=self.rq_batch, log=self.log)


def make_mixer(args, update_after):
    B = args.batch_size
    if args.mix == "static":
        return StaticMixer(B)
    if args.mix in ("td", "td_inv", "td_nosmooth"):
        return TDMixer(B, args.mix_min, args.mix_max,
                       0.0 if args.mix == "td_nosmooth" else args.td_beta,
                       invert=args.mix == "td_inv", name=args.mix)
    if args.mix == "road":
        return RoadMixer(B, update_after, period=args.road_period, c=args.road_c,
                         kappa=args.road_kappa, tau=args.road_tau, rq_batch=args.road_rq_batch)
    raise ValueError(args.mix)
'''

NEW_SHA = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in NEW.items()}
METHODS = ["static", "road", "td", "td_inv", "td_nosmooth"]
HOW = ["--device", "cpu", "--threads", "4"]
EXTRA_HYB = []     # empty for real runs


def sha(path):
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def apply(dirs, write):
    print("== 1. code check / apply ==")
    for name, h in sorted(PREV.items()):
        for d in dirs:
            g = sha(os.path.join(d, name))
            ok = (g == h) or (name in NEW and g == NEW_SHA[name])
            if not ok:
                sys.exit(f"[abort] {os.path.basename(d)}/{name} is neither the expected step-1/2 "
                         f"version nor the step-3 version (nothing written)")
    for name, text in NEW.items():
        for d in dirs:
            g = sha(os.path.join(d, name))
            if g == NEW_SHA[name]:
                print(f"  {os.path.basename(d)}/{name}: already up to date")
            elif not write:
                print(f"  {os.path.basename(d)}/{name}: would be written")
            else:
                tmp = os.path.join(d, name + ".step3tmp")
                with open(tmp, "w", newline="\n") as f:
                    f.write(text)
                os.replace(tmp, os.path.join(d, name))
                print(f"  {os.path.basename(d)}/{name}: written")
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
import sys, math, torch
sys.path.insert(0, sys.argv[1])
from mixers import TDMixer, RoadMixer, StaticMixer
B = 256
def out(n_off, off_v, on_v):
    return {"td_abs": torch.cat([torch.full((n_off,), off_v), torch.full((B - n_off,), on_v)])}
# TD: bounds + direction + smoothing
m = TDMixer(B)
assert m.n_off(1) == round(0.3 * B)
for t in range(1, 400):                                  # online TD 3x offline TD -> ratio 0.1+0.4*0.75
    n = m.n_off(t); m.observe(t, out(n, 1.0, 3.0), n, None, None, None)
assert abs(m.ratio - 0.4) < 1e-6, m.ratio
mi = TDMixer(B, invert=True, name="td_inv")
for t in range(1, 400):
    n = mi.n_off(t); mi.observe(t, out(n, 1.0, 3.0), n, None, None, None)
assert abs(mi.ratio - 0.2) < 1e-6, mi.ratio
ms = TDMixer(B, beta=0.0, name="td_nosmooth")
n = ms.n_off(1); ms.observe(1, out(n, 1.0, 1.0), n, None, None, None); r1 = ms.ratio
n = ms.n_off(2); ms.observe(2, out(n, 1.0, 9.0), n, None, None, None)
assert abs(r1 - 0.3) < 1e-6 and abs(ms.ratio - 0.46) < 1e-6, (r1, ms.ratio)
mm = TDMixer(B, beta=0.99)
n = mm.n_off(1); mm.observe(1, out(n, 1.0, 1.0), n, None, None, None)
n = mm.n_off(2); mm.observe(2, out(n, 1.0, 9.0), n, None, None, None)
assert abs(mm.ratio - 0.3) < 0.01, mm.ratio              # slow to react
assert StaticMixer(B).n_off(1) == 128
# ROAD: untried arms first, then UCB; windowing; state round trip
class A:                                                 # fake agent whose R_q is set by the test
    pass
r = RoadMixer(B, start=100, period=10)
r._rq = lambda *a: [0.0, 0.0, 0.0, 0.0, 0.0][0]
seq = []
t = 100
for p in range(5):
    seq.append(r.cur if r.n_off(t) is not None else None)
    for k in range(10):
        r.n_off(t); r.observe(t, None, 0, None, None, None); t += 1
assert seq == [0, 1, 2, 3, 4], seq                       # each arm once first
assert r.k_done == 5 and len(r.log) == 5
vals = iter([5.0, 1.0, 1.0, 1.0, 1.0] + [0.0] * 50)      # arm 0 is clearly best
r2 = RoadMixer(B, start=0, period=1); r2._rq = lambda *a: next(vals)
picks = []
for t in range(30):
    r2.n_off(t); picks.append(r2.cur); r2.observe(t, None, 0, None, None, None)
assert picks[:5] == [0, 1, 2, 3, 4] and picks[5] == 0, picks
st = r2.state(); r3 = RoadMixer(B, start=0, period=1); r3.load(st)
assert r3._select() == r2._select() and r3.k_done == r2.k_done
w = RoadMixer(B, start=0, period=1, tau=3); w._rq = lambda *a: 0.0
for t in range(10):
    w.n_off(t); w.observe(t, None, 0, None, None, None)
assert len(w.records) == 3
print("UNIT_OK")
'''


class SmokeFail(Exception):
    pass


def smoke(pen, keep):
    print("== 2. tests (unit + short Pendulum runs, CPU, temp dir) ==")
    T = tempfile.mkdtemp(prefix="ars_step3_smoke_")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
    n = [0]
    t_all = time.time()

    def run(label, argv, expect=0):
        n[0] += 1
        t = time.time()
        r = subprocess.run([sys.executable] + argv, cwd=T, env=env, capture_output=True,
                           text=True, timeout=900)
        out = r.stdout + r.stderr
        with open(os.path.join(T, f"{n[0]:02d}_{re.sub(r'[^A-Za-z0-9]+', '_', label).strip('_')}.log"), "w") as f:
            f.write(out)
        ok = r.returncode == expect
        print(f"  [{'PASS' if ok else 'FAIL'}] {label:<36} exit {r.returncode} ({time.time() - t:.0f}s)")
        if not ok:
            print("\n".join("      | " + l for l in out.strip().splitlines()[-25:]))
            raise SmokeFail(label)
        return out

    def need(label, cond, detail=""):
        print(f"  [{'PASS' if cond else 'FAIL'}] {label} {detail}")
        if not cond:
            raise SmokeFail(label)

    def metrics(p):
        with open(os.path.join(T, p)) as f:
            return json.load(f)

    TR, DC = os.path.join(pen, "train.py"), os.path.join(pen, "data_collector.py")
    common = ["--env", "Pendulum-v1", "--device", "cpu", "--threads", "4", "--batch_size", "64",
              "--eval_episodes", "2"]
    ds = "out/offline_dataset_Pendulum-v1.pkl"
    try:
        with open(os.path.join(T, "unit.py"), "w") as f:
            f.write(UNIT)
        need("mixer unit tests", "UNIT_OK" in run("mixer unit tests", ["unit.py", pen]))
        run("collect (tiny)", [DC, "--env", "Pendulum-v1", "--device", "cpu", "--threads", "4",
                               "--batch_size", "64", "--steps", "1500", "--start_steps", "500",
                               "--ckpt_every", "500", "--outdir", "out"])
        run("pretrain (tiny)", [TR] + common + ["--mode", "pretrain", "--dataset", ds,
                                                "--pretrain_steps", "200", "--ckpt_every", "100",
                                                "--outdir", "out"])
        pt = "out/Pendulum-v1_pretrain_s0.pt"
        hyb = lambda mix, *extra: [TR] + common + [
            "--mode", "hybrid", "--mix", mix, "--dataset", ds, "--pretrained", pt,
            "--online_steps", "1000", "--hybrid_update_after", "256", "--eval_every", "500",
            "--ckpt_every", "250", "--road_period", "100", "--outdir", "out"] + list(extra)
        for mix in ("static", "td", "td_inv", "td_nosmooth", "road"):
            run(f"hybrid --mix {mix}", hyb(mix))
            m = metrics(f"out/Pendulum-v1_hybrid_{mix}_s0_metrics.json")
            need(f"  {mix}: metrics", m["history"]["x"] == [0, 500, 1000] and
                 m["timing"]["online_updates"] == 745 and m["mixer"]["name"] == mix,
                 f"(updates {m['timing']['online_updates']})")
            if mix != "static":
                need(f"  {mix}: mixer time logged", 0 < m["timing"]["mixer_s"] < m["timing"]["online_update_s"],
                     f"(mixer_s {m['timing']['mixer_s']:.2f} of {m['timing']['online_update_s']:.2f})")
            if mix.startswith("td"):
                need(f"  {mix}: ratio in [0.1, 0.5]", 0.1 <= m["mixer"]["mean_ratio"] <= 0.5,
                     f"(mean {m['mixer']['mean_ratio']:.3f})")
        run("road: disconnect at 500", hyb("road", "--seed", "1", "--stop_at", "500"), expect=3)
        run("road: --resume", hyb("road", "--seed", "1", "--resume"))
        m = metrics("out/Pendulum-v1_hybrid_road_s1_metrics.json")
        ks = [r[0] for r in m["mixer"]["log"]]
        need("road: log contiguous across resume", ks == list(range(1, 8)), str(ks))
        run("td: disconnect at 500", hyb("td", "--seed", "1", "--stop_at", "500"), expect=3)
        run("td: --resume", hyb("td", "--seed", "1", "--resume"))
        m = metrics("out/Pendulum-v1_hybrid_td_s1_metrics.json")
        need("td: state survives resume", m["mixer"]["mean_ratio"] > 0 and len(m["sessions"]) == 2)
        run("online mode still works", [TR] + common + [
            "--mode", "online", "--online_steps", "600", "--start_steps", "200", "--update_after", "200",
            "--eval_every", "300", "--ckpt_every", "300", "--outdir", "out"])
    except SmokeFail as e:
        print(f"TESTS FAILED at: {e}\n  logs kept in {T}")
        sys.exit(1)
    print(f"  all tests passed in {time.time() - t_all:.0f}s")
    if keep:
        print(f"  outputs kept in {T}")
    else:
        shutil.rmtree(T, ignore_errors=True)


def refs(pen):
    p = os.path.join(pen, "norm_refs_Pendulum-v1.json")
    if not os.path.exists(p):
        sys.exit("[abort] norm_refs_Pendulum-v1.json missing (step 2)")
    q = json.load(open(p))
    return q["R_random"], q["R_ref_last20"]


def hybrids(pen, seeds):
    print(f"== 3. Pendulum hybrids: {len(METHODS)} methods x seeds {seeds}, serial, CPU 4 threads ==")
    missing = [s for s in seeds if not os.path.exists(os.path.join(pen, "pretrained", f"Pendulum-v1_pretrain_s{s}.pt"))]
    if missing:
        sys.exit(f"[abort] pretrained/Pendulum-v1_pretrain_s{missing}.pt missing: drag the Colab outputs "
                 f"into ARS_DEMO2_PEN_v1/pretrained/ (Merge)")
    res = os.path.join(pen, "results")
    for bi, s in enumerate(seeds):
        order = METHODS[bi % len(METHODS):] + METHODS[:bi % len(METHODS)]
        print(f"  block seed {s}: order {order}")
        for mix in order:
            mp = os.path.join(res, f"Pendulum-v1_hybrid_{mix}_s{s}_metrics.json")
            if os.path.exists(mp) and json.load(open(mp))["progress"]["complete"]:
                print(f"    {mix}: complete; skipping")
                continue
            cmd = ([sys.executable, "train.py", "--env", "Pendulum-v1", "--mode", "hybrid", "--mix", mix,
                    "--seed", str(s), "--pretrained", f"pretrained/Pendulum-v1_pretrain_s{s}.pt",
                    "--outdir", "results", "--resume"] + HOW + EXTRA_HYB)
            t = time.time()
            with open(os.path.join(pen, "step3_hybrids.log"), "a") as lf:
                lf.write(f"\n$ {' '.join(cmd)}\n")
                r = subprocess.run(cmd, cwd=pen, stdout=lf, stderr=subprocess.STDOUT,
                                   env=dict(os.environ, PYTHONUNBUFFERED="1"))
            if r.returncode != 0:
                sys.exit(f"[abort] {mix} seed {s} exit {r.returncode}; see step3_hybrids.log")
            m = json.load(open(mp))
            print(f"    {mix:<12} seed {s}: final {m['final_avg_reward']:.1f} | "
                  f"online_total {m['timing']['online_update_s'] + m['timing']['online_env_s']:.0f}s "
                  f"({time.time() - t:.0f}s wall)" + (" (resumed)" if len(m['sessions']) > 1 else ""),
                  flush=True)


def summary(pen, seeds):
    import statistics as st
    print("== PASTE BACK ==")
    Rr, Rf = refs(pen)
    nrm = lambda x: 100.0 * (x - Rr) / (Rf - Rr)
    rows, stat_final = {}, {}
    for mix in METHODS:
        ms = []
        for s in seeds:
            p = os.path.join(pen, "results", f"Pendulum-v1_hybrid_{mix}_s{s}_metrics.json")
            if os.path.exists(p):
                m = json.load(open(p))
                if m["progress"]["complete"]:
                    ms.append((s, m))
        rows[mix] = ms
    ms_f = lambda ms, f: [f(m) for _, m in ms]
    sd = lambda v: st.stdev(v) if len(v) > 1 else 0.0
    print(f"R_random={Rr:.1f} R_ref(last20)={Rf:.1f}; normalised = 100*(R-R_random)/(R_ref-R_random)")
    print(f"{'method':<12}{'n':>2} {'final norm':>14} {'post-pretrain':>14} {'online_total_s':>16} {'mixer_s':>9} {'mean ratio':>11} resumed")
    for mix, ms in rows.items():
        if not ms:
            continue
        fin = [nrm(v) for v in ms_f(ms, lambda m: m["final_avg_reward"])]
        pre = [nrm(v) for v in ms_f(ms, lambda m: m["history"]["ret"][0])]
        tot = ms_f(ms, lambda m: m["timing"]["online_update_s"] + m["timing"]["online_env_s"])
        mx = ms_f(ms, lambda m: m["timing"].get("mixer_s", 0.0))
        mr = [m["mixer"].get("mean_ratio") for _, m in ms if m["mixer"].get("mean_ratio") is not None]
        rs = [s for s, m in ms if len(m["sessions"]) > 1]
        print(f"{mix:<12}{len(ms):>2} {st.mean(fin):>8.1f}+-{sd(fin):<4.1f} {st.mean(pre):>14.1f} "
              f"{st.mean(tot):>9.0f}+-{sd(tot):<5.1f} {st.mean(mx):>9.2f} "
              f"{(f'{st.mean(mr):.3f}' if mr else '-'):>11} {rs or ''}")
    for s, m in rows.get("road", []):
        log = m["mixer"]["log"]
        arms = [r[2] for r in log]
        k0 = len(m["mixer"]["arms"])
        rest = arms[k0:]
        top = max(set(rest), key=rest.count) if rest else None
        frac = rest.count(top) / len(rest) if rest else 0
        cnt = {a: arms.count(a) for a in m["mixer"]["arms"]}
        rq = [r[3] for r in log]
        flag = "  <-- NO EXPLORATION (>90% of periods on one arm)" if frac > 0.9 else ""
        print(f"road s{s}: periods={len(log)} arm counts={cnt} modal-arm share after warm-up={frac:.2f} "
              f"R_q range [{min(rq):.2f}, {max(rq):.2f}]{flag}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--only", nargs="+", default=["apply", "smoke"], choices=["apply", "smoke", "hybrids"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--keep-smoke", action="store_true")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    pen, bpw = (os.path.join(root, d) for d in FOLDERS)
    for d in (pen, bpw):
        if not os.path.isdir(d):
            sys.exit(f"[abort] folder not found: {d}")
    print(f"root: {root} | python: {sys.executable}")
    apply((pen, bpw), write=not a.check_only and "apply" in a.only)
    if a.check_only:
        print("check-only: nothing written")
        return
    if any(sha(os.path.join(d, n)) != NEW_SHA[n] for d in (pen, bpw) for n in NEW):
        sys.exit("[abort] step-3 code is not applied: run without --only first")
    if "smoke" in a.only:
        smoke(pen, a.keep_smoke)
    if "hybrids" in a.only:
        hybrids(pen, a.seeds)
        summary(pen, a.seeds)
    print("STEP 3 OK (" + " ".join(a.only) + ")")


if __name__ == "__main__":
    main()
