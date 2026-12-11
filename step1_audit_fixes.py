#!/usr/bin/env python3
"""STEP 1 - audit fixes + --device/--threads + .gitignore + Pendulum smoke test (Mac).

Run from ars_bench/ with the venv python:   python step1_audit_fixes.py
Options: --check-only (report, write nothing) | --no-smoke | --keep-smoke | --root PATH

Idempotent. Each code file in ARS_DEMO2_PEN_v1 and ARS_DEMO2_BPW_v1 must be either the attached
original (SHA-256 below) or this step's patched version; anything else aborts BEFORE any write.
Patched: utils.py, sac_agent.py, train.py, data_collector.py.  Verified unchanged: buffer.py,
networks.py, bench.py, requirements.txt.  Other .py files are listed (identity across folders
checked) but never modified.  Datasets, results and checkpoints are never touched.  The smoke test
runs in a temporary directory outside both folders.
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
ORIG = {
    "bench.py": "36b025511ee7d811eff337408edbfdf82310fd1ea2f6180fd0b15179739960be",
    "buffer.py": "773a6cab67da55e7ad6f547fa5cf8bc0f3104d28297301ea1785cb8c5480b897",
    "data_collector.py": "b152b0395e4e4ebdeba861614d73300b9ce25648ac899a3becc165231a2acad0",
    "networks.py": "10601419355fb9f5914e155c8245a4e76cca9e846b20a7a94b38150ae1b1c5d4",
    "requirements.txt": "5f9dec5cc50abd72df260a0478942c7ef7d55cc246bf4c195d00abbe36f6efd4",
    "sac_agent.py": "f747325a3ffeb4dc5c0f5ccf971186487ddd564a14c9fb9d6a55d1e896a49f97",
    "train.py": "65763fa1244d24c3ccca4910f465808b1393a7bd2ec94955e5f0dd38acd493af",
    "utils.py": "fe228390879f53b60e6787f21702ddf2e3b5b1c036a48e8c23eff058634303bf",
}
GITIGNORE = [".venv/", "*.pt", "*.pkl", "*_ckpt*", "__pycache__/"]

NEW = {}
NEW["utils.py"] = r'''import json
import os
import platform
import random
import subprocess
import sys
import numpy as np
import torch
import gymnasium as gym
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

from buffer import ReplayBuffer

# Default device for code that imports `device` directly; train.py / data_collector.py
# use the device returned by configure() (--device / --threads).
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Evaluation start states are the same for every method and seed (seeds EVAL_SEED_BASE + episode).
EVAL_SEED_BASE = 100_000

# ---------------------------------------------------------------------------
# Per-environment presets. Every CLI default in train.py / data_collector.py is
# read from here; any value can still be overridden on the command line.
#   target_return : "PoC converged" threshold (Convergence Speed metric)
#   solved_return : "solved" threshold (None = not tracked)
#   replay_size   : online replay capacity (effective: max(replay_size, online_steps))
#   cql_alpha     : CQL weight (offline / pretrain only). BipedalWalker: per-step r ~ [-0.4, 0.3]
#                   but -100 on a fall, so Q-scale is far smaller than Pendulum's -> 0.5.
#   ckpt_every    : env steps (online phases) or gradient steps (offline / pretrain)
# Task 3 plan: Pendulum 20k online steps, 30k pretrain steps; BipedalWalker 150k online steps,
# 50k pretrain steps; 10 evaluation episodes; collect_steps = size of the existing datasets.
# ---------------------------------------------------------------------------
ENV_PRESETS = {
    "Pendulum-v1": dict(
        obs_dim=3, act_dim=1, act_limit=2.0,
        target_return=-250.0, solved_return=None,
        collect_steps=20_000, start_steps=2_000, update_after=1_000, hybrid_update_after=1_000,
        online_steps=20_000, offline_steps=30_000, pretrain_steps=30_000,
        batch_size=256, cql_alpha=1.0, finetune_cql_alpha=0.0,
        eval_every=1_000, eval_episodes=10, replay_size=100_000, ckpt_every=2_000),
    "BipedalWalker-v3": dict(
        obs_dim=24, act_dim=4, act_limit=1.0,
        target_return=200.0, solved_return=300.0,
        collect_steps=300_000, start_steps=10_000, update_after=10_000, hybrid_update_after=1_000,
        online_steps=150_000, offline_steps=50_000, pretrain_steps=50_000,
        batch_size=256, cql_alpha=0.5, finetune_cql_alpha=0.0,
        eval_every=5_000, eval_episodes=10, replay_size=300_000, ckpt_every=10_000),
}
_GENERIC = {k: v for k, v in ENV_PRESETS["Pendulum-v1"].items()
            if k not in ("obs_dim", "act_dim", "act_limit")}
_GENERIC.update(target_return=None, solved_return=None)  # unknown env: pass --target_return


def get_preset(env_name):
    return ENV_PRESETS.get(env_name, _GENERIC)


def check_dims(env_name, obs_dim, act_dim, lim):
    cfg = ENV_PRESETS.get(env_name)
    if cfg is None:
        return
    got, exp = (obs_dim, act_dim, lim), (cfg["obs_dim"], cfg["act_dim"], cfg["act_limit"])
    assert got == exp, f"{env_name}: env dims {got} != preset {exp}"


# ---- device, threads, provenance -------------------------------------------------------
def configure(dev="auto", threads=4):
    """Select the torch device and CPU thread count (call before creating any tensors)."""
    global device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is not available")
    if dev == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("--device mps requested but MPS is not available")
    torch.set_num_threads(int(threads))
    device = torch.device(dev)
    return device


def sync(dev):
    """Wait for queued GPU work so wall-clock timers measure finished computation."""
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def run_info(dev):
    """Machine / software provenance written into every metrics file."""
    try:
        import google.colab  # noqa: F401
        host = "colab"
    except ImportError:
        host = platform.node()
    info = dict(host=host, platform=platform.platform(), machine=platform.machine(),
                python=sys.version.split()[0], torch=torch.__version__, numpy=np.__version__,
                gymnasium=gym.__version__, device=str(dev), threads=torch.get_num_threads(),
                cpu_count=os.cpu_count())
    if sys.platform == "darwin":
        try:
            info["cpu"] = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except Exception:
            pass
    if dev.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


# ---- seeding and RNG state (saved in checkpoints so a resume continues the same streams) --
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    s = dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state())
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng_state(s):
    if not s:
        return
    random.setstate(s["py"])
    np.random.set_state(s["np"])
    torch.set_rng_state(s["torch"].cpu())
    if "cuda" in s and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all([t.cpu() for t in s["cuda"]])
        except Exception:  # different GPU count: keep the fresh CUDA streams
            pass


def make_env(name, seed=0, render_mode=None):
    env = gym.make(name, render_mode=render_mode)
    env.action_space.seed(seed)
    return env


def env_dims(env):
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(env.action_space.shape))
    act_limit = float(env.action_space.high[0])
    return obs_dim, act_dim, act_limit


def evaluate(agent, env_name, act_limit, episodes=10, seed=0, seed_base=None):
    """Deterministic-policy evaluation on a separate env instance. Returns mean return.
    Episode i starts from reset(seed=seed_base + i); seed_base=None keeps the old seed + 1000."""
    base = seed + 1000 if seed_base is None else seed_base
    env = make_env(env_name, base)
    returns = []
    for ep in range(episodes):
        o, _ = env.reset(seed=base + ep)
        done, ep_ret = False, 0.0
        while not done:
            a = agent.act(o, deterministic=True)
            o, r, term, trunc, _ = env.step(a * act_limit)
            ep_ret += r
            done = term or trunc
        returns.append(ep_ret)
    env.close()
    return float(np.mean(returns))


# measures convergence speed: first x (env/grad step) whose eval return reaches `target`
def steps_to_target(xs, ys, target):
    for x, y in zip(xs, ys):
        if y >= target:
            return x
    return None


def steps_to_sustained(xs, ys, threshold, window=3):
    """Sustained convergence: first x at which the trailing `window`-eval mean is >= threshold
    and stays >= threshold for every later evaluation. None if never sustained."""
    if threshold is None or len(ys) < window:
        return None
    ma = np.convolve(np.asarray(ys, dtype=float), np.ones(window) / window, mode="valid")
    bad = np.flatnonzero(ma < threshold)
    start = 0 if bad.size == 0 else int(bad[-1]) + 1
    if start >= ma.size:
        return None
    return xs[start + window - 1]


def return_report(rets, target=None):
    """Summary of collected episode returns (verifies the dataset has walking, not only falls)."""
    r = np.asarray(rets, dtype=float)
    if r.size == 0:
        return {}
    rep = dict(episodes=int(r.size), min=float(r.min()), p10=float(np.percentile(r, 10)),
               median=float(np.median(r)), p90=float(np.percentile(r, 90)), max=float(r.max()),
               last100_mean=float(r[-100:].mean()), frac_positive=float((r > 0).mean()))
    if target is not None:
        rep["frac_ge_target"] = float((r >= target).mean())
    return rep


def plot_curve(xs, ys, path, title, xlabel, target=None, solved=None, smooth=0,
               ylabel="Average eval reward"):
    xs = np.asarray(xs)
    plt.figure(figsize=(7, 4))
    if smooth:
        plt.plot(xs, ys, lw=0.8, alpha=0.5, label="episode")
        if len(ys) >= smooth:
            ma = np.convolve(ys, np.ones(smooth) / smooth, mode="valid")
            plt.plot(xs[smooth - 1:], ma, lw=2, label=f"MA{smooth}")
    else:
        plt.plot(xs, ys, marker="o", ms=3)
    if target is not None:
        plt.axhline(target, color="r", ls="--", lw=1, label=f"target={target}")
    if solved is not None:
        plt.axhline(solved, color="g", ls=":", lw=1, label=f"solved={solved}")
    if plt.gca().get_legend_handles_labels()[0]:
        plt.legend()
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# ---- Colab-safe persistence: write to .tmp then os.replace (no half-written files on Drive)
def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def atomic_buffer_save(buf, path, meta=None):
    tmp = path + ".tmp"
    buf.save(tmp, meta=meta)
    os.replace(tmp, path)


def restore_buffer(path, capacity, n=None, dev=None):
    """Load a saved buffer into a larger-capacity ReplayBuffer (optionally truncated to n)."""
    dev = device if dev is None else dev
    src = ReplayBuffer.load(path, dev)
    n = src.size if n is None else min(n, src.size)
    dst = ReplayBuffer(src.obs.shape[1], src.act.shape[1], max(int(capacity), n), dev)
    dst.obs[:n], dst.act[:n], dst.rew[:n] = src.obs[:n], src.act[:n], src.rew[:n]
    dst.next_obs[:n], dst.done[:n] = src.next_obs[:n], src.done[:n]
    dst.ptr, dst.size = n % dst.capacity, n
    return dst
'''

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

        return dict(critic_loss=critic_loss.detach(), actor_loss=actor_loss.detach(), alpha=alpha)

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
  hybrid   : offline pretrain (or --pretrained <file>), then online fine-tuning with a static
             50/50 offline/online batch mix.
Outputs: <outdir>/<env>_<mode>_s<seed>_{ckpt.pt, metrics.json, curve.png, sac.pt}.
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
from sac_agent import SACAgent


# ---- TASK 3 HOOK: static 50/50 mix. The adaptive mixers (TD heuristic, ROAD) replace the
# ---- fixed n_off / n_on split in run_online_phase.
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
                     online_buf=None, on_ckpt=None, act_rng=None):
    env = make_env(args.env, args.seed, render_mode=None)
    if act_rng is not None:  # resume: continue the random-warm-up action stream
        env.action_space.np_random.bit_generator.state = act_rng
    obs_dim, act_dim, _ = env_dims(env)
    if online_buf is None:
        online_buf = ReplayBuffer(obs_dim, act_dim, max(args.replay_size, args.online_steps), dev)
    hybrid = offline_buf is not None
    n_off = args.batch_size // 2            # static 50/50  <-- TASK 3: adaptive mixers
    n_on = args.batch_size - n_off
    update_after = (max(args.hybrid_update_after, n_on) if hybrid
                    else max(args.update_after, args.batch_size))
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
                batch = cat_batches(offline_buf.sample(n_off), online_buf.sample(n_on))
            else:
                batch = online_buf.sample(args.batch_size)
            agent.update(batch, cql_alpha=args.finetune_cql_alpha)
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
    p.add_argument("--outdir", default=".", help="all outputs are written here")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--threads", type=int, default=4, help="torch CPU threads (logged)")
    p.add_argument("--stop_at", type=int, default=None, help=argparse.SUPPRESS)  # tests: exit 3 after this checkpoint
    args = p.parse_args()

    target, solved = args.target_return, args.solved_return
    dataset = args.dataset or f"./offline_dataset_{args.env}.pkl"
    os.makedirs(args.outdir, exist_ok=True)
    stem = os.path.join(args.outdir, f"{args.env}_{args.mode}_s{args.seed}")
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
          f"| mode: {args.mode} | seed: {args.seed} | outdir: {args.outdir}")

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
    sessions, pretrained_from, saved_act_rng, elapsed = [info], None, None, 0.0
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
                         sessions=sessions, pretrained_from=pretrained_from), ckpt_path)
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
                         act_rng=saved_act_rng)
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
    print("=" * 50)

    if args.mode != "pretrain":
        agent.save(f"{stem}_sac.pt")
    print(f"Saved outputs with prefix {stem}_")


if __name__ == "__main__":
    main()
'''

NEW["data_collector.py"] = r'''"""Train a basic online SAC agent and dump its full replay buffer as the offline dataset.
Outputs: dataset --out (default <outdir>/offline_dataset_<env>.pkl, written atomically) and
<outdir>/collect_<env>_s<seed>_{ckpt.pt, ckpt_buf.pkl, metrics.json, curve.png}.
Checkpoints every --ckpt_every steps; --resume continues after a disconnect. An existing dataset
or run is never replaced unless --overwrite is given."""
import argparse
import os
import sys
import time
import numpy as np
import torch

from utils import (configure, sync, run_info, set_seed, rng_state, set_rng_state, make_env,
                   env_dims, check_dims, plot_curve, get_preset, return_report, atomic_save,
                   atomic_json, atomic_buffer_save, restore_buffer)
from buffer import ReplayBuffer
from sac_agent import SACAgent


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--env", default="Pendulum-v1")
    cfg = get_preset(pre.parse_known_args()[0].env)

    p = argparse.ArgumentParser(parents=[pre])
    p.add_argument("--steps", type=int, default=cfg["collect_steps"])
    p.add_argument("--start_steps", type=int, default=cfg["start_steps"])
    p.add_argument("--batch_size", type=int, default=cfg["batch_size"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="default: <outdir>/offline_dataset_<env>.pkl")
    p.add_argument("--ckpt_every", type=int, default=cfg["ckpt_every"])
    p.add_argument("--target_return", type=float, default=cfg["target_return"])
    p.add_argument("--solved_return", type=float, default=cfg["solved_return"])
    p.add_argument("--resume", action="store_true")
    p.add_argument("--overwrite", action="store_true",
                   help="allow replacing an existing dataset / collection run")
    p.add_argument("--outdir", default=".")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--threads", type=int, default=4, help="torch CPU threads (logged)")
    p.add_argument("--stop_at", type=int, default=None, help=argparse.SUPPRESS)  # tests: exit 3 after this checkpoint
    args = p.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    out = args.out or os.path.join(args.outdir, f"offline_dataset_{args.env}.pkl")
    stem = os.path.join(args.outdir, f"collect_{args.env}_s{args.seed}")
    ckpt_path, buf_ckpt = f"{stem}_ckpt.pt", f"{stem}_ckpt_buf.pkl"
    if not args.overwrite:
        if os.path.exists(out):
            sys.exit(f"[stop] dataset {out} already exists; rename/move it or pass --overwrite")
        if os.path.exists(ckpt_path) and not args.resume:
            sys.exit(f"[stop] {ckpt_path} exists; use --resume to continue or --overwrite")

    dev = configure(args.device, args.threads)
    set_seed(args.seed)
    info = run_info(dev)
    env = make_env(args.env, args.seed, render_mode=None)
    obs_dim, act_dim, lim = env_dims(env)
    check_dims(args.env, obs_dim, act_dim, lim)
    print(f"Device: {dev} | threads: {info['threads']} | host: {info['host']} | env: {args.env} "
          f"| obs_dim={obs_dim} act_dim={act_dim} act_limit={lim}")
    agent = SACAgent(obs_dim, act_dim, dev)
    buf = ReplayBuffer(obs_dim, act_dim, args.steps, dev)

    ep_rets, ep_ends, t_start, elapsed = [], [], 0, 0.0
    timing = dict(update_s=0.0, updates=0, env_s=0.0, env_steps=0)
    sessions = [info]
    if args.resume and os.path.exists(ckpt_path) and os.path.exists(buf_ckpt):
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        agent.load_state(ck["agent"])
        ep_rets, ep_ends, t_start, elapsed = ck["ep_rets"], ck["ep_ends"], ck["t"], ck["elapsed"]
        timing.update(ck.get("timing", {}))
        sessions = ck.get("sessions", []) + [info]
        set_rng_state(ck.get("rng"))
        if ck.get("act_rng") is not None:
            env.action_space.np_random.bit_generator.state = ck["act_rng"]
        buf = restore_buffer(buf_ckpt, args.steps, n=t_start, dev=dev)  # truncate if buffer is newer
        print(f"Resumed from step {t_start} ({buf.size} transitions)")
    elif args.resume:
        print("No checkpoint found; starting fresh")
    t0 = time.time() - elapsed

    def write_metrics(t, complete=False):
        rep = return_report(ep_rets, args.target_return)
        if ep_ends:
            plot_curve(ep_ends, ep_rets, f"{stem}_curve.png", f"Data collection: {args.env}",
                       "Env steps", args.target_return, args.solved_return,
                       smooth=50, ylabel="Episode return")
        atomic_json(dict(ep_ends=ep_ends, ep_rets=ep_rets, report=rep, timing=timing,
                         sessions=sessions, progress=dict(step=t, complete=complete),
                         args=vars(args)), f"{stem}_metrics.json")
        return rep

    def snapshot(t):
        atomic_buffer_save(buf, buf_ckpt)  # buffer first, ckpt second (ckpt = commit marker)
        atomic_save(dict(agent=agent.state(), t=t, ep_rets=ep_rets, ep_ends=ep_ends,
                         elapsed=time.time() - t0, timing=timing, rng=rng_state(),
                         act_rng=env.action_space.np_random.bit_generator.state,
                         sessions=sessions), ckpt_path)
        write_metrics(t)
        print(f"[ckpt] step {t} -> {ckpt_path}", flush=True)
        if args.stop_at is not None and t == args.stop_at:
            print(f"[test] simulated disconnect after step {t}")
            sys.exit(3)

    o, _ = env.reset(seed=args.seed + t_start)
    ep_ret = 0.0
    for t in range(t_start + 1, args.steps + 1):
        te = time.perf_counter()
        a = env.action_space.sample() / lim if t <= args.start_steps else agent.act(o)
        o2, r, term, trunc, _ = env.step(a * lim)
        buf.add(o, a, r, o2, float(term))
        o, ep_ret = o2, ep_ret + r
        if term or trunc:
            ep_rets.append(float(ep_ret)); ep_ends.append(t)
            print(f"[collect] step {t} | episode return {ep_ret:.1f} | "
                  f"avg(last10) {np.mean(ep_rets[-10:]):.1f}")
            o, _ = env.reset(); ep_ret = 0.0
        timing["env_s"] += time.perf_counter() - te
        timing["env_steps"] += 1
        if t > args.start_steps:
            sync(dev); tu = time.perf_counter()
            agent.update(buf.sample(args.batch_size))
            sync(dev); timing["update_s"] += time.perf_counter() - tu
            timing["updates"] += 1
        if t % args.ckpt_every == 0:
            snapshot(t)

    rep = write_metrics(args.steps, complete=True)
    atomic_buffer_save(buf, out, meta=dict(env=args.env, steps=args.steps, seed=args.seed,
                                           report=rep, sessions=sessions))
    print("[dataset] " + " | ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
                                    for k, v in rep.items()))
    if args.target_return is not None and rep.get("frac_ge_target", 0.0) == 0.0:
        print(f"[warn] no collected episode reached target {args.target_return}: "
              f"dataset has no target-level trajectories (raise --steps)")
    print(f"Saved {buf.size} transitions to {out}")


if __name__ == "__main__":
    main()
'''


NEW_SHA = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in NEW.items()}


def sha(path):
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def classify(name, h):
    if h is None:
        return "missing"
    if h == ORIG[name]:
        return "original"
    if name in NEW and h == NEW_SHA[name]:
        return "patched"
    return "UNKNOWN"


def atomic_write(path, text):
    tmp = path + ".step1tmp"
    with open(tmp, "w", newline="\n") as f:
        f.write(text)
    if os.path.exists(path):
        shutil.copymode(path, tmp)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- check / apply
def check(root):
    print("== 1. folder check ==")
    dirs = [os.path.join(root, d) for d in FOLDERS]
    for d in dirs:
        if not os.path.isdir(d):
            sys.exit(f"[abort] folder not found: {d}")
    problems, states = [], {}
    for name in sorted(ORIG):
        st = [classify(name, sha(os.path.join(d, name))) for d in dirs]
        states[name] = st
        print(f"  {name:<18} PEN={st[0]:<9} BPW={st[1]}")
        for d, s in zip(FOLDERS, st):
            if s in ("missing", "UNKNOWN"):
                problems.append(f"{d}/{name} is {s} (expected the attached original or the step-1 version)")
    extras = sorted({f for d in dirs for f in os.listdir(d)
                     if f.endswith(".py") and f not in ORIG})
    for f in extras:
        hs = [sha(os.path.join(d, f)) for d in dirs]
        tag = ("old '_1' file, ignored" if f[:-3].endswith("_1") else
               "identical in both folders" if hs[0] == hs[1] else
               "DIFFERS between folders" if None not in hs else "present in one folder only")
        print(f"  extra: {f:<18} {tag} (not modified)")
    if problems:
        print("\n".join("[abort] " + p for p in problems))
        sys.exit("Nothing was written. Paste this output back.")
    return dirs, states, extras


def apply(dirs, states):
    print("== 2. apply fixes ==")
    for name, text in NEW.items():
        for d, st in zip(dirs, states[name]):
            if st == "patched":
                print(f"  {os.path.basename(d)}/{name}: already patched")
            else:
                atomic_write(os.path.join(d, name), text)
                print(f"  {os.path.basename(d)}/{name}: patched")
    print("== 3. verify ==")
    for name in sorted(ORIG):
        hs = [sha(os.path.join(d, name)) for d in dirs]
        want = NEW_SHA.get(name, ORIG[name])
        if hs[0] != hs[1] or hs[0] != want:
            sys.exit(f"[abort] verification failed for {name}")
    for d in dirs:
        for f in sorted(os.listdir(d)):
            if f.endswith(".py"):
                with open(os.path.join(d, f)) as fh:
                    compile(fh.read(), f, "exec")
    print("  both folders byte-identical for all checked files; all .py files compile")


def write_gitignore(root):
    print("== 4. .gitignore ==")
    path = os.path.join(root, ".gitignore")
    have = open(path).read().splitlines() if os.path.exists(path) else []
    missing = [g for g in GITIGNORE if g not in [h.strip() for h in have]]
    if missing:
        with open(path, "a") as f:
            if have and have[-1].strip():
                f.write("\n")
            f.write("\n".join(missing) + "\n")
    print(f"  {path}: added {missing if missing else 'nothing (already complete)'}")


# ----------------------------------------------------------------------------- smoke test
CQL_TEST = r'''
import math, sys, torch
sys.path.insert(0, sys.argv[1])
from sac_agent import SACAgent
torch.manual_seed(0)
B, n, od, ad = 6, 10, 3, 1
ag = SACAgent(od, ad, torch.device("cpu"))
s, s2, a = torch.randn(B, od), torch.randn(B, od), torch.rand(B, ad) * 2 - 1
with torch.no_grad():
    q1d, q2d = ag.critic(s, a)
    torch.manual_seed(1)
    new = ag._cql_penalty(s, s2, q1d, q2d, n=n)
    torch.manual_seed(1)                       # same random draws, naive per-state loop
    rand_a = torch.rand(B * n, ad) * 2 - 1
    pa, plogp = ag.actor(s.repeat_interleave(n, 0))
    na, nlogp = ag.actor(s2.repeat_interleave(n, 0))
    ref = 0.0
    for k, qd in enumerate((q1d, q2d)):
        tot = 0.0
        for b in range(B):
            sl, sb = slice(b * n, (b + 1) * n), s[b].expand(n, od)   # all at CURRENT state s_b
            vals = torch.cat([ag.critic(sb, rand_a[sl])[k] - ad * math.log(0.5),
                              ag.critic(sb, pa[sl])[k] - plogp[sl],
                              ag.critic(sb, na[sl])[k] - nlogp[sl]])
            tot = tot + torch.logsumexp(vals, 0) - qd[b]
        ref = ref + tot / B
print("batched", float(new), "reference", float(ref))
assert torch.allclose(new, ref, atol=1e-4), "batched CQL penalty != reference"
print("CQL_OK")
'''

BPW_TEST = r'''
import sys
sys.path.insert(0, sys.argv[1])
import gymnasium as gym
from utils import ENV_PRESETS
e = gym.make("BipedalWalker-v3"); e.reset(seed=0); e.close()
p = ENV_PRESETS["BipedalWalker-v3"]
assert (p["online_steps"], p["pretrain_steps"], p["eval_episodes"], p["ckpt_every"]) == (150000, 50000, 10, 10000), p
print("BPW_OK")
'''


class SmokeFail(Exception):
    pass


def smoke(root, keep):
    print("== 5. smoke test (Pendulum, CPU, 4 threads) ==")
    pen, bpw = (os.path.join(root, d) for d in FOLDERS)
    T = tempfile.mkdtemp(prefix="ars_step1_smoke_")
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
        print(f"  [{'PASS' if ok else 'FAIL'}] {label:<34} exit {r.returncode} ({time.time() - t:.0f}s)")
        if not ok:
            print("\n".join("      | " + l for l in out.strip().splitlines()[-25:]))
            raise SmokeFail(label)
        return out

    def need(label, cond, detail=""):
        print(f"  [{'PASS' if cond else 'FAIL'}] {label} {detail}")
        if not cond:
            raise SmokeFail(label)

    def metrics(path):
        with open(os.path.join(T, path)) as f:
            return json.load(f)

    TR, DC = os.path.join(pen, "train.py"), os.path.join(pen, "data_collector.py")
    common = ["--env", "Pendulum-v1", "--device", "cpu", "--threads", "4", "--batch_size", "64",
              "--eval_episodes", "2"]
    ds = os.path.join("out", "offline_dataset_Pendulum-v1.pkl")
    try:
        with open(os.path.join(T, "cql_test.py"), "w") as f:
            f.write(CQL_TEST)
        with open(os.path.join(T, "bpw_test.py"), "w") as f:
            f.write(BPW_TEST)
        o = run("cql penalty == naive reference", ["cql_test.py", pen])
        need("CQL evaluated at s, batched", "CQL_OK" in o)

        col = [DC, "--env", "Pendulum-v1", "--device", "cpu", "--threads", "4", "--batch_size", "64",
               "--steps", "1500", "--start_steps", "500", "--ckpt_every", "500", "--outdir", "out"]
        run("collect: disconnect at 1000", col + ["--stop_at", "1000"], expect=3)
        run("collect: refuses fresh restart", col, expect=1)
        run("collect: --resume", col + ["--resume"])
        with open(os.path.join(T, ds), "rb") as f:
            d = pickle.load(f)
        m = metrics("out/collect_Pendulum-v1_s0_metrics.json")
        need("dataset size / meta", len(d["rew"]) == 1500 and "sessions" in d["meta"],
             f"(n={len(d['rew'])})")
        need("collect timing survives resume", m["timing"]["updates"] == 1000 and
             m["timing"]["env_steps"] == 1500 and len(m["sessions"]) == 2,
             f"(updates={m['timing']['updates']})")
        run("collect: refuses to replace dataset", col + ["--resume"], expect=1)

        pre = [TR] + common + ["--mode", "pretrain", "--dataset", ds, "--pretrain_steps", "400",
                               "--ckpt_every", "100", "--outdir", "out"]
        run("pretrain: disconnect at 200", pre + ["--stop_at", "200"], expect=3)
        run("pretrain: --resume", pre + ["--resume"])
        import torch  # venv torch; only used to inspect the pretrain file
        pt = torch.load(os.path.join(T, "out", "Pendulum-v1_pretrain_s0.pt"),
                        map_location="cpu", weights_only=False)
        need("pretrain file = full state, CPU-loadable",
             {"critic_targ", "actor_opt", "critic_opt", "alpha_opt"} <= set(pt["agent"]) and
             pt["meta"]["seed"] == 0 and pt["meta"]["env"] == "Pendulum-v1")
        m = metrics("out/Pendulum-v1_pretrain_s0_metrics.json")
        need("pretrain updates counted once", m["timing"]["pretrain_updates"] == 400,
             f"({m['timing']['pretrain_updates']})")

        hyb = [TR] + common + ["--mode", "hybrid", "--dataset", ds, "--pretrained",
                               os.path.join("out", "Pendulum-v1_pretrain_s0.pt"),
                               "--online_steps", "1200", "--hybrid_update_after", "256",
                               "--eval_every", "400", "--ckpt_every", "400", "--outdir", "out"]
        run("hybrid(--pretrained): disconnect 800", hyb + ["--stop_at", "800"], expect=3)
        run("hybrid(--pretrained): --resume", hyb + ["--resume"])
        m = metrics("out/Pendulum-v1_hybrid_s0_metrics.json")
        tm = m["timing"]
        need("hybrid eval points", m["history"]["x"] == [0, 400, 800, 1200], str(m["history"]["x"]))
        need("hybrid timers (945 updates, 1200 env steps)",
             tm["online_updates"] == 945 and tm["online_env_steps"] == 1200 and
             tm["online_update_s"] > 0 and tm["pretrain_updates"] == 0,
             f"(updates={tm['online_updates']}, upd_s={tm['online_update_s']:.2f})")
        need("full-state pretrain loaded", m["pretrained_from"]["kind"] == "full")
        need("provenance + fixed eval seeds",
             len(m["sessions"]) == 2 and m["sessions"][0]["device"] == "cpu" and
             m["sessions"][0]["threads"] == 4 and m["eval_seeds"] == [100000, 100001] and
             "sustained_convergence_step" in m)

        onl = [TR] + common + ["--mode", "online", "--online_steps", "1000", "--start_steps", "300",
                               "--update_after", "300", "--eval_every", "500", "--ckpt_every", "500",
                               "--outdir", "out"]
        run("online", onl)
        m = metrics("out/Pendulum-v1_online_s0_metrics.json")
        need("online eval points / updates", m["history"]["x"] == [500, 1000] and
             m["timing"]["online_updates"] == 701, f"({m['timing']['online_updates']})")
        run("online: refuses fresh restart", onl, expect=1)
        mt = os.path.getmtime(os.path.join(T, "out/Pendulum-v1_online_s0_metrics.json"))
        o = run("online: --resume on finished run", onl + ["--resume"])
        need("finished run left untouched", "already complete" in o and
             os.path.getmtime(os.path.join(T, "out/Pendulum-v1_online_s0_metrics.json")) == mt)

        run("offline (legacy mode)", [TR] + common + ["--mode", "offline", "--dataset", ds,
                                                      "--offline_steps", "200", "--eval_every", "100",
                                                      "--ckpt_every", "100", "--outdir", "out"])
        m = metrics("out/Pendulum-v1_offline_s0_metrics.json")
        need("offline eval points / updates", m["history"]["x"] == [100, 200] and
             m["timing"]["offline_updates"] == 200)

        run("hybrid with own pretrain (legacy)", [TR] + common + [
            "--mode", "hybrid", "--dataset", ds, "--pretrain_steps", "100", "--online_steps", "400",
            "--hybrid_update_after", "64", "--eval_every", "200", "--ckpt_every", "200",
            "--seed", "1", "--outdir", "out_legacy"])
        m = metrics("out_legacy/Pendulum-v1_hybrid_s1_metrics.json")
        need("legacy hybrid counts", m["history"]["x"] == [0, 200, 400] and
             m["timing"]["pretrain_updates"] == 100 and m["timing"]["online_updates"] == 337)
        run("BipedalWalker import + presets", ["bpw_test.py", bpw])
    except SmokeFail as e:
        print(f"SMOKE TEST FAILED at: {e}\n  logs kept in {T}")
        sys.exit(1)
    info = metrics("out/Pendulum-v1_hybrid_s0_metrics.json")["sessions"][0]
    print(f"  all smoke checks passed in {time.time() - t_all:.0f}s | python {info['python']} "
          f"torch {info['torch']} gymnasium {info['gymnasium']} | {info.get('cpu', info['machine'])}")
    if keep:
        print(f"  smoke outputs kept in {T}")
    else:
        shutil.rmtree(T, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--no-smoke", action="store_true")
    ap.add_argument("--keep-smoke", action="store_true")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    print(f"root: {root} | python: {sys.executable}")
    dirs, states, _ = check(root)
    if a.check_only:
        print("check-only: nothing written")
        return
    apply(dirs, states)
    write_gitignore(root)
    if not a.no_smoke:
        smoke(root, a.keep_smoke)
    print("STEP 1 OK")


if __name__ == "__main__":
    main()
