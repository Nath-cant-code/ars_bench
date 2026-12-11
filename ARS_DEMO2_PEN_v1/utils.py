import json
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
