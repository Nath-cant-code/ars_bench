"""Train a basic online SAC agent and dump its full replay buffer as the offline dataset.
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
