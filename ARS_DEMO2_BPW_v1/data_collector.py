"""Train a basic online SAC agent and dump its full replay buffer as the offline dataset.
Checkpoints (_ckpt.pt + partial buffer + metrics .json + curve .png) every --ckpt_every steps;
--resume continues from the last checkpoint after a Colab disconnect."""
import argparse
import os
import time
import numpy as np
import torch

from utils import (device, set_seed, make_env, env_dims, check_dims, plot_curve, get_preset,
                   return_report, atomic_save, atomic_json, atomic_buffer_save, restore_buffer)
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
    p.add_argument("--out", default=None, help="default: ./offline_dataset_<env>.pkl")
    p.add_argument("--ckpt_every", type=int, default=cfg["ckpt_every"])
    p.add_argument("--target_return", type=float, default=cfg["target_return"])
    p.add_argument("--solved_return", type=float, default=cfg["solved_return"])
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    out = args.out or f"./offline_dataset_{args.env}.pkl"
    stem = f"./collect_{args.env}"
    ckpt_path, buf_ckpt = f"{stem}_ckpt.pt", f"{stem}_ckpt_buf.pkl"

    set_seed(args.seed)
    env = make_env(args.env, args.seed, render_mode=None)
    obs_dim, act_dim, lim = env_dims(env)
    check_dims(args.env, obs_dim, act_dim, lim)
    print(f"Device: {device} | env: {args.env} | obs_dim={obs_dim} act_dim={act_dim} act_limit={lim}")
    agent = SACAgent(obs_dim, act_dim, device)
    buf = ReplayBuffer(obs_dim, act_dim, args.steps, device)

    ep_rets, ep_ends, t_start, elapsed = [], [], 0, 0.0
    if args.resume and os.path.exists(ckpt_path) and os.path.exists(buf_ckpt):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        agent.load_state(ck["agent"])
        ep_rets, ep_ends, t_start, elapsed = ck["ep_rets"], ck["ep_ends"], ck["t"], ck["elapsed"]
        buf = restore_buffer(buf_ckpt, args.steps, n=t_start)  # truncate if buffer is newer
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
        atomic_json(dict(ep_ends=ep_ends, ep_rets=ep_rets, report=rep,
                         progress=dict(step=t, complete=complete), args=vars(args)),
                    f"{stem}_metrics.json")
        return rep

    def snapshot(t):
        atomic_buffer_save(buf, buf_ckpt)  # buffer first, ckpt second (ckpt = commit marker)
        atomic_save(dict(agent=agent.state(), t=t, ep_rets=ep_rets, ep_ends=ep_ends,
                         elapsed=time.time() - t0), ckpt_path)
        write_metrics(t)
        print(f"[ckpt] step {t} -> {ckpt_path}")

    o, _ = env.reset(seed=args.seed + t_start)
    ep_ret = 0.0
    for t in range(t_start + 1, args.steps + 1):
        a = env.action_space.sample() / lim if t <= args.start_steps else agent.act(o)
        o2, r, term, trunc, _ = env.step(a * lim)
        buf.add(o, a, r, o2, float(term))
        o, ep_ret = o2, ep_ret + r
        if term or trunc:
            ep_rets.append(float(ep_ret)); ep_ends.append(t)
            print(f"[collect] step {t} | episode return {ep_ret:.1f} | "
                  f"avg(last10) {np.mean(ep_rets[-10:]):.1f}")
            o, _ = env.reset(); ep_ret = 0.0
        if t > args.start_steps:
            agent.update(buf.sample(args.batch_size))
        if t % args.ckpt_every == 0:
            snapshot(t)

    rep = write_metrics(args.steps, complete=True)
    buf.save(out, meta=dict(env=args.env, steps=args.steps, seed=args.seed, report=rep))
    print("[dataset] " + " | ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
                                    for k, v in rep.items()))
    if args.target_return is not None and rep.get("frac_ge_target", 0.0) == 0.0:
        print(f"[warn] no collected episode reached target {args.target_return}: "
              f"dataset has no target-level trajectories (raise --steps)")
    print(f"Saved {buf.size} transitions to {out}")


if __name__ == "__main__":
    main()
