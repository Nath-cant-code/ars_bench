"""Modes: online | offline | hybrid (static 50/50 offline/online batches).
Example: python train.py --env BipedalWalker-v3 --mode hybrid --resume
Checkpoints (_ckpt.pt + metrics .json + curve .png) every --ckpt_every steps (env steps in
online/hybrid-online, gradient steps in offline/pretrain); --resume continues after a disconnect."""
import argparse
import os
import time
import numpy as np
import torch

from utils import (device, set_seed, make_env, env_dims, check_dims, evaluate, plot_curve,
                   steps_to_target, get_preset, atomic_save, atomic_json, atomic_buffer_save,
                   restore_buffer)
from buffer import ReplayBuffer
from sac_agent import SACAgent


# ---- TASK 3 HOOK: static 50/50 mix. Replace this (and the two .sample() calls in
# ---- run_online_phase) with the dynamic TD-error heuristic.
def cat_batches(b1, b2):
    return tuple(torch.cat([x, y], dim=0) for x, y in zip(b1, b2))


def log_eval(hist, x, ret, t0, tag):
    hist["x"].append(x); hist["ret"].append(ret)
    print(f"[{tag}] step {x:>7} | avg reward {ret:9.1f} | time {time.time() - t0:6.0f}s")


def run_offline_phase(agent, offline_buf, args, lim, hist, t0, steps, tag,
                      record=True, start=0, on_ckpt=None):
    for g in range(start + 1, steps + 1):
        agent.update(offline_buf.sample(args.batch_size), cql_alpha=args.cql_alpha)
        if record and g % args.eval_every == 0:
            log_eval(hist, g, evaluate(agent, args.env, lim, args.eval_episodes, args.seed), t0, tag)
        if on_ckpt and g % args.ckpt_every == 0:
            on_ckpt(g)


def run_online_phase(agent, args, lim, hist, t0, offline_buf=None, start=0,
                     online_buf=None, on_ckpt=None):
    env = make_env(args.env, args.seed, render_mode=None)
    obs_dim, act_dim, _ = env_dims(env)
    if online_buf is None:
        online_buf = ReplayBuffer(obs_dim, act_dim, max(args.replay_size, args.online_steps), device)
    hybrid = offline_buf is not None
    half = args.batch_size // 2
    update_after = (max(args.hybrid_update_after, half) if hybrid
                    else max(args.update_after, args.batch_size))
    tag = "hybrid-online" if hybrid else "online"

    o, _ = env.reset(seed=args.seed + start)
    for t in range(start + 1, args.online_steps + 1):
        if not hybrid and t <= args.start_steps:
            a = env.action_space.sample() / lim
        else:
            a = agent.act(o)
        o2, r, term, trunc, _ = env.step(a * lim)
        online_buf.add(o, a, r, o2, float(term))
        o = o2
        if term or trunc:
            o, _ = env.reset()

        if t >= update_after:
            if hybrid:  # static 50/50 mix  <-- TASK 3: replace with TD-error heuristic
                batch = cat_batches(offline_buf.sample(half),
                                    online_buf.sample(args.batch_size - half))
            else:
                batch = online_buf.sample(args.batch_size)
            agent.update(batch, cql_alpha=args.finetune_cql_alpha)

        if t % args.eval_every == 0:
            log_eval(hist, t, evaluate(agent, args.env, lim, args.eval_episodes, args.seed), t0, tag)
        if on_ckpt and t % args.ckpt_every == 0:
            on_ckpt(t, online_buf)
    env.close()
    return online_buf


# argparse manages the 3 configurations (online, offline, hybrid); defaults come from the
# per-env preset in utils.ENV_PRESETS and can be overridden on the command line.
def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--env", default="Pendulum-v1")
    cfg = get_preset(pre.parse_known_args()[0].env)

    p = argparse.ArgumentParser(parents=[pre])
    p.add_argument("--mode", default="hybrid", choices=["online", "offline", "hybrid"])
    p.add_argument("--dataset", default=None, help="default: ./offline_dataset_<env>.pkl")
    p.add_argument("--online_steps", type=int, default=cfg["online_steps"])
    p.add_argument("--offline_steps", type=int, default=cfg["offline_steps"], help="grad steps (offline mode)")
    p.add_argument("--pretrain_steps", type=int, default=cfg["pretrain_steps"], help="grad steps (hybrid pretrain)")
    p.add_argument("--start_steps", type=int, default=cfg["start_steps"])
    p.add_argument("--update_after", type=int, default=cfg["update_after"])
    p.add_argument("--hybrid_update_after", type=int, default=cfg["hybrid_update_after"])
    p.add_argument("--batch_size", type=int, default=cfg["batch_size"])
    p.add_argument("--replay_size", type=int, default=cfg["replay_size"],
                   help="online buffer capacity (effective: max(replay_size, online_steps))")
    p.add_argument("--cql_alpha", type=float, default=cfg["cql_alpha"], help="CQL weight in offline phase (0 = plain SAC)")
    p.add_argument("--finetune_cql_alpha", type=float, default=cfg["finetune_cql_alpha"])
    p.add_argument("--eval_every", type=int, default=cfg["eval_every"])
    p.add_argument("--eval_episodes", type=int, default=cfg["eval_episodes"])
    p.add_argument("--target_return", type=float, default=cfg["target_return"])
    p.add_argument("--solved_return", type=float, default=cfg["solved_return"])
    p.add_argument("--ckpt_every", type=int, default=cfg["ckpt_every"])
    p.add_argument("--resume", action="store_true", help="continue from ./<env>_<mode>_ckpt.pt")
    p.add_argument("--pretrained", default=None,
                   help="hybrid only: weights from an offline run (*_offline_sac.pt); skips pretraining")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    target, solved = args.target_return, args.solved_return
    dataset = args.dataset or f"./offline_dataset_{args.env}.pkl"
    stem = f"./{args.env}_{args.mode}"
    ckpt_path, buf_ckpt = f"{stem}_ckpt.pt", f"{stem}_ckpt_online_buf.pkl"
    set_seed(args.seed)
    print(f"Device: {device} | env: {args.env} | mode: {args.mode}")

    probe = make_env(args.env, args.seed, render_mode=None)
    obs_dim, act_dim, lim = env_dims(probe)
    probe.close()
    check_dims(args.env, obs_dim, act_dim, lim)
    print(f"obs_dim={obs_dim} act_dim={act_dim} act_limit={lim} | target={target} solved={solved} "
          f"| cql_alpha={args.cql_alpha}")
    agent = SACAgent(obs_dim, act_dim, device)

    hist = {"x": [], "ret": []}
    state = {"phase": "pretrain" if args.mode == "hybrid" else args.mode, "step": 0}
    elapsed = 0.0
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        agent.load_state(ck["agent"])
        hist, state, elapsed = ck["hist"], ck["state"], ck["elapsed"]
        print(f"Resumed {ckpt_path}: phase={state['phase']} step={state['step']}")
    elif args.resume:
        print("No checkpoint found; starting fresh")
    t0 = time.time() - elapsed

    xlabel = {"online": "Env steps",
              "offline": "Gradient steps (no env interaction in training)",
              "hybrid": "Online env steps (after offline pretrain)"}[args.mode]

    def write_progress(phase, step, complete=False):
        conv = steps_to_target(hist["x"], hist["ret"], target) if target is not None else None
        solved_step = steps_to_target(hist["x"], hist["ret"], solved) if solved is not None else None
        final_avg = float(np.mean(hist["ret"][-3:])) if hist["ret"] else None
        best = float(max(hist["ret"])) if hist["ret"] else None
        if hist["x"]:
            plot_curve(hist["x"], hist["ret"], f"{stem}_curve.png",
                       f"{args.env} - {args.mode} SAC", xlabel, target, solved)
        atomic_json(dict(history=hist, convergence_step=conv, solved_step=solved_step,
                         final_avg_reward=final_avg, best_reward=best, target=target,
                         solved_return=solved,
                         progress=dict(phase=phase, step=step, complete=complete),
                         args=vars(args)), f"{stem}_metrics.json")
        return conv, solved_step, final_avg, best

    def checkpoint(phase, step, online_buf=None):
        if online_buf is not None:  # buffer first, ckpt second (ckpt = commit marker)
            atomic_buffer_save(online_buf, buf_ckpt)
        atomic_save(dict(agent=agent.state(), state=dict(phase=phase, step=step), hist=hist,
                         elapsed=time.time() - t0), ckpt_path)
        write_progress(phase, step)
        print(f"[ckpt] {phase} step {step} -> {ckpt_path}")

    offline_buf = None
    if args.mode != "online" and state["phase"] != "done":
        offline_buf = ReplayBuffer.load(dataset, device)
        print(f"Loaded {offline_buf.size} offline transitions from {dataset}")

    if state["phase"] == "offline":
        run_offline_phase(agent, offline_buf, args, lim, hist, t0, args.offline_steps, "offline",
                          start=state["step"], on_ckpt=lambda g: checkpoint("offline", g))
        state = {"phase": "done", "step": 0}

    if state["phase"] == "pretrain":
        if args.pretrained:
            agent.load(args.pretrained)
            print(f"Loaded pretrained weights from {args.pretrained} (pretraining skipped)")
        else:
            run_offline_phase(agent, offline_buf, args, lim, hist, t0, args.pretrain_steps,
                              "pretrain", record=False, start=state["step"],
                              on_ckpt=lambda g: checkpoint("pretrain", g))
        log_eval(hist, 0, evaluate(agent, args.env, lim, args.eval_episodes, args.seed), t0, "post-pretrain")
        agent.save(f"{stem}_pretrained_sac.pt")
        state = {"phase": "online", "step": 0}
        checkpoint("online", 0)

    if state["phase"] == "online":
        online_buf = None
        if state["step"] > 0:
            if os.path.exists(buf_ckpt):
                online_buf = restore_buffer(buf_ckpt, max(args.replay_size, args.online_steps),
                                            n=state["step"])
                print(f"Restored online buffer ({online_buf.size} transitions)")
            else:
                print("[warn] online buffer checkpoint missing; continuing with an empty buffer")
        run_online_phase(agent, args, lim, hist, t0,
                         offline_buf=offline_buf if args.mode == "hybrid" else None,
                         start=state["step"], online_buf=online_buf,
                         on_ckpt=lambda t, b: checkpoint("online", t, b))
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
    print("=" * 50)

    agent.save(f"{stem}_sac.pt")
    print(f"Saved {stem}_curve.png, {stem}_sac.pt, {stem}_metrics.json")


if __name__ == "__main__":
    main()
