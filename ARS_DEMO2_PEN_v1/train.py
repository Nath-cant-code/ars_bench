"""Modes: online | offline | pretrain | hybrid.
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
