"""Normalisation references for RQ2 (written once per environment, before any comparison).
  R_random : mean return of a uniform-random policy on the fixed evaluation start states
             (reset seeds eval_seed_base + i, i = 0..episodes-1; a superset of the training evals).
  R_ref    : reference from the data collector's episode returns (last-100 and last-20 means).
  normalised score = 100 * (R - R_random) / (R_ref - R_random)
Example: python norm_refs.py --env Pendulum-v1"""
import argparse
import json
import os
import sys
import numpy as np
import torch

from utils import EVAL_SEED_BASE, make_env, atomic_json, return_report, run_info


def random_returns(env_name, episodes, seed_base):
    env = make_env(env_name, seed_base)  # seeds the action space: reproducible random actions
    rets = []
    for ep in range(episodes):
        env.reset(seed=seed_base + ep)
        done, ret = False, 0.0
        while not done:
            _, r, term, trunc, _ = env.step(env.action_space.sample())
            ret += r
            done = term or trunc
        rets.append(float(ret))
    env.close()
    return rets


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="Pendulum-v1")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--eval_seed_base", type=int, default=EVAL_SEED_BASE)
    p.add_argument("--collect_metrics", default=None,
                   help="default: ./collect_<env>_s0_metrics.json, else ./collect_<env>_metrics.json")
    p.add_argument("--out", default=None, help="default: ./norm_refs_<env>.json")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    out = args.out or f"./norm_refs_{args.env}.json"
    if os.path.exists(out) and not args.overwrite:
        sys.exit(f"[stop] {out} already exists; pass --overwrite to replace it")
    cm = args.collect_metrics
    if cm is None:
        cands = [f"./collect_{args.env}_s0_metrics.json", f"./collect_{args.env}_metrics.json"]
        cm = next((c for c in cands if os.path.exists(c)), None)
        if cm is None:
            sys.exit(f"[stop] no collector metrics found ({cands})")
    with open(cm) as f:
        ep_rets = json.load(f)["ep_rets"]

    rr = random_returns(args.env, args.episodes, args.eval_seed_base)
    rep = return_report(ep_rets)
    refs = dict(env=args.env,
                R_random=float(np.mean(rr)), R_random_std=float(np.std(rr)),
                random_episodes=args.episodes, eval_seed_base=args.eval_seed_base,
                R_ref_last100=float(np.mean(ep_rets[-100:])),
                R_ref_last20=float(np.mean(ep_rets[-20:])),
                collector_episodes=len(ep_rets), collector_report=rep,
                collect_metrics=os.path.basename(cm),
                run_info=run_info(torch.device("cpu")))
    atomic_json(refs, out)
    print(f"[refs] {args.env}: R_random={refs['R_random']:.1f} (+-{refs['R_random_std']:.1f}, "
          f"n={args.episodes}) | R_ref last100={refs['R_ref_last100']:.1f} "
          f"last20={refs['R_ref_last20']:.1f} | collector episodes={len(ep_rets)} -> {out}")


if __name__ == "__main__":
    main()
