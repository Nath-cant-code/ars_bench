#!/usr/bin/env python3
"""STEP 2 - Pendulum dataset (20k), normalisation references, Pendulum online baseline (Mac).

Run from ars_bench/ with the venv python:
  python step2_pendulum_data.py --only dataset refs     # ~3-4 min, then start Colab pretraining
  python step2_pendulum_data.py --only online           # ~12-15 min (5 seeds x 20k, serial)
Options: --seeds 0 1 2 3 4 | --check-only

Idempotent / resumable: requires the step-1 code in both folders; adds norm_refs.py to both
(byte-identity checked). Renames an old Pendulum dataset to *_5k_old.pkl (never deletes).
Finished runs are skipped, interrupted runs continue with --resume. Writes only inside
ARS_DEMO2_PEN_v1 (dataset, collector files, norm_refs, results/, pretrained/) and
norm_refs_BipedalWalker-v3.json in ARS_DEMO2_BPW_v1.
"""
import argparse
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time

FOLDERS = ("ARS_DEMO2_PEN_v1", "ARS_DEMO2_BPW_v1")
EXPECT = {
    "utils.py": "0f4e46c7be1c4dcd25585d0f7e1ed428baa83bf931586dfacbc15fe8e764828e",
    "sac_agent.py": "ed64c3bb34928832fd3e469183cf1e838fb97c67d84d9580955aa997475e8101",
    "train.py": "9a836d00263c806ee86b6bb861d0aaee35f53752b32404415c87a24925cb9d47",
    "data_collector.py": "9051002348eb18423925b71ac06430603cb44a09b298591760992bd131bf0c2e",
}
COLLECT_STEPS = 20_000
EXTRA_COLLECT, EXTRA_ONLINE = [], []        # (empty for real runs)
DS = "offline_dataset_Pendulum-v1.pkl"
DS_OLD = "offline_dataset_Pendulum-v1_5k_old.pkl"
NEW = {}
NEW["norm_refs.py"] = r'''"""Normalisation references for RQ2 (written once per environment, before any comparison).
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
'''

NEW_SHA = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in NEW.items()}
HOW = ["--device", "cpu", "--threads", "4"]


def sha(path):
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def check_code(dirs, write):
    print("== code check ==")
    for name, h in sorted(EXPECT.items()):
        got = [sha(os.path.join(d, name)) for d in dirs]
        if got != [h, h]:
            sys.exit(f"[abort] {name} is not the step-1 version in both folders: run "
                     f"step1_audit_fixes.py first (nothing written)")
    print(f"  step-1 code present and identical in both folders ({len(EXPECT)} files)")
    for name, text in NEW.items():
        got = [sha(os.path.join(d, name)) for d in dirs]
        for d, g in zip(dirs, got):
            if g not in (None, NEW_SHA[name]):
                sys.exit(f"[abort] {os.path.basename(d)}/{name} exists with unknown content")
        if not write:
            print(f"  {name}: {'present' if got == [NEW_SHA[name]] * 2 else 'to be added'}")
            continue
        for d, g in zip(dirs, got):
            if g is None:
                tmp = os.path.join(d, name + ".step2tmp")
                with open(tmp, "w", newline="\n") as f:
                    f.write(text)
                os.replace(tmp, os.path.join(d, name))
        if [sha(os.path.join(d, name)) for d in dirs] != [NEW_SHA[name]] * 2:
            sys.exit(f"[abort] {name} verification failed")
        print(f"  {name}: identical in both folders")


def stream(cmd, cwd, log, keep):
    """Run cmd, write full output to log, echo only lines starting with a `keep` prefix."""
    t = time.time()
    with open(log, "a") as lf:
        lf.write(f"\n$ {' '.join(cmd)}\n")
        pr = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, env=dict(os.environ, PYTHONUNBUFFERED="1"))
        tail = []
        for line in pr.stdout:
            lf.write(line)
            tail = (tail + [line.rstrip()])[-20:]
            if line.startswith(keep):
                print("    " + line.rstrip(), flush=True)
        rc = pr.wait()
    if rc != 0:
        print("\n".join("    | " + l for l in tail))
        sys.exit(f"[abort] exit {rc} ({time.time() - t:.0f}s); full log: {log}")
    return time.time() - t


def load_ds(path):
    with open(path, "rb") as f:
        d = pickle.load(f)
    return len(d["rew"]), d.get("meta", {})


def phase_dataset(pen):
    print("== dataset: Pendulum-v1, 20k steps, seed 0 ==")
    ds, old = os.path.join(pen, DS), os.path.join(pen, DS_OLD)
    if os.path.exists(ds):
        n, meta = load_ds(ds)
        if n == COLLECT_STEPS and meta.get("steps") == COLLECT_STEPS and "sessions" in meta:
            print(f"  already regenerated ({n} transitions); skipping")
            return
        if os.path.exists(old):
            sys.exit(f"[abort] {DS} ({n} transitions) is not the new dataset and {DS_OLD} "
                     f"already exists: tell me how to proceed (nothing changed)")
        os.replace(ds, old)
        print(f"  renamed old dataset ({n} transitions) -> {DS_OLD}")
    ck = os.path.exists(os.path.join(pen, "collect_Pendulum-v1_s0_ckpt.pt"))
    cmd = ([sys.executable, "data_collector.py", "--env", "Pendulum-v1", "--seed", "0"] + HOW
           + EXTRA_COLLECT + (["--resume"] if ck else []))
    dt = stream(cmd, pen, os.path.join(pen, "step2_collect.log"),
                ("[ckpt]", "[dataset]", "[warn]", "Saved", "Resumed", "Device"))
    n, meta = load_ds(os.path.join(pen, DS))
    print(f"  dataset: {n} transitions ({dt:.0f}s)")


def phase_refs(pen, bpw):
    print("== normalisation references ==")
    for d, env in ((pen, "Pendulum-v1"), (bpw, "BipedalWalker-v3")):
        out = os.path.join(d, f"norm_refs_{env}.json")
        if os.path.exists(out):
            print(f"  {env}: exists; skipping")
        else:
            if not any(os.path.exists(os.path.join(d, f)) for f in
                       (f"collect_{env}_s0_metrics.json", f"collect_{env}_metrics.json")):
                print(f"  [warn] {env}: no collector metrics in {os.path.basename(d)}; skipped")
                continue
            stream([sys.executable, "norm_refs.py", "--env", env], d,
                   os.path.join(d, "step2_refs.log"), ("[refs]", "[stop]"))
    os.makedirs(os.path.join(pen, "pretrained"), exist_ok=True)


def phase_online(pen, seeds):
    print(f"== online baseline: Pendulum-v1, seeds {seeds}, serial, CPU 4 threads ==")
    res = os.path.join(pen, "results")
    for s in seeds:
        mp = os.path.join(res, f"Pendulum-v1_online_s{s}_metrics.json")
        if os.path.exists(mp) and json.load(open(mp))["progress"]["complete"]:
            print(f"  seed {s}: complete; skipping")
            continue
        cmd = ([sys.executable, "train.py", "--env", "Pendulum-v1", "--mode", "online",
                "--seed", str(s), "--outdir", "results", "--resume"] + HOW + EXTRA_ONLINE)
        print(f"  seed {s}:")
        stream(cmd, pen, os.path.join(pen, "step2_online.log"),
               ("[online]", "Resumed", "No checkpoint", "Average Reward"))


def summary(pen, bpw, seeds):
    print("== PASTE BACK ==")
    cm = os.path.join(pen, "collect_Pendulum-v1_s0_metrics.json")
    if os.path.exists(cm):
        m = json.load(open(cm))
        r, tm = m["report"], m["timing"]
        print(f"dataset: episodes={r.get('episodes')} last100={r.get('last100_mean', 0):.1f} "
              f"median={r.get('median', 0):.1f} max={r.get('max', 0):.1f} "
              f"frac_ge_target={r.get('frac_ge_target', 0):.2f} | "
              f"{tm['updates'] / max(tm['update_s'], 1e-9):.0f} upd/s | host {m['sessions'][-1]['host']}")
    for d, env in ((pen, "Pendulum-v1"), (bpw, "BipedalWalker-v3")):
        p = os.path.join(d, f"norm_refs_{env}.json")
        if os.path.exists(p):
            q = json.load(open(p))
            print(f"refs {env}: R_random={q['R_random']:.1f} R_ref_last100={q['R_ref_last100']:.1f} "
                  f"R_ref_last20={q['R_ref_last20']:.1f}")
    for s in seeds:
        p = os.path.join(pen, "results", f"Pendulum-v1_online_s{s}_metrics.json")
        if os.path.exists(p):
            m = json.load(open(p))
            tm = m["timing"]
            print(f"online s{s}: complete={m['progress']['complete']} final={m['final_avg_reward']:.1f} "
                  f"best={m['best_reward']:.1f} first_target={m['convergence_step']} "
                  f"sustained={m['sustained_convergence_step']} "
                  f"online_total_s={tm['online_update_s'] + tm['online_env_s']:.0f} "
                  f"upd/s={tm['online_updates'] / max(tm['online_update_s'], 1e-9):.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--only", nargs="+", default=["dataset", "refs", "online"],
                    choices=["dataset", "refs", "online"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    pen, bpw = (os.path.join(root, d) for d in FOLDERS)
    for d in (pen, bpw):
        if not os.path.isdir(d):
            sys.exit(f"[abort] folder not found: {d}")
    print(f"root: {root} | python: {sys.executable}")
    check_code((pen, bpw), write=not a.check_only)
    if a.check_only:
        print("check-only: nothing written")
        return
    if "dataset" in a.only:
        phase_dataset(pen)
    if "refs" in a.only:
        phase_refs(pen, bpw)
    if "online" in a.only:
        if not os.path.exists(os.path.join(pen, DS)):
            sys.exit("[abort] run --only dataset first")
        phase_online(pen, a.seeds)
    summary(pen, bpw, a.seeds)
    print("STEP 2 OK (" + " ".join(a.only) + ")")


if __name__ == "__main__":
    main()
