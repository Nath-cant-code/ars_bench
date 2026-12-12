#!/usr/bin/env python3
"""STEP 4 - BipedalWalker-v3 on the Mac: online baseline + hybrid static / ROAD / TD (150k steps).

Run from ars_bench/ with the venv python:
  python step4_bpw_runs.py --smoke          # 4 tiny runs, validates the whole pipeline (~3 min)
  python step4_bpw_runs.py                  # seed 0 block, then seed 1 block (~2.5-3.5 h, serial)
Options: --seeds 0 1 | --only-summary | --check-only

No code is changed. Needs (from earlier steps / Colab): step-3 code in both folders,
ARS_DEMO2_BPW_v1/offline_dataset_BipedalWalker-v3.pkl, norm_refs_BipedalWalker-v3.json and
pretrained/BipedalWalker-v3_pretrain_s<seed>.pt. Outputs go to ARS_DEMO2_BPW_v1/results/.
Seeds run as blocks (method order rotates with the block) so slow drift is spread over methods;
one process at a time, CPU, 4 threads. Finished runs are skipped; an interrupted run resumes and is
marked '(resumed)' (exclude it from timing comparisons or rerun it).
"""
import argparse
import json
import os
import shutil
import statistics as st
import subprocess
import sys
import time

BPW = "ARS_DEMO2_BPW_v1"
ENV = "BipedalWalker-v3"
METHODS = ["online", "static", "road", "td"]
HOW = ["--device", "cpu", "--threads", "4"]
SMOKE = dict(hyb=["--online_steps", "2500", "--hybrid_update_after", "1000", "--eval_every", "1000",
                  "--ckpt_every", "1000", "--eval_episodes", "2"],
             onl=["--online_steps", "2500", "--start_steps", "500", "--update_after", "1000",
                  "--eval_every", "1000", "--ckpt_every", "1000", "--eval_episodes", "2"])


def tag(m, s):
    return f"{ENV}_online_s{s}" if m == "online" else f"{ENV}_hybrid_{m}_s{s}"


def complete(path):
    return os.path.exists(path) and json.load(open(path))["progress"]["complete"]


def refs(d):
    p = os.path.join(d, f"norm_refs_{ENV}.json")
    if not os.path.exists(p):
        sys.exit(f"[abort] {p} missing (step 2)")
    q = json.load(open(p))
    return q["R_random"], q["R_ref_last100"]


def gate(d, seeds):
    print("== pre-flight ==")
    for f in ("mixers.py", "train.py", f"offline_dataset_{ENV}.pkl"):
        if not os.path.exists(os.path.join(d, f)):
            sys.exit(f"[abort] {f} missing in {BPW}")
    if "mix" not in open(os.path.join(d, "train.py")).read():
        sys.exit("[abort] step-3 train.py not applied")
    Rr, Rf = refs(d)
    for s in seeds:
        pt = os.path.join(d, "pretrained", f"{ENV}_pretrain_s{s}.pt")
        if not os.path.exists(pt):
            sys.exit(f"[abort] {pt} missing: drag the Colab output into {BPW}/pretrained/ (Merge)")
        mp = os.path.join(d, "pretrained", f"{ENV}_pretrain_s{s}_metrics.json")
        if os.path.exists(mp):
            r0 = json.load(open(mp))["history"]["ret"][0]
            print(f"  seed {s}: post-pretrain eval {r0:.1f} = {100 * (r0 - Rr) / (Rf - Rr):.1f} normalised")
        else:
            print(f"  seed {s}: pretrained file present (metrics json not copied)")
    print(f"  R_random={Rr:.1f} R_ref(last100)={Rf:.1f}")


def run_one(d, m, s, outdir, extra):
    base = [sys.executable, "train.py", "--env", ENV, "--seed", str(s), "--outdir", outdir, "--resume"] + HOW
    if m == "online":
        cmd = base + ["--mode", "online"] + extra["onl"]
    else:
        cmd = base + ["--mode", "hybrid", "--mix", m, "--pretrained",
                      f"pretrained/{ENV}_pretrain_s{s}.pt"] + extra["hyb"]
    t = time.time()
    with open(os.path.join(d, "step4.log"), "a") as lf:
        lf.write(f"\n$ {' '.join(cmd)}\n")
        r = subprocess.run(cmd, cwd=d, stdout=lf, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PYTHONUNBUFFERED="1"))
    if r.returncode != 0:
        sys.exit(f"[abort] {m} seed {s} exit {r.returncode}; see {BPW}/step4.log")
    mj = json.load(open(os.path.join(d, outdir, tag(m, s) + "_metrics.json")))
    tm = mj["timing"]
    print(f"    {m:<7} seed {s}: final {mj['final_avg_reward']:.1f} best {mj['best_reward']:.1f} | "
          f"online_total {tm['online_update_s'] + tm['online_env_s']:.0f}s ({(time.time() - t) / 60:.1f} min wall)"
          + (" (resumed)" if len(mj["sessions"]) > 1 else ""), flush=True)


def runs(d, seeds, outdir, extra):
    for bi, s in enumerate(seeds):
        k = bi % len(METHODS)
        order = METHODS[k:] + METHODS[:k]
        print(f"  block seed {s}: order {order}", flush=True)
        for m in order:
            if complete(os.path.join(d, outdir, tag(m, s) + "_metrics.json")):
                print(f"    {m}: complete; skipping")
            else:
                run_one(d, m, s, outdir, extra)


def summary(d, seeds):
    Rr, Rf = refs(d)
    nrm = lambda x: 100.0 * (x - Rr) / (Rf - Rr)
    print("== PASTE BACK ==")
    print(f"R_random={Rr:.1f} R_ref(last100)={Rf:.1f}; normalised = 100*(R-R_random)/(R_ref-R_random)")
    print(f"{'method':<8}{'seed':>5} {'post-pre':>9} {'final':>7} {'best':>7} {'norm fin':>9} {'first>=200':>11} "
          f"{'sustained':>10} {'online_total_s':>15} {'mixer_s':>8} {'ratio':>6}")
    for m in METHODS:
        for s in seeds:
            p = os.path.join(d, "results", tag(m, s) + "_metrics.json")
            if not complete(p):
                continue
            j = json.load(open(p))
            tm = j["timing"]
            pre = j["history"]["ret"][0] if m != "online" else float("nan")
            mr = j["mixer"].get("mean_ratio") if j.get("mixer") else None
            print(f"{m:<8}{s:>5} {pre:>9.1f} {j['final_avg_reward']:>7.1f} {j['best_reward']:>7.1f} "
                  f"{nrm(j['final_avg_reward']):>9.1f} {str(j['convergence_step']):>11} "
                  f"{str(j['sustained_convergence_step']):>10} "
                  f"{tm['online_update_s'] + tm['online_env_s']:>15.0f} {tm.get('mixer_s', 0.0):>8.1f} "
                  f"{(f'{mr:.3f}' if mr is not None else '-'):>6}"
                  + (" resumed" if len(j["sessions"]) > 1 else ""))
    for s in seeds:
        p = os.path.join(d, "results", tag("road", s) + "_metrics.json")
        if not complete(p):
            continue
        m = json.load(open(p))["mixer"]
        arms = [r[2] for r in m["log"]]
        k0 = len(m["arms"])
        rest = arms[k0:]
        top = max(set(rest), key=rest.count) if rest else None
        frac = rest.count(top) / len(rest) if rest else 0
        rq = [r[3] for r in m["log"]]
        per = {a: (st.mean([r[3] for r in m["log"] if r[2] == a]) if a in arms else None) for a in m["arms"]}
        print(f"road s{s}: periods={len(arms)} counts={ {a: arms.count(a) for a in m['arms']} } modal share={frac:.2f} "
              f"R_q [{min(rq):.2f},{max(rq):.2f}] mean R_q/arm={ {a: (round(v, 2) if v is not None else None) for a, v in per.items()} }"
              + ("  <-- NO EXPLORATION" if frac > 0.9 else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only-summary", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    d = os.path.join(os.path.abspath(a.root), BPW)
    if not os.path.isdir(d):
        sys.exit(f"[abort] {d} not found")
    print(f"python: {sys.executable}")
    if a.only_summary:
        summary(d, a.seeds)
        return
    gate(d, [a.seeds[0]] if a.smoke else a.seeds)
    if a.check_only:
        return
    if a.smoke:
        out = "results_smoke"
        shutil.rmtree(os.path.join(d, out), ignore_errors=True)
        print("== smoke: seed 0, 4 methods, 2500 steps ==")
        runs(d, a.seeds[:1], out, SMOKE)
        shutil.rmtree(os.path.join(d, out), ignore_errors=True)
        print("SMOKE OK (results_smoke removed). Now run without --smoke.")
        return
    print(f"== full: {METHODS} x seeds {a.seeds}, 150k steps each, serial ==")
    runs(d, a.seeds, "results", {"hyb": [], "onl": []})
    summary(d, a.seeds)
    print("STEP 4 OK")


if __name__ == "__main__":
    main()
