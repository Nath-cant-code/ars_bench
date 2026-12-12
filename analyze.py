#!/usr/bin/env python3
"""Analysis of the Task 3 experiments (RQ1 training time, RQ2 reward / convergence).

Reads  <root>/ARS_DEMO2_PEN_v1/results and <root>/ARS_DEMO2_BPW_v1/results (+ norm_refs_*.json).
Writes <root>/analysis_out/: analysis_report.md (all tables and verdicts), results_runs.csv,
fig_*.png.  Usage:  python analyze.py [--root PATH] [--out DIR]

Definitions (fixed in advance):
  normalised score = 100 * (R - R_random) / (R_ref - R_random); R_ref = collector last-20 mean for
    Pendulum, last-100 mean for BipedalWalker (norm_refs_<env>.json)
  final reward = mean of the last 3 evaluations (10 fixed-seed episodes each)
  average reward = mean normalised evaluation score over the online phase (x > 0)
  convergence = first evaluation step from which the trailing 3-eval mean stays >= 90% of the
    mean static-50/50 final normalised score of that environment
  RQ1 time = online-phase wall-clock (update + sampling/mixing incl. mixer logic, + env stepping;
    evaluation / checkpoint I/O / pauses excluded). Resumed runs are excluded from timing.
  RQ1 hypothesis: TD takes >= 20% less time than ROAD (paired by seed; 95% t-interval).
  RQ2 equivalence: paired difference of final normalised score; 90% t-interval inside +-5 points.
Pure numpy + matplotlib (no scipy): t quantiles are tabulated for df <= 10 (normal beyond).
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MARGIN = 5.0
HYP = 20.0
ENVS = {
    "Pendulum-v1": dict(folder="ARS_DEMO2_PEN_v1", ref="R_ref_last20", steps=20000,
                        methods=["online", "static", "road", "road_norm", "td", "td_inv", "td_nosmooth"]),
    "BipedalWalker-v3": dict(folder="ARS_DEMO2_BPW_v1", ref="R_ref_last100", steps=150000,
                             methods=["online", "static", "road", "road_norm", "td"]),
}
LABEL = {"online": "Online SAC", "static": "Static 50/50", "road": "ROAD (faithful)",
         "road_norm": "ROAD-norm (sensitivity)", "td": "TD (proposed)", "td_inv": "TD-inverted",
         "td_nosmooth": "TD-no-smoothing"}
COLOR = {"online": "tab:gray", "static": "tab:blue", "road": "tab:red", "road_norm": "tab:orange",
         "td": "tab:green", "td_inv": "tab:olive", "td_nosmooth": "tab:purple"}
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
T95 = {1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895, 8: 1.860, 9: 1.833, 10: 1.812}


def tag(env, m, s):
    return f"{env}_online_s{s}" if m == "online" else f"{env}_hybrid_{m}_s{s}"


def mean_ci(v, level):
    v = np.asarray(v, float)
    n = len(v)
    if n == 0:
        return None, None, None
    if n == 1:
        return float(v[0]), None, None
    t = (T975 if level == 0.95 else T95).get(n - 1, 1.96 if level == 0.95 else 1.645)
    h = t * v.std(ddof=1) / math.sqrt(n)
    return float(v.mean()), float(v.mean() - h), float(v.mean() + h)


def fmt(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def fci(m, lo, hi, d=1):
    return f"{fmt(m, d)} [{fmt(lo, d)}, {fmt(hi, d)}]" if lo is not None else f"{fmt(m, d)} [n/a]"


def msd(v, d=1):
    v = np.asarray(v, float)
    if len(v) == 0:
        return "n/a"
    return f"{v.mean():.{d}f} +- {(v.std(ddof=1) if len(v) > 1 else 0.0):.{d}f}"


def sustained(xs, ys, thr, window=3):
    if len(ys) < window:
        return None
    ma = np.convolve(np.asarray(ys, float), np.ones(window) / window, mode="valid")
    bad = np.flatnonzero(ma < thr)
    start = 0 if bad.size == 0 else int(bad[-1]) + 1
    return None if start >= ma.size else int(xs[start + window - 1])


def load_env(root, env, cfg, notes):
    d = os.path.join(root, cfg["folder"])
    rp = os.path.join(d, f"norm_refs_{env}.json")
    if not os.path.exists(rp):
        notes.append(f"{env}: norm_refs missing -> skipped")
        return None
    q = json.load(open(rp))
    Rr, Rf = q["R_random"], q[cfg["ref"]]
    nrm = lambda x: 100.0 * (np.asarray(x, float) - Rr) / (Rf - Rr)
    runs = {}
    for m in cfg["methods"]:
        for p in sorted(glob.glob(os.path.join(d, "results", tag(env, m, "*") + "_metrics.json"))):
            s = int(re.search(r"_s(\d+)_metrics", p).group(1))
            j = json.load(open(p))
            if not j["progress"]["complete"]:
                notes.append(f"{env} {m} s{s}: INCOMPLETE run ignored")
                continue
            x, ret = np.array(j["history"]["x"]), nrm(j["history"]["ret"])
            tm = j["timing"]
            runs[(m, s)] = dict(
                env=env, method=m, seed=s, x=x, ret=ret, final=float(nrm(j["final_avg_reward"])),
                best=float(nrm(j["best_reward"])), avg=float(ret[x > 0].mean()),
                pre=float(ret[0]) if m != "online" else None,
                total=tm["online_update_s"] + tm["online_env_s"], upd=tm["online_update_s"],
                mixer=tm.get("mixer_s", 0.0), resumed=len(j["sessions"]) > 1, mixrep=j.get("mixer"),
                sessions=j["sessions"], raw_final=j["final_avg_reward"])
    thr_runs = [r["final"] for (m, s), r in runs.items() if m == "static"]
    thr = 0.9 * float(np.mean(thr_runs)) if thr_runs else None
    for r in runs.values():
        r["conv"] = sustained(r["x"], r["ret"], thr) if thr is not None else None
    return dict(runs=runs, Rr=Rr, Rf=Rf, thr=thr, cfg=cfg)


def seeds_of(E, m):
    return sorted(s for (mm, s) in E["runs"] if mm == m)


def paired(E, a, b, key, pct=False, skip_resumed=False):
    """per-seed values of key(a) - key(b) (or % of b)."""
    out = []
    for s in sorted(set(seeds_of(E, a)) & set(seeds_of(E, b))):
        ra, rb = E["runs"][(a, s)], E["runs"][(b, s)]
        if skip_resumed and (ra["resumed"] or rb["resumed"]):
            continue
        d = ra[key] - rb[key]
        out.append(100.0 * d / rb[key] if pct else d)
    return out


def verdict_rq1(lo, hi):
    if lo is None:
        return "INCONCLUSIVE (n < 2)"
    if lo >= HYP:
        return f"SUPPORTED (95% CI lower bound >= {HYP:.0f}%)"
    if hi < HYP:
        kind = ("TD slower than ROAD" if hi < 0 else "no detectable difference (CI includes 0)"
                if lo <= 0 else "TD faster but by less than 20%")
        return f"NOT SUPPORTED: CI upper bound < {HYP:.0f}% -> {kind}"
    return f"INCONCLUSIVE (CI spans {HYP:.0f}%)"


def verdict_rq2(lo, hi):
    if lo is None:
        return "inconclusive (n < 2)"
    if lo > -MARGIN and hi < MARGIN:
        return f"EQUIVALENT (90% CI inside +-{MARGIN:.0f})"
    if lo > MARGIN or hi < -MARGIN:
        return f"DIFFERENT (90% CI beyond +-{MARGIN:.0f})"
    return f"inconclusive (90% CI wider than +-{MARGIN:.0f})"


# ------------------------------------------------------------------------------ figures
def fig_curves(E, env, out):
    plt.figure(figsize=(7.5, 4.2))
    for m in E["cfg"]["methods"]:
        rs = [E["runs"][(m, s)] for s in seeds_of(E, m)]
        if not rs:
            continue
        x = rs[0]["x"]
        Y = np.array([r["ret"] for r in rs if len(r["ret"]) == len(x)])
        plt.plot(x, Y.mean(0), color=COLOR[m], label=f"{LABEL[m]} (n={len(Y)})", lw=1.6)
        if len(Y) > 1:
            plt.fill_between(x, Y.min(0), Y.max(0), color=COLOR[m], alpha=0.12)
    if E["thr"] is not None:
        plt.axhline(E["thr"], color="k", ls=":", lw=1, label="90% of static final")
    plt.xlabel("Online env steps"); plt.ylabel("Normalised score")
    plt.title(f"{env}: evaluation score (mean, band = min-max over seeds)")
    plt.legend(fontsize=7); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(out, f"fig_curves_{env}.png"), dpi=150); plt.close()


def fig_time(E, env, out):
    ms = [m for m in E["cfg"]["methods"] if m != "online" and seeds_of(E, m)]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for k, (key, ttl) in enumerate((("total", "Online-phase time (s)"), ("mixer", "Mixer logic time (s)"))):
        for i, m in enumerate(ms):
            v = [E["runs"][(m, s)][key] for s in seeds_of(E, m) if not E["runs"][(m, s)]["resumed"]]
            if v:
                ax[k].bar(i, np.mean(v), color=COLOR[m], alpha=0.6)
                ax[k].scatter([i] * len(v), v, color="k", s=12, zorder=3)
        ax[k].set_xticks(range(len(ms))); ax[k].set_xticklabels([LABEL[m].split(" (")[0] for m in ms], rotation=30, ha="right", fontsize=7)
        ax[k].set_title(f"{env}: {ttl}", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(out, f"fig_time_{env}.png"), dpi=150); plt.close()


def fig_mixers(E, env, out):
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for m in ("td", "td_inv", "td_nosmooth"):
        tr = [np.array(E["runs"][(m, s)]["mixrep"]["trace"]) for s in seeds_of(E, m)
              if E["runs"][(m, s)]["mixrep"] and E["runs"][(m, s)]["mixrep"].get("trace")]
        if tr:
            L = min(len(t) for t in tr)
            ax[0].plot(tr[0][:L, 0], np.mean([t[:L, 1] for t in tr], 0), color=COLOR[m], label=LABEL[m], lw=1.2)
    ax[0].axhline(0.5, color=COLOR["static"], ls=":", label="Static 50/50")
    ax[0].set_title(f"{env}: offline ratio of TD variants (mean over seeds)", fontsize=9)
    ax[0].set_xlabel("Online env steps"); ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3)
    for m in ("road", "road_norm"):
        for s in seeds_of(E, m):
            mr = E["runs"][(m, s)]["mixrep"]
            if mr and mr.get("log"):
                r = np.array([l[2] for l in mr["log"]])
                w = min(20, len(r))
                ax[1].plot(np.convolve(r, np.ones(w) / w, mode="valid"), color=COLOR[m], alpha=0.7, lw=1,
                           label=LABEL[m] if s == seeds_of(E, m)[0] else None)
    ax[1].axhline(0.3, color="k", ls=":", lw=1, label="uniform arm choice (0.3)")
    ax[1].set_title("ROAD: chosen offline ratio (rolling mean, 20 periods)", fontsize=9)
    ax[1].set_xlabel("Bandit period"); ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(out, f"fig_mixers_{env}.png"), dpi=150); plt.close()


# ------------------------------------------------------------------------------ report
def road_diag(E, m, L):
    for s in seeds_of(E, m):
        mr = E["runs"][(m, s)]["mixrep"]
        if not mr or not mr.get("log"):
            continue
        arms = mr["arms"]
        a = [l[2] for l in mr["log"]]
        R = np.array([l[3] for l in mr["log"]])
        rest = a[len(arms):]
        modal = (max(rest.count(x) for x in set(rest)) / len(rest)) if rest else 0.0
        means = {x: float(np.mean([l[3] for l in mr["log"] if l[2] == x])) for x in arms if x in a}
        gap = max(means.values()) - min(means.values())
        se = R.std() / math.sqrt(max(1, min(a.count(x) for x in means)))
        flag = ("NO EXPLORATION" if modal > 0.9 else
                "arms not separated by R_q (gap < 2 SE)" if gap < 2 * se else "arms separated by R_q")
        L.append(f"- {LABEL[m]} s{s}: periods={len(a)}, counts={ {x: a.count(x) for x in arms} }, modal share after warm-up={modal:.2f}, "
                 f"mean R_q/arm={ {x: round(v, 3) for x, v in means.items()} }, gap={gap:.3f}, 2SE={2 * se:.3f} -> {flag}")


def report(Es, out):
    L, notes = [], Es.pop("_notes")
    L.append(f"# Analysis report (auto-generated {time.strftime('%Y-%m-%d %H:%M')})\n")
    for env, E in Es.items():
        runs, cfg = E["runs"], E["cfg"]
        L.append(f"\n# {env}\n")
        L.append(f"R_random={E['Rr']:.1f}, R_ref={E['Rf']:.1f} ({cfg['ref']}); convergence threshold = 90% of mean static final = {fmt(E['thr'])} normalised points")
        counts = {m: len(seeds_of(E, m)) for m in cfg["methods"]}
        L.append(f"runs found (complete): {counts}")
        res = sorted(f"{m} s{s}" for (m, s), r in runs.items() if r["resumed"])
        if res:
            L.append(f"WARNING resumed runs (excluded from timing): {res}")
        pre = [r["pre"] for r in runs.values() if r["pre"] is not None]
        if pre and np.mean(pre) >= 90:
            L.append(f"WARNING ceiling: mean post-pretrain score {np.mean(pre):.1f} >= 90 normalised points -> convergence speed and RQ2 are largely uninformative here")
        nmin = min([c for c in counts.values() if c] or [0])
        if nmin < 3:
            L.append(f"WARNING only {nmin} seed(s) for some methods: no significance claim is supportable; intervals are very wide")
        hosts = sorted({(r["sessions"][-1]["host"], r["sessions"][-1].get("cpu", r["sessions"][-1]["machine"]), r["sessions"][-1]["device"],
                         r["sessions"][-1]["threads"], r["sessions"][-1]["python"], r["sessions"][-1]["torch"]) for r in runs.values()})
        L.append(f"machines/versions (host, cpu, device, threads, python, torch): {hosts}")

        L.append("\n## RQ1 - training time (hybrid methods, non-resumed runs)\n")
        L.append("| method | n | online total s | update s | mixer s | mixer % of total | post-pretrain norm |")
        L.append("|---|---|---|---|---|---|---|")
        for m in cfg["methods"]:
            rs = [r for (mm, s), r in runs.items() if mm == m and not r["resumed"]]
            if not rs:
                continue
            L.append(f"| {LABEL[m]} | {len(rs)} | {msd([r['total'] for r in rs], 0)} | {msd([r['upd'] for r in rs], 0)} | "
                     f"{msd([r['mixer'] for r in rs], 2)} | {np.mean([100 * r['mixer'] / r['total'] for r in rs]):.2f} | "
                     f"{fmt(np.mean([r['pre'] for r in rs]) if rs[0]['pre'] is not None else None)} |")
        L.append("\nOverhead vs static 50/50, paired by seed, % of static time (mean [95% CI]):\n")
        L.append("| method | n | total time | update time |")
        L.append("|---|---|---|---|")
        for m in [x for x in cfg["methods"] if x not in ("online", "static")]:
            a = paired(E, m, "static", "total", True, True)
            b = paired(E, m, "static", "upd", True, True)
            if a:
                L.append(f"| {LABEL[m]} | {len(a)} | {fci(*mean_ci(a, .95), d=2)} | {fci(*mean_ci(b, .95), d=2)} |")
        L.append("\nTD vs ROAD, time reduction = (ROAD - TD)/ROAD in %, paired by seed (hypothesis: >= 20%):\n")
        for rb in ("road", "road_norm"):
            for key, nm in (("total", "online total"), ("upd", "update only"), ("mixer", "mixer logic only")):
                v = paired(E, rb, "td", key, False, True)
                base = [E["runs"][(rb, s)][key] for s in sorted(set(seeds_of(E, rb)) & set(seeds_of(E, "td")))
                        if not E["runs"][(rb, s)]["resumed"] and not E["runs"][("td", s)]["resumed"]]
                if v and all(b > 0 for b in base):
                    red = [100 * x / b for x, b in zip(v, base)]
                    mu, lo, hi = mean_ci(red, .95)
                    L.append(f"- vs {LABEL[rb]}, {nm}: {fci(mu, lo, hi, 2)}% (n={len(red)}) -> {verdict_rq1(lo, hi) if key == 'total' else '(descriptive)'}")

        L.append("\n## RQ2 - reward and convergence\n")
        L.append("| method | n | final norm | average norm | best norm | converged (n reached) | median conv. step |")
        L.append("|---|---|---|---|---|---|---|")
        for m in cfg["methods"]:
            rs = [r for (mm, s), r in runs.items() if mm == m]
            if not rs:
                continue
            cs = [r["conv"] for r in rs if r["conv"] is not None]
            L.append(f"| {LABEL[m]} | {len(rs)} | {msd([r['final'] for r in rs])} | {msd([r['avg'] for r in rs])} | "
                     f"{msd([r['best'] for r in rs])} | {len(cs)}/{len(rs)} | {fmt(float(np.median(cs)) if cs else None, 0)} |")
        L.append(f"\nEquivalence of final normalised score, paired differences (A - B), 90% CI vs +-{MARGIN:.0f}:\n")
        L.append("| A vs B | n | final: mean diff [90% CI] | verdict | average reward: mean diff [90% CI] |")
        L.append("|---|---|---|---|---|")
        pairs = [("td", "static"), ("td", "road"), ("td", "road_norm"), ("road", "static"), ("road_norm", "static"),
                 ("td_inv", "td"), ("td_nosmooth", "td"), ("static", "online"), ("td", "online")]
        for a, b in pairs:
            d = paired(E, a, b, "final")
            if d:
                da = paired(E, a, b, "avg")
                mu, lo, hi = mean_ci(d, .90)
                L.append(f"| {LABEL[a]} vs {LABEL[b]} | {len(d)} | {fci(mu, lo, hi)} | {verdict_rq2(lo, hi)} | {fci(*mean_ci(da, .90))} |")
        L.append("\n(Equivalence is only supportable where the CI is narrower than the margin; with 2 seeds it never is. "
                 "No formal margin was set in advance for convergence speed: it is descriptive.)")
        L.append("\nPer-run rows: results_runs.csv\n\n## Mixer diagnostics\n")
        for m in ("td", "td_inv", "td_nosmooth"):
            mr = [r["mixrep"]["mean_ratio"] for r in runs.values() if r["method"] == m and r["mixrep"]]
            if mr:
                L.append(f"- {LABEL[m]}: mean offline ratio {msd(mr, 3)}")
        for m in ("road", "road_norm"):
            road_diag(E, m, L)
    if notes:
        L.append("\n# Notes\n" + "\n".join(f"- {n}" for n in notes))
    open(os.path.join(out, "analysis_report.md"), "w").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    out = a.out or os.path.join(root, "analysis_out")
    os.makedirs(out, exist_ok=True)
    notes, Es = [], {}
    for env, cfg in ENVS.items():
        E = load_env(root, env, cfg, notes)
        if E and E["runs"]:
            Es[env] = E
    if not Es:
        raise SystemExit("[abort] no completed runs found")
    with open(os.path.join(out, "results_runs.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["env", "method", "seed", "final_norm", "avg_norm", "best_norm", "post_pretrain_norm",
                    "conv_step", "online_total_s", "update_s", "mixer_s", "resumed"])
        for E in Es.values():
            for (m, s), r in sorted(E["runs"].items()):
                w.writerow([r["env"], m, s, f"{r['final']:.3f}", f"{r['avg']:.3f}", f"{r['best']:.3f}",
                            "" if r["pre"] is None else f"{r['pre']:.3f}", r["conv"] if r["conv"] is not None else "",
                            f"{r['total']:.1f}", f"{r['upd']:.1f}", f"{r['mixer']:.3f}", int(r["resumed"])])
    for env, E in Es.items():
        fig_curves(E, env, out); fig_time(E, env, out); fig_mixers(E, env, out)
    Es["_notes"] = notes
    report(Es, out)
    print(f"wrote {out}/analysis_report.md, results_runs.csv and fig_*.png")
    print("Paste back: analysis_report.md")


if __name__ == "__main__":
    main()
