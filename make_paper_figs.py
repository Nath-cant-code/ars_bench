#!/usr/bin/env python3
"""Paper figures at column width. Run from ars_bench/ (reads run metrics; writes paper_figs/)."""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ENVS = {"Pendulum-v1": ("ARS_DEMO2_PEN_v1", "R_ref_last20", "0.22"),
        "BipedalWalker-v3": ("ARS_DEMO2_BPW_v1", "R_ref_last100", "0.28")}
STYLE = {"online": ("Online SAC", "tab:gray", "-"), "static": ("Static 0.5", "tab:blue", "-"),
         "low": ("Static {r}", "tab:purple", "--"), "road": ("ROAD", "tab:red", "-"),
         "road_norm": ("ROAD-norm", "tab:orange", "-"), "td": ("TD", "tab:green", "-")}
plt.rcParams.update({"font.family": "serif", "font.size": 8, "legend.fontsize": 7})


def runs(env, m):
    if m == "low":
        pat = f"sweep_out/{env}_r*_s*/*_metrics.json"
    else:
        name = "online" if m == "online" else f"hybrid_{m}"
        pat = f"{ENVS[env][0]}/results/{env}_{name}_s[0-9]_metrics.json"
    return [json.load(open(p)) for p in sorted(glob.glob(pat))]


def curves(env, out):
    folder, ref, r = ENVS[env]
    q = json.load(open(f"{folder}/norm_refs_{env}.json")) if os.path.exists(f"{folder}/norm_refs_{env}.json") else None
    lo, hi = (q["R_random"], q[ref]) if q else ((-1253.6, -166.9) if env == "Pendulum-v1" else (-99.0, 281.2))
    fig, ax = plt.subplots(figsize=(3.03, 2.25))
    for m, (label, color, ls) in STYLE.items():
        J = runs(env, m)
        if not J:
            continue
        x = np.array(J[0]["history"]["x"]) / 1000
        y = 100 * (np.array([j["history"]["ret"] for j in J]) - lo) / (hi - lo)
        ax.plot(x, y.mean(0), color=color, ls=ls, lw=1, label=label.format(r=r))
    ax.set_xlabel("Online environment steps (thousands)")
    ax.set_ylabel("Normalised score")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, loc="lower right", frameon=True)
    fig.tight_layout(pad=0.3)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def ratios(out):
    fig, ax = plt.subplots(figsize=(3.03, 1.9))
    for m in ("road", "road_norm", "td"):
        label, color, _ = STYLE[m]
        for i, j in enumerate(runs("BipedalWalker-v3", m)):
            if m == "td":
                t = np.array(j["mixer"]["trace"])
                x, y = t[:, 0] / 1000, t[:, 1]
            else:
                t = np.array(j["mixer"]["log"])
                y = np.convolve(t[:, 2], np.ones(20) / 20, mode="valid")
                x = t[19:, 1] / 1000
            ax.plot(x, y, color=color, lw=0.8, alpha=0.9, label=label if i == 0 else None)
    ax.set_xlabel("Online environment steps (thousands)")
    ax.set_ylabel("Offline ratio")
    ax.grid(alpha=0.25)
    ax.legend(ncol=3, loc="upper left")
    ax.set_ylim(0.05, 0.55)
    fig.tight_layout(pad=0.3)
    fig.savefig(out, dpi=300)
    plt.close(fig)


os.makedirs("paper_figs", exist_ok=True)
curves("BipedalWalker-v3", "paper_figs/fig_bpw.png")
curves("Pendulum-v1", "paper_figs/fig_pen.png")
ratios("paper_figs/fig_ratio.png")
print("wrote paper_figs/")
