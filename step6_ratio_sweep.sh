#!/usr/bin/env bash
# Static offline-ratio sweep matched to TD's mean: Pendulum 0.22 (5 seeds), BipedalWalker 0.28 (2 seeds).
# Uses the td mixer with min = max = ratio; no source file is modified.
set -euo pipefail
cd "$(dirname "$0")"
PY=".venv/bin/python"; [ -x "$PY" ] || PY=python3
caffeinate -h >/dev/null 2>&1 || true
KEEP=""; command -v caffeinate >/dev/null && KEEP="caffeinate -i"
$KEEP "$PY" - <<'PYEOF'
import ast, glob, json, os, re, subprocess, sys, zipfile
from pathlib import Path

ROOT = Path.cwd()
DRY = os.environ.get("DRY") == "1"
PLAN = [("Pendulum-v1", "ARS_DEMO2_PEN_v1", 0.22, range(5)),
        ("BipedalWalker-v3", "ARS_DEMO2_BPW_v1", 0.28, range(2))]

def die(msg): sys.exit("STOP: " + msg)

def walk(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            if k != "args":
                yield path + "/" + str(k), str(k), v
                yield from walk(v, path + "/" + str(k))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from walk(v, f"{path}/{i}")

def nums(v):
    v = v if isinstance(v, list) else [v]
    return [x for x in v if isinstance(x, (int, float)) and not isinstance(x, bool)]

def get_args(d):
    if isinstance(d.get("args"), dict): return d["args"]
    for _, _, v in walk(d):
        if isinstance(v, dict) and isinstance(v.get("args"), dict): return v["args"]
    return {}

def parser_flags(train):
    flags = {}
    for n in ast.walk(ast.parse(train.read_text())):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument":
            names = [a.value for a in n.args if isinstance(a, ast.Constant)]
            if not names or not names[0].startswith("-"): continue
            kw = {k.arg: k.value.value for k in n.keywords if isinstance(k.value, ast.Constant)}
            long = next((x for x in names if x.startswith("--")), names[0])
            flags[kw.get("dest") or long.lstrip("-").replace("-", "_")] = (long, kw.get("action"))
    return flags

def bound_flag(flags, which):
    forced = os.environ.get(which.upper() + "_FLAG")
    if forced: return next((d for d, (f, _) in flags.items() if f == forced), None)
    hits = [d for d in flags if which in d.lower().split("_")
            and set(d.lower().split("_")) & {"td", "mix", "ratio", "off", "offline", "m", "mixer"}]
    return hits[0] if len(hits) == 1 else None

def static_run(env, seed):
    best = None
    for f in ROOT.rglob("*_metrics.json"):
        if "sweep_out" in f.parts or ".venv" in f.parts: continue
        try: a = get_args(json.loads(f.read_text()))
        except Exception: continue
        if a.get("mix") != "static" or str(a.get("seed")) != str(seed): continue
        if a.get("mode") in ("online", "pretrain", "offline"): continue
        if not (a.get("env") == env or a.get("env_name") == env or f.name.startswith(env)): continue
        size = max([v for k, v in a.items() if "step" in k and isinstance(v, int)] or [0])
        key = (size, f.stat().st_mtime)
        if best is None or key > best[0]: best = (key, f, a)
    if not best: die(f"no static hybrid metrics found for {env} seed {seed}")
    return best[1], best[2]

def post_pretrain(d):
    for p, k, v in walk(d):
        if "post" in p.lower() and "pretrain" in p.lower() and nums(v): return nums(v)[0]

def check(out, ratio, ref):
    files = list(out.rglob("*_metrics.json"))
    if len(files) != 1: die(f"expected one metrics file in {out}, found {len(files)}")
    d = json.loads(files[0].read_text())
    found = {p: nums(v) for p, k, v in walk(d) if "ratio" in k.lower() and nums(v)}
    means = {p: sum(x) / len(x) for p, x in found.items()}
    if not any(abs(m - ratio) < 0.005 for m in means.values()):
        die(f"ratio {ratio} not confirmed in {files[0]}; ratio fields: {means}")
    a, b = post_pretrain(d), post_pretrain(json.loads(ref.read_text()))
    if a is not None and b is not None and abs(a - b) > 1.0:
        die(f"post-pretrain score {a:.1f} differs from static run {b:.1f}: pretrained weights not loaded the same way")
    print(f"  OK ratio={ratio}; post-pretrain {a} vs static {b}")

for env, folder, ratio, seeds in PLAN:
    code = ROOT / folder
    flags = parser_flags(code / "train.py")
    lo, hi = bound_flag(flags, "min"), bound_flag(flags, "max")
    if not lo or not hi:
        die("cannot identify TD min/max flags. train.py flags: " + " ".join(f for f, _ in flags.values()))
    missing = {"mix", "outdir", "seed"} - set(flags)
    if missing: die(f"could not read these options from {folder}/train.py: {sorted(missing)}")
    for seed in seeds:
        ref, args = static_run(env, seed)
        out = ROOT / "sweep_out" / f"{env}_r{int(ratio*100):03d}_s{seed}"
        args = dict(args, mix="td", outdir=str(out), **{lo: ratio, hi: ratio})
        for k in ("overwrite", "resume", "smoke"): 
            if k in args: args[k] = False
        cmd = [sys.executable, "train.py"]
        for dest, val in args.items():
            if dest not in flags or val is None: continue
            flag, action = flags[dest]
            if action == "store_true": cmd += [flag] if val else []
            elif action == "store_false": cmd += [] if val else [flag]
            elif isinstance(val, list): cmd += [flag, *map(str, val)]
            else: cmd += [flag, str(val)]
        print(f"\n== {env} seed {seed} ratio {ratio}\n" + " ".join(cmd), flush=True)
        if DRY: continue
        if not (out / ".done").exists():
            if out.exists() and any(out.iterdir()):
                die(f"{out} holds an unfinished run; send me the terminal output before deleting anything")
            subprocess.run(cmd, cwd=code, check=True)
        check(out, ratio, ref)
        (out / ".done").touch()

if not DRY:
    keep = [p for p in ROOT.rglob("*") if p.is_file() and ".venv" not in p.parts and ".git" not in p.parts and (
        p.name.endswith("_metrics.json") or p.name in ("train.py", "mixers.py", "analyze.py", "results_runs.csv")
        or ("analysis_out" in p.parts and p.suffix in (".png", ".pdf", ".md")))]
    with zipfile.ZipFile(ROOT / "step6_upload.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in keep: z.write(p, p.relative_to(ROOT))
    print(f"\nDONE: upload step6_upload.zip ({len(keep)} files)")
PYEOF
