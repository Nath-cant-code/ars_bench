#!/usr/bin/env bash
# b34: Step 0 benchmark. Run from the project folder. Creates bench.py; edits no existing file.
set -euo pipefail
apt-get -qq install -y swig > /dev/null
pip install -q swig
pip install -q -r requirements.txt
cat > bench.py << 'PYEOF'
"""Step 0 benchmark: updates/s, env steps/s, BipedalWalker dataset report. Read-only: modifies nothing."""
import json, os, pickle, time
import numpy as np
import torch
import gymnasium as gym

from sac_agent import SACAgent
from utils import ENV_PRESETS, return_report


class BatchedCQL(SACAgent):
    """Timing prototype of the fix: one critic call, all action samples evaluated at s."""
    def _cql_penalty(self, s, s2, q1_data, q2_data, n=10):
        B = s.shape[0]
        rep = lambda x: x.repeat_interleave(n, dim=0)
        s_r = rep(s)
        rand_a = torch.rand(B * n, self.act_dim, device=self.device) * 2 - 1
        with torch.no_grad():
            pa, plogp = self.actor(s_r)
            na, nlogp = self.actor(rep(s2))
        q1, q2 = self.critic(s_r.repeat(3, 1), torch.cat([rand_a, pa, na]))
        corr = torch.stack([torch.full_like(plogp, self.act_dim * np.log(0.5)), plogp, nlogp])
        pen = lambda q, qd: (torch.logsumexp((q.view(3, B, n) - corr.view(3, B, n))
                             .permute(1, 0, 2).reshape(B, -1), dim=1) - qd).mean()
        return pen(q1, q1_data) + pen(q2, q2_data)


def batch(o, a, dev, B=256):
    return (torch.randn(B, o, device=dev), torch.rand(B, a, device=dev) * 2 - 1,
            torch.randn(B, device=dev), torch.randn(B, o, device=dev), torch.zeros(B, device=dev))


def ups(cls, o, a, dev, cql, seconds=5.0):
    agent, b = cls(o, a, torch.device(dev)), batch(o, a, dev)
    for _ in range(10):
        agent.update(b, cql_alpha=cql)
    sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
    sync(); n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        agent.update(b, cql_alpha=cql); n += 1
    sync()
    return round(n / (time.perf_counter() - t0), 1)


def env_sps(name, dev, n=3000):
    cfg = ENV_PRESETS[name]
    agent = SACAgent(cfg["obs_dim"], cfg["act_dim"], torch.device(dev))
    env = gym.make(name); o, _ = env.reset(seed=0); t0 = time.perf_counter()
    for _ in range(n):
        o, _, term, trunc, _ = env.step(agent.act(o) * cfg["act_limit"])
        if term or trunc:
            o, _ = env.reset()
    return round(n / (time.perf_counter() - t0))


out = {}
for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
    print("device:", dev, torch.cuda.get_device_name(0) if dev == "cuda" else f"{torch.get_num_threads()} threads")
    for name, cfg in ENV_PRESETS.items():
        o, a = cfg["obs_dim"], cfg["act_dim"]
        r = dict(sac_ups=ups(SACAgent, o, a, dev, 0.0), cql_ups_current=ups(SACAgent, o, a, dev, 1.0),
                 cql_ups_batched=ups(BatchedCQL, o, a, dev, 1.0), act_env_sps=env_sps(name, dev))
        out[f"{dev}/{name}"] = r
        print(f"  {name}: {r}")

path = "./offline_dataset_BipedalWalker-v3.pkl"
if os.path.exists(path):
    d = pickle.load(open(path, "rb"))
    print("BW dataset transitions:", len(d["rew"]), "| meta:", d.get("meta"))
    m = "./collect_BipedalWalker-v3_metrics.json"
    if os.path.exists(m):
        rets = json.load(open(m))["ep_rets"]
        print("BW return report:", return_report(rets, ENV_PRESETS["BipedalWalker-v3"]["target_return"]))
else:
    print("BW dataset not found in", os.getcwd())
json.dump(out, open("bench_results.json", "w"), indent=2)
PYEOF
python -u bench.py
