"""Offline/online batch-mix controllers for hybrid fine-tuning (TASK 3).
Every controller picks n_off, the number of offline transitions in the next batch of B
(the other B - n_off come from the online buffer), and is updated after each gradient step.
  static      : fixed ratio (default 0.5 = the 50/50 baseline)
  td          : ratio = lo + (hi - lo) * d_on / (d_on + d_off), d_* = moving average (beta) of the
                mean |TD error| of the online / offline part of the batch   [proposed heuristic]
  td_inv      : same with d_on and d_off swapped                            [ablation]
  td_nosmooth : td with beta = 0 (no moving average)                        [ablation]
  road        : faithful ROAD (Yang et al., 2026): sliding-window UCB over ratios Lambda, reward
                R_q = Delta_off - kappa * Delta_on (Eq. 6, 7); one arm per period of env steps
  road_norm   : road with the rewards divided by the std of all R_q recorded so far, so the UCB
                bonus (c = 2, unchanged) is commensurate with the reward scale. Sensitivity variant
                chosen in advance (no tuning of c); NOT part of the original ROAD paper.
"""
import math
from collections import deque
import numpy as np
import torch


class Mixer:
    name = "base"

    def __init__(self, batch_size):
        self.B = int(batch_size)

    def _n(self, ratio):
        return int(min(max(round(ratio * self.B), 1), self.B - 1))

    def n_off(self, t):
        raise NotImplementedError

    def observe(self, t, out, n_off, agent, off_buf, on_buf):
        pass

    def state(self):
        return {}

    def load(self, s):
        pass

    def report(self):
        return {"name": self.name}


class StaticMixer(Mixer):
    name = "static"

    def __init__(self, batch_size, ratio=0.5):
        super().__init__(batch_size)
        self.ratio = ratio

    def n_off(self, t):
        return self._n(self.ratio)

    def report(self):
        return {"name": self.name, "ratio": self.ratio}


class TDMixer(Mixer):
    def __init__(self, batch_size, lo=0.1, hi=0.5, beta=0.99, invert=False, name="td",
                 log_every=200):
        super().__init__(batch_size)
        self.lo, self.hi, self.beta, self.invert, self.name, self.log_every = lo, hi, beta, invert, name, log_every
        self.d_off = self.d_on = None
        self.ratio = 0.5 * (lo + hi)          # used for the first update only
        self.ratio_sum, self.count, self.trace = 0.0, 0, []

    def n_off(self, t):
        return self._n(self.ratio)

    def observe(self, t, out, n_off, agent, off_buf, on_buf):
        td = out["td_abs"]
        d_off, d_on = torch.stack([td[:n_off].mean(), td[n_off:].mean()]).tolist()
        b = self.beta
        self.d_off = d_off if self.d_off is None else b * self.d_off + (1 - b) * d_off
        self.d_on = d_on if self.d_on is None else b * self.d_on + (1 - b) * d_on
        num = self.d_off if self.invert else self.d_on
        self.ratio_sum += self.ratio
        self.count += 1
        self.ratio = self.lo + (self.hi - self.lo) * num / (self.d_on + self.d_off + 1e-12)
        if t % self.log_every == 0:
            self.trace.append([t, self.ratio, self.d_on, self.d_off])

    def state(self):
        return dict(d_off=self.d_off, d_on=self.d_on, ratio=self.ratio, ratio_sum=self.ratio_sum,
                    count=self.count, trace=self.trace)

    def load(self, s):
        self.d_off, self.d_on, self.ratio = s["d_off"], s["d_on"], s["ratio"]
        self.ratio_sum, self.count, self.trace = s["ratio_sum"], s["count"], s["trace"]

    def report(self):
        return dict(name=self.name, lo=self.lo, hi=self.hi, beta=self.beta, invert=self.invert,
                    mean_ratio=self.ratio_sum / max(self.count, 1), trace=self.trace)


class RoadMixer(Mixer):
    name = "road"

    def __init__(self, batch_size, start, arms=(0.1, 0.2, 0.3, 0.4, 0.5), period=200, c=2.0,
                 kappa=1.0, tau=1000, rq_batch=256, norm=False):
        super().__init__(batch_size)
        self.norm, self.name = norm, ("road_norm" if norm else "road")
        self.start, self.arms, self.period, self.c = start, list(arms), period, c
        self.kappa, self.tau, self.rq_batch = kappa, tau, rq_batch
        self.records = deque(maxlen=tau)      # sliding window: (arm index, R_q) of the last tau periods
        self.cur, self.k_done, self.log = None, 0, []

    def _select(self):
        counts, sums = np.zeros(len(self.arms)), np.zeros(len(self.arms))
        for a, r in self.records:
            counts[a] += 1
            sums[a] += r
        untried = np.flatnonzero(counts == 0)
        if untried.size:                       # each untried arm is played once first
            return int(untried[0])
        k = self.k_done + 1
        scale = 1.0
        if self.norm and len(self.records) > 1:
            scale = float(np.std([r for _, r in self.records]))
            scale = scale if scale > 1e-8 else 1.0
        ucb = sums / counts / scale + np.sqrt(self.c * math.log(min(k, self.tau)) / counts)
        return int(np.argmax(ucb))

    def n_off(self, t):
        if self.cur is None or (t - self.start) % self.period == 0:
            self.cur = self._select()
        return self._n(self.arms[self.cur])

    @torch.no_grad()
    def _rq(self, agent, off_buf, on_buf):
        def delta(buf):                        # E_{s~D, a~pi} Q(s,a) - E_{(s,a)~D} Q(s,a), Q = min of twins
            s, a, _, _, _ = buf.sample(self.rq_batch)
            pa, _ = agent.actor(s, with_logprob=False)
            q_pi = torch.min(*agent.critic(s, pa))
            q_d = torch.min(*agent.critic(s, a))
            return (q_pi - q_d).mean()
        return (delta(off_buf) - self.kappa * delta(on_buf)).item()

    def observe(self, t, out, n_off, agent, off_buf, on_buf):
        if (t - self.start + 1) % self.period == 0:       # period finished
            r = self._rq(agent, off_buf, on_buf)
            self.records.append((self.cur, r))
            self.k_done += 1
            self.log.append([self.k_done, t, self.arms[self.cur], r])

    def state(self):
        return dict(records=list(self.records), cur=self.cur, k_done=self.k_done, log=self.log)

    def load(self, s):
        self.records = deque(s["records"], maxlen=self.tau)
        self.cur, self.k_done, self.log = s["cur"], s["k_done"], s["log"]

    def report(self):
        return dict(name=self.name, norm=self.norm, arms=self.arms, period=self.period, c=self.c,
                    kappa=self.kappa,
                    tau=self.tau, rq_batch=self.rq_batch, log=self.log)


def make_mixer(args, update_after):
    B = args.batch_size
    if args.mix == "static":
        return StaticMixer(B)
    if args.mix in ("td", "td_inv", "td_nosmooth"):
        return TDMixer(B, args.mix_min, args.mix_max,
                       0.0 if args.mix == "td_nosmooth" else args.td_beta,
                       invert=args.mix == "td_inv", name=args.mix)
    if args.mix in ("road", "road_norm"):
        return RoadMixer(B, update_after, period=args.road_period, c=args.road_c,
                         kappa=args.road_kappa, tau=args.road_tau, rq_batch=args.road_rq_batch,
                         norm=args.mix == "road_norm")
    raise ValueError(args.mix)
