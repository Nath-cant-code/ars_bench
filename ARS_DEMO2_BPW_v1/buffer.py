import pickle
import numpy as np
import torch


class ReplayBuffer:
    """Flat numpy ring buffer. Sampling logic lives in `sample()` -- edit it freely
    (e.g. TD-error-based prioritisation). Actions are stored normalised in [-1, 1]."""

    def __init__(self, obs_dim, act_dim, capacity, device):
        self.capacity = int(capacity)
        self.device = device
        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((self.capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros(self.capacity, dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.done = np.zeros(self.capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, o, a, r, o2, d):
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i] = o, a, r
        self.next_obs[i], self.done[i] = o2, d
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    # function: standard random sampling 
    # core foundation for task 3
    # buffer is left completely exposed in pure PT to inject dynamic TD-error heuristic later
    # TD error (Temporal Difference error) measures the difference between your current value prediction and a newly updated, better-informed target prediction
    def sample(self, batch_size):
        # REPLACE LATER:
        # ----------
        idx = np.random.randint(0, self.size, size=batch_size)
        # ----------
        return self._gather(idx)

    def _gather(self, idx):
        f = lambda x: torch.as_tensor(x[idx], device=self.device)
        return f(self.obs), f(self.act), f(self.rew), f(self.next_obs), f(self.done)

    # ---- file I/O (plain pickle of numpy arrays: no external-library version issues)
    def save(self, path, meta=None):
        n = self.size
        data = dict(obs=self.obs[:n], act=self.act[:n], rew=self.rew[:n],
                    next_obs=self.next_obs[:n], done=self.done[:n], meta=meta or {})
        with open(path, "wb") as f:
            pickle.dump(data, f)

    @classmethod
    def load(cls, path, device):
        with open(path, "rb") as f:
            d = pickle.load(f)
        n = len(d["rew"])
        buf = cls(d["obs"].shape[1], d["act"].shape[1], n, device)
        buf.obs[:], buf.act[:], buf.rew[:] = d["obs"], d["act"], d["rew"]
        buf.next_obs[:], buf.done[:] = d["next_obs"], d["done"]
        buf.ptr, buf.size = 0, n
        return buf
