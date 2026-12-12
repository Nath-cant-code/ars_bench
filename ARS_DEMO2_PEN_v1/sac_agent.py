import copy
import math
import torch
import torch.nn.functional as F

from networks import Actor, TwinCritic


# Automatically adjusts temperature, alpha, via self.target_entropy = -float(act_dim) to balance
# exploration and exploitation. With cql_alpha > 0 the critic loss adds the CQL(H) penalty
# (used only for offline training / pretraining).
class SACAgent:
    def __init__(self, obs_dim, act_dim, device, hidden=256, lr=3e-4,
                 gamma=0.99, tau=0.005):
        self.device, self.gamma, self.tau, self.act_dim = device, gamma, tau, act_dim
        self.actor = Actor(obs_dim, act_dim, hidden).to(device)
        self.critic = TwinCritic(obs_dim, act_dim, hidden).to(device)
        self.critic_targ = copy.deepcopy(self.critic)
        for p in self.critic_targ.parameters():
            p.requires_grad = False
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.target_entropy = -float(act_dim)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        a, _ = self.actor(o, deterministic=deterministic, with_logprob=False)
        return a.cpu().numpy()[0]

    def _cql_penalty(self, s, s2, q1_data, q2_data, n=10):
        """CQL(H) (Kumar et al., 2020): logsumexp over n uniform-random, n current-policy and
        n next-state-policy actions, ALL evaluated at the current state s (importance-corrected
        by their log-densities), minus the dataset Q. One batched critic call for all 3n actions."""
        B = s.shape[0]
        s_r = s.repeat_interleave(n, dim=0)                       # (B*n, obs), state b in rows b*n..
        rand_a = torch.rand(B * n, self.act_dim, device=s.device) * 2 - 1
        with torch.no_grad():
            pa, plogp = self.actor(s_r)
            na, nlogp = self.actor(s2.repeat_interleave(n, dim=0))
        q1, q2 = self.critic(s_r.repeat(3, 1), torch.cat([rand_a, pa, na], dim=0))
        rand_logp = torch.full_like(plogp, self.act_dim * math.log(0.5))  # uniform on [-1, 1]^d
        corr = torch.stack([rand_logp, plogp, nlogp]).view(3, B, n)

        def pen(q, q_data):
            q = (q.view(3, B, n) - corr).permute(1, 0, 2).reshape(B, 3 * n)
            return (torch.logsumexp(q, dim=1) - q_data).mean()

        return pen(q1, q1_data) + pen(q2, q2_data)

    def update(self, batch, cql_alpha=0.0):
        """One SAC (+ optional CQL) gradient step. Returns detached tensors (no .item() GPU syncs)."""
        s, a, r, s2, d = batch
        alpha = self.log_alpha.exp().detach()

        # critic
        with torch.no_grad():
            a2, logp2 = self.actor(s2)
            tq = torch.min(*self.critic_targ(s2, a2)) - alpha * logp2
            y = r + self.gamma * (1 - d) * tq
        q1, q2 = self.critic(s, a)
        critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        if cql_alpha > 0:
            critic_loss = critic_loss + cql_alpha * self._cql_penalty(s, s2, q1, q2)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # actor
        an, logp = self.actor(s)
        q_pi = torch.min(*self.critic(s, an))
        actor_loss = (alpha * logp - q_pi).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # temperature
        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        # target
        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_targ.parameters()):
                pt.mul_(1 - self.tau).add_(self.tau * p)

        # per-sample |TD error| (mean of the twin critics, pre-update): free by-product used by the TD mixer
        td_abs = (0.5 * ((q1 - y).abs() + (q2 - y).abs())).detach()
        return dict(critic_loss=critic_loss.detach(), actor_loss=actor_loss.detach(), alpha=alpha,
                    td_abs=td_abs)

    def save(self, path):
        """Weights only (actor, critic, log_alpha)."""
        torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                    "log_alpha": self.log_alpha.detach().cpu()}, path)

    # ---- full training state (resume after a disconnect; shared pretrain file)
    def state(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                "critic_targ": self.critic_targ.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(),
                "actor_opt": self.actor_opt.state_dict(),
                "critic_opt": self.critic_opt.state_dict(),
                "alpha_opt": self.alpha_opt.state_dict()}

    def load_state(self, s):
        self.actor.load_state_dict(s["actor"])
        self.critic.load_state_dict(s["critic"])
        self.critic_targ.load_state_dict(s["critic_targ"])
        with torch.no_grad():
            self.log_alpha.copy_(s["log_alpha"].to(self.device))
        self.actor_opt.load_state_dict(s["actor_opt"])
        self.critic_opt.load_state_dict(s["critic_opt"])
        self.alpha_opt.load_state_dict(s["alpha_opt"])

    def _load_weights(self, s):
        self.actor.load_state_dict(s["actor"])
        self.critic.load_state_dict(s["critic"])
        self.critic_targ.load_state_dict(s["critic"])
        with torch.no_grad():
            self.log_alpha.copy_(s["log_alpha"].to(self.device))

    def load(self, path):
        """Load weights written by save() (e.g. *_offline_sac.pt); target critic synced."""
        self._load_weights(torch.load(path, map_location=self.device))

    def load_any(self, path):
        """Load a pretrain-mode file (full state incl. target critic and optimisers) or a
        weights-only save() file. map_location makes a CUDA (T4) file load on a CPU-only Mac.
        Returns (kind, meta)."""
        s = torch.load(path, map_location=self.device, weights_only=False)
        meta = s.get("meta", {}) if isinstance(s, dict) else {}
        st = s["agent"] if "agent" in s else s
        if "critic_targ" in st and "actor_opt" in st:
            self.load_state(st)
            return "full", meta
        self._load_weights(st)
        return "weights", meta
