import copy
import numpy as np
import torch
import torch.nn.functional as F

from networks import Actor, TwinCritic

# Automatically adjusts temperature, alpha, via self.target_entropy = -float(act_dim) to balance exploration and exploitation.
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
        """CQL(H): logsumexp over random + policy actions minus dataset Q."""
        B = s.shape[0]
        rep = lambda x: x.unsqueeze(1).expand(-1, n, -1).reshape(B * n, -1)
        s_r, s2_r = rep(s), rep(s2)
        rand_a = torch.rand(B * n, self.act_dim, device=self.device) * 2 - 1
        rand_logp = self.act_dim * np.log(0.5)
        with torch.no_grad():
            pa, plogp = self.actor(s_r)
            na, nlogp = self.actor(s2_r)
        out = []
        for q_idx, q_data in enumerate((q1_data, q2_data)):
            qs = []
            for a, corr in ((rand_a, rand_logp), (pa, plogp), (na, nlogp)):
                src = s2_r if a is na else s_r
                q = self.critic(src, a)[q_idx].view(B, n)
                corr = corr.view(B, n) if torch.is_tensor(corr) else corr
                qs.append(q - corr)
            lse = torch.logsumexp(torch.cat(qs, dim=1), dim=1)
            out.append((lse - q_data).mean())
        return out[0] + out[1]

    def update(self, batch, cql_alpha=0.0):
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

        return dict(critic_loss=critic_loss.item(), actor_loss=actor_loss.item(),
                    alpha=alpha.item())

    def save(self, path):
        torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                    "log_alpha": self.log_alpha.detach().cpu()}, path)

    # ---- full training state (resume after Colab disconnect)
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

    def load(self, path):
        """Load weights written by save() (e.g. *_offline_sac.pt); target critic synced."""
        s = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(s["actor"])
        self.critic.load_state_dict(s["critic"])
        self.critic_targ.load_state_dict(s["critic"])
        with torch.no_grad():
            self.log_alpha.copy_(s["log_alpha"].to(self.device))
