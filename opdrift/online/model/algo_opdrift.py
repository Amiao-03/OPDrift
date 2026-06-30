"""OPDrift agent (v1.1) for online RL, mirroring FlowRL's flowAC interface
(select_action / update_parameters / save_checkpoint / load_checkpoint) so
that FlowRL's main.py, env wrappers and evaluation protocol are reused as-is.

Algorithm (OPDrift_v1.1.tex, Alg. 4):
  - one-step policy a = clip(G(s, z, alpha), -1, 1); exploration = z only;
  - teacher pool = {buffer anchor (seat only if adv>0)} U {N-1 EMA samples};
  - scoring min(Q1,Q2) - pool mean (TD aggregation also min: online parent
    protocol, see remark 3.7 of the tex);
  - S1: refine-then-verify (displacement = refine_bandwidth * pool scale);
  - S2: advantage guidance, alpha ~ U{1,1.5,2}, bottom-K as weighted extra
    negatives, critic-selected alpha at evaluation;
  - single actor loss: drift_loss on the student's own samples.
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from model.drift_torch import cdist, drift_loss
from model.model import QNetwork


def _soft_update(target, source, rate=0.005):
    # target <- (1 - rate) * target + rate * source  (explicit convention)
    with torch.no_grad():
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.mul_(1.0 - rate).add_(sp.data, alpha=rate)


class OneStepPolicy(nn.Module):
    """G(s, z, alpha) -> raw action in R^d (clipped to [-1,1] outside)."""

    def __init__(self, num_inputs, num_actions, hidden_dim, n_layers=4):
        super().__init__()
        layers = []
        in_dim = num_inputs + num_actions + 1  # [s, z, alpha]
        for _ in range(n_layers):
            layers += [nn.Linear(in_dim, hidden_dim), nn.SiLU()]
            in_dim = hidden_dim
        layers += [nn.Linear(in_dim, num_actions)]
        self.net = nn.Sequential(*layers)

    def forward(self, state, z, alpha):
        return self.net(torch.cat([state, z, alpha], dim=-1))


class OPDriftAC:
    # ---- design constants (fixed by design; see report) ----
    N = 16            # pool size
    K = 4             # positives (budget B = log(N/K))
    M = 8             # student samples
    R_LIST = (0.02, 0.05, 0.2)
    REFINE_BW = 0.2   # displacement = REFINE_BW * pool scale
    ALPHA_SET = (1.0, 1.5, 2.0)
    EMA_RATE = 0.005

    def __init__(self, num_inputs, action_space, args):
        self.gamma = args.gamma
        self.device = torch.device(f"cuda:{args.device}" if args.cuda else "cpu")
        self.action_dim = action_space.shape[0]
        self.enable_refine = bool(getattr(args, "enable_refine", True))     # S1
        self.enable_guidance = bool(getattr(args, "enable_guidance", True))  # S2
        self.updates_done = 0

        high, low = np.asarray(action_space.high), np.asarray(action_space.low)
        self.action_scale = torch.as_tensor((high - low) / 2.0, dtype=torch.float32, device=self.device)
        self.action_bias = torch.as_tensor((high + low) / 2.0, dtype=torch.float32, device=self.device)

        self.critic = QNetwork(num_inputs, self.action_dim, args.hidden_size).to(self.device)
        self.critic_target = QNetwork(num_inputs, self.action_dim, args.hidden_size).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optim = optim.Adam(self.critic.parameters(), lr=args.lr)

        self.policy = OneStepPolicy(num_inputs, self.action_dim, args.hidden_size).to(self.device)
        self.policy_target = OneStepPolicy(num_inputs, self.action_dim, args.hidden_size).to(self.device)
        self.policy_target.load_state_dict(self.policy.state_dict())
        self.policy_optim = optim.Adam(self.policy.parameters(), lr=args.lr)

    # ------------------------------------------------------------------ #
    def _q_min(self, critic, state, action_norm):
        """state [B,n,obs] or [B,obs]; action_norm in [-1,1]; returns min-Q."""
        a_env = action_norm * self.action_scale + self.action_bias
        q1, q2 = critic(state, a_env)
        return torch.min(q1, q2).squeeze(-1)

    def _policy_raw(self, policy, state, z, alpha):
        return policy(state, z, alpha)

    @torch.no_grad()
    def select_action(self, state, evaluate=False):
        s = torch.as_tensor(state, dtype=torch.float32, device=self.device)[None]
        if self.enable_guidance and evaluate:
            # critic-selected alpha among the trained set (zero manual choice)
            best_a, best_q = None, -float("inf")
            for alpha in self.ALPHA_SET:
                z = torch.randn(1, self.action_dim, device=self.device)
                al = torch.full((1, 1), alpha, device=self.device)
                a = torch.clamp(self.policy(s, z, al), -1, 1)
                q = self._q_min(self.critic, s, a).item()
                if q > best_q:
                    best_q, best_a = q, a
            a = best_a
        else:
            z = torch.randn(1, self.action_dim, device=self.device)
            al = torch.ones(1, 1, device=self.device)
            a = torch.clamp(self.policy(s, z, al), -1, 1)
        a_env = a * self.action_scale + self.action_bias
        return a_env.squeeze(0).cpu().numpy()

    # ------------------------------------------------------------------ #
    def _build_teacher(self, s, a_anchor_norm):
        """Teacher program. s [B,obs], a_anchor_norm [B,d] in [-1,1].
        Returns Y_pos [B,K,d], Y_neg [B,K,d], info."""
        B = s.shape[0]
        N, K, d = self.N, self.K, self.action_dim
        s_rep = s[:, None].expand(B, N - 1, s.shape[-1])

        with torch.no_grad():
            z = torch.randn(B, N - 1, d, device=self.device)
            al = torch.ones(B, N - 1, 1, device=self.device)
            cand = torch.clamp(self.policy_target(s_rep, z, al), -1, 1)

            pool = torch.cat([a_anchor_norm[:, None], cand], dim=1)  # [B,N,d]
            s_rep_n = s[:, None].expand(B, N, s.shape[-1])
            q_pool = self._q_min(self.critic, s_rep_n, pool)  # [B,N]
            adv = q_pool - q_pool.mean(dim=1, keepdim=True)

            # variant A: anchor seat + top-(K-1) of candidates
            adv_cand = adv[:, 1:]
            top_idx = adv_cand.argsort(dim=1)[:, -(K - 1):]
            y_top = torch.gather(cand, 1, top_idx[..., None].expand(-1, -1, d))
            y_with_anchor = torch.cat([a_anchor_norm[:, None], y_top], dim=1)
            # variant B: plain top-K of full pool (anchor not forced)
            topk_idx = adv.argsort(dim=1)[:, -K:]
            y_plain = torch.gather(pool, 1, topk_idx[..., None].expand(-1, -1, d))
            # online anchor rule: seat only if adv(anchor) > 0  (Alg. 4)
            seat = (adv[:, 0] > 0)[:, None, None]
            y_pos = torch.where(seat, y_with_anchor, y_plain)

            bot_idx = adv.argsort(dim=1)[:, :K]
            y_neg = torch.gather(pool, 1, bot_idx[..., None].expand(-1, -1, d))

            info = {
                "teacher/anchor_seat_rate": seat.float().mean().item(),
                "teacher/pool_adv_anchor": adv[:, 0].mean().item(),
            }

        # ---- S1: refine-then-verify (gradient wrt actions only) -------- #
        if self.enable_refine:
            pool_scale = cdist(pool, pool).mean(dim=(1, 2), keepdim=True)
            tau_ref = self.REFINE_BW * pool_scale  # [B,1,1]

            y_ref_in = y_pos.clone().requires_grad_(True)
            s_rep_k = s[:, None].expand(B, K, s.shape[-1])
            q_y = self._q_min(self.critic, s_rep_k, y_ref_in)
            (g,) = torch.autograd.grad(q_y.sum(), y_ref_in)
            with torch.no_grad():
                g_norm = g.norm(dim=-1, keepdim=True)
                y_ref = torch.clamp(y_pos + tau_ref * g / (g_norm + 1e-8), -1, 1)
                q_old = self._q_min(self.critic, s_rep_k, y_pos)
                q_new = self._q_min(self.critic, s_rep_k, y_ref)
                accept = (q_new > q_old)[..., None]
                # never displace the anchor seat (index 0 when seated)
                y_pos = torch.where(accept, y_ref, y_pos)
                info["teacher/refine_accept_rate"] = accept.float().mean().item()

        return y_pos.detach(), y_neg.detach(), info

    # ------------------------------------------------------------------ #
    def update_parameters(self, memory, batch_size, updates):
        s, a, r, s2, mask = memory.sample(batch_size)
        s = torch.as_tensor(s, dtype=torch.float32, device=self.device)
        a = torch.as_tensor(a, dtype=torch.float32, device=self.device)
        r = torch.as_tensor(r, dtype=torch.float32, device=self.device)[:, None]
        s2 = torch.as_tensor(s2, dtype=torch.float32, device=self.device)
        mask = torch.as_tensor(mask, dtype=torch.float32, device=self.device)[:, None]
        B, d = a.shape[0], self.action_dim
        a_norm = torch.clamp((a - self.action_bias) / self.action_scale, -1, 1)

        # ---- critic (standard; min aggregation = online parent protocol) ----
        with torch.no_grad():
            z2 = torch.randn(B, d, device=self.device)
            al2 = torch.ones(B, 1, device=self.device)
            a2 = torch.clamp(self.policy(s2, z2, al2), -1, 1)
            a2_env = a2 * self.action_scale + self.action_bias
            q1t, q2t = self.critic_target(s2, a2_env)
            target_q = r + self.gamma * mask * torch.min(q1t, q2t)
        q1, q2 = self.critic(s, a)
        critic_loss = ((q1 - target_q) ** 2).mean() + ((q2 - target_q) ** 2).mean()
        self.critic_optim.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optim.step()

        # ---- teacher (search program, no gradients into networks) ----
        y_pos, y_neg, t_info = self._build_teacher(s, a_norm)

        # ---- on-policy distillation (the single actor loss) ----
        if self.enable_guidance:
            alpha = torch.as_tensor(
                np.random.choice(self.ALPHA_SET, size=(B,)), dtype=torch.float32, device=self.device
            )
        else:
            alpha = torch.ones(B, device=self.device)
        z = torch.randn(B, self.M, d, device=self.device)
        s_rep = s[:, None].expand(B, self.M, s.shape[-1])
        al_rep = alpha[:, None, None].expand(B, self.M, 1)
        x = self.policy(s_rep, z, al_rep)  # raw outputs; drift in raw space

        if self.enable_guidance:
            w_neg = ((alpha - 1.0) * self.M / self.K)[:, None].expand(B, self.K)
            loss_vec, d_info = drift_loss(x, y_pos, fixed_neg=y_neg, weight_neg=w_neg, R_list=self.R_LIST)
        else:
            loss_vec, d_info = drift_loss(x, y_pos, R_list=self.R_LIST)
        actor_loss = loss_vec.mean()
        self.policy_optim.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.policy_optim.step()

        # ---- EMA targets ----
        _soft_update(self.critic_target, self.critic, self.EMA_RATE)
        _soft_update(self.policy_target, self.policy, self.EMA_RATE)
        self.updates_done += 1

        # delta_t: distance-to-equilibrium = pre-normalization force RMS
        # (the training loss itself is kept ~O(1) by the official per-
        # temperature RMS normalization and is NOT a distance measure).
        force_sq = sum(float(d_info[f"loss_{R}"]) for R in self.R_LIST) / len(self.R_LIST)
        logs = {
            "loss/critic": critic_loss.item(),
            "loss/actor_drift": actor_loss.item(),
            "diag/delta_t": force_sq ** 0.5,
            "diag/drift_scale": float(d_info["scale"]),
            **t_info,
        }
        return logs

    # ------------------------------------------------------------------ #
    def save_checkpoint(self, path, i_episode):
        os.makedirs(path, exist_ok=True)
        ckpt = os.path.join(path, f"opdrift_{i_episode}.pt")
        torch.save(
            {
                "policy": self.policy.state_dict(),
                "policy_target": self.policy_target.state_dict(),
                "critic": self.critic.state_dict(),
                "critic_target": self.critic_target.state_dict(),
                "policy_optim": self.policy_optim.state_dict(),
                "critic_optim": self.critic_optim.state_dict(),
            },
            ckpt,
        )
        return ckpt

    def load_checkpoint(self, path, i_episode, evaluate=False):
        ckpt = torch.load(os.path.join(path, f"opdrift_{i_episode}.pt"), map_location=self.device)
        self.policy.load_state_dict(ckpt["policy"])
        self.policy_target.load_state_dict(ckpt["policy_target"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        if not evaluate:
            self.policy_optim.load_state_dict(ckpt["policy_optim"])
            self.critic_optim.load_state_dict(ckpt["critic_optim"])
        self.policy.eval() if evaluate else self.policy.train()
