"""OPDrift agent for offline RL and offline-to-online RL.

This file implements the OPDrift family described across OPDrift v1.1-v1.4
on top of the FQL codebase.  The paper-facing high-performing variant is best
read as a behavior-supported drifting policy:

  Teacher (training-time search, no gradients):
    pool  = {dataset/buffer anchor} U {EMA-actor or behavior-prior samples}
    score = aggregated Q - pool mean
    Y+    = anchor + top-K candidates, or pure top-K in DFP-style ablations
    Y-    = bottom-K candidates for guidance / OPD negative samples
    S1    = refine-then-verify with a kernel-bandwidth-capped Q-gradient step

  Drifting / OPD terms:
    X = G_theta(s, z, alpha) is sampled from the student itself.
    drift_loss(X, Y+) gives the OPDrift program-teacher displacement field.
    optional fixed Y- implements the v1.2/v1.4 positive-negative field.
    behavior_drift_coef adds the DFP-style behavior drifting prior L_drift(D, pi).

  Behavior-supported one-step backbone:
    behavior_flow_coef trains a behavior flow support model.
    behavior_distill_coef amortizes that support into the deployed one-step actor.
    q_coef optionally adds FQL-style actor improvement pressure.

The default config keeps the original OPDrift switches off where possible; named
script modes select the concrete ablation or high-performing hybrid variant.
"""

import copy
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from utils.drift import cdist, drift_loss
from utils.encoders import encoder_modules
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import ActorVectorField, Value


class OPDriftAgent(flax.struct.PyTreeNode):
    """OPDrift agent (offline / offline-to-online)."""

    rng: Any
    network: Any
    step: Any
    config: Any = nonpytree_field()

    # ------------------------------------------------------------------ #
    # Critic: deliberately standard (FQL recipe).                        #
    # ------------------------------------------------------------------ #
    def critic_loss(self, batch, grad_params, rng):
        rng, sample_rng = jax.random.split(rng)
        next_actions = self._target_actions(batch['next_observations'], seed=sample_rng)
        next_actions = jnp.clip(next_actions, -1, 1)

        next_qs = self.network.select('target_critic')(batch['next_observations'], actions=next_actions)
        if self.config['q_agg'] == 'min':
            next_q = next_qs.min(axis=0)
        else:
            next_q = next_qs.mean(axis=0)

        next_action_reg = jnp.array(0.0, dtype=jnp.float32)
        if self.config['critic_action_reg_coef'] != 0.0:
            next_action_reg = jnp.square(next_actions - batch['next_actions']).sum(axis=-1)
            next_q = next_q - self.config['critic_action_reg_coef'] * next_action_reg

        target_q = batch['rewards'] + self.config['discount'] * batch['masks'] * next_q

        q = self.network.select('critic')(batch['observations'], actions=batch['actions'], params=grad_params)
        critic_loss = jnp.square(q - target_q).mean()

        return critic_loss, {
            'critic_loss': critic_loss,
            'next_action_reg': next_action_reg.mean(),
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
        }

    # ------------------------------------------------------------------ #
    # Teacher: training-time search program (no gradients).              #
    # ------------------------------------------------------------------ #
    def _q_min(self, observations, actions):
        """Aggregate critic ensemble for teacher selection; obs [B, ...], actions [B, n, d]."""
        n = actions.shape[1]
        obs = jnp.repeat(observations[:, None], n, axis=1)
        qs = self.network.select('critic')(obs, actions=actions)  # [E, B, n]
        if self.config['selection_q_agg'] == 'mean':
            return qs.mean(axis=0)
        return qs.min(axis=0)  # [B, n]

    def _build_teacher(self, batch, rng):
        """Returns (Y_pos [B,K,d], Y_neg [B,K,d], info)."""
        cfg = self.config
        B, d = batch['actions'].shape
        N, K = cfg['num_candidates'], cfg['num_positives']

        include_anchor = cfg['teacher_include_anchor']
        num_policy_candidates = N - 1 if include_anchor else N

        rng, z_rng = jax.random.split(rng)
        z_pool = jax.random.normal(z_rng, (B, num_policy_candidates, d))
        obs_rep = jnp.repeat(batch['observations'][:, None], num_policy_candidates, axis=1)
        if cfg['teacher_candidate_source'] == 'behavior':
            cand = self.compute_behavior_actions(obs_rep, z_pool)
        elif cfg['teacher_candidate_source'] == 'mixed':
            n_beh = num_policy_candidates // 2
            cand_beh = self.compute_behavior_actions(obs_rep[:, :n_beh], z_pool[:, :n_beh])
            alpha_rep = jnp.ones((B, num_policy_candidates - n_beh, 1))
            cand_actor = self.network.select('target_actor')(
                obs_rep[:, n_beh:], z_pool[:, n_beh:], alpha_rep
            )
            cand = jnp.concatenate([cand_beh, cand_actor], axis=1)
        else:
            alpha_rep = jnp.ones((B, num_policy_candidates, 1))
            cand = self.network.select('target_actor')(obs_rep, z_pool, alpha_rep)
        cand = jnp.clip(cand, -1, 1)  # [B, num_policy_candidates, d], EMA-student candidates

        anchor = batch['actions'][:, None, :]  # [B, 1, d] dataset/buffer action
        pool = jnp.concatenate([anchor, cand], axis=1) if include_anchor else cand

        q_pool = self._q_min(batch['observations'], pool)  # [B, N]
        adv = q_pool - q_pool.mean(axis=1, keepdims=True)

        # OPDrift defaults to anchor + top-(K-1). DFP-style disables the
        # forced anchor and keeps the dataset action as a separate drift term.
        if include_anchor:
            adv_cand = adv[:, 1:]
            top_idx = jnp.argsort(adv_cand, axis=1)[:, -(K - 1):]  # [B, K-1]
            y_top = jnp.take_along_axis(cand, top_idx[..., None], axis=1)
            y_pos = jnp.concatenate([anchor, y_top], axis=1)  # [B, K, d]
            pool_adv_top = jnp.take_along_axis(adv_cand, top_idx, axis=1).mean()
            pool_adv_anchor = adv[:, 0].mean()
        else:
            top_idx = jnp.argsort(adv, axis=1)[:, -K:]  # [B, K]
            y_top = jnp.take_along_axis(pool, top_idx[..., None], axis=1)
            y_pos = y_top
            pool_adv_top = jnp.take_along_axis(adv, top_idx, axis=1).mean()
            pool_adv_anchor = jnp.array(0.0, dtype=jnp.float32)

        # bottom-K of the full pool -> guided negatives.
        bot_idx = jnp.argsort(adv, axis=1)[:, :K]
        y_neg = jnp.take_along_axis(pool, bot_idx[..., None], axis=1)  # [B, K, d]

        info = {
            'pool_adv_top': pool_adv_top,
            'pool_adv_anchor': pool_adv_anchor,
            'pool_q_std': q_pool.std(axis=1).mean(),
            'include_anchor': jnp.asarray(include_anchor, dtype=jnp.float32),
        }

        # --- S1: refine-then-verify (non-anchor members only). ---------- #
        if cfg['enable_refine']:
            # kernel bandwidth = largest relative temperature * pool scale,
            # the same scale statistic the drift engine uses.
            pool_scale = cdist(pool, pool).mean(axis=(1, 2), keepdims=True)  # [B,1,1]
            tau_ref = cfg['refine_bandwidth'] * pool_scale  # [B,1,1]

            def q_sum(a):
                return self._q_min(batch['observations'], a).sum()

            g = jax.grad(q_sum)(y_top)  # [B, K-1, d]
            g_norm = jnp.linalg.norm(g, axis=-1, keepdims=True)
            y_ref = jnp.clip(y_top + tau_ref * g / (g_norm + 1e-8), -1, 1)

            q_old = self._q_min(batch['observations'], y_top)
            q_new = self._q_min(batch['observations'], y_ref)
            accept = (q_new > q_old)[..., None]  # verify step
            use_refine = self.step >= cfg['refine_start_steps']
            y_top = jnp.where(use_refine & accept, y_ref, y_top)
            y_pos = jnp.concatenate([anchor, y_top], axis=1) if include_anchor else y_top
            info['refine_accept_rate'] = jnp.where(use_refine, accept.mean(), 0.0)
            info['refine_tau'] = tau_ref.mean()
            info['refine_enabled'] = use_refine.astype(jnp.float32)

        return jax.lax.stop_gradient(y_pos), jax.lax.stop_gradient(y_neg), info

    # ------------------------------------------------------------------ #
    # Actor: the single on-policy distillation loss.                     #
    # ------------------------------------------------------------------ #
    def actor_loss(self, batch, grad_params, rng):
        cfg = self.config
        B, d = batch['actions'].shape
        M, K = cfg['num_student'], cfg['num_positives']

        rng, teacher_rng, z_rng, a_rng, flow_x_rng, flow_t_rng = jax.random.split(rng, 6)
        y_pos, y_neg, t_info = self._build_teacher(batch, teacher_rng)

        # Guidance conditioning alpha ~ U(alpha_set) per state (S2).
        alpha_set = jnp.asarray(cfg['alpha_set'])
        use_guidance = self.step >= cfg['guidance_start_steps']
        if cfg['enable_guidance']:
            sampled_alpha = jax.random.choice(a_rng, alpha_set, shape=(B,))
            alpha = jnp.where(use_guidance, sampled_alpha, jnp.ones((B,)))
        else:
            alpha = jnp.ones((B,))

        # Student samples X = G_theta(s, z, alpha) (raw outputs, no clip:
        # the drift field lives in the raw action space).
        z = jax.random.normal(z_rng, (B, M, d))
        obs_rep = jnp.repeat(batch['observations'][:, None], M, axis=1)
        alpha_rep = jnp.repeat(alpha[:, None, None], M, axis=1)
        x = self.network.select('actor')(obs_rep, z, alpha_rep, params=grad_params)

        # Guided-negative weights: mixing rate gamma(alpha) = 1 - 1/alpha
        # over the negative distribution ((1-gamma) q + gamma p^-) yields an
        # effective per-sample weight of (alpha - 1) * M / K.
        weight_pos = None
        if cfg['anchor_pos_weight'] != 1.0:
            weight_pos = jnp.ones((B, K), dtype=jnp.float32)
            weight_pos = weight_pos.at[:, 0].set(cfg['anchor_pos_weight'])

        use_fixed_neg = cfg['enable_guidance'] or cfg['opd_neg_weight'] != 0.0
        if use_fixed_neg:
            w_neg = ((alpha - 1.0) * M / K)[:, None] * jnp.ones((B, K))
            if not cfg['enable_guidance']:
                w_neg = cfg['opd_neg_weight'] * jnp.ones((B, K))
            loss_vec, d_info = drift_loss(
                gen=x, fixed_pos=y_pos, fixed_neg=y_neg,
                weight_pos=weight_pos, weight_neg=w_neg,
                R_list=tuple(cfg['R_list']),
            )
        else:
            loss_vec, d_info = drift_loss(
                gen=x, fixed_pos=y_pos, weight_pos=weight_pos,
                R_list=tuple(cfg['R_list']),
            )
        drift_actor_loss = loss_vec.mean()

        behavior_flow_loss = jnp.array(0.0, dtype=jnp.float32)
        if cfg['behavior_flow_coef'] != 0.0:
            x_0 = jax.random.normal(flow_x_rng, (B, d))
            x_1 = batch['actions']
            t = jax.random.uniform(flow_t_rng, (B, 1))
            x_t = (1 - t) * x_0 + t * x_1
            vel = x_1 - x_0
            pred = self.network.select('actor_behavior_flow')(
                batch['observations'], x_t, t, params=grad_params
            )
            behavior_flow_loss = jnp.mean((pred - vel) ** 2)

        behavior_distill_loss = jnp.array(0.0, dtype=jnp.float32)
        if cfg['behavior_distill_coef'] != 0.0:
            behavior_actions = jax.lax.stop_gradient(self.compute_behavior_actions(obs_rep, z))
            behavior_distill_loss = jnp.mean((x - behavior_actions) ** 2)

        behavior_drift_loss = jnp.array(0.0, dtype=jnp.float32)
        behavior_drift_info = {}
        if cfg['behavior_drift_coef'] != 0.0:
            behavior_pos = batch['actions'][:, None, :]
            behavior_drift_vec, behavior_drift_info = drift_loss(
                gen=x,
                fixed_pos=behavior_pos,
                R_list=tuple(cfg['R_list']),
            )
            behavior_drift_loss = behavior_drift_vec.mean()

        # Diagnostics: distance-to-equilibrium delta_t, kernel entropy proxy,
        # behavior-cloning MSE (anchor vs. policy sample).
        x_sg = jax.lax.stop_gradient(x)
        x_clip = jnp.clip(x, -1, 1)
        spread = cdist(x_sg, x_sg).mean()
        mse = jnp.mean((jax.lax.stop_gradient(x_clip[:, 0]) - batch['actions']) ** 2)

        bc_loss = jnp.mean((x - batch['actions'][:, None, :]) ** 2)
        bc_coef = jnp.where(
            self.step < cfg['bc_warmup_steps'],
            cfg['bc_warmup_coef'],
            cfg['bc_coef'],
        )
        drift_coef = jnp.where(
            self.step < cfg['drift_start_steps'],
            0.0,
            cfg['drift_coef'],
        )
        q_coef = jnp.where(
            self.step < cfg['q_start_steps'],
            0.0,
            cfg['q_coef'],
        )
        actor_loss = (
            drift_coef * drift_actor_loss
            + bc_coef * bc_loss
            + cfg['behavior_flow_coef'] * behavior_flow_loss
            + cfg['behavior_distill_coef'] * behavior_distill_loss
            + cfg['behavior_drift_coef'] * behavior_drift_loss
        )

        obs_rep_q = jnp.repeat(batch['observations'][:, None], M, axis=1)
        qs = self.network.select('critic')(obs_rep_q, actions=x_clip)
        if cfg['actor_q_agg'] == 'mean':
            q = qs.mean(axis=0)
        else:
            q = qs.min(axis=0)
        q_loss_raw = -q.mean()
        if cfg['normalize_q_loss']:
            q_scale = jax.lax.stop_gradient(1.0 / jnp.clip(jnp.abs(q).mean(), a_min=1e-6))
            q_loss = q_scale * q_loss_raw
        else:
            q_scale = 1.0
            q_loss = q_loss_raw
        actor_loss = actor_loss + q_coef * q_loss

        # delta_t: distance-to-equilibrium = pre-normalization force RMS
        # (the training loss itself is ~O(1) by construction; see drift.py).
        force_sq = sum(d_info[f'loss_{R}'] for R in cfg['R_list']) / len(cfg['R_list'])
        info = {
            'actor_loss': actor_loss,
            'drift_actor_loss': drift_actor_loss,
            'behavior_flow_loss': behavior_flow_loss,
            'behavior_distill_loss': behavior_distill_loss,
            'behavior_drift_loss': behavior_drift_loss,
            'bc_loss': bc_loss,
            'q_loss': q_loss,
            'q_loss_raw': q_loss_raw,
            'q_loss_scale': q_scale,
            'q': q.mean(),
            'step': self.step,
            'delta_t': jnp.sqrt(force_sq),
            'student_spread': spread,
            'bc_mse': mse,
            'alpha_mean': alpha.mean(),
            'guidance_enabled': (jnp.asarray(cfg['enable_guidance']) & use_guidance).astype(jnp.float32),
            'opd_neg_weight': cfg['opd_neg_weight'],
            'anchor_pos_weight': cfg['anchor_pos_weight'],
            'bc_coef': bc_coef,
            'drift_coef': drift_coef,
            'q_coef': q_coef,
            **{f'teacher/{k}': v for k, v in t_info.items()},
            **{f'drift/{k}': v for k, v in d_info.items()},
            **{f'behavior_drift/{k}': v for k, v in behavior_drift_info.items()},
        }
        return actor_loss, info

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        info = {}
        rng = rng if rng is not None else self.rng

        rng, actor_rng, critic_rng = jax.random.split(rng, 3)

        critic_loss, critic_info = self.critic_loss(batch, grad_params, critic_rng)
        for k, v in critic_info.items():
            info[f'critic/{k}'] = v

        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        for k, v in actor_info.items():
            info[f'actor/{k}'] = v

        loss = critic_loss + actor_loss
        return loss, info

    def target_update(self, network, module_name):
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params

    @jax.jit
    def update(self, batch):
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update(new_network, 'critic')
        self.target_update(new_network, 'actor')  # EMA student = teacher candidate source

        return self.replace(network=new_network, rng=new_rng, step=self.step + 1), info

    # ------------------------------------------------------------------ #
    # Sampling.                                                           #
    # ------------------------------------------------------------------ #
    def compute_behavior_actions(self, observations, noises):
        actions = noises
        for i in range(self.config['behavior_flow_steps']):
            t = jnp.full((*observations.shape[:-1], 1), i / self.config['behavior_flow_steps'])
            vels = self.network.select('actor_behavior_flow')(observations, actions, t)
            actions = actions + vels / self.config['behavior_flow_steps']
        return jnp.clip(actions, -1, 1)

    def _candidate_axis(self):
        return -len(self.config['ob_dims']) - 1

    def _repeat_observations_for_candidates(self, observations, num_candidates):
        axis = self._candidate_axis()
        return jnp.repeat(jnp.expand_dims(observations, axis=axis), num_candidates, axis=axis)

    def _behavior_candidates(self, observations, seed, num_candidates):
        prefix = observations.shape[: -len(self.config['ob_dims'])]
        z = jax.random.normal(seed, (*prefix, num_candidates, self.config['action_dim']))
        obs_rep = self._repeat_observations_for_candidates(observations, num_candidates)
        return self.compute_behavior_actions(obs_rep, z)

    def _select_best_by_critic(self, observations, candidates, critic_name='critic'):
        num_candidates = candidates.shape[-2]
        obs_rep = self._repeat_observations_for_candidates(observations, num_candidates)
        qs_ensemble = self.network.select(critic_name)(obs_rep, actions=candidates)
        if self.config['selection_q_agg'] == 'mean':
            qs = qs_ensemble.mean(axis=0)
        else:
            qs = qs_ensemble.min(axis=0)
        best = jnp.argmax(qs, axis=-1)
        return jnp.take_along_axis(candidates, best[..., None, None], axis=-2).squeeze(-2)

    def _policy_actions(self, observations, seed, alpha):
        z = jax.random.normal(
            seed,
            (*observations.shape[: -len(self.config['ob_dims'])], self.config['action_dim']),
        )
        a = jnp.full((*z.shape[:-1], 1), alpha)
        return self.network.select('actor')(observations, z, a)

    def _actor_candidates(self, observations, seed, num_candidates):
        prefix = observations.shape[: -len(self.config['ob_dims'])]
        z = jax.random.normal(seed, (*prefix, num_candidates, self.config['action_dim']))
        obs_rep = self._repeat_observations_for_candidates(observations, num_candidates)
        alpha = jnp.ones((*z.shape[:-1], 1))
        return jnp.clip(self.network.select('actor')(obs_rep, z, alpha), -1, 1)

    def _target_actions(self, observations, seed):
        source = self.config['target_action_source']
        if source == 'actor' and self.config['target_num_samples'] > 1:
            candidates = self._actor_candidates(observations, seed, self.config['target_num_samples'])
            return self._select_best_by_critic(observations, candidates, critic_name='target_critic')
        if source == 'behavior':
            candidates = self._behavior_candidates(observations, seed, self.config['target_num_samples'])
            return self._select_best_by_critic(observations, candidates, critic_name='target_critic')
        if source == 'mixed':
            rng_b, rng_a = jax.random.split(seed)
            behavior_candidates = self._behavior_candidates(
                observations, rng_b, self.config['target_num_samples']
            )
            actor_action = self._policy_actions(observations, rng_a, alpha=1.0)
            actor_candidate = jnp.expand_dims(jnp.clip(actor_action, -1, 1), axis=-2)
            candidates = jnp.concatenate([behavior_candidates, actor_candidate], axis=-2)
            return self._select_best_by_critic(observations, candidates, critic_name='target_critic')
        return self._policy_actions(observations, seed, alpha=1.0)

    @jax.jit
    def sample_actions(self, observations, seed=None, temperature=1.0):
        """1-NFE sampling. If guidance is enabled, the critic selects alpha
        among the trained set (one batched forward; zero manual choice)."""
        cfg = self.config
        if cfg['eval_action_source'] == 'behavior':
            candidates = self._behavior_candidates(observations, seed, cfg['eval_num_samples'])
            return self._select_best_by_critic(observations, candidates, critic_name='critic')

        if (not cfg['enable_guidance'] or not cfg['eval_alpha_select']) and cfg['eval_num_samples'] == 1:
            actions = self._policy_actions(observations, seed, alpha=1.0)
            return jnp.clip(actions, -1, 1)

        alpha_set = tuple(cfg['alpha_set']) if cfg['enable_guidance'] and cfg['eval_alpha_select'] else (1.0,)
        use_eval_alpha = self.step >= cfg['guidance_start_steps']
        num_samples = cfg['eval_num_samples']
        cands, qs = [], []
        idx = 0
        for alpha in alpha_set:
            for _ in range(num_samples):
                seed_i = jax.random.fold_in(seed, idx)
                a_i = jnp.clip(self._policy_actions(observations, seed_i, alpha=alpha), -1, 1)
                q_i_ensemble = self.network.select('critic')(observations, actions=a_i)
                if cfg['selection_q_agg'] == 'mean':
                    q_i = q_i_ensemble.mean(axis=0)
                else:
                    q_i = q_i_ensemble.min(axis=0)
                if alpha != 1.0:
                    q_i = jnp.where(use_eval_alpha, q_i, jnp.full_like(q_i, -1e9))
                cands.append(a_i)
                qs.append(q_i)
                idx += 1
        cands = jnp.stack(cands, axis=-2)  # [..., n_alpha, d]
        qs = jnp.stack(qs, axis=-1)  # [..., n_alpha]
        if cfg['eval_action_source'] == 'mixed':
            seed_i = jax.random.fold_in(seed, idx)
            behavior_cands = self._behavior_candidates(observations, seed_i, num_samples)
            obs_rep = self._repeat_observations_for_candidates(observations, num_samples)
            behavior_qs_ensemble = self.network.select('critic')(obs_rep, actions=behavior_cands)
            if cfg['selection_q_agg'] == 'mean':
                behavior_qs = behavior_qs_ensemble.mean(axis=0)
            else:
                behavior_qs = behavior_qs_ensemble.min(axis=0)
            cands = jnp.concatenate([behavior_cands, cands], axis=-2)
            qs = jnp.concatenate([behavior_qs, qs], axis=-1)
        best = jnp.argmax(qs, axis=-1)
        actions = jnp.take_along_axis(cands, best[..., None, None], axis=-2).squeeze(-2)
        return actions

    # ------------------------------------------------------------------ #
    # Construction.                                                       #
    # ------------------------------------------------------------------ #
    @classmethod
    def create(cls, seed, ex_observations, ex_actions, config):
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_alpha = ex_actions[..., :1]
        ob_dims = ex_observations.shape[1:]
        action_dim = ex_actions.shape[-1]

        encoders = dict()
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            encoders['critic'] = encoder_module()
            encoders['actor'] = encoder_module()
            encoders['actor_behavior_flow'] = encoder_module()

        critic_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=2,
            encoder=encoders.get('critic'),
        )
        # One-step generator G(s, z, alpha): reuse ActorVectorField with the
        # noise as "actions" input and alpha as the "times" conditioning.
        actor_def = ActorVectorField(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            layer_norm=config['actor_layer_norm'],
            encoder=encoders.get('actor'),
        )
        actor_behavior_flow_def = ActorVectorField(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            layer_norm=config['actor_layer_norm'],
            encoder=encoders.get('actor_behavior_flow'),
        )

        network_info = dict(
            critic=(critic_def, (ex_observations, ex_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, ex_actions)),
            actor=(actor_def, (ex_observations, ex_actions, ex_alpha)),
            target_actor=(copy.deepcopy(actor_def), (ex_observations, ex_actions, ex_alpha)),
            actor_behavior_flow=(actor_behavior_flow_def, (ex_observations, ex_actions, ex_alpha)),
        )
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(learning_rate=config['lr'])
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx)

        params = network.params
        params['modules_target_critic'] = params['modules_critic']
        params['modules_target_actor'] = params['modules_actor']

        config['ob_dims'] = ob_dims
        config['action_dim'] = action_dim
        return cls(rng, network=network, step=jnp.array(0, dtype=jnp.int32), config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name='opdrift',
            ob_dims=ml_collections.config_dict.placeholder(list),
            action_dim=ml_collections.config_dict.placeholder(int),
            lr=3e-4,                                # inherited (FQL)
            batch_size=256,                         # inherited (FQL)
            actor_hidden_dims=(512, 512, 512, 512),  # inherited (FQL)
            value_hidden_dims=(512, 512, 512, 512),  # inherited (FQL)
            layer_norm=True,                        # inherited (FQL)
            actor_layer_norm=False,                 # inherited (FQL)
            discount=0.99,                          # inherited (FQL; 0.995 for giant/humanoidmaze)
            tau=0.005,                              # inherited (FQL)
            q_agg='mean',                           # TD aggregation: copy FQL per-benchmark default
            # ---- OPDrift design constants (fixed by design) ----
            num_candidates=16,                      # N
            num_positives=4,                        # K  (budget B = log(N/K); pilot 3-point check)
            num_student=8,                          # M
            R_list=(0.02, 0.05, 0.2),               # official drift temperatures
            refine_bandwidth=0.2,                   # displacement = 0.2 * pool scale (largest kernel)
            alpha_set=(1.0, 1.5, 2.0),              # guidance conditioning set
            # ---- mechanism switches (ablation levels, not tuning) ----
            enable_refine=True,                     # S1 (L0: False, L1+: True)
            enable_guidance=True,                   # S2 (L0/L1: False, L2: True)
            opd_neg_weight=0.0,                     # fixed Y- weight when guidance is disabled
            eval_alpha_select=True,                 # critic-selected alpha at eval
            eval_num_samples=1,                      # best-of-N action samples at eval; 1 keeps original 1-NFE path
            anchor_pos_weight=1.0,                   # >1 strengthens dataset-anchor support in the drift teacher
            drift_coef=1.0,                           # drift loss multiplier
            drift_start_steps=0,                      # can delay drift until a behavior prior exists
            bc_coef=0.0,                             # explicit behavior-support fallback; default preserves tex algorithm
            bc_warmup_steps=0,                        # steps using bc_warmup_coef instead of bc_coef
            bc_warmup_coef=0.0,                       # strong early behavior support when enabled
            q_coef=0.0,                              # normalized actor Q guidance; default preserves tex algorithm
            q_start_steps=0,                          # can delay Q actor guidance until critic is less random
            actor_q_agg='min',                         # min | mean for actor Q loss
            refine_start_steps=0,                     # can delay refine to avoid same-critic early oversteer
            guidance_start_steps=0,                   # can delay negative guidance
            normalize_q_loss=True,                   # FQL-style scale invariance for q_coef sweeps
            teacher_candidate_source='actor',         # actor | behavior | mixed; default preserves tex algorithm
            teacher_include_anchor=True,              # OPDrift anchor in Y+; DFP-style disables and uses separate BC drift
            behavior_flow_coef=0.0,                   # optional FQL-style behavior flow matching
            behavior_distill_coef=0.0,                # optional one-step distillation to behavior flow
            behavior_drift_coef=0.0,                  # DFP-style drifting BC loss L_drift(D, pi)
            behavior_flow_steps=10,                   # Euler steps for behavior flow candidates
            target_action_source='actor',             # actor | behavior | mixed for TD target policy
            target_num_samples=4,                     # best-of-N support candidates for target_action_source
            eval_action_source='actor',               # actor | behavior | mixed for evaluation policy
            selection_q_agg='min',                     # min | mean for best-of-N target/eval candidate selection
            critic_action_reg_coef=0.0,                # ReBRAC-style TD target penalty vs. dataset next action
            encoder=ml_collections.config_dict.placeholder(str),
        )
    )
    return config
