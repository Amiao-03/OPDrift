"""Smoke test for the offline/O2O OPDrift JAX agent (no ogbench/env needed).

Uses random observations/actions. `distrax` (imported at the top of FQL's
networks.py for the Gaussian baselines) is stubbed -- OPDrift only uses
ActorVectorField and Value, neither of which touches distrax.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "offline_o2o"))

import jax
import numpy as np
from agents.opdrift import OPDriftAgent, get_config

np.random.seed(0)
B, obs_dim, act_dim = 64, 17, 6


def mk_batch():
    return {
        "observations": np.random.randn(B, obs_dim).astype(np.float32),
        "actions": np.random.uniform(-1, 1, (B, act_dim)).astype(np.float32),
        "rewards": np.random.randn(B).astype(np.float32),
        "next_observations": np.random.randn(B, obs_dim).astype(np.float32),
        "masks": np.ones(B, dtype=np.float32),
        "terminals": np.zeros(B, dtype=np.float32),
    }


for level, (refine, guide) in [("L0", (False, False)),
                               ("L1", (True, False)),
                               ("L2", (True, True))]:
    cfg = get_config()
    cfg["enable_refine"], cfg["enable_guidance"] = refine, guide
    cfg["q_agg"] = "min"
    ex = mk_batch()
    agent = OPDriftAgent.create(0, ex["observations"], ex["actions"], cfg)

    info = None
    for _ in range(6):
        agent, info = agent.update(mk_batch())
    al = float(info["actor/actor_loss"]); cl = float(info["critic/critic_loss"])
    dt = float(info["actor/delta_t"])
    assert np.isfinite(al) and np.isfinite(cl), f"{level}: non-finite loss"
    assert dt >= 0, f"{level}: bad delta_t"

    a = np.asarray(agent.sample_actions(ex["observations"], seed=jax.random.PRNGKey(1)))
    assert a.shape == (B, act_dim) and np.isfinite(a).all() and (np.abs(a) <= 1.0001).all()

    extra = f" refine_accept={float(info['actor/teacher/refine_accept_rate']):.2f}" if refine else ""
    print(f"[{level}] actor={al:.4f} critic={cl:.3f} delta_t={dt:.4f} "
          f"anchor_adv={float(info['actor/teacher/pool_adv_anchor']):.4f}{extra} sample OK")

print("ALL JAX SMOKE TESTS PASSED")
