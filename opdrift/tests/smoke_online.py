"""Smoke test for the online OPDrift agent (no env needed)."""
from pathlib import Path
import sys, types
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "online"))
from model.drift_torch import drift_loss
from model.algo_opdrift import OPDriftAC

torch.manual_seed(0); np.random.seed(0)

# --- 1. drift loss properties -------------------------------------------
B, M, K, d = 4, 8, 4, 6
gen = torch.randn(B, M, d, requires_grad=True)
pos_far = gen.detach() + 2.0          # positives far away -> large drift
pos_same = gen.detach().clone()       # positives == own samples -> equilibrium
l_far, i_far = drift_loss(gen, pos_far)
l_same, i_same = drift_loss(gen, pos_same)
# NOTE: the training loss value is ~O(1) by construction (per-temperature RMS
# normalization in the official stack). Distance-to-equilibrium is measured by
# the PRE-normalization force norms info['loss_R'].
f_far = sum(float(i_far[f"loss_{R}"]) for R in (0.02, 0.05, 0.2))
f_same = sum(float(i_same[f"loss_{R}"]) for R in (0.02, 0.05, 0.2))
print(f"pre-norm force: far={f_far:.5f}  same={f_same:.5f}")
assert f_far > 5 * f_same, "equilibrium property violated"
l_far.mean().backward()
assert torch.isfinite(gen.grad).all(), "non-finite grads"
print("[1] drift loss: equilibrium + finite grads OK")

# --- 2. guided negatives push away ---------------------------------------
gen2 = torch.zeros(B, M, d) + 0.1 * torch.randn(B, M, d)
neg = torch.zeros(B, K, d) + 0.05 * torch.randn(B, K, d)   # negatives at origin
pos = torch.ones(B, K, d)                                   # positives at 1
w = torch.full((B, K), 2.0)
l_g, info = drift_loss(gen2.requires_grad_(True), pos, fixed_neg=neg, weight_neg=w)
assert torch.isfinite(l_g).all()
print(f"[2] guidance branch runs, scale={float(info['scale']):.3f}")

# --- 3. full agent update with dummy batch --------------------------------
class FakeSpace:
    shape = (d,)
    high = np.ones(d, dtype=np.float32)
    low = -np.ones(d, dtype=np.float32)

args = types.SimpleNamespace(gamma=0.99, device=0, cuda=torch.cuda.is_available(),
                             hidden_size=128, lr=3e-4,
                             enable_refine=True, enable_guidance=True)
agent = OPDriftAC(num_inputs=17, action_space=FakeSpace(), args=args)

class FakeMemory:
    def sample(self, bs):
        return (np.random.randn(bs, 17).astype(np.float32),
                np.random.uniform(-1, 1, (bs, d)).astype(np.float32),
                np.random.randn(bs).astype(np.float32),
                np.random.randn(bs, 17).astype(np.float32),
                np.ones(bs, dtype=np.float32))

logs = agent.update_parameters(FakeMemory(), 32, 0)
print("[3] one full update:", {k: round(v, 4) for k, v in logs.items()})
for _ in range(5):
    logs = agent.update_parameters(FakeMemory(), 32, 0)
assert np.isfinite(logs["loss/actor_drift"]) and np.isfinite(logs["loss/critic"])

a = agent.select_action(np.random.randn(17).astype(np.float32), evaluate=True)
assert a.shape == (d,) and np.isfinite(a).all() and (np.abs(a) <= 1.0001).all()
print(f"[4] select_action (critic-chosen alpha) OK, a[:3]={np.round(a[:3],3)}")
print("ALL SMOKE TESTS PASSED")
