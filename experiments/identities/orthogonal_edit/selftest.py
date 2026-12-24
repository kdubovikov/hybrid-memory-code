"""ZK3 selftest on random mock models (CPU, no weights): Part A pipeline runs, identity checks hold, the exact-null arms are inert, the read-matched arms match.  python experiments/identities/orthogonal_edit/selftest.py [mock-hybrid|mock-mamba2]"""
import sys
from pathlib import Path
import numpy as np, torch
from hybridmem import state_perturbation as Z4
from experiments.identities.orthogonal_edit import edit_components as L
from hybridmem import arch

name = sys.argv[1] if len(sys.argv) > 1 else "mock-hybrid"
torch.manual_seed(0)
V = 500
torch.set_grad_enabled(False)
hf = arch.mock(name, V, 0).float().eval()
if name == "mock-mamba2":
    for lay in hf.backbone.layers:
        lay.mixer.A_log.data.uniform_(-5, -2); lay.mixer.dt_bias.data.normal_()
if name == "mock-hybrid":
    for lay in hf.model.layers:
        if hasattr(lay, "linear_attn"):
            lay.linear_attn.A_log.data.uniform_(-5, -3)
    for prm in hf.parameters():
        if prm.dim() >= 2: prm.data.mul_(3.0)
desc = arch.describe(hf)
M = Z4.Model(hf, desc, "cpu")
names = L.arm_names(); ix = {k: i for i, k in enumerate(names)}
L.NW1 = 4
L.RK = 4
p, Tc = 40, 11
print('dk', [getattr(m_, 'head_k_dim', None) or getattr(m_, 'state_size', None) for m_ in hf.modules() if type(m_).__name__ in ('Qwen3_5GatedDeltaNet','Mamba2Mixer','Qwen3NextGatedDeltaNet')])
ida = torch.randint(5, V, (p + Tc,)); idb = torch.randint(5, V, (p + Tc,))
D = sorted(set(idb[1:p].tolist()) - set(ida.tolist()))
rest = sorted(set(range(5, V)) - set(D) - set(ida.tolist()) - set(idb.tolist()))
Rc = sorted(np.random.default_rng(0).choice(rest, size=len(D), replace=False).tolist())
gen = torch.Generator().manual_seed(1)
res, chk = L.run_pair(M, ida, idb, p, Tc, D, Rc, gen, names)
print(name, "Ls", M.Ls, "arms", len(names), "checks", {k: (v if isinstance(v, bool) else float(f"{v:.2g}")) for k, v in chk.items()})
assert chk["ok"], chk
kl, g2, muD = res["kl"], res["g2"], res["muD"]
Wn = L.NW1
def klw(a): return float(kl[ix[a], :Wn].mean())
for a_ in ("swapS", "raw_1", "rawspan_1", "rawnull_1", "span_1", "null_1", "rawr_1", "spanrm_1", "randF_1", "randrm_1", "rawnullS_1", "raw_0.125", "raw_4", "null_4", "rawnull_4"):
    gl = np.sqrt(g2[ix[a_]][:, :, 0].sum()); print(f"  {a_:12s} KL(W1) {klw(a_):9.3e}   G(W1) {gl:9.3e}   dmuD {float((muD[ix[a_], :Wn] - muD[0, :Wn]).mean()):+.4f}")
sw = klw("swapS")
assert klw("null_1") < 1e-4 * sw + 1e-9 and klw("rawnull_1") < 1e-4 * sw + 1e-9 and klw("null_4") < 1e-3 * sw + 1e-9, "null arms must be inert (exact algebra)"
assert float(kl[ix["zero"]].max()) < 1e-10
print("rawspan_1 KL / raw_1 KL", klw("rawspan_1") / klw("raw_1"))
print("selftest ok")
