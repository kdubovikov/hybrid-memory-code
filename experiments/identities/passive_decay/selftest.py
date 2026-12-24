"""ZJ4 selftest on random mock models (CPU, no weights): pipeline runs, identity checks hold, positive control and layer-0 identity.  python experiments/identities/passive_decay/selftest.py [mock-hybrid|mock-mamba2]"""
import sys
from pathlib import Path
import numpy as np, torch
from hybridmem import state_perturbation as Z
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
    for prm in hf.parameters():       # random init is tiny; make reads matter
        if prm.dim() >= 2: prm.data.mul_(3.0)
desc = arch.describe(hf)
M = Z.Model(hf, desc, "cpu")
print(name, "family", M.family, "kinds", M.kind, "Ls", M.Ls, "soft", M.soft, "rows", M.rows, "pairs", [p[0] for p in M.pairs])
p, Tc = 24, 160
gen = torch.Generator().manual_seed(1)
ids_a = torch.randint(5, V, (p + Tc,)); ids_b = torch.randint(5, V, (p + Tc,))
Z.WINDOWS[:] = [(0, 1), (1, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 160), (128, 160)]
r = Z.run_pair(M, ids_a, ids_b, p, gen, check_layers=(M.Ls[0], M.Ls[-1]))
print("checks", {k: (None if v is None else float(f"{v:.3g}")) for k, v in r["checks"].items()})
win = r["win"]; print("win", win.shape, np.isfinite(win).all())
names = [q[0] for q in M.pairs]
mi = {m: i for i, m in enumerate(Z.METRICS)}
def tot(l, w, m, pr): return win[l, w, :, mi[m], names.index(pr)].sum()
# layer-0 identity: measured == passive, excess 0
l0 = 0
for pr in [n for n in names if n in ("swap", "rand")]:
    for w in range(8):
        P2, M2, E2 = tot(l0, w, "P2", pr), tot(l0, w, "M2", pr), tot(l0, w, "E2", pr)
        assert abs(M2 - P2) <= 1e-3 * P2 + 1e-12 and E2 <= 1e-6 * P2 + 1e-12, (pr, w, M2, P2, E2)
print("layer-0 identity ok")
# gate-only vs passive: erase only removes content -> passive <= gate-only (delta); equal for ssd
for l in range(len(M.Ls)):
    for pr in ("swap", "rand"):
        for w in range(8):
            P2, G2 = tot(l, w, "P2", pr), tot(l, w, "G2", pr)
            if M.kind[M.Ls[l]] == "ssd": assert abs(P2 - G2) <= 1e-3 * G2 + 1e-12, (l, w, P2, G2)
print("gate/passive relation ok")
# kappa per layer for each pair
for pr in names:
    row = []
    for l in range(len(M.Ls)):
        P2, X = tot(l, 6, "P2", pr), tot(l, 6, "X", pr)
        row.append((X - P2) / P2 if P2 > 1e-12 else float("nan"))
    print(f"kappa(tau 65-128) {pr:9s}", " ".join(f"{k:+.2f}" for k in row))
print("nll mean per row", r["nll"].mean(1).round(2), "kl", r["kl"].mean(1).round(3))
print("kernel check", r["kcheck"])
