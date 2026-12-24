"""ZJ4 driver (cluster): python experiments/identities/passive_decay/run.py --model M --tag {q4b,q9b,g13,m2,gh31} --draw {dev,d1,d2} --out DIR
Loads the model in fp32 (TF32 off; Qwen3.5: fla triton causal conv via hybridmem.state_swap.install('fla') and the fla chunk rule through the HF dispatcher; g13 / hybrids: fla native layers, fused-recurrent
kernels as arch.load sets them; Mamba2: HF torch scan and conv, as in ZE2), builds host/donor pairs of Wikipedia articles (pub32_ze2 data), and for every pair calls hybridmem.state_perturbation.run_pair.
Writes DIR/{tag}_{draw}.npz and DIR/{tag}_{draw}.meta.json (saved every 6 pairs).  Registration: [record ZJ4, not released]."""
import argparse, json, random, sys, time
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--draw", required=True, choices=["dev", "d1", "d2"])
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=0, help="override number of pairs (0 = registered: dev 8, d1/d2 36)")
ap.add_argument("--p", type=int, default=384)
ap.add_argument("--Tc", type=int, default=512)
ap.add_argument("--data", default="data/wikipedia/passive_decay_documents.json")
ap.add_argument("--no-parity", action="store_true")
a = ap.parse_args()
import torch  # noqa: E402
torch.set_grad_enabled(False)
from hybridmem import state_perturbation as Z  # noqa: E402
from hybridmem import arch  # noqa: E402

SEED0 = {"dev": 37400, "d1": 37410, "d2": 37420}[a.draw]
NPAIR = a.n or {"dev": 8, "d1": 36, "d2": 36}[a.draw]
T = a.p + a.Tc
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
t00 = time.time()
log = lambda s: print(f"[zj4 {a.tag}/{a.draw} {time.time() - t00:.0f}s] {s}", flush=True)  # noqa: E731

# ------------------------------------------------------------------------------------------------ model
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
tok, hf = arch.load(a.model, torch.float32)
hf = hf.to("cuda").eval()
try:
    desc = arch.describe(hf, tok)
except AttributeError:         # Olmo-Hybrid: arch.describe expects `out_proj` on the linear layers (it is `o_proj`); the lab is not edited, the fields this thread needs are built here (Addendum 6)
    from types import SimpleNamespace
    lays = hf.model.layers
    desc = SimpleNamespace(family="hf_linear", base=hf.model, L=len(lays),
                           kind=["delta" if hasattr(l, "linear_attn") else "softmax" for l in lays],
                           mixer=[l.linear_attn if hasattr(l, "linear_attn") else l.self_attn for l in lays])
fla_conv = False
if desc.family == "hf_linear":
    lmod = sys.modules[type(next(l for l in hf.model.layers if hasattr(l, "linear_attn")).linear_attn).__module__]
    if lmod.__name__.endswith("qwen3_5.modeling_qwen3_5"):
        from hybridmem import state_swap as Z3
    else:                      # Olmo-Hybrid: the same installer pattern as hybridmem.state_swap.install, on the model's own module (Addendum 4)
        import functools

        def _unwrap(f):
            while getattr(f, "__wrapped__", None) is not None:
                f = f.__wrapped__
            return f

        class Z3:
            CALLS = {"conv_fn": 0, "chunk": 0}
            REF = dict(fn=lmod.causal_conv1d_fn, chunk=lmod.torch_chunk_gated_delta_rule)
            TORCH = dict(fn=_unwrap(lmod.causal_conv1d_fn), chunk=_unwrap(lmod.torch_chunk_gated_delta_rule))

            @staticmethod
            def install(mode):
                if mode == "torch":
                    lmod.causal_conv1d_fn, lmod.torch_chunk_gated_delta_rule = Z3.TORCH["fn"], Z3.TORCH["chunk"]
                    return
                from fla.modules.causal_conv1d import causal_conv1d as fc

                def conv_fn(hidden_states, weight, bias=None, activation=None, **kw):
                    Z3.CALLS["conv_fn"] += 1
                    y, _ = fc(hidden_states.transpose(1, 2).contiguous(), weight, bias, activation=activation)
                    return y.transpose(1, 2).contiguous()

                def counted(f):
                    @functools.wraps(f)
                    def g(*a, **k):
                        Z3.CALLS["chunk"] += 1
                        return f(*a, **k)
                    return g
                lmod.causal_conv1d_fn = conv_fn
                lmod.torch_chunk_gated_delta_rule = counted(Z3.REF["chunk"])
    fla_conv = True
M = Z.Model(hf, desc, "cuda")
log(f"model {a.model} family {M.family} layers {desc.L} linear {len(M.Ls)} softmax {M.soft} rows {M.rows}")

# ------------------------------------------------------------------------------------------------ parity of the kernels (Qwen3.5: fla conv + chunk vs the HF torch reference), recorded, unscored
meta = dict(model=a.model, tag=a.tag, draw=a.draw, p=a.p, Tc=a.Tc, npair=NPAIR, family=M.family, kinds=M.kind, Ls=M.Ls, soft=M.soft, rows=M.rows, pairs=[q[0] for q in M.pairs],
            windows=Z.WINDOWS, metrics=Z.METRICS, seed0=SEED0, parity=None, checks=[], pairs_idx=[], times=[], reset_at=Z.RESET_AT)
WIKI = json.load(open(a.data))
pool = list(range(16, len(WIKI)))
random.Random(37400).shuffle(pool)
if a.draw == "dev":
    PAIRS = [(i, i + 8) for i in range(NPAIR)]
elif a.draw == "d1":
    PAIRS = [(pool[i], pool[36 + i]) for i in range(NPAIR)]
else:
    PAIRS = [(pool[72 + i], pool[108 + i]) for i in range(NPAIR)]
assert len({x for pr in PAIRS for x in pr}) == 2 * len(PAIRS)
bos = tok.bos_token_id if tok.bos_token_id is not None else tok.convert_tokens_to_ids("<|endoftext|>")


def ids_of(art):
    enc = tok(art["text"], add_special_tokens=False)["input_ids"]
    assert len(enc) >= T - 1, len(enc)
    return torch.tensor([bos] + enc[:T - 1])


if fla_conv and not a.no_parity and a.draw == "dev":
    ia = ids_of(WIKI[0])[:256][None].cuda()
    res = {}
    for mode in ("torch", "fla"):
        Z3.install(mode)
        for k in Z3.CALLS: Z3.CALLS[k] = 0
        h = hf.model(input_ids=ia, use_cache=False).last_hidden_state
        res[mode] = (h, dict(Z3.CALLS))
    ref, fl = res["torch"][0], res["fla"][0]
    lg = lambda h: torch.nn.functional.linear(h[0, 32:].float(), M.lm_w.float())  # noqa: E731
    meta["parity"] = dict(hidden_rel=((fl - ref).norm() / ref.norm()).item(), argmax_agree=(lg(fl).argmax(-1) == lg(ref).argmax(-1)).float().mean().item(),
                          calls_fla=res["fla"][1], calls_torch=res["torch"][1])
    log(f"parity {meta['parity']}")
    assert meta["parity"]["calls_fla"]["conv_fn"] > 0 and meta["parity"]["argmax_agree"] >= 0.99, meta["parity"]
if fla_conv:
    Z3.install("fla")


def save(partial=True):
    arrs = {k: np.stack(v) for k, v in store.items() if v}
    np.savez_compressed(out / f"{a.tag}_{a.draw}.npz", **arrs)
    json.dump(meta, open(out / f"{a.tag}_{a.draw}.meta.json", "w"))


store = {k: [] for k in ("win", "nll", "ent", "mar", "kl", "hid", "nlflag", "seflag")}
gen = torch.Generator(device="cuda").manual_seed(SEED0)
cl = (M.Ls[1], M.Ls[len(M.Ls) // 2])                      # layers on which the passive-identity recursion is also run
bad = 0
for n, (ia_, ib_) in enumerate(PAIRS):
    t0 = time.time()
    ida, idb = ids_of(WIKI[ia_]), ids_of(WIKI[ib_])
    r = Z.run_pair(M, ida, idb, a.p, gen, check_layers=cl if n < 2 or a.draw == "dev" else ())
    c = r["checks"]
    ok = (c["prefix_same_a"] < 1e-4 and c["prefix_same_b"] < 1e-4 and c["state_pre_equal"] < 1e-4
          and c["replay_vs_kernel_o_max"] < 2e-2 and (c["passive_identity_max"] is None or c["passive_identity_max"] < 1e-3)
          and (not M.hybrid or c["patch_effective"] > 0))
    # layer-0 identity (lowest linear layer): measured read-side error == passive for the swap and rand arms
    mi = {m: i for i, m in enumerate(Z.METRICS)}
    pn = [q[0] for q in M.pairs]
    for arm in ("swap", "rand"):
        w = r["win"][0, :8, :, :, pn.index(arm)].sum(1)           # [window, metric]
        ok &= bool(np.all(np.abs(w[:, mi["M2"]] - w[:, mi["P2"]]) <= 1e-3 * w[:, mi["P2"]] + 1e-12))
    c["ok"] = bool(ok)
    bad += 0 if ok else 1
    meta.setdefault("spectrum", []).append([k_ for k_ in r["kcheck"] if "spectrum" in k_])
    meta["checks"].append(c); meta["pairs_idx"].append([ia_, ib_]); meta["times"].append(time.time() - t0)
    for k in ("win", "nll", "ent", "mar", "kl", "hid"):
        store[k].append(r[k])
    toks = [tok.decode([int(t)]) for t in ida[a.p:T - 1].tolist()]
    store["nlflag"].append(np.array(["\n" in s for s in toks]))
    store["seflag"].append(np.array([s.rstrip().endswith((".", "!", "?")) and "\n" not in s for s in toks]))
    log(f"pair {n} ({ia_},{ib_}) ok={ok} {time.time() - t0:.1f}s checks " + json.dumps({k: (None if v is None or isinstance(v, bool) else float(f'{v:.2g}')) for k, v in c.items() if k != 'ok'}))
    if (n + 1) % 6 == 0:
        save()
save()
meta["n_bad"] = bad
save()
log(f"done: {len(PAIRS)} pairs, {bad} failing identity checks; total {time.time() - t00:.0f}s")
if a.draw == "dev":
    assert bad == 0, "identity checks failed on dev"
