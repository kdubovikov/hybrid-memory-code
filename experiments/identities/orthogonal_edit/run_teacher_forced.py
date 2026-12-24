"""ZK3 Part A (wave 38, teacher-forced; Qwen3.5-4B, Olmo-Hybrid-7B, pure Gated DeltaNet 1.3B, Mamba2 1.3B): constructive state writes placed along the adjoint query span, in its
exact null space, or raw, against the topic readout of a donor passage.  Registration: [record ZK3, not released] (Part A).
usage: experiments/identities/orthogonal_edit/run_teacher_forced.py --model M --tag q4b|olmo|g13|m2 --draw dev|d1|d2 --out DIR [--n N] [--p 256] [--Tc 64]
Per pair (host article A, donor article B; Wikipedia, `pub32_ze2_data/wiki_ze2.json`): pass 1 = rows [A, B] record the state of every linear layer after p tokens and the
q, k, g, beta of the host run (-> adjoint queries of the readout positions p .. p+n-1, n = Tc - 1); `build_layer` constructs every arm's write; pass 2 = one batch of rows that all carry
text A, state writes at p, hidden states -> topic-class mass readouts.  Output DIR/{tag}_{draw}.npz and .meta.json (saved every 4 pairs).  Cluster (or CPU mock for tests)."""
import argparse, json, random, sys, time
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--draw", required=True, choices=["dev", "d1", "d2"])
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--p", type=int, default=256)
ap.add_argument("--Tc", type=int, default=64)
ap.add_argument("--data", default="data/wikipedia/passive_decay_documents.json")
a = ap.parse_args()
import torch  # noqa: E402
torch.set_grad_enabled(False)
from hybridmem import state_perturbation as Z4  # noqa: E402
from experiments.identities.orthogonal_edit import edit_components as L  # noqa: E402

SEED0 = {"dev": 38310, "d1": 38311, "d2": 38312}[a.draw]
NPAIR = a.n or {"dev": 4, "d1": 32, "d2": 32}[a.draw]
p, Tc = a.p, a.Tc
T = p + Tc
n = Tc - 1
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
t00 = time.time()
log = lambda s: print(f"[zk3 tf {a.tag}/{a.draw} {time.time() - t00:.0f}s] {s}", flush=True)  # noqa: E731
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok, hf, desc, M, info = L.load_model(a.model)
Ls = M.Ls
log(f"model {a.model} family {M.family} layers {desc.L} linear {len(Ls)} softmax {M.soft} fla {info['fla_conv']}")
names = L.arm_names()
ix = {k: i for i, k in enumerate(names)}
R = len(names)

WIKI = json.load(open(a.data))
pool = list(range(16, len(WIKI)))
random.Random(38300).shuffle(pool)
if a.draw == "dev":
    PAIRS = [(i, i + 8) for i in range(NPAIR)]
elif a.draw == "d1":
    PAIRS = [(pool[i], pool[32 + i]) for i in range(NPAIR)]
else:
    PAIRS = [(pool[64 + i], pool[96 + i]) for i in range(NPAIR)]
assert len({x for pr in PAIRS for x in pr}) == 2 * len(PAIRS)
bos = tok.bos_token_id if tok.bos_token_id is not None else tok.convert_tokens_to_ids("<|endoftext|>")
cnt = L.corpus_counts(tok, WIKI)
special = list(getattr(tok, "all_special_ids", []))


def ids_of(art):
    enc = tok(art["text"], add_special_tokens=False)["input_ids"]
    assert len(enc) >= T - 1, len(enc)
    return torch.tensor([bos] + enc[:T - 1])


meta = dict(model=a.model, tag=a.tag, draw=a.draw, p=p, Tc=Tc, n=n, npair=NPAIR, family=M.family, kinds=M.kind, Ls=Ls, soft=M.soft, arms=names, doses=L.DOSES, doses_b=L.DOSES_B,
            rk=L.RK, nw1=L.NW1, tau2=L.TAU2, cap=L.CAP, seed0=SEED0, pairs=[], checks=[], times=[], dsize=[], skipped=[])
store = {k: [] for k in ("muD", "muR", "nll", "kl", "g2", "x2", "fro2", "null_frac", "rank", "rank1", "cap")}
gen = torch.Generator(device=dev).manual_seed(SEED0)


def save():
    np.savez_compressed(out / f"{a.tag}_{a.draw}.npz", **{k: np.stack(v) for k, v in store.items() if v})
    json.dump(meta, open(out / f"{a.tag}_{a.draw}.meta.json", "w"))


if a.draw == "dev" and info["fla_conv"]:
    meta["parity"] = L.parity(M, hf, info, ids_of(WIKI[0])[:256][None])
    log(f"parity {meta['parity']}")
bad = 0
for ni, (ia_, ib_) in enumerate(PAIRS):
    t0 = time.time()
    ida, idb = ids_of(WIKI[ia_]), ids_of(WIKI[ib_])
    rng = np.random.default_rng(SEED0 * 1000 + ni)
    D, Rc = L.class_sets(cnt, ida, idb, p, rng, special=special)
    if len(D) < 20 or len(Rc) < len(D):
        meta["skipped"].append([ia_, ib_, len(D)])
        log(f"pair {ni} ({ia_},{ib_}) SKIPPED: |D| = {len(D)}")
        continue
    r_, chk = L.run_pair(M, ida, idb, p, Tc, D, Rc, gen, names)
    ok = chk["ok"]
    bad += 0 if ok else 1
    for k in store:
        store[k].append(r_[k])
    muD, muR, kl = r_["muD"], r_["muR"], r_["kl"]
    meta["pairs"].append([ia_, ib_]); meta["checks"].append(chk); meta["times"].append(time.time() - t0); meta["dsize"].append(len(D))
    kls = kl
    log(f"pair {ni} ({ia_},{ib_}) ok={ok} |D|={len(D)} {time.time() - t0:.1f}s  KL[:{L.NW1}] swapS {kls[ix['swapS'], :L.NW1].mean():.3f} null_1 {kls[ix['null_1'], :L.NW1].mean():.2e} "
        f"rawnull_1 {kls[ix['rawnull_1'], :L.NW1].mean():.2e}  dD(swapS) {(muD[ix['swapS'], :L.NW1] - muD[0, :L.NW1]).mean():+.3f} dR {(muR[ix['swapS'], :L.NW1] - muR[0, :L.NW1]).mean():+.3f}  "
        + json.dumps({k: float(f"{v:.2g}") for k, v in chk.items() if k != "ok"}))
    if dev == "cuda":
        torch.cuda.empty_cache()
    if (ni + 1) % 4 == 0:
        save()
meta["n_bad"] = bad
meta["sec"] = round(time.time() - t00)
save()
log(f"done: {len(store['muD'])} pairs scored, {len(meta['skipped'])} skipped, {bad} failing identity checks; total {time.time() - t00:.0f}s")
if a.draw == "dev":
    assert bad == 0, "identity checks failed on dev"
