"""pub40 ZM2 driver (audit E2): does the lookup / policy regime split of late-block state swaps hold across architectures, and does it need gated MLPs or instruction tuning?
Registration: [record ZM2, not released].  Cluster only.  fp32, TF32 off, fla kernels (causal-conv for the hybrids and DeltaNet / GDN; fused_recurrent for the pure fla models), batch 1.
For every unit (a host and a donor token sequence that end in the same tokens; hybridmem.late_block_swap_units) the host and the donor prefixes (all but the last token) are run once; then, for every arm, the
host cache is copied, the recurrent state S of a set of recurrent layers is replaced by the donor's (S_host + lam * (S_donor - S_host); lam = 1 is the donor's S), and the single last token is
fed.  Only S is replaced (conv windows and softmax KV stay the host's, as in ZL1 arm N).  Arms (`N0` = nothing frozen):
  host, host_rep (S of every layer := the host's own S: a no-op), full (all recurrent layers), b1 / b2 / b3 (thirds of the recurrent layers, b3 = the late block), singles s1..sN,
  b3_d and late singles s*_d at the small dose lam = 1/8 (the linearisation check), donor_own (the donor sequence's own last-token read; not a swap).
  `N2` (models with a gated MLP only): the gate pre-activation of every MLP is replaced by the value recorded in the host pass (so act(gate) is frozen at the host's value, up_proj and down_proj live):
  N2:host_rep, N2:full, N2:b3, N2:singles of the late block.
Raw readouts per arm (hybridmem.late_block_swap_analysis.push turns them into the donor-ward margins M and yL):
  lang  : [lm_fr, lm_de, lm_en, ml_fr, ml_de, ml_en]   class log-mass (S sets of hybridmem.language_classes) and class mean logit
  topic : [lm x 10, ml x 10]
  list  : [logit(donor next item), logit(host next item), lse, argmax]
  fact  : [logit(true answer), logit(cf answer), lse, argmax]
Modes: screen (pilot units, arms host / host_rep / full / b1 / b2 / b3 / donor_own, plus N2 host_rep / b3 on the first 8 units; unscored; b1 / b2 added by Addendum 1) and main (draws d1 / d2, all arms).
Identity checks (asserted after the arrays are saved): segmented host read = one-shot forward (first 3 units, < 0.25); host_rep = host (< 1e-4); N2:host_rep = host (< 1e-3) and the gate hook fired
n_mlp times per N2 forward; pure models without a short conv: full swap = the donor's own read (< 0.05, lang / fact / topic units; positions aligned for RetNet)."""
import argparse, copy, gc, json, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
from hybridmem import late_block_swap_units as D
from hybridmem import language_classes as CLS
from hybridmem import research_models as Z5
from hybridmem import state_interpolation as W

DOSE = 0.125
MODELS = {   # tag -> (hf name or loader key, kind, short conv, align positions)
    "gla": ("gla0", "zl3", False, False), "hgrn": ("hgrn0", "zl3", False, False), "ret": ("ret0", "zl3", False, True),
    "dn": ("m-a-p/1.3B-100B-DeltaNet-pure", "fla", True, False), "gdn": ("m-a-p/1.3B-100B-GatedDeltaNet-pure", "fla", True, False),
    "mamba": ("AntonV/mamba2-1.3b-hf", "mamba", True, False),
    "olmo_b": ("allenai/Olmo-Hybrid-7B", "hyb", True, False), "olmo_s": ("allenai/Olmo-Hybrid-Instruct-SFT-7B", "hyb", True, False),
    "q4b": ("Qwen/Qwen3.5-4B-Base", "hyb", True, False), "q4c": ("Qwen/Qwen3.5-4B", "hyb", True, False),
}
GATE = {"mode": "off", "rec": {}, "n": 0}


def load(tag):
    name, kind, conv, align = MODELS[tag]
    if kind == "zl3":
        from hybridmem import masked_swap_diagonal as L3
        m, tok, soft, lins, rep = L3.load_model(name)
        assert not soft
        return m, tok, list(lins), True
    if kind == "fla":
        from hybridmem import masked_swap as K
        m, tok = Z5.load(name)
        lins = sorted(K.lin_modules2(m))
        assert len(lins) == 24, lins
        return m, tok, lins, True
    if kind == "mamba":
        m, tok = Z5.load(name)
        lins = sorted(W.lin_modules(m))
        assert len(lins) >= 24, lins
        return m, tok, lins, True
    from hybridmem import hybrid_cache as L35
    fam = L35.family(name)
    L35.install(fam, "fla")
    m, tok = L35.load(name)
    return m, tok, L35.lin_layers(m), False


def install_gate_hooks(m):
    mods = [(n, mod) for n, mod in m.named_modules() if n.endswith("mlp.gate_proj")]
    for n, mod in mods:
        def hk(mod_, inp, out, n=n):
            if GATE["mode"] == "rec":
                GATE["rec"][n] = out.detach().clone()
            elif GATE["mode"] == "rep":
                GATE["n"] += 1
                return GATE["rec"][n]
        mod.register_forward_hook(hk)
    return len(mods)


def make_arms(lins, has_mlp, minimal=False):
    """list of (key, layers, lam, cond); lam 'rep' = own S (no-op)."""
    th = [tuple(int(x) for x in a) for a in np.array_split(np.array(lins), 3)]
    late = th[2]
    arms = [("N0:host", (), 0.0, "N0"), ("N0:host_rep", tuple(lins), "rep", "N0"), ("N0:full", tuple(lins), 1.0, "N0"), ("N0:b3", late, 1.0, "N0")]
    if has_mlp:
        arms += [("N2:host_rep", tuple(lins), "rep", "N2"), ("N2:b3", late, 1.0, "N2")]
    arms += [("N0:b1", th[0], 1.0, "N0"), ("N0:b2", th[1], 1.0, "N0")]       # Addendum 1: b1 / b2 are also in the screen arms (the locus-block rule)
    if minimal:
        return arms
    arms += [(f"N0:s{i + 1}", (l,), 1.0, "N0") for i, l in enumerate(lins)]
    arms += [("N0:b3_d", late, DOSE, "N0")] + [(f"N0:s{lins.index(l) + 1}_d", (l,), DOSE, "N0") for l in late]
    if has_mlp:
        arms += [("N2:full", tuple(lins), 1.0, "N2")] + [(f"N2:s{lins.index(l) + 1}", (l,), 1.0, "N2") for l in late]
    return arms


def raw_readout(u, lg, IDX, TIDX):
    k = u["kind"]
    lz = torch.logsumexp(lg, -1)
    if k == "lang":
        lm = [float(torch.logsumexp(lg[IDX["S"][L]], -1) - lz) for L in ("fr", "de", "en")]
        ml = [float(lg[IDX["S"][L]].mean()) for L in ("fr", "de", "en")]
        return lm + ml
    if k == "topic":
        lm = [float(torch.logsumexp(lg[t], -1) - lz) for t in TIDX]
        ml = [float(lg[t].mean()) for t in TIDX]
        return lm + ml
    if k == "list":
        return [float(lg[u["t_don"]]), float(lg[u["t_host"]]), float(lz), float(lg.argmax())]
    if k == "fact":
        return [float(lg[u["ti"]]), float(lg[u["ci"]]), float(lz), float(lg.argmax())]
    raise ValueError(k)


def feed1(m, tid, cache):
    with torch.no_grad():
        lg, _ = W.feed(m, tid, cache)
    return lg[0].float()


def run_unit(m, u, arms, lins, IDX, TIDX, n_gate, align_pos, pad, nbos, plain=False, n2_limit=None):
    host, donor = u["host"], u["donor"]
    ph = pd = 0
    if align_pos:
        host, donor, ph, pd = D.align(host, donor, pad, nbos)
    dev = "cuda"
    th, td = torch.tensor([host[:-1]], device=dev), torch.tensor([donor[:-1]], device=dev)
    lh, ld = torch.tensor([[host[-1]]], device=dev), torch.tensor([[donor[-1]]], device=dev)
    with torch.no_grad():
        ch = W.feed(m, th)[1]
        cd = W.feed(m, td)[1]
    Sh = {l: W.get_S(ch, l).float().clone() for l in lins}
    Sd = {l: W.get_S(cd, l).float().clone() for l in lins}
    res = {}
    GATE["mode"] = "off"
    for key, layers, lam, cond in arms:
        if cond == "N2" and n2_limit is not None and n2_limit <= 0:
            continue
        c = copy.deepcopy(ch)
        for l in layers:
            new = Sh[l].clone() if lam == "rep" else (Sd[l].clone() if lam == 1.0 else Sh[l] + lam * (Sd[l] - Sh[l]))
            W.set_S(c, l, new.to(W.get_S(c, l).dtype))
        GATE["mode"] = "rec" if key == "N0:host" else ("rep" if cond == "N2" else "off")
        GATE["n"] = 0
        lg = feed1(m, lh, c)
        if cond == "N2":
            assert GATE["n"] == n_gate, (key, GATE["n"], n_gate)
        GATE["mode"] = "off"
        res[key] = raw_readout(u, lg, IDX, TIDX)
    GATE["mode"] = "off"
    res["donor_own"] = raw_readout(u, feed1(m, ld, copy.deepcopy(cd)), IDX, TIDX)
    if plain:
        with torch.no_grad():
            o = m(input_ids=torch.tensor([host], device=dev), use_cache=False)
        res["plain_host"] = raw_readout(u, o.logits[0, -1].float(), IDX, TIDX)
    return res, (ph, pd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=list(MODELS))
    ap.add_argument("--mode", required=True, choices=["screen", "main"])
    ap.add_argument("--draw", default="d1", choices=["d1", "d2"])
    ap.add_argument("--vars", default="lang,list,fact,topic")
    ap.add_argument("--out", required=True)
    ap.add_argument("--nmax", type=int, default=0, help="limit units per variable (debug)")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    log = lambda s: print(f"[zm2 {a.tag} {a.mode}/{a.draw} {time.time() - t0:.0f}s] {s}", flush=True)   # noqa: E731
    m, tok, lins, pure = load(a.tag)
    name, kind, conv, align_pos = MODELS[a.tag]
    n_gate = install_gate_hooks(m)
    has_mlp = n_gate > 0
    nbos = len(D.bos_of(tok))
    pad = D.pad_ids(tok)
    log(f"loaded {name}: {len(lins)} recurrent layers, pure={pure}, conv={conv}, gate_proj modules={n_gate}, bos={nbos}, GPU {torch.cuda.get_device_name(0)}")
    CL = CLS.build(tok)
    IDX = CLS.to_tensors(CL, "cuda")
    from hybridmem import masked_swap as K
    cls = K.class_ids(tok)
    TIDX = [torch.tensor(cls[t], device="cuda") for t in __import__("hybridmem.text.topic_paragraphs", fromlist=["TOPICS"]).TOPICS]
    which = "pilot" if a.mode == "screen" else a.draw
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    R = {"tag": a.tag, "model": name, "mode": a.mode, "draw": which, "n_lin": len(lins), "lins": lins, "pure": pure, "conv": conv, "has_mlp": has_mlp, "n_gate": n_gate, "dose": DOSE,
         "align": align_pos, "cls_sizes": CL["diag"]["sizes"], "vars": {}, "t_load_s": time.time() - t0}
    arms = make_arms(lins, has_mlp, minimal=(a.mode == "screen"))
    R["arm_keys"] = [x[0] for x in arms] + ["donor_own"]
    vars_ = a.vars.split(",")
    for v in vars_:
        if v == "fact" and not pure:
            log("fact arm: pure models only (the fact line is visible to the softmax layers of a hybrid); skipped")
            continue
        units = D.BUILD[v](which, tok)
        if a.nmax:
            units = units[: a.nmax]
        log(f"{v}: {len(units)} units, {len(arms)} arms")
        recs, chk = [], {"seg_vs_plain": 0.0, "host_rep": 0.0, "n2_host_rep": 0.0, "full_vs_donor": None}
        for j, u in enumerate(units):
            res, pads = run_unit(m, u, arms, lins, IDX, TIDX, n_gate, align_pos, pad, nbos, plain=(j < 3),
                                 n2_limit=(1 if (a.mode != "screen" or j < 8) else 0))
            if "plain_host" in res:
                chk["seg_vs_plain"] = max(chk["seg_vs_plain"], float(np.abs(np.array(res["plain_host"]) - np.array(res["N0:host"])).max()))
            chk["host_rep"] = max(chk["host_rep"], float(np.abs(np.array(res["N0:host_rep"]) - np.array(res["N0:host"])).max()))
            if "N2:host_rep" in res:
                chk["n2_host_rep"] = max(chk["n2_host_rep"], float(np.abs(np.array(res["N2:host_rep"]) - np.array(res["N0:host"])).max()))
            if pure and not conv and u["kind"] in ("lang", "fact", "topic"):
                d_ = float(np.abs(np.array(res["N0:full"]) - np.array(res["donor_own"])).max())
                chk["full_vs_donor"] = d_ if chk["full_vs_donor"] is None else max(chk["full_vs_donor"], d_)
            meta = {k: u[k] for k in u if k not in ("host", "donor")}
            meta.update(pads=pads, n_host=len(u["host"]), n_donor=len(u["donor"]))
            recs.append(dict(meta=meta, raw=res))
            if j % 16 == 0:
                log(f"{v} unit {j}/{len(units)}")
        R["vars"][v] = {"units": recs, "checks": chk}
        out.write_text(json.dumps(R))            # arrays are saved before any assertion
        assert chk["seg_vs_plain"] < 0.25, (v, chk)
        assert chk["host_rep"] < 1e-4, (v, chk)
        assert chk["n2_host_rep"] < 1e-3, (v, chk)
        if chk["full_vs_donor"] is not None:
            assert chk["full_vs_donor"] < 0.05, (v, chk)
        log(f"{v} done; checks {chk}")
    R["t_total_s"] = time.time() - t0
    out.write_text(json.dumps(R))
    log("done")
    del m
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
