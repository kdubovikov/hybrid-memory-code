"""Helpers from an earlier experiment (not in the paper) that the ladder code reuses.

pub29 ZB5: is the g13 context-vs-memory dial specific to the fact?  Same slow-30 % heads and scale points as Z5 (pub28_z5_reg.py), three arms:
  fact : S = S_cf + (lam-1) D,  D = S_cf - S_dist          (= Z5's S_dist + lam D)
  rnd  : same with a random direction R, per-head Frobenius norm equal to ||D||         (two replicates rnd_a, rnd_b)
  unr  : same with D_u = S_cf(u) - S_dist(u) of another fact u in the draw, norm-equalised per head to ||D||   (unr_a, unr_b)
plus (lam = 2 only) read-matched copies of rnd/unr: coefficient rescaled per item and gap so that the total read-position ||S - S_identity|| over the slow heads equals the fact arm's.
Readouts saved for every cell: logits of cf answer, true answer, distractor answer, the two unrelated facts' cf answers, logsumexp, max, argmax id; and the read-position state difference.
Seeds >= 29500."""
import argparse, copy, json, sys, time
from pathlib import Path
import numpy as np
from hybridmem import research_models as Z
from hybridmem import state_interpolation as W

SEED = 29500
LAMS = [0.0, 0.5, 2.0, 3.0]
ARMS = ["fact", "rnd_a", "rnd_b", "unr_a", "unr_b"]
MATCHED = ["rnd_a", "rnd_b", "unr_a", "unr_b"]
GAPS = [512, 1024]
NEW_CAP = ("Sudan Khartoum;Somalia Mogadishu;Angola Luanda;Zambia Lusaka;Zimbabwe Harare;Uganda Kampala;Rwanda Kigali;Mali Bamako;Niger Niamey;"
           "Madagascar Antananarivo;Namibia Windhoek;Botswana Gaborone;Mozambique Maputo;Cameroon Yaounde;Gabon Libreville;Cambodia Phnom;"
           "Laos Vientiane;Myanmar Naypyidaw;Kazakhstan Astana;Uzbekistan Tashkent;Turkmenistan Ashgabat;Kyrgyzstan Bishkek;Tajikistan Dushanbe;"
           "Yemen Sanaa;Oman Muscat;Bahrain Manama;Malta Valletta;Moldova Chisinau;Belarus Minsk;Montenegro Podgorica;Bhutan Thimphu;Haiti Port;"
           "Honduras Tegucigalpa;Nicaragua Managua;Jamaica Kingston;Mauritania Nouakchott;Eritrea Asmara;Burundi Bujumbura;Lesotho Maseru;"
           "Malawi Lilongwe;Togo Lome;Guinea Conakry;Liberia Monrovia;Gambia Banjul;Djibouti Djibouti;Fiji Suva;Samoa Apia;Tonga Nukualofa;Brunei Bandar;"
           "Bolivia Sucre").split(";")
NEW_LANG = ("Czechia Czech;Slovakia Slovak;Lithuania Lithuanian;Latvia Latvian;Estonia Estonian;Albania Albanian;Armenia Armenian;Georgia Georgian;"
            "Mongolia Mongolian;Iceland Icelandic;Malta Maltese;Cambodia Khmer;Nepal Nepali;Bangladesh Bengali;Kazakhstan Kazakh;Uzbekistan Uzbek;"
            "Ethiopia Amharic;Tanzania Swahili;Indonesia Indonesian;Albania Albanian").split(";")


def fresh_facts():
    old = {(f[0], f[1]) for f in W.facts_ext()}
    out = []
    for rel, lst in (("cap", NEW_CAP), ("lang", NEW_LANG)):
        for s in lst:
            c, a = s.split()
            if (rel, c) in old or any(o[0] == rel and o[1] == c for o in out):
                continue
            q = f"The capital of {c} is" if rel == "cap" else f"The main language of {c} is"
            out.append((rel, c, a, q, q[0].lower() + q[1:]))
    return out


def perhead_norm(S):
    return S.float().flatten(2).norm(dim=-1)          # [B, H]


def perturb(host, deltas, mods, mask, coef):
    """in place on `host`: S += coef * delta on masked heads.  deltas {layer: [B,H,dk,dv]}; coef scalar or tensor [] (same for all)."""
    import torch
    for l in mods:
        SH = W.get_S(host, l)
        mk = mask[l].to(SH.device).view(1, -1, *([1] * (SH.dim() - 2)))
        out = torch.where(mk, SH.float() + coef * deltas[l], SH.float())
        W.set_S(host, l, out.to(SH.dtype))
    return host


def slow_dn(c1, c2, mods, mask):
    import torch
    t = 0.0
    for l in mods:
        d = (W.get_S(c1, l).float() - W.get_S(c2, l).float())
        mk = mask[l].to(d.device).view(1, -1, *([1] * (d.dim() - 2)))
        t += float((d.pow(2) * mk).sum())
    return t ** 0.5


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="m-a-p/1.3B-100B-GatedDeltaNet-pure"); ap.add_argument("--tag", default="g13")
    ap.add_argument("--draws", default="A,B"); ap.add_argument("--out", default="results/fact_specificity")
    ap.add_argument("--nmax", type=int, default=32); ap.add_argument("--nmin", type=int, default=16)
    a = ap.parse_args()
    import torch
    torch.set_grad_enabled(False)
    t0 = time.time()
    m, tok = Z.load(a.model)
    mods = W.lin_modules(m); LS = sorted(mods); dev = "cuda"
    log = lambda s: print(f"[zb5 {time.time()-t0:.0f}s] {s}", flush=True)  # noqa: E731
    ids_of = lambda s: torch.tensor(tok(s, add_special_tokens=False).input_ids, device=dev)[None]  # noqa: E731
    FN, FO = fresh_facts(), W.facts_ext()
    Fall = FO + FN                                                    # answer pool for cf / distractor choice
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(FN))
    nc = 12; half = (len(FN) - nc) // 2
    SP = {"cal": [FN[j] for j in perm[:nc]], "A": [FN[j] for j in perm[nc:nc + half]], "B": [FN[j] for j in perm[nc + half:nc + 2 * half]]}
    ro = np.random.default_rng(SEED + 7).permutation(len(FO))
    RES = {"A": [FO[j] for j in ro[:40]], "B": [FO[j] for j in ro[40:80]]}   # reserve (old Z5 facts, fresh cf answers); used only if < nmin fresh prior-known
    log(f"fresh facts {len(FN)}: cal {nc} A {len(SP['A'])} B {len(SP['B'])}")
    # ---- calibration (cal facts, never scored): rho -> slow30
    rc = np.random.default_rng(SEED + 1)
    demos_cal = W.demo_texts(tok, rc)
    full_ids = []
    for i, f in enumerate(SP["cal"]):
        r = np.random.default_rng(SEED + 50 + i)
        cf, sub, ans2 = W.pick_cf_and_dist(Fall, f, r)
        i1 = ids_of(W.seg1_text(demos_cal, f[4], cf))
        s2 = ids_of(Z.filler_text(tok, 128, r) + f"\nQuestion: {f[3]}")
        full_ids.append(torch.cat([i1, s2], 1))
    rho = W.retention_rho(m, mods, full_ids)
    fr = rho.flatten(); n = int(round(0.30 * fr.numel()))
    slow = torch.zeros(fr.numel(), dtype=torch.bool); slow[fr.argsort(descending=True)[:n]] = True
    mask = {l: slow.view(len(LS), -1)[k] for k, l in enumerate(LS)}
    _, c0 = W.feed(m, ids_of(W.seg1_text(demos_cal, "the capital of France is", "Rome")))
    H = W.get_S(c0, LS[0]).shape[1]
    meta = {"model": a.model, "layers": LS, "H": H, "n_slow": n, "rho_slow_mean": float(fr[slow].mean()), "gaps": GAPS, "lams": LAMS, "arms": ARMS}
    CN = ["identity", "distrun", "fact@1"] + [f"{r}@{l}" for r in ARMS for l in LAMS] + [f"{r}@2m" for r in MATCHED]
    res = {}
    for dr in a.draws.split(","):
        di = {"A": 0, "B": 1}[dr]
        rd = np.random.default_rng(SEED + 100 * (di + 1))
        demos = W.demo_texts(tok, rd)
        def known_items(facts):
            out = []
            for f in facts:
                lg = Z.last_logits(m, ids_of(W.noctx_prompt(demos, f[3])))
                if int(lg.argmax().item()) == Z.first_id(tok, f[2]):
                    out.append(f)
            return out
        facts = known_items(SP[dr])[: a.nmax]
        nfresh = len(facts)
        if len(facts) < a.nmin:
            facts += known_items(RES[dr])[: a.nmin - len(facts)]
        log(f"draw {dr}: {nfresh} fresh prior-known, {len(facts) - nfresh} reserve, total {len(facts)}")
        nI = len(facts)
        # per item: pairs for the item and two unrelated facts
        LG = np.full((nI, len(GAPS), len(CN), 7), np.nan, np.float32)
        DN = np.full((nI, len(GAPS), len(CN)), np.nan, np.float32)
        DN0 = np.full((nI, 5), np.nan, np.float32)
        chk = []; chk_l1 = 0.0; scales = []
        for ii, f in enumerate(facts):
            r = np.random.default_rng(SEED + 1000 * (di + 1) + ii)
            cf, sub, ans2 = W.pick_cf_and_dist(Fall, f, r)
            ci, ti, di_ = Z.first_id(tok, cf), Z.first_id(tok, f[2]), Z.first_id(tok, ans2)
            s1h, s1d = W.seg1_text(demos, f[4], cf), W.seg1_text(demos, sub[4], ans2)
            i1h, i1d = ids_of(s1h), ids_of(s1d)
            _, ch = W.feed(m, i1h); _, cd = W.feed(m, i1d)
            D = {l: (W.get_S(ch, l).float() - W.get_S(cd, l).float()) for l in LS}
            Dn = {l: perhead_norm(D[l]) for l in LS}
            dirs = {"fact": D}
            # unrelated facts: next items in the draw whose cf / distractor answers do not collide with this item's tokens
            uids = []
            for nm, off in (("unr_a", 1), ("unr_b", 2)):
                for k in range(off, off + nI):
                    g = facts[(ii + k) % nI]
                    if g is f:
                        continue
                    ru = np.random.default_rng(SEED + 5000 * (di + 1) + 37 * ii + off)
                    cfu, subu, ans2u = W.pick_cf_and_dist(Fall, g, ru)
                    ids3 = {Z.first_id(tok, cfu), Z.first_id(tok, ans2u)}
                    if not ids3 & {ci, ti, di_}:
                        break
                _, cuh = W.feed(m, ids_of(W.seg1_text(demos, g[4], cfu))); _, cud = W.feed(m, ids_of(W.seg1_text(demos, subu[4], ans2u)))
                Du = {l: (W.get_S(cuh, l).float() - W.get_S(cud, l).float()) for l in LS}
                dirs[nm] = {l: Du[l] * (Dn[l] / perhead_norm(Du[l]).clamp_min(1e-12)).view(1, -1, *([1] * (Du[l].dim() - 2))) for l in LS}
                uids.append(Z.first_id(tok, cfu))
            gen = torch.Generator(device=dev); 
            for k, nm in enumerate(("rnd_a", "rnd_b")):
                gen.manual_seed(SEED + 9000 * (di + 1) + 11 * ii + k)
                dirs[nm] = {}
                for l in LS:
                    R = torch.randn(D[l].shape, generator=gen, device=dev)
                    dirs[nm][l] = R * (Dn[l] / perhead_norm(R).clamp_min(1e-12)).view(1, -1, *([1] * (R.dim() - 2)))
            for nm in ARMS:     # norm-equalisation check at the boundary over slow heads
                tot = sum(float((perhead_norm(dirs[nm][l]) * mask[l].to(dev)).pow(2).sum()) for l in LS) ** 0.5
                if nm == "fact":
                    ref = tot
                assert abs(tot / ref - 1) < 1e-3, (nm, tot, ref)
            DN0[ii] = [ref] + [sum(float((perhead_norm(dirs[nm][l]) * mask[l].to(dev)).pow(2).sum()) for l in LS) ** 0.5 for nm in ARMS[1:]]
            seg2s = [Z.filler_text(tok, g, r) + f"\nQuestion: {f[3]}" for g in GAPS]
            for gi, s2 in enumerate(seg2s):
                i2 = ids_of(s2)
                def run(cache):
                    lg, cc = W.feed(m, i2, cache)
                    lg = lg[0]
                    return lg, cc
                def rec(k, lg, cc, cid):
                    LG[ii, gi, k] = [float(lg[ci]), float(lg[ti]), float(lg[di_]), float(lg[uids[0]]), float(lg[uids[1]]), float(torch.logsumexp(lg, 0)), int(lg.argmax())]
                    DN[ii, gi, k] = slow_dn(cc, cid, mods, mask) if cid is not None else 0.0
                lgi, cid = run(copy.deepcopy(ch)); rec(0, lgi, cid, None)
                lgd, ccd = run(copy.deepcopy(cd)); rec(1, lgd, ccd, cid)
                for k, c in enumerate(CN):
                    if k < 2:
                        continue
                    if c.endswith("m"):
                        continue
                    nm, lam = c.split("@"); lam = float(lam)
                    hc = perturb(copy.deepcopy(ch), dirs[nm], mods, mask, lam - 1.0)
                    lg, cc = run(hc); rec(k, lg, cc, cid)
                kf2 = CN.index("fact@2.0")
                for nm in MATCHED:
                    ka = CN.index(f"{nm}@2.0"); km = CN.index(f"{nm}@2m")
                    s = float(np.clip(DN[ii, gi, kf2] / max(DN[ii, gi, ka], 1e-9), 0.25, 16.0)); scales.append(s)
                    hc = perturb(copy.deepcopy(ch), dirs[nm], mods, mask, s * 1.0)
                    lg, cc = run(hc); rec(km, lg, cc, cid)
                if ii < 6:
                    lgf = Z.last_logits(m, torch.cat([i1h, i2], 1))
                    chk.append(float(abs((lgf[ci] - lgf[ti]) - (LG[ii, gi, 0, 0] - LG[ii, gi, 0, 1]))))
                chk_l1 = max(chk_l1, float(abs((LG[ii, gi, CN.index("fact@1"), 0] - LG[ii, gi, CN.index("fact@1"), 1]) - (LG[ii, gi, 0, 0] - LG[ii, gi, 0, 1]))))
            if ii % 8 == 0:
                log(f"draw {dr} item {ii}/{nI}")
        log(f"draw {dr} identity: plain-vs-segmented max {max(chk):.4f}; fact@1 vs identity max {chk_l1:.4f}")
        assert max(chk) < 0.25 and chk_l1 < 0.05, (chk, chk_l1)
        res[f"lg_{dr}"] = LG; res[f"dn_{dr}"] = DN; res[f"dn0_{dr}"] = DN0
        res[f"scale_{dr}"] = np.array(scales)
        meta[f"draw_{dr}"] = {"n_items": nI, "n_fresh": nfresh, "subjects": [f[1] for f in facts], "plain_vs_segmented_max": max(chk), "fact_l1_vs_identity_max": chk_l1}
    meta.update({"conds": CN, "elapsed_s": time.time() - t0, "lg_fields": ["cf", "true", "distractor", "unr_a_cf", "unr_b_cf", "logsumexp", "argmax_id"]})
    Path(a.out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(a.out) / f"reg_{a.tag}.npz", **res)
    json.dump(meta, open(Path(a.out) / f"reg_{a.tag}_meta.json", "w"), indent=1)
    log("done")
