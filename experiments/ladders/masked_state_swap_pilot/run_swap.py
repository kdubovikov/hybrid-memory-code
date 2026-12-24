"""pub37 ZJ3 driver.  Stages:
  screen : (unscored, <= 0.3 GPU-h in total) one job over several models: identity / plumbing checks, prior-known list over the whole fact pool,
           fact conditions vis_id / hid_id / vis_sw / hid_sw on CAL facts (gap 512), language continuation on 8 PILOT passages (hybridmem.text.reply_openings_pilot.PILOT_PREFIX)
           for vis_id / hid_id / hid_sw.  Writes screen_<tag>.json / .npz per model.
  facts  : scored.  Draw A or B: items = draw facts known by every model (known_all.json); all conditions at gaps 128 / 512 / 1,024.
  lang   : scored.  Draw A = shared-query half A (16 queries), draw B = half B; both directions fr>de, de>fr; visible / hidden x {id, sw, dist}.
Seeds >= 37300.  See [record ZJ3, not released] for the registration."""
from hybridmem import paths
import argparse, gc, json, sys, time
from pathlib import Path
import numpy as np
from hybridmem import softmax_ladder as J
from hybridmem import research_models as Z
from hybridmem import state_interpolation as W

SCREEN_CN = ["vis_id", "hid_id", "vis_sw", "hid_sw"]
SCREEN_LANG = ["vis_id", "hid_id", "hid_sw"]


def passages(which):
    import importlib.util
    def mod(p, n):
        s = importlib.util.spec_from_file_location(n, paths.REPO / p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
    qs = json.load(open(paths.DATA / "shared_prompts" / "queries.json"))["queries"]
    if which == "pilot":
        pp = mod("hybridmem/text/reply_openings_pilot.py", "zg2d").PILOT_PREFIX
        return [(f"p{i}", fr, de) for i, (fr, de) in enumerate(pp)]
    pf = mod("hybridmem/text/reply_openings_fr_de.py", "zf3").PREFIX
    return [(q["id"], pf[q["id"]][0], pf[q["id"]][1]) for q in qs if q["half"] == which]


def lang_stage(m, tok, lins, plist, ids, log, n=J.GEN_N, which=None, kind="lang"):
    """kind 'lang': passages (qid, fr, de), frozen language labeller; kind 'genre': passages (qid, code, prose), experiments.ladders.masked_state_swap_pilot.passages.genre_label."""
    from hybridmem import labelers as L
    from experiments.ladders.masked_state_swap_pilot import passages as DD
    names = ("fr", "de") if kind == "lang" else ("code", "prose")
    label = (lambda t: L.lang_label(t, 2)) if kind == "lang" else DD.genre_label
    seg2 = ids("\n\n")
    rows = []
    for (qid, fr, de) in plist:
        for (hl, dl, th, td) in ((names[0], names[1], fr, de), (names[1], names[0], de, fr)):
            outs = J.lang_conds(m, lins, ids(th), ids(td), seg2, n, which)
            rec = {"q": qid, "host": hl, "donor": dl, "conds": {}}
            for k, t in outs.items():
                txt = tok.decode(t)
                rec["conds"][k] = {"text": txt, "label": label(txt)}
            rows.append(rec)
        log(f"lang {qid}")
    return rows


def run_one(a, tag, out, log0, t0):
    import torch
    name = J.MODELS[tag][0]
    log = lambda s: log0(f"{tag} {s}")  # noqa: E731
    m, tok = Z.load(name)
    J.install_attend()
    ids = J.ids_fn(tok)
    mods = W.lin_modules(m); lins = sorted(mods)
    soft = [i for i, lay in enumerate(m.model.layers) if type(lay.attn).__name__ == "Attention"]
    conv = None
    for lay in m.model.layers:
        if hasattr(lay.attn, "q_conv1d"):
            conv = getattr(lay.attn.q_conv1d, "backend", "?")
            break
    meta = {"tag": tag, "model": name, "softmax_layers": soft, "n_linear": len(lins), "conv_backend": conv, "stage": a.stage, "draw": a.draw, "checks": {}}
    log(f"softmax layers {soft}, linear {len(lins)}, conv backend {conv}")
    F = J.pool_facts(); SP = J.split_pool(F)
    demos0 = J.known_demos(tok)
    mask = None
    if lins:
        mask, ns, rho_s, rho_all = J.slow_mask(m, mods, lins, tok, ids, SP["cal"], F, demos0)
        meta.update(n_slow=ns, rho_slow_mean=rho_s, rho_all_mean=rho_all)
    cn = J.CN_LIN if lins else J.CN_TF

    if a.stage == "screen":
        cn = [c for c in SCREEN_CN if lins or c in ("vis_id", "hid_id")]
        meta["conds"] = cn
        kn = J.known_filter(m, tok, ids, F, demos0)
        meta["known"] = kn
        log(f"prior-known {len(kn)} / {len(F)}")
        kset = set(kn)
        cal = [f for f in SP["cal"] if (f[0], f[1]) in kset][:8]
        rd = np.random.default_rng(J.SEED + 90)
        demos = W.demo_texts(tok, rd)
        LG, DN, D0, chks = [], [], [], []
        for ii, f in enumerate(cal):
            it = J.build_item(tok, ids, F, f, np.random.default_rng(J.SEED + 9000 + ii), demos, [512])
            if it is None:
                continue
            lg, dn, d0, chk, sc = J.facts_item(m, mods, lins, mask, it, ii, [512], cn, J.SEED + 9500 + ii)
            if ii < 4:
                plain = Z.last_logits(m, torch.cat([it["seg1_h"], it["seg2"][512]], 1))
                seg = lg[0, cn.index("vis_id")]
                chk["plain_vs_seg"] = float(abs((plain[it["ci"]] - plain[it["ti"]]) - (seg[0] - seg[1])))
            LG.append(lg); DN.append(dn); D0.append(d0); chks.append(chk)
        meta["checks"]["items"] = chks
        meta["screen_subjects"] = [f[1] for f in cal]
        np.savez(out / f"screen_{tag}.npz", LG=np.array(LG), DN=np.array(DN), D0=np.array(D0))
        meta["lang_rows"] = lang_stage(m, tok, lins, passages("pilot"), ids, log, which=SCREEN_LANG)
        meta["elapsed_s"] = time.time() - t0
        json.dump(meta, open(out / f"screen_{tag}.json", "w"), indent=1)
        log("done")
        del m; gc.collect(); torch.cuda.empty_cache()
        return

    meta["conds"] = cn
    di = {"A": 0, "B": 1}[a.draw]
    if "facts" in a.stage.split("+"):
        allk = json.load(open(a.known))
        ok = {tuple(x) for x in allk["all_known"]}
        facts = [f for f in SP[a.draw] if (f[0], f[1]) in ok][: a.nmax]
        log(f"draw {a.draw}: {len(facts)} items (known by every model)")
        assert len(facts) >= 16, len(facts)
        rd = np.random.default_rng(J.SEED + 100 * (di + 1))
        demos = W.demo_texts(tok, rd)
        LG, DN, D0, chks, used, SCs = [], [], [], [], [], []
        for ii, f in enumerate(facts):
            it = J.build_item(tok, ids, F, f, np.random.default_rng(J.SEED + 1000 * (di + 1) + ii), demos, J.GAPS)
            assert it is not None, f
            lg, dn, d0, chk, sc = J.facts_item(m, mods, lins, mask, it, ii, J.GAPS, cn, J.SEED + 5000 * (di + 1) + ii)
            if ii < 6:
                for g in J.GAPS:
                    plain = Z.last_logits(m, torch.cat([it["seg1_h"], it["seg2"][g]], 1))
                    seg = lg[J.GAPS.index(g), cn.index("vis_id")]
                    chk["plain_vs_seg"] = max(chk.get("plain_vs_seg", 0.0), float(abs((plain[it["ci"]] - plain[it["ti"]]) - (seg[0] - seg[1]))))
            LG.append(lg); DN.append(dn); D0.append(d0); chks.append(chk); SCs.append(sc)
            used.append({k: it[k] for k in ("subject", "rel", "true", "cf", "dist_subject", "dist_ans")})
            if ii % 8 == 0:
                log(f"item {ii}/{len(facts)}")
        pv = max(c["plain_vs_seg"] for c in chks if "plain_vs_seg" in c)
        meta["checks"].update(plain_vs_seg_max=pv, lam1_max=max(c["lam1"] for c in chks) if lins else None,
                              hid_vs_vis_max=max(c["hid_vs_vis"] for c in chks), empty_hide_max=max(c["empty_hide"] for c in chks))
        log(f"checks {meta['checks']}")
        assert pv < 0.25, pv
        if lins:
            assert meta["checks"]["lam1_max"] < 0.05, meta["checks"]
        if not soft:                                       # pure model: hiding is a no-op by construction
            assert meta["checks"]["hid_vs_vis_max"] < 1e-3, meta["checks"]
        meta.update(items=used, gaps=J.GAPS, lg_fields=J.LG_FIELDS, n_items=len(facts), elapsed_s=time.time() - t0)
        np.savez(out / f"facts_{tag}_{a.draw}.npz", LG=np.array(LG), DN=np.array(DN), D0=np.array(D0), SC=np.array(SCs))
        json.dump(meta, open(out / f"facts_{tag}_{a.draw}.json", "w"), indent=1)
    for kind in ("lang", "genre"):
        if kind in a.stage.split("+"):
            meta = dict(meta); meta["stage"] = kind
            from experiments.ladders.masked_state_swap_pilot import passages as DD
            pl = passages(a.draw) if kind == "lang" else DD.passages_genre(a.draw)
            rows = lang_stage(m, tok, lins, pl, ids, log, kind=kind)
            meta.update(lang_rows=rows, n_queries=len(pl), elapsed_s=time.time() - t0)
            json.dump(meta, open(out / f"{kind}_{tag}_{a.draw}.json", "w"), indent=1)
    log("done")
    del m; gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None); ap.add_argument("--tag", required=True, help="one tag, or comma-separated tags (screen only)")
    ap.add_argument("--stage", required=True, choices=["screen", "facts", "lang", "genre", "facts+lang", "facts+genre"])
    ap.add_argument("--draw", default="A"); ap.add_argument("--out", default="results/masked_state_swap_pilot")
    ap.add_argument("--known", default="results/masked_state_swap_pilot/known_all.json"); ap.add_argument("--nmax", type=int, default=32)
    a = ap.parse_args()
    import torch
    torch.set_grad_enabled(False)
    t0 = time.time()
    log0 = lambda s: print(f"[zj3 {a.stage} {time.time()-t0:.0f}s] {s}", flush=True)  # noqa: E731
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tags = a.tag.split(",")
    if a.stage != "screen":
        assert len(tags) == 1
    if a.stage == "screen":
        log0(f"attend selftest {J.attend_selftest()}")
    for tag in tags:
        run_one(a, tag, out, log0, t0)
