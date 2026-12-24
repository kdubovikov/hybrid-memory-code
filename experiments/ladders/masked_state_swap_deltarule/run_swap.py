"""pub38 ZK4 driver.  Stages:
  screen : (unscored, <= 0.3 GPU-h in total) plumbing checks, prior-known list over the fact pool, 8 calibration facts (gap 512) and 8 topic pairs (gaps 0 / 128) on the screen paragraphs.
           Writes screen_<tag>.json / .npz.
  run    : scored.  Draw A or B: the facts arm (items = the draw's facts known by every model of the family) and the topic arm (16 passage pairs x 2 directions), all conditions.
Seeds >= 38400.  See [record ZK4, not released] for the registration."""
import argparse, gc, json, sys, time
from pathlib import Path
import numpy as np
from hybridmem import masked_swap as K
from hybridmem.text import topic_paragraphs as TD
from hybridmem import softmax_ladder as J
from hybridmem import research_models as Z
from hybridmem import state_interpolation as W

OUT = "results/masked_state_swap_deltarule"


def load_model(tag):
    import torch
    name = K.MODELS[tag][0]
    m, tok = Z.load(name)
    soft = K.install_attend(m)
    mods = K.lin_modules2(m); lins = sorted(mods)
    conv = None
    for lay in m.model.layers:
        if hasattr(lay.attn, "q_conv1d"):
            conv = getattr(lay.attn.q_conv1d, "backend", "?")
            break
    assert len(lins) + len(soft) == 24, (len(lins), soft)
    assert len(soft) == K.MODELS[tag][1], (tag, soft)
    return m, tok, soft, lins, conv


def facts_items(tok, ids, F, SP, draw, known, nmax, items_seed, gaps=None):
    di = {"A": 0, "B": 1, "cal": 2}[draw]
    ok = {tuple(x) for x in known}
    facts = [f for f in SP[draw] if (f[0], f[1]) in ok][:nmax]
    demos = W.demo_texts(tok, np.random.default_rng(K.SEED + 100 * (di + 1)))
    its = []
    for ii, f in enumerate(facts):
        it = J.build_item(tok, ids, F, f, np.random.default_rng(items_seed + 1000 * (di + 1) + ii), demos, gaps or K.GAPS_F)
        assert it is not None, f
        its.append(it)
    return facts, its


def plain_check_fact(m, it, LG, cn, gaps, key="vis_id"):
    import torch
    mx = 0.0
    for gi, g in enumerate(gaps):
        plain = Z.last_logits(m, torch.cat([it["seg1_h"], it["seg2"][g]], 1))
        seg = LG[gi, cn.index(key)]
        mx = max(mx, float(abs((plain[it["ci"]] - plain[it["ti"]]) - (seg[0] - seg[1]))))
    return mx


def plain_check_topic(m, it, LG, cn, gaps, cls, key="vis_id"):
    import torch
    mx = 0.0
    for gi, g in enumerate(gaps):
        plain = Z.last_logits(m, torch.cat([it["seg1_h"], it["seg2"][g]], 1))
        v = np.array(K.readout_topic(plain, cls))
        mx = max(mx, float(np.abs(v - LG[gi, cn.index(key)]).max()))
    return mx


def run_arm_facts(m, tok, ids, lins, soft, F, SP, draw, known, nmax, cfgs, gaps, seed0, log, nplain=6):
    di = {"A": 0, "B": 1, "cal": 2}[draw]
    facts, its = facts_items(tok, ids, F, SP, draw, known, nmax, K.SEED)
    cn = K.cond_names(cfgs)
    LG, DN, SC, D0, chks = [], [], [], [], []
    for ii, it in enumerate(its):
        lg, dn, sc, d0, chk = K.cond_item(m, lins, it, gaps, cfgs, seed0 + 5000 * (di + 1) + ii, K.readout_fact)
        if ii < nplain:
            chk["plain_vs_seg"] = plain_check_fact(m, it, lg, cn, gaps)
        LG.append(lg); DN.append(dn); SC.append(sc); D0.append(d0); chks.append(chk)
        if ii % 8 == 0:
            log(f"facts item {ii}/{len(its)}")
    used = [{k: it[k] for k in ("subject", "rel", "true", "cf", "dist_subject", "dist_ans")} for it in its]
    return dict(LG=np.array(LG), DN=np.array(DN), SC=np.array(SC), D0=np.array(D0)), chks, used, cn


def run_arm_topic(m, tok, ids, lins, soft, which, cfgs, gaps, seed0, log, nplain=4, nmax=None):
    cls = K.class_ids(tok)
    cn = K.cond_names(cfgs)
    di = {"A": 0, "B": 1, "S": 2}[which]
    rows = K.topic_rows(which)[:nmax]
    LG, DN, SC, D0, chks, meta = [], [], [], [], [], []
    for j, (rid, pid, host, donor) in enumerate(rows):
        rng = np.random.default_rng(seed0 + 3000 * (di + 1) + j // 2)       # both directions of a pair share the filler
        it = K.build_topic_item(tok, ids, host, donor, rng, gaps)
        lg, dn, sc, d0, chk = K.cond_item(m, lins, it, gaps, cfgs, seed0 + 7000 * (di + 1) + j, lambda l, i_: K.readout_topic(l, cls))
        if j < nplain:
            chk["plain_vs_seg"] = plain_check_topic(m, it, lg, cn, gaps, cls)
        LG.append(lg); DN.append(dn); SC.append(sc); D0.append(d0); chks.append(chk)
        meta.append(dict(row=rid, pair=pid, host=host[0], donor=donor[0], host_para=host[1], donor_para=donor[1], host_idx=it["host_idx"], donor_idx=it["donor_idx"]))
        if j % 8 == 0:
            log(f"topic row {j}/{len(rows)}")
    return dict(LG=np.array(LG), DN=np.array(DN), SC=np.array(SC), D0=np.array(D0)), chks, meta, cn, cls


def subset_checks(m, it, soft, gaps=(128,)):
    """layer-subset plumbing: hiding in every softmax layer through the subset path equals the all-layer path; an empty subset equals no hiding; one-layer subsets lie in between (reported)."""
    out = {}
    if not soft:
        return out
    g = gaps[0]
    ch = W.feed(m, it["seg1_h"])[1]
    hh = [it["hid_h"]]
    a = K.run_seg2(m, ch, it["seg2"][g], hh, None)[0]
    b = K.run_seg2(m, ch, it["seg2"][g], hh, tuple(soft))[0]
    c = K.run_seg2(m, ch, it["seg2"][g], hh, ())[0]
    d = K.run_seg2(m, ch, it["seg2"][g], [], None)[0]
    out["subset_all_vs_all"] = float((a - b).abs().max())
    out["empty_subset_vs_visible"] = float((c - d).abs().max())
    out["hide_changes_logits"] = float((a - d).abs().max())
    assert out["subset_all_vs_all"] < 1e-5 and out["empty_subset_vs_visible"] < 1e-5 and out["hide_changes_logits"] > 1e-3, out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="one tag, or comma-separated tags (screen)")
    ap.add_argument("--stage", required=True, choices=["screen", "run"])
    ap.add_argument("--draw", default="A"); ap.add_argument("--out", default=OUT)
    ap.add_argument("--arms", default="facts,topic"); ap.add_argument("--nmax", type=int, default=32)
    ap.add_argument("--known-dn", default=OUT + "/known_dn.json"); ap.add_argument("--known-gdn", default="results/masked_state_swap_pilot/known_all.json")
    ap.add_argument("--no-placement", action="store_true")
    a = ap.parse_args()
    import torch
    torch.set_grad_enabled(False)
    t0 = time.time()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log0 = lambda s: print(f"[zk4 {a.stage} {time.time()-t0:.0f}s] {s}", flush=True)  # noqa: E731
    tags = a.tag.split(",")
    if a.stage == "run":
        assert len(tags) == 1
    if a.stage == "screen":
        log0(f"attend selftest {K.attend_selftest()}")
    F = J.pool_facts(); SP = J.split_pool(F)
    for tag in tags:
        log = lambda s: log0(f"{tag} {s}")  # noqa: E731
        m, tok, soft, lins, conv = load_model(tag)
        ids = J.ids_fn(tok)
        meta = {"tag": tag, "model": K.MODELS[tag][0], "family": K.MODELS[tag][2], "softmax_layers": soft, "n_linear": len(lins), "conv_backend": conv, "stage": a.stage, "checks": {}}
        log(f"softmax layers {soft}, linear {len(lins)}, conv backend {conv}")
        if a.stage == "screen":
            demos0 = J.known_demos(tok)
            kn = J.known_filter(m, tok, ids, F, demos0)
            meta["known"] = kn
            log(f"prior-known {len(kn)} / {len(F)}")
            kset = set(kn)
            cal = [f for f in SP["cal"] if (f[0], f[1]) in kset][:8]
            demos = W.demo_texts(tok, np.random.default_rng(K.SEED + 90))
            cfgs = K.make_cfgs(soft, placement=False, ops_full=("id", "sw", "rsw", "rswm"))
            cn = K.cond_names(cfgs)
            LG, DN, chks = [], [], []
            for ii, f in enumerate(cal):
                it = J.build_item(tok, ids, F, f, np.random.default_rng(K.SEED + 9000 + ii), demos, [512])
                lg, dn, sc, d0, chk = K.cond_item(m, lins, it, [512], cfgs, K.SEED + 9500 + ii, K.readout_fact)
                if ii < 4:
                    chk["plain_vs_seg"] = plain_check_fact(m, it, lg, cn, [512])
                if ii == 0:
                    chk.update(subset_checks(m, it, soft, (512,)))
                LG.append(lg); DN.append(dn); chks.append(chk)
            meta["fact_conds"] = cn
            meta["screen_subjects"] = [f[1] for f in cal]
            meta["checks"]["fact_items"] = chks
            cfgT = K.make_cfgs(soft, placement=False, ops_full=("id", "sw", "rsw", "rswm", "dist"))
            gT = [0, 128]
            arrs, chk2, mrows, cnT, cls = run_arm_topic(m, tok, ids, lins, soft, "S", cfgT, gT, K.SEED, log, nplain=2, nmax=16)
            meta.update(topic_conds=cnT, topic_rows=mrows, topic_gaps=gT, class_ids=cls)
            meta["checks"]["topic_items"] = chk2
            np.savez(out / f"screen_{tag}.npz", LG=np.array(LG), DN=np.array(DN), TLG=arrs["LG"], TDN=arrs["DN"])
            meta["elapsed_s"] = time.time() - t0
            json.dump(meta, open(out / f"screen_{tag}.json", "w"), indent=1)
        else:
            fam = K.MODELS[tag][2]
            known = json.load(open(a.known_dn if fam == "dn" else a.known_gdn))["all_known"]
            arms = a.arms.split(",")
            pl = not a.no_placement
            if "facts" in arms:
                cfgs = K.make_cfgs(soft, placement=pl)
                arrs, chks, used, cn = run_arm_facts(m, tok, ids, lins, soft, F, SP, a.draw, known, a.nmax, cfgs, K.GAPS_F, K.SEED, log)
                assert len(used) >= 16, len(used)
                pv = max(c["plain_vs_seg"] for c in chks if "plain_vs_seg" in c)
                meta["checks"].update(plain_vs_seg_max=pv, lam1_max=max(c["lam1"] for c in chks), empty_hide_max=max(c["empty_hide"] for c in chks), hid_vs_vis_max=max(c["hid_vs_vis"] for c in chks))
                log(f"facts checks {meta['checks']}")
                assert pv < 0.25 and meta["checks"]["lam1_max"] < 0.05 and meta["checks"]["empty_hide_max"] < 1e-5, meta["checks"]
                if not soft:
                    assert meta["checks"]["hid_vs_vis_max"] < 1e-3
                mf = dict(meta, arm="facts", draw=a.draw, conds=cn, cfgs=[dict(name=c["name"], hid=c["hid"], layers=c["layers"], ops=list(c["ops"])) for c in cfgs],
                          items=used, gaps=K.GAPS_F, read=K.READ_F, n_items=len(used), elapsed_s=time.time() - t0)
                np.savez(out / f"facts_{tag}_{a.draw}.npz", **arrs)
                json.dump(mf, open(out / f"facts_{tag}_{a.draw}.json", "w"), indent=1)
            if "topic" in arms:
                cfgT = K.make_cfgs(soft, placement=False)
                arrs, chks, mrows, cnT, cls = run_arm_topic(m, tok, ids, lins, soft, a.draw, cfgT, K.GAPS_T, K.SEED, log)
                pv = max(c["plain_vs_seg"] for c in chks if "plain_vs_seg" in c)
                meta["checks"].update(topic_plain_vs_seg_max=pv, topic_lam1_max=max(c["lam1"] for c in chks), topic_empty_hide_max=max(c["empty_hide"] for c in chks),
                                      topic_hid_vs_vis_max=max(c["hid_vs_vis"] for c in chks))
                log(f"topic checks {meta['checks']}")
                assert pv < 0.25 and meta["checks"]["topic_lam1_max"] < 0.05, meta["checks"]
                if not soft:
                    assert meta["checks"]["topic_hid_vs_vis_max"] < 1e-3
                mt = dict(meta, arm="topic", draw=a.draw, conds=cnT, rows=mrows, gaps=K.GAPS_T, topics=TD.TOPICS, class_ids=cls, n_rows=len(mrows), elapsed_s=time.time() - t0)
                np.savez(out / f"topic_{tag}_{a.draw}.npz", **arrs)
                json.dump(mt, open(out / f"topic_{tag}_{a.draw}.json", "w"), indent=1)
        log("done")
        del m; gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
