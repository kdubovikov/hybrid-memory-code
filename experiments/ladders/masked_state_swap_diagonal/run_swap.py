"""pub39 ZL3 driver (GLA / HGRN2 / RetNet softmax-dose ladders).  Stages:
  screen : (unscored, <= 0.3 GPU-h per job) per model: load report, plumbing checks, prior-known list over the 167-fact pool, 12 calibration facts at gaps 32 / 64 / 128 / 512 / 1,024
           (vis / hid x id / sw / rsw / rswm), the topic-gap pilot (20 pilot passages x 2 filler seeds, visible run, gaps 16 / 32 / 64 / 128) and a small topic swap smoke test on the
           screen paragraphs.  Writes screen_<tag>.json / .npz (`--quick` = tiny, to the dev dir).
  run    : scored.  Draws A and/or B (`--draw A,B`): facts arm (items = the draw's facts known by every model of the family, first 32) at the family's facts gaps, topic arm (16 passage pairs x 2
           directions) at the family's topic gaps; all conditions of one cached host run.  Gaps come from the registered screen rule (`experiments/ladders/masked_state_swap_diagonal/analyze.py decide`).
Seeds >= 39300.  See [record ZL3, not released] for the registration."""
import argparse, gc, json, sys, time
from pathlib import Path
import numpy as np
from hybridmem import masked_swap_diagonal as L
from hybridmem.text import topic_paragraphs_pilot as TD3
from hybridmem import masked_swap as K
from hybridmem import softmax_ladder as J
from hybridmem import research_models as Z
from hybridmem import state_interpolation as W

OUT = "results/masked_state_swap_diagonal"
SEED = L.SEED


def facts_items(tok, ids, F, SP, draw, known, nmax, gaps, pad):
    di = {"A": 0, "B": 1, "cal": 2}[draw]
    ok = {tuple(x) for x in known}
    facts = [f for f in SP[draw] if (f[0], f[1]) in ok][:nmax]
    demos = W.demo_texts(tok, np.random.default_rng(SEED + 100 * (di + 1)))
    its, pads = [], []
    for ii, f in enumerate(facts):
        it = J.build_item(tok, ids, F, f, np.random.default_rng(SEED + 1000 * (di + 1) + ii), demos, gaps)
        assert it is not None, f
        it, ph, pd = L.equalise(it, pad)
        its.append(it); pads.append((ph, pd))
    return facts, its, pads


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


def swap_vs_donor(LG, cn, nfields):
    """pure models only: the swapped state is the whole memory, so the swapped run must equal the donor's own run (same positions after `equalise`)."""
    a, b = cn.index("vis_sw"), cn.index("vis_dist")
    return float(np.abs(LG[:, a, :nfields] - LG[:, b, :nfields]).max())


def run_arm_facts(m, tok, ids, lins, soft, F, SP, draw, known, nmax, cfgs, gaps, pad, log, nplain=6):
    di = {"A": 0, "B": 1, "cal": 2}[draw]
    facts, its, pads = facts_items(tok, ids, F, SP, draw, known, nmax, gaps, pad)
    cn = K.cond_names(cfgs)
    LG, DN, SC, D0, chks = [], [], [], [], []
    for ii, it in enumerate(its):
        lg, dn, sc, d0, chk = K.cond_item(m, lins, it, gaps, cfgs, SEED + 5000 * (di + 1) + ii, K.readout_fact)
        if ii < nplain:
            chk["plain_vs_seg"] = plain_check_fact(m, it, lg, cn, gaps)
        if not soft and "vis_dist" in cn:
            chk["pure_swap_vs_donor"] = swap_vs_donor(lg, cn, 4)
        LG.append(lg); DN.append(dn); SC.append(sc); D0.append(d0); chks.append(chk)
        if ii % 8 == 0:
            log(f"facts item {ii}/{len(its)}")
    used = [{k: it[k] for k in ("subject", "rel", "true", "cf", "dist_subject", "dist_ans")} for it in its]
    return dict(LG=np.array(LG), DN=np.array(DN), SC=np.array(SC), D0=np.array(D0)), chks, used, cn, pads


def run_arm_topic(m, tok, ids, lins, soft, which, cfgs, gaps, pad, log, nplain=4, nmax=None):
    cls = K.class_ids(tok)
    cn = K.cond_names(cfgs)
    di = {"A": 0, "B": 1, "S": 2}[which]
    rows = K.topic_rows(which)[:nmax]
    LG, DN, SC, D0, chks, meta = [], [], [], [], [], []
    for j, (rid, pid, host, donor) in enumerate(rows):
        rng = np.random.default_rng(SEED + 3000 * (di + 1) + j // 2)       # both directions of a pair share the filler
        it = K.build_topic_item(tok, ids, host, donor, rng, gaps)
        it, ph, pd = L.equalise(it, pad)
        lg, dn, sc, d0, chk = K.cond_item(m, lins, it, gaps, cfgs, SEED + 7000 * (di + 1) + j, lambda l, i_: K.readout_topic(l, cls))
        if j < nplain:
            chk["plain_vs_seg"] = plain_check_topic(m, it, lg, cn, gaps, cls)
        if not soft and "vis_dist" in cn:
            chk["pure_swap_vs_donor"] = swap_vs_donor(lg, cn, 10)
        LG.append(lg); DN.append(dn); SC.append(sc); D0.append(d0); chks.append(chk)
        meta.append(dict(row=rid, pair=pid, host=host[0], donor=donor[0], host_para=host[1], donor_para=donor[1], host_idx=it["host_idx"], donor_idx=it["donor_idx"], pad_host=ph, pad_donor=pd))
        if j % 8 == 0:
            log(f"topic row {j}/{len(rows)}")
    return dict(LG=np.array(LG), DN=np.array(DN), SC=np.array(SC), D0=np.array(D0)), chks, meta, cn, cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="one tag, or comma-separated tags (screen)")
    ap.add_argument("--stage", required=True, choices=["screen", "run"])
    ap.add_argument("--draw", default="A"); ap.add_argument("--out", default=OUT)
    ap.add_argument("--arms", default="facts,topic"); ap.add_argument("--nmax", type=int, default=32)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--decision", default=None, help="decision_<fam>.json (run stage): gaps_f, gaps_t, facts_testable, known path")
    a = ap.parse_args()
    import torch
    torch.set_grad_enabled(False)
    t0 = time.time()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log0 = lambda s: print(f"[zl3 {a.stage} {time.time()-t0:.0f}s] {s}", flush=True)  # noqa: E731
    tags = a.tag.split(",")
    if a.stage == "run":
        assert len(tags) == 1
    log0(f"attend selftest {K.attend_selftest()}")
    F = J.pool_facts(); SP = J.split_pool(F)
    for tag in tags:
        log = lambda s: log0(f"{tag} {s}")  # noqa: E731
        m, tok, soft, lins, rep = L.load_model(tag)
        ids = J.ids_fn(tok)
        pad = L.newline_ids(tok)
        meta = {"tag": tag, "model": L.MODELS[tag][0], "family": L.MODELS[tag][2], "softmax_layers": soft, "n_linear": len(lins), "linear_types": sorted({type(m.model.layers[l].attn).__name__ for l in lins}),
                "load_report": rep, "stage": a.stage, "checks": {}, "pad_ids": pad[0].tolist()}
        log(f"softmax layers {soft}, linear {len(lins)} {meta['linear_types']}, load report unmatched {rep['unmatched']}")
        if a.stage == "screen":
            q = a.quick
            demos0 = J.known_demos(tok)
            kn = J.known_filter(m, tok, ids, F[:40] if q else F, demos0)
            meta["known"] = kn
            log(f"prior-known {len(kn)} / {40 if q else len(F)}")
            kset = set(kn)
            cal = [f for f in SP["cal"] if (f[0], f[1]) in kset][: (3 if q else 12)]
            demos = W.demo_texts(tok, np.random.default_rng(SEED + 90))
            gF = [128] if q else L.GAPS_SCREEN_F
            cfgs = K.make_cfgs(soft, placement=False, ops_full=("id", "sw", "rsw", "rswm", "dist"))
            cn = K.cond_names(cfgs)
            LG, DN, chks, padsF = [], [], [], []
            for ii, f in enumerate(cal):
                it = J.build_item(tok, ids, F, f, np.random.default_rng(SEED + 9000 + ii), demos, gF)
                it, ph, pd = L.equalise(it, pad)
                padsF.append((ph, pd))
                lg, dn, sc, d0, chk = K.cond_item(m, lins, it, gF, cfgs, SEED + 9500 + ii, K.readout_fact)
                if ii < 4:
                    chk["plain_vs_seg"] = plain_check_fact(m, it, lg, cn, gF)
                if not soft:
                    chk["pure_swap_vs_donor"] = swap_vs_donor(lg, cn, 4)
                LG.append(lg); DN.append(dn); chks.append(chk)
            meta["fact_conds"] = cn; meta["fact_gaps"] = gF; meta["screen_subjects"] = [f[1] for f in cal]; meta["fact_pads"] = padsF
            meta["checks"]["fact_items"] = chks
            # pilot: visible own-passage accuracy by gap (no swap)
            cls = K.class_ids(tok)
            gP = [32] if q else L.GAP_CAND_T
            pit = L.pilot_items(tok, ids, gP)[: (6 if q else None)]
            PL = np.zeros((len(pit), len(gP), len(TD3.TOPICS)), np.float32)
            for j, p_ in enumerate(pit):
                for gi, g in enumerate(gP):
                    lg = Z.last_logits(m, torch.cat([p_["seg1"], p_["seg2"][g]], 1))
                    PL[j, gi] = K.readout_topic(lg, cls)
            meta["pilot_gaps"] = gP; meta["pilot_rows"] = [dict(topic=p_["topic"], topic_idx=p_["topic_idx"], para=p_["para"], seed=p_["seed"]) for p_ in pit]
            # topic swap smoke test on the screen paragraphs (index 4)
            cfgT = K.make_cfgs(soft, placement=False, ops_full=("id", "sw", "rsw", "rswm", "dist"))
            gT = [32] if q else [16, 64]
            arrs, chk2, mrows, cnT, _ = run_arm_topic(m, tok, ids, lins, soft, "S", cfgT, gT, pad, log, nplain=2, nmax=(4 if q else 16))
            meta.update(topic_conds=cnT, topic_rows=mrows, topic_gaps=gT, class_ids=cls)
            meta["checks"]["topic_items"] = chk2
            np.savez(out / f"screen_{tag}.npz", LG=np.array(LG), DN=np.array(DN), PL=PL, TLG=arrs["LG"], TDN=arrs["DN"])
            meta["elapsed_s"] = time.time() - t0
            json.dump(meta, open(out / f"screen_{tag}.json", "w"), indent=1)
        else:
            fam = L.MODELS[tag][2]
            dec = json.load(open(a.decision))
            known = json.load(open(dec["known"]))["all_known"]
            gaps_f, gaps_t = dec["gaps_f"], dec["gaps_t"]
            meta["decision"] = dec
            arms = a.arms.split(",")
            if not dec["facts_testable"] and "facts" in arms:
                arms.remove("facts")
                log("facts arm skipped (family not testable on the screen)")
            for draw in a.draw.split(","):
                meta_d = dict(meta, draw=draw, checks={})
                if "facts" in arms:
                    cfgs = K.make_cfgs(soft, placement=False)
                    arrs, chks, used, cn, pads = run_arm_facts(m, tok, ids, lins, soft, F, SP, draw, known, a.nmax, cfgs, gaps_f, pad, log)
                    assert len(used) >= 16, len(used)
                    pv = max(c["plain_vs_seg"] for c in chks if "plain_vs_seg" in c)
                    meta_d["checks"].update(plain_vs_seg_max=pv, lam1_max=max(c["lam1"] for c in chks), empty_hide_max=max(c["empty_hide"] for c in chks), hid_vs_vis_max=max(c["hid_vs_vis"] for c in chks))
                    if not soft:
                        meta_d["checks"]["pure_swap_vs_donor_max"] = max(c["pure_swap_vs_donor"] for c in chks)
                    log(f"facts {draw} checks {meta_d['checks']}")
                    np.savez(out / f"facts_{tag}_{draw}.npz", **arrs)           # arrays saved before the asserts, so that a failed check leaves its data
                    assert pv < 0.25 and meta_d["checks"]["lam1_max"] < 0.05 and meta_d["checks"]["empty_hide_max"] < 1e-5, meta_d["checks"]
                    if not soft:
                        assert meta_d["checks"]["hid_vs_vis_max"] < 1e-3 and meta_d["checks"]["pure_swap_vs_donor_max"] < 0.05, meta_d["checks"]
                    mf = dict(meta_d, arm="facts", conds=cn, cfgs=[dict(name=c["name"], hid=c["hid"], layers=c["layers"], ops=list(c["ops"])) for c in cfgs], items=used, gaps=gaps_f, read=K.READ_F,
                              n_items=len(used), pads=pads, elapsed_s=time.time() - t0)
                    json.dump(mf, open(out / f"facts_{tag}_{draw}.json", "w"), indent=1)
                if "topic" in arms:
                    cfgT = K.make_cfgs(soft, placement=False)
                    arrs, chks, mrows, cnT, cls = run_arm_topic(m, tok, ids, lins, soft, draw, cfgT, gaps_t, pad, log)
                    pv = max(c["plain_vs_seg"] for c in chks if "plain_vs_seg" in c)
                    meta_d["checks"].update(topic_plain_vs_seg_max=pv, topic_lam1_max=max(c["lam1"] for c in chks), topic_empty_hide_max=max(c["empty_hide"] for c in chks),
                                            topic_hid_vs_vis_max=max(c["hid_vs_vis"] for c in chks))
                    if not soft:
                        meta_d["checks"]["topic_pure_swap_vs_donor_max"] = max(c["pure_swap_vs_donor"] for c in chks)
                    log(f"topic {draw} checks {meta_d['checks']}")
                    np.savez(out / f"topic_{tag}_{draw}.npz", **arrs)
                    assert pv < 0.25 and meta_d["checks"]["topic_lam1_max"] < 0.05, meta_d["checks"]
                    if not soft:
                        assert meta_d["checks"]["topic_hid_vs_vis_max"] < 1e-3 and meta_d["checks"]["topic_pure_swap_vs_donor_max"] < 0.05, meta_d["checks"]
                    mt = dict(meta_d, arm="topic", conds=cnT, rows=mrows, gaps=gaps_t, topics=TD3.TOPICS, class_ids=cls, n_rows=len(mrows), elapsed_s=time.time() - t0)
                    json.dump(mt, open(out / f"topic_{tag}_{draw}.json", "w"), indent=1)
        log("done")
        del m; gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
