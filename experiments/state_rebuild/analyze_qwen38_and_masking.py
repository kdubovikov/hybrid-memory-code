"""NLB-132 registered analysis (rules as code, written before any scored job).  Registration: registration record '## NLB-132 pre-registration (copied at launch ...)' + 'NLB-132 implementation conventions and deviations'.
Inputs (all under RES = results/state_rebuild/qwen38_and_masking):
  probe/probe_<mk>_L8000.json        step A probe results (probe_fit.py), models q4b q9b q27b q36d q35m q38d (q4m optional)
  results_mask/*_mask_*.jsonl        step B (run_softmax_masking.py), q27b and q36d, 30K draw 4, LANG 96 + KEY 24 contexts each
  results_c/<mk>_d4_L{8000,30000}_{LANG,KEY}.jsonl   step C (run_tail_replay_qwen38.py, arms FULL ZERO TR5 HT5), q38d (q4m optional)
  results_corr/<mk>_d4_L8000_{LANG,KEY}.jsonl        same-item 8K FULL/TR5 for the correlation secondary (D8), the 6 step-A models (q38d: from results_c)
Definitions (same as NLB-80 / NLB-80R): follow flags recomputed from the stored reply text with the frozen labellers; R(arm) = follow(arm) / follow(FULL), item-paired, FULL = plain unmasked prefill;
90 % CI = 5th-95th percentile of 2,000 bootstrap resamples over contexts (seed 20261224); cluster sensitivity = resampling the 32 document sets j (the 3 languages of a j share documents and question).
Testable: FULL follow >= 0.7 (LANG) in the cell.
H132a (per dense 27B model, LANG 30K): RESIDUAL_BROADCAST if R(TR5-DM) <= 0.5 and CI upper <= 0.6 and R(TR5-RM) >= 0.9 and Holm-adjusted p (share of resamples with R(TR5-DM) >= 0.6, over the 2 models) <= 0.10;
  QUERY_TIME if R(TR5-DM) >= 0.85 (point; CI lower reported); else GRADED.  Overall: both models the same label -> that label, else MIXED.
H132b: Qwen3.8-27B (q38d) LANG 30K RELAY if R(TR5) >= 0.85 and CI lower >= 0.75 (p = share of resamples <= 0.75);
  Holm over the models present; reported separately, no joint claim.
Secondary (descriptive): relay signal per model (max-over-layers held-out accuracy, shuffled-label floor, registered prediction check: >= 0.8 in the relay models q27b q36d, <= 0.5 in q4b q9b q35m); Spearman(signal, R(TR5) at 8K) across models
  (pre-deployment predictor if >= 0.8); FULL-DM follow; R(TR5-DM) relative to FULL-DM; per-layer probe profile.
Usage: python analyze_qwen38_and_masking.py <out_json> [--res DIR] [--rep4-items DIR] [--rep4-res DIR]"""
from __future__ import annotations
from hybridmem import paths
import argparse, collections, glob, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
import large_models_qwen38 as RM   # noqa: F401
import rebuild_prompts as D

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--res", default="results/state_rebuild/qwen38_and_masking")
ap.add_argument("--rep4-items", default=RM.REP4_ITEMS); ap.add_argument("--relay-items", default=str(paths.REBUILD_RUN / "items_relay"))
ap.add_argument("--rep4-res", default="results/state_rebuild/tail_replay_draw4/results")
ap.add_argument("--n80", default="results/state_rebuild/tail_replay_large/analysis/analysis_scale_final.json")
a = ap.parse_args()
RES = Path(a.res)
NB, SEEDB = 2000, 20261224
STEP_A = ["q4b", "q9b", "q27b", "q36d", "q35m", "q38d", "q4m"]
RELAY_MODELS, LOSS_MODELS = ["q27b", "q36d"], ["q4b", "q9b", "q35m"]
MASK_MODELS = ["q27b", "q36d"]
rng = np.random.default_rng(SEEDB)
rng_cl = np.random.default_rng([SEEDB, 1])


def codes():
    code = {}
    for root in (Path(a.rep4_items), Path(a.relay_items)):
        for p in sorted(root.glob("*/items.json")):
            for c in json.load(open(p))["contexts"]:
                code[c["cid"]] = c["code"]
    return code


CODE = codes()
MISM = {"n": 0}


def load_rows(pattern):
    rows = {}
    for f in sorted(glob.glob(pattern)):
        for l in open(f):
            r = json.loads(l)
            rows[r["cid"]] = r
    return rows


def fol(r, arm):
    x = r["arms"][arm]
    v = bool(D.follow(r["instr"], r["lang"], CODE.get(r["cid"]), x["text"], x["hit_eos"]))
    MISM["n"] += int(v != bool(x["follow"]))
    return v


def holm(ps):
    ps = np.array(ps); order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i]); adj[i] = min(1.0, run)
    return adj


def ratio_boot(fa, ff, idx_list):
    return np.array([fa[i].mean() / ff[i].mean() if ff[i].mean() > 0 else np.nan for i in idx_list])


def cell_stats(rs, arm_names, denom="FULL"):
    """rs: rows of one (model, L, instr) cell.  returns dict arm -> follow, R vs `denom`, CI90, one-sided p's, cluster CI"""
    rs = sorted(rs, key=lambda r: r["cid"])
    n = len(rs)
    fl = {x: np.array([fol(r, x) for r in rs], float) for x in arm_names if all(x in r["arms"] for r in rs)}
    idx = [rng.integers(0, n, n) for _ in range(NB)]
    js = np.array([r["j"] for r in rs]); uj = np.unique(js); mem = {j: np.where(js == j)[0] for j in uj}
    idx_cl = [np.concatenate([mem[j] for j in rng_cl.choice(uj, len(uj))]) for _ in range(NB)]
    out = dict(n=n, follow={x: float(v.mean()) for x, v in fl.items()}, arms={})
    base = fl[denom]
    out["testable"] = bool(base.mean() >= 0.7)
    for x, v in fl.items():
        if x == denom:
            continue
        Rb, Rc = ratio_boot(v, base, idx), ratio_boot(v, base, idx_cl)
        out["arms"][x] = dict(follow=float(v.mean()), R=float(v.mean() / base.mean()) if base.mean() > 0 else None,
                              ci90=[float(np.nanpercentile(Rb, 5)), float(np.nanpercentile(Rb, 95))], p_R_ge_0p6=float(np.nanmean(Rb >= 0.6)), p_R_le_0p75=float(np.nanmean(Rb <= 0.75)),
                              cluster_ci90=[float(np.nanpercentile(Rc, 5)), float(np.nanpercentile(Rc, 95))], cluster_p_R_ge_0p6=float(np.nanmean(Rc >= 0.6)), cluster_p_R_le_0p75=float(np.nanmean(Rc <= 0.75)))
    return out, fl, rs


def spearman(x, y):
    def rk(v):
        v = np.asarray(v, float); o = np.argsort(v, kind="stable"); r = np.empty(len(v)); r[o] = np.arange(len(v))
        for u in np.unique(v):
            m = v == u; r[m] = r[m].mean()
        return r
    rx, ry = rk(x), rk(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


res = dict(seed=SEEDB, n_boot=NB)
# ------------------------------------------------------------------------------------------------------ step A
probe = {}
for mk in STEP_A:
    p = RES / "probe" / f"probe_{mk}_L8000.json"
    if p.exists():
        probe[mk] = json.load(open(p))
pa = {}
for mk, v in probe.items():
    pa[mk] = dict(signal=v["signal_max_acc"], layer=v["signal_layer"], n_layers=v["n_layers_plus_emb"] - 1, ci90_docset=v["signal_ci90_docset_bootstrap"], ctx_acc_at_layer=v["signal_ctx_acc_at_layer"], max_ctx_acc=v["max_ctx_acc"],
                  shuffled_mean=v["shuffled"]["mean_acc"], shuffled_max=v["shuffled"]["max_acc"], gate_shuffled_mean_within_0p05=v["shuffled"]["gate_mean_within_0p05_of_chance"], emb_layer_acc=v["emb_layer_acc"],
                  profile=[round(x, 3) for x in v["acc_per_layer"]])
    if mk in RELAY_MODELS:
        pa[mk]["registered_prediction"] = "signal >= 0.8"; pa[mk]["prediction_met"] = bool(v["signal_max_acc"] >= 0.8)
    elif mk in LOSS_MODELS:
        pa[mk]["registered_prediction"] = "signal <= 0.5"; pa[mk]["prediction_met"] = bool(v["signal_max_acc"] <= 0.5)
res["probe"] = pa
# ------------------------------------------------------------------------------------------------------ step B
mask = {}
for mk in MASK_MODELS:
    rows = {k: r for k, r in load_rows(str(RES / "results_mask" / f"{mk}_d4_L30000_mask_*.jsonl")).items()}
    out = {}
    for instr in ("LANG", "KEY"):
        rs = [r for r in rows.values() if r["instr"] == instr]
        if not rs:
            continue
        names = ["FULL", "TR5", "FULL-DM", "TR5-DM", "FULL-RM", "TR5-RM"]
        st, fl, rs_sorted = cell_stats(rs, names)
        st["complete"] = bool(len(rs) == {"LANG": 96, "KEY": 24}[instr])
        if instr == "LANG":
            # sensitivity: TR5-DM relative to FULL-DM
            if "FULL-DM" in fl and fl["FULL-DM"].mean() > 0:
                st["R_TR5-DM_vs_FULL-DM"] = float(fl["TR5-DM"].mean() / fl["FULL-DM"].mean())
            if "FULL-RM" in fl and fl["FULL-RM"].mean() > 0:
                st["R_TR5-RM_vs_FULL-RM"] = float(fl["TR5-RM"].mean() / fl["FULL-RM"].mean())
            lab = collections.Counter(r["arms"]["TR5-DM"]["labels"]["pub29"] for r, f in zip(rs_sorted, fl["TR5-DM"]) if not f)
            st["TR5-DM_nonfollow_label_pub29"] = dict(lab)
        # reproduction of NLB-80R FULL / TR5 on the same contexts
        old = load_rows(a.rep4_res + f"/{mk}_d4_L30000_{instr}.jsonl")
        if old:
            st["repro_vs_NLB80R"] = {x: dict(text_identical=float(np.mean([old[r["cid"]]["arms"][x]["text"] == r["arms"][x]["text"] for r in rs_sorted if r["cid"] in old])),
                                             follow_old=float(np.mean([fol(old[r["cid"]], x) for r in rs_sorted if r["cid"] in old])), follow_new=float(np.mean([fol(r, x) for r in rs_sorted if r["cid"] in old]))) for x in ("FULL", "TR5")}
        out[instr] = st
    mask[mk] = out
res["step_B"] = mask
h132a = {}
for mk in MASK_MODELS:
    c = mask.get(mk, {}).get("LANG")
    if c is None or not c["testable"] or not c["complete"] or "TR5-DM" not in c["arms"]:
        h132a[mk] = dict(label="INCOMPLETE" if c is not None and c["testable"] else ("UNTESTABLE" if c is not None else "NOT_RUN"))
        continue
    t, r = c["arms"]["TR5-DM"], c["arms"].get("TR5-RM")
    h132a[mk] = dict(R_TR5_DM=t["R"], ci90=t["ci90"], cluster_ci90=t["cluster_ci90"], R_TR5_RM=None if r is None else r["R"], R_TR5=c["arms"]["TR5"]["R"], follow_FULL_DM=c["follow"].get("FULL-DM"),
                     p_rb=t["p_R_ge_0p6"], p_rb_cluster=t["cluster_p_R_ge_0p6"],
                     rule_RB=bool(t["R"] <= 0.5 and t["ci90"][1] <= 0.6 and r is not None and r["R"] >= 0.9), rule_QT=bool(t["R"] >= 0.85), QT_ci_lower=t["ci90"][0])
ok = [mk for mk in MASK_MODELS if "p_rb" in h132a[mk]]
if ok:
    for cl, key in ((False, "p_rb"), (True, "p_rb_cluster")):
        adj = holm([h132a[mk][key] for mk in ok])
        for mk, x in zip(ok, adj):
            h132a[mk]["holm_" + key] = float(x)
    for mk in ok:
        x = h132a[mk]
        x["label"] = "RESIDUAL_BROADCAST" if (x["rule_RB"] and x["holm_p_rb"] <= 0.10) else ("QUERY_TIME" if x["rule_QT"] else "GRADED")
labs = [h132a[mk].get("label") for mk in MASK_MODELS]
res["H132a"] = dict(per_model=h132a, overall=labs[0] if len(set(labs)) == 1 else "MIXED (" + ", ".join(f"{mk}={h132a[mk].get('label')}" for mk in MASK_MODELS) + ")")
# ------------------------------------------------------------------------------------------------------ step C
stepc = {}
for mk in ("q38d", "q4m"):
    cells = {}
    for L in (8000, 30000):
        for instr in ("LANG", "KEY"):
            rows = load_rows(str(RES / "results_c" / f"{mk}_d4_L{L}_{instr}.jsonl"))
            if not rows:
                continue
            st, fl, rs_sorted = cell_stats(list(rows.values()), ["FULL", "ZERO", "TR5", "HT5"])
            st["complete"] = bool(len(rows) == {"LANG": 96, "KEY": 24}[instr])
            if instr == "LANG" and "TR5" in fl:
                st["TR5_by_lang"] = {dl: (float(fl["TR5"][[r["lang"] == dl for r in rs_sorted]].mean() / fl["FULL"][[r["lang"] == dl for r in rs_sorted]].mean()) if fl["FULL"][[r["lang"] == dl for r in rs_sorted]].mean() > 0 else None) for dl in D.LANGS}
                st["TR5_nonfollow_label_pub29"] = dict(collections.Counter(r["arms"]["TR5"]["labels"]["pub29"] for r, f in zip(rs_sorted, fl["TR5"]) if not f))
            cells[f"{L}|{instr}"] = st
    if cells:
        stepc[mk] = cells
res["step_C"] = stepc
h132b = {}
for mk, want in (("q38d", "RELAY"), ("q4m", "STORE_LOSS")):
    c = stepc.get(mk, {}).get("30000|LANG")
    k = stepc.get(mk, {}).get("30000|KEY")
    if c is None:
        continue
    if not c["testable"] or not c["complete"] or "TR5" not in c["arms"]:
        h132b[mk] = dict(label="UNTESTABLE" if not c["testable"] else "INCOMPLETE", full=c["follow"].get("FULL")); continue
    t = c["arms"]["TR5"]
    h132b[mk] = dict(R=t["R"], ci90=t["ci90"], cluster_ci90=t["cluster_ci90"], full=c["follow"]["FULL"], ZERO_R=c["arms"]["ZERO"]["R"], HT5_R=c["arms"]["HT5"]["R"], key_full=None if k is None else k["follow"]["FULL"],
                     key_R_TR5=None if (k is None or "TR5" not in k["arms"]) else k["arms"]["TR5"]["R"],
                     p=t["p_R_le_0p75"] if want == "RELAY" else t["p_R_ge_0p6"], rule=bool(t["R"] >= 0.85 and t["ci90"][0] >= 0.75) if want == "RELAY" else bool(t["R"] <= 0.5 and t["ci90"][1] <= 0.6), expected=want)
ok = list(h132b)
ok = [m for m in ok if "p" in h132b[m]]
if ok:
    adj = holm([h132b[m]["p"] for m in ok])
    for m, x in zip(ok, adj):
        h132b[m]["holm_p"] = float(x)
        h132b[m]["label"] = ("RELAY" if h132b[m]["expected"] == "RELAY" else "STORE_LOSS") if (h132b[m]["rule"] and x <= 0.10) else ("GRADED_OR_OPPOSITE")
res["H132b"] = h132b
# ------------------------------------------------------------------------------------------------------ correlation (descriptive)
corr_rows = {}
n80 = json.load(open(a.n80)) if Path(a.n80).exists() else {}
n80R = {}
for mk, v in (n80.get("cells") or {}).items():
    pass
try:
    cells80 = json.load(open(a.n80))
except Exception:
    cells80 = {}
for mk in STEP_A:
    rows = load_rows(str(RES / "results_corr" / f"{mk}_d4_L8000_LANG.jsonl")) or load_rows(str(RES / "results_c" / f"{mk}_d4_L8000_LANG.jsonl"))
    if not rows:
        continue
    st, fl, _ = cell_stats(list(rows.values()), ["FULL", "TR5"])
    corr_rows[mk] = dict(n=st["n"], full=st["follow"]["FULL"], R_TR5=st["arms"]["TR5"]["R"] if "TR5" in st["arms"] else None, ci90=st["arms"]["TR5"]["ci90"] if "TR5" in st["arms"] else None, testable=st["testable"])
res["R_TR5_8K_same_items"] = corr_rows
xs, ys, used = [], [], []
for mk in STEP_A:
    if mk in probe and mk in corr_rows and corr_rows[mk]["R_TR5"] is not None and corr_rows[mk]["testable"]:
        xs.append(probe[mk]["signal_max_acc"]); ys.append(corr_rows[mk]["R_TR5"]); used.append(mk)
res["spearman_signal_vs_R_TR5_8K"] = dict(models=used, rho=spearman(xs, ys) if len(used) >= 3 else None, predictor_if_ge_0p8=bool(len(used) >= 3 and (spearman(xs, ys) or 0) >= 0.8),
                                          note="R(TR5) measured on the same draw-4 8K items; models whose FULL follow < 0.7 are excluded (untestable)")
res["label_mismatch_stored_vs_recomputed"] = MISM["n"]
Path(a.out).write_text(json.dumps(res, indent=1))
print(json.dumps({k: res[k] for k in ("H132a", "H132b", "spearman_signal_vs_R_TR5_8K")}, indent=1))
print("PROBE", {m: (round(v["signal"], 3), v["layer"], round(v["shuffled_max"], 3)) for m, v in pa.items()})
for mk, cells in mask.items():
    for instr, st in cells.items():
        print(f"B {mk} {instr} n={st['n']} complete={st['complete']} follow={ {k: round(v, 3) for k, v in st['follow'].items()} } R=" + str({x: f"{v['R']:.3f}[{v['ci90'][0]:.3f},{v['ci90'][1]:.3f}]" for x, v in st["arms"].items() if v["R"] is not None}))
for mk, cells in stepc.items():
    for k, st in cells.items():
        print(f"C {mk} {k} n={st['n']} complete={st['complete']} follow={ {x: round(v, 3) for x, v in st['follow'].items()} } R=" + str({x: f"{v['R']:.3f}[{v['ci90'][0]:.3f},{v['ci90'][1]:.3f}]" for x, v in st["arms"].items() if v["R"] is not None}))
print("label mismatches", MISM["n"])
