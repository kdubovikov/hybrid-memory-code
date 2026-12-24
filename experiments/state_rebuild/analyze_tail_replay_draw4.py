"""NLB-80 fresh-draw replication (draw 4) analysis: the pre-registered criteria as code (registration record, 'NLB-80 done ... REPLICATION PRE-REGISTRATION (draw 4, fresh)').  Written before any draw-4 generation.
Cells (30K, bf16, arms FULL / ZERO / TR5 / HT5): primary q27b (Qwen3.5-27B, label to replicate RELAY) and q35m (Qwen3.6-35B-A3B, label to replicate STORE_LOSS); q36d (Qwen3.6-27B) descriptive.
R(arm) = follow(arm) / follow(FULL), item-paired; 90 % CI = 5th-95th percentile of 2,000 bootstrap resamples over contexts (seed 20261217; one rng, consumed in the order q27b, q35m, q36d x LANG, KEY).
Testable: FULL follow >= 0.7 in the run (LANG; KEY likewise for the KEY rule), else UNTESTABLE.
q35m REPLICATES_STORE_LOSS: R(TR5) <= 0.5, CI upper <= 0.6, KEY R(TR5) >= 0.9, Holm-adjusted one-sided p (share of resamples with R >= 0.6) <= 0.10.
q27b REPLICATES_RELAY: R(TR5) >= 0.85, CI lower >= 0.75, KEY R(TR5) >= 0.9, Holm-adjusted one-sided p (share of resamples with R <= 0.75) <= 0.10.
Opposite label's point + CI rule met = CONTRADICTS; else GRADED.  Holm over the 2 primary models, alpha 0.10.  FINDING only if both replicate.
Sensitivity (reported, not a criterion): same rules with a cluster bootstrap over the 32 document sets j (the 3 languages of a j share documents and question).
Usage: python analyze_tail_replay_draw4.py <results_dir> <out_json>"""
from hybridmem import paths
import json, sys, glob, collections
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
import rebuild_prompts as D
NB, SEEDB = 2000, 20261217
PRIMARY = {"q27b": "RELAY", "q35m": "STORE_LOSS"}
DESC = ["q36d"]
MODELS = ["q27b", "q35m", "q36d"]
EXPECT = {"LANG": 96, "KEY": 24}
res_dir, out_json = sys.argv[1], sys.argv[2]
rows = {}
for f in sorted(glob.glob(res_dir + "/*_d4_L30000_*.jsonl")):
    for l in open(f):
        r = json.loads(l); rows[r["cid"]] = r
items = {}
for mk in MODELS:
    p = paths.REBUILD_RUN / "items_rep4" / mk / "items.json"
    if p.exists():
        for c in json.load(open(p))["contexts"]:
            items[c["cid"]] = c
rng = np.random.default_rng(SEEDB)
rng_cl = np.random.default_rng([SEEDB, 1])
out = {"n_rows": len(rows), "label_mismatch_stored_vs_recomputed": 0, "seed": SEEDB, "n_boot": NB, "cells": {}}
ARMS = ("ZERO", "TR5", "HT5")


def fol(r, arm):
    x = r["arms"][arm]
    v = bool(D.follow(r["instr"], r["lang"], items[r["cid"]]["code"], x["text"], x["hit_eos"]))
    out["label_mismatch_stored_vs_recomputed"] += int(v != bool(x["follow"]))
    return v


def ratio(fa, ff, idx):
    return np.array([fa[i].mean() / ff[i].mean() if ff[i].mean() > 0 else np.nan for i in idx])


for mk in MODELS:
    for instr in ("LANG", "KEY"):
        rs = sorted([r for r in rows.values() if r["model"] == mk and r["instr"] == instr], key=lambda r: r["cid"])
        if not rs:
            continue
        n = len(rs)
        fl = {a: np.array([fol(r, a) for r in rs], float) for a in ("FULL",) + ARMS if all(a in r["arms"] for r in rs)}
        idx = [rng.integers(0, n, n) for _ in range(NB)]
        js = np.array([r["j"] for r in rs]); uj = np.unique(js)
        members = {j: np.where(js == j)[0] for j in uj}
        idx_cl = [np.concatenate([members[j] for j in rng_cl.choice(uj, len(uj))]) for _ in range(NB)]
        cell = dict(n=n, complete=bool(n == EXPECT[instr]), full=float(fl["FULL"].mean()), testable=bool(fl["FULL"].mean() >= 0.7), arms={})
        for a in ARMS:
            if a not in fl:
                continue
            d = fl["FULL"].mean()
            Rb, Rc = ratio(fl[a], fl["FULL"], idx), ratio(fl[a], fl["FULL"], idx_cl)
            cell["arms"][a] = dict(follow=float(fl[a].mean()), R=float(fl[a].mean() / d) if d > 0 else None,
                                   ci90=[float(np.nanpercentile(Rb, 5)), float(np.nanpercentile(Rb, 95))], p_R_ge_0p6=float(np.nanmean(Rb >= 0.6)), p_R_le_0p75=float(np.nanmean(Rb <= 0.75)),
                                   cluster_ci90=[float(np.nanpercentile(Rc, 5)), float(np.nanpercentile(Rc, 95))], cluster_p_R_ge_0p6=float(np.nanmean(Rc >= 0.6)), cluster_p_R_le_0p75=float(np.nanmean(Rc <= 0.75)))
        if instr == "LANG":
            cell["TR5_by_lang"] = {dl: (float(fl["TR5"][[r["lang"] == dl for r in rs]].mean() / fl["FULL"][[r["lang"] == dl for r in rs]].mean()) if fl["FULL"][[r["lang"] == dl for r in rs]].mean() > 0 else None) for dl in D.LANGS}
            cell["TR5_nonfollow_label_pub29"] = dict(collections.Counter(r["arms"]["TR5"]["labels"]["pub29"] for r, f in zip(rs, fl["TR5"]) if not f))
            cell["n_j_with_TR5_follow_all_3"] = int(sum(all(fl["TR5"][members[j]]) for j in uj))
        cell["hit_eos_rate"] = {a: float(np.mean([r["arms"][a]["hit_eos"] for r in rs])) for a in rs[0]["arms"]}
        out["cells"][f"{mk}|{instr}"] = cell


def verdict(mk, which, cluster=False):
    """returns dict for the model's LANG cell under the pre-registered point + CI + KEY rules (no Holm yet)"""
    c, k = out["cells"].get(f"{mk}|LANG"), out["cells"].get(f"{mk}|KEY")
    if c is None or not c["testable"] or not c["complete"]:
        return dict(label="UNTESTABLE" if c is not None and not c["testable"] else "INCOMPLETE")
    t = c["arms"]["TR5"]
    ci = t["cluster_ci90"] if cluster else t["ci90"]
    kR = k["arms"]["TR5"]["R"] if (k and k["testable"] and k["complete"]) else None
    loss = bool(t["R"] <= 0.5 and ci[1] <= 0.6 and kR is not None and kR >= 0.9)
    relay = bool(t["R"] >= 0.85 and ci[0] >= 0.75 and kR is not None and kR >= 0.9)
    p = (t["cluster_p_R_ge_0p6"] if cluster else t["p_R_ge_0p6"]) if which == "STORE_LOSS" else (t["cluster_p_R_le_0p75"] if cluster else t["p_R_le_0p75"])
    return dict(R=t["R"], ci90=ci, key_R_TR5=kR, key_full=None if k is None else k["full"], full=c["full"], ZERO_R=c["arms"]["ZERO"]["R"], HT5_R=c["arms"]["HT5"]["R"], HT5_ci90=c["arms"]["HT5"]["ci90"],
                rule_STORE_LOSS=loss, rule_RELAY=relay, p=float(p))


def holm(ps):
    ps = np.array(ps); order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i]); adj[i] = min(1.0, run)
    return adj


def label_all(cluster):
    h = {mk: verdict(mk, PRIMARY[mk], cluster) for mk in PRIMARY}
    ok = [mk for mk in h if "p" in h[mk]]
    if ok:
        adj = holm([h[mk]["p"] for mk in ok])
        for mk, a in zip(ok, adj):
            h[mk]["holm_p"] = float(a)
    for mk in ok:
        exp = PRIMARY[mk]; opp = "RELAY" if exp == "STORE_LOSS" else "STORE_LOSS"
        if h[mk][f"rule_{exp}"] and h[mk]["holm_p"] <= 0.10:
            h[mk]["label"] = f"REPLICATES_{exp}"
        elif h[mk][f"rule_{opp}"]:
            h[mk]["label"] = "CONTRADICTS"
        else:
            h[mk]["label"] = "GRADED"
    n = sum(h[mk].get("label", "").startswith("REPLICATES") for mk in PRIMARY)
    ov = "FINDING (dense 27B relays, MoE 35B-A3B loses: the loss is not a size property)" if n == 2 else "NOT A FINDING: " + "; ".join(f"{mk} {h[mk]['label']}" for mk in PRIMARY)
    return dict(per_model=h, overall=ov)


out["replication"] = label_all(False)
out["replication_cluster_bootstrap_sensitivity"] = label_all(True)
dq = {}
for mk in DESC:
    v = verdict(mk, "RELAY")
    if "R" in v:
        v["label_descriptive"] = "RELAY-like (R >= 0.85, CI lower >= 0.75, KEY >= 0.9)" if v["rule_RELAY"] else ("STORE_LOSS-like" if v["rule_STORE_LOSS"] else "GRADED")
    dq[mk] = v
out["descriptive_q36d"] = dq
Path(out_json).write_text(json.dumps(out, indent=1))
print(json.dumps(out["replication"], indent=1)); print("CLUSTER SENSITIVITY", json.dumps({k: v.get("label") for k, v in out["replication_cluster_bootstrap_sensitivity"]["per_model"].items()}), out["replication_cluster_bootstrap_sensitivity"]["overall"])
print("q36d", json.dumps(dq))
for k, c in out["cells"].items():
    print(k, "n", c["n"], "complete", c["complete"], "FULL", round(c["full"], 3), "testable", c["testable"], {a: f"{v['R']:.3f}[{v['ci90'][0]:.3f},{v['ci90'][1]:.3f}]" for a, v in c["arms"].items()}, c.get("TR5_by_lang", ""))
print("label mismatches", out["label_mismatch_stored_vs_recomputed"], "rows", len(rows))
