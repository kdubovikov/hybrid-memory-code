"""Exploratory post-hoc E1/E2 summary (NLB-132, D10). Not part of the registered verdicts or the Holm family.
Usage: python analyze_answer_time_masking.py <results_dir>
R(arm) = sum follow(arm) / sum follow(FULL) over the same contexts (FULL from the registered step-B rows,
results_mask/*.jsonl). 90% CI = 5th-95th percentile of 2,000 bootstrap resamples of contexts (seed 20261224).
"""
import json, glob, sys, os, numpy as np
root = sys.argv[1]
out = {}
rng = np.random.default_rng(20261224)

def load(p):
    return [json.loads(l) for l in open(p)]

def boot(num, den, B=2000):
    n = len(num); idx = rng.integers(0, n, (B, n))
    d = den[idx].sum(1); r = np.where(d > 0, num[idx].sum(1) / np.maximum(d, 1), np.nan)
    return float(np.nanpercentile(r, 5)), float(np.nanpercentile(r, 95))

for mk in ["q27b", "q36d"]:
    full = {}
    for p in glob.glob(f"{root}/results_mask/{mk}_d4_L30000_mask_m3r*.jsonl"):
        for r in load(p): full[r["cid"]] = r
    qm = []
    for p in glob.glob(f"{root}/results_posthoc/{mk}_d4_L30000_qm_m3r*.jsonl"): qm += load(p)
    res = {"n_rows": len(qm), "shards": sorted(os.path.basename(p) for p in glob.glob(f"{root}/results_posthoc/{mk}_d4_L30000_qm_m3r*.jsonl"))}
    for kind in ["LANG", "KEY"]:
        rows = [r for r in qm if r["instr"] == kind]
        if not rows: continue
        ref = np.array([float(full[r["cid"]]["arms"]["FULL"]["follow"]) for r in rows])
        reftr = np.array([float(full[r["cid"]]["arms"]["TR5"]["follow"]) for r in rows])
        d = {"n": len(rows), "FULL(plain)": float(ref.mean()), "TR5(plain)": float(reftr.mean())}
        for arm in ["FULL-QM", "TR5-QM", "FULL-DMQM", "TR5-DMQM"]:
            v = np.array([float(r["arms"][arm]["follow"]) for r in rows])
            e = {"follow": float(v.mean())}
            if ref.sum() > 0:
                e["R_vs_FULL"] = float(v.sum() / ref.sum()); e["ci90"] = boot(v, ref)
            d[arm] = e
        if kind == "LANG":
            d["hook_calls_example"] = rows[0]["hook_calls"]
            # language of non-followers in TR5-QM
            d["nonfollow_TR5-QM"] = sum(1 for r in rows if not r["arms"]["TR5-QM"]["follow"])
        res[kind] = d
    out[mk] = res
    p = f"{root}/probe/probe_{mk}_L8000_DM.json"
    if os.path.exists(p):
        a = json.load(open(p)); b = json.load(open(f"{root}/probe/probe_{mk}_L8000.json"))
        out[mk]["E1_probe"] = {"signal_plain": b["signal_max_acc"], "signal_DM": a["signal_max_acc"],
                               "ctx_plain": b["max_ctx_acc"], "ctx_DM": a["max_ctx_acc"],
                               "ci90_DM": a["signal_ci90_docset_bootstrap"],
                               "shuffled_DM_max": a["shuffled"].get("max") if isinstance(a["shuffled"], dict) else None,
                               "layer_DM": a["signal_layer"]}
os.makedirs(f"{root}/analysis", exist_ok=True)
json.dump(out, open(f"{root}/analysis/posthoc.json", "w"), indent=1)
print(json.dumps(out, indent=1))
