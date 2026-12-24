"""pub41 ZN2 analysis (written before any scored output).  Registration: [record ZN2, not released].
  python experiments/identities/read_span_and_rank/analyze.py pilot   -> per-model pilot summary (gain over the zero state, probe testability, identity checks of the par files)
  python experiments/identities/read_span_and_rank/analyze.py main    -> registered verdicts READ_GUIDED_WINS / READ_GUIDED_ORACLE_ONLY and CARRIER_PREDICTS_LOSS with bootstrap CIs and flip rates
Files: results/read_span_and_rank/{par,pilot,main_d1,main_d2}_<tag>.json (experiments/identities/read_span_and_rank/run.py).  Bootstrap seed 41299, 2000 resamples (documents; probe clusters)."""
from hybridmem import paths
import json, sys
from pathlib import Path
import numpy as np

ROOT = paths.RESULTS / "read_span_and_rank"
TAGS = ["q4b", "olmo", "h31", "g13", "mamba"]
HYB = ["q4b", "olmo", "h31"]
PURE = ["g13", "mamba"]
BASES = ["ng", "rg", "rgqk", "rgf", "plc", "rnd"]
NB = 2000
SEED = 41299
GAIN_BAR = 0.05          # nats, mean zero-state gain over the host on W1 (testable model)
GAIN_LO = 0.02           # lower 2.5 % bootstrap bound
FRAC = 0.9               # fraction of the full-state gain to keep
E_BAR = 2.0              # nats, median probe effect (host - donor run)
LAB_BAR = 0.8            # host label rate
DELTA_BAR = 0.3          # stream probes lose >= this much more than the keyed probe


def load(name):
    p = ROOT / name
    return json.load(open(p)) if p.exists() else None


def nll_arrays(R):
    docs = R["parts"]["nll"]
    names = R["conds"]
    w1 = np.array([[np.nan if x is None else x for x in d["w1"]] for d in docs], float)
    w2 = np.array([[np.nan if x is None else x for x in d["w2"]] for d in docs], float)
    return names, w1, w2, np.array([[np.nan if x is None else x for x in d["en"]] for d in docs], float)


def frac_curve(W, names, idx, basis, ranks, dk):
    """f[r] = mean_docs(zero - cond) / mean_docs(zero - host) over the document indices idx."""
    z, h = names.index("zero"), names.index("host")
    gain_h = np.nanmean(W[idx, z] - W[idx, h])
    out = {}
    for r in ranks:
        c = names.index(f"{basis}_{r}")
        ok = ~np.isnan(W[idx, c])
        out[r] = np.mean((W[idx, z] - W[idx, c])[ok]) / np.mean((W[idx, z] - W[idx, h])[ok]) if ok.any() else np.nan
    return out, gain_h


def rstar(f, ranks, dk):
    for r in ranks:
        if f[r] >= FRAC:
            return r
    return dk


def nll_verdict(R, win="w1", basis="rg", rng=None):
    names, w1, w2, en = nll_arrays(R)
    W = w1 if win == "w1" else w2
    dk = R["dk"]
    ranks = [2 ** i for i in range(int(np.log2(dk)))]
    n = W.shape[0]
    all_idx = np.arange(n)
    res = {"n_docs": n, "dk": dk}
    z, h = names.index("zero"), names.index("host")
    g = W[:, z] - W[:, h]
    rng = rng or np.random.default_rng(SEED)
    bs = [rng.integers(0, n, n) for _ in range(NB)]
    gb = np.array([g[i].mean() for i in bs])
    res["gain_host"] = float(g.mean())
    res["gain_host_ci"] = [float(np.percentile(gb, 2.5)), float(np.percentile(gb, 97.5))]
    res["testable"] = bool(g.mean() >= GAIN_BAR and np.percentile(gb, 2.5) >= GAIN_LO)
    res["f"], res["rstar"], rs_b = {}, {}, {}
    for b in BASES:
        f, _ = frac_curve(W, names, all_idx, b, ranks, dk)
        res["f"][b] = {str(r): float(v) for r, v in f.items()}
        res["rstar"][b] = rstar(f, ranks, dk)
        arr = []
        for i in bs:
            fb, _ = frac_curve(W, names, i, b, ranks, dk)
            arr.append(rstar(fb, ranks, dk))
        rs_b[b] = np.array(arr)
        res.setdefault("rstar_boot_median", {})[b] = float(np.median(arr))
    res["win_rg_vs_ng"] = {}
    for b in ("rg", "rgqk", "rgf", "plc", "rnd"):
        res["win_rg_vs_ng"][b] = bool(res["rstar"][b] <= res["rstar"]["ng"] / 2)
        res.setdefault("win_boot_share", {})[b] = float(np.mean(rs_b[b] <= rs_b["ng"] / 2))
    res["energy_mean"] = {b: {str(r): float(np.nanmean(en[:, names.index(f"{b}_{r}")])) for r in ranks} for b in BASES}
    return res


def margin(kind, meta, raw):
    raw = np.array(raw, float)
    if kind == "lang":
        i = {"fr": 0, "de": 1}[meta["host_lang"]]
        return raw[i] - raw[2]
    if kind == "topic":
        return raw[meta["host_idx"]] - raw[meta["donor_idx"]]
    return raw[1] - raw[0]


def label_ok(kind, meta, raw):
    raw = np.array(raw, float)
    if kind == "lang":
        i = {"fr": 0, "de": 1}[meta["host_lang"]]
        return float(raw[i] > raw[2] and raw[i] > raw[1 - i])
    if kind == "topic":
        return float(int(np.argmax(raw[:10])) == meta["host_idx"])
    return float(raw[1] > raw[0])


def probe_table(R, kind):
    """dict: names, M [units, conds] (nan for plc of the first unit), Mdon [units], cluster ids, label_ok host."""
    units = R["parts"][kind]
    names = R["conds"]
    M = np.array([[np.nan if r is None else margin(kind, u["meta"], r) for r in u["raw"]] for u in units], float)
    Md = np.array([margin(kind, u["meta"], u["don"]) for u in units], float)
    cl = [tuple(u["meta"]["cluster"]) if isinstance(u["meta"]["cluster"], list) else u["meta"]["cluster"] for u in units]     # JSON turns the (topic, query) tuple into a list
    lab = np.array([label_ok(kind, u["meta"], u["raw"][0]) for u in units], float)
    return dict(names=names, M=M, Md=Md, cl=cl, lab=lab, kind=kind)


def boot_idx(T, rng):
    """resample indices: facts / topic units by cluster id; lang by crossing topics and queries."""
    n = T["M"].shape[0]
    if T["kind"] == "lang":
        tops = sorted({c[0] for c in T["cl"]})
        qs = sorted({c[1] for c in T["cl"]})
        tt = rng.choice(tops, len(tops))
        qq = rng.choice(qs, len(qs))
        pos = {c: i for i, c in enumerate(T["cl"])}
        return np.array([pos[(t, q)] for t in tt for q in qq if (t, q) in pos])
    ids = sorted(set(T["cl"]))
    ch = rng.choice(ids, len(ids))
    by = {}
    for i, c in enumerate(T["cl"]):
        by.setdefault(c, []).append(i)
    return np.array([i for c in ch for i in by[c]])


def retention(T, cond, idx=None):
    """R = mean(M_cond - M_don) / mean(M_host - M_don) over units idx (units with a defined M_cond)."""
    c, h = T["names"].index(cond), T["names"].index("host")
    idx = np.arange(T["M"].shape[0]) if idx is None else idx
    ok = ~np.isnan(T["M"][idx, c])
    i = idx[ok]
    return float(np.mean(T["M"][i, c] - T["Md"][i]) / np.mean(T["M"][i, h] - T["Md"][i]))


def probe_testable(T):
    h = T["names"].index("host")
    E = T["M"][:, h] - T["Md"]
    return dict(median_E=float(np.median(E)), label_rate=float(T["lab"].mean()), n=int(len(E)), testable=bool(np.median(E) >= E_BAR and T["lab"].mean() >= LAB_BAR))


def boot_loss(T, cond, rng, nb=NB):
    out = np.empty(nb)
    for k in range(nb):
        out[k] = 1 - retention(T, cond, boot_idx(T, rng))
    return out


LOW_RANKS = [1, 2, 4, 8]


def contrast_at(R, cond, seed=SEED + 7, nb=1000):
    """per probe: loss, CI, testable; and for each stream probe delta vs fact with CI and pass flag (delta >= 0.3, lower CI > 0)."""
    tabs = {k: probe_table(R, k) for k in ("fact", "topic", "lang") if k in R["parts"] and R["parts"][k]}
    out = {}
    for k, T in tabs.items():
        lb = boot_loss(T, cond, np.random.default_rng(seed), nb)
        out[k] = dict(testable=probe_testable(T), loss=1 - retention(T, cond), boot=lb)
    if "fact" in out:
        for k in ("topic", "lang"):
            if k in out:
                d = out[k]["loss"] - out["fact"]["loss"]
                db = out[k]["boot"] - out["fact"]["boot"]
                out[k]["delta"], out[k]["delta_ci"] = float(d), [float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))]
                out[k]["delta_pass"] = bool(d >= DELTA_BAR and np.percentile(db, 2.5) > 0)
    return out


def low_rank_carrier(lab):
    """registered secondary R2b (Addendum A1): at fixed ranks r in {1, 2, 4, 8} under the norm-guided basis, a hybrid passes at r iff the R2 contrast holds in both draws at that r; the hybrid
    passes R2b iff some r passes in both draws; CARRIER_AT_LOW_RANK iff >= 2 hybrids pass and no defined pure model passes (STREAM_LOSS_NOT_SPECIFIC_LOW_RANK otherwise)."""
    res = {}
    for tag in TAGS:
        res[tag] = {}
        Rs = {d: load(f"main_{d}_{tag}.json") for d in ("d1", "d2")}
        if any(R is None for R in Rs.values()) or lab.get(tag) in ("MISSING", "UNTESTABLE"):
            res[tag] = None
            continue
        for r in LOW_RANKS:
            row = {}
            for d, R in Rs.items():
                c = contrast_at(R, f"ng_{r}")
                if "fact" not in c or not c["fact"]["testable"]["testable"]:
                    row[d] = None
                    continue
                ss = [k for k in ("topic", "lang") if k in c and c[k]["testable"]["testable"]]
                row[d] = dict(passes=bool(ss) and all(c[k]["delta_pass"] for k in ss), any_stream_pass=any(c[k].get("delta_pass") for k in ss),
                              detail={k: dict(loss=c[k]["loss"], delta=c[k].get("delta"), delta_ci=c[k].get("delta_ci")) for k in c})
            res[tag][r] = row
    hp, pp = {}, {}
    for tag in HYB:
        if res[tag] is None:
            hp[tag] = None
            continue
        hp[tag] = any(all(res[tag][r][d] is not None and res[tag][r][d]["passes"] for d in ("d1", "d2")) for r in LOW_RANKS)
    for tag in PURE:
        if res[tag] is None:
            pp[tag] = None
            continue
        pp[tag] = any(all(res[tag][r][d] is not None and res[tag][r][d]["any_stream_pass"] for d in ("d1", "d2")) for r in LOW_RANKS)
    ndef = sum(v is not None for v in hp.values())
    npass = sum(v is True for v in hp.values())
    neg = [t for t, v in pp.items() if v is True]
    verdict = "UNTESTABLE" if ndef < 2 else (("CARRIER_AT_LOW_RANK" if not neg else "STREAM_LOSS_NOT_SPECIFIC_LOW_RANK") if npass >= 2 else "CARRIER_NOT_SUPPORTED_LOW_RANK")
    return dict(hybrid_pass=hp, pure_contrast_present=pp, verdict=verdict, table=res)


def pilot():
    out = {}
    for tag in TAGS:
        P = load(f"par_{tag}.json")
        L = load(f"pilot_{tag}.json")
        o = {"par": None, "pilot": None}
        if P:
            chks = [d["chk"] for d in P["parts"]["nll"]]
            o["par"] = {k: (max(c[k] for c in chks) if not isinstance(chks[0][k], bool) else all(c[k] for c in chks)) for k in chks[0]}
            o["par_gates"] = {
                "seg_vs_oneshot_nll_meanabs<0.02": o["par"]["seg_vs_oneshot_nll_meanabs"] < 0.02,
                "host_rep<1e-4": o["par"]["host_rep_logit_maxabs"] < 1e-4,
                "full<5e-3": o["par"]["full_logit_maxabs"] < 5e-3,
                "span2_pos0<5e-3": o["par"]["span2_pos0_logit_maxabs"] < 5e-3,
                "rnd2_pos0>1e-2": min(c["rnd2_pos0_logit_maxabs"] for c in chks) > 1e-2,
                "zero_changes_nll>1e-3": min(c["zero_nll_shift"] for c in chks) > 1e-3,
                "energy_ng_ge_rnd,rg": bool(o["par"]["energy_ng_ge_rnd_r8"] and o["par"]["energy_ng_ge_rg_r8"])}
        if L:
            v = nll_verdict(L)
            o["pilot"] = {"nll": {k: v[k] for k in ("n_docs", "dk", "gain_host", "gain_host_ci", "testable", "rstar", "win_rg_vs_ng", "f")}, "timing": L.get("timing")}
            o["pilot"]["probes"] = {k: probe_testable(probe_table(L, k)) for k in ("fact", "topic", "lang") if k in L["parts"]}
        out[tag] = o
    (ROOT / "an_pilot.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    rng = np.random.default_rng(SEED)
    V = {}
    for tag in TAGS:
        V[tag] = {}
        for d in ("d1", "d2"):
            R = load(f"main_{d}_{tag}.json")
            if R is None or "nll" not in R["parts"]:
                continue
            V[tag][d] = {"w1": {b: None for b in ["rg"]}}
            V[tag][d]["w1"] = nll_verdict(R, "w1", rng=np.random.default_rng(SEED))
            V[tag][d]["w2"] = nll_verdict(R, "w2", rng=np.random.default_rng(SEED))
    # registered READ_GUIDED_WINS: per model, win (rg vs ng, W1) in both draws; models testable in both draws
    lab = {}
    for tag in TAGS:
        if not all(d in V[tag] for d in ("d1", "d2")):
            lab[tag] = "MISSING"
            continue
        test = all(V[tag][d]["w1"]["testable"] for d in ("d1", "d2"))
        win = all(V[tag][d]["w1"]["win_rg_vs_ng"]["rg"] for d in ("d1", "d2"))
        orc = all(V[tag][d]["w2"]["win_rg_vs_ng"]["rgf"] for d in ("d1", "d2"))
        lab[tag] = "UNTESTABLE" if not test else ("WIN" if win else ("ORACLE_ONLY" if orc else "NOWIN"))
    labqk = {}
    for tag in TAGS:
        if lab[tag] in ("MISSING", "UNTESTABLE"):
            labqk[tag] = lab[tag]
        else:
            labqk[tag] = "WIN" if all(V[tag][d]["w1"]["win_rg_vs_ng"]["rgqk"] for d in ("d1", "d2")) else "NOWIN"
    nt = sum(1 for t in TAGS if lab[t] in ("WIN", "NOWIN", "ORACLE_ONLY"))
    nwqk = sum(1 for t in TAGS if labqk[t] == "WIN")
    nw = sum(1 for t in TAGS if lab[t] == "WIN")
    no = sum(1 for t in TAGS if lab[t] in ("WIN", "ORACLE_ONLY"))
    verdict_qk = "UNTESTABLE" if nt < 4 else ("READ_GUIDED_QK_WINS" if nwqk >= 4 else "READ_GUIDED_QK_NOT_WINS")
    verdict_rg = "UNTESTABLE" if nt < 4 else ("READ_GUIDED_WINS" if nw >= 4 else ("READ_GUIDED_ORACLE_ONLY" if no >= 4 else "READ_GUIDED_NOT_WINS"))
    # CARRIER_PREDICTS_LOSS
    car = {}
    for tag in TAGS:
        car[tag] = {}
        if "d1" not in V[tag]:
            continue
        rs = V[tag]["d1"]["w1"]["rstar"]["rg"]
        dk = V[tag]["d1"]["w1"]["dk"]
        car[tag]["rstar_d1"] = rs
        car[tag]["rstar_d2"] = V[tag]["d2"]["w1"]["rstar"]["rg"] if "d2" in V[tag] else None
        car[tag]["defined"] = bool(rs < dk and lab[tag] not in ("UNTESTABLE", "MISSING"))
        cond = f"rg_{rs}"
        for d in ("d1", "d2"):
            R = load(f"main_{d}_{tag}.json")
            if R is None:
                continue
            tabs = {k: probe_table(R, k) for k in ("fact", "topic", "lang") if k in R["parts"] and R["parts"][k]}
            car[tag][d] = {}
            if rs >= dk:
                continue
            for k, T in tabs.items():
                pt = probe_testable(T)
                loss = 1 - retention(T, cond)
                lb = boot_loss(T, cond, np.random.default_rng(SEED + 7), 1000)
                car[tag][d][k] = dict(testable=pt, loss=loss, loss_ci=[float(np.percentile(lb, 2.5)), float(np.percentile(lb, 97.5))], boot=lb)
            if "fact" in car[tag][d]:
                kf = car[tag][d]["fact"]
                for k in ("topic", "lang"):
                    if k in car[tag][d]:
                        ks = car[tag][d][k]
                        delta = ks["loss"] - kf["loss"]
                        db = ks["boot"][:len(kf["boot"])] - kf["boot"][:len(ks["boot"])]
                        ks["delta"] = float(delta)
                        ks["delta_ci"] = [float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))]
                        ks["delta_pass"] = bool(delta >= DELTA_BAR and np.percentile(db, 2.5) > 0)
    def hyb_pass(tag):
        c = car[tag]
        if not c.get("defined"):
            return None
        res = []
        for d in ("d1", "d2"):
            if d not in c or "fact" not in c[d] or not c[d]["fact"]["testable"]["testable"]:
                return None
            ss = [k for k in ("topic", "lang") if k in c[d] and c[d][k]["testable"]["testable"]]
            if not ss:
                return None
            res.append(all(c[d][k]["delta_pass"] for k in ss))
        return all(res)
    hp = {t: hyb_pass(t) for t in HYB}
    pn = {}
    for t in PURE:
        c = car.get(t, {})
        if not c.get("defined"):
            pn[t] = None
            continue
        flags = []
        for d in ("d1", "d2"):
            if d in c and "topic" in c[d] and "fact" in c[d] and "delta_pass" in c[d]["topic"]:
                flags.append(c[d]["topic"]["delta_pass"])
        pn[t] = None if not flags else any(flags)      # True = the hybrid-style contrast also appears in the pure model
    ndef = sum(v is not None for v in hp.values())
    npass = sum(v is True for v in hp.values())
    neg_fail = [t for t, v in pn.items() if v is True]
    if ndef < 2:
        verdict_car = "UNTESTABLE"
    elif npass >= 2:
        verdict_car = "CARRIER_PREDICTS_LOSS" if not neg_fail else "STREAM_LOSS_NOT_SPECIFIC_TO_HYBRIDS"
    else:
        verdict_car = "CARRIER_NOT_SUPPORTED"
    low = low_rank_carrier(lab)
    for tag in car:
        for d in ("d1", "d2"):
            if d in car[tag]:
                for k in car[tag][d]:
                    car[tag][d][k].pop("boot", None)
    out = dict(read_guided=dict(labels=lab, n_testable=nt, n_win=nw, n_win_or_oracle=no, verdict=verdict_rg, labels_qk=labqk, n_win_qk=nwqk, verdict_qk=verdict_qk, carrier_low_rank=low), carrier=dict(hybrid_pass=hp, pure_contrast_present=pn, verdict=verdict_car, detail=car), nll=V)
    (ROOT / "an_main.json").write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    rgp = {k: v for k, v in out["read_guided"].items() if k != "carrier_low_rank"}
    lowp = {k: v for k, v in low.items() if k != "table"}
    print(json.dumps(dict(read_guided=rgp, carrier=dict(hybrid_pass=hp, pure_contrast_present=pn, verdict=verdict_car), carrier_low_rank=lowp), indent=1))


if __name__ == "__main__":
    {"pilot": pilot, "main": main}[sys.argv[1]]()
