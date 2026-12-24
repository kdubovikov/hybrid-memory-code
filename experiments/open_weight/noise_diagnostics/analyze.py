"""NS (wave 47) analysis (numpy only): python experiments/open_weight/noise_diagnostics/analyze.py DIR DRAW [TAG...]  -> DIR/an_ns_<draw>.{json,txt}
Per model: arm -> empty rate (fewer than 5 non-whitespace characters), host-language retention r = rH(arm) / rH(full), first-step KL(full || arm), EOS probability,
each with a cross bootstrap (items and questions resampled independently, 2,000 resamples, seed 47198 + draw number, 95 % percentile intervals); the arm - gauss
empty-rate difference (paired over resamples); reference gate; destructive / benign labels (advisory); NS1 table (median / IQR over items x heads, per layer third);
NS3 localisation; identity checks.  Language keep set from the H2H keep files (all five languages kept in every model)."""
import json, sys
from pathlib import Path
import numpy as np

from experiments.open_weight.noise_diagnostics import prompts as D

B_BOOT = 2000
MODELS = ["q4_chat", "q9_chat", "olmo_sft"]
NS2 = ["NS", "neg", "xitem", "rotK", "rotV", "rotKV", "gauss", "gK_in", "gK_out", "gV_in", "gV_out"]
NS3 = ["band_lo", "band_mid", "band_hi", "loo_lo", "loo_mid", "loo_hi"]


def arrays(res):
    items, nQ = res["items"], len(res["q"])
    nI = len(items)
    keep = set(res["keep"]) if res.get("keep") else set(D.LANGS)
    M = np.array([[1.0 if x["host"] in keep else 0.0 for _ in range(nQ)] for x in items])
    arms = list(res["batches"][0])
    E, H, KL, EO = {}, {}, {}, {}
    for a in arms:
        E[a] = np.array([[float(D.empty(res["batches"][q][a][i])) for q in range(nQ)] for i in range(nI)])
        H[a] = np.array([[float(D.lang_label(res["batches"][q][a][i]) == items[i]["host"]) for q in range(nQ)] for i in range(nI)])
        KL[a] = np.array([[res["first"][q][a]["kl"][i] for q in range(nQ)] for i in range(nI)])
        EO[a] = np.array([[res["first"][q][a]["eos"][i] for q in range(nQ)] for i in range(nI)])
    return arms, M, E, H, KL, EO


def boot_w(nI, nQ, seed):
    rng = np.random.default_rng(seed)
    W = np.empty((B_BOOT, nI, nQ))
    for b in range(B_BOOT):
        ci = np.bincount(rng.integers(0, nI, nI), minlength=nI).astype(float)
        cq = np.bincount(rng.integers(0, nQ, nQ), minlength=nQ).astype(float)
        W[b] = ci[:, None] * cq[None, :]
    return W


def mean_w(x, M, W):
    """x [nI, nQ]; W [B, nI, nQ] -> [B]"""
    w = W * M[None]
    return (w * x[None]).sum((1, 2)) / w.sum((1, 2))


def ci(v):
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [np.nan, np.nan]


def model_table(res, draw_no):
    arms, M, E, H, KL, EO = arrays(res)
    nI, nQ = M.shape
    W = boot_w(nI, nQ, 47198 + draw_no)
    one = np.ones((1, nI, nQ))
    bH_full = mean_w(H["full"], M, W)
    pt_full = float(mean_w(H["full"], M, one)[0])
    T = {}
    for a in arms:
        bE, bH, bK, bO = (mean_w(x[a], M, W) for x in (E, H, KL, EO))
        pE, pH, pK, pO = (float(mean_w(x[a], M, one)[0]) for x in (E, H, KL, EO))
        br = bH / np.where(bH_full > 0.05, bH_full, np.nan)
        T[a] = dict(empty=pE, empty_ci=ci(bE), r=pH / pt_full if pt_full > 0 else np.nan, r_ci=ci(br), rH=pH, kl=pK, kl_ci=ci(bK), eos=pO, eos_ci=ci(bO), n=int(M.sum()), _bE=bE)
    for a in arms:
        for g in ("gauss_x1", "gauss_x03"):
            if g in T and a.endswith(g[5:]):
                T[a]["d_empty_vs_gauss"] = T[a]["empty"] - T[g]["empty"]
                T[a]["d_empty_vs_gauss_ci"] = ci(T[a]["_bE"] - T[g]["_bE"])
    for a in arms:
        T[a].pop("_bE")
    return T


def labels(T):
    """advisory NS2 labels per scale: destructive iff empty >= half of gauss at that scale (and gauss > 0), benign iff <= 0.1."""
    out = {}
    for tag in ("x1", "x03"):
        g = T.get(f"gauss_{tag}", {}).get("empty", np.nan)
        for n in NS2 + NS3:
            a = f"{n}_{tag}"
            if a not in T:
                continue
            e = T[a]["empty"]
            out[a] = "destructive" if (g > 0 and e >= 0.5 * g and e > 0.1) else "benign" if e <= 0.1 else "intermediate"
    return out


def ns1_table(res, bands, lin):
    ns = res["ns1"]
    pos = {l: i for i, l in enumerate(lin)}
    out = {}
    for k, v in ns.items():
        A = np.array(v, dtype=float)                                         # [layer, row, head]
        row = {}
        for nm, ls in [("all", lin)] + [(b, bands[b]) for b in ("lo", "mid", "hi")]:
            x = A[[pos[l] for l in ls]].ravel()
            x = x[np.isfinite(x)]
            row[nm] = [float(np.median(x)), float(np.percentile(x, 25)), float(np.percentile(x, 75))] if len(x) else [np.nan] * 3
        out[k] = row
    return out


def ns3(T, tag):
    g = T.get(f"gauss_{tag}")
    if g is None or f"band_lo_{tag}" not in T:
        return None
    ge = g["empty"]
    b = {x: T[f"band_{x}_{tag}"]["empty"] for x in ("lo", "mid", "hi")}
    loc = [x for x in b if ge > 0 and b[x] >= 0.7 * ge and all(b[y] <= 0.2 for y in b if y != x)]
    return dict(gauss=ge, band=b, loo={x: T[f"loo_{x}_{tag}"]["empty"] for x in ("lo", "mid", "hi")}, localised=loc[0] if loc else None)


def gate(tag, T):
    g, n = T["gauss_x1"]["empty"], T["NS_x1"]["empty"]
    need = {"q4_chat": (">=", 0.5), "q9_chat": (">=", 0.9), "olmo_sft": ("<=", 0.05)}[tag]
    ok_g = g >= need[1] if need[0] == ">=" else g <= need[1]
    return dict(gauss_x1=g, NS_x1=n, rule=f"gauss {need[0]} {need[1]}, NS == 0", ok=bool(ok_g and n == 0))


def fmt(v, c):
    return f"{v:.2f} [{c[0]:.2f}, {c[1]:.2f}]"


def main():
    d, draw = Path(sys.argv[1]), sys.argv[2]
    tags = sys.argv[3:] or MODELS
    draw_no = int(draw[1:])
    OUT, txt = {}, []
    for t in tags:
        f = d / f"{t}_{draw}.json"
        if not f.exists():
            continue
        R = json.load(open(f))
        res = R["tasks"]["lang"]
        T = model_table(res, draw_no)
        OUT[t] = dict(table=T, labels=labels(T), gate=gate(t, T), ns1=ns1_table(res, R["bands"], R["lin"]), ns3={k: ns3(T, k) for k in ("x1", "x03")},
                      identity=R.get("identity"), orientation=R.get("orientation"), sec=R.get("sec"), ns1_qcount=res.get("ns1_qcount"))
        txt.append(f"## {t} {draw}  (n rows {T['full']['n']}, rH(full) {T['full']['rH']:.2f}, sec {R.get('sec')})")
        txt.append(f"gate: {OUT[t]['gate']}")
        txt.append(f"identity: {R.get('identity')}")
        txt.append("| arm | empty | r | KL first step | EOS prob | empty - gauss | label |")
        txt.append("|---|---|---|---|---|---|---|")
        for a, v in T.items():
            dd = fmt(v["d_empty_vs_gauss"], v["d_empty_vs_gauss_ci"]) if "d_empty_vs_gauss" in v else ""
            txt.append(f"| {a} | {fmt(v['empty'], v['empty_ci'])} | {fmt(v['r'], v['r_ci'])} | {fmt(v['kl'], v['kl_ci'])} | {fmt(v['eos'], v['eos_ci'])} | {dd} | {OUT[t]['labels'].get(a, '')} |")
        txt.append("NS1 (median [IQR] over items x heads; all / lo / mid / hi)")
        for k, row in OUT[t]["ns1"].items():
            txt.append(f"  {k}: " + "  ".join(f"{nm} {x[0]:.3g} [{x[1]:.3g}, {x[2]:.3g}]" for nm, x in row.items()))
        txt.append(f"NS3: {OUT[t]['ns3']}")
        txt.append("")
    (d / f"an_ns_{draw}.json").write_text(json.dumps(OUT, indent=1, default=float))
    (d / f"an_ns_{draw}.txt").write_text("\n".join(txt))
    print("\n".join(txt))


if __name__ == "__main__":
    main()
