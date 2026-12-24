"""ZJ4 analysis (numpy only; CPU).  python experiments/identities/passive_decay/analyze.py --dir results/passive_decay --tags q4b,g13,m2 --draws d1,d2 [--out summary.json]
python experiments/identities/passive_decay/analyze.py --selftest      (synthetic data with known kappa: checks the estimator, the bootstrap and the verdict rules)
Implements the verdict rules registered in [record ZJ4, not released] (section "Verdict rules").  Unit = host/donor passage pair; bootstrap = 2000 resamples of pairs, seed 37490.

kappa  = <E, dP> / ||dP||^2 on the read side = (X - P2) / P2: the component of the measured read-side error beyond the passive product that lies ALONG the passive product
         (0 = no correction, -1 = complete cancellation, +1 = the passive part doubles).  Per layer, window (tau 33-64 = W6, 129-256 = W8), summed over heads;
         a layer-window cell is informative iff P2(window) >= 1e-3 P2(tau = 1).  Per pair: mean of kappa over the informative layers of the group; groups: U (linear layer directly above a softmax layer),
         N (other linear layers except the lowest), ALL (all linear layers except the lowest).  The lowest linear layer is dropped (identity there).
rho    = sqrt(M2 / P2) (the card's norm ratio).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

W6, W8 = 5, 7
WIN_NAMES = {5: "tau33-64", 6: "tau65-128", 7: "tau129-256"}
MET = ["M2", "Mp2", "P2", "X", "E2", "G2", "MF2", "PF2", "GF2", "O2", "C2"]
MI = {m: i for i, m in enumerate(MET)}
NB = 2000
rng_seed = 37490


def boot_ci(x, seed=rng_seed, nb=NB):
    """mean and 95% percentile CI over entries of x (1-d, NaN dropped)"""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict(mean=np.nan, lo=np.nan, hi=np.nan, n=0)
    r = np.random.default_rng(seed)
    idx = r.integers(0, len(x), (nb, len(x)))
    bm = x[idx].mean(1)
    return dict(mean=float(x.mean()), lo=float(np.quantile(bm, 0.025)), hi=float(np.quantile(bm, 0.975)), n=int(len(x)))


def boot_diff(x, y, seed=rng_seed, nb=NB):
    """paired difference x - y over the same pairs"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    return boot_ci(x[m] - y[m], seed, nb)


def layer_groups(meta):
    Ls, soft = meta["Ls"], set(meta["soft"])
    low = Ls[0]
    rest = [(i, l) for i, l in enumerate(Ls) if l != low]
    g = {"ALL": [i for i, l in rest]}
    if soft:
        g["U"] = [i for i, l in rest if (l - 1) in soft]
        g["N"] = [i for i, l in rest if (l - 1) not in soft]
    return g


def per_pair_stat(win, pidx, widx, layers, kind, grp=None, thr=1e-3):
    """win [N, Lc, NW, NG, NM, NP] -> per-pair mean over informative layers of kappa (kind 'kappa') or log rho ('lrho') or e = sqrt(E2/P2) ('e'); NaN if none informative.
    grp: None = all heads, or head group index (0 = slowest third)."""
    w = win[:, layers][:, :, :, :, :, pidx]
    w = w.sum(3) if grp is None else w[:, :, :, grp]                   # [N, L, NW, NM]
    P2, X, M2, E2 = (w[:, :, widx, MI[k]] for k in ("P2", "X", "M2", "E2"))
    P20 = w[:, :, 0, MI["P2"]]
    inf = (P2 >= thr * P20) & (P2 > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        if kind == "kappa":
            v = (X - P2) / P2
        elif kind == "lrho":
            v = 0.5 * np.log(M2 / P2)
        else:
            v = np.sqrt(E2 / P2)
    v = np.where(inf, v, np.nan)
    cnt = inf.sum(1)
    with np.errstate(invalid="ignore"):
        out = np.nanmean(np.where(inf, v, np.nan), axis=1)
    out[cnt == 0] = np.nan
    return out, cnt


def load(d, tag, draw):
    z = np.load(Path(d) / f"{tag}_{draw}.npz")
    meta = json.load(open(Path(d) / f"{tag}_{draw}.meta.json"))
    ok = np.array([c["ok"] for c in meta["checks"]][: len(z["win"])])
    return {k: z[k] for k in z.files}, meta, ok


def analyse_model(arrs, meta, ok):
    win = arrs["win"][ok]
    pn = meta["pairs"]
    groups = layer_groups(meta)
    res = dict(pairs=pn, n_pairs=int(ok.sum()), n_bad=int((~ok).sum()), layers=groups, kappa={}, lrho={}, e={}, kappa_slow={}, cells={})
    for gname, layers in groups.items():
        for arm in pn:
            pi = pn.index(arm)
            for w in (W6, W8):
                k, cnt = per_pair_stat(win, pi, w, layers, "kappa")
                res["kappa"][f"{gname}/{arm}/{WIN_NAMES[w]}"] = boot_ci(k)
                res["cells"][f"{gname}/{arm}/{WIN_NAMES[w]}"] = float(cnt.mean())
                res["lrho"][f"{gname}/{arm}/{WIN_NAMES[w]}"] = boot_ci(per_pair_stat(win, pi, w, layers, "lrho")[0])
                res["e"][f"{gname}/{arm}/{WIN_NAMES[w]}"] = boot_ci(per_pair_stat(win, pi, w, layers, "e")[0])
                res["kappa_slow"][f"{gname}/{arm}/{WIN_NAMES[w]}"] = boot_ci(per_pair_stat(win, pi, w, layers, "kappa", grp=0)[0])
    # realised matching of the random arm to the swap at the first read position (tau = 1), per layer group: sqrt(M2_rand / M2_swap) (registered target 1; reported, not a gate)
    res["rand_match_tau1"] = {}
    for gname, layers in groups.items():
        w = win[:, layers][:, :, 0].sum(2)                        # [N, L, NM, NP]
        r_ = np.sqrt(w[:, :, MI["M2"], pn.index("rand")] / np.maximum(w[:, :, MI["M2"], pn.index("swap")], 1e-30))
        res["rand_match_tau1"][gname] = dict(mean=float(r_.mean()), lo=float(r_.min()), hi=float(r_.max()))
    # D1: decay / erase split of the exact single-layer survival: sqrt(P2/G2) = passive read-side error relative to the gate-only product (erase factor), and PF2/GF2 for the full state; swap arm
    res["erase_split"] = {}
    for gname, layers in groups.items():
        for w in (W6, W8):
            ww = win[:, layers][:, :, w, :, :, :][..., pn.index("swap")].sum(2)       # [N, L, NM]
            r_ = np.sqrt(ww[:, :, MI["P2"]] / np.maximum(ww[:, :, MI["G2"]], 1e-30))
            rf = np.sqrt(ww[:, :, MI["PF2"]] / np.maximum(ww[:, :, MI["GF2"]], 1e-30))
            res["erase_split"][f"{gname}/{WIN_NAMES[w]}"] = dict(read=boot_ci(np.nanmean(r_, 1)), full=boot_ci(np.nanmean(rf, 1)))
    # contrasts
    res["contrast"] = {}
    for w in (W6, W8):
        wn = WIN_NAMES[w]
        kk = lambda g, arm: per_pair_stat(win, pn.index(arm), w, groups[g], "kappa")[0]  # noqa: E731
        if "U" in groups:
            res["contrast"][f"U-N/swap/{wn}"] = boot_diff(kk("U", "swap"), kk("N", "swap"))
            if "swap_p" in pn:
                res["contrast"][f"U swap_p-swap/{wn}"] = boot_diff(kk("U", "swap_p"), kk("U", "swap"))
        res["contrast"][f"ALL swap-rand/{wn}"] = boot_diff(kk("ALL", "swap"), kk("ALL", "rand"))
        res["contrast"][f"ALL swap-full/{wn}"] = boot_diff(kk("ALL", "swap"), kk("ALL", "full"))
    return res


def verdict(per_draw):
    """per_draw: {draw: analyse_model result}.  Returns the registered labels for one model."""
    draws = sorted(per_draw)
    hy = "U" in per_draw[draws[0]]["layers"]
    G = "U" if hy else "ALL"
    wns = [WIN_NAMES[W6], WIN_NAMES[W8]]

    def allc(f):
        return all(f(per_draw[d], w) for d in draws for w in wns)
    k = lambda r, arm, w: r["kappa"][f"{G}/{arm}/{w}"]  # noqa: E731
    pc = allc(lambda r, w: k(r, "reset", w)["hi"] <= -0.8)
    nocorr = allc(lambda r, w: k(r, "swap", w)["lo"] >= -0.2)
    out = dict(group=G, positive_control_passes=bool(pc), NOCORR_swap=bool(nocorr), NOCORR_rand=bool(allc(lambda r, w: k(r, "rand", w)["lo"] >= -0.2)))
    if hy and "swap_p" in per_draw[draws[0]]["pairs"]:
        strong = allc(lambda r, w: k(r, "swap", w)["hi"] <= -0.5)
        out["CORR_strong_swap"] = bool(strong)
        out["CORR_CACHE"] = bool(strong and allc(lambda r, w: k(r, "swap_p", w)["lo"] >= -0.2))
        out["CORR_OTHER"] = bool(strong and allc(lambda r, w: k(r, "swap_p", w)["hi"] <= -0.5))
        out["U_corrected_more_than_N"] = bool(allc(lambda r, w: r["contrast"][f"U-N/swap/{w}"]["hi"] <= -0.3))
    else:
        out["CORR_strong_swap"] = bool(allc(lambda r, w: k(r, "swap", w)["hi"] <= -0.5))
    out["AMPLIFY_swap"] = bool(allc(lambda r, w: k(r, "swap", w)["lo"] > 0.2))
    out["STRICT_PASSIVE_rho"] = bool(allc(lambda r, w: np.exp(r["lrho"][f"{G}/swap/{w}"]["lo"]) >= 0.8 and np.exp(r["lrho"][f"{G}/swap/{w}"]["hi"]) <= 1.25))
    if not pc:
        label = "UNDETERMINED (positive control did not reach kappa <= -0.8)"
    elif out.get("CORR_CACHE"):
        label = "CORRECTION BY THE CACHE (landmark fix): SA3 refuted"
    elif out.get("CORR_OTHER"):
        label = "STATE IS CORRECTED, NOT THROUGH SOFTMAX OUTPUTS"
    elif nocorr:
        label = "NO CORRECTION: open loop (SA3 core supported)"
    else:
        label = "PARTIAL (no rule met)"
    out["label"] = label
    return out


# ------------------------------------------------------------------------------------------------ token-level (EA-1.4, F6 step)
def token_level(arrs, meta, ok):
    rows = meta["rows"]
    ix = {r: i for i, r in enumerate(rows)}
    ent, kl, nl, se, hid = arrs["ent"][ok], arrs["kl"][ok], arrs["nlflag"][ok], arrs["seflag"][ok], arrs["hid"][ok]
    out = {}
    e16 = ent[:, :, :16].mean(2)                                        # [N, R]
    for nm, ref in (("host", "host"), ("donor", "donor"), ("full", "full")):
        out[f"D_ent(swap-{nm}) tau1-16"] = boot_diff(e16[:, ix["swap"]], e16[:, ix[ref]])
    out["D_ent(rand-host) tau1-16"] = boot_diff(e16[:, ix["rand"]], e16[:, ix["host"]])
    e1 = ent[:, :, 0]
    out["D_ent(swap-host) tau1"] = boot_diff(e1[:, ix["swap"]], e1[:, ix["host"]])
    m16 = arrs["mar"][ok][:, :, :16].mean(2)
    out["D_margin(swap-host) tau1-16"] = boot_diff(m16[:, ix["swap"]], m16[:, ix["host"]])
    # KL levels
    for arm in [r for r in ("swap", "rand", "swap_p", "rand_p", "full", "revc", "reset") if r in ix]:
        for nm, (a, b) in {"tau1-16": (0, 16), "tau33-64": (32, 64), "tau129-256": (128, 256), "tau257-511": (256, 511)}.items():
            out[f"KL(host||{arm}) {nm}"] = boot_ci(kl[:, ix[arm], a:b].mean(1))
    # F6 step: log KL after minus before, boundary tokens minus control tokens, per pair
    g = np.random.default_rng(37491)
    n = kl.shape[2]
    for flag, fn in (("newline", nl), ("sentence_end", se)):
        vals = []
        for i in range(kl.shape[0]):
            lk = np.log(kl[i, ix["swap"]] + 1e-6)
            pos = [s for s in range(24, n - 24) if fn[i, s]]
            ctl = [s for s in range(24, n - 24) if not fn[i, s] and not nl[i, s] and not se[i, s]]
            if len(pos) < 2 or len(ctl) < 2:
                vals.append(np.nan); continue
            ctl = g.choice(ctl, size=min(len(ctl), 4 * len(pos)), replace=False)
            st = lambda s: lk[s + 1:s + 9].mean() - lk[s - 8:s].mean()  # noqa: E731
            vals.append(np.mean([st(s) for s in pos]) - np.mean([st(s) for s in ctl]))
        out[f"F6 step (log KL after-before, {flag} minus control)"] = boot_ci(vals)
    return out


# ------------------------------------------------------------------------------------------------ probe (secondary)
def auc(score, y):
    s, y = np.asarray(score), np.asarray(y)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def probe(arrs, meta, ok, folds=6):
    """dual-form ridge classifier on standardised features (mean of the final-norm hidden state over tau 1-8); leave-pairs-out folds; the unit is the pair."""
    hid = arrs["hid"][ok].astype(np.float32)                           # [N, 4 (host, swap, full, rand), 8, d]
    N = hid.shape[0]
    f = hid.mean(2)
    names = ["host", "swap", "full", "rand"]
    tasks = {"swap_vs_host+full": (1, [0, 2]), "rand_vs_host+full": (3, [0, 2]), "swap_vs_full": (1, [2]), "swap_vs_host": (1, [0])}
    out = {}
    rr = np.random.default_rng(37492)
    fold = rr.permutation(N) % folds
    res = {}
    for tn, (pos, negs) in tasks.items():
        rows = [(i, pos, 1) for i in range(N)] + [(i, ng, 0) for i in range(N) for ng in negs]
        X = np.stack([f[i, r] for i, r, _ in rows]); y = np.array([lab for *_, lab in rows]); pid = np.array([i for i, *_ in rows])
        sc = np.zeros(len(y))
        for k in range(folds):
            te, tr = fold[pid] == k, fold[pid] != k
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            Xt, Xe = (X[tr] - mu) / sd, (X[te] - mu) / sd
            K = Xt @ Xt.T / Xt.shape[1]
            al = np.linalg.solve(K + np.eye(len(K)), 2.0 * y[tr] - 1)
            sc[te] = Xe @ Xt.T @ al / Xt.shape[1]
        res[tn] = (sc, y, pid)
        # bootstrap over pairs
        a0 = auc(sc, y)
        bs = []
        for _ in range(500):
            sel = rr.integers(0, N, N)
            idx = np.concatenate([np.where(pid == s)[0] for s in sel])
            bs.append(auc(sc[idx], y[idx]))
        out[f"AUC {tn}"] = dict(mean=a0, lo=float(np.nanquantile(bs, 0.025)), hi=float(np.nanquantile(bs, 0.975)), n=int(N))
    # paired difference swap-vs-(host+full) minus rand-vs-(host+full) over the same pairs
    s1, y1, p1 = res["swap_vs_host+full"]; s2, y2, p2 = res["rand_vs_host+full"]
    bs = []
    for _ in range(500):
        sel = rr.integers(0, N, N)
        i1 = np.concatenate([np.where(p1 == s)[0] for s in sel]); i2 = np.concatenate([np.where(p2 == s)[0] for s in sel])
        bs.append(auc(s1[i1], y1[i1]) - auc(s2[i2], y2[i2]))
    d0 = out["AUC swap_vs_host+full"]["mean"] - out["AUC rand_vs_host+full"]["mean"]
    out["AUC diff swap - rand"] = dict(mean=d0, lo=float(np.nanquantile(bs, 0.025)), hi=float(np.nanquantile(bs, 0.975)), n=int(N))
    return out


def flags(tl, pr):
    """registered secondary rules (per draw): EA-1.4 entropy rules, probe rules, F6 step rule"""
    o = {}
    sh, sd, sf = tl["D_ent(swap-host) tau1-16"], tl["D_ent(swap-donor) tau1-16"], tl["D_ent(swap-full) tau1-16"]
    o["EA14_card_refuted (entropy over both parents host and donor-own >= 0.3, CI lower bounds)"] = bool(sh["lo"] >= 0.3 and sd["lo"] >= 0.3)
    o["EA14_card_supported (swap within 0.05 nats of the donor's own run, CI inside)"] = bool(sd["lo"] >= -0.05 and sd["hi"] <= 0.05)
    o["EA14_ctrl_refuted (entropy over host and over the consistent swap >= 0.3, CI lower bounds)"] = bool(sh["lo"] >= 0.3 and sf["lo"] >= 0.3)
    if "AUC swap_vs_full" in pr:
        o["probe_conflict_decodable (AUC swap vs consistent swap >= 0.8)"] = bool(pr["AUC swap_vs_full"]["mean"] >= 0.8)
        o["probe_swap_no_better_than_rand (AUC diff CI upper < 0.05)"] = bool(pr["AUC diff swap - rand"]["hi"] < 0.05)
    for k, v in tl.items():
        if k.startswith("F6 step"):
            o[f"{k}: supported (mean <= -0.1 and CI upper < 0)"] = bool(v["mean"] <= -0.1 and v["hi"] < 0)
    return o


# ------------------------------------------------------------------------------------------------ main
def fmt(c):
    return f"{c['mean']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}] (n={c['n']})" if c["n"] else "n/a"


def selftest():
    r = np.random.default_rng(1)
    N, Lc, NW, NG, NP = 24, 6, 9, 3, 7
    pn = ["swap", "rand", "swap_p", "rand_p", "full", "cons_rev", "reset"]
    meta = dict(Ls=[0, 1, 2, 4, 5, 6], soft=[3], pairs=pn, rows=["host", "swap", "revc", "full", "donor", "rand", "swap_p", "rand_p", "reset"],
                checks=[dict(ok=True)] * N)

    def make(kap):
        win = np.zeros((N, Lc, NW, NG, len(MET), NP), np.float32)
        decay = np.exp(-0.01 * np.array([1, 2.5, 6, 12, 24, 48, 96, 192, 384]))
        for pi, nm in enumerate(pn):
            kk = kap.get(nm, 0.0)
            for w in range(NW):
                P2 = 100 * decay[w] ** 2 * (1 + 0.1 * r.standard_normal((N, Lc, NG)))
                E2 = 0.3 * P2 + 0.05
                X = P2 * (1 + kk) + 0.02 * r.standard_normal(P2.shape) * np.sqrt(P2)
                win[:, :, w, :, MI["P2"], pi] = P2; win[:, :, w, :, MI["X"], pi] = X
                win[:, :, w, :, MI["E2"], pi] = E2; win[:, :, w, :, MI["M2"], pi] = P2 + E2 + 2 * (X - P2)
        return win
    for name, kap, want in (("no correction", dict(reset=-1.0), "NO CORRECTION"), ("cache correction", dict(reset=-1.0, swap=-0.7), "CORRECTION BY THE CACHE"),
                            ("correction not via cache", dict(reset=-1.0, swap=-0.7, swap_p=-0.7), "NOT THROUGH SOFTMAX"), ("no positive control", dict(), "UNDETERMINED")):
        win = make(kap)
        pd = {d: analyse_model(dict(win=win), meta, np.ones(N, bool)) for d in ("d1", "d2")}
        v = verdict(pd)
        print(f"{name:28s} -> {v['label']}   kappa_U(swap, W6) = {fmt(pd['d1']['kappa']['U/swap/tau33-64'])}   reset {fmt(pd['d1']['kappa']['U/reset/tau33-64'])}")
        assert want in v["label"], (name, v)
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/passive_decay"); ap.add_argument("--tags", default="q4b,g13,m2"); ap.add_argument("--draws", default="d1,d2")
    ap.add_argument("--out", default=None); ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--w8", default="", help="registered fallback, e.g. q4b=6: window index 6 (tau 65-128) replaces W8 for that tag (decided from dev counts of informative layers, not from kappa)")
    ap.add_argument("--counts", action="store_true", help="print only the mean number of informative layers per pair (dev use); no kappa is printed")
    ap.add_argument("--reset-only", action="store_true", help="print only the positive-control arm (dev use)")
    a = ap.parse_args()
    global W8
    over = dict(x.split("=") for x in a.w8.split(",") if x)
    if a.selftest:
        return selftest()
    summary = {}
    for tag in a.tags.split(","):
        per_draw, tl, pr = {}, {}, {}
        W8 = int(over.get(tag, 7))
        for d in a.draws.split(","):
            try:
                arrs, meta, ok = load(a.dir, tag, d)
            except FileNotFoundError:
                continue
            per_draw[d] = analyse_model(arrs, meta, ok)
            if a.counts:
                r = per_draw[d]
                print(f"{tag}/{d}: valid pairs {r['n_pairs']}; mean informative layers per pair (swap arm / reset arm): " + "; ".join(f"{k}: {v:.1f}" for k, v in r["cells"].items() if k.split("/")[1] in ("swap", "reset")))
                continue
            tl[d] = token_level(arrs, meta, ok)
            try:
                pr[d] = probe(arrs, meta, ok)
            except Exception as ex:  # noqa: BLE001
                pr[d] = dict(error=str(ex))
        if not per_draw or a.counts:
            continue
        summary[tag] = dict(per_draw=per_draw, token=tl, probe=pr)
        if not a.reset_only:
            summary[tag]["flags"] = {d: flags(tl[d], pr[d]) for d in tl if "error" not in pr.get(d, {})}
        if len(per_draw) == len(a.draws.split(",")) and not a.reset_only:
            summary[tag]["verdict"] = verdict(per_draw)
        print(f"\n===== {tag} =====")
        for d, r in per_draw.items():
            print(f"-- {d}: {r['n_pairs']} valid pairs ({r['n_bad']} failing identity checks); layer groups " + str({k: len(v) for k, v in r['layers'].items()}))
            for key, c in r["kappa"].items():
                if key.split("/")[1] in (("reset",) if a.reset_only else ("swap", "swap_p", "rand", "rand_p", "full", "cons_rev", "reset")):
                    print(f"   kappa {key:32s} {fmt(c)}   informative layers/pair {r['cells'][key]:.1f}")
        for d, fl in summary[tag].get("flags", {}).items():
            for k, v in fl.items():
                print(f"   [{d}] {k}: {v}")
        for d in tl:
            for k, v in tl[d].items():
                if k.startswith(("D_ent", "D_margin", "F6", "KL(host||swap)", "KL(host||rand)", "KL(host||full)")):
                    print(f"   [{d}] {k}: {fmt(v)}")
        for d in pr:
            for k, v in pr[d].items():
                if k.startswith("AUC"):
                    print(f"   [{d}] {k}: {fmt(v)}")
        if "verdict" in summary[tag]:
            print("VERDICT", json.dumps(summary[tag]["verdict"]))
    if a.out and not a.reset_only:
        json.dump(summary, open(a.out, "w"), indent=1, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o))


if __name__ == "__main__":
    main()
