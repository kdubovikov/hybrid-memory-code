"""ZK3 analysis.  usage: python experiments/identities/orthogonal_edit/analyze.py A DIR [--tags q4b,olmo,g13,m2] [--prim q4b=e,olmo=e,g13=e,m2=e] [--draws d1,d2]   (Part A, teacher-forced)
                      python experiments/identities/orthogonal_edit/analyze.py selftest
Part A: reads DIR/{tag}_{draw}.npz and .meta.json written by experiments/identities/orthogonal_edit/run_teacher_forced.py; computes the registered effects and verdicts ([record ZK3, not released], Part A registration)
and writes DIR/an_A.json and DIR/an_A.txt.  Unit of analysis = passage pair; bootstrap over pairs (2000 resamples, seed 38390), paired across arms.
Definitions per pair and arm a, window W (W1 = readouts j < 16, W2 = 16 <= j < 63, ALL):
  e_W   = mean_j [(muD_a - muD_host) - (muR_a - muR_host)]          topic effect (class-level mass of the donor-topic class minus that of a random class)
  KL_W  = mean_j KL(host || a)                                       total effect
  G_W   = sqrt( sum_{layers, heads} mean_{j in W} ||W^T qt_j||^2 )   realised first-order read norm of the write W (adjoint queries of the clean host run)
  A_W   = sum_{l,h} mean_j <W^T qt_j, X^T qt_j> / sum_{l,h} mean_j ||X^T qt_j||^2   read aligned with the natural write X (= d for raw_d)"""
import json, sys
from pathlib import Path
import numpy as np

SEEDB = 38390
NB = 2000
WI = {"W1": slice(0, 16), "W2": slice(16, 63), "ALL": slice(0, 63)}
WG = {"W1": 0, "W2": 1, "ALL": 2}
DOSES = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0]


def dn(d):
    return f"{d:g}"


class Data:
    def __init__(self, z, meta, prim):
        self.names = meta["arms"]
        self.ix = {k: i for i, k in enumerate(self.names)}
        self.P = z["muD"].shape[0]
        self.meta = meta
        self.prim = prim
        muD, muR, kl, g2, x2 = z["muD"], z["muR"], z["kl"], z["g2"], z["x2"]
        h = self.ix["host"]
        self.e, self.KL, self.G, self.A = {}, {}, {}, {}
        den = g2[:, self.ix["swapS"]].sum((1, 2))                     # [P,3] raw unit read energy per window, summed over layers and heads
        assert den.shape == (self.P, 3), den.shape
        self.den = den
        for w, sl in WI.items():
            dd = (muD - muD[:, h:h + 1]) - (muR - muR[:, h:h + 1])
            self.e[w] = dd[..., sl].mean(-1)                             # [P,R]
            self.KL[w] = kl[..., sl].mean(-1)                            # [P,R]
            self.G[w] = np.sqrt(g2[..., WG[w]].sum((-1, -2)))             # [P,R]
            self.A[w] = x2[..., WG[w]].sum((-1, -2)) / den[:, None, WG[w]]
        for d_ in (0.5, 1.0, 2.0):
            if f"raw_{d_:g}" in self.ix:
                assert np.allclose(self.A["W1"][:, self.ix[f"raw_{d_:g}"]], d_, rtol=2e-3), (d_, self.A["W1"][:3, self.ix[f"raw_{d_:g}"]])
        self.cap = z["cap"].mean((-1, -2))                              # [P,R] share of heads capped
        self.rank = z["rank"]

    def eff(self, w="W1", kind=None):
        return (self.e if (kind or self.prim) == "e" else self.KL)[w]

    def col(self, M, a):
        return M[:, self.ix[a]]


def make_boot(P):
    rng = np.random.default_rng(SEEDB)
    return rng.integers(0, P, size=(NB, P))


def ci(v, point=None):
    lo, hi = np.percentile(v, [2.5, 97.5])
    return (float(np.mean(v) if point is None else point), float(lo), float(hi))


def bmean(x, boots):
    return x[boots].mean(1)


def bratio(num, den, boots):
    return bmean(num, boots) / bmean(den, boots)


def fmt(t, n=3):
    return f"{t[0]:.{n}g} [{t[1]:.{n}g}, {t[2]:.{n}g}]"


def inside(c, lo, hi):
    return bool(c[1] >= lo and c[2] <= hi)


def verdicts(D, boots, out, say):
    ix = D.ix
    prim = D.prim
    E = lambda a, w="W1": D.col(D.eff(w), a)      # noqa: E731
    K = lambda a, w="W1": D.col(D.KL[w], a)       # noqa: E731
    res = {}
    # ---- V1 exact null
    klraw = K("raw_1").mean()
    eraw = abs(D.col(D.e["W1"], "raw_1").mean())
    v1 = {}
    for a in ("null_1", "null_4", "rawnull_1", "rawnull_4", "rawnullS_1", "rawnullS_4"):
        v1[a] = dict(KL_W1=float(K(a).mean()), ratio_KL=float(K(a).mean() / klraw), e_W1=float(D.col(D.e["W1"], a).mean()), ratio_e=float(abs(D.col(D.e["W1"], a).mean()) / eraw))
    res["V1"] = dict(cells=v1, label="NULL_INERT" if all(c["ratio_KL"] <= 0.02 and c["ratio_e"] <= 0.05 for c in v1.values()) else "NULL_ACTS")
    # ---- V2 span suffices
    v2 = {}
    for d in (0.5, 1.0, 2.0):
        c = bratio(E(f"rawspan_{dn(d)}"), E(f"raw_{dn(d)}"), boots)
        ck = bratio(K(f"rawspan_{dn(d)}"), K(f"raw_{dn(d)}"), boots)
        v2[dn(d)] = dict(ratio=ci(c, E(f"rawspan_{dn(d)}").mean() / E(f"raw_{dn(d)}").mean()), ratio_KL=ci(ck, K(f"rawspan_{dn(d)}").mean() / K(f"raw_{dn(d)}").mean()))
    res["V2"] = dict(cells=v2, label="SPAN_SUFFICES" if all(inside(c["ratio"], 0.67, 1.5) for c in v2.values()) else "NULL_PART_MATTERS")
    # ---- V3 null content irrelevant at equal read vectors
    v3 = {}
    for k in (4.0, 16.0):
        c = bratio(E(f"rawsn_{dn(k)}"), E("rawspan_1"), boots)
        ck = bratio(K(f"rawsn_{dn(k)}"), K("rawspan_1"), boots)
        v3[dn(k)] = dict(ratio=ci(c, E(f"rawsn_{dn(k)}").mean() / E("rawspan_1").mean()), ratio_KL=ci(ck, K(f"rawsn_{dn(k)}").mean() / K("rawspan_1").mean()))
    res["V3"] = dict(cells=v3, label="NULL_CONTENT_IRRELEVANT" if all(inside(c["ratio"], 0.67, 1.5) for c in v3.values()) else "NULL_CONTENT_MATTERS")
    # ---- V4 read norm suffices?
    v4, n_in, n_below = {}, 0, 0
    for d in (0.5, 1.0, 2.0):
        c = bratio(E(f"spanrm_{dn(d)}"), E(f"raw_{dn(d)}"), boots)
        t = ci(c, E(f"spanrm_{dn(d)}").mean() / E(f"raw_{dn(d)}").mean())
        v4[dn(d)] = dict(ratio=t, ratio_KL=ci(bratio(K(f"spanrm_{dn(d)}"), K(f"raw_{dn(d)}"), boots)), cap_share=float(D.cap[:, ix[f"spanrm_{dn(d)}"]].mean()),
                         A_W1=float(D.col(D.A["W1"], f"spanrm_{dn(d)}").mean()), G_ratio_W1=float(D.col(D.G["W1"], f"spanrm_{dn(d)}").mean() / D.col(D.G["W1"], f"raw_{dn(d)}").mean()))
        n_in += inside(t, 0.5, 2.0)
        n_below += bool(t[2] < 0.5)
    res["V4"] = dict(cells=v4, label="READ_NORM_SUFFICES" if n_in >= 2 else ("READ_NORM_INSUFFICIENT" if n_below >= 2 else "MIXED"))
    # ---- V5 aligned-gain calibration curve from raw_d
    arms5 = ["spanrm_0.5", "spanrm_1", "spanrm_2", "rawr_1", "span_1"]
    cal = [f"raw_{dn(d)}" for d in DOSES]

    def pred(arm, idx):
        xs = np.array([D.col(D.A["W1"], c)[idx].mean() for c in cal])
        ys = np.array([max(E(c)[idx].mean(), 1e-9) for c in cal])
        A = D.col(D.A["W1"], arm)[idx].mean()
        if not (xs[0] <= A <= xs[-1]) or A <= 0:
            return None, A
        return float(np.exp(np.interp(np.log(A), np.log(xs), np.log(ys)))), A
    v5, ok5, bad5 = {}, 0, 0
    allidx = np.arange(D.P)
    for arm in arms5:
        ph, A = pred(arm, allidx)
        if ph is None:
            v5[arm] = dict(A_W1=float(A), inside=False)
            continue
        act = E(arm).mean()
        r = np.log2(max(act, 1e-9) / ph)
        rb = []
        for b in boots[:600]:
            p_, _ = pred(arm, b)
            if p_ is not None:
                rb.append(np.log2(max(E(arm)[b].mean(), 1e-9) / p_))
        t = ci(np.array(rb), r)
        v5[arm] = dict(A_W1=float(A), inside=True, effect=float(act), predicted=ph, log2_ratio=t)
        ok5 += inside(t, -1.0, 1.0)
        bad5 += bool(t[1] > 1.0 or t[2] < -1.0)
    n_ins = sum(1 for v in v5.values() if v.get("inside"))
    res["V5"] = dict(cells=v5, n_inside=n_ins, label=("ALIGNED_GAIN_COLLAPSE" if n_ins >= 3 and ok5 == n_ins else ("NO_COLLAPSE" if n_ins >= 3 and bad5 >= 1 else "INCONCLUSIVE")))
    # ---- V6 random content at equal read norm
    c6 = bratio(D.col(D.e["W1"], "randrm_1"), D.col(D.e["W1"], "raw_1"), boots)
    res["V6"] = dict(ratio_e=ci(c6, D.col(D.e["W1"], "randrm_1").mean() / D.col(D.e["W1"], "raw_1").mean()), KL_randrm_1=float(K("randrm_1").mean()), KL_randF_1=float(K("randF_1").mean()), KL_raw_1=float(K("raw_1").mean()),
                     cap_randrm=float(D.cap[:, ix["randrm_1"]].mean()), label="RANDOM_READ_MATCHED_INERT_ON_TOPIC" if np.percentile(c6, 97.5) < 0.5 else "RANDOM_READ_MATCHED_ACTS_ON_TOPIC")
    # ---- V7 placement matters at equal Frobenius norm (power check for V4)
    c7 = bratio(K("span_1"), K("rawr_1"), boots)
    res["V7"] = dict(ratio_KL=ci(c7, K("span_1").mean() / K("rawr_1").mean()), G_ratio=float(D.col(D.G["W1"], "span_1").mean() / D.col(D.G["W1"], "rawr_1").mean()),
                     label="PLACEMENT_MATTERS_AT_FROBENIUS" if np.percentile(c7, 2.5) >= 2.0 else "PLACEMENT_SMALL_AT_FROBENIUS")
    # ---- V8 late read of a write that is null in window 1
    c8 = bmean(D.col(D.e["W2"], "rawnullS_4"), boots)
    res["V8"] = dict(e_W2=ci(c8, D.col(D.e["W2"], "rawnullS_4").mean()), e_W1=float(D.col(D.e["W1"], "rawnullS_4").mean()), KL_W2=float(D.col(D.KL["W2"], "rawnullS_4").mean()),
                     G_W2=float(D.col(D.G["W2"], "rawnullS_4").mean()), label="LATE_READ_ACTS" if np.percentile(c8, 2.5) > 0 else "LATE_READ_NOT_SEEN")
    # ---- descriptive table
    tab = {}
    for a in D.names:
        if a in ("host", "zero"):
            continue
        tab[a] = dict(e_W1=ci(bmean(D.col(D.e["W1"], a), boots), D.col(D.e["W1"], a).mean()), e_W2=ci(bmean(D.col(D.e["W2"], a), boots), D.col(D.e["W2"], a).mean()),
                      KL_W1=float(K(a).mean()), KL_W2=float(D.col(D.KL["W2"], a).mean()), G_W1=float(D.col(D.G["W1"], a).mean()), G_W2=float(D.col(D.G["W2"], a).mean()), A_W1=float(D.col(D.A["W1"], a).mean()))
    res["table"] = tab
    res["checks"] = dict(n_pairs=D.P, skipped=D.meta.get("skipped"), n_bad=D.meta.get("n_bad"), max_prefix=max(c["prefix"] for c in D.meta["checks"]), max_zero=max(c["zero_vs_host"] for c in D.meta["checks"]),
                         max_swapS_vs_raw1=max(c["swapS_vs_raw1"] for c in D.meta["checks"]), max_pass1_vs_pass2=max(c["pass1_vs_pass2_host"] for c in D.meta["checks"]),
                         mean_rank=float(D.rank.mean()), max_rank=int(D.rank.max()), parity=D.meta.get("parity"), cap_spanrm=float(D.cap[:, [ix[f"spanrm_{dn(d)}"] for d in DOSES]].mean()),
                         primary=prim)
    return res


def part_A(dirp, tags, prims, draws, say):
    allr = {}
    for tag in tags:
        for dr in draws:
            f = Path(dirp) / f"{tag}_{dr}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            meta = json.load(open(Path(dirp) / f"{tag}_{dr}.meta.json"))
            D = Data(z, meta, prims.get(tag, "e"))
            boots = make_boot(D.P)
            r = verdicts(D, boots, None, say)
            allr.setdefault(tag, {})[dr] = r
            say(f"\n=== {tag} {dr}: {D.P} pairs, primary effect {D.prim} (n_bad {meta.get('n_bad')}, skipped {len(meta.get('skipped', []))}) ===")
            say("checks: " + json.dumps({k: (v if not isinstance(v, float) else float(f'{v:.3g}')) for k, v in r["checks"].items() if k != "parity"}))
            say(f"V1 {r['V1']['label']}: " + "; ".join(f"{a} KL ratio {c['ratio_KL']:.1e} e ratio {c['ratio_e']:.1e}" for a, c in r["V1"]["cells"].items()))
            say(f"V2 {r['V2']['label']}: rawspan/raw ratio (e) " + "; ".join(f"d={d}: {fmt(c['ratio'])} (KL {fmt(c['ratio_KL'])})" for d, c in r["V2"]["cells"].items()))
            say(f"V3 {r['V3']['label']}: rawsn_k/rawspan_1 " + "; ".join(f"k={k}: {fmt(c['ratio'])} (KL {fmt(c['ratio_KL'])})" for k, c in r["V3"]["cells"].items()))
            say(f"V4 {r['V4']['label']}: spanrm/raw ratio (e) " + "; ".join(f"d={d}: {fmt(c['ratio'])} (KL {fmt(c['ratio_KL'])}, A_W1 {c['A_W1']:.2f}, cap {c['cap_share']:.2f})" for d, c in r["V4"]["cells"].items()))
            say(f"V5 {r['V5']['label']} (inside {r['V5']['n_inside']}): " + "; ".join((f"{a}: A {c['A_W1']:.2f} e {c['effect']:.3f} pred {c['predicted']:.3f} log2 {fmt(c['log2_ratio'])}" if c.get("inside") else f"{a}: A {c['A_W1']:.2f} outside") for a, c in r["V5"]["cells"].items()))
            say(f"V6 {r['V6']['label']}: randrm_1/raw_1 (e) {fmt(r['V6']['ratio_e'])}; KL raw_1 {r['V6']['KL_raw_1']:.3g}, randrm_1 {r['V6']['KL_randrm_1']:.3g}, randF_1 {r['V6']['KL_randF_1']:.3g}")
            say(f"V7 {r['V7']['label']}: span_1/rawr_1 KL {fmt(r['V7']['ratio_KL'])} (read norm ratio {r['V7']['G_ratio']:.2f})")
            say(f"V8 {r['V8']['label']}: e_W2(rawnullS_4) {fmt(r['V8']['e_W2'])}, e_W1 {r['V8']['e_W1']:.2g}, KL_W2 {r['V8']['KL_W2']:.3g}, G_W2 {r['V8']['G_W2']:.3g}")
            t = r["table"]
            say("  arm            e_W1 [CI]                 e_W2        KL_W1     KL_W2     G_W1      A_W1")
            for a in D.names:
                if a in t:
                    c = t[a]
                    say(f"  {a:13s} {fmt(c['e_W1']):24s} {c['e_W2'][0]:+8.3f} {c['KL_W1']:9.3g} {c['KL_W2']:9.3g} {c['G_W1']:9.3g} {c['A_W1']:8.3f}")
    # ---- summary across models and draws
    summ = {}
    for tag, dd in allr.items():
        lab = {}
        for key in ("V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8"):
            ls = [dd[d][key]["label"] for d in dd]
            lab[key] = ls[0] if len(set(ls)) == 1 else "DRAWS_DISAGREE(" + ",".join(ls) + ")"
        lab["READ_VECTOR_LAW"] = bool(lab["V1"] == "NULL_INERT" and lab["V2"] == "SPAN_SUFFICES")
        lab["READ_NORM_LAW"] = bool(lab["V1"] == "NULL_INERT" and lab["V4"] == "READ_NORM_SUFFICES")
        lab["draws"] = list(dd)
        summ[tag] = lab
    say("\n=== SUMMARY (labels agree in both draws or DRAWS_DISAGREE) ===")
    for tag, lab in summ.items():
        say(f"{tag}: " + "; ".join(f"{k} {v}" for k, v in lab.items()))
    return allr, summ


# ------------------------------------------------------------------------------------------------------------------ selftest
def selftest():
    """synthetic data with known structure: effect = f(aligned read) for natural-content arms, spanrm weaker, null arms zero; the labels must come out as designed"""
    from experiments.identities.orthogonal_edit import edit_components as L
    names = L.arm_names()
    ix = {k: i for i, k in enumerate(names)}
    P, R, nL, H, n = 24, len(names), 3, 4, 63
    rng = np.random.default_rng(0)
    f = lambda a: 0.9 * np.clip(a, 0, None) ** 1.3                      # effect as a function of the aligned read
    muD = np.zeros((P, R, n), np.float32)
    muR = np.zeros((P, R, n), np.float32)
    kl = np.zeros((P, R, n), np.float32)
    g2 = np.zeros((P, R, nL, H, 3), np.float32)
    x2 = np.zeros((P, R, nL, H, 3), np.float32)
    base = 1.0
    for a in names:
        i = ix[a]
        if a in ("host", "zero"):
            continue
        kind = a.rsplit("_", 1)[0] if a != "swapS" else "raw"
        d = float(a.rsplit("_", 1)[1]) if a != "swapS" else 1.0
        A = {"raw": d, "rawspan": d, "rawnull": 0.0, "rawsn": 1.0, "rawnullS": 0.0, "spanrm": 0.25 * d, "rawr": 0.9 * d, "span": 3.0 * d, "null": 0.0, "randF": 0.0, "randrm": 0.0}[kind]
        e_val = f(A) if kind != "randrm" else 0.02
        G = {"spanrm": d}.get(kind, d if kind in ("raw", "rawspan", "rawsn") else 0.0)
        muD[:, i] = e_val * (1 + 0.05 * rng.standard_normal((P, 1))) + 0.0
        kl[:, i] = (e_val ** 2 + 1e-9)
        g2[:, i, :, :, :] = (G ** 2 if kind not in ("null", "rawnull", "rawnullS") else 1e-12) / (nL * H)
        g2[:, i, :, :, 1] = g2[:, i, :, :, 0]
        g2[:, i, :, :, 2] = g2[:, i, :, :, 0]
        x2[:, i] = A * base / (nL * H) * np.ones((H, 3))[None, None]
        if kind == "rawnullS":
            muD[:, i, 16:] = 0.2
    g2[:, ix["swapS"]] = base / (nL * H)
    z = dict(muD=muD, muR=muR, kl=kl, g2=g2, x2=x2, cap=np.zeros((P, R, nL, H), np.float32), rank=np.full((P, nL, H), 30, np.int32))
    meta = dict(arms=names, checks=[dict(prefix=0, zero_vs_host=0, swapS_vs_raw1=0, pass1_vs_pass2_host=0)] * P, n_bad=0, skipped=[])
    D = Data(z, meta, "e")
    res = verdicts(D, make_boot(P), None, print)
    lab = {k: res[k]["label"] for k in ("V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8")}
    print(lab)
    assert lab["V1"] == "NULL_INERT" and lab["V2"] == "SPAN_SUFFICES" and lab["V3"] == "NULL_CONTENT_IRRELEVANT" and lab["V4"] == "READ_NORM_INSUFFICIENT"
    assert lab["V5"] == "ALIGNED_GAIN_COLLAPSE" and lab["V6"] == "RANDOM_READ_MATCHED_INERT_ON_TOPIC" and lab["V8"] == "LATE_READ_ACTS", lab
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest()
        sys.exit(0)
    mode, dirp = sys.argv[1], sys.argv[2]
    args = dict(zip(sys.argv[3::2], sys.argv[4::2]))
    tags = args.get("--tags", "q4b,olmo,g13,m2").split(",")
    prims = dict(x.split("=") for x in args.get("--prim", "").split(",") if x)
    draws = args.get("--draws", "d1,d2").split(",")
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)
    if mode == "A":
        allr, summ = part_A(dirp, tags, prims, draws, say)
        Path(dirp, "an_A.txt").write_text("\n".join(lines))
        Path(dirp, "an_A.json").write_text(json.dumps(dict(results=allr, summary=summ), default=float))
