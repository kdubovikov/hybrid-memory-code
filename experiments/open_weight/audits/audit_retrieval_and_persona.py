"""Audit 45, thread S2 ([record s2_main, not released]): copy pole and persona, independent recomputation from per-row outputs.
python -m experiments.open_weight.audits.audit_retrieval_and_persona -> results/audits/s2_recompute.{txt,json}
Own copy readout, own lexicon labeller, judge p > 0.5, own cross bootstrap (2,000; seeds 45460 + draw persona, 45470 + draw copy)."""
from hybridmem import paths
import json, re
import numpy as np
from experiments.open_weight.audits.common import ROOT, LEX, my_persona, cross_w, wmean, pct, pair, f2, write

D = paths.RESULTS / "retrieval_and_persona"
MODELS = ["q4_chat", "q9_chat", "olmo_sft"]
QWEN = MODELS[:2]
ARMS_C = ["full", "Nrun", "zeroSC", "zeroS", "zeroC", "rec", "NSC", "NS", "NC", "DSC", "DS", "DC", "rN_SC", "rN_SC03", "rN_SC01"]
ARMS_P = ["full", "Nrun", "zeroSC", "zeroS", "zeroC", "rec", "NSC", "NS", "NC", "DSC", "DS", "DC", "PSC", "rN_SC"]
L = []
P = lambda *a: L.append(" ".join(str(x) for x in a))
OBJ = {"copy": {}, "pers": {}}


def ratios(xH, xD, MH, MD, seed):
    arms = list(xH)
    nI, nQ = MH.shape
    W = cross_w(nI, nQ, np.random.default_rng(seed))
    one = np.ones((1, nI, nQ))
    bH = {a: wmean(xH[a], MH, W) for a in arms}
    bD = {a: wmean(xD[a], MD, W) for a in xD}
    full = float(wmean(xH["full"], MH, one)[0])
    den = np.where(bH["full"] > 0.05, bH["full"], np.nan)
    c = dict(rH={}, rD={}, r={}, ci_r={}, ci_rH={}, ci_rD={})
    for a in arms:
        c["rH"][a] = float(wmean(xH[a], MH, one)[0])
        c["r"][a] = c["rH"][a] / full if full > 0 else np.nan
        c["ci_rH"][a], c["ci_r"][a] = pct(bH[a]), pct(bH[a] / den)
        if a in xD:
            c["rD"][a] = float(wmean(xD[a], MD, one)[0])
            c["ci_rD"][a] = pct(bD[a])
    return c


# ============================================================== (b) copy pole
P("(b) COPY POLE: readout H iff host value in text (case-insensitive) and donor value not; D the reverse")
REGC = json.loads((D / "an_copy.json").read_text())
REGC_TXT = (D / "an_copy.txt").read_text()
PLc, any_donor, both = {}, {}, {}
CC = {}
for t in MODELS:
    labs = []
    for d in (1, 2):
        R = json.loads((D / f"{t}_copy_d{d}.json").read_text())
        it = R["items"]
        n = len(it)
        xH, xD = {}, {}
        for a in ARMS_C:
            tx = [x.upper() for x in R["batch"][a]]
            h = np.array([i["vH"].upper() in x for i, x in zip(it, tx)])
            dd = np.array([i["vD"].upper() in x for i, x in zip(it, tx)])
            xH[a] = (h & ~dd).astype(float)[:, None]
            xD[a] = (dd & ~h).astype(float)[:, None]
            any_donor[(t, d, a)] = int(dd.sum())
            both[(t, d, a)] = int((h & dd).sum())
        M = np.ones((n, 1))
        c = ratios(xH, xD, M, M, 45470 + d)
        gate = c["rH"]["full"] >= 0.9 and c["rH"]["Nrun"] <= 0.05
        chk = R["checks"]
        idok = max(chk["own_vs_full"]) <= 0.05 and min(chk["zero_vs_full"]) > 0.1 and min(chk["rec_vs_rec0"]) > 0.1
        r, lo, hi = c["r"], {a: v[0] for a, v in c["ci_r"].items()}, {a: v[1] for a, v in c["ci_r"].items()}
        if not (gate and idok):
            lab = "NOT_TESTABLE"
        elif (all(r[a] >= 0.8 and lo[a] >= 0.7 for a in ("zeroSC", "NSC", "DSC")) and c["rD"]["DSC"] <= 0.1 and c["ci_rD"]["DSC"][1] <= 0.2
              and r["rec"] <= 0.2 and hi["rec"] <= 0.3):
            lab = "ATTENTION_POLE"
        elif c["rD"]["DSC"] >= 0.3 and c["ci_rD"]["DSC"][0] >= 0.2:
            lab = "STATE_LEAKS"
        else:
            lab = "INTERMEDIATE"
        labs.append(lab)
        CC[(t, d)] = c
        c.update(n=n, gate=bool(gate), identity_ok=bool(idok), label=lab, identity=dict(own=max(chk["own_vs_full"]), zero=min(chk["zero_vs_full"]), rec0=min(chk["rec_vs_rec0"])))
        OBJ["copy"][f"{t}|d{d}"] = c
        reg = REGC.get(f"{t}|d{d}")
        regtxt = re.search(rf"^{t} d{d} n \d+ gate .* -> (\w+)$", REGC_TXT, re.M)
        if reg:
            md = max(abs(c[k][a] - reg["cell"][k][a]) for k in ("rH", "rD", "r") for a in c[k])
            cmp = f"an_copy.json max|diff| {md:.1e}, label {reg['label']}"
        else:
            cmp = "ABSENT from an_copy.json"
        P(f"   {t:8s} d{d} n {n} full {c['rH']['full']:.2f} Nrun {c['rH']['Nrun']:.2f} id_ok {idok} -> {lab} | {cmp} | an_copy.txt label {regtxt.group(1) if regtxt else 'absent'}")
    PLc[t] = pair(*labs)
h = sum(PLc[t] == "ATTENTION_POLE" for t in MODELS)
nt = sum(PLc[t] == "NOT_TESTABLE" for t in MODELS)
Vc = "COPY_POLE_SUPPORTED" if h >= 2 else "COPY_POLE_OPEN" if h + nt >= 2 else "COPY_POLE_FAILS"
P(f"   pair labels {PLc} verdict {Vc} | an_copy.json pair labels {REGC['pair_labels']} verdict {REGC['verdict']}")
OBJ["copy_pair"], OBJ["copy_verdict"] = PLc, Vc
P("   retention r (d1 / d2); rD in brackets where > 0 anywhere")
P("   " + f"{'arm':9s}" + "".join(f"{t:>16s}" for t in MODELS))
for a in ARMS_C:
    P("   " + f"{a:9s}" + "".join(f"{f2(CC[(t, 1)]['rH' if a == 'full' else 'r'][a]):>8s} /{f2(CC[(t, 2)]['rH' if a == 'full' else 'r'][a])}" for t in MODELS))
rDmax = max(CC[(t, d)]["rD"][a] for t in MODELS for d in (1, 2) for a in ARMS_C)
anyD = max(any_donor.values())
P(f"   max rD over 15 arms x 3 models x 2 draws: {rDmax:.3f}; max count of generations containing the donor value at all: {anyD}; containing both: {max(both.values())}")
real = ["NSC", "NS", "NC", "DSC", "DS", "DC"]
P(f"   real-state arms ({', '.join(real)}) r range: {min(CC[(t, d)]['r'][a] for t in MODELS for d in (1, 2) for a in real):.3f}-{max(CC[(t, d)]['r'][a] for t in MODELS for d in (1, 2) for a in real):.3f}")
for a in ("rec", "zeroS", "zeroC", "zeroSC"):
    P(f"   {a:6s} r: " + "  ".join(f"{t} {CC[(t, 1)]['r'][a]:.3f}/{CC[(t, 2)]['r'][a]:.3f} [lo {CC[(t, 1)]['ci_r'][a][0]:.2f}/{CC[(t, 2)]['ci_r'][a][0]:.2f}]" for t in MODELS))
P("   identity (min over rows): " + ", ".join(f"{t} d{d} own {CC[(t, d)]['identity']['own']:.4f} zero {CC[(t, d)]['identity']['zero']:.2f} rec0 {CC[(t, d)]['identity']['rec0']:.2f}" for t in MODELS for d in (1, 2)))

# ============================================================== (a) persona
P("\n(a) PERSONA")
# keep sets from the judge pilot (Addendum A3)
for t in MODELS:
    R = json.loads((D / f"{t}_pilotp.json").read_text())
    J = json.loads((D / f"judge_llama_{t}_pilotp.json").read_text())
    reg = json.loads((D / f"keep_s2_{t}.json").read_text())
    info = {}
    for p in R["names"]:
        rows = [i for i, m in enumerate(R["meta"]) if m["host"] == p]
        info[p] = (np.mean([J["full"]["host"][i] > 0.5 for i in rows]), np.mean([J["Nrun"]["host"][i] > 0.5 for i in rows]),
                   np.mean([my_persona(R["batch"]["full"][i]) == p for i in rows]))
    q = sorted([p for p in info if info[p][0] >= 0.6 and info[p][1] <= 0.15], key=lambda p: (-info[p][0], p))[:7]
    names = json.loads((D / f"{t}_pers_d1.json").read_text())["names"]
    P(f"   keep {t}: own {sorted(q)} ({'same' if sorted(q) == sorted(reg['keep']) else 'DIFFERENT from ' + str(reg['keep'])}); scored names {'= keep' if sorted(names) == sorted(q) else 'DIFFER ' + str(names)}; "
      f"judge full {min(info[p][0] for p in q):.2f}-{max(info[p][0] for p in q):.2f}, Nrun max {max(info[p][1] for p in q):.2f}, lexicon full {min(info[p][2] for p in q):.2f}-{max(info[p][2] for p in q):.2f}")

REGP = json.loads((D / "an_pers.json").read_text())
CP, PLp = {}, {}
AGREE = {}


def grid(meta, vals):
    nI = max(m["item"] for m in meta) + 1
    nQ = max(m["qi"] for m in meta) + 1
    g = np.full((nI, nQ), np.nan)
    for m, v in zip(meta, vals):
        g[m["item"], m["qi"]] = v
    assert not np.isnan(g).any()
    return g


def plabels(c, gate):
    if not gate:
        return {k: "NOT_TESTABLE" for k in ("zero", "donor", "sc", "rand", "memory")}
    r, lo, hi = c["r"], {a: v[0] for a, v in c["ci_r"].items()}, {a: v[1] for a, v in c["ci_r"].items()}
    if r["zeroSC"] <= 0.5 and hi["zeroSC"] <= 0.65 and r["NSC"] >= 0.7 and lo["NSC"] >= 0.55:
        z = "ZERO_ARTEFACT"
    elif r["zeroSC"] <= 0.5 and r["NSC"] <= 0.4 and hi["NSC"] <= 0.5:
        z = "STATE_NECESSARY"
    elif r["zeroSC"] >= 0.7 and lo["zeroSC"] >= 0.55:
        z = "ZERO_NOT_DAMAGING"
    else:
        z = "INTERMEDIATE"
    rd, rh = c["rD"]["DSC"], c["rH"]["DSC"]
    dn = ("FOLLOWS_STATE" if rd >= 0.5 and c["ci_rD"]["DSC"][0] >= 0.4 and rh <= 0.3 else
          "FOLLOWS_KV" if rh >= 0.5 and c["ci_rH"]["DSC"][0] >= 0.4 and rd <= 0.3 else "SPLIT")
    ns, nc = r["NS"], r["NC"]
    sc = ("STATE_ONLY" if ns <= 0.5 and nc >= 0.7 else "CONV_ONLY" if nc <= 0.5 and ns >= 0.7 else "BOTH" if ns <= 0.5 and nc <= 0.5
          else "NEITHER" if ns >= 0.7 and nc >= 0.7 else "MIXED")
    d = r["rN_SC"] - r["NSC"]
    rnd = "REAL_BEATS_RANDOM" if d >= 0.3 else "RANDOM_REMOVES_MORE" if d <= -0.3 else "RANDOM_MATCHES" if abs(d) <= 0.2 else "INTERMEDIATE"
    if r["zeroSC"] <= 0.5 and r["NSC"] <= 0.4 and hi["NSC"] <= 0.5 and dn != "FOLLOWS_KV":
        mem = "STATE_CARRIED"
    elif r["NSC"] >= 0.5 and lo["NSC"] >= 0.35 and r["zeroSC"] >= 0.5 and lo["zeroSC"] >= 0.35 and r["DSC"] <= 0.3 and hi["DSC"] <= 0.45:
        mem = "TWO_MEMORIES"
    elif r["NSC"] >= 0.7 and r["zeroSC"] >= 0.7 and r["DSC"] >= 0.7:
        mem = "CACHE_CARRIED"
    else:
        mem = "INTERMEDIATE"
    return dict(zero=z, donor=dn, sc=sc, rand=rnd, memory=mem)


BIN = {}
for t in MODELS:
    for sc in ("lexicon", "llama", "gemma"):
        labs = []
        for d in (1, 2):
            R = json.loads((D / f"{t}_pers_d{d}.json").read_text())
            meta = R["meta"]
            xH, xD = {}, {}
            if sc == "lexicon":
                for a in ARMS_P:
                    lb = [my_persona(x) for x in R["batch"][a]]
                    xH[a] = grid(meta, [float(l == m["host"]) for l, m in zip(lb, meta)])
                    xD[a] = grid(meta, [float(l == m["donor"]) for l, m in zip(lb, meta)])
            else:
                J = json.loads((D / f"judge_{sc}_{t}_pers_d{d}.json").read_text())
                for a in ARMS_P:
                    assert len(J[a]["host"]) == len(meta)
                    xH[a] = grid(meta, [float(p > 0.5) for p in J[a]["host"]])
                    BIN[(t, sc, d, a)] = np.array([p > 0.5 for p in J[a]["host"]])
                    if "donor" in J[a]:
                        xD[a] = grid(meta, [float(p > 0.5) for p in J[a]["donor"]])
            M = np.ones_like(xH["full"])
            c = ratios(xH, xD, M, M, 45460 + d)
            chk = R["checks"]
            idok = max(chk["own_vs_full"]) <= 0.05 and min(chk["zero_vs_full"]) > 0.1 and min(chk["rec_vs_rec0"]) > 0.1
            gate = bool(c["rH"]["full"] >= 0.6 and c["rH"]["Nrun"] <= 0.15 and idok)
            lab = plabels(c, gate)
            labs.append(lab)
            c.update(gate=gate, full=c["rH"]["full"], base=c["rH"]["Nrun"], labels=lab, identity_ok=bool(idok))
            CP[(t, sc, d)] = c
            OBJ["pers"][f"{t}|{sc}|d{d}"] = c
            reg = REGP[f"{t}|{sc}|d{d}"]
            md = max(abs(c[k][a] - reg["cell"][k][a]) for k in ("rH", "rD", "r") for a in c[k] if a in reg["cell"][k])
            mm = {k: (lab[k], reg["labels"][k]) for k in lab if lab[k] != reg["labels"][k]}
            P(f"   {t:8s} {sc:7s} d{d}: gate {gate} (full {c['full']:.3f} Nrun {c['base']:.3f}) | max|diff| vs an_pers.json {md:.1e} | labels {lab} {'MATCH' if not mm else 'MISMATCH ' + str(mm)}")
        PLp[(t, sc)] = {k: pair(labs[0][k], labs[1][k]) for k in labs[0]}
        regpl = REGP["pair_labels"][f"{t}|{sc}"]
        if PLp[(t, sc)] != regpl:
            P(f"   PAIR MISMATCH {t} {sc}: own {PLp[(t, sc)]} reg {regpl}")
P("   pair labels (own): " + json.dumps({f"{k[0]}|{k[1]}": v["memory"] for k, v in PLp.items()}))
V = {}
for sc in ("lexicon", "llama", "gemma"):
    V[sc] = dict(TWO_MEMORIES_QWEN=all(PLp[(t, sc)]["memory"] == "TWO_MEMORIES" for t in QWEN), STATE_CARRIED_OLMO=PLp[("olmo_sft", sc)]["memory"] == "STATE_CARRIED")
    regv = REGP["verdicts"][sc]
    P(f"   verdict {sc}: {V[sc]} (an_pers.json {dict(TWO_MEMORIES_QWEN=regv['TWO_MEMORIES_QWEN'], STATE_CARRIED_OLMO=regv['STATE_CARRIED_OLMO'])})")
for t in MODELS:
    lx, ll, gm = PLp[(t, "lexicon")]["memory"], PLp[(t, "llama")]["memory"], PLp[(t, "gemma")]["memory"]
    st = (ll if lx == ll and lx not in ("NOT_TESTABLE", "UNSTABLE") else
          (f"judge-only {ll}" + (" (judge-confirmed)" if ll == gm else " / SCORER_DEPENDENT (judges disagree)")) if lx == "NOT_TESTABLE" else "SCORER_DEPENDENT")
    P(f"   statement rule (registered + A3) {t}: lexicon {lx}, llama {ll}, gemma {gm} -> {st}")
OBJ["pers_pair"] = {f"{k[0]}|{k[1]}": v for k, v in PLp.items()}
OBJ["pers_verdicts"] = V

# per-arm table
for t in MODELS:
    P(f"\n   {t}: r (d1 / d2) per scorer; rD for DSC / DS / DC / rN_SC")
    P("   " + f"{'arm':9s}" + "".join(f"{s:>16s}" for s in ("lexicon", "llama", "gemma")))
    for a in ARMS_P:
        k = "rH" if a == "full" else "r"
        P("   " + f"{a:9s}" + "".join(f"{f2(CP[(t, s, 1)][k][a]):>8s} /{f2(CP[(t, s, 2)][k][a])}" for s in ("lexicon", "llama", "gemma")))
        if a in ("DSC", "DS", "DC", "rN_SC"):
            P("   " + f"{a + ' rD':9s}" + "".join(f"{f2(CP[(t, s, 1)]['rD'][a]):>8s} /{f2(CP[(t, s, 2)]['rD'][a])}" for s in ("lexicon", "llama", "gemma")))

# judge agreement
P("\n   judge row agreement (llama vs gemma, p > 0.5), per arm; Cohen's kappa for zeroSC")
for t in MODELS:
    for d in (1, 2):
        ag = {a: float(np.mean(BIN[(t, "llama", d, a)] == BIN[(t, "gemma", d, a)])) for a in ARMS_P}
        x, y = BIN[(t, "llama", d, "zeroSC")], BIN[(t, "gemma", d, "zeroSC")]
        po = np.mean(x == y)
        pe = np.mean(x) * np.mean(y) + (1 - np.mean(x)) * (1 - np.mean(y))
        kap = (po - pe) / (1 - pe) if pe < 1 else np.nan
        allarms = float(np.mean(np.concatenate([BIN[(t, "llama", d, a)] == BIN[(t, "gemma", d, a)] for a in ARMS_P])))
        AGREE[f"{t}|d{d}"] = dict(per_arm=ag, kappa_zeroSC=kap, all_arms=allarms)
        P(f"   {t:8s} d{d}: zeroSC {ag['zeroSC']:.3f} (kappa {kap:.2f}), NSC {ag['NSC']:.3f}, rec {ag['rec']:.3f}, all arms pooled {allarms:.3f}, full {ag['full']:.3f}")
OBJ["judge_agreement"] = AGREE


def rr(sc_list, models, arms, key="r"):
    v = [CP[(t, s, d)][key][a] for t in models for s in sc_list for d in (1, 2) for a in arms]
    return f"{min(v):.3f}-{max(v):.3f}"


P("\n   CLAIM RANGES (Stage-2 summary section 3 / S2 doc)")
P("   judge gates: full " + rr(["llama", "gemma"], MODELS, ["full"], "rH") + ", Nrun " + rr(["llama", "gemma"], MODELS, ["Nrun"], "rH"))
P("   lexicon gate full: " + ", ".join(f"{t} {CP[(t, 'lexicon', 1)]['full']:.3f}/{CP[(t, 'lexicon', 2)]['full']:.3f}" for t in MODELS))
for a in ("zeroSC", "NSC", "DSC", "zeroS", "zeroC", "NS", "NC", "DS", "DC", "PSC", "rec", "rN_SC"):
    P(f"   {a:6s} r: Olmo llama {rr(['llama'], ['olmo_sft'], [a])} gemma {rr(['gemma'], ['olmo_sft'], [a])} | Qwen llama {rr(['llama'], QWEN, [a])} gemma {rr(['gemma'], QWEN, [a])}")
for a in ("DSC", "DS", "DC", "rN_SC"):
    P(f"   {a:6s} rD: Olmo llama {rr(['llama'], ['olmo_sft'], [a], 'rD')} gemma {rr(['gemma'], ['olmo_sft'], [a], 'rD')} | Qwen llama {rr(['llama'], QWEN, [a], 'rD')} gemma {rr(['gemma'], QWEN, [a], 'rD')}")
P("   Qwen conv arms (zeroC, NC, DC) both judges r: " + rr(["llama", "gemma"], QWEN, ["zeroC", "NC", "DC"]) + "; per arm: " + ", ".join(f"{a} {rr(['llama', 'gemma'], QWEN, [a])}" for a in ("zeroC", "NC", "DC")))
P("   Qwen conv arms rD (DC): " + rr(["llama", "gemma"], QWEN, ["DC"], "rD"))
P("   Qwen zeroSC CIs (llama): " + ", ".join(f"{t} d{d} [{CP[(t, 'llama', d)]['ci_r']['zeroSC'][0]:.2f},{CP[(t, 'llama', d)]['ci_r']['zeroSC'][1]:.2f}]" for t in QWEN for d in (1, 2)))
P("   Qwen DS vs DSC (state-only vs whole channel), r and rD: " + "; ".join(
    f"{t} {s} d{d} DS {CP[(t, s, d)]['r']['DS']:.2f}/{CP[(t, s, d)]['rD']['DS']:.2f} DSC {CP[(t, s, d)]['r']['DSC']:.2f}/{CP[(t, s, d)]['rD']['DSC']:.2f}" for t in QWEN for s in ("llama", "gemma") for d in (1, 2)))
P("   Olmo lexicon d1 labels: " + json.dumps(CP[("olmo_sft", "lexicon", 1)]["labels"]))

# near threshold (judge cells)
P("\n   near-threshold (within 0.05 of a bar that decides the memory / zero label; judge cells)")
for (t, s, d), c in CP.items():
    if s == "lexicon" or not c["gate"]:
        continue
    lo = {a: v[0] for a, v in c["ci_r"].items()}
    hi = {a: v[1] for a, v in c["ci_r"].items()}
    for nm, v, bs in (("r zeroSC", c["r"]["zeroSC"], (0.5, 0.7)), ("lo zeroSC", lo["zeroSC"], (0.35, 0.55)), ("r NSC", c["r"]["NSC"], (0.4, 0.5, 0.7)),
                      ("lo NSC", lo["NSC"], (0.35, 0.55)), ("hi NSC", hi["NSC"], (0.5,)), ("r DSC", c["r"]["DSC"], (0.3, 0.7)), ("hi DSC", hi["DSC"], (0.45,)),
                      ("rD DSC", c["rD"]["DSC"], (0.5,)), ("loD DSC", c["ci_rD"]["DSC"][0], (0.4,)), ("r NS", c["r"]["NS"], (0.5, 0.7)), ("r NC", c["r"]["NC"], (0.5, 0.7))):
        for b in bs:
            if abs(v - b) <= 0.05:
                P(f"   {t} {s} d{d}: {nm} = {v:.3f} (bar {b})")
write("s2_recompute", L, OBJ)
print("\n".join(L))
