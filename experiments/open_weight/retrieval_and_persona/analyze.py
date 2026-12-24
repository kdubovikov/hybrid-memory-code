"""Stage 2 (wave 45) analysis (CPU, numpy).  Registration: [record s2_main, not released].
  pilotp DIR TAG...          -> DIR/keep_s2_<tag>.json from DIR/<tag>_pilotp.json: personas with pilot full rate >= 0.6 and Nrun <= 0.15, top 7 by full rate; testable iff >= 6
  pers   DIR TAG...          -> persona labels for the lexicon and the judges (DIR/judge_<j>_<tag>_pers_d<d>.json when present) -> DIR/an_pers.{json,txt}
  copy   DIR TAG...          -> copy-pole labels -> DIR/an_copy.{json,txt}
  selfcheck
Cross bootstrap over (item, question) for persona, over items for copy; 2,000 resamples, seed 45298; percentile 95 % CIs."""
import json, sys
from pathlib import Path
import numpy as np

from experiments.open_weight.retrieval_and_persona import prompts as D

NB, SEED = 2000, 45298
MODELS = ["q4_chat", "q9_chat", "olmo_sft"]
QWEN = ["q4_chat", "q9_chat"]
ARMS_P = ["full", "Nrun", "zeroSC", "zeroS", "zeroC", "rec", "NSC", "NS", "NC", "DSC", "DS", "DC", "PSC", "rN_SC"]
ARMS_C = ["full", "Nrun", "zeroSC", "zeroS", "zeroC", "rec", "NSC", "NS", "NC", "DSC", "DS", "DC", "rN_SC", "rN_SC03", "rN_SC01"]
GATE_P, BASE_P = 0.6, 0.15
GATE_C, BASE_C = 0.9, 0.05


def pilotp(dirp, tags):
    for t in tags:
        R = json.loads((Path(dirp) / f"{t}_pilotp.json").read_text())
        meta = R["meta"]
        info = {}
        for p in R["names"]:
            rows = [i for i, m in enumerate(meta) if m["host"] == p]
            f = float(np.mean([D.persona_label(R["batch"]["full"][i]) == p for i in rows]))
            b = float(np.mean([D.persona_label(R["batch"]["Nrun"][i]) == p for i in rows]))
            info[p] = dict(full=f, base=b, ok=bool(f >= GATE_P and b <= BASE_P), n=len(rows))
        q = sorted([p for p in info if info[p]["ok"]], key=lambda p: (-info[p]["full"], p))[:7]
        out = dict(keep=sorted(q), ok=len(q) >= 6, info=info)
        (Path(dirp) / f"keep_s2_{t}.json").write_text(json.dumps(out, indent=1))
        print(t, "keep", sorted(q), "ok", out["ok"])
        for p in sorted(info, key=lambda p: -info[p]["full"]):
            print(f"   {p:10s} full {info[p]['full']:.2f} base {info[p]['base']:.2f} {'KEEP' if p in q else ''}")


def pilotj(dirp, tags):
    """Addendum A3: keep set from the PRIMARY JUDGE on the pilot (full p > 0.5 rate >= 0.6 and Nrun <= 0.15 per persona; top 7); the lexicon rate of the same personas is reported (the lexicon gate is applied in the scored analysis)."""
    for t in tags:
        R = json.loads((Path(dirp) / f"{t}_pilotp.json").read_text())
        J = json.loads((Path(dirp) / f"judge_llama_{t}_pilotp.json").read_text())
        meta = R["meta"]
        info = {}
        for p in R["names"]:
            rows = [i for i, m in enumerate(meta) if m["host"] == p]
            f = float(np.mean([J["full"]["host"][i] > 0.5 for i in rows])); b = float(np.mean([J["Nrun"]["host"][i] > 0.5 for i in rows]))
            lx = float(np.mean([D.persona_label(R["batch"]["full"][i]) == p for i in rows]))
            info[p] = dict(full=f, base=b, lexicon_full=lx, ok=bool(f >= GATE_P and b <= BASE_P), n=len(rows))
        q = sorted([p for p in info if info[p]["ok"]], key=lambda p: (-info[p]["full"], p))[:7]
        out = dict(keep=sorted(q), ok=len(q) >= 6, info=info, rule="primary judge (Addendum A3)")
        (Path(dirp) / f"keep_s2_{t}.json").write_text(json.dumps(out, indent=1))
        print(t, "keep", sorted(q), "ok", out["ok"])
        for p in sorted(info, key=lambda p: -info[p]["full"]):
            print(f"   {p:10s} judge full {info[p]['full']:.2f} base {info[p]['base']:.2f} | lexicon full {info[p]['lexicon_full']:.2f} {'KEEP' if p in q else ''}")


def grid(R, vals):
    meta = R["meta"]
    nI = max(m["item"] for m in meta) + 1; nQ = max(m["qi"] for m in meta) + 1
    g = np.full((nI, nQ), np.nan)
    for m, v in zip(meta, vals):
        g[m["item"], m["qi"]] = v
    return g


def est(x, w):
    ok = ~np.isnan(x)
    d = (w * ok).sum()
    return (w * np.where(ok, x, 0)).sum() / d if d > 0 else np.nan


def boot_w(nI, nQ, rng):
    ci = np.bincount(rng.integers(0, nI, nI), minlength=nI).astype(float)
    cq = np.bincount(rng.integers(0, nQ, nQ), minlength=nQ).astype(float) if nQ > 1 else np.ones(1)
    return ci[:, None] * cq[None, :]


def cell_from(xH, xD, seed, gate, base):
    arms = list(xH)
    nI, nQ = xH["full"].shape
    rng = np.random.default_rng(seed)
    Ws = [boot_w(nI, nQ, rng) for _ in range(NB)]
    one = np.ones((nI, nQ))
    bH = {a: np.array([est(xH[a], w) for w in Ws]) for a in arms}
    bD = {a: np.array([est(xD[a], w) for w in Ws]) for a in arms if a in xD}
    out = dict(rH={}, rD={}, r={}, ci_r={}, ci_rH={}, ci_rD={})
    full = est(xH["full"], one)
    for a in arms:
        out["rH"][a] = est(xH[a], one)
        out["ci_rH"][a] = list(np.nanpercentile(bH[a], [2.5, 97.5]))
        out["r"][a] = out["rH"][a] / full if full > 0 else np.nan
        den = np.where(bH["full"] > 0.05, bH["full"], np.nan)
        out["ci_r"][a] = list(np.nanpercentile(bH[a] / den, [2.5, 97.5]))
        if a in xD:
            out["rD"][a] = est(xD[a], one)
            out["ci_rD"][a] = list(np.nanpercentile(bD[a], [2.5, 97.5]))
    den = np.where(bH["full"] > 0.05, bH["full"], np.nan)
    if "rN_SC" in bH and "NSC" in bH:
        d = bH["rN_SC"] / den - bH["NSC"] / den
        out["d_rand_real"] = dict(point=out["r"]["rN_SC"] - out["r"]["NSC"], ci=list(np.nanpercentile(d, [2.5, 97.5])))
    out["gate"] = dict(full=full, base=out["rH"]["Nrun"], ok=bool(full >= gate and out["rH"]["Nrun"] <= base))
    return out


def labels_persona(c):
    r, lo, hi = c["r"], {k: v[0] for k, v in c["ci_r"].items()}, {k: v[1] for k, v in c["ci_r"].items()}
    if not c["gate"]["ok"]:
        return dict(zero="NOT_TESTABLE", donor="NOT_TESTABLE", sc="NOT_TESTABLE", rand="NOT_TESTABLE", memory="NOT_TESTABLE")
    if r["zeroSC"] <= 0.5 and hi["zeroSC"] <= 0.65 and r["NSC"] >= 0.7 and lo["NSC"] >= 0.55: z = "ZERO_ARTEFACT"
    elif r["zeroSC"] <= 0.5 and r["NSC"] <= 0.4 and hi["NSC"] <= 0.5: z = "STATE_NECESSARY"
    elif r["zeroSC"] >= 0.7 and lo["zeroSC"] >= 0.55: z = "ZERO_NOT_DAMAGING"
    else: z = "INTERMEDIATE"
    dD, dH = c["rD"].get("DSC", np.nan), c["rH"]["DSC"]
    if dD >= 0.5 and c["ci_rD"]["DSC"][0] >= 0.4 and dH <= 0.3: dn = "FOLLOWS_STATE"
    elif dH >= 0.5 and c["ci_rH"]["DSC"][0] >= 0.4 and dD <= 0.3: dn = "FOLLOWS_KV"
    else: dn = "SPLIT"
    ns, nc = r["NS"], r["NC"]
    sc = "STATE_ONLY" if ns <= 0.5 and nc >= 0.7 else "CONV_ONLY" if nc <= 0.5 and ns >= 0.7 else "BOTH" if ns <= 0.5 and nc <= 0.5 else "NEITHER" if ns >= 0.7 and nc >= 0.7 else "MIXED"
    d = c["d_rand_real"]["point"]
    rd = "REAL_BEATS_RANDOM" if d >= 0.3 else "RANDOM_REMOVES_MORE" if d <= -0.3 else "RANDOM_MATCHES" if abs(d) <= 0.2 else "INTERMEDIATE"
    # memory label (the sentence for the paper)
    if r["zeroSC"] <= 0.5 and r["NSC"] <= 0.4 and hi["NSC"] <= 0.5 and dn != "FOLLOWS_KV": mem = "STATE_CARRIED"
    elif r["NSC"] >= 0.5 and lo["NSC"] >= 0.35 and r["zeroSC"] >= 0.5 and lo["zeroSC"] >= 0.35 and r["DSC"] <= 0.3 and hi["DSC"] <= 0.45: mem = "TWO_MEMORIES"
    elif r["NSC"] >= 0.7 and r["zeroSC"] >= 0.7 and r["DSC"] >= 0.7: mem = "CACHE_CARRIED"
    else: mem = "INTERMEDIATE"
    return dict(zero=z, donor=dn, sc=sc, rand=rd, memory=mem)


def pair(a, b): return "NOT_TESTABLE" if "NOT_TESTABLE" in (a, b) else (a if a == b else "UNSTABLE")


def pers(dirp, tags):
    dirp = Path(dirp)
    out, lines, PL = {}, [], {}
    for t in tags:
        for sc_name in ("lexicon", "llama", "gemma"):
            labs = {k: [] for k in ("zero", "donor", "sc", "rand", "memory")}
            ok_any = False
            for d in (1, 2):
                gf = dirp / f"{t}_pers_d{d}.json"
                R = json.loads(gf.read_text())
                xH, xD = {}, {}
                if sc_name == "lexicon":
                    for arm, texts in R["batch"].items():
                        L = [D.persona_label(x) for x in texts]
                        xH[arm] = grid(R, [float(l == m["host"]) for l, m in zip(L, R["meta"])])
                        xD[arm] = grid(R, [float(l == m["donor"]) for l, m in zip(L, R["meta"])])
                else:
                    jf = dirp / f"judge_{sc_name}_{t}_pers_d{d}.json"
                    if not jf.exists():
                        break
                    J = json.loads(jf.read_text())
                    for arm, v in J.items():
                        xH[arm] = grid(R, [float(p > 0.5) for p in v["host"]])
                        if "donor" in v:
                            xD[arm] = grid(R, [float(p > 0.5) for p in v["donor"]])
                else_ok = True
                c = cell_from(xH, xD, SEED + d, GATE_P, BASE_P)
                lab = labels_persona(c)
                for k in labs: labs[k].append(lab[k])
                out[f"{t}|{sc_name}|d{d}"] = dict(cell=c, labels=lab)
                ok_any = True
                lines.append(f"{t} {sc_name:8s} d{d} gate {c['gate']['ok']} (full {c['gate']['full']:.2f} base {c['gate']['base']:.2f}) labels {lab}")
                lines.append("     arm      rH [ci]            rD  | r [ci]")
                for a in ARMS_P:
                    if a in c["rH"]:
                        rd = c["rD"].get(a)
                        lines.append(f"     {a:7s} {c['rH'][a]:.2f} [{c['ci_rH'][a][0]:.2f},{c['ci_rH'][a][1]:.2f}]  {'' if rd is None else f'{rd:.2f}'} | {c['r'][a]:.2f} [{c['ci_r'][a][0]:.2f},{c['ci_r'][a][1]:.2f}]")
            if ok_any and len(labs["zero"]) == 2:
                PL[(t, sc_name)] = {k: pair(*v) for k, v in labs.items()}
    out["pair_labels"] = {f"{k[0]}|{k[1]}": v for k, v in PL.items()}
    V = {}
    for sc_name in ("lexicon", "llama", "gemma"):
        g = lambda t, k: PL.get((t, sc_name), {}).get(k, "NA")
        V[sc_name] = dict(TWO_MEMORIES_QWEN=all(g(t, "memory") == "TWO_MEMORIES" for t in QWEN), STATE_CARRIED_OLMO=g("olmo_sft", "memory") == "STATE_CARRIED",
                          memory={t: g(t, "memory") for t in MODELS}, zero={t: g(t, "zero") for t in MODELS}, donor={t: g(t, "donor") for t in MODELS})
    agree = {t: len({PL.get((t, s), {}).get("memory", "NA") for s in ("lexicon", "llama")}) == 1 and PL.get((t, "lexicon"), {}).get("memory") not in (None, "NOT_TESTABLE", "UNSTABLE") for t in MODELS}
    out["verdicts"] = V; out["scorer_agreement_memory"] = agree
    lines.append("PAIR LABELS " + json.dumps(out["pair_labels"])); lines.append("VERDICTS " + json.dumps(V)); lines.append("SCORER AGREEMENT (lexicon vs llama, memory label, testable) " + json.dumps(agree))
    (dirp / "an_pers.json").write_text(json.dumps(out, indent=1, default=float)); (dirp / "an_pers.txt").write_text("\n".join(lines))
    print("\n".join(lines[-4:]))


def labels_copy(c):
    r, lo = c["r"], {k: v[0] for k, v in c["ci_r"].items()}; hi = {k: v[1] for k, v in c["ci_r"].items()}
    if not c["gate"]["ok"]: return "NOT_TESTABLE"
    dD, hiD, loD = c["rD"]["DSC"], c["ci_rD"]["DSC"][1], c["ci_rD"]["DSC"][0]
    if (r["zeroSC"] >= 0.8 and lo["zeroSC"] >= 0.7 and r["NSC"] >= 0.8 and lo["NSC"] >= 0.7 and r["DSC"] >= 0.8 and lo["DSC"] >= 0.7 and dD <= 0.1 and hiD <= 0.2
            and r["rec"] <= 0.2 and hi["rec"] <= 0.3):
        return "ATTENTION_POLE"
    if dD >= 0.3 and loD >= 0.2: return "STATE_LEAKS"
    return "INTERMEDIATE"


def copy(dirp, tags):
    dirp = Path(dirp); out, lines = {}, []
    PL = {}
    for t in tags:
        labs = []
        for d in (1, 2):
            R = json.loads((dirp / f"{t}_copy_d{d}.json").read_text())
            items = R["items"]
            xH, xD = {}, {}
            for arm, texts in R["batch"].items():
                L = [D.copy_label(x, it["vH"], it["vD"]) for x, it in zip(texts, items)]
                xH[arm] = np.array([[float(l == "H")] for l in L]); xD[arm] = np.array([[float(l == "D")] for l in L])
            c = cell_from(xH, xD, SEED + 10 + d, GATE_C, BASE_C)
            lab = labels_copy(c); labs.append(lab)
            out[f"{t}|d{d}"] = dict(cell=c, label=lab, checks=dict(own=max(R["checks"]["own_vs_full"]), zero=min(R["checks"]["zero_vs_full"]), rec0=min(R["checks"]["rec_vs_rec0"])))
            lines.append(f"{t} d{d} n {len(items)} gate {c['gate']} -> {lab}")
            lines.append("     arm      rH [ci]            rD  | r [ci]")
            for a in ARMS_C:
                if a in c["rH"]:
                    lines.append(f"     {a:8s} {c['rH'][a]:.2f} [{c['ci_rH'][a][0]:.2f},{c['ci_rH'][a][1]:.2f}]  {c['rD'][a]:.2f} | {c['r'][a]:.2f} [{c['ci_r'][a][0]:.2f},{c['ci_r'][a][1]:.2f}]")
        PL[t] = pair(*labs)
    h = [t for t in tags if PL[t] == "ATTENTION_POLE"]
    out["pair_labels"] = PL; out["verdict"] = "COPY_POLE_SUPPORTED" if len(h) >= 2 else "COPY_POLE_OPEN" if len(h) + sum(PL[t] == "NOT_TESTABLE" for t in tags) >= 2 else "COPY_POLE_FAILS"
    lines.append("PAIR LABELS " + json.dumps(PL) + " VERDICT " + out["verdict"])
    (dirp / "an_copy.json").write_text(json.dumps(out, indent=1, default=float)); (dirp / "an_copy.txt").write_text("\n".join(lines)); print("\n".join(lines[-1:]))


def selfcheck():
    rng = np.random.default_rng(0)
    nI, nQ = 7, 12
    def g(p): return (rng.random((nI, nQ)) < p).astype(float)
    xH = {a: g(0.9) for a in ARMS_P}; xD = {a: g(0.0) for a in ARMS_P}
    xH.update({"Nrun": g(0.0), "zeroSC": g(0.0), "NSC": g(0.0), "DSC": g(0.0), "rec": g(0.2), "rN_SC": g(0.9), "NS": g(0.0), "NC": g(0.9)}); xD["DSC"] = g(0.8)
    c = cell_from(xH, xD, 1, 0.6, 0.15)
    lab = labels_persona(c)
    assert lab["zero"] == "STATE_NECESSARY" and lab["donor"] == "FOLLOWS_STATE" and lab["memory"] == "STATE_CARRIED", lab
    xH2 = dict(xH); xH2["zeroSC"] = g(0.6); xH2["NSC"] = g(0.6); xH2["DSC"] = g(0.0)
    c2 = cell_from(xH2, xD, 2, 0.6, 0.15)
    assert labels_persona(c2)["memory"] in ("TWO_MEMORIES", "INTERMEDIATE")
    print("selfcheck ok", lab, labels_persona(c2))


if __name__ == "__main__":
    m = sys.argv[1]
    if m == "selfcheck": selfcheck()
    elif m == "pilotp": pilotp(sys.argv[2], sys.argv[3:])
    elif m == "pilotj": pilotj(sys.argv[2], sys.argv[3:])
    elif m == "pers": pers(sys.argv[2], sys.argv[3:])
    elif m == "copy": copy(sys.argv[2], sys.argv[3:])
