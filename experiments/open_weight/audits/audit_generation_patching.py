"""Audit 45, thread H2H ([record h2h, not released]): independent recomputation from the per-row generations.
python -m experiments.open_weight.audits.audit_generation_patching  -> results/audits/h2h_recompute.{txt,json}
Own labellers (common.my_lang / my_persona), own cross bootstrap (2,000, seed 45450 + draw), own label logic written from doc section 5."""
from hybridmem import paths
import json, re
import numpy as np
from experiments.open_weight.audits.common import ROOT, LEX, my_lang, my_persona, cross_w, wmean, pct, pair, f2, write

D = paths.RESULTS / "generation_patching"
MODELS = ["q4_chat", "q9_chat", "olmo_sft"]
TASKS = ["lang", "pers"]
REAL_ARMS = ["full", "Nrun", "zeroSC", "rec", "NSC", "NS", "NC", "DSC", "DS", "DC", "PSC"]
RAND_ARMS = ["rN_SC", "rN_S", "rN_C", "rN_SC03", "rN_SC01"]
L = []
P = lambda *a: L.append(" ".join(str(x) for x in a))
OBJ = {"cells": {}, "empty": {}, "labeller_xcheck": {}, "keep": {}}


def lab_fn(task):
    return my_lang if task == "lang" else my_persona


# ---------------------------------------------------------------- 1. labeller cross-check on every text in pilot + scored files
nmis, ntot = {"lang": 0, "pers": 0}, {"lang": 0, "pers": 0}
for t in MODELS:
    for split in ("pilot", "d1", "d2"):
        R = json.loads((D / f"{t}_{split}.json").read_text())
        for task in TASKS:
            reg = LEX.lang_label if task == "lang" else LEX.persona_label
            for b in R["tasks"][task]["batches"]:
                for arm, texts in b.items():
                    for x in texts:
                        ntot[task] += 1
                        nmis[task] += my_persona(x) != reg(x) if task == "pers" else my_lang(x) != reg(x)
P("1. labeller cross-check (own re-implementation vs registered labeller, all pilot + scored generations):", {k: f"{nmis[k]} / {ntot[k]} differ" for k in TASKS})
OBJ["labeller_xcheck"] = dict(mismatch=nmis, total=ntot)

# ---------------------------------------------------------------- 2. keep sets from the pilots (doc section 4)
P("\n2. keep sets (pilot full rate >= .5, Nrun <= .15, language: Nrun English >= .8; >= 3 languages / >= 6 personas)")
KEEP = {}
for t in MODELS:
    R = json.loads((D / f"{t}_pilot.json").read_text())
    reg = json.loads((D / f"keep_{t}.json").read_text())
    for task in TASKS:
        T = R["tasks"][task]
        lab = lab_fn(task)
        hosts = [it["host"] for it in T["items"]]
        keep = []
        for g in sorted(set(hosts)):
            rows = [i for i, h in enumerate(hosts) if h == g]
            full = np.mean([lab(b["full"][i]) == g for b in T["batches"] for i in rows])
            base = np.mean([lab(b["Nrun"][i]) == g for b in T["batches"] for i in rows])
            en = np.mean([lab(b["Nrun"][i]) == "en" for b in T["batches"] for i in rows]) if task == "lang" else 1.0
            if full >= 0.5 and base <= 0.15 and en >= 0.8:
                keep.append(g)
        ok = len(keep) >= (3 if task == "lang" else 6)
        KEEP[(t, task)] = keep
        same = sorted(keep) == sorted(reg[task]["keep"]) and ok == reg[task]["ok"]
        P(f"   {t:8s} {task}: own keep {sorted(keep)} ok={ok} | registered {'IDENTICAL' if same else 'DIFFERENT: ' + str(reg[task]['keep'])}")
        OBJ["keep"][f"{t}|{task}"] = dict(own=sorted(keep), ok=ok, same_as_registered=same)

# ---------------------------------------------------------------- 3. scored cells
A = json.loads((D / "an_h2h.json").read_text())


def cell(t, task, d):
    R = json.loads((D / f"{t}_d{d}.json").read_text())
    T = R["tasks"][task]
    items, nQ = T["items"], len(T["q"])
    nI = len(items)
    lab = lab_fn(task)
    host = [it["host"] for it in items]
    donor = [[(it["donor"] if task == "lang" else T["donors"][q][i]) for q in range(nQ)] for i, it in enumerate(items)]
    K = set(KEEP[(t, task)])
    MH = np.array([[float(host[i] in K)] * nQ for i in range(nI)])
    MD = np.array([[float(host[i] in K and donor[i][q] in K) for q in range(nQ)] for i in range(nI)])
    arms = list(T["batches"][0])
    xH, xD, emp, emp_raw = {}, {}, {}, {}
    for a in arms:
        lb = [[lab(T["batches"][q][a][i]) for q in range(nQ)] for i in range(nI)]
        xH[a] = np.array([[float(lb[i][q] == host[i]) for q in range(nQ)] for i in range(nI)])
        xD[a] = np.array([[float(lb[i][q] == donor[i][q]) for q in range(nQ)] for i in range(nI)])
        txt = [T["batches"][q][a][i] for q in range(nQ) for i in range(nI)]
        emp[a] = float(np.mean([len(x.strip()) < 5 for x in txt]))
        emp_raw[a] = float(np.mean([len(x) < 5 for x in txt]))
    rng = np.random.default_rng(45450 + d)
    W = cross_w(nI, nQ, rng)
    one = np.ones((1, nI, nQ))
    c = dict(nH=int(MH.sum()), nD=int(MD.sum()), rH={}, rD={}, r={}, ci_r={}, ci_rH={}, ci_rD={}, empty=emp, empty_raw=emp_raw)
    bH = {a: wmean(xH[a], MH, W) for a in arms}
    bD = {a: wmean(xD[a], MD, W) for a in arms}
    full = float(wmean(xH["full"], MH, one)[0])
    den = np.where(bH["full"] > 0.05, bH["full"], np.nan)
    for a in arms:
        c["rH"][a] = float(wmean(xH[a], MH, one)[0])
        c["rD"][a] = float(wmean(xD[a], MD, one)[0])
        c["r"][a] = c["rH"][a] / full if full > 0 else np.nan
        c["ci_rH"][a], c["ci_rD"][a] = pct(bH[a]), pct(bD[a])
        c["ci_r"][a] = pct(bH[a] / den)
    c["d"] = c["r"]["rN_SC"] - c["r"]["NSC"]
    chk = T["checks"]
    idok = max(max(x["own_vs_full"]) for x in chk) <= 0.05 and min(min(x["zero_vs_full"]) for x in chk) > 0.1 and min(min(x["rec_vs_rec0"]) for x in chk) > 0.1
    c["identity_ok"] = bool(idok)
    c["identity"] = dict(own=max(max(x["own_vs_full"]) for x in chk), zero=min(min(x["zero_vs_full"]) for x in chk), rec0=min(min(x["rec_vs_rec0"]) for x in chk))
    keep_ok = len(K) >= (3 if task == "lang" else 6)
    c["gate_ok"] = bool(full >= 0.6 and c["rH"]["Nrun"] <= 0.15 and keep_ok and idok)
    c["labels"] = labels(c)
    return c


def labels(c):
    if not c["gate_ok"]:
        return dict(zero="NOT_TESTABLE", donor="NOT_TESTABLE", sc="NOT_TESTABLE", rand="NOT_TESTABLE")
    r, lo, hi = c["r"], {a: v[0] for a, v in c["ci_r"].items()}, {a: v[1] for a, v in c["ci_r"].items()}
    if r["zeroSC"] <= 0.5 and hi["zeroSC"] <= 0.65 and r["NSC"] >= 0.7 and lo["NSC"] >= 0.55:
        z = "ZERO_ARTEFACT"
    elif r["zeroSC"] <= 0.5 and r["NSC"] <= 0.4 and hi["NSC"] <= 0.5:
        z = "STATE_NECESSARY"
    elif r["zeroSC"] >= 0.7 and lo["zeroSC"] >= 0.55:
        z = "ZERO_NOT_DAMAGING"
    else:
        z = "INTERMEDIATE"
    # donor label: doc says rD(DSC) / rH(DSC) "with lower bound"; rates (not ratios) as the doc writes rD and rH
    rd, rh = c["rD"]["DSC"], c["rH"]["DSC"]
    if rd >= 0.5 and c["ci_rD"]["DSC"][0] >= 0.4 and rh <= 0.3:
        dn = "FOLLOWS_STATE"
    elif rh >= 0.5 and c["ci_rH"]["DSC"][0] >= 0.4 and rd <= 0.3:
        dn = "FOLLOWS_KV"
    else:
        dn = "SPLIT"
    ns, nc = r["NS"], r["NC"]
    sc = ("STATE_ONLY" if ns <= 0.5 and nc >= 0.7 else "CONV_ONLY" if nc <= 0.5 and ns >= 0.7 else "BOTH" if ns <= 0.5 and nc <= 0.5
          else "NEITHER" if ns >= 0.7 and nc >= 0.7 else "MIXED")
    d = c["d"]
    rnd = "REAL_BEATS_RANDOM" if d >= 0.3 else "RANDOM_REMOVES_MORE" if d <= -0.3 else "RANDOM_MATCHES" if abs(d) <= 0.2 else "INTERMEDIATE"
    return dict(zero=z, donor=dn, sc=sc, rand=rnd)


C = {}
P("\n3. scored cells: own values vs an_h2h.json (max |diff| over arms of rH, rD, r) and own labels vs registered")
maxdiff = 0.0
for t in MODELS:
    for task in TASKS:
        for d in (1, 2):
            c = cell(t, task, d)
            C[(t, task, d)] = c
            reg = A["cells"][f"{t}|{task}|d{d}"]
            md = max(max(abs(c[k][a] - reg[k][a]) for a in c[k] if not (np.isnan(c[k][a]) and np.isnan(reg[k][a]))) for k in ("rH", "rD", "r"))
            maxdiff = max(maxdiff, md)
            mism = {k: (c["labels"][k], reg["labels"][k]) for k in c["labels"] if c["labels"][k] != reg["labels"][k]}
            ci_diff = max(abs(c["ci_r"][a][j] - reg["ci_r"][a][j]) for a in c["ci_r"] for j in (0, 1) if not np.isnan(reg["ci_r"][a][j]))
            P(f"   {task} {t:8s} d{d}: nH {c['nH']} nD {c['nD']} full {c['rH']['full']:.3f} Nrun {c['rH']['Nrun']:.3f} gate {c['gate_ok']} (reg {reg['gate']['ok']}) id {c['identity_ok']} "
              f"| max|diff| {md:.1e} | own-vs-reg CI bound max |diff| {ci_diff:.3f} | labels {c['labels']} {'MATCH' if not mism else 'MISMATCH ' + str(mism)}")
            OBJ["cells"][f"{t}|{task}|d{d}"] = {k: c[k] for k in ("nH", "nD", "rH", "rD", "r", "ci_r", "ci_rH", "ci_rD", "d", "gate_ok", "identity", "labels", "empty", "empty_raw")}
P(f"   overall max |diff| of point values vs an_h2h.json: {maxdiff:.2e}")

# per-arm table (draw 1 / draw 2)
for task in TASKS:
    P(f"\n   {task}: r = rH(arm)/rH(full) d1 / d2 (full row = rH; 'rD' rows = donor-installed rate)")
    P("   " + f"{'arm':9s}" + "".join(f"{t:>16s}" for t in MODELS))
    for a in REAL_ARMS + RAND_ARMS:
        key = "rH" if a == "full" else "r"
        P("   " + f"{a:9s}" + "".join(f"{f2(C[(t, task, 1)][key][a]):>8s} /{f2(C[(t, task, 2)][key][a])}" for t in MODELS))
        if a in ("DSC", "DS", "DC", "rN_SC"):
            P("   " + f"{a + ' rD':9s}" + "".join(f"{f2(C[(t, task, 1)]['rD'][a]):>8s} /{f2(C[(t, task, 2)]['rD'][a])}" for t in MODELS))

# ---------------------------------------------------------------- 4. compare with paper/tables/T7_head_to_head.md (two decimals)
P("\n4. paper/tables/T7_head_to_head.md vs own values rounded to 2 d.p.")
T7 = (ROOT / "results" / "tables" / "T7_head_to_head.md").read_text().split("**H2H Persona")
nmis7, ncmp = 0, 0
for task, blk in zip(TASKS, T7):
    for line in blk.splitlines():
        m = re.match(r"\| (\w+) \| (.+) \|$", line)
        if not m or m.group(1) in ("arm",):
            continue
        a = m.group(1)
        vals = [v.strip() for v in m.group(2).split("|")]
        for t, v in zip(MODELS, vals):
            for d, s in zip((1, 2), v.split("/")):
                own = C[(t, task, d)]["rH" if a == "full" else "r"][a]
                ncmp += 1
                if f"{own:.2f}" != s.strip():
                    nmis7 += 1
                    P(f"   MISMATCH {task} {a} {t} d{d}: table {s.strip()} own {own:.4f}")
P(f"   {ncmp} numbers compared, {nmis7} mismatches")

# ---------------------------------------------------------------- 5. pair labels, verdicts, headline strings
P("\n5. pair labels / verdicts / headlines (doc section 5)")
PL = {}
for t in MODELS:
    for task in TASKS:
        for k in ("zero", "donor", "sc", "rand"):
            PL[(t, task, k)] = pair(C[(t, task, 1)]["labels"][k], C[(t, task, 2)]["labels"][k])
            reg = A["pair_labels"][f"{t}|{task}|{k}"]
            if PL[(t, task, k)] != reg:
                P(f"   PAIR MISMATCH {t} {task} {k}: own {PL[(t, task, k)]} reg {reg}")
P("   pair labels:", {f"{t}|{task}": {k: PL[(t, task, k)] for k in ("zero", "donor", "sc", "rand")} for t in MODELS for task in TASKS})


def claim(task, key, name):
    h = sum(PL[(t, task, key)] == name for t in MODELS)
    nt = sum(PL[(t, task, key)] == "NOT_TESTABLE" for t in MODELS)
    return "SUPPORT" if h >= 2 else "FAIL" if h + nt < 2 else "OPEN"


V = {}
for task in TASKS:
    V[task] = {nm: claim(task, k, nm) for k, nm in (("zero", "ZERO_ARTEFACT"), ("zero", "STATE_NECESSARY"), ("zero", "ZERO_NOT_DAMAGING"), ("donor", "FOLLOWS_STATE"),
                                                    ("donor", "FOLLOWS_KV"), ("sc", "STATE_ONLY"), ("rand", "RANDOM_REMOVES_MORE"), ("rand", "REAL_BEATS_RANDOM"))}
    pre = "PERSONA" if task == "pers" else "LANGUAGE"
    za = V[task]["ZERO_ARTEFACT"] == "SUPPORT" and all(PL[(t, task, "zero")] == "ZERO_ARTEFACT" for t in ("q4_chat", "q9_chat"))
    V[task]["headline"] = f"{pre}_ZERO_ARTEFACT" if za else f"{pre}_STATE_NECESSARY" if V[task]["STATE_NECESSARY"] == "SUPPORT" else f"{pre}_BOTH_DEPENDS"
    regv = A["verdicts"][task]
    mm = {k: (V[task][k], regv[k]) for k in regv if V[task][k] != regv[k]}
    P(f"   {task}: {V[task]}  vs an_h2h.json: {'MATCH' if not mm else 'MISMATCH ' + str(mm)}")
OBJ["pair_labels"] = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in PL.items()}
OBJ["verdicts"] = V

# ---------------------------------------------------------------- 6. empty generations (< 5 characters after strip; raw length in brackets)
P("\n6. empty-generation rate (len(text.strip()) < 5) per arm, d1 / d2, lang | pers")
for t in MODELS:
    for a in REAL_ARMS + RAND_ARMS:
        v = [C[(t, task, d)]["empty"][a] for task in TASKS for d in (1, 2)]
        vr = [C[(t, task, d)]["empty_raw"][a] for task in TASKS for d in (1, 2)]
        if max(v) > 0 or a in RAND_ARMS:
            P(f"   {t:8s} {a:8s} lang {v[0]:.2f} / {v[1]:.2f} | pers {v[2]:.2f} / {v[3]:.2f}   (raw len<5: {' '.join(f'{x:.2f}' for x in vr)})")
real_max = max(C[(t, task, d)]["empty"][a] for t in MODELS for task in TASKS for d in (1, 2) for a in REAL_ARMS)
P(f"   max empty rate over every non-random arm, model, task, draw: {real_max:.3f}")
OBJ["empty_real_max"] = real_max


def rng_(vals):
    return f"{min(vals):.2f}-{max(vals):.2f}"


P("\n7. claim ranges (doc Results bullets, Stage-1 summary section 3)")
for t in MODELS:
    for a in RAND_ARMS:
        e = [C[(t, task, d)]["empty"][a] for task in TASKS for d in (1, 2)]
        rl = [C[(t, "lang", d)]["r"][a] for d in (1, 2)]
        rp = [C[(t, "pers", d)]["r"][a] for d in (1, 2)]
        P(f"   {t:8s} {a:8s} empty {rng_(e)} | lang r {rl[0]:.2f}/{rl[1]:.2f} | pers r {rp[0]:.2f}/{rp[1]:.2f}")
olmo_cells = [C[("olmo_sft", task, d)]["r"][a] for a in RAND_ARMS for task in TASKS for d in (1, 2)]
P(f"   olmo random arms: r range {rng_(olmo_cells)} over {len(olmo_cells)} cells")
rnc = [C[(t, task, d)]["r"]["rN_C"] for t in MODELS for task in TASKS for d in (1, 2)]
P(f"   rN_C r range all cells {rng_(rnc)}")
for task in TASKS:
    for a in ("zeroSC", "rec", "NSC", "NS", "NC", "DC", "DSC", "DS", "PSC"):
        P(f"   {task} {a:6s} r: " + "  ".join(f"{t} {C[(t, task, 1)]['r'][a]:.2f}/{C[(t, task, 2)]['r'][a]:.2f}" for t in MODELS)
          + ("   rD: " + "  ".join(f"{t} {C[(t, task, 1)]['rD'][a]:.2f}/{C[(t, task, 2)]['rD'][a]:.2f}" for t in MODELS) if a in ("DSC", "DS", "DC", "NC") else ""))
P("   identity minima over scored batches:", {f"{t}|{task}": {k: round(v, 3) for k, v in C[(t, task, 1)]["identity"].items()} for t in MODELS for task in TASKS})
P("   identity minima d2:", {f"{t}|{task}": {k: round(v, 3) for k, v in C[(t, task, 2)]["identity"].items()} for t in MODELS for task in TASKS})

# ---------------------------------------------------------------- 8. near-threshold
P("\n8. near-threshold quantities (within 0.05 of a bar used by a deciding label; gated cells only)")
bars = []
for (t, task, d), c in C.items():
    if not c["gate_ok"]:
        P(f"   {t} {task} d{d}: gate fails (full {c['rH']['full']:.3f} vs 0.6)")
        continue
    lo = {a: v[0] for a, v in c["ci_r"].items()}
    hi = {a: v[1] for a, v in c["ci_r"].items()}
    q = [("r zeroSC", c["r"]["zeroSC"], (0.5, 0.7)), ("hi zeroSC", hi["zeroSC"], (0.65,)), ("lo zeroSC", lo["zeroSC"], (0.55,)), ("r NSC", c["r"]["NSC"], (0.4, 0.7)),
         ("hi NSC", hi["NSC"], (0.5,)), ("lo NSC", lo["NSC"], (0.55,)), ("rD DSC", c["rD"]["DSC"], (0.5, 0.3)), ("rH DSC", c["rH"]["DSC"], (0.3, 0.5)),
         ("loD DSC", c["ci_rD"]["DSC"][0], (0.4,)), ("r NS", c["r"]["NS"], (0.5, 0.7)), ("r NC", c["r"]["NC"], (0.5, 0.7)), ("d", c["d"], (0.3, -0.3, 0.2, -0.2))]
    for nm, v, bs in q:
        for b in bs:
            if abs(v - b) <= 0.05:
                P(f"   {t} {task} d{d}: {nm} = {v:.3f} (bar {b})")
write("h2h_recompute", L, OBJ)
print("\n".join(L))
