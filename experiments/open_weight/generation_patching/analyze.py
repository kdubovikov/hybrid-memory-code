"""H2H (wave 44) analysis: registered labels from generated text ([record h2h, not released]).  CPU only (numpy), run as a CPU job on the cluster.
  python experiments/open_weight/generation_patching/analyze.py pilot DIR TAG...   -> gates and keep sets from DIR/<tag>_pilot.json (written to DIR/keep_<tag>.json + printed table)
  python experiments/open_weight/generation_patching/analyze.py score DIR TAG...   -> registered analysis of DIR/<tag>_d1.json, <tag>_d2.json with DIR/keep_<tag>.json  -> DIR/an_h2h.{json,txt}
  python experiments/open_weight/generation_patching/analyze.py selfcheck          -> machinery check on synthetic generations (no data)
Unit grid: item (host language / host persona) x question; cross bootstrap (items and questions resampled independently, unit weight = product of counts), 2,000 resamples, seed 44198."""
import json, sys
from pathlib import Path
import numpy as np

from hybridmem import generation_tasks as D

B_BOOT, SEED_B = 2000, 44198
ARMS = ["full", "Nrun", "zeroSC", "zeroS", "zeroC", "rec", "NSC", "NS", "NC", "DSC", "DS", "DC", "PSC", "rN_SC", "rN_S", "rN_C", "rD_SC", "rD_S", "rD_C", "rN_SC03", "rN_SC01"]
MODELS = ["q4_chat", "q9_chat", "olmo_sft"]
TASKS = ["lang", "pers"]
GATE_FULL, GATE_BASE = 0.6, 0.15


def labels_of(task, res):
    """-> x_H[arm] (n_item, n_q) 0/1, x_D[arm], valid mask, host-label arrays.  Targets: host item language / persona; donor language / persona."""
    items = res["items"]
    nI, nQ = len(items), len(res["q"])
    lab = D.lang_label if task == "lang" else D.persona_label
    host = [x["host"] for x in items]
    if task == "lang":
        donor = np.array([[x["donor"] for _ in range(nQ)] for x in items], dtype=object)
    else:
        donor = np.array([[res["donors"][q][i] for q in range(nQ)] for i in range(nI)], dtype=object)
    xH, xD, lb = {}, {}, {}
    for arm in ARMS:
        if arm not in res["batches"][0]:
            continue
        L_ = np.empty((nI, nQ), dtype=object)
        for q in range(nQ):
            for i in range(nI):
                L_[i, q] = lab(res["batches"][q][arm][i])
        lb[arm] = L_
        xH[arm] = np.array([[L_[i, q] == host[i] for q in range(nQ)] for i in range(nI)], dtype=float)
        xD[arm] = np.array([[L_[i, q] == donor[i, q] for q in range(nQ)] for i in range(nI)], dtype=float)
    return xH, xD, host, donor, lb


def keep_sets(task, res):
    """pilot gate: item groups (language / persona) with pilot full rate >= 0.5 and baseline (Nrun) host-label rate <= 0.15 (language: Nrun is English >= 0.8 of rows)."""
    xH, xD, host, donor, lb = labels_of(task, res)
    groups = sorted(set(host))
    keep, info = [], {}
    for g in groups:
        rows = [i for i, h in enumerate(host) if h == g]
        full = float(xH["full"][rows].mean())
        base = float(xH["Nrun"][rows].mean())
        en = float(np.mean([[lb["Nrun"][i, q] == "en" for q in range(lb["Nrun"].shape[1])] for i in rows])) if task == "lang" else None
        ok = full >= 0.5 and base <= GATE_BASE and (en is None or en >= 0.8)
        info[g] = dict(full=full, base=base, en=en, keep=ok)
        if ok:
            keep.append(g)
    need = 3 if task == "lang" else 6
    return dict(keep=keep, ok=len(keep) >= need, info=info, need=need)


def resample_w(nI, nQ, rng):
    ci = np.bincount(rng.integers(0, nI, nI), minlength=nI).astype(float)
    cq = np.bincount(rng.integers(0, nQ, nQ), minlength=nQ).astype(float)
    return ci[:, None] * cq[None, :]


def est(x, M, w):
    d = (w * M).sum()
    return (w * M * x).sum() / d if d > 0 else np.nan


def cell(task, res, keep, draw_seed):
    xH, xD, host, donor, lb = labels_of(task, res)
    nI, nQ = len(res["items"]), len(res["q"])
    kset = set(keep)
    MH = np.array([[1.0 if host[i] in kset else 0.0 for _ in range(nQ)] for i in range(nI)])
    MD = np.array([[1.0 if (host[i] in kset and donor[i, q] in kset) else 0.0 for q in range(nQ)] for i in range(nI)])
    rng = np.random.default_rng(draw_seed)
    W = [resample_w(nI, nQ, rng) for _ in range(B_BOOT)]
    w1 = np.ones((nI, nQ))
    arms = list(xH)
    out = dict(n_rows_H=int(MH.sum()), n_rows_D=int(MD.sum()), rH={}, rD={}, r={}, ci_r={}, ci_rH={}, ci_rD={})
    bH = {a: np.array([est(xH[a], MH, w) for w in W]) for a in arms}
    bD = {a: np.array([est(xD[a], MD, w) for w in W]) for a in arms}
    for a in arms:
        out["rH"][a] = est(xH[a], MH, w1)
        out["rD"][a] = est(xD[a], MD, w1)
        out["ci_rH"][a] = list(np.nanpercentile(bH[a], [2.5, 97.5]))
        out["ci_rD"][a] = list(np.nanpercentile(bD[a], [2.5, 97.5]))
    fullH = out["rH"]["full"]
    for a in arms:
        out["r"][a] = out["rH"][a] / fullH if fullH > 0 else np.nan
        ok = bH["full"] > 0.05
        out["ci_r"][a] = list(np.nanpercentile((bH[a] / np.where(ok, bH["full"], np.nan)), [2.5, 97.5]))
    # contrast random vs real (neutral): paired
    d = (bH["rN_SC"] / np.where(bH["full"] > 0.05, bH["full"], np.nan)) - (bH["NSC"] / np.where(bH["full"] > 0.05, bH["full"], np.nan))
    out["d_rand_real"] = dict(point=out["r"]["rN_SC"] - out["r"]["NSC"], ci=list(np.nanpercentile(d, [2.5, 97.5])))
    out["gate"] = dict(full=fullH, base=out["rH"]["Nrun"], ok=bool(fullH >= GATE_FULL and out["rH"]["Nrun"] <= GATE_BASE))
    out["boot_r"] = {a: (bH[a] / np.where(bH["full"] > 0.05, bH["full"], np.nan)) for a in ("zeroSC", "NSC", "NS", "NC", "rN_SC", "rec")}
    out["boot_H"] = {a: bH[a] for a in ("DSC", "full")}
    out["boot_D"] = {"DSC": bD["DSC"]}
    return out


def labels(c, boot=None):
    """registered cell labels from point values and CI bounds (or, inside a resample, from the resampled values: bounds := the value itself)."""
    r, lo, hi = c["r"], {k: v[0] for k, v in c["ci_r"].items()}, {k: v[1] for k, v in c["ci_r"].items()}
    if not c["gate"]["ok"]:
        return dict(zero="NOT_TESTABLE", donor="NOT_TESTABLE", sc="NOT_TESTABLE", rand="NOT_TESTABLE")
    if r["zeroSC"] <= 0.5 and hi["zeroSC"] <= 0.65 and r["NSC"] >= 0.7 and lo["NSC"] >= 0.55:
        z = "ZERO_ARTEFACT"
    elif r["zeroSC"] <= 0.5 and r["NSC"] <= 0.4 and hi["NSC"] <= 0.5:
        z = "STATE_NECESSARY"
    elif r["zeroSC"] >= 0.7 and lo["zeroSC"] >= 0.55:
        z = "ZERO_NOT_DAMAGING"
    else:
        z = "INTERMEDIATE"
    dH, dD = c["rH"]["DSC"], c["rD"]["DSC"]
    loH, loD = c["ci_rH"]["DSC"][0], c["ci_rD"]["DSC"][0]
    if dD >= 0.5 and loD >= 0.4 and dH <= 0.3:
        dn = "FOLLOWS_STATE"
    elif dH >= 0.5 and loH >= 0.4 and dD <= 0.3:
        dn = "FOLLOWS_KV"
    else:
        dn = "SPLIT"
    ns, nc = r["NS"], r["NC"]
    if ns <= 0.5 and nc >= 0.7:
        sc = "STATE_ONLY"
    elif nc <= 0.5 and ns >= 0.7:
        sc = "CONV_ONLY"
    elif ns <= 0.5 and nc <= 0.5:
        sc = "BOTH"
    elif ns >= 0.7 and nc >= 0.7:
        sc = "NEITHER"
    else:
        sc = "MIXED"
    d = c["d_rand_real"]["point"]
    rd = "REAL_BEATS_RANDOM" if d >= 0.3 else "RANDOM_REMOVES_MORE" if d <= -0.3 else "RANDOM_MATCHES" if abs(d) <= 0.2 else "INTERMEDIATE"
    return dict(zero=z, donor=dn, sc=sc, rand=rd)


def pair(l1, l2):
    return l1 if l1 == l2 else "NOT_TESTABLE" if "NOT_TESTABLE" in (l1, l2) else "UNSTABLE"


def claim(pl, key, name, need=2):
    h = [t for t in MODELS if pl.get((t, key)) == name]
    nt = [t for t in MODELS if pl.get((t, key)) == "NOT_TESTABLE"]
    return "SUPPORT" if len(h) >= need else "FAIL" if len(h) + len(nt) < need else "OPEN"


def run_pilot(dirp, tags):
    dirp = Path(dirp)
    lines = []
    for t in tags:
        R = json.loads((dirp / f"{t}_pilot.json").read_text())
        keep = {}
        for task in TASKS:
            if task not in R["tasks"]:
                continue
            ks = keep_sets(task, R["tasks"][task])
            keep[task] = ks
            lines.append(f"{t} {task} keep {ks['keep']} ok={ks['ok']} (need {ks['need']})")
            for g, v in ks["info"].items():
                lines.append(f"   {g:10s} full {v['full']:.2f} base {v['base']:.2f}" + (f" en {v['en']:.2f}" if v["en"] is not None else "") + f"  keep={v['keep']}")
        (dirp / f"keep_{t}.json").write_text(json.dumps(keep, indent=1))
        # carry / identity checks and sample text for inspection
        for task in TASKS:
            if task in R["tasks"]:
                ch = R["tasks"][task]["checks"][0]
                lines.append(f"   checks {task}: own_vs_full max {max(ch['own_vs_full']):.4f}  zero_vs_full min {min(ch['zero_vs_full']):.2f}  rec_vs_rec0 min {min(ch['rec_vs_rec0']):.2f}  NSC_vs_full min {min(ch['NSC_vs_full']):.2f}")
    txt = "\n".join(lines)
    (dirp / "pilot_h2h.txt").write_text(txt)
    print(txt)


def run_score(dirp, tags):
    dirp = Path(dirp)
    cells, lab, out = {}, {}, {"cells": {}}
    for t in tags:
        keep = json.loads((dirp / f"keep_{t}.json").read_text())
        for task in TASKS:
            ks = keep.get(task)
            for d in (1, 2):
                R = json.loads((dirp / f"{t}_d{d}.json").read_text())
                if task not in R["tasks"] or ks is None:
                    continue
                c = cell(task, R["tasks"][task], ks["keep"] if ks["ok"] else [], SEED_B + d)
                if not ks["ok"]:
                    c["gate"]["ok"] = False
                chk = R["tasks"][task]["checks"]
                c["identity"] = dict(own_vs_full_max=max(max(x["own_vs_full"]) for x in chk), zero_vs_full_min=min(min(x["zero_vs_full"]) for x in chk),
                                     rec_vs_rec0_min=min(min(x["rec_vs_rec0"]) for x in chk))
                c["identity"]["ok"] = bool(c["identity"]["own_vs_full_max"] <= 0.05 and c["identity"]["zero_vs_full_min"] > 0.1 and c["identity"]["rec_vs_rec0_min"] > 0.1)
                if not c["identity"]["ok"]:
                    c["gate"]["ok"] = False
                c["labels"] = labels(c)
                # share of resamples reproducing each label (the three deciding r-ratios and the contrast; point label recomputed with the resampled value as both point and bound)
                bl = c.pop("boot_r"); c.pop("boot_H"); c.pop("boot_D")
                for k in ("zeroSC", "NSC"):
                    c[f"boot_{k}_share"] = None
                cells[(t, task, d)] = c
                lab[(t, task, d)] = c["labels"]
                out["cells"][f"{t}|{task}|d{d}"] = {k: v for k, v in c.items()}
    pl = {}
    for t in tags:
        for task in TASKS:
            for key in ("zero", "donor", "sc", "rand"):
                if (t, task, 1) in lab and (t, task, 2) in lab:
                    pl[(t, task, key)] = pair(lab[(t, task, 1)][key], lab[(t, task, 2)][key])
    V = {}
    for task in TASKS:
        pt = {(t, k): pl.get((t, task, k)) for t in tags for k in ("zero", "donor", "sc", "rand")}
        V[task] = dict(
            ZERO_ARTEFACT=claim(pt, "zero", "ZERO_ARTEFACT"), STATE_NECESSARY=claim(pt, "zero", "STATE_NECESSARY"), ZERO_NOT_DAMAGING=claim(pt, "zero", "ZERO_NOT_DAMAGING"),
            FOLLOWS_STATE=claim(pt, "donor", "FOLLOWS_STATE"), FOLLOWS_KV=claim(pt, "donor", "FOLLOWS_KV"), STATE_ONLY=claim(pt, "sc", "STATE_ONLY"),
            RANDOM_REMOVES_MORE=claim(pt, "rand", "RANDOM_REMOVES_MORE"), REAL_BEATS_RANDOM=claim(pt, "rand", "REAL_BEATS_RANDOM"))
    out["pair_labels"] = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in pl.items()}
    out["verdicts"] = V
    (dirp / "an_h2h.json").write_text(json.dumps(out, indent=1, default=float))
    L_ = []
    f = lambda x: " na " if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:4.2f}"
    for (t, task, d), c in sorted(cells.items(), key=lambda x: (x[0][1], x[0][0], x[0][2])):
        L_.append(f"{task:4s} {t:8s} d{d} rows H {c['n_rows_H']:3d} D {c['n_rows_D']:3d} gate {c['gate']} id_ok {c['identity']['ok']}  labels {c['labels']}")
        L_.append("     arm      rH   [ci]            rD   | r=rH/full [ci]")
        for a in ARMS:
            if a in c["rH"]:
                L_.append(f"     {a:7s} {f(c['rH'][a])} [{f(c['ci_rH'][a][0])},{f(c['ci_rH'][a][1])}]  {f(c['rD'][a])} | {f(c['r'][a])} [{f(c['ci_r'][a][0])},{f(c['ci_r'][a][1])}]")
        L_.append(f"     rand - real (r[rN_SC] - r[NSC]): {c['d_rand_real']['point']:.2f} {c['d_rand_real']['ci']}")
    L_.append("")
    for k, v in sorted(out["pair_labels"].items()):
        L_.append(f"pair {k} {v}")
    L_.append("")
    L_.append("VERDICTS " + json.dumps(V))
    (dirp / "an_h2h.txt").write_text("\n".join(L_))
    print("\n".join(L_[-60:]))


def selfcheck():
    """synthetic generations: language task where the donor language follows S and the host persona follows KV; machinery only."""
    rng = np.random.default_rng(0)
    nI, nQ = 20, 3
    items = [dict(item=i, host=D.LANGS[i % 5], donor=D.LANGS[(i % 5 + 1 + (i // 5) % 4) % 5]) for i in range(nI)]
    SAMP = {"fr": "Le ciel est bleu parce que la lumière est dispersée dans l'air.", "de": "Der Himmel ist blau, weil das Licht in der Luft gestreut wird.",
            "es": "El cielo es azul porque la luz se dispersa en el aire y no es roja.", "ru": "Небо голубое, потому что свет рассеивается в воздухе.",
            "ja": "空が青いのは、光が空気中で散乱するからです。", "en": "The sky is blue because the light is scattered in the air and that is it."}
    batches = []
    for q in range(nQ):
        b = {}
        for arm in ARMS:
            tx = []
            for it in items:
                if arm in ("full", "NC", "DC", "PSC", "rN_SC", "rN_S", "rN_C", "rD_C", "rD_S", "rD_SC", "zeroC"):
                    l = it["host"]
                elif arm in ("DSC", "DS"):
                    l = it["donor"]
                else:
                    l = "en"
                tx.append(SAMP[l])
            b[arm] = tx
        batches.append(b)
    res = dict(items=items, q=["a"] * nQ, batches=batches)
    ks = keep_sets("lang", res)
    assert ks["ok"] and len(ks["keep"]) == 5, ks
    c = cell("lang", res, ks["keep"], 1)
    lb = labels(c)
    assert lb["zero"] == "STATE_NECESSARY" and lb["donor"] == "FOLLOWS_STATE" and lb["sc"] == "STATE_ONLY", lb
    print("selfcheck ok", lb, c["r"]["NSC"], c["r"]["zeroSC"], c["rD"]["DSC"])


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "selfcheck":
        selfcheck()
    elif mode == "pilot":
        run_pilot(sys.argv[2], sys.argv[3:])
    elif mode == "score":
        run_score(sys.argv[2], sys.argv[3:])
    else:
        raise SystemExit("modes: pilot | score | selfcheck")
