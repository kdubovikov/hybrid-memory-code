"""pub40 ZM2 analysis (registration: [record ZM2, not released]).  Pure numpy.  Subcommands:
  screen  FILES...   : go criteria on pilot units (screen-mode outputs): per (model, variable) P1 expression, P2 AUC, P3 power, TESTABLE (full bar) and RUN (hard floor) flags.
  cell    OUT.json SCREEN_SUMMARY.json FILES... : per (model, variable, draw) rho statistics for the main outputs (one file per model and draw); b3 = the registered late block, plus every third; L* from the screen summary
  verdict CELLS.json : the registered cross-architecture verdicts from the cell table and the screen flags
Definitions (all fixed before any scored output):
  push(arm)   = donor-ward margin of the arm's raw readout (M: class log-mass ratio for lang / topic, logit difference for list / fact; yL: class mean-logit contrast for lang / topic, the same
                logit difference for list / fact);  eff(arm) = push(arm) - push(N0:host).
  blocks      = thirds of the recurrent layers (b3 = the late third; singles s1..sN are in layer order, the late singles are the last third).
  rho_late    = sum of the late singles' eff / eff(b3), per unit;  rho_all = sum of all singles' eff / eff(full);  rho_dose = the same late ratio at lam = 1/8.
  valid unit  = eff_M(b3) >= 2.0 nats (N0); for yL additionally eff_yL(b3) > 0.   Statistic = median of rho over valid units, 95 % percentile CI over 2,000 cluster-bootstrap resamples
                (seed 40299; robustness: seeds 40201-40230).  A cell with < 16 valid units is UNDERPOWERED.
  class       = SUPERADDITIVE (CI upper < 0.75), ADDITIVE (CI inside [0.75, 1.25]), REDUNDANT (CI lower > 1.25), MIXED.
  clusters    = lang: topic x query crossed (both directions kept); list: prompt (both donors kept); fact: item; topic: pair (both directions kept)."""
import json, sys
from pathlib import Path
import numpy as np

NB, SEED, ROBUST = 2000, 40299, list(range(40201, 40231))
LI = {"fr": 0, "de": 1, "en": 2}
THRESH_PUSH = 2.0
LATE_SUPER, ADD_LO, ADD_HI = 0.75, 0.75, 1.25
ARCH = {"gla": "GLA", "hgrn": "HGRN2", "ret": "RetNet", "dn": "DeltaNet", "gdn": "GatedDeltaNet", "olmo_b": "Olmo-Hybrid", "q4b": "Qwen3.5"}
TWIN = {"olmo_b": "olmo_s", "q4b": "q4c"}
POLICY_VARS = ("lang", "topic")
LOOKUP_VARS = ("list", "fact")


def push(kind, meta, raw):
    r = np.asarray(raw, float)
    if kind == "lang":
        i, j = LI[meta["donor_lang"]], LI[meta["host_lang"]]
        return r[i] - r[j], r[3 + i] - r[3 + j]
    if kind == "topic":
        i, j = meta["donor_idx"], meta["host_idx"]
        return r[i] - r[j], r[10 + i] - r[10 + j]
    return r[0] - r[1], r[0] - r[1]            # list: logit(donor next) - logit(host next); fact: logit(true) - logit(cf)


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()
    return float(gt)


def kind_of(var):
    return var


def unit_table(R, var):
    """-> dict(arm -> [n, 2] push (M, yL)), meta list"""
    us = R["vars"][var]["units"]
    keys = [k for k in us[0]["raw"] if k not in ("plain_host",)]
    P = {k: np.array([push(var, u["meta"], u["raw"][k]) for u in us if k in u["raw"]]) for k in keys}
    return us, P


# ------------------------------------------------------------------------------------------------ screen
def screen_cell(R, var):
    us, P = unit_table(R, var)
    h, f, b3, d = P["N0:host"], P["N0:full"], P["N0:b3"], P["donor_own"]
    out = dict(model=R["tag"], var=var, n=len(us))
    eff3 = b3[:, 0] - h[:, 0]
    out["P2_auc_host_vs_donor_own"] = auc(d[:, 0], h[:, 0])
    out["P3_share_b3_push_ge2"] = float((eff3 >= THRESH_PUSH).mean())
    out["median_b3_push"] = float(np.median(eff3))
    out["median_full_push"] = float(np.median(f[:, 0] - h[:, 0]))
    out["median_endpoint_gap"] = float(np.median(d[:, 0] - h[:, 0]))
    blk = {}
    for b in ("b1", "b2", "b3"):
        if f"N0:{b}" in P:
            e = P[f"N0:{b}"][:, 0] - h[:, 0]
            blk[b] = dict(median=float(np.median(e)), share_ge2=float((e >= THRESH_PUSH).mean()))
    out["blocks"] = blk
    # Addendum 1 (pre-scoring): the locus block L* = the third with the largest median pilot push (ties -> the later third)
    lstar = max(blk, key=lambda b: (round(blk[b]["median"], 9), b)) if blk else "b3"
    out["Lstar"] = lstar
    out["P3_share_Lstar_push_ge2"] = blk[lstar]["share_ge2"] if blk else out["P3_share_b3_push_ge2"]
    if var in ("lang", "topic"):
        out["P1_host_label_rate"] = float((h[:, 0] < 0).mean())            # M(host) < 0 : the unswapped run expresses the host class
        out["P1_donor_label_rate"] = float((d[:, 0] > 0).mean())           # M(donor run) > 0
        p1 = min(out["P1_host_label_rate"], out["P1_donor_label_rate"]) >= 0.8
    elif var == "list":
        th = np.array([u["meta"]["t_host"] for u in us]); td = np.array([u["meta"]["t_don"] for u in us])
        ah = np.array([u["raw"]["N0:host"][3] for u in us]); ad = np.array([u["raw"]["donor_own"][3] for u in us])
        out["P1_host_top1"] = float((ah == th).mean()); out["P1_donor_top1"] = float((ad == td).mean())
        p1 = min(out["P1_host_top1"], out["P1_donor_top1"]) >= 0.6
    else:                                                                 # fact: push = logit(true) - logit(cf)
        out["P1_host_cf_preferred"] = float((h[:, 0] < 0).mean())
        out["P1_donor_true_preferred"] = float((d[:, 0] > 0).mean())
        p1 = min(out["P1_host_cf_preferred"], out["P1_donor_true_preferred"]) >= 0.6
    out["P1"] = bool(p1)
    out["P2"] = bool(out["P2_auc_host_vs_donor_own"] >= 0.85)
    out["P3"] = bool(out["P3_share_b3_push_ge2"] >= 0.5)
    out["TESTABLE"] = bool(p1 and out["P2"] and out["P3"])                                   # registered (late block b3)
    out["P3_L"] = bool(out["P3_share_Lstar_push_ge2"] >= 0.5)
    out["TESTABLE_L"] = bool(p1 and out["P2"] and out["P3_L"])                                # Addendum 1 (locus block), used for the lookup verdict
    out["RUN"] = bool(out["P3_share_Lstar_push_ge2"] >= 0.25 and out["P2_auc_host_vs_donor_own"] >= 0.65)   # hard floor, on the locus block (Addendum 1; registered: b3)
    out["RUN_b3"] = bool(out["P3_share_b3_push_ge2"] >= 0.25 and out["P2_auc_host_vs_donor_own"] >= 0.65)
    out["checks"] = R["vars"][var]["checks"]
    return out


def do_screen(paths):
    rows = []
    for p in paths:
        R = json.load(open(p))
        for var in R["vars"]:
            rows.append(screen_cell(R, var))
    for r in rows:
        k = [f"{x}={r[x]:.2f}" for x in r if x.startswith("P") and isinstance(r[x], float)]
        bl = " ".join(f"{b}={v['median']:.1f}/{v['share_ge2']:.2f}" for b, v in r["blocks"].items())
        print(f"{r['model']:7s} {r['var']:6s} n={r['n']:3d} {' '.join(k)} medb3={r['median_b3_push']:.1f} blocks[{bl}] L*={r['Lstar']} TESTABLE={r['TESTABLE']} TESTABLE_L={r['TESTABLE_L']} RUN={r['RUN']}")
    return rows


# ------------------------------------------------------------------------------------------------ cells
def rho_arrays(R, var):
    """per unit: valid flags and rho vectors for M and yL (late, all, dose) and the N2 quantities."""
    us, P = unit_table(R, var)
    n = len(us)
    nl = R["n_lin"]
    late_idx = [int(x) for x in np.array_split(np.arange(nl), 3)[2]]
    h = P["N0:host"]
    E = lambda k: P[k] - h                                           # noqa: E731  [n, 2]
    ej = E("N0:b3")
    ef = E("N0:full")
    sing = np.stack([E(f"N0:s{i + 1}") for i in range(nl)], 1)          # [n, nl, 2]
    out = dict(n=n, effM=ej[:, 0], effY=ej[:, 1])
    out["valid_M"] = ej[:, 0] >= THRESH_PUSH
    out["valid_Y"] = out["valid_M"] & (ej[:, 1] > 0)
    out["blk"] = {}
    for bi, b in enumerate(("b1", "b2", "b3")):                           # Addendum 1: the same statistic in every third (b3 = the registered late block)
        idx = [int(x) for x in np.array_split(np.arange(nl), 3)[bi]]
        eb = E(f"N0:{b}")
        with np.errstate(divide="ignore", invalid="ignore"):
            rb = sing[:, idx, :].sum(1) / eb
        vm = eb[:, 0] >= THRESH_PUSH
        out["blk"][b] = dict(rho=rb, valid_M=vm, valid_Y=vm & (eb[:, 1] > 0), eff=eb[:, 0])
    with np.errstate(divide="ignore", invalid="ignore"):
        out["rho_late"] = sing[:, late_idx, :].sum(1) / ej                # [n, 2]
        out["rho_all"] = sing.sum(1) / ef
        dj = E("N0:b3_d")
        ds = np.stack([E(f"N0:s{i + 1}_d") for i in late_idx], 1)
        out["rho_dose"] = ds.sum(1) / dj
        out["endpoint"] = ej[:, 0] / (P["donor_own"][:, 0] - h[:, 0])
    if "N2:b3" in P:
        e2 = E("N2:b3")
        out["n2_left"] = e2[:, 0] / ej[:, 0]
        s2 = np.stack([E(f"N2:s{i + 1}") for i in late_idx], 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out["rho_late_n2"] = s2.sum(1) / e2
        out["valid_n2"] = out["valid_M"] & (e2[:, 0] > 0.25 * ej[:, 0])
    return us, out


def clusters_of(var, us):
    c = np.array([u["meta"]["clusters"] for u in us])
    return c


def boot_median(vals, valid, clus, var, rng, nb=NB):
    """cluster bootstrap of the median of vals[valid]; returns the array of nb medians (nan if no valid unit)."""
    n = len(vals)
    res = np.full(nb, np.nan)
    if var == "lang":
        ta, qa = np.unique(clus[:, 0]), np.unique(clus[:, 1])
        grid = {}
        for i in range(n):
            grid.setdefault((clus[i, 0], clus[i, 1]), []).append(i)
        for b in range(nb):
            tt = rng.choice(ta, len(ta)); qq = rng.choice(qa, len(qa))
            idx = [i for t in tt for q in qq for i in grid.get((t, q), [])]
            v = vals[idx][valid[idx]]
            if len(v):
                res[b] = np.median(v)
        return res
    key = clus[:, 0]
    ua = np.unique(key)
    byc = {u: np.where(key == u)[0] for u in ua}
    for b in range(nb):
        cc = rng.choice(ua, len(ua))
        idx = np.concatenate([byc[c] for c in cc])
        v = vals[idx][valid[idx]]
        if len(v):
            res[b] = np.median(v)
    return res


def classify(lo, hi):
    if lo is None or hi is None or np.isnan(lo) or np.isnan(hi):
        return "NA"
    if hi < LATE_SUPER:
        return "SUPERADDITIVE"
    if lo > ADD_HI:
        return "REDUNDANT"
    if lo >= ADD_LO and hi <= ADD_HI:
        return "ADDITIVE"
    return "MIXED"


def stat(vals, valid, clus, var, seed=SEED, nb=NB):
    v = vals[valid]
    if len(v) == 0:
        return dict(est=None, ci=[None, None], n_valid=0, cls="NA")
    bs = boot_median(vals, valid, clus, var, np.random.default_rng(seed), nb)
    lo, hi = (float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5)))
    return dict(est=float(np.median(v)), ci=[lo, hi], n_valid=int(len(v)), cls=classify(lo, hi) if len(v) >= 16 else "UNDERPOWERED")


def cell(R, var, lstar="b3"):
    us, A = rho_arrays(R, var)
    clus = clusters_of(var, us)
    out = dict(model=R["tag"], var=var, draw=R["draw"], n=A["n"], n_lin=R["n_lin"], has_mlp=R["has_mlp"], checks=R["vars"][var]["checks"], Lstar=lstar)
    out["share_valid_M"] = float(A["valid_M"].mean())
    for ro, ci_, vk in (("M", 0, "valid_M"), ("yL", 1, "valid_Y")):
        out[f"late_{ro}"] = stat(A["rho_late"][:, ci_], A[vk], clus, var)
        out[f"all_{ro}"] = stat(A["rho_all"][:, ci_], A[vk], clus, var)
        out[f"dose_{ro}"] = stat(A["rho_dose"][:, ci_], A[vk], clus, var)
        for b in ("b1", "b2", "b3"):
            B = A["blk"][b]
            out[f"blk_{b}_{ro}"] = stat(B["rho"][:, ci_], B[vk], clus, var)
        for tag_, vals, valid in (("late", A["rho_late"][:, ci_], A[vk]), ("Lstar", A["blk"][lstar]["rho"][:, ci_], A["blk"][lstar][vk])):
            flips = [stat(vals, valid, clus, var, seed=s_, nb=500)["cls"] for s_ in ROBUST]
            primary = out[f"late_{ro}"]["cls"] if tag_ == "late" else out[f"blk_{lstar}_{ro}"]["cls"]
            out[f"{tag_}_{ro}_seed_labels"] = {k: flips.count(k) for k in sorted(set(flips))}
            out[f"{tag_}_{ro}_seed_agree_share"] = float(np.mean([f == primary for f in flips]))
    out["share_valid_M_Lstar"] = float(A["blk"][lstar]["valid_M"].mean())
    out["endpoint_median"] = float(np.nanmedian(A["endpoint"][A["valid_M"]])) if A["valid_M"].any() else None
    out["eff_b3_median"] = float(np.median(A["effM"][A["valid_M"]])) if A["valid_M"].any() else None
    out["eff_Lstar_median"] = float(np.median(A["blk"][lstar]["eff"][A["blk"][lstar]["valid_M"]])) if A["blk"][lstar]["valid_M"].any() else None
    if "n2_left" in A:
        vm = A["valid_M"]
        out["n2_left_median"] = float(np.median(A["n2_left"][vm])) if vm.any() else None
        out["n2_retained_share"] = float(A["valid_n2"][vm].mean()) if vm.any() else None
        out["n2_rho_late_M"] = stat(A["rho_late_n2"][:, 0], A["valid_n2"], clus, var)
    return out


def do_cell(paths, outp=None, screen_json=None):
    lmap = {}
    if screen_json:
        lmap = {(r["model"], r["var"]): r["Lstar"] for r in json.load(open(screen_json))}
    cells = []
    for p in paths:
        R = json.load(open(p))
        for var in R["vars"]:
            c = cell(R, var, lmap.get((R["tag"], var), "b3"))
            cells.append(c)
            f = lambda s: "NA" if s["est"] is None else f"{s['est']:.2f} [{s['ci'][0]:.2f},{s['ci'][1]:.2f}] {s['cls']} nv={s['n_valid']}"   # noqa: E731
            L = c["Lstar"]
            print(f"{c['model']:7s} {c['var']:6s} {c['draw']:5s} n={c['n']:3d} validM={c['share_valid_M']:.2f} effb3={c['eff_b3_median']} | b3 M {f(c['late_M'])} | b3 yL {f(c['late_yL'])} | "
                  f"L*={L} M {f(c['blk_' + L + '_M'])} | all M {f(c['all_M'])} | dose M {f(c['dose_M'])} | seeds agree b3 M {c['late_M_seed_agree_share']:.2f} L* M {c['Lstar_M_seed_agree_share']:.2f}"
                  + (f" | N2 left {c['n2_left_median']:.2f} ret {c['n2_retained_share']:.2f} rho {f(c['n2_rho_late_M'])}" if "n2_left_median" in c and c["n2_left_median"] is not None else ""))
    if outp:
        Path(outp).write_text(json.dumps(cells, indent=1))
    return cells


# ------------------------------------------------------------------------------------------------ verdicts
def get(cells, model, var, draw, key):
    for c in cells:
        if c["model"] == model and c["var"] == var and c["draw"] == draw:
            return c[key]
    return None


def both(cells, model, var, key, pred):
    """True / False / None (None = a draw is missing or the cell is underpowered / NA)."""
    vals = []
    for dr in ("d1", "d2"):
        s = get(cells, model, var, dr, key)
        if s is None or s["cls"] in ("NA", "UNDERPOWERED") or s["est"] is None:
            return None
        vals.append(bool(pred(s)))
    return all(vals)


def arch_row(cells, screen, model, ro):
    """policy variable: registered late block b3 (key late_<ro>), TESTABLE (b3 power).  lookup variable: Addendum 1, the locus block L* of the pilot (key blk_<L*>_<ro>), TESTABLE_L;
    the b3 version of the lookup label is also stored (lookup_ok_b3) and is verdict-bearing only where it is the L* block."""
    key = f"late_{ro}"
    sc = lambda var: screen.get((model, var), {})                              # noqa: E731
    pol = next((v for v in POLICY_VARS if sc(v).get("TESTABLE") and both(cells, model, v, key, lambda s: True) is not None), None)
    look, lkey = None, None
    for v in LOOKUP_VARS:
        L = sc(v).get("Lstar", "b3")
        k = f"blk_{L}_{ro}"
        if sc(v).get("TESTABLE_L") and both(cells, model, v, k, lambda s: True) is not None:
            look, lkey = v, k
            break
    row = dict(model=model, policy_var=pol, lookup_var=look, lookup_block=(lkey or "")[4:6] if lkey else None)
    if pol:
        row["policy_super"] = both(cells, model, pol, key, lambda s: s["cls"] == "SUPERADDITIVE")
        row["policy_point_ge_075"] = both(cells, model, pol, key, lambda s: s["est"] >= 0.75)
        row["policy_point_in_additive_band"] = both(cells, model, pol, key, lambda s: 0.75 <= s["est"] <= 1.25)
    if look:
        row["lookup_ok"] = both(cells, model, look, lkey, lambda s: 0.75 <= s["est"] <= 1.25)
        row["lookup_ok_b3"] = both(cells, model, look, key, lambda s: 0.75 <= s["est"] <= 1.25)
    return row


def do_verdict(cells, screen):
    out = {}
    for ro in ("M", "yL"):
        rows = {m: arch_row(cells, screen, m, ro) for m in list(ARCH) + list(TWIN.values()) + ["mamba"]}
        testable = [m for m in ARCH if rows[m]["policy_var"] and rows[m]["lookup_var"]]
        general = [m for m in testable if rows[m].get("policy_super") and rows[m].get("lookup_ok")]
        additive = [m for m in ARCH if rows[m]["policy_var"] and rows[m].get("policy_point_ge_075")]
        v = dict(readout=ro, testable_architectures=testable, n_testable=len(testable), regime_general_archs=general, n_general=len(general))
        v["REGIME_GENERAL"] = len(general) >= 4
        v["REGIME_GENERAL_status"] = "met" if len(general) >= 4 else ("UNDETERMINED_FEWER_THAN_4_TESTABLE" if len(testable) < 4 else "not met")
        mb = rows["mamba"]
        v["mamba"] = mb
        v["GATE_DEPENDENT"] = bool(v["REGIME_GENERAL"] and mb.get("policy_point_in_additive_band"))
        tun = []
        for b, t in TWIN.items():
            rb, rt = rows[b], rows[t]
            if rb["policy_var"] and rt["policy_var"] == rb["policy_var"] and rb.get("policy_point_ge_075") and rt.get("policy_super"):
                tun.append((b, t))
        v["TUNING_DEPENDENT"] = bool(tun)
        v["TUNING_pairs"] = tun
        v["NOT_GENERAL"] = len(additive) >= 3
        v["additive_policy_archs"] = additive
        v["rows"] = rows
        out[ro] = v
    comb = {}
    for k in ("REGIME_GENERAL", "GATE_DEPENDENT", "TUNING_DEPENDENT", "NOT_GENERAL"):
        a_, b_ = out["M"][k], out["yL"][k]
        comb[k] = "yes (both readouts)" if (a_ and b_) else ("no (both readouts)" if (not a_ and not b_) else f"READOUT_DEPENDENT (M={a_}, yL={b_})")
    out["combined"] = comb
    return out


def main():
    cmd = sys.argv[1]
    if cmd == "screen":
        rows = do_screen(sys.argv[2:])
        Path("results/late_block_swap/screen_summary.json").write_text(json.dumps(rows, indent=1))
    elif cmd == "cell":
        outp = sys.argv[2]
        scr = sys.argv[3]
        do_cell(sys.argv[4:], outp, scr)
    elif cmd == "verdict":
        cells = json.load(open(sys.argv[2]))
        scr = {(r["model"], r["var"]): r for r in json.load(open(sys.argv[3]))}
        v = do_verdict(cells, scr)
        print("COMBINED", v["combined"])
        for ro, x in v.items():
            if ro == "combined":
                continue
            print(ro, {k: x[k] for k in x if k not in ("rows", "mamba")})
            for m, r in x["rows"].items():
                print("   ", r)
        Path(sys.argv[4]).write_text(json.dumps(v, indent=1, default=str))


if __name__ == "__main__":
    main()
