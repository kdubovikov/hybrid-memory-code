"""pub46 RV1 extra (CPU only, no model is run): raw masked-swap margins for the five m-a-p 1.3B ladders, realised fact counts, per-cell intervals for the
first-token routing shares (ZO1, paper Table 3) and the full ZP2 numeric matrix (paper Table 5).  Every number is read from, or bootstrapped over, saved per-item outputs.
Sources (cluster run folders):  ZK4 results/masked_state_swap_deltarule/facts_<tag>_<draw>  (GDN, DeltaNet),  ZL3 results/masked_state_swap_diagonal/facts_<tag>_<draw>  (GLA, HGRN2, RetNet),
ZJ3 results/masked_state_swap_pilot/facts_<tag>_<draw> (GDN, first measurement), known_*.json,  ZO1 results/first_token_routing/<model>_<draw>.json (+ experiments.open_weight.first_token_routing.analyze.cell_stats),
ZP2 results/intermediate_properties/an_scored.json.
Margins: m = logit(counterfactual first token) - logit(true first token).  h = m(hid_id) (masked host), d = m(hid_sw) (donor state), r = m(hid_rswm) (random state rescaled to the
swap's read-position state change), C = r - d, R = C / C(pure); visible: C_vis = m(vis_rswm) - m(vis_sw), R_vis = C_vis / C_vis(pure).  Per fact, averaged over the primary gaps
128 / 512 / 1,024; bootstrap 2,000 resamples of facts with each thread's registered seed (ZJ3 37399, ZK4 38499, ZL3 39399), same indices for every model of a ladder.
Output: <out>/rawtab.json and the markdown file given by --md."""
import argparse, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
H = Path(".")
SERIES = [  # name, thread, dir, tags (n = 0, 1, 2, 4, 8), seed, known file
    ("GDN", "ZK4", H / "results/masked_state_swap_deltarule", ["g13", "h241", "h121", "h61", "h31"], 38499, H / "results/masked_state_swap_pilot/known_all.json"),
    ("DeltaNet", "ZK4", H / "results/masked_state_swap_deltarule", ["d13", "d241", "d121", "d61", "d31"], 38499, H / "results/masked_state_swap_deltarule/known_dn.json"),
    ("GLA", "ZL3", H / "results/masked_state_swap_diagonal", ["gla0", "gla1", "gla2", "gla4", "gla8"], 39399, H / "results/masked_state_swap_diagonal/known_gla.json"),
    ("HGRN2", "ZL3", H / "results/masked_state_swap_diagonal", ["hgrn0", "hgrn1", "hgrn2", "hgrn4", "hgrn8"], 39399, H / "results/masked_state_swap_diagonal/known_hgrn.json"),
    ("RetNet", "ZL3", H / "results/masked_state_swap_diagonal", ["ret0", "ret1", "ret2", "ret4", "ret8"], 39399, H / "results/masked_state_swap_diagonal/known_ret.json"),
    ("GDN (first measurement)", "ZJ3", H / "results/masked_state_swap_pilot", ["g13", "h241", "h121", "h61", "h31"], 37399, H / "results/masked_state_swap_pilot/known_all.json"),
]
NS = [0, 1, 2, 4, 8]
PGAPS = [128, 512, 1024]
L = []


def p(s=""):
    print(s, flush=True); L.append(s)


def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def f2(v, c=None, d=2):
    s = f"{v:.{d}f}"
    return s if c is None else f"{s} [{c[0]:.{d}f}, {c[1]:.{d}f}]"


def margins(folder, tag, draw):
    jf = folder / f"facts_{tag}_{draw}.json"
    if not jf.exists():
        return None
    meta = json.load(open(jf)); z = np.load(folder / f"facts_{tag}_{draw}.npz")
    LG = z["LG"]; cn = meta["conds"]; gaps = meta["gaps"]
    m = {c: LG[:, :, k, 0] - LG[:, :, k, 1] for k, c in enumerate(cn)}
    gi = [gaps.index(g) for g in PGAPS]
    return dict(m=m, gaps=gaps, gi=gi, items=meta["items"], n=len(meta["items"]))


def part1():
    out = {}
    p("## 1. Raw margins of the masked state swap (five m-a-p 1.3B ladders, plus ZJ3's first GDN measurement)")
    p("")
    p("Units: logits. h = masked host margin m(hid_id); d = donor-state margin m(hid_sw); r = rescaled random-state control m(hid_rswm); C = r - d; R = C / C(pure) with the fact masked; "
      "R_vis the same with nothing masked; share h > 0 = share of facts whose masked host margin (mean over the primary gaps) is positive. Pooled = mean over gaps 128 / 512 / 1,024 per fact; "
      "95 % bootstrap intervals over facts (2,000 resamples, the thread's registered seed, same resampled facts in every model of a ladder so R is paired).")
    p("")
    hdr = "| series | draw | n | facts | h | d | r | C = r - d | R (masked) | R_vis | share h > 0 |"
    for nm, th, folder, tags, seed, kf in SERIES:
        for draw in ("A", "B"):
            M = {t: margins(folder, t, draw) for t in tags}
            if any(v is None for v in M.values()):
                p(f"{nm} ({th}) draw {draw}: per-item files not all present ({[t for t, v in M.items() if v is None]}); not reported.")
                continue
            n = M[tags[0]]["n"]
            assert all(M[t]["n"] == n for t in tags)
            idx = np.random.default_rng(seed).integers(0, n, size=(2000, n))
            def q(t, c, gsel=None):
                x = M[t]; g = x["gi"] if gsel is None else gsel
                return x["m"][c][:, g].mean(1)
            rows = {}
            base = {}
            for gl, gsel in [("pooled", None)] + [(str(g), "g") for g in PGAPS]:
                for t in tags:
                    gs = None if gsel is None else [M[t]["gaps"].index(int(gl))]
                    h, d, r = q(t, "hid_id", gs), q(t, "hid_sw", gs), q(t, "hid_rswm", gs)
                    Cv = q(t, "vis_rswm", gs) - q(t, "vis_sw", gs)
                    rows[(gl, t)] = dict(h=h, d=d, r=r, C=r - d, Cv=Cv)
                base[gl] = rows[(gl, tags[0])]
            key = f"{nm}|{draw}"
            out[key] = {}
            p(f"**{nm} ({th}), draw {draw}**")
            p("")
            p(hdr); p("|" + "---|" * 11)
            for gl in ["pooled"] + [str(g) for g in PGAPS]:
                for t, nsoft in zip(tags, NS):
                    x = rows[(gl, t)]; b = base[gl]
                    R = x["C"].mean() / b["C"].mean(); Rb = x["C"][idx].mean(1) / b["C"][idx].mean(1)
                    Rv = x["Cv"].mean() / b["Cv"].mean(); Rvb = x["Cv"][idx].mean(1) / b["Cv"][idx].mean(1)
                    rec = dict(h=float(x["h"].mean()), h_ci=ci(x["h"][idx].mean(1)), d=float(x["d"].mean()), d_ci=ci(x["d"][idx].mean(1)), r=float(x["r"].mean()), r_ci=ci(x["r"][idx].mean(1)),
                               C=float(x["C"].mean()), C_ci=ci(x["C"][idx].mean(1)), R=float(R), R_ci=ci(Rb), R_vis=float(Rv), R_vis_ci=ci(Rvb), share_h_pos=float((x["h"] > 0).mean()), n_facts=n)
                    out[key][f"{gl}|{nsoft}"] = rec
                    p(f"| {nm} | {draw} ({'pooled' if gl == 'pooled' else 'gap ' + gl}) | {nsoft} | {n} | {f2(rec['h'], rec['h_ci'])} | {f2(rec['d'], rec['d_ci'])} | {f2(rec['r'], rec['r_ci'])} | "
                      f"{f2(rec['C'], rec['C_ci'])} | {'1' if nsoft == 0 else f2(rec['R'], rec['R_ci'], 3)} | {'1' if nsoft == 0 else f2(rec['R_vis'], rec['R_vis_ci'], 3)} | {rec['share_h_pos']:.2f} |")
            p("")
    return out


def part2():
    out = {}
    p("## 2. Realised number of facts per series and draw")
    p("")
    p("| series | thread | draw | capital facts | main-language facts | total scored | known by every model of the ladder (pool of 167) |")
    p("|---|---|---|---|---|---|---|")
    for nm, th, folder, tags, seed, kf in SERIES:
        kn = json.load(open(kf)) if kf.exists() else None
        nk = len(kn["all_known"]) if kn else None
        for draw in ("A", "B"):
            x = margins(folder, tags[0], draw)
            if x is None:
                p(f"| {nm} | {th} | {draw} | not saved | not saved | - | {nk} |"); continue
            rels = [it.get("rel") for it in x["items"]]
            for t in tags[1:]:
                y = margins(folder, t, draw)
                assert y is None or [it["subject"] for it in y["items"]] == [it["subject"] for it in x["items"]], (nm, t, draw)
            out[f"{nm}|{draw}"] = dict(cap=rels.count("cap"), lang=rels.count("lang"), total=len(rels), known_all=nk)
            p(f"| {nm} | {th} | {draw} | {rels.count('cap')} | {rels.count('lang')} | {len(rels)} | {nk} |")
    p("")
    return out


def part3():
    from experiments.open_weight.first_token_routing import analyze as O
    out = {"zo1": {}, "zp2": {}}
    zo1 = H / "results/first_token_routing"
    p("## 3a. First-token routing shares (paper Table 3; ZO1) with per-cell 95 % intervals")
    p("")
    p("Recomputed on CPU from the saved per-unit records with ZO1's own `cell_stats` and bootstrap (units = source x query, 2,000 resamples, seed 42198 for draw 1 and 42199 for draw 2, "
      "as registered); points must equal the saved `an_scored.json` cells (asserted to 1e-9). c_S = joint S+C share, c_kv = attention share, rand = norm-matched random control (c_randn).")
    p("")
    p("| checkpoint | content | draw | E (nats) | c_S [CI] | c_kv [CI] | rand [CI] |")
    p("|---|---|---|---|---|---|---|")
    saved = json.load(open(zo1 / "an_scored.json"))["cells"]
    names = {"olmo_base": "Olmo-Hybrid-7B", "olmo_sft": "Olmo-Hybrid-SFT", "q4_base": "Qwen3.5-4B-Base", "q4_chat": "Qwen3.5-4B", "q9_chat": "Qwen3.5-9B"}
    for tag in names:
        data = O.load(zo1, tag)
        for di, dr in enumerate(("d1", "d2")):
            for typ, cnm in (("fact_L", "fact (copy)"), ("format_L", "format (copy)"), ("name_S", "name (copy)"), ("lang_S", "language")):
                c = data[dr][typ]
                si, qi = O.boot_idx(c["n_src"], c["n_q"], O.SEED_MAIN + di)
                dl = sorted({u["D"] for u in c["units"]}); Dn = 32 if 32 in dl else dl[-1]
                pt, bt = O.cell_stats(c["units"], Dn, c["n_src"], c["n_q"], si, qi)
                sv = saved[f"{tag}.{dr}"][typ]
                assert abs(pt["c_sub"] - sv["c_sub"]) < 1e-9 and abs(pt["c_kv"] - sv["c_kv"]) < 1e-9 and abs(pt["c_randn"] - sv["c_randn"]) < 1e-9, (tag, dr, typ)
                rec = dict(E=pt["E"], E_ci=list(O.ci(bt["E"])), c_S=pt["c_sub"], c_S_ci=list(O.ci(bt["c_sub"])), c_kv=pt["c_kv"], c_kv_ci=list(O.ci(bt["c_kv"])),
                           rand=pt["c_randn"], rand_ci=list(O.ci(bt["c_randn"])))
                out["zo1"][f"{tag}|{typ}|{dr}"] = rec
                p(f"| {names[tag]} | {cnm} | {dr} | {f2(rec['E'], rec['E_ci'], 1)} | {f2(rec['c_S'], rec['c_S_ci'])} | {f2(rec['c_kv'], rec['c_kv_ci'])} | {f2(rec['rand'], rec['rand_ci'])} |")
    p("")
    p("## 3b. Full numeric matrix for paper Table 5 (ZP2; joint S+C patches), every saved cell")
    p("")
    p("Read from `results/intermediate_properties/an_scored.json` (cells with their saved 95 % intervals: 2,000 resamples, seed 43298, units = source x query). Arms: lang = one French or German sentence; "
      "scr = English in Cyrillic letters (scr8 = fall-back, every line); rus = one Russian sentence; sa3k = \"which language is sentence C?\"; sa3a = \"is any sentence not in English?\"; "
      "sa3c = control query; case = letter case of one sentence (case8 = fall-back); cnt = list length as a digit; topic; reg = register. label = the cell's registered label.")
    p("")
    p("| checkpoint | arm | draw | E [CI] | E_alt [CI] | c_S+C [CI] | c_kv [CI] | rand (c_randn) [CI] | acc | label |")
    p("|---|---|---|---|---|---|---|---|---|---|")
    z = json.load(open(H / "results/intermediate_properties/an_scored.json"))["cells"]
    order = ["lang", "scr", "scr8", "rus", "sa3k", "sa3a", "sa3c", "case", "case8", "cnt", "topic", "reg"]
    keys = sorted(z, key=lambda k: (list(names).index(k.split("|")[0]) if k.split("|")[0] in names else 9, order.index(k.split("|")[1]) if k.split("|")[1] in order else 99, k.split("|")[2]))
    for k in keys:
        c = z[k]; m, arm, dr = k.split("|")
        g = lambda a: (f2(c[a], c.get("ci_" + a)) if c.get(a) is not None else "-")  # noqa: E731
        out["zp2"][k] = {a: c.get(a) for a in ("E", "E_alt", "c_S", "c_kv", "c_randn", "acc", "label", "ci_E", "ci_E_alt", "ci_c_S", "ci_c_kv", "ci_c_randn")}
        p(f"| {names.get(m, m)} | {arm} | {dr} | {g('E')} | {g('E_alt')} | {g('c_S')} | {g('c_kv')} | {g('c_randn')} | {c.get('acc', float('nan')):.2f} | {c.get('label', '-')} |")
    p("")
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/amplitude_and_conv_checks"); ap.add_argument("--md", default="results/amplitude_and_conv_checks/T11_raw_margins.md"); a = ap.parse_args()
    res = dict(part1=part1(), part2=part2(), part3=part3())
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(res, open(Path(a.out) / "rawtab.json", "w"), indent=1)
    open(a.md, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
