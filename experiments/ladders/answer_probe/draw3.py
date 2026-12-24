"""ZP4 extra GDN-ladder draw C (Stage 1 of the freeze plan, wave 44).  A thin wrapper around the registered ZP4 scripts: it does not edit them.  It adds a fresh draw `C` (16 subjects x 8
written answers x 2 filler seeds = 256 items) to the data module's tables at run time and runs the unchanged extraction and the unchanged per-ladder analysis on the GDN ladder only.
Registration: [record ZP4, not released] Addendum A5.  Modes:
  design   (login node, tokenizers only)  -> results/answer_probe_draw3/design_ext.json (A, B, P asserted equal to the registered design.json; C new, disjoint in subjects and answer countries)
  extract  (GPU job)                      -> acts/<tag>_C.{npz,json} for the five GDN-ladder models
  score    (CPU job)                      -> an_zp4c.{json,txt}: draw C analysed with the registered pipeline (full), draws A and B read from the registered an_scored.json
Seeds: selection seed 43400 (the registered seed; C is appended after P so that A, B, P are unchanged), fold seed 43401, bootstrap seed 43499 (all as registered)."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
from experiments.ladders.answer_probe import design as D

D.NS["C"], D.NC["C"], D.NF["C"], D.DRAW_IDX["C"] = 16, 8, 2, 3
GDN = ["g13", "h241", "h121", "h61", "h31"]


def select_ext(known_paths, tok, draws=("A", "B", "P", "C"), seed=D.SEED):
    """as experiments.ladders.answer_probe.design.select (copied, with the draw list as a parameter): same permutations in the same order, so A, B, P are identical to the registered design."""
    from hybridmem import softmax_ladder as J
    from hybridmem import research_models as Z
    F = [f for f in J.pool_facts() if f[0] == "cap"]
    kn = None
    for p in known_paths:
        s = {tuple(x)[1] for x in json.load(open(p))["all_known"] if tuple(x)[0] == "cap"}
        kn = s if kn is None else kn & s
    known = [f for f in F if f[1] in kn]
    rng = np.random.default_rng(seed)
    ids = lambda w: Z.first_id(tok, w)  # noqa: E731
    used_subj, used_ctry, out = set(), set(), {}
    for draw in draws:
        cand_s = [known[i] for i in rng.permutation(len(known)) if known[i][1] not in used_subj and known[i][1] not in used_ctry]
        cand_a = [F[i] for i in rng.permutation(len(F))]
        taken, subj = set(), []
        for f in cand_s:
            if len(subj) == D.NS[draw]:
                break
            t = ids(f[2])
            if t in taken:
                continue
            taken.add(t)
            subj.append(f)
        assert len(subj) == D.NS[draw], (draw, len(subj))
        sset = {f[1] for f in subj}
        ans = []
        for f in cand_a:
            if len(ans) == D.NC[draw]:
                break
            if f[1] in sset or f[1] in used_subj or f[1] in used_ctry:
                continue
            a = ids(f[2])
            if a in taken:
                continue
            taken.add(a)
            ans.append(f)
        assert len(ans) == D.NC[draw], (draw, len(ans))
        used_subj |= sset
        used_ctry |= {f[1] for f in ans}
        out[draw] = dict(subjects=[[f[1], f[2]] for f in subj], answers=[f[2] for f in ans], answer_countries=[f[1] for f in ans])
    return out


def do_design(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(D.TOK_MODELS[0])
    reg = json.load(open(a.registered))
    des = select_ext(a.known, tok)
    for d in "ABP":
        assert des[d] == reg[d], f"draw {d} differs from the registered design"
    Cd = des["C"]
    used = {x[0] for d in "ABP" for x in reg[d]["subjects"]} | {c for d in "ABP" for c in reg[d]["answer_countries"]}
    assert not ({x[0] for x in Cd["subjects"]} & used) and not (set(Cd["answer_countries"]) & used), "draw C overlaps A / B / P"
    assert not ({x[0] for x in Cd["subjects"]} & set(Cd["answer_countries"]))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(des, open(out / "design_ext.json", "w"), indent=1)
    print("draw C subjects", [x[0] for x in Cd["subjects"]], "answers", Cd["answers"], "ok: A, B, P identical to the registered design, C disjoint")


def do_extract(a):
    from experiments.ladders.answer_probe import extract_activations as E
    design = json.load(open(a.design))
    out = Path(a.acts)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda s: print(f"[zp4c {time.time()-t0:.0f}s] {s}", flush=True)  # noqa: E731
    for tag in a.tag.split(","):
        E.run_model(tag, ["C"], design, out, 0, log)
    log("done")


def do_score(a):
    from experiments.ladders.answer_probe import analyze as AN
    reg = json.load(open(Path(a.registered_an)))
    lam = reg["lam_rel"]
    resC = AN.analyse_ladder(a.acts, "gdn", ["C"], lam)
    gd = reg["gdn"]["draws"]
    res = {"A": gd["A"], "B": gd["B"], "C": resC["C"]}
    V3 = AN.ladder_verdict(res)
    labs = V3["by_draw"]
    cnt = {k: list(labs.values()).count(k) for k in set(labs.values())}
    maj = [k for k, v in cnt.items() if v >= 2]
    pts = {d: res[d]["rungs"]["h31"]["rho_ans_hid_raw"]["point"] for d in res}
    pooled = float(np.mean(list(pts.values())))
    pl = lambda p: "ANSWER_IN_READ" if p >= 0.8 else ("ANSWER_LOST" if p <= 0.4 else "PARTIAL")  # noqa: E731
    out = dict(lam_rel=lam, draw_labels=labs, rho8_by_draw=pts, registered_rule_all_three_agree=V3["verdict"], majority_label=(maj[0] if maj else "NO_MAJORITY"),
               pooled_mean_rho8=pooled, pooled_point_class=pl(pooled), draw_C=resC["C"])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(out, open(Path(a.out) / "an_zp4c.json", "w"), indent=1, default=float)
    L = [AN.fmt({"C": resC["C"]}, "gdn"), "", f"DRAW LABELS {labs}", f"rho_ANS(8) by draw {pts}", f"registered rule (all draws agree else DRAW-DEPENDENT): {V3['verdict']}",
         f"addendum rule (majority of three): {out['majority_label']}", f"pooled mean rho_ANS(8) over A, B, C = {pooled:.3f} ({out['pooled_point_class']}, point class only)"]
    (Path(a.out) / "an_zp4c.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L[-8:]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["design", "extract", "score"])
    ap.add_argument("--registered", default="results/answer_probe/design.json")
    ap.add_argument("--registered-an", default="results/answer_probe/an_scored.json")
    ap.add_argument("--known", nargs="*", default=["results/masked_state_swap_pilot/known_all.json", "results/masked_state_swap_deltarule/known_dn.json"])
    ap.add_argument("--out", default="results/answer_probe_draw3")
    ap.add_argument("--design", default="results/answer_probe_draw3/design_ext.json")
    ap.add_argument("--acts", default="results/answer_probe/acts")
    ap.add_argument("--tag", default=",".join(GDN))
    a = ap.parse_args()
    {"design": do_design, "extract": do_extract, "score": do_score}[a.mode](a)
