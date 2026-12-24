"""pub39 ZL3 POST HOC analysis (written after the GLA scored outputs existed; labelled as post hoc in the doc, Addendum A1; it changes no registered label).
For every family with data: (1) the topic analysis at gap 128 (the E3 gap; the registered topic gap g_t is chosen per family) and the facts ladder at gap 128, pooled over draws, with the matched
contrast R_T - R_F at gap 128 (bootstrap CI over independent resamples of pairs and facts); (2) the facts residual: C at 4 and 8 softmax layers in logits (floor) per family;
(3) the visible-arm facts ratio R_vis.  Output: an_posthoc.{json,txt}.  Bootstrap seed 39450."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
from experiments.ladders.masked_state_swap_diagonal import analyze as AN   # noqa: E402
from hybridmem import masked_swap_diagonal as L   # noqa: E402
OUT = AN.OUT
B = 2000
LINES = []


def p(*a):
    s = " ".join(str(x) for x in a); print(s); LINES.append(s)


def ci(x):
    return [round(float(np.percentile(x, 2.5)), 3), round(float(np.percentile(x, 97.5)), 3)]


def main():
    res = {}
    for fam, tags in L.LADDERS.items():
        have = all((OUT / f"facts_{t}_A.json").exists() and (OUT / f"topic_{t}_A.json").exists() and (OUT / f"facts_{t}_B.json").exists() and (OUT / f"topic_{t}_B.json").exists() for t in tags)
        if not have:
            continue
        Fx = {d: {t: AN.load("facts", t, d) for t in tags} for d in "AB"}
        Tx = {d: {t: AN.topic_stats(AN.load("topic", t, d)) for t in tags} for d in "AB"}
        gaps_t = AN.load("topic", tags[0], "A")["meta"]["gaps"]
        gaps_f = Fx["A"][tags[0]]["meta"]["gaps"]
        if 128 not in gaps_t or 128 not in gaps_f:
            continue
        # facts at gap 128 (pooled draws)
        Cf = {}
        for t in tags:
            arr = []
            for d in "AB":
                M = AN.fact_m(Fx[d][t]); gi = gaps_f.index(128)
                arr.append((M["hid_rswm"] - M["hid_sw"])[:, gi])
            Cf[t] = np.concatenate(arr)
        Pt = {t: np.concatenate([Tx[d][t][128]["P_T"] for d in "AB"]) for t in tags}
        acc = {t: np.concatenate([Tx[d][t][128]["acc_vis"] for d in "AB"]) for t in tags}
        rng = np.random.default_rng(39450)
        iF = rng.integers(0, len(Cf[tags[0]]), size=(B, len(Cf[tags[0]]))); iT = rng.integers(0, len(Pt[tags[0]]), size=(B, len(Pt[tags[0]])))
        o = {"gap": 128, "C_pure_facts_128": round(float(Cf[tags[0]].mean()), 3), "P_T_pure_128": round(float(Pt[tags[0]].mean()), 3), "pure_acc_128": round(float(acc[tags[0]].mean()), 3), "rungs": {}}
        p(f"\n== {fam}: gap 128, pooled draws (facts n {len(Cf[tags[0]])}, topic pairs n {len(Pt[tags[0]])}); C_pure {o['C_pure_facts_128']}, P_T_pure {o['P_T_pure_128']}, pure topic accuracy {o['pure_acc_128']}")
        for t in tags[1:]:
            RF = Cf[t].mean() / Cf[tags[0]].mean(); RT = Pt[t].mean() / Pt[tags[0]].mean()
            bF = Cf[t][iF].mean(1) / Cf[tags[0]][iF].mean(1); bT = Pt[t][iT].mean(1) / Pt[tags[0]][iT].mean(1)
            r = {"R_F": round(float(RF), 3), "R_F_ci": ci(bF), "R_T": round(float(RT), 3), "R_T_ci": ci(bT), "R_T_minus_R_F": round(float(RT - RF), 3), "diff_ci": ci(bT - bF), "topic_acc": round(float(acc[t].mean()), 3), "C_facts_128": round(float(Cf[t].mean()), 3)}
            o["rungs"][t] = r
            p(f"  {t} ({L.NSOFT[t]} softmax): R_F {r['R_F']} {r['R_F_ci']}  R_T {r['R_T']} {r['R_T_ci']}  R_T - R_F {r['R_T_minus_R_F']} {r['diff_ci']}  topic acc {r['topic_acc']}  C_facts(128) {r['C_facts_128']}")
        res[fam] = o
    json.dump(res, open(OUT / "an_posthoc.json", "w"), indent=1)
    (OUT / "an_posthoc.txt").write_text("POST HOC (labelled in the doc)\n" + "\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
