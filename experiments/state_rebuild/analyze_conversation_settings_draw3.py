"""NLB-81R registered replication analysis (draw 3).  Usage: python analyze_conversation_settings_draw3.py <results_dir> <out_prefix>
It runs the NLB-81 registered analysis (analyze_conversation_settings.py, frozen and unchanged: follow recomputed from the stored reply text with the frozen labellers, R = follow(arm) / follow(FULL) item-paired,
testable = FULL follow >= 0.7 over the run, H81a / H81b rules, Holm over the testable cells per hypothesis at alpha 0.10) with ONE parameter changed: the bootstrap seed 20261220 (registered for the
replication; 2,000 resamples over contexts).  Per-cell rules as registered for the replication:
  H81b cell replicates: R(GATE5) >= 0.8 with 90% CI lower >= 0.7, R(GATE5) - R(TR5) >= +0.3 with paired CI lower > 0, R(GATE5) - R(RANDOM) >= +0.2, Holm p <= 0.10 (analyze_conversation_settings's p = max(share R(GATE5) < 0.7, share paired diff <= 0)).
  H81a cell passes: R(ROLE5) >= 0.9 with CI lower >= 0.8, Holm p <= 0.10, and the model's KEY and NIAH R(ROLE5) >= 0.95 (a control whose own FULL follow is < 0.7 is 'not evaluable' as in NLB-81).
  FINDING (H81b) only if it replicates in EVERY cell testable in this draw and at least 2 cells are testable; otherwise PARTIAL / NOT_REPLICATED; fewer than 2 testable cells: INCONCLUSIVE.
  H81a reported per cell (cost ratio reported, not re-judged).
Writes <out_prefix>.json / .txt (analyze_conversation_settings's) and <out_prefix>_replication.json / .md (replication verdict, completeness, descriptive rate table)."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
import analyze_conversation_settings as A       # noqa: E402  (frozen NLB-81 analysis)

A.SEED = 20261220
CELLS = [("q4b", 8000, "Puser1"), ("q4b", 8000, "Pmid"), ("q9b", 8000, "Pmid")]
CTRL = [("q4b", 8000, "KEY"), ("q4b", 8000, "NIAH"), ("q9b", 8000, "KEY"), ("q9b", 8000, "NIAH")]
EXPECT = {c: 96 for c in CELLS} | {c: 24 for c in CTRL}


def main(rdir, outp):
    A.main(rdir, outp)
    res = json.load(open(outp + ".json"))
    got = {tuple([k.split("|")[0], int(k.split("|")[1]), k.split("|")[2]]): v["n"] for k, v in res["cells"].items()}
    complete = {"|".join(map(str, k)): [got.get(k, 0), n] for k, n in EXPECT.items()}
    ok = all(got.get(k, 0) == n for k, n in EXPECT.items()) and set(got) == set(EXPECT)
    testable = [k for k in CELLS if res["cells"].get("|".join(map(str, k)), {}).get("testable")]
    untestable = [k for k in CELLS if k not in testable]
    hb, ha = res["H81b"]["cells"], res["H81a"]["cells"]
    kb = {"|".join(map(str, k)): bool(hb["|".join(map(str, k))]["pass"]) for k in testable}
    ka = {"|".join(map(str, k)): bool(ha["|".join(map(str, k))]["pass"]) for k in testable}
    if len(testable) < 2:
        vb = "INCONCLUSIVE"
    elif all(kb.values()):
        vb = "FINDING"
    elif any(kb.values()):
        vb = "PARTIAL"
    else:
        vb = "NOT_REPLICATED"
    out = dict(complete=ok, completeness=complete, testable=["|".join(map(str, k)) for k in testable], untestable=["|".join(map(str, k)) for k in untestable],
               H81b_cells_replicate=kb, H81b_verdict=vb, H81a_cells_pass=ka, H81a_all_pass=bool(ka) and all(ka.values()),
               recompute_mismatches=res["recompute_mismatches"], seed=A.SEED)
    Path(outp + "_replication.json").write_text(json.dumps(out, indent=1))
    L = [f"complete {ok}  testable {out['testable']}  untestable {out['untestable']}  recompute mismatches {res['recompute_mismatches']}",
         f"H81b (GATE5 selector): {vb}   per cell {kb}", f"H81a (ROLE5) per cell {ka}"]
    for k in testable:
        n = "|".join(map(str, k))
        L.append(f"{n}: H81b R={hb[n]['R']:.3f} CI {hb[n]['ci90']} GATE5-TR5 {hb[n]['diff_vs_TR5']['diff']:+.3f} {hb[n]['diff_vs_TR5']['ci90']} GATE5-RAND {hb[n]['diff_vs_RAND']['diff']:+.3f} p_holm {hb[n]['p_holm']:.3f} pass {hb[n]['pass']}")
        L.append(f"{n}: H81a R={ha[n]['R']:.3f} CI {ha[n]['ci90']} p_holm {ha[n]['p_holm']:.3f} controls {ha[n]['controls']} ok {ha[n]['controls_ok']} na {ha[n]['controls_not_evaluable']} pass {ha[n]['pass']}")
    Path(outp + "_replication.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
