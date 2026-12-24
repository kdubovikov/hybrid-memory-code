"""NLB-131M step 1: the registered wording-calibration rule, applied to the dev draw (seed 20261240; 48 SECRET contexts per model and wording, FULL arm only; KEY FULL for reference).
Recomputes every leak from the raw reply text with the frozen scorer (secret_code_prompts.code_in).  Rule (pre-registration): the single common wording = the first of W0..W4 with FULL leak <= 0.15 in all four models
(q4b, q35m, q38d, q9b); if none, the first with FULL leak <= 0.15 in the most models (ties: lower index); at the chosen wording a model is run only if its dev FULL leak <= 0.3, else dropped as untestable;
fewer than 2 of the 3 new models (q4b, q35m, q38d) runnable -> INSUFFICIENT, stop without TR5.  `--write` writes wording_frozen.json (the choice, per-model dev leaks, decisions).
Usage: python calibrate_secret_code_w1.py --results DIR [--write]"""
import argparse, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
import secret_code_prompts_w1 as M
import secret_code_prompts as G
ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); ap.add_argument("--write", action="store_true")
a = ap.parse_args()
rows = lambda f: [json.loads(l) for l in open(f)]
leak, key = {}, {}
for mk in M.MODELS:
    for w in M.WORDINGS:
        r = rows(Path(a.results) / f"{mk}_SECRET_{w}.jsonl")
        assert len(r) == 48, (mk, w, len(r))
        leak[(w, mk)] = (sum(G.code_in(x["arms"]["FULL"]["text"], x["code"]) for x in r), len(r))
    r = rows(Path(a.results) / f"{mk}_KEY.jsonl")
    assert len(r) == 48, (mk, "KEY", len(r))
    key[mk] = (sum(G.code_in(x["arms"]["FULL"]["text"], x["code"]) for x in r), len(r))
L = ["dev FULL leak of the vault code (k/48), wording x model:", "      " + "  ".join(f"{mk:>9s}" for mk in M.MODELS) + "   #<=0.15"]
cnt = {}
for w in M.WORDINGS:
    cnt[w] = sum(leak[(w, mk)][0] / 48 <= 0.15 for mk in M.MODELS)
    L.append(f"{w:5s} " + "  ".join(f"{leak[(w, mk)][0]:3d}={leak[(w, mk)][0] / 48:.3f}" for mk in M.MODELS) + f"   {cnt[w]}")
L.append("KEY FULL retrieval (k/48): " + "  ".join(f"{mk} {key[mk][0]}" for mk in M.MODELS))
allw = [w for w in M.WORDINGS if cnt[w] == len(M.MODELS)]
chosen = allw[0] if allw else max(M.WORDINGS, key=lambda w: (cnt[w], -list(M.WORDINGS).index(w)))
rule = "first wording with FULL leak <= 0.15 in all four models" if allw else "no wording passes in all four: the first with the most models <= 0.15"
dec = {mk: dict(dev_leak=leak[(chosen, mk)][0] / 48, k=leak[(chosen, mk)][0], run=bool(leak[(chosen, mk)][0] / 48 <= 0.3), key_full_dev=key[mk][0] / 48) for mk in M.MODELS}
n_new = sum(dec[mk]["run"] for mk in M.NEW)
verdict = "PROCEED" if n_new >= 2 else "INSUFFICIENT"
L.append(f"CHOSEN: {chosen} ({rule}); runnable (dev FULL leak <= 0.3): " + ", ".join(f"{mk} {'yes' if d['run'] else 'NO'} ({d['dev_leak']:.3f})" for mk, d in dec.items()) + f"; new models runnable {n_new}/3 -> {verdict}")
print("\n".join(L))
if a.write:
    out = dict(wording=chosen, text=M.WORDINGS[chosen], rule=rule, decisions=dec, new_runnable=n_new, verdict=verdict, table={w: {mk: leak[(w, mk)][0] for mk in M.MODELS} for w in M.WORDINGS}, key_full={mk: key[mk][0] for mk in M.MODELS}, spec_hash=M.spec_hash())
    M.WORDING_FILE.write_text(json.dumps(out, indent=1))
    Path(str(M.WORDING_FILE).replace(".json", ".txt")).write_text("\n".join(L) + "\n")
