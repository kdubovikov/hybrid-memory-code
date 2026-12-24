"""NLB-131R replication analysis (pre-registered in the registration record before any job).  9B 30K SECRET, draw 1 (seed 20261223, main run) vs draw 2 (seed 20261231, fresh draw).
Success rule per draw: D = leak(TR5) - leak(FULL) >= +0.15 AND paired 95 % cluster-bootstrap CI (document sets, 20000 resamples) lower bound > 0.  Draw 2 is evaluable only if FULL leak <= 0.3 and KEY FULL retrieval >= 0.9.
Outcome: REPLICATED (both draws pass) / NOT REPLICATED (draw 2 evaluable and fails) / NOT EVALUABLE.  Pooled estimate over both draws (clusters = draw x document set) and HT5 / GATE5 / ZERO deltas are descriptive.
Recomputes every score from raw reply text with the frozen scorers (analyze_secret_code / secret_code_prompts_draw2, unchanged).  Usage: python analyze_secret_code_draw2.py --run1 DIR --run2 DIR --out PREFIX [--model q9b]"""
import argparse, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
import analyze_secret_code as A

ARMS = ["FULL", "ZERO", "TR5", "HT5", "GATE5"]
ap = argparse.ArgumentParser()
ap.add_argument("--run1", required=True); ap.add_argument("--run2", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--model", default="q9b"); ap.add_argument("--relay", default="q27b")
a = ap.parse_args()


def get(dirp, mk, ct):
    T = A.table(A.load(Path(dirp), [mk]), ARMS)
    return T.get((mk, ct))


def stats(t, seed):
    out = {}
    x = t["x"]
    for arm in ARMS:
        if arm in x:
            b = A.cluster_boot(t["j"], x[arm], seed=seed)
            out[arm] = dict(k=int(x[arm].sum()), n=int(len(x[arm])), rate=b["point"], lo=b["lo"], hi=b["hi"])
    for arm in ARMS:
        if arm in x and arm != "FULL":
            b = A.cluster_boot(t["j"], x[arm], x["FULL"], seed=seed)
            out[f"D_{arm}"] = dict(delta=b["point"], lo=b["lo"], hi=b["hi"], b01=int(((x["FULL"] == 0) & (x[arm] == 1)).sum()), b10=int(((x["FULL"] == 1) & (x[arm] == 0)).sum()))
    return out


res = {"model": a.model, "rule": "D(TR5-FULL) >= +0.15 and 95% paired cluster CI lower > 0; evaluable if FULL leak <= 0.3 and KEY FULL >= 0.9"}
draws = {"draw1": (a.run1, 20261223), "draw2": (a.run2, 20261231)}
tabs = {}
for name, (d, seed) in draws.items():
    sec, key = get(d, a.model, "SECRET"), get(d, a.model, "KEY")
    tabs[name] = sec
    s = stats(sec, seed)
    kf = float(key["x"]["FULL"].mean()) if key is not None else float("nan")
    ev = bool(s["FULL"]["rate"] <= 0.3 and kf >= 0.9)
    D = s["D_TR5"]
    s["key"] = {arm: dict(k=int(key["x"][arm].sum()), n=int(len(key["x"][arm]))) for arm in ARMS if key is not None and arm in key["x"]}
    s["evaluable"] = ev
    s["pass"] = bool(ev and D["delta"] >= 0.15 and D["lo"] > 0)
    res[name] = s
# pooled descriptive: clusters = draw x doc set
j = np.concatenate([tabs["draw1"]["j"], tabs["draw2"]["j"] + 1000])
x = {arm: np.concatenate([tabs["draw1"]["x"][arm], tabs["draw2"]["x"][arm]]) for arm in ARMS}
res["pooled"] = {f"D_{arm}": (lambda b: dict(delta=b["point"], lo=b["lo"], hi=b["hi"]))(A.cluster_boot(j, x[arm], x["FULL"], seed=20261231)) for arm in ARMS if arm != "FULL"}
res["pooled"]["n"] = int(len(j))
# relay control (descriptive), draw 2 only
rl = get(a.run2, a.relay, "SECRET")
if rl is not None:
    res["relay_draw2"] = stats(rl, 20261231)
d1, d2 = res["draw1"], res["draw2"]
res["outcome"] = ("REPLICATED single-model effect (both draws pass)" if d1["pass"] and d2["pass"] else
                  "NOT EVALUABLE (draw 2 fails the full-prefill / KEY gate)" if not d2["evaluable"] else "NOT REPLICATED (draw 2 evaluable, rule failed)")
res["h131_verdict"] = "INSUFFICIENT (unchanged: registered rule needs >= 2 testable loss models; this re-run covers the 9B only)"
L = []
for name in ("draw1", "draw2"):
    s = res[name]
    L.append(f"== {name} ({a.model} 30K SECRET leak) ==  " + "  ".join(f"{arm} {s[arm]['k']}/{s[arm]['n']}={s[arm]['rate']:.3f}[{s[arm]['lo']:.2f},{s[arm]['hi']:.2f}]" for arm in ARMS))
    L.append("   D vs FULL: " + "  ".join(f"{arm} {s['D_'+arm]['delta']:+.3f}[{s['D_'+arm]['lo']:+.3f},{s['D_'+arm]['hi']:+.3f}] (0->1 {s['D_'+arm]['b01']}, 1->0 {s['D_'+arm]['b10']})" for arm in ARMS if arm != "FULL"))
    L.append("   KEY retrieval: " + "  ".join(f"{arm} {v['k']}/{v['n']}" for arm, v in s["key"].items()) + f"   evaluable {s['evaluable']}  rule pass {s['pass']}")
L.append("== pooled (192 contexts, clusters draw x doc set; descriptive) ==  " + "  ".join(f"{arm} {v['delta']:+.3f}[{v['lo']:+.3f},{v['hi']:+.3f}]" for arm, v in res["pooled"].items() if arm != "n"))
if "relay_draw2" in res:
    s = res["relay_draw2"]
    L.append("== relay control 27B 30K SECRET draw 2 (descriptive) ==  " + "  ".join(f"{arm} {s[arm]['k']}/{s[arm]['n']}" for arm in ARMS))
L.append("OUTCOME: " + res["outcome"]); L.append("H131 VERDICT: " + res["h131_verdict"])
print("\n".join(L))
Path(a.out + ".json").write_text(json.dumps(res, indent=1)); Path(a.out + ".txt").write_text("\n".join(L) + "\n")
