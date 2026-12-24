"""NS (wave 47) independent recomputation of the headline numbers from the per-row JSON (no code shared with experiments/open_weight/noise_diagnostics/analyze.py except the frozen H2H language scorer).
python experiments/open_weight/noise_diagnostics/check.py DIR DRAW  -> prints match / mismatch per model and arm for: empty rate, host-language rate, retention, mean first-step KL, mean EOS probability,
the reference gate, NS1 medians of rho; and compares with DIR/an_ns_<draw>.json."""
import json, re, statistics, sys
from pathlib import Path

from hybridmem.generation_tasks import lang_label                                       # frozen scorer (H2H), identical to the NS copy

d, draw = Path(sys.argv[1]), sys.argv[2]
an = json.load(open(d / f"an_ns_{draw}.json"))
bad = 0
for tag, A in an.items():
    R = json.load(open(d / f"{tag}_{draw}.json"))
    res = R["tasks"]["lang"]
    items = res["items"]
    keep = set(res["keep"] or [])
    rows = [(qi, i) for qi in range(len(res["q"])) for i in range(len(items)) if not keep or items[i]["host"] in keep]
    rate = {}
    for arm in res["batches"][0]:
        tx = [res["batches"][qi][arm][i] for qi, i in rows]
        emp = sum(len(re.sub(r"\s", "", t)) < 5 for t in tx) / len(tx)
        host = sum(lang_label(res["batches"][qi][arm][i]) == items[i]["host"] for qi, i in rows) / len(rows)
        kl = sum(res["first"][qi][arm]["kl"][i] for qi, i in rows) / len(rows)
        eos = sum(res["first"][qi][arm]["eos"][i] for qi, i in rows) / len(rows)
        rate[arm] = host
        mine = dict(empty=emp, rH=host, kl=kl, eos=eos)
        for k, v in mine.items():
            ref = A["table"][arm][k]
            if abs(ref - v) > 1e-9:
                bad += 1
                print("MISMATCH", tag, arm, k, v, ref)
    for arm in res["batches"][0]:
        r = rate[arm] / rate["full"]
        if abs(r - A["table"][arm]["r"]) > 1e-9:
            bad += 1
            print("MISMATCH", tag, arm, "r", r, A["table"][arm]["r"])
    g = A["gate"]
    thr = {"q4_chat": lambda x: x >= 0.5, "q9_chat": lambda x: x >= 0.9, "olmo_sft": lambda x: x <= 0.05}[tag]
    e = lambda arm: sum(len(re.sub(r"\s", "", res["batches"][qi][arm][i])) < 5 for qi, i in rows) / len(rows)
    ok = thr(e("gauss_x1")) and e("NS_x1") == 0
    if ok != g["ok"]:
        bad += 1
        print("MISMATCH gate", tag, ok, g["ok"])
    rho = [x for layer in res["ns1"]["rho"] for row in layer for x in row]
    if abs(statistics.median(rho) - A["ns1"]["rho"]["all"][0]) > 1e-9:
        bad += 1
        print("MISMATCH rho median", tag, statistics.median(rho), A["ns1"]["rho"]["all"][0])
    print(tag, draw, "gate", ok, "gauss_x1 empty", round(e("gauss_x1"), 3), "NS_x1 empty", round(e("NS_x1"), 3), "rho median", round(statistics.median(rho), 4))
print("ALL MATCH" if bad == 0 else f"{bad} MISMATCHES")
