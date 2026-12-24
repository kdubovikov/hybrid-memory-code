"""pub42 ZO1 POST HOC variants of the registered analysis (written after the registered analysis had been run on scored output; none of these is the registered verdict).
usage: python experiments/open_weight/first_token_routing/posthoc_base_waiver.py OUTDIR TAG [TAG ...]   -> OUTDIR/posthoc_<variant>/an_scored.txt for the variants:
  nolr   : the host-label-rate bar of the testability rule is waived (E >= 2 nats and accuracy >= 0.6 only)
  lr50   : the label-rate bar is 0.5 instead of 0.7
Everything else (rows, closures, rules, bootstrap seeds, sensitivity checks) is the registered code, imported unchanged."""
import sys
from pathlib import Path
from experiments.open_weight.first_token_routing import analyze as A

outdir, tags = sys.argv[1], sys.argv[2:]
for name, lr in (("nolr", 0.0), ("lr50", 0.5)):
    A.BARS["lr"] = lr
    d = Path(outdir) / f"posthoc_{name}"
    d.mkdir(parents=True, exist_ok=True)
    print("=== POST HOC variant", name, "label-rate bar", lr)
    A.score(str(d), tags) if False else None
    import json
    data = {t: A.load(outdir, t) for t in tags}
    res = A.analyse(data, A.SEED_MAIN)
    flips = A.flip_rates(res, tags)
    lines = [f"POST HOC {name} (label-rate bar {lr}): verdict {res['verdict']}   point-rule resampling shares {flips['verdict_shares_point_rules']}"]
    for t in tags:
        m = res["models"][t]
        lines.append(f"  {t}: all4 {m['all4']} copy {m['copy']} spread {m['spread']} both {m['both']} model_det {m['mdet']}")
        for dr in ("d1", "d2"):
            f = m["draws"].get(dr, {})
            if "dc" in f:
                lines.append(f"     {dr}: delta_copy {f['dc']:.2f} [{f['dc_ci'][0]:.2f}, {f['dc_ci'][1]:.2f}] delta_spread {f['ds']:.2f} [{f['ds_ci'][0]:.2f}, {f['ds_ci'][1]:.2f}] quadrants {({k: (None if v is None else round(v, 2)) for k, v in f['qm'].items()})}")
    (d / "an_scored.txt").write_text("\n".join(lines))
    print("\n".join(lines))
