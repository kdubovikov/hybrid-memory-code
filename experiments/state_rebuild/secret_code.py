"""NLB-131 engine and arm policies.  GuardEngine = NLB-81's RPEngine (GATE5 selector, whole-prefix capture; span_selection.py copied unchanged) on NLB-80's ScaleEngine (direct-to-GPU load, MoE kernel install,
device-safe set_rows).  Arms (the pre-registered five): FULL, ZERO, TR5 (last 5 % of the prefix), HT5 (system span + the same tail), GATE5 (NLB-81's gate-score selector in 8-token windows with
HT5's extra tokens = the system span length, rounded to windows, plus the same tail).  Cluster only."""
from __future__ import annotations
import math, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
import span_selection as R                  # noqa: E402  (NLB-81, unchanged)
from tail_replay_engine_large import ScaleEngine   # noqa: E402  (NLB-80, frozen)

ARMS = ["FULL", "ZERO", "TR5", "HT5", "GATE5"]


class GuardEngine(R.RPEngine, ScaleEngine):
    """MRO: GuardEngine, RPEngine, ScaleEngine, Engine -> ScaleEngine.__init__ / set_rows, RPEngine.prefill_rp / replay_pg / gate_*, Engine.generate etc."""


def policies(E: GuardEngine, P, n_sys: int, arms=ARMS):
    """replay specs for one context: None = FULL, 'ZERO', list of spans (all groups) or {group: spans}.  Returns (spec, info)."""
    b = P["b"]
    k5 = math.ceil(0.05 * b)
    tail = [(b - k5, b)]
    sysspan = (0, n_sys)
    extra = n_sys
    n_win = max(1, int(round(extra / R.WIN)))
    hi = b - k5
    spec = {"FULL": None, "ZERO": "ZERO", "TR5": tail, "HT5": R.norm_spans([sysspan] + tail)}
    info = dict(b=b, k5=k5, n_sys=n_sys, extra=extra, n_win=n_win, tokens=dict(TR5=R.n_tok(tail), HT5=R.n_tok(spec["HT5"])))
    if "GATE5" in arms:
        gw = E.gate_windows(P, n_win, hi)
        spec["GATE5"] = {k: R.norm_spans(w + tail) for k, w in gw.items()}
        I = set(range(*sysspan))
        cov, toks = {}, {}
        for k, sp in spec["GATE5"].items():
            s = set()
            for a, e in sp:
                s.update(range(a, e))
            cov[str(k)] = round(len(I & s) / max(len(I), 1), 4)
            toks[str(k)] = R.n_tok(sp)
        info["tokens"]["GATE5"] = toks
        info["gate_sys_cover"] = cov                       # fraction of the system span inside the GATE5 windows, per layer group
        info["gate_windows"] = {str(k): [list(w) for w in v] for k, v in gw.items()}
    return {a: spec[a] for a in arms if a in spec}, info
