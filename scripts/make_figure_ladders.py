"""Figure 2 of the hybrid-memory paper: state-patch ratio R(n) by number of softmax layers, five m-a-p 1.3B ladders.
Reads the same registered analysis outputs as regen_tables.t_ladders (ZK4 for GDN and DeltaNet, ZL3 for GLA, HGRN2, RetNet);
pooled over two draws with the registered bootstrap CIs. Nothing is recomputed.
With --table APPENDIX.tex the values come from the printed table (tab:ladders_full) instead, for machines without the run outputs.
  python scripts/make_figure_ladders.py [--out results/figures/fig_ladders.pdf] [--table APPENDIX.tex]"""
import argparse, json, re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RUNGS = ("0", "1", "2", "4", "8")


def series():
    zk4 = json.loads((ROOT / "results/masked_state_swap_deltarule/an_scored.json").read_text())["summary"]
    zl3 = json.loads((ROOT / "results/masked_state_swap_diagonal/an_scored.json").read_text())["families"]
    out = []
    for name, d in (("Gated DeltaNet", zk4["gdn"]), ("DeltaNet", zk4["dn"]), ("GLA", zl3["gla"]), ("HGRN2", zl3["hgrn"]), ("RetNet", zl3["ret"])):
        r, ci = d["R_pooled"], d["R_pooled_ci"]
        ys = [1.0] + [r[k] for k in RUNGS[1:]]
        lo = [0.0] + [r[k] - ci[k][0] for k in RUNGS[1:]]
        hi = [0.0] + [ci[k][1] - r[k] for k in RUNGS[1:]]
        out.append((name, ys, lo, hi))
    return out


def series_from_table(tex):
    t = Path(tex).read_text().split(r"\label{tab:ladders_full}")[1].split(r"\bottomrule")[0]
    out = []
    for name in ("Gated DeltaNet", "DeltaNet", "GLA", "HGRN2", "RetNet"):
        row = next(l for l in t.splitlines() if l.startswith(name + " &"))
        v = [tuple(map(float, m)) for m in re.findall(r"([\d.]+) \[([\d.]+), ([\d.]+)\]", row)]
        assert len(v) == 4
        out.append((name, [1.0] + [a for a, _, _ in v], [0.0] + [a - b for a, b, _ in v], [0.0] + [c - a for a, _, c in v]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/figures/fig_ladders.pdf"))
    ap.add_argument("--table", help="appendix.tex to read the values from")
    a = ap.parse_args()
    xs = list(range(len(RUNGS)))
    colors = ["#2a6f97", "#c44e52", "#55a868", "#8172b2", "#937860"]
    markers = ["o", "s", "^", "D", "v"]
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    for (name, ys, lo, hi), c, m in zip(series_from_table(a.table) if a.table else series(), colors, markers):
        ax.errorbar(xs, ys, yerr=[lo, hi], color=c, marker=m, ms=4, lw=1.4, capsize=2, label=name)
    for y in (0.5, 0.25):
        ax.axhline(y, color="0.6", lw=0.8, ls="--")
    ax.set_xticks(xs, RUNGS)
    ax.set_xlabel("softmax layers (of 24)")
    ax.set_ylabel("state-patch ratio $R(n)$")
    ax.set_ylim(0, 1.05)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
