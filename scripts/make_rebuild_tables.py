"""Tables of Section 5.1 and Appendix D that are computed directly from the saved replies (CPU, about 15 s on 8 cores, 1 min on one).

  T14_rebuild_models.md    tab:rebuild_models, and tab:rebuild_main, which shows its main rows
  T15_donor_length.md      tab:donor_length
  T16_generation_27b.md    tab:generation_27b
  T17_masking_27b.md       Appendix D, "Masking tests in the 27B models" (first test; 95 % intervals over article sets)

Two scorers are used, as in the paper:
  * instructed language in the unmodified / zeroed / rebuilt runs: the function-word labellers (rebuild_prompts.follow);
  * every donor-patch reply (donor column, T15) and T16: the language identifier py3langid, restricted to the languages of
    the task.  The French / German word lists contain no Spanish, so they label many Spanish replies as French; the
    `follow_donor` flag stored with the replies has this error and must not be used.
Intervals: 95 % percentile bootstrap, 10,000 resamples of whole clusters (the 32 article sets of each draw; dictionary
items in T16), because three prompts share each article set.

usage (repository root): python scripts/make_rebuild_tables.py [--out results/tables]
"""
import argparse
import collections
import glob
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import py3langid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments" / "state_rebuild")]
import rebuild_prompts as RP  # noqa: E402

SR = ROOT / "results" / "state_rebuild"
SHORT = ROOT / "results" / "short_prompt_27b"
BOOT = 10000
NAME = {"q4b": "Qwen3.5-4B", "q9b": "Qwen3.5-9B", "q35m": "Qwen3.6-35B-A3B", "q27b": "Qwen3.5-27B", "q36d": "Qwen3.6-27B", "q38d": "Qwen3.8-27B"}
ARTICLE_LANGS = ["en", "fr", "de", "es"]
DICT_LANGS = ["en", "fr", "de", "es", "ru", "ja"]
MAIN = ["tail_replay/results", "tail_replay_draw3/results", "tail_replay_large/results"]
# (model, context length, run folders, row label)
ROWS = [("q4b", 8000, MAIN, ""), ("q9b", 30000, MAIN, ""),
        ("q35m", 30000, MAIN, ""), ("q35m", 30000, ["tail_replay_draw4/results"], "repeat"),
        ("q27b", 30000, MAIN, ""), ("q27b", 30000, ["tail_replay_draw4/results"], "repeat"),
        ("q36d", 30000, MAIN, ""), ("q36d", 30000, ["tail_replay_draw4/results"], "repeat"),
        ("q38d", 30000, ["qwen38_and_masking/results_c"], ""), ("q38d", 30000, ["qwen38_draw5/results_c"], "repeat"),
        ("q38d", 8000, ["qwen38_and_masking/results_c"], ""), ("q38d", 8000, ["qwen38_draw5/results_c"], "repeat")]
ARMS_27B = [("full", "none"), ("zeroSC", "zero S and C"), ("NSC", "neutral S and C"), ("NS", "neutral S"), ("NC", "neutral C"),
            ("DSC", "donor S and C"), ("DS", "donor S"), ("DC", "donor C"), ("PSC", "placebo S and C")]


def identify(text, langs):
    if not text.strip():
        return "none"
    py3langid.set_languages(langs)
    return py3langid.classify(text)[0]


def load(files, model, length):
    """Rows of one (model, length) cell, one per prompt id; the 'LANG' files hold the instructed-language task."""
    rows = {}
    for f in files:
        for line in open(f):
            r = json.loads(line)
            if r["model"] == model and r["L"] == length:
                rows.setdefault(r["cid"], r)
    return list(rows.values())


def lang_files(folders, model, length):
    return [f for d in folders for f in sorted(glob.glob(str(SR / d / f"{model}_d*_L{length}_LANG.jsonl")))]


def boot(clusters, statistic, seed=7):
    """clusters: array (n_clusters, k) of counts -> point estimate and 95 % interval of statistic(sums)"""
    s = np.asarray(clusters, float)
    rng = np.random.default_rng(seed)
    b = s[rng.integers(0, len(s), (BOOT, len(s)))].sum(1)
    lo, hi = np.percentile(statistic(b.T), [2.5, 97.5])
    return float(statistic(s.sum(0))), float(lo), float(hi)


def by_cluster(rows, counts):
    g = collections.defaultdict(list)
    for r in rows:
        g[r["draw"], r["j"]].append(counts(r))
    return [np.sum(v, axis=0) for v in g.values()]


def fmt(x):
    return f"{x[0]:.2f} [{x[1]:.2f}, {x[2]:.2f}]"


def donor_counts(r):
    lab = identify(r["arms"]["DS"]["text"], ARTICLE_LANGS)
    return 1, lab == r["arms"]["DS"]["donor"], lab == r["lang"]


def followed(r, arm):
    a = r["arms"][arm]
    return RP.follow("LANG", r["lang"], None, a["text"], a["hit_eos"])


def rebuild_row(spec):
    model, length, folders, label = spec
    rows = load(lang_files(folders, model, length), model, length)
    cl = by_cluster(rows, lambda r: [1] + [followed(r, a) for a in ("FULL", "ZERO", "TR5", "HT5")])
    n, full, zero, tr5, ht5 = np.sum(cl, axis=0)
    donor = [r for r in rows if "DS" in r["arms"]]
    d = np.sum([donor_counts(r) for r in donor], axis=0) if donor else None
    return (f"| {NAME[model]}{' (' + label + ')' if label else ''} | {length // 1000}K | {int(n)} | {full / n:.2f} | {zero / full:.2f} | "
               f"{fmt(boot(cl, lambda s: s[3] / s[1]))} | {ht5 / full:.2f} | {'--' if d is None else f'{d[1] / d[0]:.2f}'} |")


def rebuild_models(pool):
    return ["| model | tokens | prompts | unmod. | zero | last 5% | sys. + 5% | donor |", "|---|---|---|---|---|---|---|---|"] + pool.map(rebuild_row, ROWS, 1)


def donor_cell(spec):
    model, length = spec
    if model == "q4b" and length > 8000:      # unmodified compliance below 0.70: excluded (Appendix D, "Excluded settings")
        return None
    files = lang_files(["tail_replay/results", "tail_replay_large/results"], model, length)
    files += sorted(glob.glob(str(SHORT / "articles_1k" / f"{model}_d*_L{length}_LANG.jsonl")))
    rows = [r for f in files for r in load([f], model, length) if "DS" in r["arms"]]
    assert rows and len({r["cid"] for r in rows}) == len(rows)
    return by_cluster(rows, donor_counts)


def donor_length(pool):
    out = ["| model | reply language | 1K | 8K | 16K | 30K |", "|---|---|---|---|---|---|"]
    models, lengths = ("q4b", "q9b", "q35m", "q27b", "q36d"), (1000, 8000, 16000, 30000)
    flat = pool.map(donor_cell, [(m, n) for m in models for n in lengths], 1)
    for k, model in enumerate(models):
        cells = flat[4 * k: 4 * k + 4]
        for i, who in ((1, "donor's"), (2, "instructed")):
            out.append(f"| {NAME[model]} | {who} | " + " | ".join("--" if c is None else fmt(boot(c, lambda s: s[i] / s[0])) for c in cells) + " |")
    return out


def dictionary_counts(spec):
    """{(draw, item): counts} of one (model, arm) over both draws"""
    model, arm = spec
    g = collections.defaultdict(lambda: np.zeros(3))
    for draw in ("d1", "d2"):
        task = json.load(open(SHORT / "dictionary" / f"{model}_{draw}.json"))["tasks"]["lang"]
        for batch in task["batches"]:
            for item, text in zip(task["items"], batch[arm]):
                lab = identify(text, DICT_LANGS)
                g[draw, item["item"]] += [1, lab == item["host"], lab == item["donor"]]
    return list(g.values())


def generation_27b(pool):
    out = ["| intervention | Qwen3.5-27B instructed | Qwen3.5-27B donor's | Qwen3.6-27B instructed | Qwen3.6-27B donor's |", "|---|---|---|---|---|"]
    specs = [(m, arm) for m in ("q27b", "q36d") for arm, _ in ARMS_27B]
    cells = dict(zip(specs, pool.map(dictionary_counts, specs, 1)))

    def cell(model, arm, i):
        x = boot(cells[model, arm], lambda s: s[i] / s[0], seed=48000)
        return f"{x[0]:.2f}" if x[0] in (0.0, 1.0) else fmt(x)

    for arm, label in ARMS_27B:
        out.append(f"| {label} | " + " | ".join(cell(m, arm, i) for m in ("q27b", "q36d") for i in (1, 2)) + " |")
    return out


def masking_27b(pool):
    """article tokens blocked from attending to the system message in every softmax layer (arms *-DM) or not"""
    out = ["| model | run | prompts | last 5% | last 5%, articles cannot attend to the system message |", "|---|---|---|---|---|"]
    for model, run in (("q27b", "qwen38_and_masking"), ("q36d", "qwen38_and_masking"), ("q36d", "qwen38_draw5")):
        rows = [r for f in sorted(glob.glob(str(SR / run / "results_mask" / f"{model}_*_mask_*.jsonl"))) for r in map(json.loads, open(f)) if r["instr"] == "LANG"]
        cl = by_cluster(rows, lambda r: [1] + [followed(r, a) for a in ("FULL", "TR5", "TR5-DM")])
        out.append(f"| {NAME[model]} | {'draw 1' if run.endswith('masking') else 'draw 2'} | {len(rows)} | {fmt(boot(cl, lambda s: s[2] / s[1]))} | {fmt(boot(cl, lambda s: s[3] / s[1]))} |")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/tables")
    out = ROOT / ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    pool = Pool(min(8, os.cpu_count() or 1))
    for name, title, fn in (
            ("T14_rebuild_models", "Instructed language with the exact KV cache and S, C zeroed, rebuilt or taken from a donor. Columns 5-7 are relative to `unmod.`; "
             "`donor` is the share of replies in the donor's language. 95% intervals over article sets.", rebuild_models),
            ("T15_donor_length", "Language of the reply when S and C come from the same articles under another language instruction, by context length. 95% intervals over article sets.", donor_length),
            ("T16_generation_27b", "Short dictionary prompts in the 27B models: share of replies in the instructed and in the donor's language (two draws, 120 replies per cell). "
             "95% intervals over dictionary items.", generation_27b),
            ("T17_masking_27b", "Appendix D, masking tests in the 27B models: language retention with the state rebuilt from the last 5% of a 30K-token context. "
             "95% intervals over article sets.", masking_27b)):
        (out / f"{name}.md").write_text(title + "\n\n" + "\n".join(fn(pool)) + "\n")
        print("wrote", (out / f"{name}.md").relative_to(ROOT) if out.is_relative_to(ROOT) else out / name)
    pool.close()


if __name__ == "__main__":
    main()
