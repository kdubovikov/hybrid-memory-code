"""Scoring of the 27B models on short prompts; written before any output existed.  CPU; py3langid assigns the reply language.
  analyze A results/short_prompt_27b/articles_1k       donor and instructed-language rate at 1K tokens (<key>_d<draw>_L1000_LANG.jsonl)
  analyze B results/short_prompt_27b/dictionary        dictionary prompts (<key>_d1.json, _d2.json)
  analyze dtype BF16.json FP32.json                    9B check: every arm's two rates within 0.05 of the fp32 run (function-word labeller)
  analyze verdict DIR_A DIR_B                          A, B and the preset decision for Qwen3.5-27B; its output is results/short_prompt_27b/analysis.txt"""
import collections, glob, json, os, sys
import numpy as np
import py3langid
from hybridmem import generation_tasks as D
NAME = {"q27b": "Qwen3.5-27B", "q36d": "Qwen3.6-27B", "q35m": "Qwen3.6-35B-A3B"}
BOOT = 10000


def lid(texts, langs):
    py3langid.set_languages(langs)
    return [py3langid.classify(t)[0] if t.strip() else "none" for t in texts]


def ci(cl, col):
    """clusters x (n, counts...) -> point, 95% interval over resampled clusters"""
    s = np.asarray(cl, float)
    rng = np.random.default_rng(48000)
    b = s[rng.integers(0, len(s), (BOOT, len(s)))].sum(1)
    lo, hi = np.percentile(b[:, col] / b[:, 0], [2.5, 97.5])
    return s[:, col].sum() / s[:, 0].sum(), lo, hi


def stage_a(d):
    out = {}
    for k in NAME:
        rows = [json.loads(l) for f in sorted(glob.glob(f"{d}/{k}_d*_L1000_LANG.jsonl")) for l in open(f)]
        if not rows:
            continue
        assert len({r["cid"] for r in rows}) == len(rows)
        draws = collections.Counter(r["draw"] for r in rows)
        g = collections.defaultdict(lambda: np.zeros(5))
        lf = lid([r["arms"]["FULL"]["text"] for r in rows], ["en", "fr", "de", "es"])
        ld = lid([r["arms"]["DS"]["text"] for r in rows], ["en", "fr", "de", "es"])
        for r, a, b in zip(rows, lf, ld):
            g[r["draw"], r["j"]] += [1, a == r["lang"], b == r["arms"]["DS"]["donor"], b == r["lang"], bool(r["arms"]["DS"]["follow_donor"])]
        cl = list(g.values())
        o = dict(n=len(rows), draws=dict(draws), unmodified=ci(cl, 1), donor=ci(cl, 2), host=ci(cl, 3), donor_word_list=ci(cl, 4)[0])
        assert o["donor"][0] + o["host"][0] <= 1 + 1e-9
        o["donor_by_draw"] = {dr: round(float(sum(v[2] for (q, _), v in g.items() if q == dr) / sum(v[0] for (q, _), v in g.items() if q == dr)), 3) for dr in sorted(draws)}
        out[k] = o
        f3 = lambda t: f"{t[0]:.3f} [{t[1]:.2f}, {t[2]:.2f}]"
        print(f"A {NAME[k]:16s} n={o['n']} unmodified {f3(o['unmodified'])} donor {f3(o['donor'])} host {f3(o['host'])} donor(word list) {o['donor_word_list']:.3f} by draw {o['donor_by_draw']}")
    return out


def load_b(files, published_label):
    """-> {arm: list of clusters (draw, item) with n, host, donor}"""
    acc = {}
    for f in files:
        r = json.load(open(f))["tasks"]["lang"]
        for arm in r["batches"][0]:
            for b in r["batches"]:
                labs = [D.lang_label(t) for t in b[arm]] if published_label else lid(b[arm], ["en"] + D.LANGS)
                for it, l in zip(r["items"], labs):
                    v = acc.setdefault(arm, collections.defaultdict(lambda: np.zeros(3)))[f, it["item"]]
                    v += [1, l == it["host"], l == it["donor"]]
    return acc


def stage_b(d):
    out = {}
    for k in list(NAME)[:2]:
        fs = [f"{d}/{k}_{s}.json" for s in ("d1", "d2") if os.path.exists(f"{d}/{k}_{s}.json")]
        if not fs:
            continue
        A, P = load_b(fs, False), load_b(fs, True)
        out[k] = {}
        print(f"B {NAME[k]} ({len(fs)} draws)   arm: host rate | donor rate | word-list host, donor")
        for arm, g in A.items():
            cl, pl = list(g.values()), np.sum(list(P[arm].values()), 0)
            h, dn = ci(cl, 1), ci(cl, 2)
            assert h[0] + dn[0] <= 1 + 1e-9
            out[k][arm] = dict(n=int(sum(c[0] for c in cl)), host=h, donor=dn)
            print(f"   {arm:7s} n={out[k][arm]['n']} {h[0]:.3f} [{h[1]:.2f}, {h[2]:.2f}] | {dn[0]:.3f} [{dn[1]:.2f}, {dn[2]:.2f}] | {pl[1]/pl[0]:.3f}, {pl[2]/pl[0]:.3f}")
    return out


def dtype_gate(bf, fp):
    x, y = load_b([bf], True), load_b([fp], True)
    ok = True
    for arm in x:
        p, q = (np.sum(list(z[arm].values()), 0) for z in (x, y))
        dh, dd = p[1] / p[0] - q[1] / q[0], p[2] / p[0] - q[2] / q[0]
        good = abs(dh) <= 0.05 + 1e-9 and abs(dd) <= 0.05 + 1e-9
        ok &= good
        print(f"   {arm:7s} host bf16 {p[1]/p[0]:.3f} fp32 {q[1]/q[0]:.3f} | donor bf16 {p[2]/p[0]:.3f} fp32 {q[2]/q[0]:.3f} {'' if good else '<-- outside 0.05'}")
    print("DTYPE GATE", "PASS" if ok else "FAIL")


def verdict(a, b):
    A, B = a["q27b"]["donor"][0], b["q27b"]["DSC"]["donor"][0]
    if A >= 0.80 and B >= 0.80:
        v = "LENGTH"
    elif A <= 0.50 and B <= 0.50:
        v = "MODEL"
    elif A <= 0.50 and B >= 0.80:
        v = "PROMPT TYPE"
    else:
        v = "NONE (report the rates, no claim about a cause)"
    print(f"Qwen3.5-27B: 1K articles {A:.3f}, dictionary (state + conv window) {B:.3f} -> {v}")


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "A":
        stage_a(sys.argv[2])
    elif c == "B":
        stage_b(sys.argv[2])
    elif c == "dtype":
        dtype_gate(*sys.argv[2:4])
    else:
        verdict(stage_a(sys.argv[2]), stage_b(sys.argv[3]))
