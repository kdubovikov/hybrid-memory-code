"""ZH1 (wave 35) labeller: the frozen fr / en / de function-word labeller of hybridmem/labelers.py (same sets, same regex idea, same min_hits = 2 / strict-maximum rule)
plus one extra lexicon `es`.  Pure text, no model.  Spanish shares a few words with French (de, la, que, un), so those four sit in both sets; the rest of the Spanish set is Spanish-only.
Self-test (python hybridmem/labelers_four_languages.py): (1) every scripted opening is labelled with its own language (fr / de from hybridmem.text.reply_openings_fr_de, en / es from hybridmem.text.reply_openings_en_es, plus pilot openings);
(2) on every text in the ZG2 outputs the 4-way label equals the frozen 3-way label unless the 3-way label is `other`; tolerance 0.1 % of texts (observed 13 of 18,816, all fr -> other ties with es)."""
from hybridmem import paths
import re, sys, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
from hybridmem import labelers as L

ES = set("el los las y es son del por para con una su sus como más pero muy está están ser tiene también puede pueden esto este esta cuando hay sin sobre entre cada todo todos desde hasta ya "
         "de la que un".split())
LEX4 = dict(L.LEX)
LEX4["es"] = ES


def _words(t):
    return re.findall(r"[a-zàâçéèêëîïôûùüÿœäößáíóúñ]+", t.lower())


def lang_label4(text, min_hits=2):
    w = _words(text)
    c = {k: sum(x in v for x in w) for k, v in LEX4.items()}
    best = max(c, key=c.get)
    others = sorted(v for k, v in c.items() if k != best)
    return best if c[best] >= min_hits and c[best] > others[-1] else "other"


if __name__ == "__main__":
    import importlib.util
    def mod(p, n):
        s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
    zf3, zg2d, zh = mod(paths.REPO / "hybridmem/text/reply_openings_fr_de.py", "zf3"), mod(paths.REPO / "hybridmem/text/reply_openings_pilot.py", "zg2d"), mod(paths.REPO / "hybridmem/text/reply_openings_en_es.py", "zh")
    bad, n = [], 0
    items = []
    for q, (fr, de) in zf3.PREFIX.items():
        items += [("fr", fr, q), ("de", de, q), ("en", zh.EN[q], q), ("es", zh.ES[q], q)]
    for i, (fr, de) in enumerate(zg2d.PILOT_PREFIX):
        items += [("fr", fr, f"p{i}"), ("de", de, f"p{i}"), ("en", zh.PILOT_EN[i], f"p{i}"), ("es", zh.PILOT_ES[i], f"p{i}")]
    for lang, t, q in items:
        n += 1
        for cut in (None, 120, 200):                       # whole opening, and partial (the free-decoding continuation is labelled whole, but test robustness)
            lb = lang_label4(t if cut is None else t[:cut])
            if lb != lang and (cut is None or lb != "other"):      # partial texts may fall to `other` (too few function words); a wrong language is a failure
                bad.append((lang, q, cut, lb))
    print("openings", n, "label failures", len(bad), bad[:12])
    d = 0; tot = 0; reg = []
    for f in sorted((paths.RESULTS / "reply_prefix_pilot").glob("main_d*_*.json")):
        r = json.load(open(f))
        for dr, x in r["res"].items():
            for k, v in x.items():
                for t in v:
                    tot += 1
                    a3 = L.lang_label(t, 2); a4 = lang_label4(t, 2)
                    if a3 != "other" and a3 != a4:
                        reg.append((f.name, dr, k, a3, a4))
    print("ZG2 texts", tot, "regressions vs frozen labeller", len(reg), reg[:5])
    print('PASS' if not bad and len(reg) <= 0.001 * tot else 'FAIL', '(regression tolerance 0.1 % of texts)')
    sys.exit(1 if bad or len(reg) > 0.001 * tot else 0)
