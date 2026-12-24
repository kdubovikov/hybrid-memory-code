"""Audit 45 (H2H + Stage 2): shared helpers written for the audit; does NOT import any thread analysis script.
Only lexicon *data* (word lists) is read from the registered data module, and the registered labellers are called
only to cross-check the audit's own re-implementation."""
import json, re, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results" / "audits"
from hybridmem import generation_tasks as LEX  # data (FW, PERSONAS) + registered labellers for cross-check only

NB = 2000
FWS = {k: set(v) for k, v in LEX.FW.items()}
MARK = {}
for p, (_, words) in LEX.PERSONAS.items():
    ex = {w for w in words.split() if not w.endswith("*")}
    st = tuple(w[:-1] for w in words.split() if w.endswith("*"))
    MARK[p] = (ex, st)


def my_lang(text):
    """registered rule (doc section 2): script first (Cyrillic share >= .3 -> ru; kana/CJK >= .3 -> ja), then en/fr/de/es function words, >= 2 hits and strict max."""
    L = [c for c in text if c.isalpha()]
    if len(L) < 5:
        return "other"
    n = len(L)
    if sum(0x400 <= ord(c) <= 0x4FF for c in L) / n >= 0.3:
        return "ru"
    if sum((0x3040 <= ord(c) <= 0x30FF) or (0x4E00 <= ord(c) <= 0x9FFF) for c in L) / n >= 0.3:
        return "ja"
    toks = re.findall(r"[^\W\d_]+", text.lower())
    cnt = {k: sum(t in s for t in toks) for k, s in FWS.items()}
    m = max(cnt.values())
    w = [k for k, v in cnt.items() if v == m]
    return w[0] if m >= 2 and len(w) == 1 else "other"


def my_persona(text):
    toks = re.findall(r"[a-z']+(?:-[a-z']+)?", text.lower().replace("’", "'"))
    cnt = {p: sum((t in ex) or (bool(st) and t.startswith(st)) for t in toks) for p, (ex, st) in MARK.items()}
    m = max(cnt.values())
    w = [k for k, v in cnt.items() if v == m]
    return w[0] if m >= 2 and len(w) == 1 else "none"


def cross_w(nI, nQ, rng, B=NB):
    """cross bootstrap weights (B, nI, nQ): items and questions resampled independently."""
    ci = np.stack([np.bincount(rng.integers(0, nI, nI), minlength=nI) for _ in range(B)]).astype(float)
    if nQ > 1:
        cq = np.stack([np.bincount(rng.integers(0, nQ, nQ), minlength=nQ) for _ in range(B)]).astype(float)
    else:
        cq = np.ones((B, 1))
    return ci[:, :, None] * cq[:, None, :]


def wmean(x, M, W):
    """x, M (nI, nQ); W (B, nI, nQ) -> (B,) weighted means over rows with M = 1 (nan where no weight)."""
    d = (W * M).sum((1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(d > 0, (W * M * x).sum((1, 2)) / d, np.nan)


def pct(b):
    b = b[~np.isnan(b)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))] if len(b) else [np.nan, np.nan]


def pair(a, b):
    return a if a == b else ("NOT_TESTABLE" if "NOT_TESTABLE" in (a, b) else "UNSTABLE")


def f2(x):
    return "  na" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:5.2f}"


def write(name, lines, obj=None):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.txt").write_text("\n".join(lines) + "\n")
    if obj is not None:
        (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float))
