"""pub38 ZK1: language-class token sets and class log-mass readout (text + tokenizer only; no model).
Registration: [record ZK1, not released].

Two readouts of the same logits (both fixed by this file before any scored output):
  S  (corpus-class sets, primary): C_X = tokens v with >= 3 occurrences in the SIB-200 (Davlan/sib200) train+dev sentences of language X and purity
       rate_X(v) / sum_Y rate_Y(v) >= 0.9, rate = count / total tokens of that language, Y in {fr, de, en, es}; v must decode to a string with >= 1 letter.
       Sub-word fragments count (the first free token of ZH1 rows can be mid-word, because the forced openings are cut at 32 tokens).
  F  (frozen function-word lexicon, the audit's literal suggestion): first-token ids of the whole-word variants {w, ' w', 'W', ' W'} (single-token variants only) of the
       frozen labeller sets (pub29_shared/labelers.LEX fr / de / en); tokens that belong to more than one of the four lexicons (fr, de, en, es of hybridmem.labelers_four_languages.LEX4) are removed.
Readout (per row, per read position): lm[X] = log sum_{v in C_X} p(v) (log-softmax mass) for X in {fr, de, en}, for S and F (6 numbers); the language decision variable is
  M = lm[donor language] - lm[host language]  (positive = the donor's language).
Held-out check (SIB-200 test split, tokenizer only): share of each language's tokens that fall in its own class / in each other class."""
import collections, os, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
from hybridmem import labelers as LB
from hybridmem.labelers_four_languages import LEX4

SIB_DIR = Path(os.environ.get("ZK1_SIB", "data/sib200/data"))
LANGS = {"fr": "fra_Latn", "de": "deu_Latn", "en": "eng_Latn", "es": "spa_Latn"}
READ = ("fr", "de", "en")
MIN_COUNT, PURITY = 3, 0.9
_LETTER = re.compile(r"[A-Za-zÀ-ÿœŒ]")


def _sents(lang, splits):
    out = []
    for sp in splits:
        for i, line in enumerate(open(SIB_DIR / LANGS[lang] / f"{sp}.tsv", encoding="utf-8")):
            if i == 0:
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3:
                out.append(p[2])
    return out


def build(tok, vocab_hi=None):
    """-> dict(S={lang: sorted ids}, F={lang: sorted ids}, diag=...) for tokenizer tok."""
    cnt, tot = {}, {}
    for L in LANGS:
        c = collections.Counter()
        for s in _sents(L, ("train", "dev")):
            c.update(tok(s, add_special_tokens=False).input_ids)
        cnt[L], tot[L] = c, sum(c.values())
    allv = set()
    for L in LANGS:
        allv |= set(cnt[L])
    dec = {}
    S = {L: [] for L in READ}
    for v in sorted(allv):
        rates = {L: cnt[L].get(v, 0) / tot[L] for L in LANGS}
        z = sum(rates.values())
        for L in READ:
            if cnt[L].get(v, 0) >= MIN_COUNT and rates[L] / z >= PURITY:
                if v not in dec:
                    dec[v] = tok.decode([v])
                if _LETTER.search(dec[v]):
                    S[L].append(v)
    # lexicon sets
    F = {L: set() for L in READ}
    owner = collections.defaultdict(set)
    nsingle = {L: 0 for L in READ}
    for L, words in LEX4.items():
        for w in words:
            for var in (w, " " + w, w.capitalize(), " " + w.capitalize()):
                ids = tok(var, add_special_tokens=False).input_ids
                if len(ids) == 1:
                    owner[ids[0]].add(L)
    for v, ls in owner.items():
        if len(ls) == 1:
            L = next(iter(ls))
            if L in READ:
                F[L].add(v)
    F = {L: sorted(v) for L, v in F.items()}
    # held-out check on the SIB test split
    held = {}
    cls = {"S": S, "F": F}
    for r in ("S", "F"):
        sets = {L: set(cls[r][L]) for L in READ}
        for L in LANGS:
            n, hit = 0, {X: 0 for X in READ}
            for s in _sents(L, ("test",)):
                for v in tok(s, add_special_tokens=False).input_ids:
                    n += 1
                    for X in READ:
                        hit[X] += v in sets[X]
            held[f"{r}:{L}"] = {X: round(hit[X] / n, 4) for X in READ}
    diag = dict(sizes={r: {L: len(cls[r][L]) for L in READ} for r in cls}, heldout_share_of_tokens=held, min_count=MIN_COUNT, purity=PURITY,
                n_tokens={L: tot[L] for L in LANGS})
    return dict(S=S, F=F, diag=diag)


def to_tensors(sets, device):
    import torch
    return {r: {L: torch.tensor(sets[r][L], dtype=torch.long, device=device) for L in READ} for r in ("S", "F")}


def class_logmass(lg, idx):
    """lg [B, V] float32 logits -> [B, 6] log class mass: S fr, de, en, F fr, de, en (log-softmax mass)."""
    import torch
    lz = torch.logsumexp(lg, -1)
    outs = []
    for r in ("S", "F"):
        for L in READ:
            outs.append(torch.logsumexp(lg[:, idx[r][L]], -1) - lz)
    return torch.stack(outs, -1)


def class_margin_logits(lg, idx_d, idx_h):
    """differentiable M = log sum_{D} p - log sum_{H} p from raw logits (the normaliser cancels)."""
    import torch
    return torch.logsumexp(lg[:, idx_d], -1) - torch.logsumexp(lg[:, idx_h], -1)


if __name__ == "__main__":
    # self-test (tokenizer only): python hybridmem/language_classes.py MODEL_ID ; prints sizes, held-out shares, and a sample of each class
    import json
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(sys.argv[1])
    r = build(tok)
    print(json.dumps(r["diag"], indent=1))
    for L in READ:
        print(L, "S sample", [tok.decode([v]) for v in r["S"][L][:: max(1, len(r["S"][L]) // 25)]][:25])
        print(L, "F sample", [tok.decode([v]) for v in r["F"][L][:25]])
    ok = all(r["diag"]["heldout_share_of_tokens"][f"S:{L}"][L] >= 0.30 for L in READ) and all(
        r["diag"]["heldout_share_of_tokens"][f"S:{L}"][X] <= 0.05 for L in READ for X in READ if X != L)
    print("PASS" if ok else "FAIL", "(S sets: own-class share >= 0.30 and cross-class share <= 0.05 on the held-out SIB test split)")
