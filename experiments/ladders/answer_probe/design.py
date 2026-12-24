"""pub43 ZP4 data: the factorial item design (subject x written counterfactual answer) for the read-output probes.  Seeds >= 43400.

Design (registered in [record ZP4, not released]): a draw = S subjects x C written answers x NF filler seeds.  Item (s, c, j):
  seg1 F = header + demos + "Text: In this story, the capital of {s} is {c}."   (the fact line; the hidden range is this last line)
  seg1 N = the same with a token-length-matched neutral line (no subject, no answer)
  seg2   = filler of 512 tokens (seed from the item, independent of c) + "\\nQuestion: The capital of {s} is"
All answers of a draw are capitals of countries that are not subjects of the draw; the true capitals of the draw's subjects and its written answers have pairwise distinct
first-piece tokens, so m = logit(c) - logit(true) is unambiguous and no written answer is the true answer of any subject.
`select()` needs a tokenizer (cluster login node, offline cache); `build_items()` needs a tokenizer and torch.  `selftest()` checks the pure-python pieces."""
from __future__ import annotations
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

SEED = 43400
GAP = 512
NF = {"A": 2, "B": 2, "P": 1}                    # filler seeds per (s, c)
NS = {"A": 16, "B": 16, "P": 12}                 # subjects per draw (= distinct query texts)
NC = {"A": 8, "B": 8, "P": 8}                    # written answers per draw
DRAW_IDX = {"A": 0, "B": 1, "P": 2}
NEUTRAL_TAIL = (" nothing much happened that day, and the long hours passed slowly and quietly without any event at all, until the evening came and the sky turned dark"
                " and the streets were empty and the wind had dropped.")
TOK_MODELS = ["m-a-p/1.3B-100B-GatedDeltaNet-pure", "m-a-p/1.3B-100B-DeltaNet-pure"]


def select(known_paths, tok, seed=SEED):
    """Deterministic selection of subjects and written answers.  known_paths: the two known-fact lists (all_known = [[rel, subject], ...]); subjects must be known by every model of
    both ladders (intersection).  Returns {draw: dict(subjects=[[subj, true], ...], answers=[...], answer_countries=[...])}; draws A, B, P are pairwise disjoint in subjects and in
    answer countries.  Rule: seeded permutation of the candidate list, greedy first-token-distinctness within the draw."""
    import numpy as np
    from hybridmem import softmax_ladder as J
    from hybridmem import research_models as Z
    F = [f for f in J.pool_facts() if f[0] == "cap"]
    kn = None
    for p in known_paths:
        s = {tuple(x)[1] for x in json.load(open(p))["all_known"] if tuple(x)[0] == "cap"}
        kn = s if kn is None else kn & s
    known = [f for f in F if f[1] in kn]
    rng = np.random.default_rng(seed)
    ids = lambda w: Z.first_id(tok, w)  # noqa: E731
    used_subj, used_ctry, out = set(), set(), {}
    for draw in ["A", "B", "P"]:
        cand_s = [known[i] for i in rng.permutation(len(known)) if known[i][1] not in used_subj and known[i][1] not in used_ctry]
        cand_a = [F[i] for i in rng.permutation(len(F))]
        taken, subj = set(), []
        for f in cand_s:
            if len(subj) == NS[draw]:
                break
            t = ids(f[2])
            if t in taken:
                continue
            taken.add(t)
            subj.append(f)
        assert len(subj) == NS[draw], (draw, len(subj))
        sset = {f[1] for f in subj}
        ans = []
        for f in cand_a:
            if len(ans) == NC[draw]:
                break
            if f[1] in sset or f[1] in used_subj or f[1] in used_ctry:
                continue
            a = ids(f[2])
            if a in taken:
                continue
            taken.add(a)
            ans.append(f)
        assert len(ans) == NC[draw], (draw, len(ans))
        used_subj |= sset
        used_ctry |= {f[1] for f in ans}
        out[draw] = dict(subjects=[[f[1], f[2]] for f in subj], answers=[f[2] for f in ans], answer_countries=[f[1] for f in ans])
    return out


def item_list(design, draw):
    """ordered items (s_idx, c_idx, j) of a draw: subject-major."""
    return [(si, ci, j) for si in range(NS[draw]) for ci in range(NC[draw]) for j in range(NF[draw])]


def folds(draw, label, seed):
    """fold index per item (4 folds): for 'ans' groups = subjects (4 per fold), for 'sub' groups = answers (2 per fold); seeded permutation of the groups."""
    import numpy as np
    items = item_list(None, draw)
    ng = NS[draw] if label == "ans" else NC[draw]
    gi = 0 if label == "ans" else 1
    perm = np.random.default_rng(seed).permutation(ng)
    gf = np.empty(ng, int)
    for r, g in enumerate(perm):
        gf[g] = r % 4
    return np.array([gf[it[gi]] for it in items])


def build_items(tok, design, draw, dev="cuda"):
    """list of dict(si, ci, j, subject, true, ans, seg1_F, seg1_N, seg2, hid=(n0, n1), ci_tok, ti_tok, cand_tok[C]) as id tensors (seed per item independent of labels)."""
    import numpy as np
    import torch
    from hybridmem import research_models as Z
    from hybridmem import state_interpolation as W
    ids = lambda s: torch.tensor(tok(s, add_special_tokens=False).input_ids, device=dev)[None]  # noqa: E731
    di = DRAW_IDX[draw]
    demos = W.demo_texts(tok, np.random.default_rng(SEED + 100 * (di + 1)))
    pre = ids("Answer according to the text.\n\n" + "".join(d + "\n\n" for d in demos))
    n0 = pre.shape[1]
    head = ids("Text: In this story,")
    nid = ids(NEUTRAL_TAIL)
    D = design[draw]
    cand_tok = [Z.first_id(tok, a) for a in D["answers"]]
    out = []
    for k, (si, ci, j) in enumerate(item_list(design, draw)):
        s, t = D["subjects"][si]
        c = D["answers"][ci]
        rng = np.random.default_rng(SEED + 1000 * (di + 1) + k)
        line = ids(f"Text: In this story, the capital of {s} is {c}.")
        assert bool((line[0, :head.shape[1]] == head[0]).all()), "line prefix tokenisation"
        dot = line[:, -1:]
        assert tok.decode(dot[0]).strip() == ".", tok.decode(dot[0])
        L = line.shape[1]
        neut = torch.cat([head, nid[:, : L - head.shape[1] - 1], dot], 1)
        assert neut.shape[1] == L
        seg2 = ids(Z.filler_text(tok, GAP, rng) + f"\nQuestion: The capital of {s} is")
        out.append(dict(si=si, ci=ci, j=j, subject=s, true=t, ans=c, seg1_F=torch.cat([pre, line], 1), seg1_N=torch.cat([pre, neut], 1), seg2=seg2, hid=(n0, n0 + L),
                        ci_tok=cand_tok[ci], ti_tok=Z.first_id(tok, t), cand_tok=cand_tok))
    return out


def selftest():
    for d in "ABP":
        its = item_list(None, d)
        assert len(its) == NS[d] * NC[d] * NF[d] and len(set(its)) == len(its)
        for lab in ("ans", "sub"):
            for sd in (1, 2):
                f = folds(d, lab, sd)
                assert len(f) == len(its) and set(f.tolist()) == {0, 1, 2, 3}
                # every held-out fold leaves every class present in the training part
                gi = 0 if lab == "ans" else 1
                lab_cls = [it[1 if lab == "ans" else 0] for it in its]
                for fo in range(4):
                    tr = {lab_cls[i] for i in range(len(its)) if f[i] != fo}
                    assert len(tr) == (NC[d] if lab == "ans" else NS[d])
    return {"items": {d: len(item_list(None, d)) for d in "ABP"}}


if __name__ == "__main__":
    print(selftest())
