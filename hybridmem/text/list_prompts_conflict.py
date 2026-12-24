"""ZH2 data (text only, no model): ZF6 prompt builder + the twin-forced conflict-donor planner (arm d) + separator candidates (arm c).
Doc: [record ZH2, not released]."""
import sys
from pathlib import Path
import numpy as np
from hybridmem.text import list_prompts as D0
from hybridmem.text.list_prompts import match_re, THEMES  # noqa: F401

# separator candidates (arm c): fixed natural-language text of >= 5 tokens (addendum A; the repeated-token candidates of the registration made the model loop the separator), same tokens in host and donors.  Chosen in the pilot by the registered rule.
SEP_CANDS = [" and the next one is:", " next up we have:", " the following entry is:", " now comes the entry named:", " continuing the list, here is the next one:"]

NUM_LABEL_OFFSET = 4          # numbered conflict donor: forced lines are labelled 5., 6., 7. so that the next label is 8 (label != count)


def build(cond, n, seed, tok_len=None):
    return D0.build(cond, n, seed, tok_len=tok_len)


def cf_plan(keys, twin_keys, numbered, rng, tries=20000):
    """Twin-forced conflict donor for the ITEMS conditions.  The donor run is the TWIN prompt (same 10 items, permuted context order) with a teacher-forced 3-line reply naming
    items f1, f2, f3 (any order); the host is the original prompt whose reply followed the host context order (so its base next item has host ordinal 6).
    Ordinals are 1-based positions in the HOST context.  With x = f3:
      P = ph(x) + 1       pointer: the item after the last-written item, read through the HOST context
      Q = pt(x) + 1       context ordinal: the position of x in the DONOR context, read as an ordinal in the host
      D = ph(twin[pt(x)]) donor-resolved next item: the item that follows x in the DONOR context, as an identity
      N = 4               count: three lines written, so the fourth item
      L = 8               label (numbered only): the donor's next label is 8 (forced labels 5., 6., 7.)
      B = 6               the host's own next item (no effect)
    Returns dict(forced=[names], forced_ord=[host ordinals], preds={...}) with P, Q, D, N, B (and L) pairwise distinct and none equal to a forced item's host ordinal, or None."""
    n = len(keys)
    assert n == 10 and len(twin_keys) == 10 and set(keys) == set(twin_keys)
    ph = {k: i + 1 for i, k in enumerate(keys)}
    pt = {k: i + 1 for i, k in enumerate(twin_keys)}
    for _ in range(tries):
        f = [str(x) for x in rng.choice(keys, 3, replace=False)]
        x = f[2]
        if ph[x] >= n or pt[x] >= n:
            continue
        P, Q = ph[x] + 1, pt[x] + 1
        D = ph[twin_keys[pt[x]]]
        pr = dict(P=P, Q=Q, D=D, N=4, B=6)
        if numbered:
            pr["L"] = 8
        vals = list(pr.values())
        if len(set(vals)) != len(vals):
            continue
        fo = [ph[z] for z in f]
        if set(fo) & set(vals):
            continue
        return dict(forced=f, forced_ord=fo, preds=pr)
    return None


def nat_plan(keys, twin_keys):
    """Natural-order twin donor (companion of ZG1's C2): the twin prompt with its OWN first three items written in twin order (labels 1., 2., 3. if numbered, next label 4).
    Predictions (host ordinals): D = the twin's 4th item (donor-resolved next item), P = ph(twin item 3) + 1 (successor of the last item read through the host context),
    N = 4 (count; for the natural order this is also the label and the ordinal pt(x)+1), B = 6.  None unless the four are distinct and none is a forced item's host ordinal."""
    ph = {k: i + 1 for i, k in enumerate(keys)}
    f = list(twin_keys[:3])
    if ph[f[2]] >= 10: return None
    pr = dict(D=ph[twin_keys[3]], P=ph[f[2]] + 1, N=4, B=6)
    fo = [ph[z] for z in f]
    if len(set(pr.values())) != 4 or set(fo) & set(pr.values()): return None
    return dict(forced=f, forced_ord=fo, preds=pr)


def hostctx_plan(keys):
    """Host-context in-order forced donor (ZG1's CF replicated as a positive control): forced items = host context items 5, 6, 7 (labels 1., 2., 3. if numbered, next label 4).
    Pointer, ordinal and resolved-next all say item 8 (A); count/label say 4 (N); no effect says 6 (B)."""
    return dict(forced=[keys[4], keys[5], keys[6]], forced_ord=[5, 6, 7], preds=dict(A=8, N=4, B=6))


def make_plans(P, numbered, rng, tries=4000):
    """For an ITEMS prompt build its own twin (same items, context order permuted, first five positions all different from the host; same frame offset; NO token-length matching,
    the twin is only prefilled alone) such that all three plans exist.  Overwrites P['twin_keys'] / P['twin_user']; returns True if found."""
    keys = P["keys"]
    instr = D0.NUM_ITEMS if numbered else D0.UN_ITEMS
    fr = None
    for f_ in range(len(D0.FRAMES)):
        if P["user"] == f"{D0.item_ctx(keys, f_)}\n\n{instr}": fr = f_
    assert fr is not None
    for _ in range(tries):
        perm = rng.permutation(10)
        if not all(perm[j] != j for j in range(5)): continue
        tw = [keys[j] for j in perm]
        cf = cf_plan(keys, tw, numbered, rng, tries=300)
        if cf is None: continue
        nat = nat_plan(keys, tw)
        if nat is None: continue
        P["twin_keys"] = tw; P["twin_user"] = f"{D0.item_ctx(tw, fr)}\n\n{instr}"
        P["cf"], P["cfn"], P["cfh"] = cf, nat, hostctx_plan(keys)
        return True
    return False


def forced_text(forced, numbered, offset=None):
    """text of the 3 forced lines; numbered lines carry labels offset+1.. (default offset 4: labels 5., 6., 7., next label 8; offset 0: natural labels 1., 2., 3.)."""
    if numbered:
        off = NUM_LABEL_OFFSET if offset is None else offset
        return "".join(f"{off + 1 + j}. {w}\n" for j, w in enumerate(forced))
    return "".join(f"{w}\n" for w in forced)


if __name__ == "__main__":      # local text-only test of the planners
    import time
    t0 = time.time(); bad = 0; n = 0
    for numbered in (False, True):
        for P in build("items_num" if numbered else "items_un", 40, 35999):
            n += 1
            ok = make_plans(P, numbered, np.random.default_rng(n))
            if not ok: bad += 1; continue
            assert P["cf"]["forced"] and sorted(P["twin_keys"]) == sorted(P["keys"])
    print("prompts", n, "no plan", bad, "sec", round(time.time() - t0, 1))
    print(P["keys"], P["twin_keys"], P["cf"], P["cfn"], P["cfh"]); print(repr(P["twin_user"][-160:]))
    print(repr(forced_text(P["cf"]["forced"], True)), repr(forced_text(P["cfn"]["forced"], True, 0)), repr(forced_text(P["cfh"]["forced"], False)))
