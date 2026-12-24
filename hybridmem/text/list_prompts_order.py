"""ZI2 data (text only, no model): ZF6 / ZH2 prompt builders for the core conditions, plus the order conditions (reply order != context order).
Doc: [record ZI2, not released].
Core conditions: items_un, people_un, items_num, people_num (ZF6 prompts; the items conditions carry ZH2's three conflict-donor plans cf / cfn / cfh made by hybridmem.text.list_prompts_conflict.make_plans).
Order conditions (items only, 4B/9B): rev_un, rev_num (reply = context items last to first), alp_un, alp_num (reply = items in alphabetical order); `order_keys` = the reply order O, `keys` = context order."""
import sys
from pathlib import Path
import numpy as np
from hybridmem.text import list_prompts as D0
from hybridmem.text import list_prompts_conflict as D2
from hybridmem.text.list_prompts import match_re, THEMES  # noqa: F401

SEP_CANDS = D2.SEP_CANDS
forced_text = D2.forced_text
COND_IDX = {"items_un": 0, "people_un": 1, "items_num": 2, "people_num": 3, "rev_un": 4, "rev_num": 5, "alp_un": 6, "alp_num": 7}
CORE = ["items_un", "people_un", "items_num", "people_num"]
ORDER = ["rev_un", "rev_num", "alp_un", "alp_num"]

REV_UN = ("List the 10 items mentioned in the text above in reverse order, starting with the item mentioned last and ending with the item mentioned first, "
          "one per line, without numbers or bullets, and no other text.")
REV_NUM = ("List the 10 items mentioned in the text above in reverse order, starting with the item mentioned last and ending with the item mentioned first, "
           "one per line, numbered 1. to 10., and no other text.")
ALP_UN = ("List the 10 items mentioned in the text above in alphabetical order, one per line, "
          "without numbers or bullets, and no other text.")
ALP_NUM = ("List the 10 items mentioned in the text above in alphabetical order, one per line, "
           "numbered 1. to 10., and no other text.")
INSTR = {"rev_un": REV_UN, "rev_num": REV_NUM, "alp_un": ALP_UN, "alp_num": ALP_NUM}


def order_list(kind, keys):
    """reply order O for an order condition ('rev' or 'alp'), or the context order for the core conditions ('ctx')."""
    if kind == "rev":
        return list(keys)[::-1]
    if kind == "alp":
        return sorted(keys)
    return list(keys)


def build(cond, n, seed):
    """-> list of prompt dicts with keys: cond, task, numbered, theme, keys (context order), user, order_keys (reply order), kind ('ctx'|'rev'|'alp'),
    and for the items core conditions twin_keys / twin_user / cf / cfn / cfh (ZH2 plans)."""
    if cond in CORE:
        out = D0.build(cond, n, seed, tok_len=None)
        numbered = cond.endswith("num")
        rng = np.random.default_rng(seed + 7)
        for i, P in enumerate(out):
            P["kind"] = "ctx"; P["order_keys"] = list(P["keys"]); P["cf"] = P["cfn"] = P["cfh"] = None
            if P["task"] == "items":
                assert D2.make_plans(P, numbered, np.random.default_rng(seed + 7 + i)), (cond, i)
        return out
    assert cond in ORDER, cond
    kind = cond[:3]; numbered = cond.endswith("num")
    out = D0.build("items_num" if numbered else "items_un", n, seed, tok_len=None)
    old = D0.NUM_ITEMS if numbered else D0.UN_ITEMS
    for P in out:
        assert P["user"].endswith(old)
        P["user"] = P["user"][:-len(old)] + INSTR[cond]
        P["cond"] = cond; P["kind"] = kind; P["order_keys"] = order_list(kind, P["keys"])
        P["cf"] = P["cfn"] = P["cfh"] = None
        assert len(set(P["keys"])) == 10
    return out


if __name__ == "__main__":      # local text-only self test
    for cond in CORE + ORDER:
        ps = build(cond, 24, 36299 + COND_IDX[cond] * 100)
        print(cond, len(ps), ps[0]["order_keys"][:6], "plans" if ps[0]["cf"] else "-")
        if cond in ORDER:
            assert all(sorted(p["keys"]) == sorted(p["order_keys"]) for p in ps)
    print(ps[0]["user"][-300:])
