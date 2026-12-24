"""Rebuild every table of the linear-attention / hybrid TMLR paper from the saved analysis JSONs (no model, numpy-free; stdlib only).
  python scripts/make_tables.py [--out results/tables]      -> one markdown file per table + INDEX.md (source files with sizes and md5, so a table can be traced and a stale one detected)
A table whose source is missing is written as 'MISSING SOURCE ...' (never silently skipped).  Inputs are the `an_scored.json`-style outputs of the registered analyses; nothing is recomputed from raw rows here
(independent recomputations of some tables: experiments/open_weight/audits/).  Numbers are copied, not rounded beyond 2-3 digits."""
import argparse, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = {}


def load(rel):
    p = ROOT / rel
    if not p.exists():
        return None
    SRC[rel] = (p.stat().st_size, hashlib.md5(p.read_bytes()).hexdigest()[:10])
    return json.loads(p.read_text())


def md(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def f(x, d=2):
    return "na" if x is None else (f"{x:.{d}f}" if isinstance(x, (int, float)) else str(x))


def missing(*rels):
    return "MISSING SOURCE: " + ", ".join(rels)


# ---------------------------------------------------------------------------------------------------------------- Pillar 1
def t_ladders():
    zj3, zk4, zl3 = load("results/masked_state_swap_pilot/an_scored.json"), load("results/masked_state_swap_deltarule/an_scored.json"), load("results/masked_state_swap_diagonal/an_scored.json")
    if not (zj3 and zk4 and zl3):
        return missing("zj3", "zk4", "zl3")
    rows = []
    s = zk4["summary"]
    for fam, nm in (("gdn", "GDN (m-a-p 1.3B; ZK4 draws, ZJ3 pooled 0.63 / 0.39 / 0.19 / 0.11)"), ("dn", "DeltaNet (m-a-p 1.3B)")):
        r, ci = s[fam]["R_pooled"], s[fam]["R_pooled_ci"]
        rows.append([nm, "ZK4", *[f"{f(r[k])} [{f(ci[k][0])}, {f(ci[k][1])}]" for k in ("1", "2", "4", "8")], s[fam]["facts"]])
    for fam, nm in (("gla", "GLA"), ("hgrn", "HGRN2"), ("ret", "RetNet")):
        d = zl3["families"][fam]; r, ci = d["R_pooled"], d["R_pooled_ci"]
        rows.append([nm + " (m-a-p 1.3B)", "ZL3", *[f"{f(r[k])} [{f(ci[k][0])}, {f(ci[k][1])}]" for k in ("1", "2", "4", "8")], d["facts"]])
    return ("**Usable keyed-fact content of the state (fact hidden from softmax layers) as a fraction of the pure model's, by number of softmax layers (of 24); pooled over two draws, 95 % CI.**\n\n"
            + md(["ladder", "thread", "1", "2", "4", "8", "label"], rows)
            + "\n\nCount and placement are confounded in every released ladder; one training run per rung; one lab.")


def t_decodability():
    a, c = load("results/answer_probe/an_scored.json"), load("results/answer_probe_draw3/an_zp4c.json")
    if not a:
        return missing("zp4")
    rows = []
    for lad, tag8, nm in (("gdn", "h31", "GDN"), ("dn", "d31", "DeltaNet")):
        for d in ("A", "B"):
            r = a[lad]["draws"][d]["rungs"][tag8]
            rows.append([nm, d, f(r["rho_ans_hid_raw"]["point"], 3), f"[{f(r['rho_ans_hid_raw']['ci'][0])}, {f(r['rho_ans_hid_raw']['ci'][1])}]", f(r["R_U_hid"]["point"], 3), r["label"]])
    if c:
        r = c["draw_C"]["rungs"]["h31"]
        rows.append(["GDN", "C (Stage 1)", f(r["rho_ans_hid_raw"]["point"], 3), f"[{f(r['rho_ans_hid_raw']['ci'][0])}, {f(r['rho_ans_hid_raw']['ci'][1])}]", f(r["R_U_hid"]["point"], 3), r["label"]])
    extra = f"\n\nGDN ladder three-draw verdict: registered rule `DRAW-DEPENDENT`, majority `{c['majority_label']}`, pooled mean rho = {f(c['pooled_mean_rho8'])}." if c else ""
    return "**Answer decodable from the linear layers' summed read output at 8 softmax layers: rho_ANS(8) = z(rung 8) / z(pure), and the usable effect R_U(8).**\n\n" + md(["ladder", "draw", "rho_ANS(8)", "95 % CI", "R_U(8)", "label"], rows) + extra


# ---------------------------------------------------------------------------------------------------------------- Pillar 2
def t_poles():
    o = load("results/first_token_routing/an_scored.json")
    if not o:
        return missing("zo1")
    rows = []
    for m in ("olmo_base", "olmo_sft", "q4_base", "q4_chat", "q9_chat"):
        for typ, nm in (("fact_L", "copy: fact on one line"), ("name_S", "copy: name in every sentence"), ("format_L", "copy: format of one demonstration"), ("lang_S", "language of the whole passage")):
            cs = [o["cells"].get(f"{m}.d{d}", {}).get(typ) for d in (1, 2)]
            if all(cs):
                rows.append([m, nm, " / ".join(f(c["c_sub"]) for c in cs), " / ".join(f(c["c_kv"]) for c in cs), " / ".join(f(c["c_randn"]) for c in cs)])
    return ("**Carrier of a copied token and of the language of the passage: share carried by the state (c_S, state replaced) and by attention (c_kv, masked), with the norm-matched random-state control; draw 1 / draw 2.**\n\n"
            + md(["model", "content", "c_S", "c_kv", "c_randn"], rows) + f"\n\nRegistered verdict string of ZO1: `{o['verdict']}` (a coin flip under resampling; the poles rest on delta_copy and the language cells).")


def t_zp2():
    a = load("results/intermediate_properties/an_scored.json")
    if not a:
        return missing("zp2")
    models = ["olmo_base", "olmo_sft", "q4_base", "q4_chat", "q9_chat"]
    arms = ["lang", "scr", "rus", "case_eff", "cnt", "sa3k", "sa3a", "topic", "reg"]
    rows = [[arm] + [a["pair"].get(f"{m}|{arm}", "-") for m in models] for arm in arms]
    return "**ZP2: pair label (both draws) of what the state carries.**\n\n" + md(["arm"] + models, rows) + "\n\nVerdicts: `" + json.dumps(a["verdicts"]) + "`"


def t_zp5():
    a = load("results/reply_token_test/an_scored.json")
    if not a:
        return missing("zp5")
    rows = [[k, v] for k, v in a["pair_labels"].items()]
    return "**ZP5: reply-span carriers (k = 16), pair labels.**\n\n" + md(["model.type", "label"], rows) + f"\n\nVerdicts: `{json.dumps(a['verdicts'])}`"


def t_zp3():
    a = load("results/repetition_test/an_scored.json")
    if not a:
        return missing("zp3")
    return "**ZP3: graded middle.**\n\nAccounts: `" + json.dumps(a["accounts"]) + "`; verdict `" + a["verdict"] + "`; pairs `" + json.dumps({m: {k: v for k, v in p.items() if k in ("REP", "LOW", "U8", "ERR")} for m, p in a["pairs"].items()}) + "`"


def t_h2h():
    a = load("results/generation_patching/an_h2h.json")
    if not a:
        return missing("h2h")
    M = ["q4_chat", "q9_chat", "olmo_sft"]
    arms = ["full", "zeroSC", "rec", "NSC", "NS", "NC", "DSC", "DS", "DC", "PSC", "rN_SC", "rN_SC03", "rN_SC01"]
    out = []
    for task, nm in (("lang", "Language"), ("pers", "Persona")):
        rows = []
        for arm in arms:
            row = [arm]
            for t in M:
                cs = [a["cells"][f"{t}|{task}|d{d}"] for d in (1, 2)]
                key = "rH" if arm == "full" else "r"
                row.append(" / ".join(f(c[key][arm]) for c in cs))
            rows.append(row)
        out.append(f"**H2H {nm}: `full` = rate of the host instruction expressed; other rows = retention r = rH(arm) / rH(full); draw 1 / draw 2.**\n\n" + md(["arm"] + M, rows))
    out.append("Registered headline strings: `" + json.dumps(a["verdicts"]) + "`")
    return "\n\n".join(out)


def t_s2():
    p, c = load("results/retrieval_and_persona/an_pers.json"), load("results/retrieval_and_persona/an_copy.json")
    out = []
    if p:
        rows = [[k, json.dumps(v)] for k, v in p["pair_labels"].items()]
        out.append("**S2 persona (strong wording, kept personas, lexicon + judges): pair labels.**\n\n" + md(["model|scorer", "labels"], rows) + "\n\nVerdicts: `" + json.dumps(p["verdicts"]) + "`")
    else:
        out.append(missing("pub45/s2/an_pers.json"))
    if c:
        rows = [[k, v] for k, v in c["pair_labels"].items()]
        out.append("**S2 copy pole: pair labels.**\n\n" + md(["model", "label"], rows) + f"\n\nVerdict `{c['verdict']}`")
        tags = list(c["pair_labels"].keys())
        arms = list(c[f"{tags[0]}|d1"]["cell"]["r"].keys())
        rows = []
        for a in arms:
            rows.append([a] + [" / ".join(f(c[f"{t}|d{d}"]["cell"]["r"].get(a)) for d in (1, 2)) + " (donor " + " / ".join(f(c[f"{t}|d{d}"]["cell"]["rD"].get(a)) for d in (1, 2)) + ")" for t in tags])
        out.append("**S2 copy pole: retention r of the dictionary value (exact match) relative to the unpatched run, draw 1 / draw 2; donor-value rate in brackets; 48 items per draw.**\n\n" + md(["arm"] + tags, rows))
    else:
        out.append(missing("pub45/s2/an_copy.json"))
    return "\n\n".join(out)


TABLES = [("T1_ladders", t_ladders), ("T2_decodability", t_decodability), ("T3_poles", t_poles), ("T4_zp2_state_carries", t_zp2), ("T5_zp5_reply_span", t_zp5), ("T6_zp3_graded_middle", t_zp3),
          ("T7_head_to_head", t_h2h), ("T8_stage2_persona_copy", t_s2)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/tables"); a = ap.parse_args()
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    idx = []
    for name, fn in TABLES:
        SRC.clear()
        try:
            text = fn()
        except Exception as e:                                           # a broken table is reported, never skipped
            text = f"ERROR while building {name}: {type(e).__name__}: {e}"
        (out / f"{name}.md").write_text(text + "\n\n<!-- sources: " + json.dumps({k: list(v) for k, v in SRC.items()}) + " -->\n")
        idx.append(f"- `{name}.md`: {'MISSING / ERROR' if text.startswith(('MISSING', 'ERROR')) or 'MISSING SOURCE' in text else 'ok'}; sources " + ", ".join(f"`{k}` ({v[0]} B, md5 {v[1]})" for k, v in SRC.items()))
    (out / "INDEX.md").write_text("# Paper tables (regenerated by scripts/make_tables.py)\n\n" + "\n".join(idx) + "\n")
    print("\n".join(idx))


if __name__ == "__main__":
    main()
