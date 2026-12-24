"""NLB-81 library: replay-anchor policies on top of the frozen NLB-30 engine (tail_replay_engine.Engine, unchanged).
New here: whole-prefix hidden capture + GDN gate capture in one FULL prefill (RPEngine.prefill_rp), per-group span lists (replay_pg), the GATE scorer / window selection,
PAGE geometry, random windows, span normalisation, and the policy table.  Cluster only (imports torch / transformers through tail_replay_engine)."""
from __future__ import annotations
import math, sys, hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
from tail_replay_engine import Engine, L        # noqa: E402,F401  (L = hybridmem.hybrid_cache plumbing)
from transformers import DynamicCache  # noqa: E402

WIN = 8                 # GATE5 / random window length (tokens)
RAND_SEED = 20261219


def norm_spans(spans):
    """sorted union of half-open spans, empty ones dropped (overlaps merged, adjacent kept separate-equivalent: concatenation is identical)"""
    s = sorted((int(a), int(b)) for a, b in spans if b > a)
    out = []
    for a, b in s:
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def n_tok(spans):
    return sum(b - a for a, b in spans)


def page_spans(b, n):
    """the n most recent positions p < b with p mod 64 in {60..63} (SuffixReplay / CrossReplay page geometry), as sorted contiguous runs"""
    pos = []
    p = b - 1
    while len(pos) < n and p >= 0:
        if p % 64 >= 60:
            pos.append(p)
        p -= 1
    pos = sorted(pos)
    return norm_spans([(q, q + 1) for q in pos])


def rand_windows(hi, n_win, seed_key: str):
    """n_win disjoint WIN-token windows at random positions inside [0, hi), seeded by the context id (one draw per context)"""
    seed = int(hashlib.sha256(seed_key.encode()).hexdigest()[:12], 16)
    rng = np.random.default_rng([RAND_SEED, seed % (2 ** 31)])
    chosen = []
    tries = 0
    while len(chosen) < n_win and tries < 100000:
        a = int(rng.integers(0, hi - WIN + 1))
        if all(abs(a - c) >= WIN for c in chosen):
            chosen.append(a)
        tries += 1
    return norm_spans([(a, a + WIN) for a in chosen])


def windows_from_scores(score: torch.Tensor, n_win: int):
    """greedy: pick the argmax position as a window centre, window [p-4, p+4) clipped into [0, hi); suppress centres within WIN-1 of a chosen one"""
    hi = score.shape[0]
    sc = score.clone()
    spans = []
    for _ in range(n_win):
        p = int(sc.argmax())
        if not torch.isfinite(sc[p]):
            break
        a = min(max(p - WIN // 2, 0), hi - WIN)
        spans.append((a, a + WIN))
        sc[max(p - WIN + 1, 0):p + WIN] = -float("inf")
        sc[max(a - WIN + 1, 0):a + 2 * WIN] = -float("inf")
    return norm_spans(spans)


class RPEngine(Engine):
    # ------------------------------------------------------------------------------------------------ gates
    def _gate_modules(self):
        return {l: self.layers[l].linear_attn for l in self.lin}

    @staticmethod
    def gates_from_ab(mod, a, b):
        """model's own formulas (Qwen3_5GatedDeltaNet.forward): beta = sigmoid(b), g = -exp(A_log) * softplus(a + dt_bias).  a, b: [1, T, Hv].  Returns g [T,Hv] (fp32), logbeta [T,Hv] (fp32)"""
        g = -mod.A_log.float().exp() * F.softplus(a.float() + mod.dt_bias.float())
        return g[0], F.logsigmoid(b.float())[0]

    def prefill_rp(self, ids: list[int], gates=True):
        """B=1 prefill of the whole prefix; captures the cached group-input hiddens at ALL positions (kmax = b) and, per linear layer, the cumulative gate sum G (fp64) and log beta (fp32)."""
        b = len(ids)
        x = torch.tensor([ids], device=self.dev)
        cap, hooks, gt, tmp = {}, [], {}, {}

        def mk(key):
            def hk(mod, inp, out):
                o = out[0] if isinstance(out, tuple) else out
                cap[key] = dict(head=o[:, :0], tail=o.clone())
            return hk
        hooks.append(self.m.get_input_embeddings().register_forward_hook(mk("emb")))
        for key, _ in self.groups:
            if key != "emb":
                hooks.append(self.layers[key].register_forward_hook(mk(key)))
        if gates:
            for l, mod in self._gate_modules().items():
                def hb(m, i, o, l=l):
                    tmp[l] = o
                def ha(m, i, o, l=l, mod=mod):
                    g, lb = self.gates_from_ab(mod, o, tmp.pop(l))
                    gt[l] = (torch.cumsum(g.double(), 0), lb)
                hooks.append(mod.in_proj_b.register_forward_hook(hb))
                hooks.append(mod.in_proj_a.register_forward_hook(ha))
        try:
            o = self.m(input_ids=x, use_cache=True, logits_to_keep=1)
        finally:
            for h in hooks:
                h.remove()
        return dict(cache=o.past_key_values, cap=cap, b=b, n_head=0, kmax=b, logits=o.logits[:, -1].float(), gates=gt)

    # ------------------------------------------------------------------------------------------------ replay with per-group span lists
    def replay_pg(self, P, spec):
        """spec: list of spans (applied to every group) or {group_key: spans}.  Replay = zero state at the first span start; spans concatenated in order."""
        rc = DynamicCache(config=self.cfg)
        for key, lins in self.groups:
            spans = spec[key] if isinstance(spec, dict) else spec
            h = torch.cat([self._slice(P, key, a, c) for a, c in spans], dim=1)
            for l in lins:
                h = self.layers[l](h, position_embeddings=None, attention_mask=None, past_key_values=rc)
        return {l: (L.S_of(rc, l).clone(), L.C_of(rc, l).clone()) for l in self.lin}

    # ------------------------------------------------------------------------------------------------ GATE5 scoring
    def gate_scores(self, P, key, hi):
        """per position s < hi: max over the group's linear layers and heads of  log beta_s + sum_{t=s+1}^{b-1} g_t   (log of beta_s * exp(sum g), the write's survival to b ignoring the delta-rule erase)"""
        b = P["b"]
        best = None
        for l in dict(self.groups)[key]:
            G, lb = P["gates"][l]
            surv = (G[b - 1][None, :] - G).float()          # [T, Hv]: sum of g over s+1 .. b-1
            sc = (lb + surv)[:hi].max(dim=1).values
            best = sc if best is None else torch.maximum(best, sc)
        return best

    def gate_windows(self, P, n_win, hi):
        """per group: top-score 8-token windows inside [0, hi)"""
        return {key: windows_from_scores(self.gate_scores(P, key, hi), n_win) for key, _ in self.groups}


def policies(E: RPEngine, P, c, with_groups=False):
    """Replay specs for one context.  Returns (spec_by_arm, info).  spec: None = FULL, 'ZERO', list of spans (all groups) or {group: spans}."""
    b = P["b"]
    k5 = math.ceil(0.05 * b)
    tail = [(b - k5, b)]
    sp = c["spans"]
    role = norm_spans([tuple(r) for r in sp["role"]])
    instr = tuple(sp["instr"])
    role_tail = norm_spans(role + tail)
    total = n_tok(role_tail)                    # ROLE5's replayed tokens (= the budget of the matched arms)
    extra = total - k5
    n_win = max(1, int(round(extra / WIN)))
    hi = b - k5
    spec = {"FULL": None, "ZERO": "ZERO", "TR5": tail,
            "TRM": [(b - total, b)],
            "PAGE128": page_spans(b, 128), "PAGEM": page_spans(b, total),
            "ROLE5": role_tail, "ORACLE": norm_spans([instr] + tail)}
    spec["RAND"] = norm_spans(rand_windows(hi, n_win, c["cid"]) + tail)
    gw = E.gate_windows(P, n_win, hi)
    spec["GATE5"] = {k: norm_spans(w + tail) for k, w in gw.items()}
    if with_groups:
        for gi, (key, _) in enumerate(E.groups):
            spec[f"G{gi + 1}"] = {k: (norm_spans([instr] + tail) if k == key else tail) for k, _ in E.groups}
    # replay size and coverage of the instruction span
    I = set(range(instr[0], instr[1]))

    def cover(spans):
        s = set()
        for a, e in spans:
            s.update(range(a, e))
        return len(I & s) / max(len(I), 1)
    info = dict(b=b, k5=k5, total=total, extra=extra, n_win=n_win, instr_len=len(I), role_len=n_tok(role))
    toks, cov = {}, {}
    for name, sp_ in spec.items():
        if sp_ is None or sp_ == "ZERO":
            continue
        if isinstance(sp_, dict):
            per = {str(k): n_tok(v) for k, v in sp_.items()}
            toks[name] = per
            cov[name] = {str(k): round(cover(v), 4) for k, v in sp_.items()}
        else:
            toks[name] = n_tok(sp_)
            cov[name] = round(cover(sp_), 4)
    info["tokens"], info["cover"] = toks, cov
    return spec, info
