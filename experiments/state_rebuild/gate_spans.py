"""NLB-133 library: SNAP (SnapKV-style attention-vote selector), DECAY / BETA ablations, budget sweep policies, on top of the frozen NLB-81 RPEngine (span_selection, unchanged).
New here: per-full-attention-layer vote capture in the FULL prefill (forward hook on each full layer's self_attn, last OBS = 64 prefix positions as observation queries; keys from the
host KV cache, so the votes are the model's own attention restricted to the observation queries), the GATE / DECAY / BETA scorer modes, share -> window-count budgets, and the
policy table of NLB-133.  Cluster only (imports torch / transformers)."""
from __future__ import annotations
import math, sys
from pathlib import Path
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
from span_selection import RPEngine, WIN, norm_spans, n_tok, page_spans, rand_windows, windows_from_scores   # noqa: E402  (frozen NLB-81)
from hybridmem import hybrid_cache as L          # noqa: E402

OBS = 64                           # observation window (SnapKV-style): the last 64 prefix positions
POOL = 7                           # max-pool kernel over the vote vector
SHARES = {"5.5": 0.055, "6.5": 0.065, "15": 0.15}     # total replay share of the prefix (tail included); "9.1" = the ROLE5-matched total (NLB-81's budget), or 0.091 b where there is no role span
RAND_KEY = "gf133"


class GFMixin:
    """methods added to RPEngine (frozen) without editing it; mixed into the fp32 engine and the bf16 scale engine"""

    # ------------------------------------------------------------------------------------------------ SNAP votes
    def _snap_hook(self, f, b, store):
        mod = self.layers[f].self_attn
        mq = sys.modules[type(mod).__module__]

        def hk(m, args, kwargs, out):
            hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            cos, sin = kwargs["position_embeddings"]
            cache = kwargs["past_key_values"]
            W = min(OBS, b)
            hd = m.head_dim
            x = hs[:, b - W:b]
            q, gate = torch.chunk(m.q_proj(x).view(1, W, -1, hd * 2), 2, dim=-1)
            q = m.q_norm(q.reshape(1, W, -1, hd)).transpose(1, 2)                           # [1, Hq, W, hd]
            q, _ = mq.apply_rotary_pos_emb(q, q, cos[:, b - W:b], sin[:, b - W:b])
            K = cache.layers[f].keys[:, :, :b]                                              # [1, Hkv, b, hd]   (post-norm, post-rope: the cached keys)
            K = K.repeat_interleave(q.shape[1] // K.shape[1], dim=1)
            s = torch.matmul(q, K.transpose(2, 3)).float() * m.scaling                      # [1, Hq, W, b]
            pos_q = torch.arange(b - W, b, device=s.device)
            mask = torch.arange(b, device=s.device)[None, :] > pos_q[:, None]               # key later than query
            s = s.masked_fill(mask[None, None], float("-inf"))
            a = torch.softmax(s, dim=-1)
            votes = a[..., :b - W].sum(dim=(1, 2))[0]                                       # [b - W]: attention mass on positions before the window, summed over heads and queries
            store[f] = dict(votes=votes.float(), q=q)
        return mod.register_forward_hook(hk, with_kwargs=True)

    def prefill_gf(self, ids, snap=True):
        """FULL prefill (RPEngine.prefill_rp: hiddens at all positions, gate capture) plus SNAP votes per full-attention layer."""
        b = len(ids)
        store, hooks = {}, []
        if snap:
            for f in self.full:
                hooks.append(self._snap_hook(f, b, store))
        try:
            P = self.prefill_rp(ids, gates=True)
        finally:
            for h in hooks:
                h.remove()
        W = min(OBS, b)
        P["votes"] = {f: F.max_pool1d(v["votes"][None, None], POOL, stride=1, padding=POOL // 2)[0, 0] for f, v in store.items()}
        P["obs"] = W
        if snap:
            P["_snap_q"] = {f: v["q"] for f, v in store.items()}      # kept only for the gate test
        return P

    def next_full(self, key):
        """the full-attention layer that follows group `key` (key = 'emb': the first full layer; key = f: the next full layer after f)"""
        if key == "emb":
            return self.full[0]
        i = self.full.index(key)
        return self.full[i + 1] if i + 1 < len(self.full) else key

    # ------------------------------------------------------------------------------------------------ scores / windows
    def score_mode(self, P, key, hi, mode):
        """GATE: log beta_s + sum_{t>s} g_t (NLB-81); DECAY: the sum of g only; BETA: log beta only.  max over the group's linear layers and heads; positions [0, hi)."""
        b = P["b"]
        best = None
        for l in dict(self.groups)[key]:
            G, lb = P["gates"][l]
            surv = (G[b - 1][None, :] - G).float()
            sc = {"gate": lb + surv, "decay": surv, "beta": lb}[mode][:hi].max(dim=1).values
            best = sc if best is None else torch.maximum(best, sc)
        return best

    def mode_windows(self, P, n_win, hi, mode):
        return {key: windows_from_scores(self.score_mode(P, key, hi, mode), n_win) for key, _ in self.groups}

    def snap_windows(self, P, n_win, hi):
        """per group of linear layers: top-vote 8-token windows inside [0, hi), votes of the FOLLOWING full-attention layer (only positions < b enter: the votes are over the prefix)"""
        out = {}
        for key, _ in self.groups:
            v = P["votes"][self.next_full(key)]
            assert v.shape[0] == P["b"] - P["obs"]
            sc = torch.full((hi,), -float("inf"), device=v.device)
            m = min(hi, v.shape[0])
            sc[:m] = v[:m]
            out[key] = windows_from_scores(sc, n_win)
        return out


class GFEngine(GFMixin, RPEngine):
    pass


def make_scale_engine():
    """bf16 / multi-model engine: NLB-80's ScaleEngine loading + device-safe set_rows, with the NLB-81 RPEngine methods and the NLB-133 ones"""
    from tail_replay_engine_large import ScaleEngine

    class GFScaleEngine(GFMixin, RPEngine):
        __init__ = ScaleEngine.__init__
        set_rows = ScaleEngine.set_rows
    return GFScaleEngine


# ---------------------------------------------------------------------------------------------------- budgets and policy table
def n_win_for(total, k5):
    return max(1, int(round((total - k5) / WIN)))


def budgets(b, k5, role_total=None):
    """name -> n_win.  '9.1' = ROLE5-matched total when a role span exists (NLB-81's budget), else round(0.091 b)."""
    out = {}
    tot91 = role_total if role_total is not None else int(round(0.091 * b))
    out["9.1"] = n_win_for(tot91, k5)
    for k, s in SHARES.items():
        out[k] = n_win_for(int(round(s * b)), k5)
    return out


def policies_gf(E: GFEngine, P, c, cell: str):
    """Replay specs for one context.  cell: 'L8' (8K multi-turn LANG / controls), 'S30' (30K single-instruction layout), 'R' (RULER).  Returns (spec_by_arm, info).
    Budget identities (asserted): per context every GATE / SNAP / DECAY / BETA / RAND / TRM arm at a share replays exactly k5 + 8 * n_win tokens in every group (TRM: one contiguous tail of that length)."""
    b = P["b"]
    k5 = math.ceil(0.05 * b)
    tail = [(b - k5, b)]
    hi = b - k5
    sp = c.get("spans") or {}
    role = norm_spans([tuple(r) for r in sp["role"]]) if sp.get("role") else None
    role_tot = n_tok(norm_spans(role + tail)) if role else None
    nw = budgets(b, k5, role_tot)
    spec = {"FULL": None, "TR5": tail}
    realised = {}

    def add_all(nm, share):
        n = nw[share]
        tot = k5 + WIN * n
        realised[share] = tot
        spec[f"TRM{nm}"] = [(b - tot, b)]
        spec[f"GATE{nm}"] = {k: norm_spans(w + tail) for k, w in E.mode_windows(P, n, hi, "gate").items()}
        spec[f"SNAP{nm}"] = {k: norm_spans(w + tail) for k, w in E.snap_windows(P, n, hi).items()}
    shares = {"L8": ["5.5", "6.5", "9.1", "15"], "S30": ["6.5", "9.1"], "R": ["9.1"]}[cell]
    for s in shares:
        add_all(s, s)
    n91 = nw["9.1"]
    spec["RAND9.1"] = norm_spans(rand_windows(hi, n91, c["cid"] + RAND_KEY) + tail)
    if cell in ("L8", "S30", "R"):
        spec["DECAY9.1"] = {k: norm_spans(w + tail) for k, w in E.mode_windows(P, n91, hi, "decay").items()}
        spec["BETA9.1"] = {k: norm_spans(w + tail) for k, w in E.mode_windows(P, n91, hi, "beta").items()}
    instr = tuple(sp["instr"]) if sp.get("instr") else None
    if role:
        spec["ROLE5"] = norm_spans(role + tail)
    if sp.get("sys"):
        spec["HT5"] = norm_spans([tuple(sp["sys"])] + tail)
    if cell == "R":
        spec.pop("HT5", None)
    # budget assertions and info
    I = set(range(instr[0], instr[1])) if instr else set()

    def cover(spans):
        s = set()
        for a, e in spans:
            s.update(range(a, e))
        return len(I & s) / max(len(I), 1) if I else None
    toks, cov, win_body = {}, {}, {}
    for name, sp_ in spec.items():
        if sp_ is None:
            continue
        if isinstance(sp_, dict):
            per = {str(k): n_tok(v) for k, v in sp_.items()}
            toks[name] = per
            cov[name] = {str(k): (round(cover(v), 4) if I else None) for k, v in sp_.items()}
        else:
            toks[name] = n_tok(sp_)
            cov[name] = round(cover(sp_), 4) if I else None
    for nm, share in [(s, s) for s in shares] + [("9.1", "9.1")]:
        tot = realised.get(share, k5 + WIN * n91)
        for fam in ("TRM", "GATE", "SNAP"):
            key = f"{fam}{nm}"
            if key not in toks:
                continue
            v = toks[key]
            vals = list(v.values()) if isinstance(v, dict) else [v]
            assert all(x == tot for x in vals), (key, v, tot)
    for key in ("RAND9.1", "DECAY9.1", "BETA9.1"):
        if key in toks:
            v = toks[key]
            vals = list(v.values()) if isinstance(v, dict) else [v]
            assert all(x == k5 + WIN * n91 for x in vals), (key, v)
    info = dict(b=b, k5=k5, nw=nw, realised=realised, instr_len=len(I), role_total=role_tot, tokens=toks, cover=cov)
    # selection overlap (diagnostic): per group, share of SNAP windows' tokens that coincide with GATE's at 9.1
    ov = {}
    for k in spec["GATE9.1"]:
        g = set(); s_ = set()
        for a, e in spec["GATE9.1"][k]:
            g.update(range(a, e))
        for a, e in spec["SNAP9.1"][k]:
            s_.update(range(a, e))
        t = set(range(b - k5, b))
        g -= t; s_ -= t
        ov[str(k)] = round(len(g & s_) / max(len(g), 1), 4)
    info["overlap_gate_snap91"] = ov
    return spec, info
