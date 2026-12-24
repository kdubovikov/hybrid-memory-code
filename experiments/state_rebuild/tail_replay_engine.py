"""NLB-30 library: model loading (project fla path), hidden capture, group-wise Tail-Replay / K128 / HT5 state reconstruction, state edits, batched greedy generation.
Cluster only.  Plumbing: hybridmem.hybrid_cache / hybridmem.state_swap (copied unchanged); cache edits as in pub44_h2h_main."""
from __future__ import annotations
import copy, math, sys, time
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
from hybridmem import hybrid_cache as L          # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache   # noqa: E402

torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


class Engine:
    def __init__(self, name: str, precision: str = "fp32", dev: str = "cuda"):
        self.name, self.dev, self.precision = name, dev, precision
        self.fam = L.family(name)
        L.install(self.fam, "fla")
        self.tok = AutoTokenizer.from_pretrained(name)
        dt = torch.float32 if precision == "fp32" else torch.bfloat16
        self.m = AutoModelForCausalLM.from_pretrained(name, dtype=dt).to(dev).eval()
        self.cfg = getattr(self.m.config, "text_config", self.m.config)
        self.types = list(self.cfg.layer_types)
        self.lin = L.lin_layers(self.m)
        self.full = [i for i, t in enumerate(self.types) if t == "full_attention"]
        self.layers = None
        for n, mod in self.m.named_modules():
            if isinstance(mod, torch.nn.ModuleList) and len(mod) == len(self.types):
                self.layers = mod
        assert self.layers is not None
        # groups: ('emb', leading linear layers) then (full layer f, linear layers following f up to the next full layer)
        self.groups = []
        lead = [i for i in range(self.full[0])]
        if lead:
            self.groups.append(("emb", lead))
        for gi, f in enumerate(self.full):
            nxt = self.full[gi + 1] if gi + 1 < len(self.full) else len(self.types)
            lins = [i for i in range(f + 1, nxt) if self.types[i] == "linear_attention"]
            if lins:
                self.groups.append((f, lins))
        self.eos = {self.tok.eos_token_id}
        for t in ("<|im_end|>", "<|endoftext|>"):
            i = self.tok.convert_tokens_to_ids(t)
            if i is not None and i != self.tok.unk_token_id:
                self.eos.add(i)
        self.n_attn_kv_bytes_per_tok = self._kv_bytes_per_token()

    def _kv_bytes_per_token(self):
        c = self.cfg
        hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        nb = 4 if self.precision == "fp32" else 2
        return len(self.full) * 2 * c.num_key_value_heads * hd * nb

    # ------------------------------------------------------------------------------------------------ prefill with capture
    def prefill(self, ids: list[int], n_head: int, kmax: int):
        """B=1 prefill of the whole prefix.  Captures, for every group source (embeddings; output of each full-attention layer that has following linear layers),
        the hidden states of the first n_head positions and of the last kmax positions (kmax = b for the identity check)."""
        b = len(ids)
        x = torch.tensor([ids], device=self.dev)
        cap, hooks = {}, []

        def mk(key):
            def hk(mod, inp, out):
                o = out[0] if isinstance(out, tuple) else out
                cap[key] = dict(head=o[:, :n_head].clone(), tail=o[:, b - kmax:].clone())
            return hk
        hooks.append(self.m.get_input_embeddings().register_forward_hook(mk("emb")))
        for key, _ in self.groups:
            if key != "emb":
                hooks.append(self.layers[key].register_forward_hook(mk(key)))
        try:
            o = self.m(input_ids=x, use_cache=True, logits_to_keep=1)
        finally:
            for h in hooks:
                h.remove()
        return dict(cache=o.past_key_values, cap=cap, b=b, n_head=n_head, kmax=kmax, logits=o.logits[:, -1].float())

    # ------------------------------------------------------------------------------------------------ replay
    def _slice(self, P, key, a, c):
        cp = P["cap"][key]
        if c <= P["n_head"]:
            return cp["head"][:, a:c]
        o = P["b"] - P["kmax"]
        assert a >= o, (a, o)
        return cp["tail"][:, a - o:c - o]

    def replay(self, P, spans):
        """Replay: zero state and conv at the first span start, run every group's linear layers over the cached group-input hiddens of the spans
        (spans concatenated in order = contiguous for the layers).  Returns {layer: (S [1,H,dk,dv], conv [1,C,K])}."""
        rc = DynamicCache(config=self.cfg)
        for key, lins in self.groups:
            h = torch.cat([self._slice(P, key, a, c) for a, c in spans], dim=1)
            for l in lins:
                h = self.layers[l](h, position_embeddings=None, attention_mask=None, past_key_values=rc)
        return {l: (L.S_of(rc, l).clone(), L.C_of(rc, l).clone()) for l in self.lin}

    @staticmethod
    def states_of(cache, lins):
        return {l: (L.S_of(cache, l).clone(), L.C_of(cache, l).clone()) for l in lins}

    def zero_states(self, P):
        return {l: (torch.zeros_like(L.S_of(P["cache"], l)), torch.zeros_like(L.C_of(P["cache"], l))) for l in self.lin}

    # ------------------------------------------------------------------------------------------------ cache rows
    def expand(self, cache, n):
        c = copy.deepcopy(cache)
        for i, ly in enumerate(c.layers):
            if hasattr(ly, "recurrent_states"):
                for d in (ly.recurrent_states, ly.conv_states):
                    for k in list(d):
                        if d[k] is not None:
                            d[k] = d[k].repeat_interleave(n, dim=0)
            elif getattr(ly, "keys", None) is not None and ly.keys.numel():
                ly.keys = ly.keys.repeat_interleave(n, dim=0)
                ly.values = ly.values.repeat_interleave(n, dim=0)
        return c

    def set_rows(self, cache, states_per_row):
        """states_per_row[r] = None (leave host state) or {layer: (S, conv)}."""
        for r, st in enumerate(states_per_row):
            if st is None:
                continue
            for l in self.lin:
                S, C = st[l]
                L.S_of(cache, l)[r] = S[0].to(L.S_of(cache, l).dtype)
                L.C_of(cache, l)[r] = C[0].to(L.C_of(cache, l).dtype)

    # ------------------------------------------------------------------------------------------------ generation
    def feed(self, ids, cache, last):
        B, n = ids.shape
        pos = last[:, None] + 1 + torch.arange(n, device=self.dev)[None]
        o = self.m(input_ids=ids, past_key_values=cache, position_ids=pos, use_cache=True, logits_to_keep=1)
        return o.logits[:, -1].float(), o.past_key_values, last + n

    def generate(self, P, q_ids: list[int], states_per_row, max_new: int, want_first_logits=False):
        """One batch: rows = arms.  Cache = host KV (exact, all prefix tokens) with the linear states of each row set from states_per_row; the question segment is
        processed normally from b; greedy decoding up to max_new tokens.  Returns list of (text, hit_eos, n_tokens) and the first-step logits [B, V] if asked."""
        B = len(states_per_row)
        cache = self.expand(P["cache"], B)
        self.set_rows(cache, states_per_row)
        last = torch.full((B,), P["b"] - 1, device=self.dev, dtype=torch.long)
        ids = torch.tensor([q_ids], device=self.dev).expand(B, -1)
        lg, cache, last = self.feed(ids, cache, last)
        first = lg.clone() if want_first_logits else None
        cur = lg.argmax(-1)
        toks = [[] for _ in range(B)]
        done = torch.zeros(B, dtype=torch.bool, device=self.dev)
        hit = [False] * B
        for step in range(max_new):
            cl = cur.tolist()
            dl = done.tolist()
            for r in range(B):
                if not dl[r]:
                    toks[r].append(cl[r])
                    if cl[r] in self.eos:
                        hit[r] = True
            for e in self.eos:
                done |= cur == e
            if bool(done.all()):
                break
            lg, cache, last = self.feed(cur[:, None], cache, last)
            cur = lg.argmax(-1)
        out = []
        for r in range(B):
            t = toks[r]
            cut = next((k for k, v in enumerate(t) if v in self.eos), len(t))
            out.append((self.tok.decode(t[:cut], skip_special_tokens=True), hit[r], cut))
        del cache
        return out, first

    def row_chunk(self, b, n_rows, host_copies=1, reserve=5e9):
        """how many arm rows fit next to the already held caches (free GPU memory after the model and the host KV)"""
        free = torch.cuda.mem_get_info()[0]
        per_row = self.n_attn_kv_bytes_per_tok * (b + 120)
        return max(1, min(n_rows, int((free - reserve) // per_row)))
