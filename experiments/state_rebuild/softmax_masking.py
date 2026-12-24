"""NLB-132 engine additions over the frozen ScaleEngine (prefill, replay, generate are the frozen code, unchanged):
 * block(): context manager that makes every full-attention layer of a PREFILL use an explicit boolean mask in which queries at positions >= q_from cannot attend to keys in [k_from, k_to)
   (causal otherwise).  Used for FULL-DM (queries at document positions cannot see the system-prompt positions), TR5-DM (TR5 over the hiddens of that prefill) and the random-span control RM.
   An empty block (k_to <= k_from) still routes through the explicit mask: the identity gate compares it with the plain causal path.  Linear-attention layers are untouched.
 * capture(): residual stream after the embedding and after every decoder layer at given positions of a FULL prefill (no cache).
Cluster only."""
from __future__ import annotations
import contextlib, sys
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent
from tail_replay_engine_large import ScaleEngine      # noqa: E402


class RelayEngine(ScaleEngine):
    @contextlib.contextmanager
    def block(self, b: int, q_from: int, k_from: int, k_to: int):
        mask = torch.ones(b, b, dtype=torch.bool, device=self.dev).tril_()
        if k_to > k_from:
            mask[q_from:, k_from:k_to] = False
        mask = mask[None, None]
        calls = {"n": 0}

        def pre(mod, args, kwargs):
            kwargs = dict(kwargs)
            kwargs["attention_mask"] = mask
            calls["n"] += 1
            return args, kwargs
        hooks = [self.layers[i].self_attn.register_forward_pre_hook(pre, with_kwargs=True) for i in self.full]
        self.last_block_calls = calls
        try:
            yield calls
        finally:
            for h in hooks:
                h.remove()
            del mask

    def capture(self, ids: list[int], positions: list[int]):
        """returns float32 CPU tensor [n_layers + 1, len(positions), d]: index 0 = embedding output, index l + 1 = output of decoder layer l"""
        x = torch.tensor([ids], device=self.dev)
        pos = torch.tensor(positions, device=self.dev)
        outs, hooks = {}, []

        def mk(key):
            def hk(mod, inp, out):
                o = out[0] if isinstance(out, tuple) else out
                outs[key] = o[0].index_select(0, pos).float().cpu()
            return hk
        hooks.append(self.m.get_input_embeddings().register_forward_hook(mk(0)))
        for i in range(len(self.types)):
            hooks.append(self.layers[i].register_forward_hook(mk(i + 1)))
        try:
            self.m(input_ids=x, use_cache=False, logits_to_keep=1)
        finally:
            for h in hooks:
                h.remove()
        return torch.stack([outs[k] for k in range(len(self.types) + 1)])
