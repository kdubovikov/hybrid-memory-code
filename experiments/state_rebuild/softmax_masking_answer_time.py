"""NLB-132 POST-HOC addendum (not part of the registered frozen set; exploratory E1 / E2): RelayEngineQM adds
 * block_kv(k_from, k_to): context manager for GENERATION (cached decoding): in every full-attention layer the queries of the fed tokens (question, then each generated token) cannot attend to the cached keys in [k_from, k_to)
   (explicit boolean mask of shape [1, 1, q, past + q], causal alignment; same for all rows of a batch);
 * capture_dm(): residual capture (RelayEngine.capture) inside the DM block of the prefill.
Cluster only."""
import contextlib, sys
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent
from softmax_masking import RelayEngine      # noqa: E402


class RelayEngineQM(RelayEngine):
    @contextlib.contextmanager
    def block_kv(self, k_from: int, k_to: int):
        calls = {"n": 0}

        def pre(mod, args, kwargs):
            kwargs = dict(kwargs)
            h = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            cache = kwargs["past_key_values"]
            past = int(cache.get_seq_length(mod.layer_idx))
            q = h.shape[1]
            k = past + q
            m = torch.arange(k, device=h.device)[None, :] <= (past + torch.arange(q, device=h.device))[:, None]
            m[:, k_from:min(k_to, k)] = False
            kwargs["attention_mask"] = m[None, None]
            calls["n"] += 1
            return args, kwargs
        hooks = [self.layers[i].self_attn.register_forward_pre_hook(pre, with_kwargs=True) for i in self.full]
        try:
            yield calls
        finally:
            for h in hooks:
                h.remove()

    def capture_dm(self, ids, positions, n_sys):
        with self.block(len(ids), n_sys, 0, n_sys):
            return self.capture(ids, positions)
