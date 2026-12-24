"""NLB-80 engine: the frozen tail_replay_engine.Engine with (a) direct-to-GPU loading, (b) optional multi-GPU placement (device_map) for the fp32 27B fallback, (c) the fla install for the
qwen3_5_moe module (Qwen3.6-35B-A3B), (d) device-safe set_rows.  Replay, prefill, generation code is the frozen Engine's, unchanged.  Cluster only."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
import torch
import tail_replay_engine as N                           # frozen module (sets TF32 off)
from hybridmem import hybrid_cache as L
import large_models as SM
from transformers import AutoModelForCausalLM, AutoTokenizer


class ScaleEngine(N.Engine):
    def __init__(self, name: str, precision: str = "fp32", ngpu: int = 1):
        self.name, self.precision = name, precision
        self.dev = "cuda:0"
        self.fam = L.family(name)
        L.install(self.fam, "fla")
        if "35B-A3B" in name or "moe" in name.lower():
            SM.install_moe()
        self.tok = AutoTokenizer.from_pretrained(name)
        dt = torch.float32 if precision == "fp32" else torch.bfloat16
        if ngpu == 1:
            self.m = AutoModelForCausalLM.from_pretrained(name, dtype=dt, device_map={"": 0}).eval()
        else:
            self.m = AutoModelForCausalLM.from_pretrained(name, dtype=dt, device_map="auto", max_memory={i: "66GiB" for i in range(ngpu)}).eval()
        self.cfg = getattr(self.m.config, "text_config", self.m.config)
        self.types = list(self.cfg.layer_types)
        self.lin = L.lin_layers(self.m)
        self.full = [i for i, t in enumerate(self.types) if t == "full_attention"]
        self.layers = None
        for n, mod in self.m.named_modules():
            if isinstance(mod, torch.nn.ModuleList) and len(mod) == len(self.types):
                self.layers = mod
        assert self.layers is not None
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

    def set_rows(self, cache, states_per_row):
        for r, st in enumerate(states_per_row):
            if st is None:
                continue
            for l in self.lin:
                S, C = st[l]
                tS, tC = L.S_of(cache, l), L.C_of(cache, l)
                tS[r] = S[0].to(device=tS.device, dtype=tS.dtype)
                tC[r] = C[0].to(device=tC.device, dtype=tC.dtype)
