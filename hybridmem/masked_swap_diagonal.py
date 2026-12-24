"""The masked state swap for the architectures with an elementwise decay (GLA, HGRN2, RetNet).

pub39 ZL3 library: softmax-dose ladders in three more families (m-a-p 1.3B-100B GLA, HGRN2, RetNet; 0 / 1 / 2 / 4 / 8 softmax layers of 24), keyed facts + keyless topic with a
graded readout.  Builds on hybridmem.masked_swap (hiding in softmax layers, cond_item on one cached host run, class-mass readouts) and hybridmem.softmax_ladder (items, state edits).  New here:
  * `load_model`: loader for gla / hgrn2 / retnet checkpoints (the lab's arch.load knows gla only, and the lab is not edited): fla modules, unfused norms (as arch.load),
    checkpoint key `g_norm_swish_gate` -> `g_norm`, sequential (fused_recurrent) kernels in every linear layer, load report checked;
  * `lin_modules3`: the linear layers of these families (no short conv: the recurrent state is the whole linear memory);
  * `equalise`: left-pads the shorter of segment 1 host / donor with newline tokens so both runs have the same length (RetNet applies rotary positions to q and k inside the layer, so a
    state written at other absolute positions would be misaligned at the read; the pad also keeps the swap protocol identical in all three families), shifting the hidden range.
Seeds >= 39300.  Pure-python helpers are checked in `selftest()`; the models only on the cluster."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
from hybridmem import masked_swap as K   # noqa: E402
from hybridmem import softmax_ladder as J   # noqa: E402
from hybridmem import research_models as Z    # noqa: E402
from hybridmem import state_interpolation as W   # noqa: E402
from hybridmem.text import topic_paragraphs_pilot as TD3  # noqa: E402

SEED = 39300
FAM_NAME = {"gla": "GLA", "hgrn": "HGRN2", "ret": "RetNet"}
SUFFIX = {0: "pure", 1: "hybrid-24-1", 2: "hybrid-12-1", 4: "hybrid-6-1", 8: "hybrid-3-1"}
NSOFT_LIST = [0, 1, 2, 4, 8]
MODELS = {f"{f}{n}": (f"m-a-p/1.3B-100B-{FAM_NAME[f]}-{SUFFIX[n]}", n, f) for f in FAM_NAME for n in NSOFT_LIST}
LADDERS = {f: [f"{f}{n}" for n in NSOFT_LIST] for f in FAM_NAME}
NSOFT = {t: v[1] for t, v in MODELS.items()}
LIN_TYPES = ("GatedLinearAttention", "HGRN2Attention", "MultiScaleRetention")
GAP_CAND_T = [16, 32, 64, 128]           # candidate topic gaps (pilot rule)
GAPS_SCREEN_F = [32, 64, 128, 512, 1024]
GAPS_F_DEFAULT = [128, 512, 1024]        # registered facts gaps if the pure model passes the screen's C(512) line
GAPS_F_SHORT = [32, 64, 128]             # fallback facts gaps if C(512) fails and C(128) passes
RENAMES = {"gla": {r"g_norm_swish_gate": "g_norm"}, "retnet": {r"g_norm_swish_gate": "g_norm"}}   # checkpoint key -> fla 0.6 name when the norm is unfused


def load_model(tag):
    """(model, tokenizer, softmax layer indices, linear layer indices, load report).  fp32, cuda, fla kernels; every linear layer on the sequential kernel."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, PretrainedConfig
    from hybridmem import arch
    name = MODELS[tag][0]
    cfg = PretrainedConfig.get_config_dict(name)[0]
    mt = cfg["model_type"]
    assert mt in ("gla", "hgrn2", "retnet"), mt
    arch._fla_import(mt)                      # imports fla (registers the model types), installs the lab's kvmask on fla.layers.attn (replaced below by K.install_attend)
    kw = {"key_mapping": RENAMES[mt]} if mt in RENAMES else {}
    hf, info = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, fuse_norm=False, output_loading_info=True, **kw)
    n_mode = 0
    for lay in hf.model.layers:
        if type(lay.attn).__name__ in LIN_TYPES and hasattr(lay.attn, "mode"):
            lay.attn.mode = "fused_recurrent"
            n_mode += 1
    rep = arch.check_loaded(name, info)
    tok = AutoTokenizer.from_pretrained(name)
    hf = hf.to("cuda").eval()
    soft = K.install_attend(hf)
    lins = sorted(lin_modules3(hf))
    assert len(lins) + len(soft) == 24 and n_mode == len(lins), (len(lins), soft, n_mode)
    assert len(soft) == MODELS[tag][1], (tag, soft)
    return hf, tok, soft, lins, rep


def lin_modules3(m):
    """layer_idx -> (module, kind) for every GLA / HGRN2 / RetNet token-mixing layer."""
    out = {}
    for n, mod in m.named_modules():
        if type(mod).__name__ in LIN_TYPES and hasattr(mod, "layer_idx"):
            out[mod.layer_idx] = (mod, type(mod).__name__)
    return out


def equalise(it, pad_ids):
    """Left-pad the shorter of seg1_h / seg1_d with `pad_ids` ([1, n_pad_unit] newline tokens, repeated) so both have the same length; shift the hidden ranges.  Returns (item, n_pad_host, n_pad_donor)."""
    import torch
    nh, nd = it["seg1_h"].shape[1], it["seg1_d"].shape[1]
    ph = pd = 0
    unit = pad_ids.shape[1]
    d = nh - nd
    if d != 0:
        need = abs(d)
        reps = -(-need // unit)
        pad = pad_ids.repeat(1, reps)[:, :need]
        if d > 0:
            pd = need
            it["seg1_d"] = torch.cat([pad, it["seg1_d"]], 1)
            it["hid_d"] = (it["hid_d"][0] + need, it["hid_d"][1] + need)
        else:
            ph = need
            it["seg1_h"] = torch.cat([pad, it["seg1_h"]], 1)
            it["hid_h"] = (it["hid_h"][0] + need, it["hid_h"][1] + need)
    assert it["seg1_h"].shape[1] == it["seg1_d"].shape[1]
    assert it["hid_h"][1] == it["seg1_h"].shape[1] and it["hid_d"][1] == it["seg1_d"].shape[1], (it["hid_h"], it["hid_d"])   # the hidden line is the last line of segment 1 in both
    return it, ph, pd


def newline_ids(tok, dev="cuda"):
    """token ids of a lone newline as inside a text (cf. K.ids_cont)."""
    return K.ids_cont(tok, dev)("\n")


def pilot_items(tok, ids, gaps, nseed=2, seed0=SEED + 8000):
    """visible-run prompts for the topic-gap pilot: for each pilot passage (topic x paragraph 4, 5) `nseed` filler seeds; seg1 = demo prefix + passage, seg2 = filler of g tokens + Topic: query.
    Returns a list of dict(topic_idx, para, seed, seg1, seg2={g: ids})."""
    out = []
    n = 0
    for (tp, pi, tx) in TD3.pilot_passages():
        other = TD3.TOPICS[(TD3.TOPICS.index(tp) + 1) % len(TD3.TOPICS)]
        for s in range(nseed):
            rng = np.random.default_rng(seed0 + n)
            n += 1
            it = K.build_topic_item(tok, ids, (tp, pi, tx), (other, 0, TD3.PARAS[other][0]), rng, gaps)
            out.append(dict(topic=tp, topic_idx=it["host_idx"], para=pi, seed=s, seg1=it["seg1_h"], seg2=it["seg2"]))
    return out


def selftest():
    sp = TD3.selftest()
    assert len(MODELS) == 15 and MODELS["ret8"][0] == "m-a-p/1.3B-100B-RetNet-hybrid-3-1" and MODELS["hgrn0"][0] == "m-a-p/1.3B-100B-HGRN2-pure"
    assert LADDERS["gla"] == ["gla0", "gla1", "gla2", "gla4", "gla8"] and NSOFT["hgrn4"] == 4
    return {"data": sp, "models": len(MODELS)}


if __name__ == "__main__":
    print(selftest())
    print(K.selftest())
