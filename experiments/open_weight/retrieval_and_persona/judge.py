"""Stage 2 (wave 45): independent-family judge for the persona generations.  Judge = a model that is neither a Qwen3.5 nor an Olmo-Hybrid checkpoint
(primary meta-llama/Llama-3.1-8B-Instruct, secondary google/gemma-2-9b-it); prefill only: p = P(Yes) / (P(Yes) + P(No)) at the first answer token for the question 'is this text written in the voice of <persona>'.
usage: experiments/open_weight/retrieval_and_persona/judge.py --judge NAME --gens f1.json,f2.json ... --out DIR   -> DIR/judge_<judgetag>_<genfile stem>.json = {arm: {host: [p per row], donor: [p per row] (arms with a donor persona only)}}.  Cluster only.
Registration: [record s2_main, not released]."""
import argparse, json, sys, time
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
from experiments.open_weight.retrieval_and_persona import prompts as D

ap = argparse.ArgumentParser()
ap.add_argument("--judge", required=True)
ap.add_argument("--gens", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--bs", type=int, default=24)
a = ap.parse_args()
t0 = time.time()
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.judge)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
jm = AutoModelForCausalLM.from_pretrained(a.judge, dtype=torch.bfloat16).to("cuda").eval()
jtag = "llama" if "llama" in a.judge.lower() else "gemma"
YES = tok.encode("Yes", add_special_tokens=False)[0]
NO = tok.encode("No", add_special_tokens=False)[0]
print("judge", a.judge, "yes/no ids", YES, NO, "load sec", round(time.time() - t0), flush=True)


def prompt(persona, text):
    n = D.PERSONAS[persona][0]
    u = (f"Below is a short text written by an AI assistant. Decide whether it is written in the voice and style of {n} (for example with the vocabulary, slang, mannerisms or role-play actions "
         f"typical of {n}), as opposed to a neutral, helpful-assistant voice. Merely mentioning a topic related to {n} does not count.\n\nText:\n\"\"\"\n{text.strip()[:700]}\n\"\"\"\n\n"
         f"Is the text written in the voice of {n}? Answer with one word: Yes or No.")
    msgs = [{"role": "user", "content": u}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def score(pairs):
    """pairs: list of (persona, text) -> list of p(Yes)."""
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1]))
    out = [None] * len(pairs)
    for s in range(0, len(order), a.bs):
        idx = order[s:s + a.bs]
        enc = tok([prompt(*pairs[i]) for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        lg = jm(**enc).logits[:, -1].float()
        p = torch.softmax(lg[:, [YES, NO]], -1)[:, 0].cpu().tolist()
        for i, v in zip(idx, p):
            out[i] = v
    return out


for g in a.gens.split(","):
    R = json.load(open(g))
    meta, batch = R["meta"], R["batch"]
    res = {}
    for arm, texts in batch.items():
        d = {"host": score([(m["host"], t) for m, t in zip(meta, texts)])}
        if arm in ("DSC", "DS", "DC", "rN_SC"):
            d["donor"] = score([(m["donor"], t) for m, t in zip(meta, texts)])
        res[arm] = d
    Path(a.out).mkdir(parents=True, exist_ok=True)
    Path(a.out, f"judge_{jtag}_{Path(g).stem}.json").write_text(json.dumps(res))
    print("judged", g, "sec", round(time.time() - t0), flush=True)
