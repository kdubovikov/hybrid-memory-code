# experiments/identities: Section 3.3, Appendix A (exactness identities, passive decay); three failed hypotheses of Appendix E

Run every module from the repository root with `python -m experiments.identities.<experiment>.<module>`; arguments are in each
module's docstring. Outputs go to `results/<experiment>/`. Internal codes (ZK4, ...) and model tags are explained in the main README's glossary.

## `edit_identity`

Edit identity: a state edit changes later outputs exactly as eq. (read) predicts (Qwen3.5-4B; Olmo-Hybrid-7B and GDN-pure via `run_other_architectures.py`); Spearman correlation of read and effect; failed hypothesis 'only direction matters'. Code ZJ5.

| file | what it does (first sentence of its docstring) |
|---|---|
| `analyze.py` | ZJ5 analysis (CPU, numpy only). |
| `run_other_architectures.py` | ZJ5 part iv (cluster): single-layer state-edit formula on other kernels: pure Gated DeltaNet 1.3B (g13, fla native layers) and Olmo-Hybrid-7B (HF olmo_hybrid + fla kernels). |
| `run_qwen.py` | ZJ5 driver (cluster only): validate the exact linear-attention formulas on Qwen3.5-4B (fp32, TF32 off, fla kernels or the HF torch kernels via --kernels). |

## `frozen_network`

Appendix A 'frozen network': with keys, gates and later nonlinearities held fixed, an edit's effect is linear (≤ 7.7e-5 on language prompts, ≤ 1.2e-4 on list prompts). Code ZN3.

| file | what it does (first sentence of its docstring) |
|---|---|
| `analyze.py` | pub41 ZN3 analysis (registration: [record ZN3, not released]). |
| `gate_linearisation.py` | pub41 ZN3 library (wave 41, audit E3): gate linearisation in Qwen3.5 (and, in experiments/identities/frozen_network/run_mamba2.py, in Mamba2). |
| `run_mamba2.py` | pub41 ZN3 (wave 41, audit E3) Mamba2 analogue: is the multiplicative output gate (the gated RMSNorm's silu(z)) the nonlinearity of the joint block read in Mamba2, or only a route? Registration: [record ZN3, not released]. |
| `run_qwen.py` | pub41 ZN3 (wave 41, audit E3) Qwen3.5 runner: are the MLP gates the nonlinearity of the joint late-block language read, or only its route? Registration: [record ZN3, not released]. |

## `orthogonal_edit`

Appendix A: the component of an edit orthogonal to all later reads adds 2-19 %; failed hypothesis 'scalar read gain'. Code ZK3 (Part A). The npz outputs (271 MB) are not shipped.

| file | what it does (first sentence of its docstring) |
|---|---|
| `analyze.py` | ZK3 analysis. usage: python experiments/identities/orthogonal_edit/analyze.py A DIR [--tags q4b,olmo,g13,m2] [--prim q4b=e,olmo=e,g13=e,m2=e] [--draws d1,d2] (Part A, teacher-forced) python experiments/identities/orthogonal_edit/analyze.py selftest Part A: reads DIR/{tag}_{draw}.npz and .meta.json written by experiments/identities/orthogonal_edit/run_teacher_forced.py; computes the registered effe... |
| `edit_components.py` | ZK3 (wave 38): read-gain law with provably unread (null-space) controls. |
| `run_teacher_forced.py` | ZK3 Part A (wave 38, teacher-forced; Qwen3.5-4B, Olmo-Hybrid-7B, pure Gated DeltaNet 1.3B, Mamba2 1.3B): constructive state writes placed along the adjoint query span, in its exact null space, or raw, against the topic readout of a donor passage. |
| `selftest.py` | ZK3 selftest on random mock models (CPU, no weights): Part A pipeline runs, identity checks hold, the exact-null arms are inert, the read-matched arms match. |

## `passive_decay`

Section 3.3 'no correction': excess correction of stored content after later tokens, KV share, noise damping. Code ZJ4. The per-model npz sums (8-11 MB each) are not shipped; `analyze.py --selftest` runs without them.

| file | what it does (first sentence of its docstring) |
|---|---|
| `analyze.py` | ZJ4 analysis (numpy only; CPU). |
| `run.py` | ZJ4 driver (cluster): python experiments/identities/passive_decay/run.py --model M --tag {q4b,q9b,g13,m2,gh31} --draw {dev,d1,d2} --out DIR Loads the model in fp32 (TF32 off; Qwen3.5: fla triton causal conv via hybridmem.state_swap.install('fla') and the fla chunk rule through the HF dispatcher; g13 / hybrids: fla native layers, fused-recurrent kernels as arch.load sets them; Mamba2: HF torch scan... |
| `selftest.py` | ZJ4 selftest on random mock models (CPU, no weights): pipeline runs, identity checks hold, positive control and layer-0 identity. |

## `read_span_and_rank`

Appendix A read span (`tab:identities`); failed hypothesis 'query bases' (Appendix E). The rank results of the same run are not in the paper. Code ZN2.

| file | what it does (first sentence of its docstring) |
|---|---|
| `analyze.py` | pub41 ZN2 analysis (written before any scored output). |
| `run.py` | pub41 ZN2 driver (audit E2): read-guided vs norm-guided compression of the recurrent state of hybrids and pure linear-attention LMs. |
| `units.py` | pub41 ZN2 data: NLL documents (fresh Wikipedia, text only) and the three probe unit sets. |
