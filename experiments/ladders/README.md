# experiments/ladders: Section 4 and Appendix B (softmax-count ladders of the m-a-p 1.3B models)

Run every module from the repository root with `python -m experiments.ladders.<experiment>.<module>`; arguments are in each
module's docstring. Outputs go to `results/<experiment>/`. Internal codes (ZK4, ...) and model tags are explained in the main README's glossary.

## `amplitude_and_conv_checks`

`tab:amplitude` (`amplitude_readout.py`, CPU, needs the probe activations and weights), `tab:conv_arm` (`run_conv_window.py` GPU, `analyze_conv_window.py` CPU), and the raw margins T11 (`raw_margins_table.py`, CPU). Code RV1.

| file | what it does (first sentence of its docstring) |
|---|---|
| `amplitude_readout.py` | pub46 RV1 check A (CPU job; numpy + safetensors + tokenizer): amplitude-sensitive readouts of the answer component in the summed linear-attention output O_SUM at the question token, along the m-a-p GDN (draws A, B, C) and DeltaNet (draws A, B) softmax ladders, from ZP4's saved activations. |
| `analyze_conv_window.py` | pub46 RV1 check B analysis (CPU; numpy): donor S / C / S+C at the fact-line boundary, masked arm, n = 0 / 2 / 8 in the GDN and DeltaNet ladders (ZK4 draw A items). |
| `conv_window_lib.py` | pub46 RV1 check B library: donor S only / donor C only / donor S+C at the end of the fact line, with ZK4's masking (fact line hidden from every softmax layer at later positions). |
| `raw_margins_table.py` | pub46 RV1 extra (CPU only, no model is run): raw masked-swap margins for the five m-a-p 1.3B ladders, realised fact counts, per-cell intervals for the first-token routing shares (ZO1, paper Table 3) and the full ZP2 numeric matrix (paper Table 5). |
| `run_conv_window.py` | pub46 RV1 check B driver (GPU job, one model per job): ZK4 draw-A facts items, masked arm, donor S / C / S+C with their random controls. |

## `answer_probe`

`tab:decodability`: linear probes of the read output and residual stream at the question (needs the activations written by `extract_activations.py` and `draw3.py`, about 10 GB, not shipped). Code ZP4.

| file | what it does (first sentence of its docstring) |
|---|---|
| `analyze.py` | Analysis of the linear probe that asks whether the written answer can still be decoded from the linear layers' output (`tab:decodability`). |
| `design.py` | pub43 ZP4 data: the factorial item design (subject x written counterfactual answer) for the read-output probes. |
| `draw3.py` | ZP4 extra GDN-ladder draw C (Stage 1 of the freeze plan, wave 44). |
| `extract_activations.py` | pub43 ZP4 extraction (GPU): for each model of an m-a-p ladder and each draw, run every item in four arms and save the last-position activations. |

## `masked_state_swap_deltarule`

Masked state swap along the Gated DeltaNet and DeltaNet ladders (n = 0, 1, 2, 4, 8 softmax layers of 24): Fig. 2, `tab:ladders_full`; its per-length rows (`tab:ladders_gap`) are in `amplitude_and_conv_checks/T11_raw_margins.md`; effective attention (`run_effective_attention.py`, `analyze.py ea`) for `tab:storage`. Code ZK4.

| file | what it does (first sentence of its docstring) |
|---|---|
| `analyze.py` | Analysis of the masked state swap in the Gated DeltaNet and DeltaNet ladders (Section 4, Figure 2): `scored` computes R(n), `ea` the key survival and read share of `tab:storage`. |
| `run_effective_attention.py` | pub38 ZK4 readout 2 on the hidden arm: exact effective attention of the (Gated) DeltaNet recurrence from the fact tokens to the read position, computed on one clean forward pass per (item, gap, visibility), no edit, per layer and head; visibility = fact line visible, and fact line hidden from every softmax layer (queries at positions >= the end of the line). |
| `run_swap.py` | pub38 ZK4 driver. Stages: screen : (unscored, <= 0.3 GPU-h in total) plumbing checks, prior-known list over the fact pool, 8 calibration facts (gap 512) and 8 topic pairs (gaps 0 / 128) on the screen paragraphs. |

## `masked_state_swap_diagonal`

The same for GLA, HGRN2 and RetNet (no short conv); topic contrast (`posthoc.py`). Code ZL3.

| file | what it does (first sentence of its docstring) |
|---|---|
| `analyze.py` | Analysis of the masked state swap in the GLA, HGRN2 and RetNet ladders (Section 4, Figure 2): `scored` computes R(n), `ea` the key survival and read share of `tab:storage`. |
| `posthoc.py` | pub39 ZL3 POST HOC analysis (written after the GLA scored outputs existed; labelled as post hoc in the doc, Addendum A1; it changes no registered label). |
| `run_effective_attention.py` | pub39 ZL3 readout 2 (stored versus used), descriptive, on the visible arm and with the fact line hidden from every softmax layer, for the m-a-p GLA / HGRN2 / RetNet ladders. |
| `run_swap.py` | pub39 ZL3 driver (GLA / HGRN2 / RetNet softmax-dose ladders). |

## `masked_state_swap_pilot`

First Gated DeltaNet measurement (pilot draws A/B) and effective attention; feeds a label of T1 and `tab:ladders_raw`. Code ZJ3.

| file | what it does (first sentence of its docstring) |
|---|---|
| `analyze.py` | Analysis of the first masked state swap run (Gated DeltaNet only); the paper uses it as an earlier replication, not for its numbers. |
| `passages.py` | pub37 ZJ3 genre arm (code versus prose): text builder and labeller. |
| `run_effective_attention.py` | pub37 ZJ3 readout 2 (methods check): exact effective attention of the Gated DeltaNet recurrence from the fact tokens to the read position, computed on ONE clean forward pass per (item, gap), no edit, per layer and head. |
| `run_swap.py` | pub37 ZJ3 driver. Stages: screen : (unscored, <= 0.3 GPU-h in total) one job over several models: identity / plumbing checks, prior-known list over the whole fact pool, fact conditions vis_id / hid_id / vis_sw / hid_sw on CAL facts (gap 512), language continuation on 8 PILOT passages (hybridmem.text.reply_openings_pilot.PILOT_PREFIX) for vis_id / hid_id / hid_sw. |
