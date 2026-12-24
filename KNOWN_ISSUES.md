# Known issues: where the code and the submitted paper differ

The code in this repository is the code that produced the paper's numbers, moved and re-imported but not changed
(see "Behaviour preservation" in the README). While preparing the release we compared every table and numbered claim with
the code and its saved outputs. The differences below are **not fixed in the code**: fixing them would change what the
experiments computed. Each is either a wording issue in the paper or a number that the code gives differently. Paper
locations refer to the paper draft of 2026-12-24; check them against the final PDF.

## Numbers the code gives differently

| # | paper | code / saved outputs | where |
|---|---|---|---|
| N1 | Table "storage" (App. B): read share 0.47 / 0.45 (Gated DeltaNet), 0.67 / 0.70 (DeltaNet) | 0.454 / 0.443 and 0.683 / 0.692 from the effective-attention outputs | `experiments/ladders/masked_state_swap_deltarule/analyze.py ea` on `results/masked_state_swap_deltarule/ea_*` |
| N2 | Table "storage": DeltaNet key survival 1.00 relative to the pure model | 0.947 (fact hidden from softmax) / 0.955 (visible); the absolute survival 0.25-0.27 is flat | same |
| N3 | Section 4 topic contrast: facts at the same filler length 0.05-0.62 | 0.072-0.633 per draw | `experiments/ladders/masked_state_swap_diagonal/posthoc.py` |
| N4 | App. A, replay identity 1.5-4.6e-6 | lower end 1.43e-6 | `experiments/identities/edit_identity/analyze.py` |
| N5 | Failed hypotheses: "query or gradient bases" fail in "0 of 5 models" | the recent-query basis was tested in 5 models (released); the gradient basis in 3 (not released) | `experiments/identities/read_span_and_rank/` |
| N6 | Failed hypotheses: conv-window induction in "140M and 340M" models, "by 2B training tokens" | the 140M run trained 1.6B tokens; the "340M" model has 397M parameters (training pilots are not released) | - |
| N7 | Table `tab:rebuild_models`, Qwen3.6-35B-A3B repeat: 0.23 [0.12, 0.35]; masking tests, Qwen3.6-27B second draw: 0.99 [0.95, 1.02] | [0.12, 0.34] and [0.96, 1.02]. Bootstrap resampling noise: over seeds the ends vary between 0.341 and 0.345, and between 0.948 and 0.957 | `scripts/make_rebuild_tables.py` (T14, T17) |
| N9 | App. A, `tab:identities` and the paragraph on linearization: in the frozen network, all-layer and summed single-layer patches agree to within 7.7e-5 in Qwen3.5-4B and 9B | true for the language prompts (eight analyses, largest value 7.7e-5); on the list prompts the largest value is 1.2e-4 (1.18e-4, Qwen3.5-4B draw 2; the other three list analyses give 8.7e-5 to 9.6e-5) | `experiments/identities/frozen_network/analyze.py`, outputs `results/frozen_network/*.an.json` (`identity_max`) |
| N8 | provenance hash recorded with the paper's tables for the ZJ3 analysis file (`masked_state_swap_pilot/an_scored.json`) | the current analysis script writes a file with a different hash (43,033 bytes instead of 43,063); every number the paper uses agrees, and Table 1 uses this file only for a label | `experiments/ladders/masked_state_swap_pilot/analyze.py scored` |

## Wording that does not match the code

| # | paper says | code does | where |
|---|---|---|---|
| W1 | Section 3.1, random control: "Gaussian noise to the host's S and C (or S alone in Section 4)" | the single-token margin tests of Section 5 (`first_token_routing`, `intermediate_properties`) perturb **S only**, then rescale once, after the 32-token filler, by a scalar clipped to [0.25, 16]. Only the generated-text control perturbs S and C at the neutral patch's norm | `experiments/open_weight/first_token_routing/run.py` `frob_rand` and the `coef = clip(...)` line; `experiments/open_weight/generation_patching/run.py` `randp` |
| W2 | "empty" reply: "< 5 non-whitespace characters" (`tab:noise_diag`) and "fewer than five characters" (`tab:generation_extra`) | `len(text.strip()) < 5`, computed in the audit script only | `experiments/open_weight/audits/audit_generation_patching.py` |
| W3 | Section 3.3: "both identities match fp32 sequential replay and inference kernels" | the decomposition identity (eq. decomp) was compared with the kernel only, in the five research families | `experiments/ladders/*/run_effective_attention.py` |
| W4 | App. A torch-kernel identity listed under two draws | one draw (a subset of draw 1) | `results/edit_identity/torch/` |
| W5 | App. A "2-19 %" attached to the Qwen3.5-4B logit margin | measured on the teacher-forced topic effect in four architectures | `experiments/identities/orthogonal_edit/` |
| W6 | excess correction "across heads" | hybrids use the registered group U (the 7 linear layers above softmax layers), not all 24 | `experiments/identities/passive_decay/analyze.py` |
| W7 | Section 5.1 and App. D: Olmo-Hybrid-SFT "fails this threshold [0.70] at all lengths 1K-30K" | at 1K its baseline compliance is 0.78; it fails only the 16-prompt 0.80 screen there | `results/state_rebuild/tail_replay/analysis_final.json` |

## Validity notes (no paper claim is wrong, but a reader should know)

- **Stored donor flags are wrong for French donors.** `follow_donor` in the saved replies of `results/state_rebuild/`, and the donor shares that the original analyses computed from it (`tail_replay_large/analysis/posthoc_tables_final.json`), count many Spanish replies as French, because the French/German word lists contain no Spanish. The paper and `scripts/make_rebuild_tables.py` use a language identifier instead (30K tokens: Qwen3.5-27B 0.18, Qwen3.6-27B 0.00; the stored flags give 0.41 and 0.31).
- **Random-control seed reused across draws (first-token routing).** The Gaussian directions of the `rand` column in the routing table do not depend on the draw, so draws 1 and 2 share them (`experiments/open_weight/first_token_routing/run.py`, seed line in `main`).
- **Dictionary retrieval is a substring match.** `copy_label` (`experiments/open_weight/retrieval_and_persona/prompts.py`) is a case-insensitive substring test, so a reply "K420" counts as containing "K42". No saved reply contains the donor value inside a longer token, so this does not affect any reported number.
- **The question-rescaled random control is never clipped.** In the ladder runs the rescaling factor stays in 0.31-5.7 (clip range [0.25, 16]); 0 of 10,240 and 0 of 7,040 factors were clipped, and the achieved median ratio is 1.0009 / 1.0000.
- **Model revisions were not pinned** in the code (`from_pretrained` without `revision`). The README lists the snapshot each run used where it is known.
