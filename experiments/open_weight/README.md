# experiments/open_weight: Section 5, Section 5.1 (short prompts) and Appendices C, E (open-weight hybrid models)

Run every module from the repository root with `python -m experiments.open_weight.<experiment>.<module>`; arguments are in each
module's docstring. Outputs go to `results/<experiment>/`. Internal codes (ZK4, ...) and model tags are explained in the main README's glossary.

## `audits`

Independent recomputations that produce two numbers the analyses do not: empty-reply rates (`tab:generation_extra`) and judge agreement (`tab:persona` paragraph). Outputs go to `results/audits/`.

| file | what it does (first sentence of its docstring) |
|---|---|
| `audit_generation_patching.py` | Audit 45, thread H2H ([record h2h, not released]): independent recomputation from the per-row generations. |
| `audit_retrieval_and_persona.py` | Audit 45, thread S2 ([record s2_main, not released]): copy pole and persona, independent recomputation from per-row outputs. |
| `common.py` | Audit 45 (H2H + Stage 2): shared helpers written for the audit; does NOT import any thread analysis script. |

## `first_token_routing`

`tab:shares`, `tab:zo1_quadrants`: which memory (state S, conv window C, or the KV cache) moves the first answer token, per property. `posthoc_base_waiver.py`: the post hoc Qwen3.5-4B-Base variant. Code ZO1.

| file | what it does (first sentence of its docstring) |
|---|---|
| `analyze.py` | pub42 ZO1 analysis (cpu). |
| `posthoc_base_waiver.py` | pub42 ZO1 POST HOC variants of the registered analysis (written after the registered analysis had been run on scored output; none of these is the registered verdict). |
| `prompts.py` | pub42 ZO1 (wave 42, audit E1): registered copy x spread carrier test. |
| `run.py` | pub42 ZO1 (wave 42, audit E1): registered copy x spread carrier test -- state substitution vs attention masking. |

## `generation_patching`

`tab:generation` language columns and `tab:generation_extra`: patches applied during generation; the instructed language follows S+C. Code H2H.

| file | what it does (first sentence of its docstring) |
|---|---|
| `analyze.py` | H2H (wave 44) analysis: registered labels from generated text ([record h2h, not released]). |
| `run.py` | H2H (wave 44): Afendulev et al. |

## `intermediate_properties`

`tab:other`: routing labels for intermediate properties (language of one sentence, script, case, count, topic, register). Code ZP2.

| file | what it does (first sentence of its docstring) |
|---|---|
| `analyze.py` | pub43 ZP2 analysis (registered; [record ZP2, not released] sections 4-6). |
| `prompts.py` | pub43 ZP2 (wave 43, review O4 + audit42 7.3 #1): SCOPE OF THE STATE CLAUSE -- data module (text only; no model, no torch). |
| `run.py` | pub43 ZP2 (wave 43, review O4 + audit42 7.3 #1): scope of the state clause -- state substitution vs attention masking for script, case, count digit, keyed / aggregate language questions, topic, register. |

## `noise_diagnostics`

`tab:noise_diag` and the paragraph before it: why norm-matched Gaussian noise in S empties Qwen3.5 generations and not Olmo-Hybrid-SFT's. Arms: real neutral swap d, -d, another prompt's d, random key / value / key-and-value rotations, Gaussian noise inside / outside the top-r key and value subspaces of S_host, and noise restricted to one third of the linear layers; each rescaled per head to ||d||_F. `check.py` recomputes the headline numbers independently. Code NS.

| file | what it does (first sentence of its docstring) |
|---|---|
| `analyze.py` | NS (wave 47) analysis (numpy only): python experiments/open_weight/noise_diagnostics/analyze.py DIR DRAW [TAG...] -> DIR/an_ns_<draw>.{json,txt} Per model: arm -> empty rate (fewer than 5 non-whitespace characters), host-language retention r = rH(arm) / rH(full), first-step KL(full // arm), EOS probability, each with a cross bootstrap (items and questions resampled independently, 2,000 resamples, ... |
| `check.py` | NS (wave 47) independent recomputation of the headline numbers from the per-row JSON (no code shared with experiments/open_weight/noise_diagnostics/analyze.py except the frozen H2H language scorer). |
| `prompts.py` | NS (wave 47) copy of hybridmem/generation_tasks.py: identical items code, labellers and questions; only the item seeds of d1 / d2 changed to 47010 / 47020 (fresh dictionaries, disjoint from H2H). |
| `run.py` | NS (wave 47): why does norm-matched Gaussian noise in the recurrent state S empty Qwen3.5 generations and not Olmo-Hybrid's? Cards: [record, not released]; log: [record NS, not released]. |

## `repetition_test`

Failed hypothesis 'repetition makes content state-borne' (T6). Code ZP3.

| file | what it does (first sentence of its docstring) |
|---|---|
| `analyze.py` | pub43 ZP3 analysis (cpu). |
| `prompts.py` | pub43 ZP3 (wave 43): GRADED MIDDLE -- what moves a copied item into the state: how often it is written (frequency), whether any competitor of its class is present (uniqueness / binding demand / interference), or how it is worded (error-driven writes)? Data module (text only; no model, no torch). |
| `run.py` | pub43 ZP3 (wave 43): GRADED MIDDLE -- state substitution vs attention masking for a copied fact whose frequency, competitors and wording are varied (8 cells, 32-line passages). |

## `reply_token_test`

Failed hypothesis 'the model's own reply token is read by attention' (T5). Code ZP5.

| file | what it does (first sentence of its docstring) |
|---|---|
| `analyze.py` | pub43 ZP5 analysis (CPU). |
| `prompts.py` | pub43 ZP5 (wave 43, review O7): reply-span carrier test -- where does a property that the REPLY expresses sit when the continuation is read? Data module (text only; no model, no torch). |
| `run.py` | pub43 ZP5 (wave 43, review O7): reply-span carrier test. |

## `retrieval_and_persona`

`tab:generation` retrieval columns (`copy`) and `tab:persona` (`pers`, with the two external judges in `judge.py`). Code S2.

| file | what it does (first sentence of its docstring) |
|---|---|
| `analyze.py` | Stage 2 (wave 45) analysis (CPU, numpy). |
| `judge.py` | Stage 2 (wave 45): independent-family judge for the persona generations. |
| `prompts.py` | Stage 2 (wave 45) data: persona with strong descriptions and equal-length topic questions; dictionary retrieval items for the copy pole. |
| `run.py` | Stage 2 (wave 45): (a) persona with a design that can pass the gate (strong persona descriptions, per-model keep set from a pilot of 15 personas x 12 questions, 12 neutral topic questions per draw in ONE batch per arm, arms of H2H plus zeroS / zeroC), (b) the copy pole under real-state replacement (dictionary retrieval, exact match). |

## `short_prompt_27b`

`tab:generation_27b` and the 1K column of `tab:donor_length`: does the state set the reply language of the 27B models on short prompts? `run.py` is `generation_patching/run.py` with a dtype and an arm option; the 1K article prompts use `state_rebuild/run_tail_replay_large.py` (commands in the main README). `results/short_prompt_27b/analysis.txt` is the output of `analyze.py verdict`. Code H-27B-LEN.

| file | what it does (first sentence of its docstring) |
|---|---|
| `analyze.py` | Scoring of the 27B models on short prompts; written before any output existed. |
| `merge_prompt_draws.py` | Write one prompt folder per model with draws 1-3, as run_tail_replay_large.py reads them (draw 3 is stored apart). |
| `run.py` | The dictionary-prompt language test of generation_patching/run.py in the 27B models (bf16): prompts, patches and decoding are unchanged. |
