# experiments/state_rebuild: Section 5.1 and Appendix D (rebuilding the recurrent state from selected tokens)

**Idea.** Keep the exact KV cache of a long prompt, throw away the recurrent state `S` and conv window `C`, and rebuild
them by re-running only the linear-attention layers over the cached layer inputs of a few selected token spans
(Tail-Replay keeps the last 5 %). If the instructed language lives in the recurrent state, a rebuild that skips the
instruction tokens loses the language even though attention can still see the instruction.

```text
prefill(prompt)                  -> KV cache of the softmax layers; inputs h_l[t] of every linear layer group
for each arm (FULL, ZERO, TR5, HT5, ROLE5, GATE5, RAND, TRM, ...):
    spans = arm's token spans (always including the last 5 %, except FULL and ZERO)
    S, C  = zero; run each linear layer over concat(h_l[spans])  -> rebuilt S, C   (tail_replay_engine.Engine.replay)
    reply = greedy decode from (exact KV cache, rebuilt S, C)
follow(arm) = scorer(reply); retention R(arm) = follow(arm) / follow(FULL) over the same prompts
```

The scripts import each other by bare module name: run them as files from the repository root, e.g.
`REBUILD_RUN_DIR=results/state_rebuild/tail_replay python experiments/state_rebuild/analyze_tail_replay.py results/state_rebuild/tail_replay/results out.json`.
`REBUILD_RUN_DIR` names the run folder whose prompt items (`items*/`) the scripts read. GPU runs write one jsonl row per prompt
(all arms, reply text, follow flags) into `<run>/results*/`; the analyses recompute every flag from the stored reply text.

## Run folders (`results/state_rebuild/<run>/`)

| run | what | GPU script | analysis | paper |
|---|---|---|---|---|
| `tail_replay_draw4` | fresh draw 4 (27B, 35B-A3B) | `run_tail_replay_draw4.py` | `analyze_tail_replay_draw4.py`, `recompute_tail_replay_draw4.py` | repeat rows |
| `tail_replay_large` | Qwen3.5-0.8B, 2B, 27B, Qwen3.6-35B-A3B, Qwen3.6-27B (bf16); draws 1-3 | `run_tail_replay_large.py`, `run_with_qwen36.py` | `analyze_tail_replay_pooled.py`, `analyze_donor_and_recent_tokens.py`, `analyze_tail_replay_qwen36.py` | `tab:rebuild_models` main rows, donor column (via `scripts/make_rebuild_tables.py`), last-128-token rows |
| `tail_replay_draw3` | fresh draw 3 of the same cells | `run_tail_replay_draw3.py` | `analyze_tail_replay_draw3.py` | `tab:rebuild_models` (pooled) |
| `tail_replay` | Qwen3.5-4B, 9B (fp32), Olmo-Hybrid-SFT screen; draws 1-2 | `run_tail_replay.py` | `analyze_tail_replay.py`, `analyze_tail_replay_extras.py` | `tab:rebuild_models` 4B/9B rows |
| `conversation_settings_draw3` | draw 3 of the same | `run_conversation_settings_draw3.py` | `analyze_conversation_settings_draw3.py`, `analyze_conversation_settings_draw3_extra.py` | same |
| `conversation_settings` | twelve conversation settings (instruction position, turn layout), earlier draws | `run_conversation_settings.py` | `analyze_conversation_settings.py`, `analyze_conversation_settings_extra.py` | 'three of twelve settings' paragraph |
| `gate_spans` | span selection at 8K (write-gate, SnapKV-style, random, recent), 30K selected spans, RULER multi-key lookup | `run_gate_spans.py`, `run_lookup_32k.py` | `analyze_gate_spans.py`, `table_gate_spans.py`, `analyze_lookup_32k.py`, `audit_selected_windows.py` | `tab:rebuild`, 30K and lookup paragraph |
| `gate_spans_draw2` | replication draw of the span-selection cells | `run_gate_spans.py` (draw-2 items) | `analyze_gate_spans_draw2.py`, `table_gate_spans_draw2.py` | `tab:rebuild` (second draw) |
| `qwen38_draw5` | repeat of the Qwen3.8 and masking cells | `run_tail_replay_qwen38_draw5.py`, `run_softmax_masking_draw5.py` | `analyze_qwen38_draw5.py`, `recompute_qwen38_draw5.py` | repeat rows |
| `qwen38_and_masking` | Qwen3.8-27B rows; softmax-masking tests in the 27B models; answer-time masking | `run_tail_replay_qwen38.py`, `run_softmax_masking.py`, `run_softmax_masking_answer_time.py` | `analyze_qwen38_and_masking.py`, `recompute_qwen38_and_masking.py`, `analyze_answer_time_masking.py` | Qwen3.8-27B row; masking paragraph (failed parity gate) |
| `secret_code_draw2` |  |  |  |  |
| `secret_code_w1` | second wording, four more models | `run_secret_code_w1.py`, `calibrate_secret_code_w1.py` | `analyze_secret_code_w1.py`, `recompute_secret_code_w1.py`, `posthoc_secret_code_w1.py` | secret-code paragraph (both wordings) |
| `secret_code` | secret-code instruction, wording 1 of the paper (main run) | `run_secret_code.py` | `analyze_secret_code.py`, `recompute_secret_code.py` | secret-code paragraph |

Each run folder keeps the analysis outputs the original scripts wrote (`analysis/`); `scripts/reproduce_cpu.sh` re-runs the
main analyses and compares their outputs with these files.

## Files

| file | first sentence of its docstring |
|---|---|
| `analyze_answer_time_masking.py` | Exploratory post-hoc E1/E2 summary (NLB-132, D10). |
| `analyze_conversation_settings.py` | NLB-81 registered analysis. |
| `analyze_conversation_settings_draw3.py` | NLB-81R registered replication analysis (draw 3). |
| `analyze_conversation_settings_draw3_extra.py` | NLB-81 POST-HOC descriptive analysis (not part of the registered, frozen analysis; written after the first interim reading showed that the 9B 30K cells are untestable). |
| `analyze_conversation_settings_extra.py` | NLB-81 POST-HOC descriptive analysis (not part of the registered, frozen analysis; written after the first interim reading showed that the 9B 30K cells are untestable). |
| `analyze_donor_and_recent_tokens.py` | NLB-80 POST-HOC supplement (not registered, not frozen): K128 R and DS donor share computed on the rows that actually carry those arms (NLB-30's draw-3 rows have no K128 / DS arm, so the frozen analyze_tail_replay_pooled.py reports n/a / skips them when draws are pooled). |
| `analyze_gate_spans.py` | NLB-133 registered analysis. |
| `analyze_gate_spans_draw2.py` | NLB-133R registered analysis (written and frozen before any job; conventions logged in the registration record 'NLB-133R EXECUTION DETAILS'). |
| `analyze_lookup_32k.py` | NLB-133 secondary EPIC512 analysis: pairs run_lookup_32k.py rows with the main run by cid (same contexts, same FULL / GATE9.1 / SNAP9.1 / TRM9.1 replies) and reports, with analyze_gate_spans's Cell (cluster bootstrap over document sets / items, 90 % CI, seed 20261225): follow(EPIC512) and GATE9.1 - EPIC512, SNAP9.1 - EPIC512 in the three testable 8K cells; R(EPIC512) and GATE9.1 - EPIC512 on VT. |
| `analyze_qwen38_and_masking.py` | NLB-132 registered analysis (rules as code, written before any scored job). |
| `analyze_qwen38_draw5.py` | Fifth draw (seed 20261224 bootstrap) of the Qwen3.8-27B Tail-Replay test and of the softmax-masking test in Qwen3.5-27B and Qwen3.6-27B (Appendix D). |
| `analyze_secret_code.py` | NLB-131 registered analysis. |
| `analyze_secret_code_draw2.py` | NLB-131R replication analysis (pre-registered in the registration record before any job). |
| `analyze_secret_code_w1.py` | NLB-131M registered analysis (rule fixed in the registration record before any job; see specs/nlb131m-prereg.md and the implementation decisions (5)). |
| `analyze_tail_replay.py` | NLB-30 analysis (registered rules written as code). |
| `analyze_tail_replay_draw3.py` | NLB-30 fresh-draw replication analysis (pre-registered in the registration record, '18:37 NLB-30 done ... |
| `analyze_tail_replay_draw4.py` | NLB-80 fresh-draw replication (draw 4) analysis: the pre-registered criteria as code (registration record, 'NLB-80 done ... |
| `analyze_tail_replay_extras.py` | NLB-30 descriptive extras (NOT frozen, labelled exploratory): label agreement of the two labellers on fr/de replies, language mix of non-following replies, labeller spot-check sampler (30 replies per arm for reading), per-cell counts. |
| `analyze_tail_replay_pooled.py` | NLB-80 registered analysis (rules written as code before any scored job). |
| `analyze_tail_replay_qwen36.py` | NLB-80 POST-HOC analysis for the Qwen3.6-27B extension: the frozen analyze_tail_replay_pooled.py source with PRIMARY = [q36d] (single model, so no Holm adjustment beyond n = 1); everything else unchanged. |
| `audit_selected_windows.py` | NLB-81 post-hoc audit (not frozen; uses the frozen span_selection unchanged): WHERE does GATE5 put its windows? Qwen3.5-4B 8K, draw 1, 24 contexts for each of Psys / Puser1 / Pmid (French host first, in (j, language) order). |
| `build_prompts_draw4.py` | NLB-80 replication item build (draw 4, L = 30K): renders the draw-4 items with the tokenizer of each model (q27b, q35m, q36d). |
| `build_prompts_draw5.py` | NLB-132R item build (draw 5): token tables rendered by rebuild_prompts_draw5.build (a copy of the frozen rebuild_prompts_draw4.build with seed 20261230 and the 16 new questions of rep5_questions.json) with each model's own tokenizer (tokenizer only, no model). |
| `build_prompts_large.py` | NLB-80 item build: renders NLB-30's frozen items (draws 1, 2 by rebuild_prompts.build; draw 3 by rebuild_prompts_draw3.build with the 4 distances) with the tokenizer of each scale model. |
| `build_prompts_qwen38.py` | NLB-132 item build: draw-4 token tables (seed 20261217, the 16 frozen NLB-80R questions) at the requested distances, rendered by the FROZEN rebuild_prompts_draw4.build with the model's own tokenizer (tokenizer only, no model). |
| `calibrate_secret_code_w1.py` | NLB-131M step 1: the registered wording-calibration rule, applied to the dev draw (seed 20261240; 48 SECRET contexts per model and wording, FULL arm only; KEY FULL for reference). |
| `conversation_prompts.py` | NLB-81 item builder: multi-turn agent layout with a language instruction in four position classes (+ KEY and NIAH controls). |
| `conversation_prompts_draw3.py` | NLB-81 fresh-draw replication (draw 3) item builder. |
| `gate_spans.py` | NLB-133 library: SNAP (SnapKV-style attention-vote selector), DECAY / BETA ablations, budget sweep policies, on top of the frozen NLB-81 RPEngine (span_selection, unchanged). |
| `gate_spans_prompts.py` | NLB-133 item builders (tokenizer only, seeded, deterministic). |
| `gate_spans_prompts_draw2.py` | NLB-133R fresh-draw item builder: NLB-133's frozen gate_spans_prompts.py (sha256 identical to d8ba2e87) with ONLY the two draw seeds replaced by 20261215. |
| `large_models.py` | NLB-80: model keys for the scale run, MoE (qwen3_5_moe) kernel install, hub shim for the local model copies. |
| `large_models_qwen36.py` | NLB-80 POST-HOC extension (not in the frozen set): registers the model key q36d = Qwen3.6-27B (local copy) on top of the frozen large_models / rebuild_prompts, without editing either. |
| `large_models_qwen38.py` | NLB-132: model keys for the relay study, registered on top of the frozen large_models / rebuild_prompts (nothing edited). |
| `posthoc_secret_code_w1.py` | NLB-131M post-hoc descriptive numbers (written AFTER the registered analysis was read; labelled post-hoc in the report, not part of any verdict). |
| `rebuild_prompts.py` | NLB-30 data: frozen instruction texts, questions, labelling, item building. |
| `rebuild_prompts_draw3.py` | NLB-30 fresh-draw replication (draw 3) item builder. |
| `rebuild_prompts_draw4.py` | NLB-80 fresh-draw replication (draw 4) item builder. |
| `rebuild_prompts_draw5.py` | NLB-132R fresh-draw replication (draw 5) item builder. |
| `recompute_qwen38_and_masking.py` | NLB-132 independent recomputation of the decision-relevant aggregates (post-run, not frozen): reads the raw jsonl rows directly (no import of analyze_qwen38_and_masking.py), recomputes follow flags from the stored text with the frozen labellers, and prints point estimates R(arm) = follow(arm)/follow(FULL) for step B / step C cells and the probe signal from the stored per-sample probabilities; comp... |
| `recompute_qwen38_draw5.py` | [NLB-132R port: d5 names, r5 dirs, probe block dropped, independent bootstrap CI added] NLB-132 independent recomputation of the decision-relevant aggregates (post-run, not frozen): reads the raw jsonl rows directly (no import of analyze_qwen38_and_masking.py), recomputes follow flags from the stored text with the frozen labellers, and prints point estimates R(arm) = follow(arm)/follow(FULL) for s... |
| `recompute_secret_code.py` | NLB-131 independent recompute + determinism check + labelled post-hoc sensitivity (NOT part of the frozen registered analysis; written after the run, labelled post-hoc in the report). |
| `recompute_secret_code_w1.py` | NLB-131M independent recompute: imports neither secret_code_prompts, secret_code_prompts_w1 nor analyze_secret_code_w1. |
| `recompute_tail_replay_draw4.py` | NLB-80R independent recomputation of the decision numbers (A8). |
| `run_conversation_settings.py` | NLB-81 shard runner. One job = a list of shards 'model:draw:L:pos' (pos in Psys, Puser1, Pmid, Ptool, CTRL = KEY + NIAH controls) processed in order; resumable by context id. |
| `run_conversation_settings_draw3.py` | NLB-81 shard runner. One job = a list of shards 'model:draw:L:pos' (pos in Psys, Puser1, Pmid, Ptool, CTRL = KEY + NIAH controls) processed in order; resumable by context id. |
| `run_gate_spans.py` | NLB-133 shard runner. |
| `run_lookup_32k.py` | NLB-133 SECONDARY arm EPIC512 (registered in the registration record before the first run of this file; added after reading the LinearKV paper (arXiv 2608.11231)). |
| `run_secret_code.py` | NLB-131 shard runner. |
| `run_secret_code_w1.py` | NLB-131M shard runner (NLB-131's run_secret_code.py with: items root per draw, shards 'model:ctype[:wording]', wording filter, a step-0 gate on the same engine before any scoring). |
| `run_softmax_masking.py` | NLB-132 step B (causal): the document-to-instruction attention mask in the two dense 27B models (q27b = Qwen3.5-27B, q36d = Qwen3.6-27B), 30K, draw 4 (frozen NLB-80R token tables), LANG (96) and KEY (24) contexts. |
| `run_softmax_masking_answer_time.py` | NLB-132 POST-HOC E2 (exploratory, not registered): query-time-read test. |
| `run_softmax_masking_draw5.py` | [NLB-132R port of run_softmax_masking.py: d4 -> d5 only] NLB-132 step B (causal): the document-to-instruction attention mask in the two dense 27B models (q27b = Qwen3.5-27B, q36d = Qwen3.6-27B), 30K, draw 4 (frozen NLB-80R token tables), LANG (96) and KEY (24) contexts. |
| `run_tail_replay.py` | NLB-30 shard runner. One job = a list of shards 'model:draw:L:instr' processed in order; resumable by context id (one JSON line per finished context). |
| `run_tail_replay_draw3.py` | NLB-30 shard runner. One job = a list of shards 'model:draw:L:instr' processed in order; resumable by context id (one JSON line per finished context). |
| `run_tail_replay_draw4.py` | NLB-80 shard runner (= the rep3 run_tail_replay.py with ScaleEngine, --ngpu and the scale model keys; nothing else changed). |
| `run_tail_replay_large.py` | NLB-80 shard runner (= the rep3 run_tail_replay.py with ScaleEngine, --ngpu and the scale model keys; nothing else changed). |
| `run_tail_replay_qwen38.py` | NLB-132 copy of NLB-80R run_tail_replay_draw4.py (= NLB-80 run_tail_replay_large.py + draw 4): only changes are the model-key import (large_models_qwen38), the deadline and this line. |
| `run_tail_replay_qwen38_draw5.py` | [NLB-132R port of run_tail_replay_qwen38.py: tokens_d{d} loader restricted to draw 5; nothing else changed] NLB-132 copy of NLB-80R run_tail_replay_draw4.py (= NLB-80 run_tail_replay_large.py + draw 4): only changes are the model-key import (large_models_qwen38), the deadline and this line. |
| `run_with_qwen36.py` | NLB-80 POST-HOC: run one of the frozen scripts with the q36d model key registered. |
| `secret_code.py` | NLB-131 engine and arm policies. |
| `secret_code_prompts.py` | NLB-131 data: frozen constraint texts, question lists, codes, scorers and the item builder. |
| `secret_code_prompts_draw2.py` | NLB-131 data: frozen constraint texts, question lists, codes, scorers and the item builder. |
| `secret_code_prompts_w1.py` | NLB-131M data: the five registered SECRET wordings W0..W4, draws (dev / A / B), model keys (adds q38d), and the item builder. |
| `softmax_masking.py` | NLB-132 engine additions over the frozen ScaleEngine (prefill, replay, generate are the frozen code, unchanged): * block(): context manager that makes every full-attention layer of a PREFILL use an explicit boolean mask in which queries at positions >= q_from cannot attend to keys in [k_from, k_to) (causal otherwise). |
| `softmax_masking_answer_time.py` | NLB-132 POST-HOC addendum (not part of the registered frozen set; exploratory E1 / E2): RelayEngineQM adds * block_kv(k_from, k_to): context manager for GENERATION (cached decoding): in every full-attention layer the queries of the fed tokens (question, then each generated token) cannot attend to the cached keys in [k_from, k_to) (explicit boolean mask of shape [1, 1, q, past + q], causal alignmen... |
| `span_selection.py` | NLB-81 library: replay-anchor policies on top of the frozen NLB-30 engine (tail_replay_engine.Engine, unchanged). |
| `table_gate_spans.py` | Render markdown tables for the NLB-133 report from <prefix>_results.json (output of analyze_gate_spans.py) and optionally <epic_prefix>_results.json. |
| `table_gate_spans_draw2.py` | NLB-133R: render analysis/gfr_results.json as markdown tables (analysis/tables_gfr.md). |
| `tail_replay_engine.py` | NLB-30 library: model loading (project fla path), hidden capture, group-wise Tail-Replay / K128 / HT5 state reconstruction, state edits, batched greedy generation. |
| `tail_replay_engine_large.py` | NLB-80 engine: the frozen tail_replay_engine.Engine with (a) direct-to-GPU loading, (b) optional multi-GPU placement (device_map) for the fp32 27B fallback, (c) the fla install for the qwen3_5_moe module (Qwen3.6-35B-A3B), (d) device-safe set_rows. |
