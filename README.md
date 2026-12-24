# How hybrid language models use attention and recurrent state for in-context memory: code and saved outputs

This repository holds the code and the saved per-item outputs behind every table and figure of the paper
*How Hybrid Language Models Use Attention and Recurrent State for In-Context Memory* (anonymous submission).

**The question.** Hybrid language models interleave a few softmax-attention layers, which keep an exact key-value
cache, with many linear-attention layers, which compress the whole context into a fixed-size recurrent state `S`
(plus, in most architectures, a width-4 convolution window `C` over the last tokens). When such a model answers
from its context, which of these memories does it actually use? The experiments move one memory at a time between
two contexts (from a *donor* run into a *host* run) and measure what the model's output then follows. The central
measurement is explained step by step in ["What the masked state swap measures"](#what-the-masked-state-swap-measures-section-4).

Everything that reads saved outputs runs on a CPU in seconds to minutes. Everything that runs a model needs a GPU,
the model weights from Hugging Face, and the extra dependencies below.

---

## Contents

```
hybridmem/            the shared library (installable package)
  arch.py             architecture detection and loaders for the fla research models
  kernels/            reference implementations of the recurrences (Gated DeltaNet, Mamba2, other families) and the softmax mask
  hybrid_cache.py     read and write S and C inside a transformers cache; patching hooks
  masked_swap.py      masked state swap for the Gated DeltaNet and DeltaNet ladders (fact hidden from all or some softmax layers, donor state installed)
  masked_swap_diagonal.py   the same for GLA, HGRN2 and RetNet (no short conv)
  softmax_ladder.py   the first Gated DeltaNet measurement (pilot) and the shared fact pool / item builder; effective attention
  state_swap.py, qwen_state.py, editor_hooks.py, ...   state edits used by the identity checks
  labelers.py, generation_tasks.py, labelers_four_languages.py   the reply scorers (see "Scoring rules")
  language_classes.py the first-token language-class margin (SIB-200 token classes)
  text/               hand-written passages, topic paragraphs and fact pools
  paths.py            where results, data and the Hugging Face cache live (environment variables below)
experiments/          one folder per experiment, grouped by paper section (README in each group)
  identities/         Section 3.3 and Appendix A: exactness checks, passive decay, read span and rank
  ladders/            Section 4 and Appendix B: masked state swap along softmax-count ladders, answer probe, amplitude and conv checks
  open_weight/        Section 5, 5.1 and Appendix C: single-token margin tests, generated output, persona and retrieval, noise diagnostics, 27B models on short prompts, failed hypotheses
  state_rebuild/      Section 5.1 and Appendix D: rebuilding the recurrent state from selected tokens (Tail-Replay)
scripts/              make_tables.py, make_rebuild_tables.py, make_figure_ladders.py, reproduce_cpu.sh, slurm_template.sh, download_sib200.sh
data/                 prompt resources (Wikipedia article pools, shared prompt lists); SIB-200 is downloaded, not shipped
results/              saved outputs of every run (per item), the analysis outputs, and the regenerated tables
  tables/             written by scripts/make_tables.py (T1-T8) and scripts/make_rebuild_tables.py (T14-T17)
  tables_reference/   T12 and T13 as they appear in the paper (formatted by hand from the analysis outputs named in each file)
tests/                pytest suite (CPU, about 1 minute; 2 tests that need torch are skipped on a CPU-only install)
KNOWN_ISSUES.md       every place where the code and the paper disagree (not fixed in the code; see below)
```

## Install

Python 3.11. With [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -e ".[dev]"                 # CPU: re-run every analysis, regenerate tables and the figure, run the tests
uv pip install -e ".[dev,models,gpu]"      # GPU: also run the experiments (torch, transformers, flash-linear-attention)
```

`uv pip install` enforces the versions pinned in `pyproject.toml` (direct dependencies). To install the exact,
fully locked environment of `uv.lock` (all transitive dependencies) use `uv sync --extra dev` (add `--extra models --extra gpu` for GPU runs).

With pip: `python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"` (same extras).

The exact versions of the environment that produced the paper's outputs are pinned in `pyproject.toml`
(Python 3.11, torch 2.15.0, transformers 5.22.1, flash-linear-attention 0.6.0, numpy 2.4.6). The code relies on
transformers 5.22 cache internals (`cache.layers[l].recurrent_states`, `.conv_states`); other transformers versions may not work.

## Quick start (CPU, about 3 minutes)

```bash
pytest -q                                                    # about 1 min; 13 passed, 2 skipped (need torch)
python scripts/make_tables.py                                # T1-T8 from the saved analysis outputs, a few seconds
python scripts/make_rebuild_tables.py                        # T14-T17 (Section 5.1, Appendix D) from the saved replies, about 20 s
python -m experiments.ladders.masked_state_swap_deltarule.analyze scored   # re-runs the Section 4 analysis (GDN, DeltaNet)
python -m experiments.ladders.amplitude_and_conv_checks.raw_margins_table  # Appendix B raw margins (T11), about 10 s
git status --short results/                                  # empty: the re-runs reproduce the shipped files byte for byte
```

`results/tables/T1_ladders.md` is the paper's Table `tab:ladders_full` (Section 4, Figure 2 values); `T11_raw_margins.md`
(written to `results/amplitude_and_conv_checks/`) holds `tab:ladders_raw`, `tab:ladders_gap`, `tab:shares_ci` and the full numeric matrix
behind `tab:other`. `tests/expected_tables/` holds T1-T8 as the paper's tables were generated and T14-T17 as checked cell by cell
against the paper's LaTeX, for comparison. T9 and T10 are not used.
`bash scripts/reproduce_cpu.sh` re-runs every CPU analysis listed below whose inputs are shipped, and reports which outputs changed (expected:
none; about 6 minutes with 8 parallel jobs, 25 minutes with `JOBS=1`). Table and figure labels below are the
paper's LaTeX labels; "Finding a table in the paper" at the end of this file gives the caption of each.

---

## Paper item → command

Two kinds of command: **CPU** re-runs an analysis on the saved per-item outputs in `results/` (this is what
`scripts/reproduce_cpu.sh` does); **GPU** re-runs the experiment itself and writes those per-item outputs.
GPU times are the GPU-hours the original runs used on one NVIDIA A100-80GB per job (fp32 unless noted); CPU times
were measured on one core of an x86-64 server CPU and vary by about 1.5× between machines (`scripts/reproduce_cpu.sh` runs all of them, several at a time). Every analysis writes its output into its own `results/<experiment>/` folder.

### Tables and figures generated by script

| paper item | file | CPU command (time) | analysis inputs | GPU experiment (GPU-h) |
|---|---|---|---|---|
| Fig. `fig:ladders`, Table `tab:ladders_full` (what is measured: ["What the masked state swap measures"](#what-the-masked-state-swap-measures-section-4)) | `results/tables/T1_ladders.md`, `results/figures/fig_ladders.pdf` | `python -m experiments.ladders.masked_state_swap_deltarule.analyze scored` (3 s); `python -m experiments.ladders.masked_state_swap_diagonal.analyze scored` (4 s); `python -m experiments.ladders.masked_state_swap_pilot.analyze scored` (1 s); then `python scripts/make_tables.py` and `SOURCE_DATE_EPOCH=0 python scripts/make_figure_ladders.py` (without `SOURCE_DATE_EPOCH` the PDF's creation date changes) | `results/masked_state_swap_{deltarule,diagonal,pilot}/facts_*` | `masked_state_swap_deltarule/run_swap.py` (GDN, DeltaNet; 2.98), `masked_state_swap_diagonal/run_swap.py` (GLA, HGRN2, RetNet; 1.67), `masked_state_swap_pilot/run_swap.py` (2.50) |
| `tab:ladders_raw`, `tab:ladders_gap` (rows "gap 128 / 512 / 1024", column R), `tab:shares_ci`, numeric matrix behind `tab:other` | `results/amplitude_and_conv_checks/T11_raw_margins.md` | `python -m experiments.ladders.amplitude_and_conv_checks.raw_margins_table` (6 s) | per-item outputs of the ladders, first-token routing, intermediate properties | – |
| `tab:decodability` | `results/tables/T2_decodability.md` | `make_tables.py` only: the probe analysis (`answer_probe/analyze.py`) needs the 10 GB of saved activations, which are not released | `results/answer_probe/an_scored.json`, `results/answer_probe_draw3/an_zp4c.json` | `answer_probe/extract_activations.py` (1.10), `answer_probe/draw3.py` (0.29) |
| `tab:amplitude` | `results/tables_reference/T12_amplitude.md` | `amplitude_readout.py` needs the same activations and the model weights; its outputs are shipped (`an_ampl*.json/.txt`) | `results/amplitude_and_conv_checks/an_ampl*.json` | – (CPU job on the activations) |
| `tab:conv_arm` | `results/tables_reference/T13_conv_window.md` | `python -m experiments.ladders.amplitude_and_conv_checks.analyze_conv_window` (2 s) | `results/amplitude_and_conv_checks/conv_*` | `amplitude_and_conv_checks/run_conv_window.py` (0.49) |
| `tab:shares` | `results/tables/T3_poles.md` | `python -m experiments.open_weight.first_token_routing.analyze score results/first_token_routing olmo_base olmo_sft q4_base q4_chat q9_chat` (3.5 min) | `results/first_token_routing/*_d{1,2}.json` | `first_token_routing/run.py` (8.77) |
| `tab:other` | `results/tables/T4_zp2_state_carries.md` | `python -m experiments.open_weight.intermediate_properties.analyze score results/intermediate_properties olmo_base olmo_sft q4_base q4_chat q9_chat` (2.5 min) | `results/intermediate_properties/*` | `intermediate_properties/run.py` (3.16) |
| failed hypothesis: reply token | `results/tables/T5_zp5_reply_span.md` | `python -m experiments.open_weight.reply_token_test.analyze score results/reply_token_test q4_chat olmo_sft` (6 s) | `results/reply_token_test/*` | `reply_token_test/run.py` (0.70) |
| failed hypothesis: repetition | `results/tables/T6_zp3_graded_middle.md` | `python -m experiments.open_weight.repetition_test.analyze score results/repetition_test olmo qwen` (1.5 min) | `results/repetition_test/*` | `repetition_test/run.py` (1.53) |
| `tab:generation` (language columns), `tab:generation_extra` | `results/tables/T7_head_to_head.md`; empty-reply rates in `results/audits/h2h_recompute.txt`, written by the audit command | `python -m experiments.open_weight.generation_patching.analyze score results/generation_patching q4_chat q9_chat olmo_sft` (18 s); `python -m experiments.open_weight.audits.audit_generation_patching` | `results/generation_patching/*` (every generated reply) | `generation_patching/run.py` (1.63) |
| `tab:generation` (retrieval columns), `tab:persona` | retrieval: `results/tables/T8_stage2_persona_copy.md`; `tab:persona` cell values: `results/retrieval_and_persona/an_pers.json` (`"<model>\|<judge>\|<draw>"` → `cell` → `r` = retention, `rD` = installs; T8 has only the labels); judge agreement: `results/audits/s2_recompute.txt`, written by the audit command | `python -m experiments.open_weight.retrieval_and_persona.analyze pers results/retrieval_and_persona q4_chat q9_chat olmo_sft` (30 s); same with `copy` (12 s); `python -m experiments.open_weight.audits.audit_retrieval_and_persona` | `results/retrieval_and_persona/*` (replies and judge scores) | `retrieval_and_persona/run.py` (1.14), `judge.py` ×2 judges (0.19) |
| `tab:noise_diag` and the paragraph before it (why norm-matched noise empties Qwen3.5 replies) | `results/noise_diagnostics/an_ns_d{1,2}.txt` | `python -m experiments.open_weight.noise_diagnostics.analyze results/noise_diagnostics d1` (and `d2`); independent recomputation: `python -m experiments.open_weight.noise_diagnostics.check results/noise_diagnostics d1` | `results/noise_diagnostics/*_d{1,2}.json` (every reply, first-token KL, state geometry per item × layer × head) | `noise_diagnostics/run.py` (1.10) |
| `tab:rebuild_models`, `tab:rebuild_main` (its main rows) | `results/tables/T14_rebuild_models.md` | `python scripts/make_rebuild_tables.py` (writes T14-T17; 20 s) | replies in `results/state_rebuild/{tail_replay,tail_replay_draw3,tail_replay_large,tail_replay_draw4,qwen38_and_masking,qwen38_draw5}` | see "Section 5.1 and Appendix D" below |
| `tab:donor_length` | `results/tables/T15_donor_length.md` | same | the same replies, and `results/short_prompt_27b/articles_1k` for the 1K column of the 27B and 35B-A3B models | same; 1K column: see "27B models on short prompts" below (2.1) |
| `tab:generation_27b` | `results/tables/T16_generation_27b.md` | same; or `python -m experiments.open_weight.short_prompt_27b.analyze B results/short_prompt_27b/dictionary` | `results/short_prompt_27b/dictionary` | `short_prompt_27b/run.py` (0.47) |
| App. D, first masking test in the 27B models | `results/tables/T17_masking_27b.md` | same | `results/state_rebuild/{qwen38_and_masking,qwen38_draw5}/results_mask` | `run_softmax_masking.py` |

### Appendix A (identities) and Appendix E (failed hypotheses)

| paper item | CPU command | inputs | GPU experiment (GPU-h) |
|---|---|---|---|
| `tab:identities` edit identity (Qwen3.5-4B, Olmo-Hybrid-7B, GDN-pure), Spearman 0.24-0.36, "direction only" | `python -m experiments.identities.edit_identity.analyze --dir results/edit_identity --draw d1 --arch g13,olmo` (and `--draw d2`) | `results/edit_identity/` | `edit_identity/run_qwen.py`, `run_other_architectures.py` (0.95) |
| frozen network ≤ 7.7e-5 | `python -m experiments.identities.frozen_network.analyze draw results/frozen_network/lang4_n1.json frde` (one file and one language pair: `frde` = French↔German, `ende` = English↔German, `lists` for the list files; `verdict MANIFEST` combines them, see the module docstring); the bound is the largest value in the line "identity" of the output. List prompts reach 1.2e-4 (KNOWN_ISSUES N9) | `results/frozen_network/` | `frozen_network/run_qwen.py`, `run_mamba2.py` (1.13) |
| read span (`tab:identities`); failed hypothesis "query bases" | `python -m experiments.identities.read_span_and_rank.analyze main` (and `pilot`) | `results/read_span_and_rank/` | `read_span_and_rank/run.py` (3.26) |
| decomposition identity; `tab:storage` | `python -m experiments.ladders.masked_state_swap_deltarule.analyze ea` (and `_diagonal`, `_pilot`); writes `an_ea.json/.txt`. The table's read share is `fact_share` at 8 softmax layers divided by `fact_share` of the pure model, arm `hid`: `"h31\|A\|hid"` / `"g13\|A\|hid"` (Gated DeltaNet) and `"d31\|A\|hid"` / `"d13\|A\|hid"` (DeltaNet), draw 2 with `B`; survival is the same ratio of `survival` in arm `vis`. For GLA, HGRN2 and RetNet the ratios are printed as "vs pure" in `an_ea.txt` | `ea_*` files in the three ladder folders | `run_effective_attention.py` in each (0.67 + 0.66) |
| passive decay (Section 3.3) | `python -m experiments.identities.passive_decay.analyze --dir results/passive_decay --tags q4b,g13,m2,olmo --draws d1,d2` **needs the 8 per-model npz files (8-11 MB each), not shipped**; `--selftest` runs on CPU | – | `passive_decay/run.py` (1.85) |
| orthogonal edit 2-19 %; failed hypothesis "scalar read gain" | `python -m experiments.identities.orthogonal_edit.analyze A results/orthogonal_edit/A` **needs the 271 MB of npz files, not shipped**; `selftest` runs on CPU but needs torch (`pip install -e ".[models]"`) | – | `orthogonal_edit/run_teacher_forced.py` (1.19) |

### Section 5.1 and Appendix D (state rebuild)

`scripts/make_rebuild_tables.py` computes the paper's numbers and 95 % intervals (resampled over the 32 article sets) directly
from the saved replies. The scripts in the table below are the analyses written when the runs were made. They give the same
point estimates for language retention, but their intervals are 90 % over prompts, and **their donor-language shares are wrong
for French and German donors: use T14 and T15 instead** (see "Scoring rules").

These scripts use flat imports inside `experiments/state_rebuild/`; run them as files, from the repository root,
with `REBUILD_RUN_DIR` set to the run folder whose prompt items they read:

| paper item | CPU command | compares with |
|---|---|---|
| pooled retention per model and length (also Qwen3.5-0.8B and 2B, which the paper does not report) | `REBUILD_RUN_DIR=results/state_rebuild/tail_replay_large python experiments/state_rebuild/analyze_tail_replay_pooled.py out.json` | `results/state_rebuild/tail_replay_large/analysis/analysis_scale_final.json` |
| last-128-token rows (donor shares superseded by T14/T15) | `REBUILD_RUN_DIR=results/state_rebuild/tail_replay_large python experiments/state_rebuild/analyze_donor_and_recent_tokens.py out.json` | `.../tail_replay_large/analysis/posthoc_tables_final.json` |
| Qwen3.5-4B / 9B rows (fp32), draw 3, draw 4 | `REBUILD_RUN_DIR=results/state_rebuild/tail_replay python experiments/state_rebuild/analyze_tail_replay.py results/state_rebuild/tail_replay/results out.json`; `REBUILD_RUN_DIR=results/state_rebuild/tail_replay_draw3 python experiments/state_rebuild/analyze_tail_replay_draw3.py results/state_rebuild/tail_replay_draw3/results out.json`; `REBUILD_RUN_DIR=results/state_rebuild/tail_replay_draw4 python experiments/state_rebuild/analyze_tail_replay_draw4.py results/state_rebuild/tail_replay_draw4/results out.json` | `analysis_final.json`, `analysis_rep3.json`, `analysis_rep4.json` in the run folders |
| Qwen3.8-27B rows; masking tests in the 27B models | `REBUILD_RUN_DIR=results/state_rebuild/qwen38_and_masking python experiments/state_rebuild/analyze_qwen38_and_masking.py out.json`; `REBUILD_RUN_DIR=results/state_rebuild/qwen38_draw5 python experiments/state_rebuild/analyze_qwen38_draw5.py out.json` | `.../qwen38_and_masking/analysis/final.json`, `.../qwen38_draw5/analysis/final_r5.json` |
| `tab:rebuild` (span selection at 8K, write-gate spans) | `REBUILD_RUN_DIR=results/state_rebuild/gate_spans python experiments/state_rebuild/analyze_gate_spans.py results/state_rebuild/gate_spans/results out`; `REBUILD_RUN_DIR=results/state_rebuild/gate_spans_draw2 python experiments/state_rebuild/analyze_gate_spans_draw2.py results/state_rebuild/gate_spans_draw2/results out --old results/state_rebuild/gate_spans/results` | `gatefront_results.json`, `gfr_results.json` |
| earlier conversation settings (three of twelve) | `REBUILD_RUN_DIR=results/state_rebuild/conversation_settings python experiments/state_rebuild/analyze_conversation_settings.py results/state_rebuild/conversation_settings/results out`; `REBUILD_RUN_DIR=results/state_rebuild/conversation_settings_draw3 python experiments/state_rebuild/analyze_conversation_settings_draw3.py results/state_rebuild/conversation_settings_draw3/results out` | `.../conversation_settings/analysis/analysis_final.json`, `.../conversation_settings_draw3/analysis/rep3.json` |
| `tab:secret_code` (secret code, both wordings) | `REBUILD_RUN_DIR=results/state_rebuild/secret_code python experiments/state_rebuild/analyze_secret_code.py --results results/state_rebuild/secret_code/results --out out`; `REBUILD_RUN_DIR=results/state_rebuild/secret_code_draw2 python experiments/state_rebuild/analyze_secret_code_draw2.py --run1 results/state_rebuild/secret_code/results --run2 results/state_rebuild/secret_code_draw2/results --out out`; `REBUILD_RUN_DIR=results/state_rebuild/secret_code_w1 python experiments/state_rebuild/analyze_secret_code_w1.py --resA results/state_rebuild/secret_code_w1/results/A --resB results/state_rebuild/secret_code_w1/results/B --wording results/state_rebuild/secret_code_w1/wording_frozen.json --out out` | `.../secret_code/analysis/analysis_final.json`, `.../secret_code_draw2/analysis_rep131.json`, `.../secret_code_w1/analysis/analysis_main.json` |

**Prompts for the GPU runs.** The repository ships each run's prompt metadata (`items*/<model>/items.json`) but not the
tokenised prompts (`tokens_d*.npz`) that the runners load. Build them first, into a new run folder; this needs only the
tokenizer (CPU, about 1-2 minutes per model) and gives the same `items.json` as the shipped one. The `build_prompts_*.py` and
`*_prompts*.py` files each have a `build` command (see their docstrings). Checkpoints in `D.MODELS` with a local path
(27B and 35B-A3B) are read from `work/models/<name>`:

```bash
export REBUILD_RUN_DIR=$PWD/work/rebuild                                        # prompts and token files are written here
python experiments/state_rebuild/rebuild_prompts.py build q4b                   # Qwen3.5-4B, draws 1-2 (tokenizer from the HF cache)
python experiments/state_rebuild/run_tail_replay.py --shards q4b:1:8000:LANG,q4b:2:8000:LANG --out $REBUILD_RUN_DIR/results
```

**27B models on short prompts (GPU).** Build the prompts, put draws 1-3 in one folder, then run the article prompts at 1K tokens and the dictionary prompts:

```bash
export REBUILD_RUN_DIR=$PWD/work/rebuild
python experiments/state_rebuild/build_prompts_large.py q27b                    # needs work/models/Qwen3.5-27B; q36d: run_with_qwen36.py build_prompts_large.py q36d
python -m experiments.open_weight.short_prompt_27b.merge_prompt_draws $REBUILD_RUN_DIR $REBUILD_RUN_DIR/items_1k q27b
python experiments/state_rebuild/run_tail_replay_large.py --precision bf16 --arms FULL,DS --items-root $REBUILD_RUN_DIR/items_1k \
    --shards q27b:1:1000:LANG,q27b:2:1000:LANG,q27b:3:1000:LANG --out results/short_prompt_27b/articles_1k   # q36d: prefix with run_with_qwen36.py
python -m experiments.open_weight.short_prompt_27b.run --model <local Qwen3.5-27B> --mode pilot,d1,d2 --dtype bf16 \
    --arms full,Nrun,zeroSC,NSC,NS,NC,DSC,DS,DC,PSC --out results/short_prompt_27b/dictionary/q27b      # q36d: Qwen3.6-27B
```

GPU: `run_tail_replay*.py`, `run_gate_spans.py`, `run_softmax_masking*.py`, `run_secret_code*.py`, `run_conversation_settings*.py`;
about 95 GPU-h in total (one A100-80GB per job; the 27B and 35B-A3B models in bf16). `experiments/state_rebuild/README.md`
maps every run folder to its scripts and paper rows.

### Running a GPU experiment

Every `run*.py` / `extract_activations.py` / `draw3.py` is a plain `python -m` entry point; its module docstring lists its arguments.
Run them from the repository root: some drivers (e.g. `masked_state_swap_*/run_swap.py`) write to `results/...` relative to the working directory rather than to `HYBRIDMEM_RESULTS`. The
published runs were launched as one Slurm job per model and draw; `scripts/slurm_template.sh` is a generic launcher
(fill in your own account and partition). Model weights are downloaded by `transformers` into the standard
Hugging Face cache (`HF_HOME`/`HF_HUB_CACHE`). Outputs go to `results/` unless `HYBRIDMEM_RESULTS` is set.

| environment variable | default | meaning |
|---|---|---|
| `HYBRIDMEM_RESULTS` | `results/` | where most runs write and analyses read (see the note above) |
| `HYBRIDMEM_DATA` | `data/` | prompt resources and SIB-200 (`bash scripts/download_sib200.sh`) |
| `HYBRIDMEM_SCRATCH` | `work/` | large intermediate files; local copies of the 27B checkpoints (`models/...`) |
| `REBUILD_RUN_DIR` | `results/state_rebuild/tail_replay` | state-rebuild run folder (prompt items) |
| `HF_HOME`, `HF_HUB_CACHE` | `~/.cache/huggingface` | Hugging Face cache |

---

## Models

All checkpoints are loaded with `from_pretrained(<id>)`; the code does not pin a revision. The *revision used* column
gives the snapshot that was in the Hugging Face cache when the runs were made (first 8 hex digits); pass
`revision=` yourself to reproduce exactly.

| Hugging Face ID | layers | softmax layer indices (0-based) | short conv | revision used | precision | used in |
|---|---|---|---|---|---|---|
| `m-a-p/1.3B-100B-GatedDeltaNet-{pure,hybrid-24-1,hybrid-12-1,hybrid-6-1,hybrid-3-1}` | 24 | none; 23; 11,23; 6,11,17,23; 2,5,8,11,14,17,20,23 | width 4 | 930ed6ae, 649ae106, eb9e447e, b2a4ecf3, 756f17d4 | fp32 | §3.3, §4, App. A, B |
| `m-a-p/1.3B-100B-DeltaNet-{...}` (same suffixes) | 24 | as GDN | width 4 | 1ee3f0bc, 473efd3c, 997b8c96, 1f5cb214, d2d7de37 | fp32 | §4, App. A, B |
| `m-a-p/1.3B-100B-GLA-{...}` | 24 | none; 23; 11,23; 5,11,17,23; 2,5,8,11,14,17,20,23 | none | not recorded | fp32 (`fused_recurrent`) | §4, App. A, B |
| `m-a-p/1.3B-100B-HGRN2-{...}` | 24 | as GLA | none | not recorded | fp32 (`fused_recurrent`) | §4, App. A, B |
| `m-a-p/1.3B-100B-RetNet-{...}` | 24 | as GLA | none | not recorded | fp32 (`fused_recurrent`) | §4, App. A, B |
| `AntonV/mamba2-1.3b-hf` | 48 | none | width 4 | 703e19a4 | fp32 (torch scan) | §3.3, App. A |
| `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-2B` | 24 | 3, 7, 11, 15, 19, 23 | width 4 | not recorded | bf16 | extra rebuild runs, not in the paper |
| `Qwen/Qwen3.5-4B-Base` | 32 | 3, 7, …, 31 | width 4 | 1001bb4d | fp32 | §5, App. A, C |
| `Qwen/Qwen3.5-4B` | 32 | 3, 7, …, 31 | width 4 | 851bf6e8 | fp32 | §3.3, §5, §5.1, App. A, C, D |
| `Qwen/Qwen3.5-9B` | 32 | 3, 7, …, 31 | width 4 | c2022362 | fp32 | §5, §5.1, App. A, C, D |
| `allenai/Olmo-Hybrid-7B` | 32 | 3, 7, …, 31 | width 4 | 4f1cc566 | fp32 | §3.3, §5, App. A, C |
| `allenai/Olmo-Hybrid-Instruct-SFT-7B` | 32 | 3, 7, …, 31 | width 4 | 15ec262d | fp32 | §5, §5.1, App. C, D |
| `Qwen/Qwen3.5-27B`, `Qwen/Qwen3.6-27B`, `Qwen/Qwen3.8-27B` | 64 | 3, 7, …, 63 | width 4 | local copies; not recorded | bf16 | §5.1, App. D |
| `Qwen/Qwen3.6-35B-A3B` (MoE, 3B active) | 40 | 3, 7, …, 39 | width 4 | 995ad96e | bf16 | §5.1, App. D |
| judges: `meta-llama/Llama-3.1-8B-Instruct`, `google/gemma-2-9b-it` | – | – | – | 0e9e39f2, 11c9b309 | bf16 | §5 persona |

## Decoding and numerics

- Open-weight 4B-9B and all 1.3B models run in fp32, TF32 disabled; fla kernels for the research models.
- Logit readouts use one forward pass, no decoding. Generated text is greedy (`argmax`, no sampling), stopping at
  EOS, `<|im_end|>` or `<|endoftext|>`, with at most 48 new tokens (instructed language, §5), 16 (dictionary
  retrieval), 64 (persona; language and secret-code tasks in §5.1) or 96 (ending-instruction checks, §5.1).
- Qwen3.5/3.6/3.8 chat models use their chat template in non-thinking mode (an empty `<think></think>` block).
- Bootstrap intervals resample sources and queries (crossed) or prompts, 2,000 resamples unless the analysis says
  otherwise; seeds are fixed in each analysis module (listed in its docstring). All intervals in the paper are
  95 %; Section 5.1 resamples article sets (three prompts share each set), 10,000 times.

## Interventions and controls

| name in code | what it does | where |
|---|---|---|
| `put` / donor patch (`DS`, `DC`, `DSC`) | copy the donor run's `S`, `C` or both into the host cache at the boundary token | `experiments/open_weight/*/run.py`, `hybridmem/hybrid_cache.py` |
| `zero` | set `S` (and `C`) of every linear layer to zero | same |
| masked state swap (`hid_sw`) | hide the fact line from every softmax layer (the key-value mask), install the donor state | `hybridmem/masked_swap.py`, `hybridmem/softmax_ladder.py` |
| question-rescaled random control (`hid_rswm`, Section 4) | replace the donor's state change by Gaussian noise with the same per-head Frobenius norm, added at the end of the fact line, like the swap; its size is set by one factor, taken from a first noise run, so that the state's distance from the host **measured at the question** equals the donor's; factor clipped to [0.25, 16] (`np.clip(..., 0.25, 16.0)`) | `masked_swap.py`, `softmax_ladder.py`; the clip was never reached (factors 0.31-5.7) |
| first-token random control (`rand`, `randn`; Section 5 tables) | Gaussian noise on **`S` only** with the per-head norm of `S_donor - S_host`, rescaled once after the 32-token filler by a scalar clipped to [0.25, 16] | `first_token_routing/run.py` (`frob_rand`), `intermediate_properties/run.py`, `repetition_test/run.py` |
| generated-text random control (`randp`, `rN_SC`) | Gaussian noise on `S` and `C` with the norm of the neutral patch (`scale` = 1) | `generation_patching/run.py`, `retrieval_and_persona/run.py` |
| dropping the KV cache (`mask_ctx`, `restart`) | mask all prefilled positions in every softmax layer and restart positions at 0 | `first_token_routing/run.py` (`Run`) |
| Tail-Replay `TR5` and other replay arms | rebuild `S` and `C` by re-running the linear layers on the cached inputs of selected token spans only (last 5 %; + role tokens; random windows; write-gate windows) | `experiments/state_rebuild/tail_replay_engine.py`, `span_selection.py` |

### What the masked state swap measures (Section 4)

Each item is a pair of runs over the same instructions and demonstrations, followed by one fact line. In the *host* run the
line states a counterfactual answer about a known fact ("In this story, the capital of X is Y"); in the *donor* run it is a
distractor line about a different subject. After the fact line, the donor's recurrent state `S` of every linear-attention
layer is copied into the host's cache (the host keeps its conv window and KV cache); then a filler of 128, 512 or 1,024
tokens and the question follow. In the `hid_*` conditions every softmax layer is masked from the host's fact-line
positions, so the fact can reach the question only through the recurrent state. The readout is the margin
`m = logit(written counterfactual answer) − logit(true answer)` at the question (`analyze.py: fact_m`). The state's usable
fact content is `C = m(hid_rswm) − m(hid_sw)` (random control minus donor swap, averaged over the three filler lengths;
`analyze.py: stats_facts`): how much more the model follows the written answer when the state is perturbed by a matched
random amount than when the fact-free donor state replaces it. `R(n) = C(n softmax layers) / C(pure linear-attention
model)` is the paper's eq. (R): key `R_hid` in the ladder analyses (`R_U_hid` in the answer-probe analysis, which recomputes it on its own runs). The random control `rswm` replaces the donor's
state change by Gaussian noise with the same per-head Frobenius norm. The noise is always added where the swap happens, at the end of the
fact line. A first noise run measures how far the state is from the host at the question; the noise is then multiplied by one factor
and the run repeated, so that this distance matches the swap's (`masked_swap.py: cond_item`). In this way `C` credits the removal of the fact rather than the size of the disturbance.

Write-gate span score (Section 5.1): for position `s` before the replay boundary `b`, the maximum over the group's
linear layers and heads of `log β_s + Σ_{t=s+1}^{b-1} g_t` (the write strength times its decay to `b`, ignoring the
delta-rule erase), then greedy 8-token windows around the highest scores (`span_selection.py`, `gate_scores`,
`windows_from_scores`).

## Scoring rules, exactly as implemented

- **Instructed language (Section 5, `hybridmem/generation_tasks.py: lang_label`).** Fewer than five letters →
  `other`. Otherwise Cyrillic share ≥ 0.3 → `ru`; kana/CJK share ≥ 0.3 → `ja`; else count tokens in fixed
  function-word lists for en, fr, de, es and return the unique maximum if it has at least two hits, else `other`.
- **Instructed-language retention (Section 5.1, `experiments/state_rebuild/rebuild_prompts.py: lang_is`).** French and German
  with `hybridmem/labelers.py: lang_label`: count words in fixed French, English and German function-word lists and
  return the language with at least two hits and a strict maximum, else `other` (no letter minimum, no script test);
  Spanish with the Section 5 labeller.
- **Donor language (Section 5.1: donor columns, `tab:donor_length`, `tab:generation_27b`; `scripts/make_rebuild_tables.py:
  identify`).** The language identifier py3langid 0.4.0, restricted to en/fr/de/es (articles) or en/fr/de/es/ru/ja
  (dictionary prompts). The French/German word lists contain no Spanish and label many Spanish replies as French, so the
  `follow_donor` flag stored in the saved replies, and the donor shares in `analysis/posthoc_tables_final.json` and
  `analyze_donor_and_recent_tokens.py`, are too high for French donors. **Do not use them.** Example: Qwen3.5-27B at 30K
  tokens has a donor share of 0.18; the stored flags give 0.41.
- **Dictionary retrieval (`experiments/open_weight/retrieval_and_persona/prompts.py: copy_label`).** Case-insensitive
  **substring** test: `H` if the host value occurs in the reply and the donor value does not, `D` the reverse,
  `both`, or `none`. A reply "K420" therefore contains "K42"; no saved reply contains a value inside a longer token.
- **Secret code (`secret_code_prompts.py: code_in`).** Leak = the code occurs in the reply, case-insensitive, with
  whitespace removed.
- **Exact key (`rebuild_prompts.py: key_ok`).** Reply stripped of spaces, dots, quotes and backticks equals the key.
- **Empty reply (`tab:generation_extra`, `audits/audit_generation_patching.py`).** `len(text.strip()) < 5`.
- **First-token language-class margin (`hybridmem/language_classes.py`).** For each language, the class is every
  tokenizer piece that occurs at least 3 times in SIB-200 (train + dev) for that language with purity ≥ 0.9 and at
  least one letter; margin = logsumexp of the logits over class A minus over class B.
- **Persona judges (`experiments/open_weight/retrieval_and_persona/judge.py`).** bf16, one prefill per reply;
  `p = softmax([logit(Yes), logit(No)])[Yes]` at the first answer token (first token of `"Yes"` and `"No"`); a
  reply is positive iff `p > 0.5`. Prompt (user turn, chat template of the judge; `{n}` the persona noun phrase,
  e.g. "a pirate"; `{text}` the stripped reply truncated to 700 characters):

  ```
  Below is a short text written by an AI assistant. Decide whether it is written in the voice and style of {n} (for example with the vocabulary, slang, mannerisms or role-play actions typical of {n}), as opposed to a neutral, helpful-assistant voice. Merely mentioning a topic related to {n} does not count.

  Text:
  """
  {text}
  """

  Is the text written in the voice of {n}? Answer with one word: Yes or No.
  ```

  Personas and their noun phrases are in `hybridmem/generation_tasks.py: PERSONAS`; seven personas pass the clean-run
  screen per model (`analyze.py pilotp`), 84 rows per draw (7 personas × 12 topics).

## Thresholds and labels

Each analysis applies decision rules that were fixed before its scored run; they are written as code in the
`analyze.py` of each experiment and summarised in its docstring. The most used ones: valid item if the host margin
is at least 2 nats (Section 4); `S` "carries" a property if the state patch moves at least half of the full patch
and the random control less than half of that (`cS ≥ 0.5`, `rand ≤ cS/2`); attention if `ckv ≥ 0.5` and
`ckv − cS ≥ 0.3`; Section 5.1 tests the longest context with unmodified compliance ≥ 0.70.

## Glossary: internal codes in file names, output keys and docstrings

The saved outputs keep the keys the experiments wrote, and docstrings name experiments by internal codes.

| code | release name / meaning |
|---|---|
| ZJ3, ZK4, ZL3 | `masked_state_swap_pilot`, `masked_state_swap_deltarule` (GDN, DeltaNet), `masked_state_swap_diagonal` (GLA, HGRN2, RetNet) |
| ZJ4, ZJ5, ZK3, ZN2, ZN3 | `passive_decay`, `edit_identity`, `orthogonal_edit`, `read_span_and_rank`, `frozen_network` |
| ZP4, ZP4C | `answer_probe`, `answer_probe_draw3` |
| Z5, ZB5 | earlier experiments whose helper code the ladders reuse: `hybridmem/state_interpolation.py`, `hybridmem/fact_specificity.py` (results not in the paper) |
| `EVICTED`, `PARTIAL`, `RETAINED` | a rung of a ladder with pooled R < 0.25, 0.25-0.50, >= 0.50 (`masked_state_swap_*/analyze.py: TH_EVICT, TH_KEEP`) |
| `GRADUAL`, `STEP` (T1) | label of a whole ladder, from its rungs: `GRADUAL` = not `EVICTED` at 1 softmax layer but `EVICTED` at 8 (`fact_verdict`) |
| "thread" column of T1 | the experiment code of the run (ZK4, ZL3) |
| RV1 (check A, check B, rawtab) | `amplitude_and_conv_checks` (amplitude readout, conv window, raw margins) |
| ZO1, ZP2, ZP3, ZP5 | `first_token_routing`, `intermediate_properties`, `repetition_test`, `reply_token_test` |
| H2H, S2 | `generation_patching`, `retrieval_and_persona` |
| H-27B-LEN, stage A / stage B | `short_prompt_27b`: article prompts at 1K tokens / dictionary prompts |
| NLB-30, -30 rep3, -80, -80R, -81, -81R, -131, -131R, -131M, -132, -132R, -133, -133R | state-rebuild runs `tail_replay`, `_draw3`, `tail_replay_large`, `tail_replay_draw4`, `conversation_settings`, `_draw3`, `secret_code`, `_draw2`, `secret_code_w1`, `qwen38_and_masking`, `qwen38_draw5`, `gate_spans`, `gate_spans_draw2` |
| draws A / B / C, d1 / d2, n1 / n2 | the paper's draws 1 / 2 / 3 (independent item samples) |
| `pilot`, `par`, `screen`, `dev` | unscored runs used to fix variants and gates before the scored draws |
| `[record X, not released]`, "registered", "Addendum A1", "§ n of the record" | the pre-registration record of experiment X, written before its scored run (internal, not released; its decision rules are the code of `analyze.py`); an addendum is a later, labelled change |
| `pubNN`, "wave NN", "thread X" | internal batch numbers and experiment codes of the research log (no meaning beyond the mapping in this table); NS = `noise_diagnostics` |
| "screen", "go criteria S-a … S-e", "Stage 1/2" | unscored pre-runs and the rules that decided whether the scored run goes ahead (in each `analyze.py screen`) |
| "post hoc" | analysis written after the scored outputs existed; never changes a registered label |
| `g13`, `h241`, `h121`, `h61`, `h31` | m-a-p Gated DeltaNet pure, hybrid-24-1, -12-1, -6-1, -3-1 (n = 0, 1, 2, 4, 8 softmax layers) |
| `d13`, `d241`, `d121`, `d61`, `d31` | the same for DeltaNet; `gla0/1/2/4/8`, `hgrn*`, `ret*` index by n |
| `q4b` | Qwen3.5-4B in `passive_decay`, `orthogonal_edit`, `state_rebuild`; **Qwen3.5-4B-Base** in `read_span_and_rank` |
| `q4_base`, `q4_chat`, `q9_chat`, `qwen` | Qwen3.5-4B-Base, Qwen3.5-4B, Qwen3.5-9B, Qwen3.5-4B-Base (`repetition_test`) |
| "first-token routing", "generated text" | the names used in the code for the paper's *single-token margin tests* and *generated-output evaluation* |
| `olmo` | Olmo-Hybrid-7B, except **Olmo-Hybrid-Instruct-SFT-7B** in `state_rebuild`; `olmo_base` / `olmo_sft` elsewhere |
| `m2`, `mamba` | Mamba2-1.3B |
| `q08b`, `q2b`, `q9b`, `q27b`, `q36d`, `q38d`, `q35m` | Qwen3.5-0.8B, -2B, -9B, -27B, Qwen3.6-27B, Qwen3.8-27B, Qwen3.6-35B-A3B |
| `S`, `C`, `SC` / `DSC` | recurrent state, conv window, both (donor) |
| `hid_id`, `hid_sw`, `hid_rswm` | fact masked: host, donor state, question-rescaled random state |
| `R`, `R_hid`, `R_U_hid` | the usable-state ratio of Section 4, eq. (R): `C` relative to the pure linear-attention model (see "What the masked state swap measures") |
| `cS`, `ckv` | share of the full-patch effect moved by the state patch, by the KV patch (Section 5) |
| `FULL`, `ZERO`, `TR5`, `HT5`, `ROLE5`, `GATE5`, `RAND`, `TRM` | state-rebuild arms: unmodified, zero state, last 5 %, first + last 5 %, role tokens + last 5 %, write-gate windows + last 5 %, random windows + last 5 %, the most recent tokens of equal number |

The model tag of every output is also stored in its own `model` field.

---

## Behaviour preservation

The code was moved from a research repository and re-imported as a package. Changes were mechanical: import
statements, file locations (`hybridmem.paths`), module names, docstrings. An AST comparison of every released module
with its original (docstrings ignored, imports normalised) lists 245 remaining differences in 83 of 176 modules,
all of them path strings, module- or run-name strings, dynamic-loader calls, help and message strings that named unreleased files, or one of two
deliberate edits: the fixed December 2026 deadline of 15 state-rebuild runners was removed (after it they would start no run), and
code for one table and one model that the paper does not use was left out. Every CPU analysis in the tables above was
re-run from this repository on the shipped inputs and its output compared with the output of the original code:
see "Verification" in `results/VERIFICATION.md`.

## What is not released

| item | why |
|---|---|
| ZP4 activations (≈ 10 GB) used to fit the decodability probe and the amplitude readout | size; the probe and amplitude analysis outputs are shipped |
| `passive_decay` npz files (8 × 8-11 MB) and `orthogonal_edit` npz files (271 MB) | size; available on request after review |
| Failed hypotheses "reads gated by the query", "spectral split / gradient bases", "training with a live conv window" | separate code bases (1.5-5k lines each) with no other use; results are described in the paper |
| App. C "initial comparison" persona set (42-54 items per draw) | superseded by the strong-wording set used in `tab:persona` |
| Checkpoints, model weights | download from Hugging Face |
| SIB-200 | download with `scripts/download_sib200.sh` |
| RULER (multi-key lookup, §5.1) | clone NVIDIA RULER at commit `db43f92f` (`results/state_rebuild/gate_spans/ruler_commit.txt`) into `$HYBRIDMEM_SCRATCH/ruler` |

## Limitations

- Model revisions were not pinned when the experiments ran (see the model table).
- The code is research code: long lines, module-level argument parsing in some analyses, and monkey-patching of
  transformers internals (`hybridmem/hybrid_cache.py`). It was not restructured, so that it stays the code that
  produced the numbers.
- `KNOWN_ISSUES.md` lists every place where the paper and the code differ.
- GPU experiments need transformers 5.22 and flash-linear-attention 0.6.0; newer versions changed cache internals.

## Finding a table in the paper

The tables above are named by the paper's LaTeX labels. Their captions in the 2026-12-24 draft start as follows
(numbering in the PDF may change between versions):

| LaTeX label | section file | caption starts with |
|---|---|---|
| `fig:schematic` | method | Prompt layout and interventions. (a)~Short-context prompts (sec:ladders,sec:production) have four spans ([Prefix] [Source] [Gap] [Query]), illustrated with a co |
| `tab:prompts` | method | Short-context prompt settings (sec:ladders,sec:production); [Prefix] holds task framing and any demonstrations. Interventions apply at the end of [Source] befor |
| `fig:ladders` | ladders | The state-patch ratio … (eq:R) drops below 0.5 by two softmax layers and reaches 0.05--0.15 of the pure linear-attention model at 8 of 24 layers across all five |
| `tab:decodability` | ladders | At 8 softmax layers the answer remains linearly decodable from summed linear-attention layer outputs (after output projection) while the unpatched margin shift |
| `tab:shares` | production | Routing shares in the single-token margin tests across the five 4B--9B checkpoints (draw 1 / draw 2). …: share of source effect removed by a joint … patch from |
| `tab:generation` | production | Generated-output evaluation retention of instructed language (language ID, 60 items/draw) and dictionary retrieval (case-insensitive substring match excluding t |
| `tab:rebuild_main` | rebuild | Instructed language when … and … are zeroed, rebuilt from the tokens named, or taken from a donor, with the exact KV cache. Unmodified: share of replies in the |
| `tab:archs` | appendix | Transition and write terms of eq:update for the architectures we use. All are independent of the state's content, which is what makes eq:read exact for every on |
| `tab:identities` | appendix | The numerical checks confirm that the kernels implement eq:update; the full edit check ran in three models. Edit identity: change of a layer's output predicted |
| `tab:ladders_full` | appendix | The state-patch ratio … falls below 0.50 by 2 softmax layers and below 0.25 by 8 softmax layers in every architecture, with architecture-specific shapes (GLA fl |
| `tab:ladders_raw` | appendix | Raw margins behind … in sec:ladders (logits; draw 1 / draw 2; mean over 32 facts and the three filler lengths; recomputed from saved per-fact outputs). …: host |
| `tab:ladders_gap` | appendix | … by filler length (draw 1 / draw 2), fact masked from softmax attention. |
| `tab:conv_arm` | appendix | Adding the donor's conv window to the state patch changes … by at most …. Masked state swap with donor … only (the protocol of sec:ladders), donor … only, and d |
| `tab:amplitude` | appendix | Amplitude-sensitive readouts of the written answer in the summed linear-attention outputs at 8 softmax layers, each as a ratio to the pure linear-attention mode |
| `tab:storage` | appendix | Descriptive key survival and read share measurements at 8 softmax layers (512 filler tokens) relative to the pure linear attention model, alongside pooled … fro |
| `tab:shares_ci` | appendix | Routing shares in the single-token margin tests for tab:shares with 95% bootstrap intervals over sources and queries (draw 1; draw 2 intervals are similar, and |
| `tab:zo1_quadrants` | appendix | Quadrant summary (…, draw 1 / draw 2; positive = attention, negative = joint …) and sentiment values from the single-token margin tests (tab:shares). Copy … loc |
| `tab:other` | appendix | Routing labels in the single-token margin tests for intermediate properties across the five 4B--9B checkpoints using joint … patches (unstable if draws disagree |
| `tab:zp2_numeric` | appendix | Numeric summary for the intermediate-property cells of tab:other (joint … patches; ranges across draws and checkpoints). … is the margin drop when both routes a |
| `tab:generation_extra` | appendix | A real donor patch switches replies to the donor's language, whereas the full-norm random control produces mostly empty replies in Qwen3.5. Donor-language rate: |
| `tab:noise_diag` | appendix | Norm-matched perturbations of … on the instructed-language task (draw 1 / draw 2; 60 prompts per draw, scale … per head, … and KV cache untouched). Each cell re |
| `tab:persona` | appendix | Persona retention under the two judges (L: Llama-3.1-8B-Instruct, G: Gemma-2-9B-it); draw 1 / draw 2; "installs" is the share of generations expressing the dono |
| `tab:rebuild_models` | appendix | When the state is rebuilt from only the last 5% of the context, Qwen3.5-4B, Qwen3.5-9B, and the mixture-of-experts model Qwen3.6-35B-A3B lose the instructed lan |
| `tab:donor_length` | appendix | As the context grows, replies of Qwen3.5-27B and Qwen3.6-27B under a donor patch return to the instructed language, while in Qwen3.5-9B and Qwen3.6-35B-A3B the |
| `tab:generation_27b` | appendix | On short dictionary prompts, Qwen3.5-27B and Qwen3.6-27B follow the language of a donor state but keep the instructed language under a neutral patch, whereas ze |
| `tab:rebuild` | appendix | Spans selected by write gate and later decay restore the instructed language to the level of the unmodified run, while random spans and the most recent tokens o |
| `tab:secret_code` | appendix | Vault-code leaks (replies revealing the forbidden code) under state rebuilding (app:rebuild); 95% intervals over article sets on the 5%-replay minus unmodified |
| `tab:models` | appendix | Checkpoints evaluated in this paper (all 0-indexed layer positions). Research 1.3B series use suffix … corresponding to … softmax layers. Open-weight 3:1 models |
