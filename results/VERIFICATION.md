# Verification of this release against the code that produced the paper

The code in this repository was moved from the authors' research repository. These checks show that it computes what
the original code computed. They were run on 2026-12-24 on CPU, in a fresh virtual environment with only the CPU
dependencies (`pip install -e ".[dev]"`).

## 1. Analyses re-run on the shipped inputs

`bash scripts/reproduce_cpu.sh` re-runs every CPU analysis listed in the README and compares each output with the file
the original code wrote. Result: **all 57 checks passed**: 55 outputs byte for byte, and 2 independent recomputations that agree (about 6 minutes with 8 jobs).

| group | analyses | result |
|---|---|---|
| Section 4 / App. B | masked state swap ×3 (`scored`), raw margins (T11), conv window | 5 / 5 byte-identical |
| Section 5 / App. C | first-token routing, intermediate properties, reply token, repetition, generation patching, persona, retrieval, noise diagnostics ×2 draws | 9 / 9 byte-identical |
| App. A, failed hypotheses | edit identity ×2 draws, read span and rank (`main`, `pilot`) | 4 / 4 identical to the output of the original script on the same inputs (these outputs had not been saved, so the original script was run once for the comparison; the shipped files are the release's) |
| App. A | frozen network: Qwen3.5-4B, Qwen3.5-9B and Mamba2, two draws, every prompt set (16 outputs) | 16 / 16 byte-identical to the shipped files, which this release's code wrote (the originals were not saved); three of them were also compared with the original script: equal apart from the input path they record |
| App. B | key survival and read share ×3 (`ea`, `tab:storage`), topic contrast (`posthoc.py`) | 4 / 4 identical to the output of the original script on the same inputs |
| Section 5 / App. C, recomputations | audits of generation patching and of retrieval and persona; noise diagnostics `check` ×2 draws | 4 / 4: the audit outputs equal the original audit's, except five lines of `s2_recompute.txt` that quote `an_copy.json` (the original audit ran before two models had been added to that file; its own numbers are the same); the noise check reports ALL MATCH |
| Section 5.1 / App. D | Tail-Replay (draws 1-2, 3, 4), pooled scale analysis, donor and recent tokens, span selection ×2, secret code ×3, Qwen3.8 and masking ×2, conversation settings ×2, 27B models on short prompts | 15 / 15 byte-identical with the analysis files written by the original scripts when the runs were made |
| tables T1-T8 | `scripts/make_tables.py` | identical in content to the tables generated for the paper (only the provenance comment differs); `tests/test_tables.py` |
| tables T14-T17 | `scripts/make_rebuild_tables.py` | written for this release; every cell of `tab:rebuild_models`, `tab:rebuild_main`, `tab:donor_length` and `tab:generation_27b` compared with the paper's LaTeX: all equal except one interval end (0.34 against 0.35, bootstrap resampling noise) |

## 2. Code comparison

Every released module was compared with its original by parsing both into Python syntax trees, ignoring docstrings and
normalising import statements. 176 modules: 93 identical; 83 with 245 listed differences, every one of which is a
file path, a module or run name inside a string, a dynamic-loader call that now names the packaged module, or a help or
message string that named an unreleased file. No difference touches a computation. Before the comparison, 17 deliberate edits
were applied to the originals: a fixed December 2026 deadline removed from 15 state-rebuild runners, one table (T9)
that the paper does not contain, and one optional model that was never run.

The prompt builders were run for Qwen3.5-4B (draws 1-2) and Qwen3.5-27B (draws 1-3): the three `items.json` files are byte-identical
to the shipped ones.

## 3. Figure

`scripts/make_figure_ladders.py` draws Figure 2 from the same (byte-identical) analysis outputs as the paper's figure.
The paper's PDF was drawn with the script's `--table` option from the values printed in `tab:ladders_full` (two decimals), so
points and error bars differ by at most the rounding (0.005); everything else is the same on visual comparison.

## 4. What these checks do not cover

- GPU experiments were not re-run (they need the model weights and about 138 GPU-hours in total). Their code differs
  from the original only as described in section 2.
- `answer_probe/analyze.py` and `amplitude_readout.py` need about 10 GB of saved activations, and the passive-decay and
  orthogonal-edit analyses need npz files of 82 MB and 271 MB; these are not in the repository (README, "What is not
  released"). Their outputs are shipped and their synthetic self-tests run (`tests/test_paths_and_selftests.py`).
