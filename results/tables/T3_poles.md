**Carrier of a copied token and of the language of the passage: share carried by the state (c_S, state replaced) and by attention (c_kv, masked), with the norm-matched random-state control; draw 1 / draw 2.**

| model | content | c_S | c_kv | c_randn |
|---|---|---|---|---|
| olmo_base | copy: fact on one line | 0.21 / 0.22 | 0.66 / 0.64 | 0.00 / 0.00 |
| olmo_base | copy: name in every sentence | 0.48 / 0.46 | 0.19 / 0.20 | 0.00 / 0.00 |
| olmo_base | copy: format of one demonstration | 0.14 / 0.14 | 0.78 / 0.78 | 0.00 / 0.00 |
| olmo_base | language of the whole passage | 0.88 / 0.87 | 0.01 / 0.01 | 0.03 / 0.03 |
| olmo_sft | copy: fact on one line | 0.20 / 0.23 | 0.59 / 0.57 | 0.00 / 0.00 |
| olmo_sft | copy: name in every sentence | 0.42 / 0.42 | 0.28 / 0.28 | 0.00 / -0.00 |
| olmo_sft | copy: format of one demonstration | 0.14 / 0.14 | 0.90 / 0.89 | -0.01 / -0.01 |
| olmo_sft | language of the whole passage | 0.98 / 0.97 | 0.21 / 0.21 | 0.02 / 0.04 |
| q4_base | copy: fact on one line | 0.08 / 0.09 | 0.89 / 0.90 | -0.03 / -0.04 |
| q4_base | copy: name in every sentence | 0.11 / 0.11 | 0.78 / 0.72 | 0.08 / 0.06 |
| q4_base | copy: format of one demonstration | 0.03 / 0.03 | 0.92 / 0.91 | -0.01 / 0.01 |
| q4_base | language of the whole passage | 0.89 / 0.88 | -0.04 / -0.03 | 0.18 / 0.19 |
| q4_chat | copy: fact on one line | 0.05 / 0.07 | 0.84 / 0.84 | 0.00 / 0.01 |
| q4_chat | copy: name in every sentence | 0.06 / 0.06 | 0.70 / 0.65 | 0.12 / 0.12 |
| q4_chat | copy: format of one demonstration | 0.03 / 0.03 | 0.93 / 0.94 | -0.08 / -0.08 |
| q4_chat | language of the whole passage | 0.91 / 0.91 | 0.04 / 0.04 | 0.25 / 0.22 |
| q9_chat | copy: fact on one line | 0.08 / 0.10 | 0.82 / 0.80 | -0.04 / -0.04 |
| q9_chat | copy: name in every sentence | 0.11 / 0.12 | 0.72 / 0.68 | 0.61 / 0.51 |
| q9_chat | copy: format of one demonstration | 0.05 / 0.05 | 0.95 / 0.95 | 0.45 / 0.46 |
| q9_chat | language of the whole passage | 0.83 / 0.82 | 0.04 / 0.04 | 0.33 / 0.31 |

Registered verdict string of ZO1: `MIXED` (a coin flip under resampling; the poles rest on delta_copy and the language cells).

<!-- sources: {"results/first_token_routing/an_scored.json": [55689, "26b882a61c"]} -->
