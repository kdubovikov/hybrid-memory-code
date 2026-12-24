**S2 persona (strong wording, kept personas, lexicon + judges): pair labels.**

| model|scorer | labels |
|---|---|
| q4_chat|lexicon | {"zero": "NOT_TESTABLE", "donor": "NOT_TESTABLE", "sc": "NOT_TESTABLE", "rand": "NOT_TESTABLE", "memory": "NOT_TESTABLE"} |
| q4_chat|llama | {"zero": "INTERMEDIATE", "donor": "SPLIT", "sc": "UNSTABLE", "rand": "RANDOM_REMOVES_MORE", "memory": "INTERMEDIATE"} |
| q4_chat|gemma | {"zero": "ZERO_NOT_DAMAGING", "donor": "SPLIT", "sc": "NEITHER", "rand": "RANDOM_REMOVES_MORE", "memory": "CACHE_CARRIED"} |
| q9_chat|lexicon | {"zero": "NOT_TESTABLE", "donor": "NOT_TESTABLE", "sc": "NOT_TESTABLE", "rand": "NOT_TESTABLE", "memory": "NOT_TESTABLE"} |
| q9_chat|llama | {"zero": "INTERMEDIATE", "donor": "SPLIT", "sc": "UNSTABLE", "rand": "RANDOM_REMOVES_MORE", "memory": "INTERMEDIATE"} |
| q9_chat|gemma | {"zero": "ZERO_NOT_DAMAGING", "donor": "SPLIT", "sc": "NEITHER", "rand": "RANDOM_REMOVES_MORE", "memory": "CACHE_CARRIED"} |
| olmo_sft|lexicon | {"zero": "NOT_TESTABLE", "donor": "NOT_TESTABLE", "sc": "NOT_TESTABLE", "rand": "NOT_TESTABLE", "memory": "NOT_TESTABLE"} |
| olmo_sft|llama | {"zero": "STATE_NECESSARY", "donor": "FOLLOWS_STATE", "sc": "MIXED", "rand": "REAL_BEATS_RANDOM", "memory": "STATE_CARRIED"} |
| olmo_sft|gemma | {"zero": "STATE_NECESSARY", "donor": "SPLIT", "sc": "MIXED", "rand": "REAL_BEATS_RANDOM", "memory": "STATE_CARRIED"} |

Verdicts: `{"lexicon": {"TWO_MEMORIES_QWEN": false, "STATE_CARRIED_OLMO": false, "memory": {"q4_chat": "NOT_TESTABLE", "q9_chat": "NOT_TESTABLE", "olmo_sft": "NOT_TESTABLE"}, "zero": {"q4_chat": "NOT_TESTABLE", "q9_chat": "NOT_TESTABLE", "olmo_sft": "NOT_TESTABLE"}, "donor": {"q4_chat": "NOT_TESTABLE", "q9_chat": "NOT_TESTABLE", "olmo_sft": "NOT_TESTABLE"}}, "llama": {"TWO_MEMORIES_QWEN": false, "STATE_CARRIED_OLMO": true, "memory": {"q4_chat": "INTERMEDIATE", "q9_chat": "INTERMEDIATE", "olmo_sft": "STATE_CARRIED"}, "zero": {"q4_chat": "INTERMEDIATE", "q9_chat": "INTERMEDIATE", "olmo_sft": "STATE_NECESSARY"}, "donor": {"q4_chat": "SPLIT", "q9_chat": "SPLIT", "olmo_sft": "FOLLOWS_STATE"}}, "gemma": {"TWO_MEMORIES_QWEN": false, "STATE_CARRIED_OLMO": true, "memory": {"q4_chat": "CACHE_CARRIED", "q9_chat": "CACHE_CARRIED", "olmo_sft": "STATE_CARRIED"}, "zero": {"q4_chat": "ZERO_NOT_DAMAGING", "q9_chat": "ZERO_NOT_DAMAGING", "olmo_sft": "STATE_NECESSARY"}, "donor": {"q4_chat": "SPLIT", "q9_chat": "SPLIT", "olmo_sft": "SPLIT"}}}`

**S2 copy pole: pair labels.**

| model | label |
|---|---|
| q4_chat | ATTENTION_POLE |
| q9_chat | INTERMEDIATE |
| olmo_sft | INTERMEDIATE |

Verdict `COPY_POLE_FAILS`

**S2 copy pole: retention r of the dictionary value (exact match) relative to the unpatched run, draw 1 / draw 2; donor-value rate in brackets; 48 items per draw.**

| arm | q4_chat | q9_chat | olmo_sft |
|---|---|---|---|
| full | 1.00 / 1.00 (donor 0.00 / 0.00) | 1.00 / 1.00 (donor 0.00 / 0.00) | 1.00 / 1.00 (donor 0.00 / 0.00) |
| Nrun | 0.00 / 0.00 (donor 0.00 / 0.00) | 0.00 / 0.00 (donor 0.00 / 0.00) | 0.00 / 0.00 (donor 0.00 / 0.00) |
| zeroSC | 0.92 / 0.94 (donor 0.00 / 0.00) | 0.79 / 0.69 (donor 0.00 / 0.00) | 0.56 / 0.62 (donor 0.00 / 0.00) |
| zeroS | 1.00 / 1.00 (donor 0.00 / 0.00) | 1.00 / 1.00 (donor 0.00 / 0.00) | 1.00 / 1.00 (donor 0.00 / 0.00) |
| zeroC | 1.00 / 1.00 (donor 0.00 / 0.00) | 1.00 / 1.00 (donor 0.00 / 0.00) | 1.00 / 1.00 (donor 0.00 / 0.00) |
| rec | 0.00 / 0.00 (donor 0.00 / 0.00) | 0.00 / 0.00 (donor 0.00 / 0.00) | 0.00 / 0.00 (donor 0.00 / 0.00) |
| NSC | 0.98 / 1.00 (donor 0.00 / 0.00) | 1.00 / 1.00 (donor 0.00 / 0.00) | 1.00 / 1.00 (donor 0.00 / 0.00) |
| NS | 1.00 / 1.00 (donor 0.00 / 0.00) | 1.00 / 1.00 (donor 0.00 / 0.00) | 1.00 / 1.00 (donor 0.00 / 0.00) |
| NC | 1.00 / 1.00 (donor 0.00 / 0.00) | 1.00 / 1.00 (donor 0.00 / 0.00) | 1.00 / 1.00 (donor 0.00 / 0.00) |
| DSC | 1.00 / 1.00 (donor 0.00 / 0.00) | 1.00 / 1.00 (donor 0.00 / 0.00) | 1.00 / 1.00 (donor 0.00 / 0.00) |
| DS | 1.00 / 1.00 (donor 0.00 / 0.00) | 1.00 / 1.00 (donor 0.00 / 0.00) | 1.00 / 1.00 (donor 0.00 / 0.00) |
| DC | 1.00 / 1.00 (donor 0.00 / 0.00) | 1.00 / 1.00 (donor 0.00 / 0.00) | 1.00 / 1.00 (donor 0.00 / 0.00) |
| rN_SC | 0.00 / 0.00 (donor 0.00 / 0.00) | 0.00 / 0.00 (donor 0.00 / 0.00) | 1.00 / 1.00 (donor 0.00 / 0.00) |
| rN_SC03 | 1.00 / 1.00 (donor 0.00 / 0.00) | 0.00 / 0.00 (donor 0.00 / 0.00) | 1.00 / 1.00 (donor 0.00 / 0.00) |
| rN_SC01 | 1.00 / 1.00 (donor 0.00 / 0.00) | 1.00 / 0.98 (donor 0.00 / 0.00) | 1.00 / 1.00 (donor 0.00 / 0.00) |

<!-- sources: {"results/retrieval_and_persona/an_pers.json": [63459, "33f5cda184"], "results/retrieval_and_persona/an_copy.json": [18456, "03f456b521"]} -->
