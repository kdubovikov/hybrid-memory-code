**Usable keyed-fact content of the state (fact hidden from softmax layers) as a fraction of the pure model's, by number of softmax layers (of 24); pooled over two draws, 95 % CI.**

| ladder | thread | 1 | 2 | 4 | 8 | label |
|---|---|---|---|---|---|---|
| GDN (m-a-p 1.3B; ZK4 draws, ZJ3 pooled 0.63 / 0.39 / 0.19 / 0.11) | ZK4 | 0.66 [0.62, 0.70] | 0.38 [0.35, 0.42] | 0.21 [0.18, 0.23] | 0.11 [0.10, 0.12] | GRADUAL |
| DeltaNet (m-a-p 1.3B) | ZK4 | 0.68 [0.63, 0.73] | 0.17 [0.15, 0.19] | 0.10 [0.09, 0.11] | 0.11 [0.10, 0.13] | GRADUAL |
| GLA (m-a-p 1.3B) | ZL3 | 0.39 [0.35, 0.44] | 0.39 [0.35, 0.43] | 0.16 [0.14, 0.18] | 0.15 [0.13, 0.18] | GRADUAL |
| HGRN2 (m-a-p 1.3B) | ZL3 | 0.49 [0.44, 0.53] | 0.25 [0.23, 0.28] | 0.07 [0.05, 0.08] | 0.06 [0.05, 0.07] | GRADUAL |
| RetNet (m-a-p 1.3B) | ZL3 | 0.36 [0.33, 0.40] | 0.10 [0.08, 0.12] | 0.14 [0.12, 0.16] | 0.05 [0.04, 0.06] | GRADUAL |

Count and placement are confounded in every released ladder; one training run per rung; one lab.

<!-- sources: {"results/masked_state_swap_pilot/an_scored.json": [43033, "c1cd137b2d"], "results/masked_state_swap_deltarule/an_scored.json": [104596, "896387ae18"], "results/masked_state_swap_diagonal/an_scored.json": [3325, "12c3f2b7d1"]} -->
