**Answer decodable from the linear layers' summed read output at 8 softmax layers: rho_ANS(8) = z(rung 8) / z(pure), and the usable effect R_U(8).**

| ladder | draw | rho_ANS(8) | 95 % CI | R_U(8) | label |
|---|---|---|---|---|---|
| GDN | A | 0.554 | [0.42, 0.69] | 0.062 | PARTIAL |
| GDN | B | 0.826 | [0.76, 0.89] | 0.076 | ANSWER_IN_READ |
| DeltaNet | A | 1.000 | [1.00, 1.00] | 0.109 | ANSWER_IN_READ |
| DeltaNet | B | 1.000 | [1.00, 1.00] | 0.139 | ANSWER_IN_READ |
| GDN | C (Stage 1) | 0.589 | [0.44, 0.72] | 0.063 | PARTIAL |

GDN ladder three-draw verdict: registered rule `DRAW-DEPENDENT`, majority `PARTIAL`, pooled mean rho = 0.66.

<!-- sources: {"results/answer_probe/an_scored.json": [195477, "ccc01b995e"], "results/answer_probe_draw3/an_zp4c.json": [45018, "214e8facc0"]} -->
