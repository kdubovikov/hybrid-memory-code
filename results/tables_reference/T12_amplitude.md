**Amplitude-sensitive readouts of the written answer in the summed linear-attention output at the question token (fact line masked from every softmax layer), 8 softmax layers of 24, as ratios to the pure linear-attention checkpoint; 95 % CI over subjects.**

| series | draw | decodability rho_ANS(8) | behavioural effect R_U(8) | answer-component amplitude a(8), raw units | q = a / R_U | registered label | amplitude / final-norm RMS | q (RMS units) | direct logit contribution | DLA / U at 8 layers |
|---|---|---|---|---|---|---|---|---|---|---|
| GDN | A | 0.55 | 0.062 [0.05, 0.07] | 0.147 [0.13, 0.16] | 2.38 [2.16, 2.69] | INFLUENCE_DROP | 0.087 [0.08, 0.10] | 1.41 [1.26, 1.62] | 0.081 [0.07, 0.09] | 0.94 |
| GDN | B | 0.83 | 0.076 [0.07, 0.09] | 0.181 [0.16, 0.20] | 2.37 [2.20, 2.58] | INFLUENCE_DROP | 0.111 [0.10, 0.12] | 1.45 [1.37, 1.56] | 0.106 [0.09, 0.12] | 0.95 |
| GDN | C | 0.59 | 0.063 [0.05, 0.08] | 0.148 [0.13, 0.17] | 2.34 [2.11, 2.61] | INFLUENCE_DROP | 0.081 [0.07, 0.09] | 1.27 [1.14, 1.42] | 0.075 [0.06, 0.09] | 0.93 |
| DeltaNet | A | 1.00 | 0.109 [0.08, 0.14] | 0.298 [0.24, 0.35] | 2.73 [2.44, 3.00] | INFLUENCE_DROP | 0.178 [0.15, 0.21] | 1.63 [1.47, 1.81] | 0.131 [0.11, 0.15] | 0.90 |
| DeltaNet | B | 1.00 | 0.139 [0.12, 0.16] | 0.389 [0.34, 0.44] | 2.80 [2.60, 3.02] | INFLUENCE_DROP | 0.238 [0.21, 0.26] | 1.71 [1.60, 1.83] | 0.188 [0.17, 0.21] | 0.89 |

Amplitude a = sqrt of the cross-subject (unbiased) energy of the answer-class means of the fact-induced change in the summed output; registered rule: INFLUENCE_DROP if the CI of q lies at or above 2, SIGNAL_ACCOUNTS if it lies at or below 2. The RMS-unit column (amplitude divided by the RMS of the final residual stream, which the final RMSNorm divides by) and the split of the direct logit contribution (DLA; through the final RMSNorm only, scale frozen at the fact-line run) are post hoc. In the pure checkpoints DLA is 0.66-0.79 of U. Within-class signal-to-noise along held-out class-mean directions stays at 0.74-1.09 of pure at 8 layers.

**What it supports:** in raw units the answer-specific component of the linear-attention output shrinks less than the behavioural effect (to 0.15-0.39 of pure against 0.06-0.14), but its direct logit contribution shrinks in step with behaviour (0.08-0.19), mostly because the hybrids' final residual stream is 1.6-1.8 times larger and the final normalisation dilutes the same component to about 0.6 of its pure-model logit effect. **What it does not support:** a claim that later layers stop using an intact answer signal, because relative to the scale the final normalisation divides by, the component falls to within a factor 1.3-1.7 of the behavioural effect, so weaker signal relative to the rest of the residual stream accounts for most of the decline.

<!-- numbers copied from results/amplitude_and_conv_checks/an_ampl.json, an_ampl_registered.json -->
