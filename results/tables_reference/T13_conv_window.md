**Does the host conv window carry the fact past the state patch? Masked state swap (fact line hidden from every softmax layer) with donor S only, donor C only, and donor S+C at the same boundary; m-a-p 1.3B, ZK4 draw A (32 facts), mean over gaps 128 / 512 / 1,024; logits, 95 % CI over facts.**

| series | softmax layers | host margin h | drop h - d: S only | drop: C only | drop: S+C | R: S only | R: C only | R: S+C | dR = R(S+C) - R(S) | registered label |
|---|---|---|---|---|---|---|---|---|---|---|
| GDN | 0 | 1.75 | 10.74 [9.82, 11.70] | 0.12 [0.01, 0.24] | 10.81 [9.88, 11.75] | 1 | -0.003 [-0.012, 0.007] | 0.993 [0.987, 0.999] | -0.007 [-0.013, -0.001] | (pure) |
| GDN | 2 | -4.59 | 4.51 [3.87, 5.14] | 0.04 [-0.01, 0.09] | 4.51 [3.87, 5.15] | 0.407 [0.356, 0.459] | 0.005 [0.000, 0.010] | 0.408 [0.357, 0.463] | +0.002 [-0.002, 0.005] | NO_MATERIAL_DIFFERENCE |
| GDN | 8 | -9.10 | 1.28 [1.05, 1.54] | 0.02 [-0.02, 0.06] | 1.28 [1.05, 1.54] | 0.105 [0.085, 0.125] | -0.008 [-0.014, -0.003] | 0.097 [0.078, 0.117] | -0.008 [-0.012, -0.004] | NO_MATERIAL_DIFFERENCE |
| DeltaNet | 0 | 1.79 | 10.81 [9.79, 11.82] | 0.06 [-0.02, 0.14] | 10.82 [9.82, 11.85] | 1 | 0.003 [-0.003, 0.010] | 1.000 [0.993, 1.007] | -0.000 [-0.007, 0.007] | (pure) |
| DeltaNet | 2 | -8.30 | 1.99 [1.61, 2.39] | -0.03 [-0.07, 0.01] | 1.98 [1.61, 2.38] | 0.206 [0.174, 0.235] | -0.003 [-0.006, 0.000] | 0.205 [0.173, 0.235] | -0.001 [-0.003, 0.001] | NO_MATERIAL_DIFFERENCE |
| DeltaNet | 8 | -8.61 | 1.19 [0.98, 1.43] | 0.02 [0.01, 0.03] | 1.21 [0.99, 1.44] | 0.112 [0.089, 0.135] | 0.001 [0.000, 0.003] | 0.113 [0.089, 0.136] | +0.001 [-0.001, 0.002] | NO_MATERIAL_DIFFERENCE |

R = (random-control margin - patched margin) / the same quantity for donor S in the family's pure model. The random controls are Frobenius-matched per head: to the S displacement, to the C displacement, or to both. With ZK4's read-matched control, the S-only R values are ZK4's (0.410 / 0.112 GDN, 0.190 / 0.111 DeltaNet). Registered rule: S_ONLY_UNDERSTATES if dR >= 0.05 with CI lower > 0; NO_MATERIAL_DIFFERENCE if the whole CI lies in [-0.05, 0.05]. The S-only arm reproduces ZK4's saved margins exactly. In the pure models, the S+C patch equals the donor's own run (difference 0.0 logits), so the C arm replaces the whole conv window.

**What it supports:** the S-only masked swap does not understate the recurrent-buffer effect, because adding the donor's conv window changes R by -0.008 to +0.002 (all intervals within ±0.013) at 2 and 8 softmax layers in both series, and the window alone moves the masked margin by at most 0.04 logits. **What it does not support:** a statement about unmasked runs, other gaps or other models, or about the conv window's role in the open-weight 4B-9B checkpoints, whose first-token shares patch S and C jointly; this is one draw of 32 capital and language facts in two m-a-p ladders.

<!-- numbers copied from results/amplitude_and_conv_checks/an_conv.json -->
