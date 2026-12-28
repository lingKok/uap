# Checks report: numerical verification of `DERIVATION_v1.md`

Run command (from `D:/paper/meta_uap/theory`):

```text
python adam_walk_sim.py > adam_walk_sim.log 2>&1
```

Environment: numpy only, CPython 3.13 on the present Windows box, deterministic
seeds.  Reported runtime **12.10 s**.  Full raw stdout is reproduced at the end
of this file and is identical to `theory/adam_walk_sim.log`.

## PASS / FAIL summary

| Check | What was checked | Result | Verdict |
|---|---|---|---|
| A | Exact Adam, constant-modulus random signs, $u_T-\eta\sum s_t$ at $\eta=.01/.05$ | max abs $0.13479/0.67393$; p99 $0.08567/0.42833$; deterministic bound $0.17999/0.89997$ | **PASS** (within the proved bound, §b) |
| B1 | DP for absorbed simple random walk vs method-of-images | max difference $3.33\times10^{-16}$ | **PASS** |
| B2 | `2PhiBar` approximation vs two-sided DP | at $a=10$: $0.47950$ vs $0.89400$ (error $0.41450$); one-sided by construction | **FAIL** (correctly so; `2PhiBar` is not a two-sided formula) |
| C1 | Stationary histogram vs closed-form $\rho_\infty$ (tanh field) | $a=2,\eta=.01$: sd $0.05024$ vs $0.05051$, $L^1=0.0274$, KL $=0.00122$ | **PASS** |
| C2 | $\eta$-scaling of width at $a=1$ | rel. errors $0.0016$--$0.0081$; log-log slope $0.5070$ vs $0.5$ | **PASS** |
| D1 | Population model fitted to $\eta=.01$ only (18 cells, 6 surrogates) | MAE $=0.0175$ (max residual $0.054$) | **PASS** (descriptive fit) |
| D2 | Out-of-sample $\eta=.05$ for resnet50/resnet101 (6 cells) | MAE $=0.3643$; e.g. resnet50 eps .3 $0.154$ vs target $0.908$ | **FAIL** |
| D3 | Out-of-sample $\eta=.05$ for vit_b_16 (3 cells) | MAE $=0.0114$ | **PASS** |

**One-line verdict.** The algebra (A, B1) and the sign-diffusion stationary
density/scaling (C) are verified.  The `2PhiBar` comparison used in the earlier
scratch discussion is one-sided and does not approximate the two-sided
saturation event; the correct two-sided DP is about twice as large.  The
restoring-field population model fits all six $\eta=.01$ rows (MAE 0.0175) and
predicts ViT's $\eta=.05$ row (MAE 0.011), but fails the two ResNet
$\eta=.05$ rows at $\eps=.2,.3$ by 0.3--0.75.  A nontrivial $T\to\infty$
steady-state saturation distribution for the absorbing optimizer does not
exist; what is observed is finite-horizon first-passage.

## Real output (verbatim)

```text

==============================================================================
A. constant-modulus Adam: u_T vs eta * sum_t(s_t), eta=0.01 and 0.05
==============================================================================
   eta        N    rms_err    p99_abs    max_abs   eta/(1-b1)   eta*sum|W-1|  status
  0.01    60000    0.03501    0.08567    0.13479      0.10000        0.17999    PASS
  0.05    60000    0.17503    0.42833    0.67393      0.50000        0.89997    PASS
all-plus control (eta=.01): max_abs_err=2.000e-08 (expected O(eta*T*eps_adam))
Note: bound eta*sum|W-1| is deterministic worst-case; random signs give smaller max.

==============================================================================
B. absorbed SRW: DP vs method-of-images vs Phi-bar approximations
==============================================================================
AdamSign = exact Adam recursion on iid +/-1 gradients, zero gradient after hit.
  eta   eps   a    T         DP      image   AdamSign   |DP-img|   2PhiBar   4PhiBar
 0.01  0.10  10  200  0.8940007  0.8940007    0.74331   1.11e-16   0.47950   0.95900
 0.01  0.20  20  200  0.3162903  0.3162903    0.24411   1.11e-16   0.15730   0.31460
 0.01  0.30  30  200  0.0681626  0.0681626    0.05233   8.33e-17   0.03389   0.06779
 0.05  0.10   2  200  1.0000000  1.0000000    1.00000   0.00e+00   0.88754   1.00000
 0.05  0.20   4  200  0.9999998  0.9999998    0.99545   3.33e-16   0.77730   1.00000
 0.05  0.30   6  200  0.9987878  0.9987878    0.95500   1.11e-16   0.67137   1.00000
Image-series max |DP-image| = 3.33e-16; PASS
2PhiBar is the ONE-SIDED Brownian exit approximation 2*Phi_bar(a/sqrt(T));
for two-sided |S|>=a the leading reflection term is 4PhiBar=2*erfc(...).
At a=10 (eta=.01,eps=.1) 2PhiBar=.480 vs exact .894; 4PhiBar=.959 (high by .065).

==============================================================================
C. restoring-field diffusion: histogram vs rho_inf and eta scaling
==============================================================================
a=2.0 eta=0.01 T_sim=3500 N=40000: simulated_sd=0.05024, rho_sd=0.05051, L1=0.0274, KL=0.00122 -> PASS
   (histogram L1 and KL compare the exact normalized rho_inf on 121 bins)

eta-scaling of width at a=1 (T_sim=3000, N=25000):
     eta     sim_sd     rho_sd   rel_err
  0.0025    0.03511    0.03540    0.0081
  0.0050    0.05002    0.05013    0.0021
  0.0100    0.07092    0.07107    0.0021
  0.0200    0.10085    0.10102    0.0016
log-log slope = 0.5070 (theory 0.5 in a*eta << 1 limit); PASS

==============================================================================
D. population model vs surrogate saturation targets
==============================================================================
fitted on eta=.01 (in-sample): pred / target
surrogate           b     r |           eps=.1           eps=.2           eps=.3 |    MAE
resnet50        0.075  5.00 | 0.535/0.530 0.140/0.130 0.034/0.030 | 0.0064
resnet101       0.080  4.00 | 0.577/0.560 0.163/0.160 0.043/0.040 | 0.0076
vit_b_16        0.180  0.60 | 0.781/0.770 0.340/0.360 0.144/0.110 | 0.0218
convnext_tiny   0.500  0.25 | 0.842/0.840 0.489/0.510 0.281/0.250 | 0.0179
mobilenet_v2    0.350  0.70 | 0.865/0.870 0.563/0.590 0.372/0.320 | 0.0279
vgg16_bn        0.400  5.00 | 0.884/0.830 0.684/0.680 0.528/0.540 | 0.0233

out-of-sample prediction at eta=.05 (never used in fitting):
surrogate      |   eps=.1 pred/targ   eps=.2 pred/targ   eps=.3 pred/targ
resnet50       | 0.998/0.993 0.554/0.955 0.154/0.908
resnet101      | 0.999/0.994 0.666/0.966 0.210/0.929
vit_b_16       | 1.000/0.998 0.988/0.967 0.869/0.881

all six eta=.05 predictions (only first three have targets in the assigned brief):
  resnet50      : eps=.1 0.998  eps=.2 0.554  eps=.3 0.154
  resnet101     : eps=.1 0.999  eps=.2 0.666  eps=.3 0.210
  vit_b_16      : eps=.1 1.000  eps=.2 0.988  eps=.3 0.869
  convnext_tiny : eps=.1 1.000  eps=.2 0.996  eps=.3 0.952
  mobilenet_v2  : eps=.1 1.000  eps=.2 0.991  eps=.3 0.904
  vgg16_bn      : eps=.1 1.000  eps=.2 0.881  eps=.3 0.687

ETA01 fit MAE over 18 cells = 0.0175
ETA05 OOS MAE (resnet50+resnet101) = 0.3643; (vit_b_16) = 0.0114

==============================================================================
SUMMARY
==============================================================================
A telescoping (within stated bound): PASS
B image formula vs DP:               PASS
B 2PhiBar vs two-sided DP:           FAIL (by construction; one-sided factor)
C stationary rho_inf + eta scaling:  PASS
D eta=.01 fit MAE=0.0175; eta=.05 OOS resnet MAE=0.3643; vit MAE=0.0114
runtime = 12.10 s
```

## Notes on interpretation (avoiding overclaim)

1. **A.** The maximum random-path error exceeds $\eta/(1-\beta_1)$ by 35% at
   $\eta=.01$ but is inside the proved deterministic bound
   $\eta\sum|W_{\tau,T}-1|$.  The p99 is inside $\eta/(1-\beta_1)$.  This is
   an exact identity with an O(1/(1-\beta_1)) boundary remainder, not an exact
   equality $u_T=\eta\sum s_t$.
2. **B.** The image formula is exact; the `2PhiBar` failure is not a coding
   bug.  `2*Phi_bar(a/sqrt(T))` is a one-sided Brownian approximation.  For
   two-sided $|S|\ge a$, the leading reflection term is
   `4*Phi_bar(a/sqrt(T))` and becomes inaccurate for small $a$; the exact DP
   or spectral expansion is required.  The earlier `2PhiBar` match to the
   $\eta=.01$ observed curve is accidental up to a factor ~2.
3. **C.** The histogram check tests the *unabsorbed* sign diffusion and the
   closed-form $\rho_\infty$ of `DERIVATION_v1.md` §(d).  It does **not**
   establish that the absorbed UAP coordinate has a nontrivial stationary
   distribution; at $T\to\infty$ that limit is boundary atoms.
4. **D.** `b,r` were fitted only on the $\eta=.01$ rows.  The $\eta=.05$
   columns are genuinely out-of-sample.  ViT's OOS agreement is strong; the
   ResNet failure is large compared with Monte Carlo error (binomial SE
   $\lesssim0.003$ at $N=40000$) and is the central unresolved tension.
