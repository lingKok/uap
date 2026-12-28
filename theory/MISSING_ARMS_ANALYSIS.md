# Missing arms: warm-start-finetune and tuned scale-up (2026-12-29)

Data: `theory/results_missing_arms/*.json` — 18 runs (6 surrogates × 3 seeds), 0 errors.
Config: `--per_eps_only direct,direct_lr0.05 --scaleup_opt lws,lws_lr05 --warmft_steps 200
--skip_ceiling --reseed_per_method --steps 200 --eval_n 2000` (6-model pool for
vgg16_bn / mobilenet_v2 / convnext_tiny, 5-model pool for the other three, matching the archive).

Arms:
* `direct` — per-budget retrain, Adam lr .01, 200 steps (baseline).
* `direct_lr0.05` — per-budget retrain, lr .05.
* `reuse_lws` — scale-up: train once at ε_w=.05, rescale (the primitive).
* `reuse_lws_lr05` — scale-up where the ε_w solution is trained at lr .05.
* `warmft_lws` — scale-up, then 200 more projected-Adam steps at the target ε
  (warm-start-then-finetune, R1's `Q1`).

## Mean FR (%), 6 surrogates × 3 seeds

| arm | ε=.1 | ε=.2 | ε=.3 |
|---|---|---|---|
| direct | 60.9 | 77.7 | 82.3 |
| direct (lr .05) | 64.8 | 90.1 | 97.7 |
| scale-up | 61.8 | 87.5 | 97.0 |
| scale-up (lr .05) | 60.0 | 85.0 | 96.0 |
| scale-up + finetune | 62.0 | 88.8 | 97.0 |

## Paired differences (pp), mean ± sd over 18 runs, paired t (df=17)

| A − B | ε=.1 | ε=.2 | ε=.3 |
|---|---|---|---|
| scale-up+finetune − scale-up | +0.2 ± 3.4 (t=0.3) | +1.2 ± 2.6 (t=2.0) | −0.0 ± 1.1 (t=−0.2) |
| scale-up+finetune − direct | +1.1 ± 5.1 (t=0.9) | +11.1 ± 14.2 (t=3.3) | +14.7 ± 15.5 (t=4.0) |
| scale-up − direct | +0.9 ± 7.4 (t=0.5) | +9.8 ± 12.1 (t=3.4) | +14.7 ± 14.6 (t=4.3) |
| scale-up(lr.05) − direct(lr.05) | −4.7 ± 3.3 (t=−6.1) | −5.1 ± 3.0 (t=−7.2) | −1.8 ± 1.5 (t=−5.0) |
| scale-up(lr.05) − scale-up | −1.8 ± 5.8 | −2.5 ± 4.5 | −1.1 ± 2.2 |
| scale-up+finetune − direct(lr.05) | −2.7 ± 10.0 | −1.4 ± 1.7 (t=−3.4) | −0.8 ± 1.1 (t=−2.8) |
| direct(lr.05) − direct | +3.9 ± 14.7 | +12.4 ± 15.7 (t=3.4) | +15.4 ± 16.5 (t=4.0) |

Sign counts (|Δ|>1.2): warmft−reuse at .1: 8 positive / 8 negative; .2: 8 / 3; .3: 4 / 3.
reuse_lr05−direct_lr05: positive 1/18, 0/18, 3/18; beyond the floor 0/15, 0/17, 0/12 (neg).

## Reading

1. **Continuation buys nothing.** `warmft` ties `reuse` at every budget
   (+0.2 / +1.2 / −0.0). The .2 value is +1.2±2.6 (t=1.95, p≈.07) — at most a
   marginal gain, not a dominance — and it is heterogeneous by surrogate
   (ResNet-50 +5.1, ResNet-101 +3.7, MobileNet-V2 −2.3, ConvNeXt −0.3, ViT −0.2).
   So the effect is carried by the *initialisation* (the rescaled solution is
   already saturated), not by steps at the target budget. R1's "decisive arm"
   does not overturn the paper; it says the 200 extra steps are wasted.

2. **Saturation of the arms.** surrogates' sat_frac (mean): direct .735/.394/.214;
   direct(lr.05) .989/.942/.874; reuse .920 all budgets; reuse(lr.05) 1.000;
   warmft .892/.902/.881. Deficit reuse−direct .185/.525/.705; deficit
   reuse(lr.05)−direct(lr.05) .011/.058/.126; deficit warmft−direct
   .158/.508/.667. At lr .05 the per-budget arm is nearly saturated, so factor (a)
   of the criterion collapses — and the gain disappears.

3. **Tuning both arms does not rescue scale-up.** Giving scale-up the tuned lr
   still leaves it **below** tuned direct by 4.7 / 5.1 / 1.8 pp (t = −6.1 / −7.2
   / −5.0; positive in only 1 / 0 / 3 of 18 runs, none by more than the floor),
   and also ~1.8 / 2.5 / 1.1 pp below *untuned* scale-up. Limitation 4 is
   therefore not an artefact of one-sided tuning; the tuned baseline wins at
   every budget. Even the best new arm (warmft) loses to tuned direct by
   2.7 / 1.4 / 0.8 pp. This arm also lands on the converse side of the rule:
   its deficit is positive in all 18 cell means (≥0.05 in 9), yet 17 of the 18
   gaps are negative and 7 of the 9 are beyond the floor (worst: VGG-16-BN
   ε=.2, D=.117, Δ=−10.2).

4. **Replication / RNG-policy sensitivity (new, must be disclosed).** This run
   re-implements the diagonal's `reuse_lws`, `direct`, `direct_lr0.05` under a
   different RNG policy (`--reseed_per_method`, needed because only two
   per-eps arms are run). Against the archive, at the **3-seed-mean cell** level:
   sd 1.2 / 1.5 / 1.0 pp, median |Δ| 0.17 / 0.70 / 0.34 pp, 3 / 5 / 2 of 18 cells
   move by >1.2 pp, max 3.4 / 4.1 / 3.4 pp; the *row means* move by <0.5 pp
   (reuse−direct here +0.9/+9.8/+14.7 vs archived +1.4/+9.5/+15.1).
   At the run (surrogate×seed) level the spread is larger (sd 1.3–1.9, max 5.7).
   → the 1.2 pp floor is a same-process rule; cell-level claims within ~2 pp are
   not robust to RNG policy, aggregate claims are. This is consistent with the
   seed-level sd reported in Sec. 5 (0.1–2.0, median 0.5).

## Files
- `theory/analyze_missing_arms.py` → prints the paired table above.
- results: `theory/results_missing_arms/` (18 json).
