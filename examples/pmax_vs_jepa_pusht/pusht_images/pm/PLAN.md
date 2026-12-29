# Plan, written 2026-12-29 before any PushT run with predictability minimization (PM)

Question: does a PMAX-type model that uses the 1992 authors' preferred D (PM, equations 8 and 9) solve PushT as well as the same model with SIGReg?

All runs: LeWM architecture, gradient into target, 18,000 steps, batch 128, lr 3e-4, 112 px, same data order per seed as before.

- pm(w): outputs pass through a sigmoid. Loss = prediction error + w * D. D = -1/2 (predictor error) + 1/2 (0.5 - mean)^2, averaged over units.
  192 predictors, 32 hidden units, Adam lr 3e-3 (10x the model; the 1992 toy task needed fast predictors), one step per model step.
  w = 1 is the report's epsilon = 0.5.
- sig: SIGReg 0.09, unbounded outputs, unchanged script (seed 0 exists).
- sigb: control. Sigmoid outputs like pm, SIGReg 0.09 on the values before the sigmoid. Prediction error divided by 0.0434
  (variance of a sigmoid of a standard normal) so its size relative to SIGReg matches sig.

Tuning: w in {0.1, 0.3, 1, 3}, training seed 0, scored on evaluation seeds 100 and 101 only (100 episodes). Highest success wins;
ties go to the w closest to 1. The final seeds 42, 1, 2 are not run before w is chosen.

Final: evaluation seeds 42, 1, 2 (150 episodes) for pm(best w), sig and sigb, training seeds 0, 1, 2.
Order, so that a cut leaves balanced seeds: pm s1, sig s1, sigb s0, pm s2, sig s2, sigb s1, sigb s2.
Main comparison: pm against sig, mean over training seeds. With three seeds I report every seed, not only an average.

Known limits: SIGReg's weight was tuned by its authors at full schedule, PM gets four values here; lr was chosen on sig;
seed 0 of pm is also the tuning run. If the best w is at the edge of the grid, I say so.

## Amendment, 2026-12-29 01:20 UTC, before any PM model was scored on the task

- pm(1) was stopped at step 900 because it collapsed (standard deviation of the outputs 0.01 and falling, against 0.08 at the start; all 192 units nearly constant).
  Reason: while the model cannot predict yet, output variance costs 1 unit of prediction error and earns w/2 from D, so w must exceed about 2.
  Weights 0.3 and 0.1 were therefore dropped without being run.
- Short trials (first 1,500 steps of the real schedule) at w = 3, 10, 30, 100 did not collapse. I looked only at collapse statistics.
- New tuning grid: 3, 10, 30, 100. Then a fifth weight: the geometric mean of the best weight and its better-scoring neighbour.
  Ties go to the lower weight. Everything else is unchanged: tuning on seeds 100 and 101, final on 42, 1, 2.

## Amendment 2, 2026-12-29 03:00 UTC, after w = 3 and w = 10 were scored (2%, 2% and 2%, 0% on seeds 100 and 101)

- Order only: sigb seed 0 now runs directly after w = 30, before w = 100. No run is added, dropped or changed.
  Reason: both PM models score no better than random actions. sigb uses the same code and the same sigmoid outputs with SIGReg,
  so it shows whether the sigmoid or the training script is at fault, and not PM.
- Extra diagnostic (probe on saved PM checkpoints, w = 3 and 10), not used for choosing w.
