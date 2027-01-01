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

## Amendment 3, 2026-12-30 01:05 UTC, before any of these runs: three checks of my own setup

PMIN scored at the level of random actions. Before testing other ideas I check three possible faults in my setup.
Machine: Kaggle, two T4 GPUs (the runs above used an L4 on AWS). Same code, data, package versions, 18,000 steps, training seed 0.
The frames are stored compressed without loss; the first 100,000 are hashed to compare with the earlier file if needed.

1. Weights between 3 and 10: 4.5 and 6.7 (even steps on a log scale). Nothing else changed.
2. Separate limits (weight 54.8): the gradient of the prediction loss and the gradient of D are each limited to norm 1,
   instead of their sum. In the earlier runs D may have used up almost all of the limit.
3. Sigmoid in 32-bit floats (weight 54.8): in the earlier runs the sigmoid was computed in 16-bit floats (bfloat16),
   where any input above about 6 gives exactly 1 and so no gradient.
4. Both 2 and 3 together (weight 54.8).
5. Base: weight 54.8 with nothing changed, to see whether the new machine repeats the earlier result. It runs last.

Every run logs the share of outputs that are exactly 0 or 1 and the gradient norms of the two losses.
Scoring: the tuning seeds 100 and 101 (100 episodes) and the probe, as for the weights before. These are single runs and
exploratory. If a variant clearly learns the task, it still needs three training seeds and the final seeds 42, 1, 2 before I claim anything.
- Added 01:40 UTC after a 40-step test of the pipeline, before any full run: on the T4 a step takes about 0.8 s (0.14 s on the L4),
  so the six runs are split over two Kaggle sessions. Session A: 3, then 5, on one GPU and 2, then 4, on the other. Session B: the two weights.
  The published model scored 96% on evaluation seed 42 on this machine and 92% on the L4, so results are not identical across machines.
  The check before the runs now asks for 80% or more instead of exactly 92%.
- Outcome, added 2026-12-30 after the runs: session A reached its time limit during run 4, at step 11,900 of 18,000, so that run has no score.
  The other five runs finished.

## Amendment 4, 2026-12-30 16:08 UTC, before any run with 16 outputs

Question: does PMIN work better when it has 16 outputs to keep unpredictable from each other instead of 192?
One pair, training seed 0, 18,000 steps, on Kaggle (two T4 GPUs). Only the number of outputs changes; the width inside the encoder and the
predictor stays 192, and a linear layer maps the 16 outputs into the predictor.

- pm16: PMIN with weight 4.5. With 192 outputs this weight kept the most information about the block (block position R2 0.55) and did not collapse.
  I use one weight only, so a failure here does not rule out other weights.
- sigb16: the control, SIGReg 0.09 before the same sigmoid. This is the fair comparison for PMIN. SIGReg without the sigmoid is not run.

Scoring, fixed now: the probe, evaluation seeds 100 and 101 (to compare with the earlier PMIN weights) and 42, 1, 2 (to compare with the
192-output control and PMIN runs). Nothing is selected on these scores. One training run each, so exploratory.
A 40-step pretest of both models runs first and stops the session if any stage fails.
- 2026-12-31 01:18 UTC: the first attempt stopped in the 40-step pretest, before any training. The predictor uses one size for its latent input and its
  action input, so the code of the 10 action numbers now also has 16 values instead of 192. This applies to both models. Everything else is unchanged.
- 2026-12-31 01:25 UTC: the second attempt stopped because the dataset download broke off. The download now resumes. The third attempt ran to the end.
- Added after the scores were known: the block overlap in the clips (`block_only.py`), to see whether the control moves the block or mainly the pusher.

## Amendment 5, 2026-12-31 15:08 UTC, before any run with the auto-encoder (issue 1 in the code repository)

Question: does the auto-encoder of the 1992 report (section 2.2, equation 7) work as the term D where PMIN did not?

- Loss for the model: prediction error + w * D. D = mean squared error between the input image and its reconstruction from the 192 outputs,
  over all four frames, in the normalized colors that the encoder sees. The outputs have no limit. No SIGReg. The target receives gradient.
- The decoder (one linear layer, then convolutions from 7x7 to 112x112) is trained with the same optimizer settings and used only in training.
  The limit on the gradient size covers the model and not the decoder.
- Everything else as in the SIGReg runs: 18,000 steps, batch 128, lr 3e-4, 112 px, same data order. Two T4 GPUs on Kaggle.
- Weights: 9, which is the report's epsilon = 0.1, and one other. Two trials of 800 steps at w = 1 and 90 decide the other one, without any task
  score: keep trials that rebuild moving objects at all, then take the one whose two losses pull on the model most equally (`pick.py`).
- Step 1, this job: training seed 0, evaluation seeds 100 and 101, and the probe. Exploratory.
- Step 2 only if one weight solves at least 15 of the 100 tuning episodes: that weight with training seeds 0, 1, 2 on evaluation seeds 42, 1, 2,
  against the three SIGReg runs.
- Logged to catch shrinking outputs: their standard deviation and the prediction error divided by their variance. Also the reconstruction error on
  pixels that differ from the median image, and pictures of the reconstructions.
- Differences from the report: means instead of sums, outputs without a sigmoid, a convolutional decoder, AdamW instead of online gradient descent.
- The job stops if the 40-step pretest fails, or if the trials show that it can't finish within the GPU time that is left.

### Amendment 5, update 2026-12-31 16:07 UTC, before the full trainings

The first job passed the pretest and both trials and was then stopped by the time check (1.74 s per step). No full training was started.
- Second weight: 1. Distance from equal pull (absolute log of the ratio of gradient norms): 0.36 at w = 1, 2.67 at w = 90. Both rebuild moving
  objects (error 0.31 and 0.18 of the error of the median image).
- The decoder now computes in 32-bit instead of bfloat16, which T4 cards don't support natively: 0.99 instead of 1.64 s per step in a timing test
  with random images. The method is unchanged. The trials are not repeated.
- A training ends after 500 steps if it needs more than 1.2 s per step.

### Result of step 1, 2026-12-31 23:38 UTC (Amendment 5)

Tuning seeds 100 / 101, 50 episodes each, training seed 0: w = 1: 20% / 22% (21 of 100); w = 9: 16% / 22% (19 of 100). Both pass the rule of 15.
The better weight is 1, by 2 episodes. Step 2 not started.
