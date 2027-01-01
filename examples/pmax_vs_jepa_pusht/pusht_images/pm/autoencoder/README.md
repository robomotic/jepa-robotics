# The auto-encoder as the term D

Section 2.2 of the 1992 PMAX report prevents collapse with an auto-encoder: a second network has to rebuild the input
from the outputs. Here this replaces SIGReg in LeWorldModel. The target receives gradient, and the 192 outputs have no limit.

This is a first step, with one training run per weight, scored only on the 100 tuning episodes (evaluation seeds 100 and 101).
The final episodes have not been used. The next step is weight 1 with three training seeds on the final episodes
([issue 1](https://github.com/robomotic/jepa-robotics/issues/1)).

| Run | Success, 100 tuning episodes | 95% interval | Position error, current image | Position error, 25 steps ahead, block moves |
| --- | --- | --- | --- | --- |
| `ae_w1_s0`, weight 1 | 21% | 14 to 30% | 33.7 | 34.9 |
| `ae_w9_s0`, weight 9 | 19% | 13 to 28% | 32.7 | 39.0 |

The intervals cover the choice of episodes, not the variation between training runs. Assuming that nothing moves gives an
error of 66.4. Do not read the difference from PMIN as the effect of the auto-encoder alone: the PMIN outputs are limited
to the range 0 to 1, and that limit also hurts SIGReg.

Weight 9 is the report's setting for its small test problem (epsilon = 0.1). Weight 1 was chosen from two trials of 800 steps, at 1 and
90, without using any task score. The outputs kept shrinking during training, from a standard deviation of 0.31 to 0.02 (weight 1)
and 0.05 (weight 9), but the prediction error stayed near 19% of their variance at the end.

![Training images and their reconstructions, weight 1](reconstructions_w1.png)

*Images from the last training batch above, reconstructions below. Weight 1.*

| File | What it is |
| --- | --- |
| `train_ae.py` | Training script, with the decoder |
| `main_trials.sh`, `pick.py`, `trials/` | The first job: pretest and the two trials, the rule for the second weight, and the trial logs |
| `main.sh` | The second job: the two full trainings, probe and evaluation |
| `build.py` | Packs the scripts for Kaggle, with the remaining files from [`../kaggle`](../kaggle) |
| `success.csv`, `probe.csv`, `train_logs/` | One row per episode, the probe results and the training logs |
| `stats.py` | Success rates and intervals |

The plan is Amendment 5 in [`../PLAN.md`](../PLAN.md). The trials ran with the decoder in 16-bit numbers and the full
trainings with the decoder in 32-bit, which is faster on the T4 GPUs I used.
