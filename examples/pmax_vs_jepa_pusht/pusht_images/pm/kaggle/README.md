# Checks of the PMIN setup

PMIN scored at the level of random actions, so I checked three possible faults in my own setup. None of them
explains the result. Each row is one training run, scored on 100 episodes (evaluation seeds 100 and 101).
The last two columns are errors in pixels.

| Run | Change | Success | Block position, current image | 25 steps ahead, block moves |
| --- | --- | --- | --- | --- |
| `pm_w54.8_base` | none, weight 54.8 | 2% | 67.9 | 69.1 |
| `pm_w4.5` | weight 4.5 | 5% | 43.3 | 62.0 |
| `pm_w6.7` | weight 6.7 | 5% | 48.1 | 64.6 |
| `pm_w54.8_sep` | the gradients of the prediction loss and of `D` are limited separately | 6% | 62.0 | 65.3 |
| `pm_w54.8_fsig` | the sigmoid is computed in 32-bit floats | 4% | 68.5 | 69.6 |
| `pm_w54.8_both` | the last two together | stopped at step 11,900 of 18,000 by the time limit | | |

Assuming that nothing moves gives 66.4. These runs used two T4 GPUs on Kaggle, the ones in the parent folder
an L4 on AWS. The published LeWM weights score 96% and 94% here on evaluation seed 42, and 92% on the L4.

| File | What it is |
| --- | --- |
| `build.py` | Packs the scripts into one private Kaggle kernel |
| `main.sh` | Setup, data, training, evaluation and probe. `QUEUE` selects the runs |
| `train_pm.py` | `../train_pm.py` with the options `CLIP` and `FSIG`, and more diagnostics |
| `frames.py`, `convert.py` | The 112-pixel frames, compressed without loss |
| `probe.py`, `requirements.txt` | The probe and the package versions |
| `success.csv`, `probe.csv`, `train_logs/` | One row per episode, the probe results and the training logs |
