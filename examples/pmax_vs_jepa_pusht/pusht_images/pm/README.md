# Predictability minimization in place of SIGReg

Predictability minimization (PMIN) is the option for the term `D` that the authors of the
[1992 PMAX report](https://mediatum.ub.tum.de/download/813183/813183.pdf) prefer. Here I use it to prevent
collapse in LeWorldModel, instead of SIGReg. The target receives gradient in every model.

| Model | Outputs | Against collapse | Success, training seeds 0, 1, 2 | Mean |
| --- | --- | --- | --- | --- |
| `sig` | unlimited | SIGReg | 65.3, 68.7, 72.7% | 68.9% |
| `sigb` | 0 to 1 | SIGReg | 17.3, 20.0, 8.7% | 15.3% |
| `pm_w54.8` | 0 to 1 | PMIN, weight 54.8 | 3.3, 0.7, 5.3% | 3.1% |

Random actions solve 5.3%. Each score covers the same 150 episodes. `sig` with seed 0 is the
`p_grad_.09_18000_s0` run in the parent folder.

`PLAN.md` is the plan I wrote before the runs, with every change I made on the way.

| File | What it is |
| --- | --- |
| `PLAN.md` | Plan and amendments |
| `pm.py` | PMIN, equations 8 and 9 of the report |
| `train_pm.py` | Training for `pm` and `sigb`. For `sig`, use `../train.py` |
| `success.csv`, `probe.csv` | One row per episode, and the linear probe of the block pose |
| `train_logs/` | Loss, spread and effective rank during training, including the stopped run with weight 1 |
| `stats.py`, `figure.py` | Scores and intervals, and `results.png` |
| `block_only.py` | Block overlap measured on the clips, ignoring the pusher |
| `kaggle/` | Three checks of my own setup, run later on Kaggle, with their own README |
| `outputs16/` | PMIN and the control with 16 outputs instead of 192, with their own README |
| `autoencoder/` | First runs with another option for `D` from the report, the auto-encoder, with their own README |
| `toy_1992.py`, `run_toy.sh`, `toy_1992.txt` | Check of PMIN on experiment 4.2 of the report |

```bash
python stats.py                                         # needs only numpy
python train_pm.py pm 54.8 18000 0 pm_w54.8_s0 3e-4     # same setup as ../README.md
python train_pm.py sigb .09 18000 0 sigb_s0 3e-4
python ../train.py grad .09 18000 1 sig_s1 3e-4
```

## Check on the 1992 toy task

The report solves experiment 4.2 in 10 of 10 runs. With the settings it gives, my code solves 0 to 18 of 50,
depending on the starting weights and on whether patterns come one at a time or in batches. With predictors
that learn five times faster it solves 13 to 44 of 50, and without PMIN none. So this is not an exact
replication. On PushT I use fast predictors, with ten times the learning rate of the model.
