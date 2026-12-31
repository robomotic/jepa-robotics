# PMIN with 16 outputs

Does PMIN work better with 16 outputs to keep unpredictable from each other than with 192? In this test it does not.
Both models have outputs from 0 to 1 and differ only in what prevents collapse. One training run each.

| Run | Against collapse | Success, 150 final episodes | Success, 100 tuning episodes | Block overlap above 0.6 |
| --- | --- | --- | --- | --- |
| `pm16_w4.5_s0` | PMIN, weight 4.5 | 2.7% | 0% | 14.0% |
| `sigb16_s0` | SIGReg 0.09 | 30.0% | 30% | 35.3% |

With 192 outputs the same two models average 3.1% (PMIN, weight 54.8) and 15.3% (SIGReg) over three training runs.
Leaving the block at its start gives an overlap above 0.6 in 22% of episodes. In the 117 episodes where the block has
to move, the SIGReg model succeeds in 32.5% and the PMIN model in 2.6%.

The plan is Amendment 4 in [`../PLAN.md`](../PLAN.md). Everything ran on two T4 GPUs on Kaggle.

| File | What it is |
| --- | --- |
| `main.sh`, `train_pm.py` | Driver and training script. `DIM` sets the number of outputs |
| `success.csv`, `probe.csv`, `train_logs/` | One row per episode, the probe results and the training logs |
| `stats.py` | Success rates and the paired interval |
| `block_only.py` | Block overlap measured on the clips |

The other scripts are the ones in [`../kaggle`](../kaggle). To run this pair, copy `main.sh` and `train_pm.py` over
the files there and use `python build.py <kaggle username> 16`.
