# PushT from images: one switch in LeWorldModel

The code and data behind the wiki page
[PMAX and JEPA on PushT](https://github.com/robomotic/jepa-robotics/wiki/PMAX-and-JEPA-on-PushT).
I train [LeWorldModel](https://github.com/lucas-maes/le-wm) three times and change only the target:
`grad` (as published), `sg` (stop-gradient) or `ema`. The files in this folder cover one training run
per model, with the regularizer weight that the authors selected for `grad`, so treat the comparison as
preliminary.

[`pm/`](pm) holds the second experiment: two more runs of `grad`, and three runs each with predictability
minimization and with a control. It also has the first runs with the auto-encoder from the same report.

| File | What it is |
| --- | --- |
| `convert.py` | Resizes the published PushT dataset to 112 pixels |
| `train.py` | Training, with the target as an argument |
| `probe.py` | Linear probe of the block pose, and 25-step prediction error |
| `success.csv` | One row per model, evaluation seed and episode |
| `probe.csv` | Probe results for every saved checkpoint |
| `extra_rates.csv` | The first, shorter run and all five evaluation seeds of the published model |
| `train_logs/` | Loss, spread and effective rank during training |
| `stats.py` | Success rates and paired intervals, from `success.csv` |
| `figures.py` | `architecture.png`, `task.png` and `results.png` |
| `render.py` | Side-by-side video, from the evaluation clips |
| `block_only.py`, `iou.py` | Block overlap measured on the clips, ignoring the pusher |
| `environment.txt` | Package versions, and the le-wm commit on the last line |

`python stats.py` needs only numpy. To train, set `LEWM_ROOT` (default `~/lewm`) to a folder with a
clone of le-wm in `le-wm/`, the dataset in `swm/datasets/`, and the config of the published PushT
checkpoint in `swm/hf_pusht/`. An NVIDIA L4 takes about 45 minutes per model.

```bash
export LEWM_ROOT=~/lewm STABLEWM_HOME=~/lewm/swm
python convert.py
python train.py grad .09 18000 0 p_grad_.09_18000_s0 3e-4   # then sg, ema
cd $LEWM_ROOT/le-wm
python eval.py --config-name=pusht.yaml policy=p_grad_.09_18000_s0/final seed=42 eval.img_size=112
```

I evaluated on seeds 42, 1 and 2. The weights and individual clips are too large for this
repository. Random actions are not seeded, so that row changes a little between runs. In the video,
the random-action clips come from a rerun that is not the one in `success.csv`.
