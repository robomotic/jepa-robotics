# PMAX-style vs JEPA-style latent dynamics on a planar-pushing proxy

An early exploration on an 8-number state simulation, not the PushT benchmark and not a robot.

The experiment behind the wiki page
[PMAX vs JEPA on planar pushing](https://github.com/robomotic/jepa-robotics/wiki/PMAX-vs-JEPA-on-planar-pushing)
is in [`pusht_images/`](pusht_images) and runs on the PushT benchmark. The page does not use the results
of the simulation in this folder. In this simulation the order of the methods depended on the regularizer
weights and the training time; see `analyze.py`.

| File | What it is |
| --- | --- |
| `notebooks/pmax_vs_jepa_pusht.ipynb` | v1: single-seed baseline |
| `notebooks/pmax_vs_jepa_pusht_v2.ipynb` | v2: shared loss, 3 seeds |
| `notebooks/pmax_vs_jepa_pusht_v3_sweep.ipynb` | v3: 18-configuration sweep |
| `notebooks/pmax_vs_jepa_pusht_v4_head2head.ipynb` | v4: three finalists |
| `controls.py` | Reproduces v4, then adds baselines and a target-type × regularizer factorial |
| `analyze.py`, `plot.py` | Paired per-seed statistics and `factorial.png`, from the CSVs |
| `figures.py` | `architecture.png`, `task.png` and `results.png`; `figures.py rollouts` regenerates `example_rollouts.csv` |
| `toy_ceiling.py` | How high the planner scores with the true physics, for six planner settings |
| `pusht_images/` | The experiment on the wiki page: `swm/PushT-v1` from images, with its own README |
| `baselines.csv`, `repro.csv`, `controls.csv` | One row per arm, seed, checkpoint and noise level |

```bash
pip install numpy torch matplotlib
python controls.py baselines   # no learned model
python controls.py repro       # v4 protocol, seeds 42-44
python controls.py controls    # 9 arms x 10 fresh seeds, the long one
python analyze.py && python plot.py && python figures.py
```

Set `WORKERS` to limit parallel processes (default 8). CPU is enough. The published CSVs were
made with Python 3.11, torch 2.6.0 and numpy 1.26.4.
