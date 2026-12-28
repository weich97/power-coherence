# Initialization and refinement controls

`config/training.json` contains the CNN training and acoustic scene parameters.
`config/synthetic_controls.json` fixes the development/evaluation seeds, source
families, independent observation streams and selected refinement rates.
`checkpoints/` contains the saved synthetic initializers. `results/synthetic/` contains
the per-observation results; `results/acoular/` contains simulator maps and metrics.
The aggregate `results/synthetic/summary.json.gz` is losslessly compressed;
`summarize.py` reads it directly.

From this directory:
```
python -B reproduce.py verify
python -B summarize.py
python -B summarize.py --acoular
python -B reproduce.py run --study initialization --seed 17 --name initialization-17
python -B reproduce.py run --study block_rates --seed 17 --name rates-17
python -B reproduce.py run --study lowrank --seed 17 --name lowrank-17
```
The three replay commands regenerate observations, perform inference and refinement,
and compare every endpoint with the saved results. Use a new run name each time.
Repeat for the eight evaluation seeds listed in the configuration.

The recorded stage timings and their summary command are in `../../timing/` and
`../../summarize_timings.py`. For a new serial measurement on Windows, after the
three seed-17 replays, run:
```
python -B timing.py --name serial-timing --initialization-run runs/initialization-17 --block-rates-run runs/rates-17 --lowrank-run runs/lowrank-17
```
The timing loop uses one warmup and three retained repetitions. Results depend on
hardware. The numerical replays themselves do not require Windows.
