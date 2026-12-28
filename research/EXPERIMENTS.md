# Experimental workflow

Use Python 3.12. For the CPU experiments install `research/requirements-lock.txt`.
The learned-baseline components also list their original CUDA/Acoular environment.
Create environments and output directories outside the repository.

## Observation generation and CNN training

`code/ai_damas_project_v2/scripts/train_submission_synthetic_benchmark.py`
implements `make_source`, `make_observation` and `make_batch`. These generate
the six source families, steering operators, source covariances, microphone CSMs
and beamforming features. `src/aero_loc_ml/sources.py` contains the source kernels.

The six families are point, line, arc, coherent line, coherent arc and blade mixture.
Exact spatial, power, coherence, frequency and noise distributions are specified
in these functions. `evidence/projective_optimizer_budget_protocol_v2.json`
contains the paper's scene and CNN training settings in `training_config`:
32 microphones, a 21 by 17 grid, rank 6, 2,400 updates, batch size 8 and
learning rate 0.0015. The factor and power networks have 43,397 parameters in total.

From the repository root:
```bash
python -m pip install -r research/requirements-lock.txt
python -B research/run_experiments.py smoke --output ../smoke
python -B research/run_experiments.py generate --seed 17 --output ../observations-17
python -B research/run_experiments.py train --seed 17 --device cpu --output ../training-17
```
`smoke` generates one observation per family and array and performs one update
for each initializer. `generate` saves the full registered evaluation batches.
`train` performs the 2,400-update training for both initializer origins and saves
the two state dictionaries. Smoke outputs are functionality checks, not paper results.

## Seeds, streams and refinement

The original comparison uses development seeds **7, 11, 13** and paired
evaluation seeds **17, 23, 41, 59, 83, 101, 131, 167**. Training and observation
stream shifts are explicit in `evidence/projective_parameterization_control_protocol.json`
and `evidence/projective_optimizer_budget_protocol_v2.json`.
The initialization and two-rate controls use the same seed lists and their own
observation streams in `components/controls/config/synthetic_controls.json`.
Their saved development choices are provided next to the configurations.

```bash
python -B research/run_experiments.py same-s0 --phase confirm --seed 17 --output ../same-s0-17
python -B research/run_experiments.py optimizer-budget --phase confirm --seed 17 --output ../budget-17
```
These commands retrain the initializers and run the fixed selected policies.
Use `same-s0 --phase tune --seed 7` or `optimizer-budget --phase develop --seed 7`
to run a development panel. Repeat across the appropriate seeds before using the
corresponding aggregation/selection scripts in `code/ai_damas_project_v2/scripts/`.

For refinement from the included synthetic model states, see
[initialization and tuning controls](components/controls/README.md).
For independent-simulator evaluation and learned-model training, see
[learned comparison](components/learned_comparison/README.md) and the final
[six-rate search](components/training_rate_extension/README.md).

## Measured stage timings

`timing/timings.jsonl` contains the actual CPU timing observations for each
study, initializer, representation, strategy, array, source family and repetition.
The fields separate initialization, covariance conversion, 0/20/80-step refinement
and the complete refinement call. `timing/result.json` contains the recorded
environment, data hash and reference medians.

```bash
python -B research/summarize_timings.py --output ../stage_timings.json
```
The command checks panel completeness and reconstructs all recorded medians.
The experiment uses one CPU thread, seed 17, one warmup, three retained repetitions
and batches of 16 observations over both arrays and all six source families.
Observation generation, beamforming features and training are outside the measured
refinement interval. The original serial timing runner and replay adapter are in
`components/controls/`; its guide gives a command for new host measurements.
The learned models' separate 336-row GPU timings are in
`components/learned_comparison/results/feedback_gpu_v1/timing_v2/`.

## Further numerical evidence

| Material | Location |
| --- | --- |
| Source-family and power-component analysis | `components/spatial_analysis/` |
| Rank, anchor, Gaussian/Fourier, 4096-update and L-BFGS controls | `components/supporting_controls/evidence/` |
| Implementation of measurement preprocessing and adaptation | `components/measured_adaptation/` |
| Extended measured-objective rate comparisons | `components/measured_rate_extension/` |
| Figure inputs, reference PDFs and rendering code | Repository root, `figure_2` through `figure_9` |
| All table inputs and rendering code | Repository root, `table_data.json` and `render_tables.py` |

The root plotting commands rebuild displays from saved numerical inputs. Training,
observation generation and optimization are the separate commands listed above.
Component licenses and third-party attributions remain applicable.
