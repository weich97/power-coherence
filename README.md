# Power Coherence

Implementations, experimental configurations, model states and numerical results
for *Diagonal-Preserving Power-Coherence*. The repository includes observation
generation, CNN training, covariance refinement, learned-baseline comparisons,
recorded stage timings, and scripts for Figures 2-9 and Tables 1-16.

## Experimental workflow

See [Experimental workflow](research/EXPERIMENTS.md) for installation, training,
generation, evaluation and timing commands.

| Material | Entry point |
| --- | --- |
| Acoustic observation and source generator | [Generation code](research/code/ai_damas_project_v2/scripts/train_submission_synthetic_benchmark.py): `make_source`, `make_observation`, `make_batch` |
| Training and observation export | [run_experiments.py](research/run_experiments.py) |
| Fixed training settings and original seed lists | [Optimizer-budget protocol](research/evidence/projective_optimizer_budget_protocol_v2.json) |
| Initialization/two-rate seeds, streams and selected policies | [Control configuration](research/components/controls/config/synthetic_controls.json) |
| Initialization, conversion and refinement timings | [Per-repetition records](research/timing/timings.jsonl), [environment and medians](research/timing/result.json), [summary script](research/summarize_timings.py) |
| Synthetic models and fixed-policy refinement | [Control workflow](research/components/controls/README.md) |
| Learned baselines, finite snapshots and Acoular | [Learned-model workflow](research/components/learned_comparison/README.md) |
| Six-rate training comparison | [Rate-search workflow](research/components/training_rate_extension/README.md) |
| Rank, anchor, operator and long-budget results | [Supporting controls](research/components/supporting_controls/README.md) |
| Source-family metrics and power components | [Spatial analysis](research/components/spatial_analysis/README.md) |
| Measurement preprocessing and adaptation code | [Adaptation workflow](research/components/measured_adaptation/README.md) |

## Rebuild figures and tables

Use Python 3.12. From the repository directory:

```bash
python -m pip install -r requirements.txt
python -B reproduce.py --output ../reproduced
```

Choose an output directory that does not already exist. The command reads the
saved numerical inputs and writes `figure_2.pdf` through `figure_9.pdf` and
`tables/table_01.md` through `tables/table_16.md`.

To generate only the tables or a single figure:

```bash
python -B render_tables.py --output ../reproduced_tables
python -B figure_2.py --output ../figure_2_redrawn.pdf
```

Replace `2` with the required figure number. The table script uses only the Python
standard library. Training and evaluation commands are in the workflow linked above.

## Files

| File | Purpose |
| --- | --- |
| `reproduce.py` | Run all figure and table scripts |
| `figure_N.py` | Generate Figure N |
| `figure_N_data.json` or `figure_N_data.npz` | Numerical input for Figure N |
| `figure_N.pdf` | Reference figure used in the paper |
| `render_tables.py` | Generate all sixteen tables |
| `table_data.json` | Numerical inputs for the tables |
| `tables/table_NN.md` | Reference table outputs |
| `requirements.txt` | Plotting dependencies |

## Figure index

| Figure | Content | Input |
| --- | --- | --- |
| 2 | Power/factor learning-rate response without an anchor | All 169 development rate pairs for each method |
| 3 | Spatial gains by source family | Paired seed-level shape and IoU summaries |
| 4 | Outside-support power reduction and composition | Paired seed-level power reductions and diagonal/low-rank components |
| 5 | Six synthetic source families, landscape maps | Fixed saved maps and grid coordinates |
| 6 | Anchored refinement: update budget, optimizers and matched CPU time | Objective means, intervals and timing records |
| 7 | Complex-source comparison with classical methods | Eight seed values for each plotted metric |
| 8 | Acoular reconstruction examples | Two selected scenes with four maps per scene |
| 9 | Measured objective sensitivity to initial coherence | Weighted objective-reduction curves |

## Table index

| Table | Content |
| --- | --- |
| 1 | Initialization and refinement without an anchor |
| 2 | Two-rate refinement without an anchor |
| 3 | One-rate and two-rate tuning with an anchor |
| 4 | Full initialization comparison at 0, 20 and 80 updates |
| 5 | Direct CNN outputs |
| 6 | Source-family comparison with two rates and no anchor |
| 7 | Power distribution inside and outside the source support |
| 8 | Strengthened LowRank-CF comparison |
| 9 | Same-initial-covariance comparison after 80 Adam updates |
| 10 | Classical methods and learned refiners |
| 11 | Learned-method comparison on circular-array observations |
| 12 | Learned-method comparison on Acoular observations |
| 13 | Gaussian and Fourier operator comparison |
| 14 | Measured proxy-CSM objective values |
| 15 | Measured objective components |
| 16 | Injected-source localization success |

## Permissions

The reproduction scripts are MIT-licensed. See `LICENSE`.
Research components retain their software and data licenses in
[`research/LICENSE`](research/LICENSE) and their component directories;
[third-party notices](research/THIRD_PARTY_NOTICES.md) identify upstream software.

Synthetic and Acoular numerical inputs, figures and table outputs are available
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Attribute them to the authors of the accompanying paper.

Measurement-derived inputs and outputs for Figure 9 and Tables 14-16 are supplied
for scholarly review and reproduction only. They are excluded from the CC BY
grant. No rights in the underlying third-party measurements are granted. The
mixed `table_data.json` follows these permissions per table.
