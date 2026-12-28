# Spatial and learning-rate results

`inputs/selection_round_0.json` contains the 338 development scores and selected
rates. `inputs/evaluation_compact.json.gz` contains the paired evaluation results
with lossless compression; `reproduce.py` reads it directly.
`analysis.json` contains the complete learning-rate and source-family analysis.
`diagnostics/` contains the eight-seed power-component arrays and configurations.

From this directory:
```
python -B reproduce.py
```
This checks the supplied arrays and recomputes learning-rate summaries, family
metrics and power masses. Use the root `reproduce.py` to draw the paper figures.
The `analyze.py` and `diagnose.py` source files document the original analysis and
export operations; their paths refer to the experiment workspace. They are not
needed for this portable saved-array verification command.
