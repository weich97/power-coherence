# Six-rate learned-model comparison

The shared training-rate grid is 0.0001, 0.0003, 0.001, 0.0015, 0.003 and 0.01.
All three models use both training distributions, three development seeds and
2,400 updates per fit. The development records include numerical failures.
Selection uses development shape error and excludes a candidate if any of its
development seeds fails.

`evidence/feedback_training_rate_extension_v1.json` contains the full protocol.
`results/feedback_training_rate_extension_v1/` contains selection, candidate
records, checkpoints, endpoint maps and timing. `results/feedback_gpu_v1/`
contains the four-rate records reused by this comparison.

From this directory, with the reference dependencies:
```
python -B verify.py
python -B replay.py --destination PATH_TO_NEW_DIRECTORY
```
The first command checks saved evidence and metrics without training. The second
creates a fresh workspace and reruns the extension; it needs a compatible CUDA
environment. The original timing used in the paper remains in the sibling
`../learned_comparison/` component; these two timing sets use different devices.
