# Learned reconstruction and finite-snapshot comparison

This component provides analytic and finite-snapshot training, DAMAS-FISTA-Net,
both CNN initializers, Acoular evaluation, selected model states, prediction maps,
per-observation metrics and sequential GPU timing records.

`evidence/feedback_gpu_protocol_v1.json` specifies the seeds, distributions,
training budget and initial four-rate search. The final six-rate search is in
`../training_rate_extension/`. The reference environment is in
`requirements-experiment.txt`; use a platform-compatible PyTorch build.

To verify saved models, maps and all numerical summaries without training:
```
python -B verify.py --scratch PATH_TO_NEW_DIRECTORY
```
For a training run, copy `code/`, `evidence/` and `public_source_scope.json` into
a fresh directory. From its `code/ai_damas_project_v2/` directory:
```
python -B scripts/run_feedback_gpu.py --phase development --seed DEVELOPMENT_SEED --device cuda
python -B scripts/run_feedback_gpu.py --phase select
python -B scripts/run_feedback_gpu.py --phase evaluation --seed EVALUATION_SEED --device cuda
python -B scripts/evaluate_feedback_gpu.py --seed EVALUATION_SEED --dataset circular --device cuda
python -B scripts/evaluate_feedback_gpu.py --seed EVALUATION_SEED --dataset acoular --device cuda
python -B scripts/time_feedback_gpu_v2.py
```
Complete the three development seeds before selection and the eight evaluation
seeds before timing. Run timing without other training or evaluation jobs.
The original 336 timing rows are in `results/feedback_gpu_v1/timing_v2/`.
The upstream DAMAS-FISTA-Net license and attribution accompany its implementation
in `code/ai_damas_project_v2/third_party/damas_fista_net/`.
