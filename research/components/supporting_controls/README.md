# Supporting synthetic experiments

`code/ai_damas_project_v2/scripts/` contains the implementations for rank,
anchor-weight, Gaussian/Fourier operator, long-budget and optimizer controls.
`evidence/` contains their fixed protocols, selected policies and numerical
summaries. Each runner provides its arguments with `--help`.

`evidence/projective_operator_swap_control_compact.json` supplies the nonacoustic
operator results. The anchor, 4096-update and L-BFGS summaries retain all reported
outcomes. The supplied summaries support numerical inspection; these individual
historical controls have different cached-input requirements, documented in their
protocols and runner arguments.

The implementation names `legacy` and `power_coherence` mean Conventional and PC.
The internal `SBL-CF` key is the reweighted-L1 baseline displayed as Reweighted-CF;
its algorithm is described in `BASELINE_IMPLEMENTATIONS.md`.
