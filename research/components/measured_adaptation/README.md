# Measurement adaptation implementation

The source and fixed configuration implement construction of the Hermitian
proxy CSM, PSD correction, the frequency split and initializer adaptation.
The input is the 528 pair-spectrum files described by Xue and Yang (2024),
DOI 10.1177/1475472X241259122, from
`windturbine_experiment/labview_frequency_domain_pairwise_spectra/`, version
`d65bf632`. Obtain those inputs separately under their applicable terms.

From this directory:
```
python -B code/ai_damas_project_v2/scripts/reproduce_measured_adaptation.py --pair-root PATH_TO_PAIR_FILES --synthetic-checkpoint models/synthetic_initializer.pt --synthetic-state-manifest models/synthetic_initializer.json --seed 91 --output PATH_TO_NEW_OUTPUT
```
Seeds 91, 92 and 93 define the three adaptation repeats. The code checks the
59/16/6 frequency split, uses training-only frequency normalization and performs
300 AdamW updates. Outputs must be written to a new directory. The resulting
proxy-CSM fits do not establish true wind-turbine source locations.
