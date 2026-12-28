# Table 12: Learned-method comparison on Acoular observations

Eight seed means. Direct denotes the unrefined model output. Both refiners share each CNN initializer. Training-rate extension did not change the selected models or these evaluation results.

| Training | Model / initializer | Output | Shape | FP-pix | Recall | IoU | CSM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Analytic | DAMAS-FISTA-Net | Direct | 1.735 | 0.956 | 0.969 | 0.044 | 0.538 |
| Analytic | Conv.-trained CNN | Direct | 1.696 | 0.960 | 0.987 | 0.040 | 0.527 |
| Analytic | Conv.-trained CNN | Conv., 80 | 1.746 | 0.979 | 1.000 | 0.021 | 0.032 |
| Analytic | Conv.-trained CNN | PC, 80 | 1.607 | 0.955 | 0.997 | 0.045 | 0.028 |
| Analytic | PC-trained CNN | Direct | 1.685 | 0.960 | 0.982 | 0.040 | 0.526 |
| Analytic | PC-trained CNN | Conv., 80 | 1.740 | 0.978 | 0.997 | 0.022 | 0.032 |
| Analytic | PC-trained CNN | PC, 80 | 1.591 | 0.954 | 0.992 | 0.046 | 0.028 |
| Finite snapshots | DAMAS-FISTA-Net | Direct | 1.736 | 0.956 | 0.971 | 0.044 | 0.539 |
| Finite snapshots | Conv.-trained CNN | Direct | 1.694 | 0.961 | 0.987 | 0.039 | 0.526 |
| Finite snapshots | Conv.-trained CNN | Conv., 80 | 1.744 | 0.978 | 0.997 | 0.022 | 0.032 |
| Finite snapshots | Conv.-trained CNN | PC, 80 | 1.609 | 0.956 | 0.997 | 0.044 | 0.028 |
| Finite snapshots | PC-trained CNN | Direct | 1.684 | 0.959 | 0.982 | 0.041 | 0.525 |
| Finite snapshots | PC-trained CNN | Conv., 80 | 1.739 | 0.978 | 1.000 | 0.022 | 0.032 |
| Finite snapshots | PC-trained CNN | PC, 80 | 1.596 | 0.953 | 0.997 | 0.047 | 0.028 |
