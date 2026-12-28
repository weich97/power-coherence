# Table 11: Learned-method comparison on circular-array observations

Eight seed means. Direct denotes the unrefined model output. Both refiners share each CNN initializer. Training-rate extension did not change the selected models or these evaluation results.

| Training | Model / initializer | Output | Shape | FP-pix | Recall | IoU | CSM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Analytic | DAMAS-FISTA-Net | Direct | 0.613 | 0.276 | 0.755 | 0.567 | 0.445 |
| Analytic | Conv.-trained CNN | Direct | 0.432 | 0.288 | 0.902 | 0.658 | 0.395 |
| Analytic | Conv.-trained CNN | Conv., 80 | 0.478 | 0.441 | 0.968 | 0.542 | 0.016 |
| Analytic | Conv.-trained CNN | PC, 80 | 0.373 | 0.212 | 0.909 | 0.731 | 0.010 |
| Analytic | PC-trained CNN | Direct | 0.445 | 0.292 | 0.909 | 0.656 | 0.400 |
| Analytic | PC-trained CNN | Conv., 80 | 0.490 | 0.445 | 0.972 | 0.541 | 0.016 |
| Analytic | PC-trained CNN | PC, 80 | 0.382 | 0.216 | 0.917 | 0.731 | 0.010 |
| Finite snapshots | DAMAS-FISTA-Net | Direct | 0.615 | 0.278 | 0.757 | 0.566 | 0.446 |
| Finite snapshots | Conv.-trained CNN | Direct | 0.443 | 0.293 | 0.904 | 0.652 | 0.399 |
| Finite snapshots | Conv.-trained CNN | Conv., 80 | 0.487 | 0.448 | 0.972 | 0.538 | 0.016 |
| Finite snapshots | Conv.-trained CNN | PC, 80 | 0.379 | 0.215 | 0.911 | 0.729 | 0.010 |
| Finite snapshots | PC-trained CNN | Direct | 0.438 | 0.288 | 0.904 | 0.656 | 0.397 |
| Finite snapshots | PC-trained CNN | Conv., 80 | 0.482 | 0.440 | 0.971 | 0.544 | 0.016 |
| Finite snapshots | PC-trained CNN | PC, 80 | 0.376 | 0.216 | 0.912 | 0.729 | 0.010 |
