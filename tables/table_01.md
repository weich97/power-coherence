# Table 1: Initialization and refinement without an anchor

One learning rate per parameterization. Eight seed means with equal source-family and geometry weighting. Recall and IoU are higher-is-better. CSM and Shape are lower-is-better.

| Initializer | Updates | CSM (Conv. / PC) | Shape (Conv. / PC) | Recall (Conv. / PC) | IoU (Conv. / PC) |
| --- | --- | --- | --- | --- | --- |
| Deterministic | 0 | 0.343 / 0.343 | 1.174 / 1.174 | 0.999 / 0.999 | 0.232 / 0.232 |
| Deterministic | 80 | 0.024 / 0.016 | 1.110 / 0.948 | 0.999 / 0.997 | 0.222 / 0.316 |
| Conv.-trained CNN | 0 | 0.410 / 0.410 | 0.627 / 0.627 | 0.899 / 0.899 | 0.594 / 0.594 |
| Conv.-trained CNN | 80 | 0.018 / 0.011 | 0.677 / 0.443 | 0.984 / 0.905 | 0.465 / 0.698 |
| PC-trained CNN | 0 | 0.408 / 0.408 | 0.630 / 0.630 | 0.897 / 0.897 | 0.590 / 0.590 |
| PC-trained CNN | 80 | 0.018 / 0.011 | 0.676 / 0.442 | 0.984 / 0.902 | 0.463 / 0.698 |
