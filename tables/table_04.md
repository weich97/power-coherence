# Table 4: Full initialization control without an anchor

Same aggregation and one-rate policy as Table 2, with FP-pix and the 20-update endpoints included.

| Initializer | Updates | CSM (Conv. / PC) | Shape (Conv. / PC) | FP-pix (Conv. / PC) | Recall (Conv. / PC) | IoU (Conv. / PC) |
| --- | --- | --- | --- | --- | --- | --- |
| Deterministic | 0 | 0.343 / 0.343 | 1.174 / 1.174 | 0.768 / 0.768 | 0.999 / 0.999 | 0.232 / 0.232 |
| Deterministic | 20 | 0.061 / 0.055 | 1.144 / 1.017 | 0.782 / 0.740 | 0.999 / 0.998 | 0.218 / 0.260 |
| Deterministic | 80 | 0.024 / 0.016 | 1.110 / 0.948 | 0.778 / 0.684 | 0.999 / 0.997 | 0.222 / 0.316 |
| Conv.-trained CNN | 0 | 0.410 / 0.410 | 0.627 / 0.627 | 0.348 / 0.348 | 0.899 / 0.899 | 0.594 / 0.594 |
| Conv.-trained CNN | 20 | 0.050 / 0.042 | 0.659 / 0.510 | 0.491 / 0.289 | 0.973 / 0.900 | 0.497 / 0.650 |
| Conv.-trained CNN | 80 | 0.018 / 0.011 | 0.677 / 0.443 | 0.527 / 0.239 | 0.984 / 0.905 | 0.465 / 0.698 |
| PC-trained CNN | 0 | 0.408 / 0.408 | 0.630 / 0.630 | 0.351 / 0.351 | 0.897 / 0.897 | 0.590 / 0.590 |
| PC-trained CNN | 20 | 0.052 / 0.043 | 0.659 / 0.512 | 0.490 / 0.289 | 0.971 / 0.897 | 0.497 / 0.649 |
| PC-trained CNN | 80 | 0.018 / 0.011 | 0.676 / 0.442 | 0.529 / 0.237 | 0.984 / 0.902 | 0.463 / 0.698 |
