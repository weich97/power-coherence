# Table 3: Symmetric learning-rate tuning, 80 updates and anchor weight 0.05

Relative reductions are computed within each seed and then averaged. Recall and IoU are absolute increases in percentage points. Positive values favor PC.

| Initializer | Policy | Objective (%) | CSM (%) | Shape (%) | FP-pix (%) | Recall (pp) | IoU (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Conv.-trained CNN | One rate | +27.6 | +31.4 | +16.3 | +42.1 | -5.8 | +16.1 |
| Conv.-trained CNN | Two rates | +18.6 | -15.2 | -2.7 | +19.7 | -5.5 | +4.1 |
| PC-trained CNN | One rate | +28.0 | +33.1 | +16.3 | +42.4 | -5.8 | +16.2 |
| PC-trained CNN | Two rates | +17.4 | -17.8 | -3.5 | +18.7 | -5.5 | +3.6 |
