# Table 6: Source-family comparison without an anchor, two rates

Eighty updates. Paired seed-level reductions, averaged over eight seeds. Positive values favor PC. The two-rate evaluation reuses the scalar-rate evaluation streams.

| Initializer | Source family | CSM (%) | Shape (%) | FP-pix (%) | Recall (pp) | IoU (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| Conv.-trained CNN | Point | +24.5 | +3.9 | -5.4 | +0.5 | -0.4 |
| Conv.-trained CNN | Line | -0.3 | -1.5 | +3.1 | -0.4 | +0.0 |
| Conv.-trained CNN | Arc | +16.1 | +5.0 | +8.1 | -0.8 | +0.5 |
| Conv.-trained CNN | Coherent line | -38.8 | +43.5 | +47.4 | -7.2 | +26.9 |
| Conv.-trained CNN | Coherent arc | -22.9 | +39.8 | +41.7 | -3.8 | +28.2 |
| Conv.-trained CNN | Blade mixture | -11.7 | +20.4 | +65.0 | -2.6 | +14.7 |
| Conv.-trained CNN | All families | -4.9 | +30.0 | +38.4 | -2.4 | +11.7 |
| PC-trained CNN | Point | +22.4 | +1.7 | -7.0 | +0.6 | -0.5 |
| PC-trained CNN | Line | -1.2 | -0.7 | -2.1 | -0.7 | -0.6 |
| PC-trained CNN | Arc | +15.7 | +2.7 | +7.9 | -0.8 | +0.4 |
| PC-trained CNN | Coherent line | -38.2 | +43.1 | +46.9 | -7.6 | +26.5 |
| PC-trained CNN | Coherent arc | -21.9 | +40.0 | +41.3 | -4.0 | +28.1 |
| PC-trained CNN | Blade mixture | -10.3 | +19.9 | +63.9 | -2.5 | +13.7 |
| PC-trained CNN | All families | -5.3 | +29.6 | +37.7 | -2.5 | +11.3 |
| Deterministic | Point | -19.9 | +35.2 | +25.8 | +1.1 | +18.4 |
| Deterministic | Line | -13.4 | +30.1 | +19.8 | +1.0 | +10.4 |
| Deterministic | Arc | -29.8 | +32.0 | +26.6 | -0.8 | +15.8 |
| Deterministic | Coherent line | -5.2 | +19.6 | +24.6 | -0.6 | +16.1 |
| Deterministic | Coherent arc | +0.8 | +21.7 | +27.4 | +1.6 | +20.5 |
| Deterministic | Blade mixture | -27.1 | +8.9 | +12.1 | +0.0 | +6.3 |
| Deterministic | All families | -16.1 | +26.5 | +23.4 | +0.4 | +14.6 |
