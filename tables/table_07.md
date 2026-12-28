# Table 7: Power distribution, 80 updates without an anchor

Conventional / PC. Each component is expressed as a percentage of total power and averaged over eight seeds. Both methods use two learning rates.

| Initializer | Source family | Low-rank share (%) | Outside: diagonal (%) | Outside: low-rank (%) | Outside: total (%) |
| --- | --- | --- | --- | --- | --- |
| Conv.-trained CNN | All families | 20.6 / 22.8 | 6.8 / 4.8 | 9.9 / 2.5 | 16.7 / 7.3 |
| Conv.-trained CNN | Coherent line | 46.0 / 49.6 | 13.7 / 7.9 | 23.0 / 6.1 | 36.7 / 14.0 |
| Conv.-trained CNN | Coherent arc | 44.4 / 50.3 | 15.4 / 9.4 | 24.1 / 7.6 | 39.5 / 17.0 |
| PC-trained CNN | All families | 20.3 / 22.8 | 6.8 / 4.8 | 9.7 / 2.6 | 16.5 / 7.4 |
| PC-trained CNN | Coherent line | 46.0 / 49.6 | 13.7 / 8.0 | 23.1 / 6.2 | 36.8 / 14.3 |
| PC-trained CNN | Coherent arc | 44.1 / 50.4 | 15.4 / 9.5 | 23.8 / 7.6 | 39.2 / 17.2 |
| Deterministic | All families | 43.2 / 45.4 | 17.9 / 13.8 | 17.8 / 8.1 | 35.6 / 21.9 |
| Deterministic | Coherent line | 48.4 / 52.9 | 18.6 / 14.6 | 17.9 / 10.5 | 36.4 / 25.1 |
| Deterministic | Coherent arc | 46.9 / 54.1 | 17.5 / 16.1 | 19.4 / 10.8 | 36.9 / 26.9 |
