# Table 8: Strengthened LowRank-CF and learned refiners

Eight seed means at rank six and 80 updates. LowRank-CF has a random start and a purely low-rank covariance. Learned refiners use a diagonal-plus-low-rank family.

| Method | Initializer | Policy | CSM | Shape | FP-pix | Recall | IoU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LowRank-CF | Random |  | 0.0369 | 1.5004 | 0.7887 | 1.0000 | 0.2113 |
| Conv. | Conv.-trained CNN | One rate | 0.0194 | 0.6318 | 0.4778 | 0.9767 | 0.5119 |
| PC | Conv.-trained CNN | One rate | 0.0133 | 0.5291 | 0.2770 | 0.9188 | 0.6731 |
| Conv. | Conv.-trained CNN | Two rates | 0.0139 | 0.5500 | 0.3876 | 0.9670 | 0.5954 |
| PC | Conv.-trained CNN | Two rates | 0.0160 | 0.5649 | 0.3114 | 0.9121 | 0.6368 |
| Conv. | PC-trained CNN | One rate | 0.0197 | 0.6331 | 0.4781 | 0.9751 | 0.5115 |
| PC | PC-trained CNN | One rate | 0.0132 | 0.5297 | 0.2759 | 0.9167 | 0.6730 |
| Conv. | PC-trained CNN | Two rates | 0.0136 | 0.5472 | 0.3827 | 0.9651 | 0.5997 |
| PC | PC-trained CNN | Two rates | 0.0160 | 0.5662 | 0.3118 | 0.9096 | 0.6353 |
