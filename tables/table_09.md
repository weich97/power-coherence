# Table 9: Same initial covariance, 80 Adam updates

Eight seed means. Each seed first averages six source families. Paired refiners share the initial covariance and anchor. Lower is better.

| Array | Initializer origin | Objective (Conv. / PC) | Shape (Conv. / PC) | FP-pix (Conv. / PC) | CSM (Conv. / PC) |
| --- | --- | --- | --- | --- | --- |
| Circular | Conventional-trained | 0.0247 / 0.0154 | 0.565 / 0.465 | 0.480 / 0.240 | 0.0174 / 0.0110 |
| Circular | PC-trained | 0.0248 / 0.0158 | 0.574 / 0.471 | 0.482 / 0.244 | 0.0177 / 0.0111 |
| Spiral | Conventional-trained | 0.0266 / 0.0227 | 0.700 / 0.599 | 0.474 / 0.314 | 0.0202 / 0.0161 |
| Spiral | PC-trained | 0.0270 / 0.0225 | 0.691 / 0.589 | 0.469 / 0.306 | 0.0207 / 0.0158 |
