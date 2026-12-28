# Table 10: Classical methods and learned refiners

Eight seed means. Learned rows average both initializer origins. Missing learned timing entries are not estimates. Recorded baseline timing zeros are retained at the displayed precision. Reweighted-CF is reweighted fitting, not sparse Bayesian learning.

| Method | Model / budget | Circular Shape | Circular FP-pix | Circular CSM | Spiral Shape | Spiral FP-pix | Spiral CSM | ms/observation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BF | incoherent map | 1.295 | 0.787 | 0.6604 | 1.059 | 0.751 | 0.5110 | 0 |
| BF-DR | incoherent map, diagonal removed | 1.110 | 0.737 | 0.5711 | 0.921 | 0.503 | 0.4641 | 0 |
| DAMAS-PGD | incoherent deconvolution, 60 FISTA | 0.719 | 0.250 | 0.3269 | 0.542 | 0.152 | 0.3098 | 17 |
| CLEAN-SC | coherent removal, 20 iterations | 1.407 | 0.462 | 0.5471 | 1.445 | 0.272 | 0.4435 | 14 |
| Sparse-CF | diagonal covariance fit, 80 iterations | 0.990 | 0.206 | 0.3840 | 0.717 | 0.043 | 0.3407 | 68 |
| Reweighted-CF | reweighted diagonal fit, 4x40 | 0.993 | 0.206 | 0.3603 | 0.706 | 0.052 | 0.3218 | 220 |
| LowRank-CF | rank-4 factor, 40 Adam | 1.569 | 0.788 | 0.1627 | 1.409 | 0.787 | 0.2223 | 132 |
| Gridless-CF | 6 monopoles, 60 steps | 0.682 | 0.222 | 0.3799 | 0.528 | 0.143 | 0.3237 | 303 |
| Conventional, learned initialization, 80 Adam | rank-6 diagonal + low-rank | 0.569 | 0.481 | 0.0176 | 0.695 | 0.471 | 0.0205 | -- |
| PC, learned initialization, 80 Adam | rank-6 diagonal + low-rank | 0.468 | 0.242 | 0.0110 | 0.594 | 0.310 | 0.0160 | -- |
