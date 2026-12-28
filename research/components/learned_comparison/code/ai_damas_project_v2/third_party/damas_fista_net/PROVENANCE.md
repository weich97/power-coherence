# DAMAS-FISTA-Net source

Original authors: Hao Liang, Guanxing Zhou, Xiaotong Tu, Andreas Jakobsson,
Xinghao Ding, and Yue Huang. *Learning an Interpretable End-to-End Network for
Real-Time Acoustic Beamforming*, Journal of Sound and Vibration, 2024.

Author repository: https://github.com/HauLiang/DAMAS-FISTA-Net
Pinned commit: bd74ab0e4fda2c37e3ef13fefd1fb0fbab1678c4
Original file: networks/damas_fista_net.py
SHA256: bb5bb4bf0dc02132e30b3333ac484788444f4f6dc565166cdf9a316ec6d92b33

`upstream.py` is the original unmodified network file. The MIT license is
retained in LICENSE. The experiment wrapper replaces only the grid-sized
1681-by-1681 mapping layer by an N-by-N layer for our 357-point grid. It uses
the original five iterations, learned pre-imaging, reconstruction, momentum,
and mapping operations. Steering/PSF matrices are recomputed for our geometry.
For unit-norm steering H, wk=M*H makes the original pre-imaging operation equal
to diag(H* C H). All methods receive the same unit-trace observations and
unit-sum map targets. The external network retains its original squared-map
training loss and Adam weight decay 0.01. Training here is a budget-controlled
retraining on this paper's data, not reproduction of the original authors'
dataset scores. It does not output a coherent source covariance. A diagonal
map-induced CSM score is explicitly labeled as such when reported.
