Per-sample error vs RK4-512 (vp model, 500 samples)

| method | N | RMSE (all) | median | 90th pct | max | digit flips | RMSE w/o flips |
|---|---|---|---|---|---|---|---|
| euler | 1 | 1.2330 | 1.2309 | 1.2725 | 1.324 | 90.8% | 1.2132 |
| euler | 8 | 0.2540 | 0.1911 | 0.3940 | 0.642 | 30.4% | 0.1949 |
| euler | 32 | 0.1091 | 0.0394 | 0.1650 | 0.529 | 6.6% | 0.0819 |
| euler | 64 | 0.0723 | 0.0204 | 0.0748 | 0.494 | 3.4% | 0.0515 |
| midpoint | 1 | 0.7505 | 0.7347 | 0.8150 | 0.984 | 84.4% | 0.7368 |
| midpoint | 8 | 0.0885 | 0.0271 | 0.1292 | 0.493 | 5.0% | 0.0659 |
| midpoint | 32 | 0.0242 | 0.0064 | 0.0140 | 0.428 | 0.4% | 0.0230 |
| midpoint | 64 | 0.0168 | 0.0051 | 0.0059 | 0.346 | 0.0% | 0.0168 |
| rk4 | 1 | 0.9194 | 0.9169 | 0.9549 | 1.006 | 90.8% | 0.9151 |
| rk4 | 8 | 0.0376 | 0.0327 | 0.0393 | 0.256 | 1.4% | 0.0344 |
| rk4 | 32 | 0.0106 | 0.0079 | 0.0140 | 0.070 | 0.6% | 0.0102 |
| rk4 | 64 | 0.0037 | 0.0025 | 0.0052 | 0.015 | 0.0% | 0.0037 |

euler N=1: RMSE to the MNIST mean image 1.2220, pixel std between samples 0.9846, majority digit 8
midpoint N=1: RMSE to the MNIST mean image 0.9134, pixel std between samples 0.8118, majority digit 8
rk4 N=1: RMSE to the MNIST mean image 0.9281, pixel std between samples 0.9211, majority digit 8

For scale: pixel std of the noise is 1.0; MNIST pixels span [-1, 1].
