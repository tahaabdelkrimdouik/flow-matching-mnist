Per-sample error vs RK4-512 (cond_ot model, 500 samples)

| method | N | RMSE (all) | median | 90th pct | max | digit flips | RMSE w/o flips |
|---|---|---|---|---|---|---|---|
| euler | 1 | 0.4959 | 0.4831 | 0.5828 | 0.717 | 89.8% | 0.4967 |
| euler | 8 | 0.1912 | 0.1277 | 0.3095 | 0.613 | 18.4% | 0.1474 |
| euler | 32 | 0.0838 | 0.0308 | 0.1284 | 0.420 | 4.8% | 0.0677 |
| euler | 64 | 0.0510 | 0.0156 | 0.0555 | 0.415 | 2.4% | 0.0387 |
| midpoint | 1 | 0.5107 | 0.4848 | 0.6638 | 0.901 | 67.2% | 0.4498 |
| midpoint | 8 | 0.0807 | 0.0196 | 0.1314 | 0.513 | 4.4% | 0.0623 |
| midpoint | 32 | 0.0122 | 0.0029 | 0.0097 | 0.130 | 0.2% | 0.0123 |
| midpoint | 64 | 0.0147 | 0.0011 | 0.0027 | 0.301 | 0.4% | 0.0058 |
| rk4 | 1 | 0.3550 | 0.3277 | 0.4656 | 0.692 | 89.8% | 0.3089 |
| rk4 | 8 | 0.0257 | 0.0144 | 0.0243 | 0.290 | 0.6% | 0.0194 |
| rk4 | 32 | 0.0054 | 0.0019 | 0.0032 | 0.085 | 0.0% | 0.0054 |
| rk4 | 64 | 0.0114 | 0.0007 | 0.0014 | 0.254 | 0.2% | 0.0015 |

euler N=1: RMSE to the MNIST mean image 0.0385, pixel std between samples 0.0347, majority digit 8
midpoint N=1: RMSE to the MNIST mean image 0.6102, pixel std between samples 0.3822, majority digit 8
rk4 N=1: RMSE to the MNIST mean image 0.3427, pixel std between samples 0.2928, majority digit 8

For scale: pixel std of the noise is 1.0; MNIST pixels span [-1, 1].
