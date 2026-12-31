# Results

Made by `scripts/make_report.py` from `results/results.json`. Do not edit by hand.

## Reproduction: benchmark row split, one seed

The paper's printed RMSE values are square roots of the RMSE; they are squared here. Its C_D MAE for real airfoils is taken from the author's notebook (0.00081; the paper prints 0.000081).

| Data | Source | C_L RMSE | C_L MAE | C_L R2 | C_D RMSE | C_D MAE | C_D R2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Real | Paper | 0.0316 | 0.0211 | 0.9967 | 0.00182 | 0.00081 | 0.9899 |
| Real | MLP (mine) | 0.0365 | 0.0248 | 0.9958 | 0.00284 | 0.00120 | 0.9717 |
| Real | 1D-CNN (mine) | 0.0246 | 0.0164 | 0.9981 | 0.00211 | 0.00077 | 0.9845 |
| Real+GAN | Paper | 0.0330 | 0.0221 | 0.9966 | 0.00233 | 0.00112 | 0.9829 |
| Real+GAN | MLP (mine) | 0.0407 | 0.0277 | 0.9947 | 0.00305 | 0.00134 | 0.9687 |
| Real+GAN | 1D-CNN (mine) | 0.0251 | 0.0165 | 0.9980 | 0.00224 | 0.00080 | 0.9831 |

## Reproduction: NACA0012 at Re = 5e5, benchmark row split, one seed

Paper: Section 3.4. NACA0012 is removed from my training data; the author's code does not remove its copy n0012.

| Data | Source | C_L RMSE XFOIL | C_D RMSE XFOIL | C_D R2 XFOIL | C_L RMSE CFD | C_D RMSE CFD | C_D R2 CFD |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Real | Paper | 0.030 | 0.002 | 0.973 | 0.065 | 0.004 | 0.810 |
| Real | MLP (mine) | 0.016 | 0.0009 | 0.993 | 0.061 | 0.0039 | 0.818 |
| Real | 1D-CNN (mine) | 0.015 | 0.0007 | 0.996 | 0.064 | 0.0043 | 0.780 |
| Real+GAN | Paper | 0.025 | 0.002 | 0.990 | 0.060 | 0.004 | 0.826 |
| Real+GAN | MLP (mine) | 0.027 | 0.0013 | 0.986 | 0.051 | 0.0044 | 0.771 |
| Real+GAN | 1D-CNN (mine) | 0.015 | 0.0006 | 0.997 | 0.052 | 0.0040 | 0.807 |

## Unseen airfoils: whole test set

Mean ± standard deviation over 5 seeds. Plausible rows: test rows with C_D of at least the laminar flat-plate friction drag; lower values are likely false XFOIL convergences.

| Data | Training | Scaling | Model | C_L RMSE | C_L R2 | C_D RMSE | C_D R2 | C_D R2, plausible rows | C_D RMSE without sc1095r8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Real | clean | feature | MLP | 0.0824 ± 0.0215 | 0.978 ± 0.012 | 0.00653 ± 0.00137 | 0.843 ± 0.072 | 0.843 ± 0.072 | 0.00624 ± 0.00147 |
| Real | clean | feature | 1D-CNN | 0.0613 ± 0.0145 | 0.988 ± 0.006 | 0.00517 ± 0.00143 | 0.901 ± 0.059 | 0.901 ± 0.059 | 0.00455 ± 0.00008 |
| Real+GAN | clean | feature | MLP | 0.0632 ± 0.0087 | 0.987 ± 0.004 | 0.00606 ± 0.00135 | 0.872 ± 0.052 | 0.872 ± 0.052 | 0.00537 ± 0.00089 |
| Real+GAN | clean | feature | 1D-CNN | 0.0862 ± 0.0652 | 0.966 ± 0.052 | 0.00716 ± 0.00432 | 0.783 ± 0.260 | 0.783 ± 0.260 | 0.00445 ± 0.00058 |
| Real+GAN | clean | channel | MLP | 0.0656 ± 0.0043 | 0.986 ± 0.002 | 0.00553 ± 0.00014 | 0.896 ± 0.010 | 0.896 ± 0.010 | 0.00549 ± 0.00017 |
| Real+GAN | clean | channel | 1D-CNN | 0.0556 ± 0.0017 | 0.990 ± 0.001 | 0.00535 ± 0.00019 | 0.903 ± 0.005 | 0.903 ± 0.005 | 0.00531 ± 0.00017 |
| Real+GAN | noise | feature | MLP | 0.0667 ± 0.0101 | 0.985 ± 0.004 | 0.00560 ± 0.00052 | 0.893 ± 0.015 | 0.893 ± 0.015 | 0.00535 ± 0.00027 |
| Real+GAN | noise | feature | 1D-CNN | 0.0594 ± 0.0041 | 0.989 ± 0.002 | 0.00543 ± 0.00058 | 0.899 ± 0.021 | 0.899 ± 0.021 | 0.00540 ± 0.00057 |

## 1D-CNN minus MLP, same seed

Median difference over the seeds; in brackets, how many seeds favour the 1D-CNN. Negative is better.

| Data | Training | Scaling | Test C_L RMSE | Test C_D RMSE | NACA C_L RMSE | NACA C_D RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| Real | clean | feature | -0.0209 (4 of 5) | -0.00079 (4 of 5) | -0.0031 (4 of 5) | -0.00080 (5 of 5) |
| Real+GAN | clean | feature | -0.0035 (3 of 5) | -0.00084 (4 of 5) | -0.0012 (3 of 5) | -0.00038 (5 of 5) |
| Real+GAN | clean | channel | -0.0109 (5 of 5) | -0.00020 (4 of 5) | -0.0136 (5 of 5) | -0.00025 (4 of 5) |
| Real+GAN | noise | feature | -0.0020 (4 of 5) | -0.00031 (3 of 5) | +0.0008 (2 of 5) | -0.00089 (5 of 5) |

## Unseen airfoils, benchmark setup, seed by seed

Each pair is MLP / 1D-CNN. sc1095r8 is one airfoil whose x coordinates lie far from all others after per-feature scaling (largest input, in standard deviations, when it is not used for training). In the validation set it makes the training stop early; in the test set it dominates the RMSE.

| Data | Seed | sc1095r8 is in | Its largest input | Best epoch | C_D median | C_D RMSE | C_D RMSE without sc1095r8 | NACA C_D R2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Real | 0 | train | 35 | 62 / 82 | 0.00246 / 0.00192 | 0.00533 / 0.00454 | 0.00533 / 0.00454 | 0.989 / 0.999 |
| Real | 1 | validation | 160 | 3 / 13 | 0.00376 / 0.00210 | 0.00657 / 0.00458 | 0.00657 / 0.00458 | 0.940 / 0.990 |
| Real | 2 | validation | 181 | 2 / 17 | 0.00422 / 0.00217 | 0.00868 / 0.00444 | 0.00868 / 0.00444 | 0.958 / 0.998 |
| Real | 3 | test | 243 | 100 / 46 | 0.00228 / 0.00183 | 0.00674 / 0.00773 | 0.00526 / 0.00465 | 0.978 / 0.989 |
| Real | 4 | train | 34 | 26 / 10 | 0.00267 / 0.00239 | 0.00535 / 0.00457 | 0.00535 / 0.00457 | 0.987 / 0.998 |
| Real+GAN | 0 | train | 37 | 50 / 48 | 0.00266 / 0.00197 | 0.00519 / 0.00435 | 0.00519 / 0.00435 | 0.994 / 0.997 |
| Real+GAN | 1 | train | 37 | 60 / 63 | 0.00245 / 0.00194 | 0.00489 / 0.00386 | 0.00489 / 0.00386 | 0.994 / 0.998 |
| Real+GAN | 2 | test | 156 | 95 / 61 | 0.00240 / 0.00201 | 0.00801 / 0.00773 | 0.00491 / 0.00420 | 0.995 / 0.999 |
| Real+GAN | 3 | test | 190 | 85 / 35 | 0.00241 / 0.00196 | 0.00527 / 0.01442 | 0.00491 / 0.00442 | 0.989 / 0.996 |
| Real+GAN | 4 | validation | 157 | 13 / 12 | 0.00368 / 0.00247 | 0.00694 / 0.00542 | 0.00694 / 0.00542 | 0.985 / 0.992 |

## Unseen airfoils: error per airfoil

RMSE worked out for each test airfoil, then summarised.

| Data | Training | Scaling | Model | C_L median | C_L 95th pct. | C_L worst | C_D median | C_D 95th pct. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Real | clean | feature | MLP | 0.0500 ± 0.0184 | 0.1453 ± 0.0601 | 0.59 ± 0.26 | 0.00307 ± 0.00086 | 0.01180 ± 0.00332 |
| Real | clean | feature | 1D-CNN | 0.0355 ± 0.0060 | 0.1010 ± 0.0177 | 0.47 ± 0.38 | 0.00208 ± 0.00022 | 0.00923 ± 0.00102 |
| Real+GAN | clean | feature | MLP | 0.0414 ± 0.0096 | 0.1105 ± 0.0090 | 0.40 ± 0.15 | 0.00272 ± 0.00054 | 0.01123 ± 0.00148 |
| Real+GAN | clean | feature | 1D-CNN | 0.0344 ± 0.0051 | 0.1022 ± 0.0069 | 0.98 ± 1.35 | 0.00207 ± 0.00022 | 0.00893 ± 0.00122 |
| Real+GAN | clean | channel | MLP | 0.0466 ± 0.0038 | 0.1180 ± 0.0073 | 0.37 ± 0.11 | 0.00301 ± 0.00008 | 0.01133 ± 0.00064 |
| Real+GAN | clean | channel | 1D-CNN | 0.0394 ± 0.0020 | 0.1016 ± 0.0052 | 0.28 ± 0.09 | 0.00258 ± 0.00013 | 0.01130 ± 0.00089 |
| Real+GAN | noise | feature | MLP | 0.0419 ± 0.0024 | 0.1081 ± 0.0054 | 0.53 ± 0.32 | 0.00284 ± 0.00022 | 0.01144 ± 0.00113 |
| Real+GAN | noise | feature | 1D-CNN | 0.0420 ± 0.0036 | 0.1077 ± 0.0108 | 0.32 ± 0.09 | 0.00271 ± 0.00016 | 0.01117 ± 0.00132 |

## NACA0012 at Re = 5e5, removed from training

XFOIL itself against CFD: C_D RMSE 0.00422, R2 0.787.

| Data | Training | Scaling | Model | C_L RMSE XFOIL | C_D RMSE XFOIL | C_D R2 XFOIL | C_D RMSE CFD | C_D R2 CFD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Real | clean | feature | MLP | 0.0409 ± 0.0162 | 0.00183 ± 0.00068 | 0.970 ± 0.021 | 0.00403 ± 0.00036 | 0.805 ± 0.034 |
| Real | clean | feature | 1D-CNN | 0.0312 ± 0.0052 | 0.00073 ± 0.00037 | 0.995 ± 0.005 | 0.00437 ± 0.00027 | 0.771 ± 0.028 |
| Real+GAN | clean | feature | MLP | 0.0266 ± 0.0071 | 0.00101 ± 0.00023 | 0.992 ± 0.004 | 0.00396 ± 0.00022 | 0.812 ± 0.021 |
| Real+GAN | clean | feature | 1D-CNN | 0.0287 ± 0.0091 | 0.00064 ± 0.00023 | 0.996 ± 0.003 | 0.00412 ± 0.00035 | 0.796 ± 0.034 |
| Real+GAN | clean | channel | MLP | 0.0349 ± 0.0087 | 0.00109 ± 0.00050 | 0.989 ± 0.010 | 0.00366 ± 0.00020 | 0.840 ± 0.018 |
| Real+GAN | clean | channel | 1D-CNN | 0.0196 ± 0.0038 | 0.00078 ± 0.00026 | 0.995 ± 0.003 | 0.00410 ± 0.00025 | 0.798 ± 0.024 |
| Real+GAN | noise | feature | MLP | 0.0286 ± 0.0061 | 0.00152 ± 0.00055 | 0.980 ± 0.013 | 0.00479 ± 0.00044 | 0.724 ± 0.052 |
| Real+GAN | noise | feature | 1D-CNN | 0.0291 ± 0.0108 | 0.00082 ± 0.00035 | 0.994 ± 0.004 | 0.00417 ± 0.00027 | 0.791 ± 0.027 |

## Coordinate noise at prediction time

Real+GAN data, unseen airfoils.

| Noise (chords) | Training | Scaling | Model | Test C_L RMSE | Test C_D RMSE | NACA C_D R2, one copy | NACA C_D R2, mean of 200 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | clean | feature | MLP | 0.0632 ± 0.0087 | 0.00606 ± 0.00135 | 0.992 ± 0.004 | same |
| 0.0001 | clean | feature | MLP | 0.0692 ± 0.0106 | 0.00719 ± 0.00174 | 0.975 ± 0.011 | 0.989 ± 0.006 |
| 0.0003 | clean | feature | MLP | 0.0993 ± 0.0244 | 0.01126 ± 0.00270 | 0.763 ± 0.171 | 0.903 ± 0.082 |
| 0.001 | clean | feature | MLP | 0.2539 ± 0.0974 | 0.02439 ± 0.00326 | -2.144 ± 0.794 | 0.167 ± 0.274 |
| 0.003 | clean | feature | MLP | 0.8105 ± 0.3748 | 0.07092 ± 0.01962 | -29.045 ± 9.631 | -4.841 ± 4.010 |
| 0 | clean | feature | 1D-CNN | 0.0862 ± 0.0652 | 0.00716 ± 0.00432 | 0.996 ± 0.003 | same |
| 0.0001 | clean | feature | 1D-CNN | 0.0922 ± 0.0648 | 0.00786 ± 0.00435 | 0.986 ± 0.008 | 0.994 ± 0.005 |
| 0.0003 | clean | feature | 1D-CNN | 0.1140 ± 0.0612 | 0.00968 ± 0.00448 | 0.900 ± 0.088 | 0.936 ± 0.070 |
| 0.001 | clean | feature | 1D-CNN | 0.1986 ± 0.0575 | 0.01564 ± 0.00595 | -0.318 ± 1.476 | 0.176 ± 0.950 |
| 0.003 | clean | feature | 1D-CNN | 0.4369 ± 0.1399 | 0.03561 ± 0.01583 | -9.336 ± 9.744 | -4.565 ± 5.448 |
| 0 | clean | channel | MLP | 0.0656 ± 0.0043 | 0.00553 ± 0.00014 | 0.989 ± 0.010 | same |
| 0.0001 | clean | channel | MLP | 0.0656 ± 0.0043 | 0.00553 ± 0.00014 | 0.989 ± 0.010 | 0.989 ± 0.010 |
| 0.0003 | clean | channel | MLP | 0.0657 ± 0.0043 | 0.00553 ± 0.00014 | 0.989 ± 0.010 | 0.989 ± 0.010 |
| 0.001 | clean | channel | MLP | 0.0663 ± 0.0042 | 0.00561 ± 0.00013 | 0.987 ± 0.010 | 0.989 ± 0.010 |
| 0.003 | clean | channel | MLP | 0.0720 ± 0.0030 | 0.00637 ± 0.00017 | 0.969 ± 0.011 | 0.986 ± 0.011 |
| 0 | clean | channel | 1D-CNN | 0.0556 ± 0.0017 | 0.00535 ± 0.00019 | 0.995 ± 0.003 | same |
| 0.0001 | clean | channel | 1D-CNN | 0.0556 ± 0.0017 | 0.00536 ± 0.00019 | 0.995 ± 0.003 | 0.995 ± 0.003 |
| 0.0003 | clean | channel | 1D-CNN | 0.0561 ± 0.0017 | 0.00541 ± 0.00020 | 0.994 ± 0.002 | 0.995 ± 0.002 |
| 0.001 | clean | channel | 1D-CNN | 0.0605 ± 0.0020 | 0.00589 ± 0.00030 | 0.988 ± 0.007 | 0.994 ± 0.007 |
| 0.003 | clean | channel | 1D-CNN | 0.0863 ± 0.0061 | 0.00856 ± 0.00091 | 0.802 ± 0.087 | 0.853 ± 0.077 |
| 0 | noise | feature | MLP | 0.0667 ± 0.0101 | 0.00560 ± 0.00052 | 0.980 ± 0.013 | same |
| 0.0001 | noise | feature | MLP | 0.0667 ± 0.0101 | 0.00559 ± 0.00052 | 0.980 ± 0.013 | 0.980 ± 0.013 |
| 0.0003 | noise | feature | MLP | 0.0667 ± 0.0102 | 0.00558 ± 0.00050 | 0.980 ± 0.013 | 0.981 ± 0.013 |
| 0.001 | noise | feature | MLP | 0.0677 ± 0.0105 | 0.00561 ± 0.00049 | 0.984 ± 0.009 | 0.989 ± 0.008 |
| 0.003 | noise | feature | MLP | 0.1135 ± 0.0146 | 0.00760 ± 0.00105 | 0.913 ± 0.034 | 0.944 ± 0.032 |
| 0 | noise | feature | 1D-CNN | 0.0594 ± 0.0041 | 0.00543 ± 0.00058 | 0.994 ± 0.004 | same |
| 0.0001 | noise | feature | 1D-CNN | 0.0592 ± 0.0041 | 0.00541 ± 0.00055 | 0.993 ± 0.003 | 0.994 ± 0.003 |
| 0.0003 | noise | feature | 1D-CNN | 0.0589 ± 0.0041 | 0.00536 ± 0.00051 | 0.993 ± 0.002 | 0.994 ± 0.002 |
| 0.001 | noise | feature | 1D-CNN | 0.0592 ± 0.0038 | 0.00537 ± 0.00047 | 0.992 ± 0.003 | 0.995 ± 0.003 |
| 0.003 | noise | feature | 1D-CNN | 0.0775 ± 0.0111 | 0.00626 ± 0.00038 | 0.969 ± 0.026 | 0.977 ± 0.030 |

## How close unseen airfoils are to the training airfoils

Share of test airfoils that have a training airfoil this close (RMS distance after aligning nose and tail). Pairs within 0.0005 chords are kept on one side of the split. The VAE-GAN that made the generated airfoils was trained on the real ones, also on later test airfoils. Its nearest shape is 0.0016 chords from a real airfoil and 0.0042 from NACA0012, so none is a copy.

| Data | Seed | Within 0.001 chords | Within 0.002 chords | Smallest standard deviation of an x coordinate |
| --- | --- | --- | --- | --- |
| Real | 0 | 9.8% | 41.6% | 2.9e-04 |
| Real | 1 | 8.8% | 37.1% | 8.4e-05 |
| Real | 2 | 15.4% | 42.2% | 8.8e-05 |
| Real | 3 | 15.1% | 38.8% | 6.8e-05 |
| Real | 4 | 10.4% | 33.7% | 2.9e-04 |
| Real+GAN | 0 | 10.5% | 34.7% | 2.7e-04 |
| Real+GAN | 1 | 10.5% | 33.8% | 2.7e-04 |
| Real+GAN | 2 | 11.7% | 38.2% | 8.4e-05 |
| Real+GAN | 3 | 12.6% | 38.4% | 8.7e-05 |
| Real+GAN | 4 | 10.4% | 35.8% | 7.9e-05 |

## Before and after the label correction

Unseen airfoils. Each network is scored against the labels it was trained on, and the test airfoils differ, so small changes mean little. The NACA0012 reference is the same in both.

| Data | Training | Scaling | Model | Labels | C_D RMSE | C_D median | C_L median | NACA C_D R2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Real | clean | feature | MLP | first | 0.00559 ± 0.00079 | 0.00333 ± 0.00015 | 0.0390 ± 0.0021 | 0.975 ± 0.023 |
| Real | clean | feature | MLP | corrected | 0.00653 ± 0.00137 | 0.00307 ± 0.00086 | 0.0500 ± 0.0184 | 0.970 ± 0.021 |
| Real | clean | feature | 1D-CNN | first | 0.00512 ± 0.00054 | 0.00290 ± 0.00031 | 0.0379 ± 0.0012 | 0.977 ± 0.031 |
| Real | clean | feature | 1D-CNN | corrected | 0.00517 ± 0.00143 | 0.00208 ± 0.00022 | 0.0355 ± 0.0060 | 0.995 ± 0.005 |
| Real+GAN | clean | feature | MLP | first | 0.00671 ± 0.00124 | 0.00362 ± 0.00018 | 0.0432 ± 0.0025 | 0.984 ± 0.007 |
| Real+GAN | clean | feature | MLP | corrected | 0.00606 ± 0.00135 | 0.00272 ± 0.00054 | 0.0414 ± 0.0096 | 0.992 ± 0.004 |
| Real+GAN | clean | feature | 1D-CNN | first | 0.00652 ± 0.00226 | 0.00323 ± 0.00021 | 0.0395 ± 0.0025 | 0.984 ± 0.010 |
| Real+GAN | clean | feature | 1D-CNN | corrected | 0.00716 ± 0.00432 | 0.00207 ± 0.00022 | 0.0344 ± 0.0051 | 0.996 ± 0.003 |
| Real+GAN | clean | channel | MLP | first | 0.00637 ± 0.00059 | 0.00401 ± 0.00007 | 0.0491 ± 0.0008 | 0.985 ± 0.009 |
| Real+GAN | clean | channel | MLP | corrected | 0.00553 ± 0.00014 | 0.00301 ± 0.00008 | 0.0466 ± 0.0038 | 0.989 ± 0.010 |
| Real+GAN | clean | channel | 1D-CNN | first | 0.00628 ± 0.00046 | 0.00379 ± 0.00014 | 0.0439 ± 0.0010 | 0.994 ± 0.005 |
| Real+GAN | clean | channel | 1D-CNN | corrected | 0.00535 ± 0.00019 | 0.00258 ± 0.00013 | 0.0394 ± 0.0020 | 0.995 ± 0.003 |
| Real+GAN | noise | feature | MLP | first | 0.00654 ± 0.00069 | 0.00409 ± 0.00038 | 0.0458 ± 0.0027 | 0.972 ± 0.014 |
| Real+GAN | noise | feature | MLP | corrected | 0.00560 ± 0.00052 | 0.00284 ± 0.00022 | 0.0419 ± 0.0024 | 0.980 ± 0.013 |
| Real+GAN | noise | feature | 1D-CNN | first | 0.00624 ± 0.00065 | 0.00377 ± 0.00018 | 0.0482 ± 0.0047 | 0.942 ± 0.057 |
| Real+GAN | noise | feature | 1D-CNN | corrected | 0.00543 ± 0.00058 | 0.00271 ± 0.00016 | 0.0420 ± 0.0036 | 0.994 ± 0.004 |

## Runs

| Run | Epochs | Train min | Test airfoils | Also in training | Worst C_L airfoil | ms per prediction |
| --- | --- | --- | --- | --- | --- | --- |
| cnn_feature_real_random_s0 | 190 | 24.1 | 1924 | 1923 | n6h20 (0.15) | 0.22 |
| mlp_feature_real_random_s0 | 250 | 8.7 | 1924 | 1923 | sc20503 (0.39) | 0.09 |
| cnn_feature_real+gan_random_s0 | 192 | 29.1 | 2222 | 2221 | l1003 (0.17) | 0.22 |
| mlp_feature_real+gan_random_s0 | 170 | 6.9 | 2222 | 2221 | s9104 (0.33) | 0.09 |
| cnn_feature_real+gan_airfoil_s0 | 98 | 14.0 | 334 | 0 | goe570 (0.27) | 0.13 |
| cnn_channel_real+gan_airfoil_s0 | 112 | 16.7 | 334 | 0 | drgnfly (0.22) | 0.15 |
| mlp_feature_real+gan_airfoil_s0 | 100 | 4.0 | 334 | 0 | goe570 (0.31) | 0.05 |
| mlp_channel_real+gan_airfoil_s0 | 138 | 5.6 | 334 | 0 | gen_2837 (0.28) | 0.05 |
| cnn_feature_real+gan_airfoil_s1 | 113 | 16.0 | 334 | 0 | naca23024 (0.21) | 0.13 |
| cnn_channel_real+gan_airfoil_s1 | 96 | 14.4 | 334 | 0 | goe462 (0.22) | 0.14 |
| mlp_feature_real+gan_airfoil_s1 | 110 | 4.4 | 334 | 0 | ist-mt1-24 (0.25) | 0.05 |
| mlp_channel_real+gan_airfoil_s1 | 148 | 5.6 | 334 | 0 | goe462 (0.37) | 0.05 |
| cnn_feature_real+gan_airfoil_s2 | 111 | 16.1 | 343 | 0 | sc1095r8 (0.74) | 0.13 |
| cnn_channel_real+gan_airfoil_s2 | 102 | 14.6 | 343 | 0 | n5h20 (0.22) | 0.13 |
| mlp_feature_real+gan_airfoil_s2 | 145 | 5.9 | 343 | 0 | sc1095r8 (0.38) | 0.05 |
| mlp_channel_real+gan_airfoil_s2 | 190 | 7.6 | 343 | 0 | n5h20 (0.24) | 0.05 |
| cnn_feature_real+gan_airfoil_s3 | 85 | 12.6 | 349 | 0 | sc1095r8 (3.38) | 0.12 |
| cnn_channel_real+gan_airfoil_s3 | 112 | 15.5 | 349 | 0 | l1003 (0.37) | 0.12 |
| mlp_feature_real+gan_airfoil_s3 | 135 | 4.7 | 349 | 0 | sc1095r8 (0.62) | 0.05 |
| mlp_channel_real+gan_airfoil_s3 | 212 | 7.9 | 349 | 0 | l1003 (0.52) | 0.06 |
| cnn_feature_real+gan_airfoil_s4 | 62 | 8.3 | 327 | 0 | l1003 (0.32) | 0.13 |
| cnn_channel_real+gan_airfoil_s4 | 75 | 10.3 | 327 | 0 | l1003 (0.39) | 0.13 |
| mlp_feature_real+gan_airfoil_s4 | 63 | 2.0 | 327 | 0 | l1003 (0.46) | 0.05 |
| mlp_channel_real+gan_airfoil_s4 | 104 | 3.3 | 327 | 0 | l1003 (0.45) | 0.05 |
| cnn_feature_real_airfoil_s0 | 132 | 16.8 | 286 | 0 | glennmartin3 (0.28) | 0.13 |
| mlp_feature_real_airfoil_s0 | 112 | 4.0 | 286 | 0 | goe462 (0.31) | 0.05 |
| cnn_feature_real_airfoil_s1 | 63 | 8.1 | 283 | 0 | goe570 (0.23) | 0.13 |
| mlp_feature_real_airfoil_s1 | 53 | 1.9 | 283 | 0 | goe570 (0.57) | 0.05 |
| cnn_feature_real_airfoil_s2 | 67 | 8.4 | 306 | 0 | l1003 (0.27) | 0.12 |
| mlp_feature_real_airfoil_s2 | 52 | 1.8 | 306 | 0 | daytonwrightt1 (0.41) | 0.05 |
| cnn_feature_real_airfoil_s3 | 96 | 11.9 | 304 | 0 | sc1095r8 (1.13) | 0.12 |
| mlp_feature_real_airfoil_s3 | 150 | 5.2 | 304 | 0 | sc1095r8 (0.66) | 0.05 |
| cnn_feature_real_airfoil_s4 | 60 | 7.2 | 288 | 0 | s9104 (0.42) | 0.13 |
| mlp_feature_real_airfoil_s4 | 76 | 2.5 | 288 | 0 | s9104 (0.99) | 0.05 |
| cnn_feature_real+gan_airfoil_noise0.001_s0 | 66 | 7.8 | 334 | 0 | goe570 (0.34) | 0.13 |
| mlp_feature_real+gan_airfoil_noise0.001_s0 | 95 | 4.0 | 334 | 0 | drgnfly (0.22) | 0.05 |
| cnn_feature_real+gan_airfoil_noise0.001_s1 | 95 | 12.9 | 334 | 0 | naca23024 (0.20) | 0.13 |
| mlp_feature_real+gan_airfoil_noise0.001_s1 | 178 | 6.9 | 334 | 0 | stcyr234 (0.24) | 0.07 |
| cnn_feature_real+gan_airfoil_noise0.001_s2 | 77 | 10.5 | 343 | 0 | n5h20 (0.28) | 0.27 |
| mlp_feature_real+gan_airfoil_noise0.001_s2 | 167 | 7.1 | 343 | 0 | sc1095r8 (0.80) | 0.10 |
| cnn_feature_real+gan_airfoil_noise0.001_s3 | 95 | 13.7 | 349 | 0 | l1003 (0.45) | 0.18 |
| mlp_feature_real+gan_airfoil_noise0.001_s3 | 141 | 6.1 | 349 | 0 | sc1095r8 (0.93) | 0.07 |
| cnn_feature_real+gan_airfoil_noise0.001_s4 | 98 | 12.5 | 327 | 0 | l1003 (0.33) | 0.13 |
| mlp_feature_real+gan_airfoil_noise0.001_s4 | 163 | 7.3 | 327 | 0 | l1003 (0.48) | 0.05 |
