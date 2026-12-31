# Results

Made by `scripts/make_report.py` from `results/results.json`. Do not edit by hand.

## Reproduction: benchmark row split, one seed

The paper's printed RMSE values are square roots of the RMSE; they are squared here. Its C_D MAE for real airfoils is taken from the author's notebook (0.00081; the paper prints 0.000081).

| Data | Source | C_L RMSE | C_L MAE | C_L R2 | C_D RMSE | C_D MAE | C_D R2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Real | Paper | 0.0316 | 0.0211 | 0.9967 | 0.00182 | 0.00081 | 0.9899 |
| Real | MLP (mine) | 0.0391 | 0.0262 | 0.9952 | 0.00350 | 0.00161 | 0.9716 |
| Real | 1D-CNN (mine) | 0.0261 | 0.0172 | 0.9979 | 0.00236 | 0.00095 | 0.9871 |
| Real+GAN | Paper | 0.0330 | 0.0221 | 0.9966 | 0.00233 | 0.00112 | 0.9829 |
| Real+GAN | MLP (mine) | 0.0424 | 0.0278 | 0.9943 | 0.00397 | 0.00175 | 0.9612 |
| Real+GAN | 1D-CNN (mine) | 0.0281 | 0.0173 | 0.9975 | 0.00288 | 0.00101 | 0.9796 |

## Unseen airfoils: whole test set

Mean ± standard deviation over 5 seeds. Plausible rows: test rows with C_D of at least the laminar flat-plate friction drag; lower values are likely false XFOIL convergences.

| Data | Training | Scaling | Model | C_L RMSE | C_L R2 | C_D RMSE | C_D R2 | C_D R2, plausible rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Real | clean | feature | MLP | 0.0622 ± 0.0109 | 0.988 ± 0.004 | 0.00559 ± 0.00079 | 0.915 ± 0.020 | 0.915 ± 0.020 |
| Real | clean | feature | 1D-CNN | 0.0578 ± 0.0062 | 0.990 ± 0.002 | 0.00512 ± 0.00054 | 0.929 ± 0.011 | 0.930 ± 0.011 |
| Real+GAN | clean | feature | MLP | 0.1421 ± 0.1285 | 0.891 ± 0.184 | 0.00671 ± 0.00124 | 0.885 ± 0.038 | 0.886 ± 0.038 |
| Real+GAN | clean | feature | 1D-CNN | 0.0598 ± 0.0060 | 0.989 ± 0.002 | 0.00652 ± 0.00226 | 0.884 ± 0.084 | 0.886 ± 0.082 |
| Real+GAN | clean | channel | MLP | 0.0716 ± 0.0079 | 0.984 ± 0.003 | 0.00637 ± 0.00059 | 0.897 ± 0.017 | 0.897 ± 0.017 |
| Real+GAN | clean | channel | 1D-CNN | 0.0666 ± 0.0094 | 0.986 ± 0.004 | 0.00628 ± 0.00046 | 0.900 ± 0.013 | 0.901 ± 0.013 |
| Real+GAN | noise | feature | MLP | 0.0669 ± 0.0070 | 0.986 ± 0.003 | 0.00654 ± 0.00069 | 0.892 ± 0.019 | 0.892 ± 0.019 |
| Real+GAN | noise | feature | 1D-CNN | 0.0665 ± 0.0039 | 0.986 ± 0.002 | 0.00624 ± 0.00065 | 0.901 ± 0.017 | 0.902 ± 0.017 |

## 1D-CNN minus MLP, same seed

Median difference over the seeds; in brackets, how many seeds favour the 1D-CNN. Negative is better.

| Data | Training | Scaling | Test C_L RMSE | Test C_D RMSE | NACA C_L RMSE | NACA C_D RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| Real | clean | feature | +0.0009 (2 of 5) | -0.00072 (4 of 5) | +0.0060 (1 of 5) | -0.00101 (3 of 5) |
| Real+GAN | clean | feature | -0.0180 (4 of 5) | -0.00046 (4 of 5) | +0.0010 (2 of 5) | +0.00016 (2 of 5) |
| Real+GAN | clean | channel | -0.0062 (4 of 5) | -0.00009 (4 of 5) | -0.0099 (5 of 5) | -0.00086 (3 of 5) |
| Real+GAN | noise | feature | -0.0003 (3 of 5) | -0.00043 (4 of 5) | +0.0049 (2 of 5) | +0.00112 (2 of 5) |

## Unseen airfoils: error per airfoil

RMSE worked out for each test airfoil, then summarised.

| Data | Training | Scaling | Model | C_L median | C_L 95th pct. | C_L worst | C_D median | C_D 95th pct. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Real | clean | feature | MLP | 0.0390 ± 0.0021 | 0.1110 ± 0.0122 | 0.42 ± 0.29 | 0.00333 ± 0.00015 | 0.01116 ± 0.00130 |
| Real | clean | feature | 1D-CNN | 0.0379 ± 0.0012 | 0.1010 ± 0.0052 | 0.36 ± 0.14 | 0.00290 ± 0.00031 | 0.00978 ± 0.00133 |
| Real+GAN | clean | feature | MLP | 0.0432 ± 0.0025 | 0.1118 ± 0.0096 | 1.96 ± 2.22 | 0.00362 ± 0.00018 | 0.01209 ± 0.00141 |
| Real+GAN | clean | feature | 1D-CNN | 0.0395 ± 0.0025 | 0.1045 ± 0.0099 | 0.40 ± 0.13 | 0.00323 ± 0.00021 | 0.01067 ± 0.00122 |
| Real+GAN | clean | channel | MLP | 0.0491 ± 0.0008 | 0.1182 ± 0.0077 | 0.57 ± 0.29 | 0.00401 ± 0.00007 | 0.01293 ± 0.00125 |
| Real+GAN | clean | channel | 1D-CNN | 0.0439 ± 0.0010 | 0.1129 ± 0.0069 | 0.53 ± 0.27 | 0.00379 ± 0.00014 | 0.01268 ± 0.00105 |
| Real+GAN | noise | feature | MLP | 0.0458 ± 0.0027 | 0.1147 ± 0.0102 | 0.50 ± 0.19 | 0.00409 ± 0.00038 | 0.01295 ± 0.00125 |
| Real+GAN | noise | feature | 1D-CNN | 0.0482 ± 0.0047 | 0.1177 ± 0.0067 | 0.35 ± 0.14 | 0.00377 ± 0.00018 | 0.01225 ± 0.00159 |

## NACA0012 at Re = 5e5, removed from training

XFOIL itself against CFD: C_D RMSE 0.00422, R2 0.787.

| Data | Training | Scaling | Model | C_L RMSE XFOIL | C_D RMSE XFOIL | C_D R2 XFOIL | C_D RMSE CFD | C_D R2 CFD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Real | clean | feature | MLP | 0.0251 ± 0.0060 | 0.00160 ± 0.00086 | 0.975 ± 0.023 | 0.00422 ± 0.00039 | 0.785 ± 0.039 |
| Real | clean | feature | 1D-CNN | 0.0323 ± 0.0058 | 0.00146 ± 0.00099 | 0.977 ± 0.031 | 0.00458 ± 0.00054 | 0.747 ± 0.061 |
| Real+GAN | clean | feature | MLP | 0.0263 ± 0.0074 | 0.00138 ± 0.00033 | 0.984 ± 0.007 | 0.00404 ± 0.00057 | 0.802 ± 0.051 |
| Real+GAN | clean | feature | 1D-CNN | 0.0270 ± 0.0077 | 0.00137 ± 0.00042 | 0.984 ± 0.010 | 0.00421 ± 0.00032 | 0.787 ± 0.032 |
| Real+GAN | clean | channel | MLP | 0.0332 ± 0.0031 | 0.00132 ± 0.00047 | 0.985 ± 0.009 | 0.00356 ± 0.00052 | 0.846 ± 0.043 |
| Real+GAN | clean | channel | 1D-CNN | 0.0242 ± 0.0042 | 0.00080 ± 0.00038 | 0.994 ± 0.005 | 0.00395 ± 0.00054 | 0.811 ± 0.050 |
| Real+GAN | noise | feature | MLP | 0.0285 ± 0.0086 | 0.00182 ± 0.00050 | 0.972 ± 0.014 | 0.00497 ± 0.00066 | 0.701 ± 0.080 |
| Real+GAN | noise | feature | 1D-CNN | 0.0322 ± 0.0124 | 0.00240 ± 0.00138 | 0.942 ± 0.057 | 0.00492 ± 0.00097 | 0.702 ± 0.127 |

## Coordinate noise at prediction time

Real+GAN data, unseen airfoils.

| Noise (chords) | Training | Scaling | Model | Test C_L RMSE | Test C_D RMSE | NACA C_D R2, one copy | NACA C_D R2, mean of 200 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | clean | feature | MLP | 0.1421 ± 0.1285 | 0.00671 ± 0.00124 | 0.984 ± 0.007 | same |
| 0.0001 | clean | feature | MLP | 0.1478 ± 0.1262 | 0.00869 ± 0.00215 | 0.954 ± 0.024 | 0.983 ± 0.006 |
| 0.0003 | clean | feature | MLP | 0.1731 ± 0.1193 | 0.01432 ± 0.00402 | 0.642 ± 0.304 | 0.885 ± 0.097 |
| 0.001 | clean | feature | MLP | 0.3101 ± 0.1208 | 0.03223 ± 0.00827 | -3.898 ± 3.940 | -0.384 ± 1.046 |
| 0.003 | clean | feature | MLP | 0.8283 ± 0.2978 | 0.08941 ± 0.02802 | -47.233 ± 38.346 | -12.287 ± 8.166 |
| 0 | clean | feature | 1D-CNN | 0.0598 ± 0.0060 | 0.00652 ± 0.00226 | 0.984 ± 0.010 | same |
| 0.0001 | clean | feature | 1D-CNN | 0.0673 ± 0.0088 | 0.00746 ± 0.00234 | 0.979 ± 0.014 | 0.985 ± 0.012 |
| 0.0003 | clean | feature | 1D-CNN | 0.0945 ± 0.0176 | 0.00966 ± 0.00221 | 0.884 ± 0.083 | 0.918 ± 0.083 |
| 0.001 | clean | feature | 1D-CNN | 0.1926 ± 0.0470 | 0.01641 ± 0.00394 | -0.212 ± 0.744 | 0.254 ± 0.408 |
| 0.003 | clean | feature | 1D-CNN | 0.4373 ± 0.1145 | 0.04084 ± 0.01681 | -11.586 ± 9.377 | -5.140 ± 4.404 |
| 0 | clean | channel | MLP | 0.0716 ± 0.0079 | 0.00637 ± 0.00059 | 0.985 ± 0.009 | same |
| 0.0001 | clean | channel | MLP | 0.0716 ± 0.0079 | 0.00637 ± 0.00059 | 0.985 ± 0.009 | 0.985 ± 0.009 |
| 0.0003 | clean | channel | MLP | 0.0716 ± 0.0079 | 0.00638 ± 0.00058 | 0.984 ± 0.009 | 0.985 ± 0.009 |
| 0.001 | clean | channel | MLP | 0.0723 ± 0.0078 | 0.00653 ± 0.00055 | 0.983 ± 0.009 | 0.985 ± 0.009 |
| 0.003 | clean | channel | MLP | 0.0784 ± 0.0072 | 0.00772 ± 0.00052 | 0.965 ± 0.011 | 0.981 ± 0.010 |
| 0 | clean | channel | 1D-CNN | 0.0666 ± 0.0094 | 0.00628 ± 0.00046 | 0.994 ± 0.005 | same |
| 0.0001 | clean | channel | 1D-CNN | 0.0667 ± 0.0094 | 0.00628 ± 0.00045 | 0.994 ± 0.005 | 0.994 ± 0.005 |
| 0.0003 | clean | channel | 1D-CNN | 0.0670 ± 0.0094 | 0.00634 ± 0.00044 | 0.993 ± 0.005 | 0.994 ± 0.005 |
| 0.001 | clean | channel | 1D-CNN | 0.0711 ± 0.0095 | 0.00701 ± 0.00045 | 0.985 ± 0.007 | 0.992 ± 0.008 |
| 0.003 | clean | channel | 1D-CNN | 0.0963 ± 0.0131 | 0.01096 ± 0.00164 | 0.788 ± 0.113 | 0.843 ± 0.078 |
| 0 | noise | feature | MLP | 0.0669 ± 0.0070 | 0.00654 ± 0.00069 | 0.972 ± 0.014 | same |
| 0.0001 | noise | feature | MLP | 0.0669 ± 0.0070 | 0.00653 ± 0.00068 | 0.972 ± 0.014 | 0.972 ± 0.014 |
| 0.0003 | noise | feature | MLP | 0.0669 ± 0.0070 | 0.00651 ± 0.00066 | 0.974 ± 0.014 | 0.975 ± 0.013 |
| 0.001 | noise | feature | MLP | 0.0684 ± 0.0078 | 0.00660 ± 0.00072 | 0.984 ± 0.009 | 0.988 ± 0.008 |
| 0.003 | noise | feature | MLP | 0.1144 ± 0.0197 | 0.00956 ± 0.00117 | 0.896 ± 0.048 | 0.929 ± 0.041 |
| 0 | noise | feature | 1D-CNN | 0.0665 ± 0.0039 | 0.00624 ± 0.00065 | 0.942 ± 0.057 | same |
| 0.0001 | noise | feature | 1D-CNN | 0.0663 ± 0.0038 | 0.00623 ± 0.00065 | 0.945 ± 0.053 | 0.945 ± 0.053 |
| 0.0003 | noise | feature | 1D-CNN | 0.0657 ± 0.0035 | 0.00620 ± 0.00064 | 0.955 ± 0.039 | 0.956 ± 0.039 |
| 0.001 | noise | feature | 1D-CNN | 0.0659 ± 0.0030 | 0.00629 ± 0.00056 | 0.978 ± 0.021 | 0.981 ± 0.021 |
| 0.003 | noise | feature | 1D-CNN | 0.0811 ± 0.0030 | 0.00733 ± 0.00040 | 0.965 ± 0.021 | 0.972 ± 0.024 |

## Runs

| Run | Epochs | Train min | Test airfoils | Also in training | Worst C_L airfoil | ms per prediction |
| --- | --- | --- | --- | --- | --- | --- |
| cnn_feature_real_random_s0 | 202 | 24.1 | 1839 | 1834 | s9104 (0.26) | 0.31 |
| mlp_feature_real_random_s0 | 217 | 8.7 | 1839 | 1834 | s9104 (0.43) | 0.14 |
| cnn_feature_real+gan_random_s0 | 268 | 36.2 | 2127 | 2123 | gen_0811 (0.20) | 0.39 |
| mlp_feature_real+gan_random_s0 | 245 | 11.6 | 2127 | 2123 | goe570 (0.27) | 0.20 |
| cnn_feature_real+gan_airfoil_s0 | 86 | 11.6 | 323 | 0 | fx2 (0.26) | 0.22 |
| cnn_channel_real+gan_airfoil_s0 | 90 | 12.7 | 323 | 0 | gen_1937 (0.18) | 0.29 |
| mlp_feature_real+gan_airfoil_s0 | 113 | 4.4 | 323 | 0 | sc1095r8 (5.80) | 0.11 |
| mlp_channel_real+gan_airfoil_s0 | 193 | 7.7 | 323 | 0 | gen_1937 (0.46) | 0.10 |
| cnn_feature_real+gan_airfoil_s1 | 75 | 9.8 | 323 | 0 | goe571 (0.29) | 0.34 |
| cnn_channel_real+gan_airfoil_s1 | 90 | 11.3 | 323 | 0 | griffith30symsuction (0.47) | 0.40 |
| mlp_feature_real+gan_airfoil_s1 | 119 | 4.7 | 323 | 0 | griffith30symsuction (0.96) | 0.07 |
| mlp_channel_real+gan_airfoil_s1 | 138 | 5.5 | 323 | 0 | griffith30symsuction (1.03) | 0.09 |
| cnn_feature_real+gan_airfoil_s2 | 72 | 9.5 | 330 | 0 | goe531 (0.42) | 0.51 |
| cnn_channel_real+gan_airfoil_s2 | 93 | 12.1 | 330 | 0 | goe531 (0.44) | 0.35 |
| mlp_feature_real+gan_airfoil_s2 | 136 | 5.1 | 330 | 0 | l1003 (0.31) | 0.17 |
| mlp_channel_real+gan_airfoil_s2 | 176 | 7.1 | 330 | 0 | goe531 (0.39) | 0.07 |
| cnn_feature_real+gan_airfoil_s3 | 81 | 11.3 | 327 | 0 | sc1095r8 (0.47) | 0.65 |
| cnn_channel_real+gan_airfoil_s3 | 91 | 12.4 | 327 | 0 | griffith30symsuction (0.93) | 0.37 |
| mlp_feature_real+gan_airfoil_s3 | 104 | 4.7 | 327 | 0 | sc1095r8 (1.85) | 0.11 |
| mlp_channel_real+gan_airfoil_s3 | 110 | 5.0 | 327 | 0 | griffith30symsuction (0.31) | 0.19 |
| cnn_feature_real+gan_airfoil_s4 | 92 | 12.9 | 333 | 0 | s9104 (0.57) | 0.30 |
| cnn_channel_real+gan_airfoil_s4 | 75 | 10.5 | 333 | 0 | s9104 (0.63) | 0.22 |
| mlp_feature_real+gan_airfoil_s4 | 95 | 4.0 | 333 | 0 | s9104 (0.87) | 0.10 |
| mlp_channel_real+gan_airfoil_s4 | 133 | 5.7 | 333 | 0 | s9104 (0.63) | 0.12 |
| cnn_feature_real_airfoil_s0 | 79 | 9.3 | 284 | 0 | fx2 (0.23) | 0.31 |
| mlp_feature_real_airfoil_s0 | 134 | 5.2 | 284 | 0 | fx2 (0.20) | 0.09 |
| cnn_feature_real_airfoil_s1 | 75 | 9.2 | 287 | 0 | sc21006 (0.48) | 0.19 |
| mlp_feature_real_airfoil_s1 | 135 | 5.3 | 287 | 0 | sc21006 (0.30) | 0.08 |
| cnn_feature_real_airfoil_s2 | 114 | 13.1 | 275 | 0 | dbln526 (0.53) | 0.35 |
| mlp_feature_real_airfoil_s2 | 154 | 5.5 | 275 | 0 | dbln526 (0.45) | 0.14 |
| cnn_feature_real_airfoil_s3 | 86 | 10.0 | 287 | 0 | n5h20 (0.25) | 0.25 |
| mlp_feature_real_airfoil_s3 | 149 | 5.1 | 287 | 0 | griffith30symsuction (0.90) | 0.07 |
| cnn_feature_real_airfoil_s4 | 110 | 12.5 | 286 | 0 | th25816 (0.29) | 0.20 |
| mlp_feature_real_airfoil_s4 | 97 | 3.5 | 286 | 0 | nn1817 (0.22) | 0.12 |
| cnn_feature_real+gan_airfoil_noise0.001_s0 | 75 | 10.4 | 323 | 0 | gen_1937 (0.23) | 0.29 |
| mlp_feature_real+gan_airfoil_noise0.001_s0 | 185 | 8.4 | 323 | 0 | sc1095r8 (0.36) | 0.13 |
| cnn_feature_real+gan_airfoil_noise0.001_s1 | 104 | 14.6 | 323 | 0 | l1003 (0.35) | 0.36 |
| mlp_feature_real+gan_airfoil_noise0.001_s1 | 130 | 5.9 | 323 | 0 | griffith30symsuction (0.45) | 0.07 |
| cnn_feature_real+gan_airfoil_noise0.001_s2 | 93 | 12.7 | 330 | 0 | goe531 (0.38) | 0.18 |
| mlp_feature_real+gan_airfoil_noise0.001_s2 | 109 | 5.0 | 330 | 0 | goe531 (0.35) | 0.11 |
| cnn_feature_real+gan_airfoil_noise0.001_s3 | 85 | 12.1 | 327 | 0 | stcyr234 (0.21) | 0.23 |
| mlp_feature_real+gan_airfoil_noise0.001_s3 | 112 | 5.0 | 327 | 0 | griffith30symsuction (0.81) | 0.10 |
| cnn_feature_real+gan_airfoil_noise0.001_s4 | 63 | 9.1 | 333 | 0 | s9104 (0.56) | 0.32 |
| mlp_feature_real+gan_airfoil_noise0.001_s4 | 160 | 7.5 | 333 | 0 | s9104 (0.55) | 0.08 |
