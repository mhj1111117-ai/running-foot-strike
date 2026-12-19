| 실험 | val acc | val F1 | test acc | test macro F1 | recall forefoot | recall midfoot | recall rearfoot |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.585 ± 0.020 | 0.524 ± 0.023 | 0.447 ± 0.025 | 0.406 ± 0.006 | 0.270 ± 0.055 | 0.201 ± 0.021 | 0.844 ± 0.092 |
| exp1_f1select | 0.582 ± 0.020 | 0.531 ± 0.022 | 0.458 ± 0.034 | 0.404 ± 0.005 | 0.221 ± 0.089 | 0.233 ± 0.047 | 0.884 ± 0.121 |
| exp2_lower | 0.653 ± 0.010 | 0.607 ± 0.004 | 0.366 ± 0.003 | 0.204 ± 0.006 | 0.000 ± 0.000 | 0.042 ± 0.009 | 1.000 ± 0.000 |
| exp3_lower_norm | 0.683 ± 0.008 | 0.671 ± 0.009 | 0.476 ± 0.002 | 0.380 ± 0.006 | 0.392 ± 0.011 | 0.038 ± 0.013 | 1.000 ± 0.000 |
| exp4_foot_feat | 0.708 ± 0.010 | 0.693 ± 0.003 | 0.504 ± 0.006 | 0.419 ± 0.010 | 0.464 ± 0.032 | 0.062 ± 0.015 | 0.996 ± 0.005 |
| exp5_rotate | 0.743 ± 0.014 | 0.732 ± 0.011 | 0.464 ± 0.007 | 0.384 ± 0.011 | 0.342 ± 0.023 | 0.045 ± 0.005 | 1.000 ± 0.000 |
| exp6_mix_gym | 0.697 ± 0.012 | 0.688 ± 0.010 | 0.495 ± 0.028 | 0.377 ± 0.047 | 0.142 ± 0.050 | 0.163 ± 0.044 | 1.000 ± 0.000 |
| exp6b_mix_gym | 0.738 ± 0.007 | 0.720 ± 0.005 | 0.320 ± 0.009 | 0.258 ± 0.018 | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.198 ± 0.035 |
| exp7_view | 0.708 ± 0.010 | 0.693 ± 0.003 | 0.263 ± 0.005 | 0.226 ± 0.005 | 0.603 ± 0.039 | 0.082 ± 0.020 | 0.140 ± 0.000 |
| exp8_mix_view | 0.724 ± 0.017 | 0.703 ± 0.012 | 0.346 ± 0.026 | 0.287 ± 0.024 | 0.988 ± 0.017 | 0.310 ± 0.068 | 0.021 ± 0.000 |
| exp9_foot_calib | 0.675 ± 0.008 | 0.670 ± 0.006 | 0.467 ± 0.002 | 0.365 ± 0.001 | 0.383 ± 0.006 | 0.021 ± 0.000 | 1.000 ± 0.000 |
| exp10_cam_aug | 0.740 ± 0.010 | 0.730 ± 0.008 | 0.424 ± 0.008 | 0.320 ± 0.014 | 0.234 ± 0.023 | 0.017 ± 0.005 | 1.000 ± 0.000 |
| exp11_class_weight | 0.732 ± 0.008 | 0.720 ± 0.012 | 0.481 ± 0.003 | 0.407 ± 0.006 | 0.387 ± 0.006 | 0.056 ± 0.005 | 1.000 ± 0.000 |
| exp12_aug_weight | 0.740 ± 0.015 | 0.720 ± 0.015 | 0.415 ± 0.004 | 0.304 ± 0.006 | 0.216 ± 0.011 | 0.007 ± 0.005 | 1.000 ± 0.000 |

테스트 영상별 정확도 (seed 3개 평균)

| 실험 | 영상 | window 수 | 정확도 |
|---|---|---:|---:|
| baseline | forefoot_g2 | 27 | 0.605 |
| baseline | forefoot_g2_9k | 47 | 0.078 |
| baseline | midfoot_g2 | 47 | 0.397 |
| baseline | midfoot_g2_9k | 49 | 0.014 |
| baseline | rearfoot_g2 | 27 | 0.531 |
| baseline | rearfoot_g2_9k | 65 | 0.974 |
| exp1_f1select | forefoot_g2 | 27 | 0.494 |
| exp1_f1select | forefoot_g2_9k | 47 | 0.064 |
| exp1_f1select | midfoot_g2 | 47 | 0.461 |
| exp1_f1select | midfoot_g2_9k | 49 | 0.014 |
| exp1_f1select | rearfoot_g2 | 27 | 0.654 |
| exp1_f1select | rearfoot_g2_9k | 65 | 0.979 |
| exp2_lower | forefoot_g2 | 27 | 0.000 |
| exp2_lower | forefoot_g2_9k | 47 | 0.000 |
| exp2_lower | midfoot_g2 | 47 | 0.085 |
| exp2_lower | midfoot_g2_9k | 49 | 0.000 |
| exp2_lower | rearfoot_g2 | 27 | 1.000 |
| exp2_lower | rearfoot_g2_9k | 65 | 1.000 |
| exp3_lower_norm | forefoot_g2 | 27 | 0.852 |
| exp3_lower_norm | forefoot_g2_9k | 47 | 0.128 |
| exp3_lower_norm | midfoot_g2 | 47 | 0.043 |
| exp3_lower_norm | midfoot_g2_9k | 49 | 0.034 |
| exp3_lower_norm | rearfoot_g2 | 27 | 1.000 |
| exp3_lower_norm | rearfoot_g2_9k | 65 | 1.000 |
| exp4_foot_feat | forefoot_g2 | 27 | 0.938 |
| exp4_foot_feat | forefoot_g2_9k | 47 | 0.191 |
| exp4_foot_feat | midfoot_g2 | 47 | 0.050 |
| exp4_foot_feat | midfoot_g2_9k | 49 | 0.075 |
| exp4_foot_feat | rearfoot_g2 | 27 | 1.000 |
| exp4_foot_feat | rearfoot_g2_9k | 65 | 0.995 |
| exp5_rotate | forefoot_g2 | 27 | 0.802 |
| exp5_rotate | forefoot_g2_9k | 47 | 0.078 |
| exp5_rotate | midfoot_g2 | 47 | 0.043 |
| exp5_rotate | midfoot_g2_9k | 49 | 0.048 |
| exp5_rotate | rearfoot_g2 | 27 | 1.000 |
| exp5_rotate | rearfoot_g2_9k | 65 | 1.000 |
| exp6_mix_gym | forefoot_g2_9k | 47 | 0.142 |
| exp6_mix_gym | midfoot_g2_9k | 49 | 0.163 |
| exp6_mix_gym | rearfoot_g2_9k | 65 | 1.000 |
| exp6b_mix_gym | forefoot_g2 | 27 | 1.000 |
| exp6b_mix_gym | midfoot_g2 | 47 | 0.000 |
| exp6b_mix_gym | rearfoot_g2 | 27 | 0.198 |
| exp7_view | forefoot_back11k | 39 | 0.923 |
| exp7_view | forefoot_back12k | 27 | 0.877 |
| exp7_view | forefoot_back45 | 33 | 0.000 |
| exp7_view | midfoot_back11k | 30 | 0.200 |
| exp7_view | midfoot_back12k | 57 | 0.029 |
| exp7_view | midfoot_back45 | 35 | 0.067 |
| exp7_view | rearfoot_back11k | 33 | 0.000 |
| exp7_view | rearfoot_back12k | 47 | 0.000 |
| exp7_view | rearfoot_back45 | 13 | 1.000 |
| exp8_mix_view | forefoot_back12k | 27 | 0.988 |
| exp8_mix_view | midfoot_back12k | 57 | 0.310 |
| exp8_mix_view | rearfoot_back12k | 47 | 0.021 |
| exp9_foot_calib | forefoot_g2 | 27 | 0.889 |
| exp9_foot_calib | forefoot_g2_9k | 47 | 0.092 |
| exp9_foot_calib | midfoot_g2 | 47 | 0.021 |
| exp9_foot_calib | midfoot_g2_9k | 49 | 0.020 |
| exp9_foot_calib | rearfoot_g2 | 27 | 1.000 |
| exp9_foot_calib | rearfoot_g2_9k | 65 | 1.000 |
| exp10_cam_aug | forefoot_g2 | 27 | 0.531 |
| exp10_cam_aug | forefoot_g2_9k | 47 | 0.064 |
| exp10_cam_aug | midfoot_g2 | 47 | 0.000 |
| exp10_cam_aug | midfoot_g2_9k | 49 | 0.034 |
| exp10_cam_aug | rearfoot_g2 | 27 | 1.000 |
| exp10_cam_aug | rearfoot_g2_9k | 65 | 1.000 |
| exp11_class_weight | forefoot_g2 | 27 | 0.889 |
| exp11_class_weight | forefoot_g2_9k | 47 | 0.099 |
| exp11_class_weight | midfoot_g2 | 47 | 0.057 |
| exp11_class_weight | midfoot_g2_9k | 49 | 0.054 |
| exp11_class_weight | rearfoot_g2 | 27 | 1.000 |
| exp11_class_weight | rearfoot_g2_9k | 65 | 1.000 |
| exp12_aug_weight | forefoot_g2 | 27 | 0.519 |
| exp12_aug_weight | forefoot_g2_9k | 47 | 0.043 |
| exp12_aug_weight | midfoot_g2 | 47 | 0.000 |
| exp12_aug_weight | midfoot_g2_9k | 49 | 0.014 |
| exp12_aug_weight | rearfoot_g2 | 27 | 1.000 |
| exp12_aug_weight | rearfoot_g2_9k | 65 | 1.000 |

baseline 테스트 혼동행렬 (seed 3개 합, 행=정답, 열=예측)

| 정답 \ 예측 | forefoot | midfoot | rearfoot |
|---|---:|---:|---:|
| forefoot | 60 | 113 | 49 |
| midfoot | 75 | 58 | 155 |
| rearfoot | 0 | 43 | 233 |

exp1_f1select 테스트 혼동행렬 (seed 3개 합, 행=정답, 열=예측)

| 정답 \ 예측 | forefoot | midfoot | rearfoot |
|---|---:|---:|---:|
| forefoot | 49 | 107 | 66 |
| midfoot | 60 | 67 | 161 |
| rearfoot | 0 | 32 | 244 |

exp2_lower 테스트 혼동행렬 (seed 3개 합, 행=정답, 열=예측)

| 정답 \ 예측 | forefoot | midfoot | rearfoot |
|---|---:|---:|---:|
| forefoot | 0 | 24 | 198 |
| midfoot | 0 | 12 | 276 |
| rearfoot | 0 | 0 | 276 |

exp3_lower_norm 테스트 혼동행렬 (seed 3개 합, 행=정답, 열=예측)

| 정답 \ 예측 | forefoot | midfoot | rearfoot |
|---|---:|---:|---:|
| forefoot | 87 | 0 | 135 |
| midfoot | 96 | 11 | 181 |
| rearfoot | 0 | 0 | 276 |

exp4_foot_feat 테스트 혼동행렬 (seed 3개 합, 행=정답, 열=예측)

| 정답 \ 예측 | forefoot | midfoot | rearfoot |
|---|---:|---:|---:|
| forefoot | 103 | 12 | 107 |
| midfoot | 109 | 18 | 161 |
| rearfoot | 0 | 1 | 275 |

exp5_rotate 테스트 혼동행렬 (seed 3개 합, 행=정답, 열=예측)

| 정답 \ 예측 | forefoot | midfoot | rearfoot |
|---|---:|---:|---:|
| forefoot | 76 | 3 | 143 |
| midfoot | 13 | 13 | 262 |
| rearfoot | 0 | 0 | 276 |

exp6_mix_gym 테스트 혼동행렬 (seed 3개 합, 행=정답, 열=예측)

| 정답 \ 예측 | forefoot | midfoot | rearfoot |
|---|---:|---:|---:|
| forefoot | 20 | 53 | 68 |
| midfoot | 0 | 24 | 123 |
| rearfoot | 0 | 0 | 195 |

exp6b_mix_gym 테스트 혼동행렬 (seed 3개 합, 행=정답, 열=예측)

| 정답 \ 예측 | forefoot | midfoot | rearfoot |
|---|---:|---:|---:|
| forefoot | 81 | 0 | 0 |
| midfoot | 141 | 0 | 0 |
| rearfoot | 61 | 4 | 16 |

exp7_view 테스트 혼동행렬 (seed 3개 합, 행=정답, 열=예측)

| 정답 \ 예측 | forefoot | midfoot | rearfoot |
|---|---:|---:|---:|
| forefoot | 179 | 69 | 49 |
| midfoot | 238 | 30 | 98 |
| rearfoot | 196 | 44 | 39 |

exp8_mix_view 테스트 혼동행렬 (seed 3개 합, 행=정답, 열=예측)

| 정답 \ 예측 | forefoot | midfoot | rearfoot |
|---|---:|---:|---:|
| forefoot | 80 | 1 | 0 |
| midfoot | 118 | 53 | 0 |
| rearfoot | 94 | 44 | 3 |

exp9_foot_calib 테스트 혼동행렬 (seed 3개 합, 행=정답, 열=예측)

| 정답 \ 예측 | forefoot | midfoot | rearfoot |
|---|---:|---:|---:|
| forefoot | 85 | 0 | 137 |
| midfoot | 91 | 6 | 191 |
| rearfoot | 0 | 0 | 276 |

exp10_cam_aug 테스트 혼동행렬 (seed 3개 합, 행=정답, 열=예측)

| 정답 \ 예측 | forefoot | midfoot | rearfoot |
|---|---:|---:|---:|
| forefoot | 52 | 1 | 169 |
| midfoot | 3 | 5 | 280 |
| rearfoot | 0 | 0 | 276 |

exp11_class_weight 테스트 혼동행렬 (seed 3개 합, 행=정답, 열=예측)

| 정답 \ 예측 | forefoot | midfoot | rearfoot |
|---|---:|---:|---:|
| forefoot | 86 | 3 | 133 |
| midfoot | 18 | 16 | 254 |
| rearfoot | 0 | 0 | 276 |

exp12_aug_weight 테스트 혼동행렬 (seed 3개 합, 행=정답, 열=예측)

| 정답 \ 예측 | forefoot | midfoot | rearfoot |
|---|---:|---:|---:|
| forefoot | 48 | 0 | 174 |
| midfoot | 2 | 2 | 284 |
| rearfoot | 0 | 0 | 276 |
