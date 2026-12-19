| 실험 | val acc | val F1 | test acc | test macro F1 | recall forefoot | recall midfoot | recall rearfoot |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.470 ± 0.107 | 0.331 ± 0.070 | 0.288 ± 0.248 | 0.220 ± 0.171 | 0.544 ± 0.413 | 0.444 ± 0.403 | 0.223 ± 0.316 |
| exp1_f1select | 0.424 ± 0.093 | 0.371 ± 0.060 | 0.488 ± 0.269 | 0.382 ± 0.182 | 0.842 ± 0.155 | 0.204 ± 0.105 | 0.475 ± 0.337 |
| exp2_lower | 0.485 ± 0.012 | 0.520 ± 0.011 | 0.796 ± 0.011 | 0.599 ± 0.017 | 0.333 ± 0.099 | 0.648 ± 0.052 | 0.893 ± 0.028 |
| exp3_lower_norm | 0.586 ± 0.050 | 0.593 ± 0.014 | 0.822 ± 0.027 | 0.720 ± 0.022 | 0.860 ± 0.025 | 0.482 ± 0.069 | 0.867 ± 0.038 |
| exp4_foot_feat | 0.591 ± 0.000 | 0.633 ± 0.002 | 0.813 ± 0.009 | 0.693 ± 0.011 | 0.877 ± 0.025 | 0.352 ± 0.069 | 0.873 ± 0.021 |
| exp5_rotate | 0.591 ± 0.012 | 0.636 ± 0.013 | 0.791 ± 0.011 | 0.698 ± 0.024 | 0.895 ± 0.000 | 0.463 ± 0.094 | 0.825 ± 0.008 |

baseline 테스트 혼동행렬 (seed 3개 합, 행=정답, 열=예측)

| 정답 \ 예측 | forefoot | midfoot | rearfoot |
|---|---:|---:|---:|
| forefoot | 31 | 26 | 0 |
| midfoot | 30 | 24 | 0 |
| rearfoot | 52 | 223 | 79 |

exp1_f1select 테스트 혼동행렬 (seed 3개 합, 행=정답, 열=예측)

| 정답 \ 예측 | forefoot | midfoot | rearfoot |
|---|---:|---:|---:|
| forefoot | 48 | 9 | 0 |
| midfoot | 43 | 11 | 0 |
| rearfoot | 61 | 125 | 168 |

exp2_lower 테스트 혼동행렬 (seed 3개 합, 행=정답, 열=예측)

| 정답 \ 예측 | forefoot | midfoot | rearfoot |
|---|---:|---:|---:|
| forefoot | 19 | 38 | 0 |
| midfoot | 6 | 35 | 13 |
| rearfoot | 2 | 36 | 316 |

exp3_lower_norm 테스트 혼동행렬 (seed 3개 합, 행=정답, 열=예측)

| 정답 \ 예측 | forefoot | midfoot | rearfoot |
|---|---:|---:|---:|
| forefoot | 49 | 8 | 0 |
| midfoot | 6 | 26 | 22 |
| rearfoot | 0 | 47 | 307 |

exp4_foot_feat 테스트 혼동행렬 (seed 3개 합, 행=정답, 열=예측)

| 정답 \ 예측 | forefoot | midfoot | rearfoot |
|---|---:|---:|---:|
| forefoot | 50 | 7 | 0 |
| midfoot | 6 | 19 | 29 |
| rearfoot | 0 | 45 | 309 |

exp5_rotate 테스트 혼동행렬 (seed 3개 합, 행=정답, 열=예측)

| 정답 \ 예측 | forefoot | midfoot | rearfoot |
|---|---:|---:|---:|
| forefoot | 51 | 6 | 0 |
| midfoot | 8 | 25 | 21 |
| rearfoot | 0 | 62 | 292 |
