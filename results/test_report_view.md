# 평가 결과

- 평가 데이터: 뒤쪽 촬영 영상 (data/processed_view)
- 구간(30프레임) 정확도: 31.8% (100/314)
- 영상 단위 정확도: 33% (3/9)

| 클래스 | precision | recall | F1 | 구간 수 |
|---|---:|---:|---:|---:|
| forefoot | 0.00 | 0.00 | 0.00 | 99 |
| midfoot | 1.00 | 0.06 | 0.11 | 122 |
| rearfoot | 0.30 | 1.00 | 0.46 | 93 |
| 평균 | 0.43 | 0.35 | 0.19 | 314 |

| 영상 | 정답 | 예측 | 확률 | 구간 수 |
|---|---|---|---:|---:|
| forefoot_back11k.npy | forefoot | rearfoot ✗ | 1.00 | 39 |
| forefoot_back12k.npy | forefoot | rearfoot ✗ | 1.00 | 27 |
| forefoot_back45.npy | forefoot | rearfoot ✗ | 1.00 | 33 |
| midfoot_back11k.npy | midfoot | rearfoot ✗ | 0.97 | 30 |
| midfoot_back12k.npy | midfoot | rearfoot ✗ | 0.87 | 57 |
| midfoot_back45.npy | midfoot | rearfoot ✗ | 1.00 | 35 |
| rearfoot_back11k.npy | rearfoot | rearfoot | 1.00 | 33 |
| rearfoot_back12k.npy | rearfoot | rearfoot | 1.00 | 47 |
| rearfoot_back45.npy | rearfoot | rearfoot | 1.00 | 13 |