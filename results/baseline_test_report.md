# 평가 결과

- 평가 데이터: 테스트 영상 (data/processed_test)
- 구간(30프레임) 정확도: 67.7% (105/155)
- 영상 단위 정확도: 67% (2/3)

| 클래스 | precision | recall | F1 | 구간 수 |
|---|---:|---:|---:|---:|
| forefoot | 0.40 | 1.00 | 0.58 | 19 |
| midfoot | 0.12 | 0.17 | 0.14 | 18 |
| rearfoot | 1.00 | 0.70 | 0.83 | 118 |
| 평균 | 0.51 | 0.62 | 0.51 | 155 |

| 영상 | 정답 | 예측 | 확률 | 구간 수 |
|---|---|---|---:|---:|
| forefoot_9k_s4.npy | forefoot | forefoot | 0.66 | 19 |
| midfoot_9k_s6.npy | midfoot | forefoot ✗ | 0.62 | 18 |
| rearfoot_9k_test.npy | rearfoot | rearfoot | 0.61 | 118 |