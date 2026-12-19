# 평가 결과

- 평가 데이터: 테스트 영상 (data/processed_test)
- 구간(30프레임) 정확도: 45.4% (119/262)
- 영상 단위 정확도: 50% (3/6)

| 클래스 | precision | recall | F1 | 구간 수 |
|---|---:|---:|---:|---:|
| forefoot | 0.82 | 0.31 | 0.45 | 74 |
| midfoot | 1.00 | 0.04 | 0.08 | 96 |
| rearfoot | 0.40 | 1.00 | 0.57 | 92 |
| 평균 | 0.74 | 0.45 | 0.37 | 262 |

| 영상 | 정답 | 예측 | 확률 | 구간 수 |
|---|---|---|---:|---:|
| forefoot_g2.npy | forefoot | forefoot | 0.73 | 27 |
| forefoot_g2_9k.npy | forefoot | rearfoot ✗ | 0.92 | 47 |
| midfoot_g2.npy | midfoot | rearfoot ✗ | 0.85 | 47 |
| midfoot_g2_9k.npy | midfoot | rearfoot ✗ | 0.96 | 49 |
| rearfoot_g2.npy | rearfoot | rearfoot | 1.00 | 27 |
| rearfoot_g2_9k.npy | rearfoot | rearfoot | 1.00 | 65 |