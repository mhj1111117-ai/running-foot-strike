# Running Foot Strike Recognition

러닝머신에서 달리는 영상을 MediaPipe BlazePose로 3D keypoint로 바꾸고,
착지 방식(리어풋 / 미드풋 / 포어풋)을 분류하는 프로젝트 (AI & ML 2026-2 기말 프로젝트, 20225155 문희준)

| 클래스 | 정의 |
|---|---|
| rearfoot | 뒤꿈치가 먼저 지면에 닿는 착지 |
| midfoot | 발바닥 전체가 거의 동시에 닿는 착지 |
| forefoot | 앞꿈치가 먼저 지면에 닿는 착지 |

## 환경

- Python 3.10
- `pip install -r requirements.txt`
- GPU torch: `pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124`

## 폴더 구조

```
scripts/
  p0_cut_segments.py           원본 촬영 영상을 클래스 구간별로 자르기 (학습용은 약 9초 조각)
  p1_create_raw_keypoints.py   영상 -> keypoint (.npz), 60fps 영상은 30fps로 줄여서 사용
  p1_2_post_processing.py      후처리 (smoothing + 뒤꿈치 포함 바닥 기준)
  p2_create_dataset.py         30프레임 구간으로 자르고 영상 단위로 train / val 분리
  p3_train_mlp.py              baseline MLP 학습
  p4_predict.py                영상 하나 예측 + viser 재생
  p5_evaluate.py               테스트 영상 평가 (정확도, 혼동행렬, precision / recall / F1)
  p6_demo_video.py             데모 영상 생성 (예측 라벨 + 확신도 + 정답/오답 타임라인, 러너 외 배경 흐림)
  p6_2_demo_reel.py            테스트 영상 장면을 골라 수업 보고서 템플릿 화면(16:9)에 예측·확률·정답/예측 띠를 그려 1~3분 한 편으로 만듦
  p6_3_template_slides.ps1     수업 보고서 템플릿(pptx) 제목만 바꿔 데모 배경 슬라이드 PNG로 내보냄 (PowerPoint 필요)
  p3_2_experiments.py          실험 비교 (관절 선택, 표준화, 발 특징, 헬스장/시점 바꾸기, seed 3개)
                               최종 모델(exp5)을 checkpoints/final_model.pth로 저장
analysis/                      라벨 검증 (논문 기준 착지 각도, Altman & Davis 2012)
  strike_detect60.py           60fps 원본 -> 관절 좌표 (f60_*.npz)
  fsa60.py                     착지 순간 검출 + 보정 착지 각도(FSA) + 논문 기준 판정
  fig6_label_check.py          내 라벨 vs 논문 기준 그림
  check_clip.py                촬영 직후 클립 하나 확인 (의도한 착지와 일치율)
  make_figures.py              보고서 그림 fig1~5, fig7 (results/figures/)
utils/viser_test.py            viser 시각화 (수업 코드)
data/
  label.json                   클래스 번호
  keypoints/<클래스>/           학습/검증용 keypoint (.npz)
  keypoints_test/<클래스>/      테스트용 keypoint (.npz, 학습에 쓰지 않은 헬스장 2 옆모습)
  keypoints_view/<클래스>/      시점 실험용 keypoint (.npz, 헬스장 2 뒤쪽 촬영)
checkpoints/best_mlp.pth       baseline MLP
checkpoints/final_model.pth    최종 모델 (exp5, 입력 변환 설정 포함). p5/p6은 이게 있으면 이걸 씀
results/                       혼동행렬, 학습 곡선, test_report(_view).md, experiments.md
```

원본 영상(`data/videos`, `data/videos_test`, `data/videos_view`)은 얼굴이 나와서 올리지 않았음.
keypoint 파일이 있으므로 2단계(p1_2)부터 그대로 재현 가능.

## 실행 순서

```
python scripts/p0_cut_segments.py            # (원본 영상이 있을 때만) 원본 -> data/videos, data/videos_test
python scripts/p1_create_raw_keypoints.py    # (영상이 있을 때만) data/videos -> data/keypoints
python scripts/p1_2_post_processing.py       # final(기본) / target / raw 중 선택
python scripts/p2_create_dataset.py
python scripts/p3_train_mlp.py               # baseline
python scripts/p3_2_experiments.py           # 실험 전체 + 최종 모델 저장
python scripts/p5_evaluate.py                # 테스트 (view를 붙이면 뒤쪽 촬영 영상)
python scripts/p4_predict.py data/processed_test/<클래스>/<파일>.npy   # 영상 하나 예측 + viser (localhost:8080)
python scripts/p6_demo_video.py   # 데모 영상 -> data/output/demo/ (영상이라 레포에는 없음)
powershell -ExecutionPolicy Bypass -File scripts/p6_3_template_slides.ps1 -Template <템플릿 pptx 경로>   # 데모 배경 슬라이드
python scripts/p6_2_demo_reel.py [ffmpeg 경로]   # 제출용 데모 한 편 -> data/output/demo/demo_final.mp4 (E-class 제출)
```

- 학습/테스트는 **영상 단위로 분리** (같은 영상의 구간이 양쪽에 들어가지 않음)
- 테스트 영상은 학습 영상과 **다른 날, 다른 헬스장**에서 촬영

## 데이터

| 구분 | 녹화 | 조건 | 용도 |
|---|---|---|---|
| 헬스장 1 (12/12) | 9 km/h, 14 km/h (R->M->F 이어서), 9 km/h 리어풋 | 옆모습, 카메라 무릎 높이 | 학습/검증 (약 9초 조각 31개) |
| 헬스장 2 (12/13) | 9 km/h 외 1개 (R->M->F) | 옆모습, 카메라 바닥 근처, 뒤에 다른 사람 | 테스트 (6구간) |
| 헬스장 2 (12/13) | 뒤 45도, 정면 뒤 11 km/h, 12 km/h | 뒤쪽 촬영 | 시점 실험 (9구간) |

- 녹화 기준 클래스당 영상 수: 리어풋 8, 미드풋 7, 포어풋 7 (러닝머신) + 야외 지나가는 장면 1 (데모용)
- 클래스가 바뀌는 경계 앞뒤 3초, 처음 걷는 구간과 끝 내려오는 구간은 버림

## 결과

헬스장 2 테스트 (seed 3개 평균 ± 표준편차, 모델 선택은 검증 macro F1로만)

| 실험 | 바꾼 것 | val F1 | test acc | test macro F1 |
|---|---|---:|---:|---:|
| baseline | 33관절 그대로, val acc로 선택 | 0.52 ± 0.02 | 0.45 ± 0.03 | 0.41 ± 0.01 |
| exp1 | 선택 기준 val F1 | 0.53 ± 0.02 | 0.46 ± 0.03 | 0.40 ± 0.01 |
| exp2 | 하체 10관절 | 0.61 ± 0.00 | 0.37 ± 0.00 | 0.20 ± 0.01 |
| exp3 | + 표준화 | 0.67 ± 0.01 | 0.48 ± 0.00 | 0.38 ± 0.01 |
| exp4 | + 발 특징 (발 각도, 뒤꿈치/발끝 높이) | 0.69 ± 0.00 | 0.50 ± 0.01 | 0.42 ± 0.01 |
| **exp5 (최종)** | + 골반 방향 회전 정렬 | **0.73 ± 0.01** | 0.46 ± 0.01 | 0.38 ± 0.01 |
| exp9 | exp4 + 발 각도 보정 | 0.67 ± 0.01 | 0.47 ± 0.00 | 0.37 ± 0.00 |
| exp10 | exp5 + 카메라 각도 증강 (앞뒤 ±10°, 좌우 ±20° 회전 복사 3배) | 0.73 ± 0.01 | 0.42 ± 0.01 | 0.32 ± 0.01 |
| exp11 | exp5 + 클래스 가중치 손실 | 0.72 ± 0.01 | 0.48 ± 0.00 | 0.41 ± 0.01 |
| exp12 | exp5 + 증강 + 가중치 | 0.72 ± 0.02 | 0.42 ± 0.00 | 0.30 ± 0.01 |
| exp6 / 6b | 헬스장 2 영상 하나를 학습에 섞기 | 0.69 / 0.72 | 0.50 / 0.32 | 0.38 / 0.26 |
| exp7 | 테스트를 뒤쪽 촬영으로 | 0.69 | 0.26 | 0.23 |
| exp8 | 뒤쪽 촬영 2개 학습, 1개 테스트 | 0.70 | 0.35 | 0.29 |

- 최종 모델(exp5 seed 1) 테스트: 구간 정확도 45.4%, macro F1 0.37, 영상 단위 3/6 (`results/test_report.md`)
- 리어풋은 거의 다 맞지만(recall 1.00) 미드풋은 거의 못 맞힘(0.04), 카메라가 낮은 영상의 포어풋은 리어풋으로 예측
- 원인: 녹화마다 카메라 높이·각도가 달라 3D 발 각도 전체가 밀림 + 학습용 미드풋 라벨이 논문 기준으로는 대부분 약한 리어풋 (analysis/)
- 같은 헬스장 안에서 나눈 이전 테스트(12/12)에서는 macro F1 0.72였음 -> 환경이 바뀌면 크게 떨어짐
- exp10~12(카메라 각도 증강, 클래스 가중치)는 검증 F1이 exp5보다 높지 않아 최종 모델은 exp5 유지
  - 증강은 오히려 테스트가 떨어짐: 몸 전체를 돌리면 발 각도와 몸통 각도가 같이 바뀌지만, 실제 녹화 차이는 발 쪽만 밀림 (몸통 기울기 중앙값은 녹화마다 11~16°로 비슷)
  - 클래스 가중치는 테스트가 조금 오름(0.38 -> 0.41)

## 촬영 조건

옆모습(좌·우), 카메라는 발목~무릎 높이, 거리 2~3 m, 삼각대 고정, 60fps, 전신이 나오게 촬영

## 제출물

- 보고서 PDF와 데모 영상(1~3분)은 E-class에 제출 (데모 영상은 얼굴이 나와서 레포에는 없음)
- 레포에는 키포인트, 코드, 학습된 모델, 결과 그림·표만 있음

## 다음에 해 볼 것

- 논문 착지 각도 기준으로 착지마다 라벨 다시 붙이기
- 여러 카메라 높이·방향, 여러 사람으로 촬영
- 1D-CNN, LSTM처럼 시간 순서를 보는 모델과 비교
