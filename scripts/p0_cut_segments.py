# 원본 촬영 영상을 클래스 구간별로 잘라서 data/videos, data/videos_test, data/videos_view 에 넣기
# 한 번에 이어서 찍은 원본(R -> M -> F)을 클래스 구간으로 나눔
#   videos      (학습/검증): 구간을 다시 8~10초 조각으로 자름. 조각 하나를 영상 하나로 보고 p2에서 영상 단위로 나눔
#   videos_test (테스트)   : 새 헬스장 옆모습 영상. 구간 통째로 사용 (학습에 전혀 안 쓴 헬스장)
#   videos_view (시점 실험): 새 헬스장에서 뒤쪽에서 찍은 영상. 카메라 방향이 바뀌면 어떻게 되는지 보는 용도
#
# 실행: python scripts/p0_cut_segments.py
# 구간 시간: 촬영한 사람이 알려준 바꾼 시각 기준, 클래스가 바뀌는 경계는 앞뒤 3초씩 버림
#           처음(러닝머신 켜고 걷는 구간)과 끝(내려오는 구간)도 버림

import os
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 원본 영상 위치 (바탕화면/러닝_영상). 원본은 얼굴이 나와서 레포에는 안 올림
RAW_DIR = os.path.join(os.path.expanduser("~"), "OneDrive", "Desktop", "러닝_영상")
ORIG = os.path.join(RAW_DIR, "01_원본_60fps")

SEG_LEN = 9.0   # 학습용 조각 길이 목표(초). 구간 길이를 이 값에 가장 가깝게 똑같이 나눔

# (원본 파일, 이름 앞부분, 들어갈 폴더, [(클래스, 시작초, 끝초), ...])
SOURCES = [
    # ---- 헬스장 1 (12/12), 옆모습: 학습/검증 ----
    # 14 km/h (R 0.6~32.2 / M 32.2~77.3 / F 78.5~117.3)
    (os.path.join(ORIG, "14kmh_RMF_원본.MOV"), "14k", "videos", [
        ("rearfoot", 3, 29), ("midfoot", 35, 75), ("forefoot", 81, 116)]),
    # 9 km/h (37초쯤 R -> M, 100초쯤 M -> F)
    (os.path.join(ORIG, "9kmh_RMF_원본.MOV"), "9k", "videos", [
        ("rearfoot", 1, 34), ("midfoot", 40, 97), ("forefoot", 103, 143)]),
    # 9 km/h 리어풋만 따로 녹화 (예전 테스트 영상 -> 새 헬스장 테스트가 생겨서 학습으로 옮김)
    (os.path.join(RAW_DIR, "03_테스트", "test_rearfoot_9kmh.MOV"), "9kt", "videos", [
        ("rearfoot", 1, 58)]),

    # ---- 헬스장 2 (12/13), 옆모습(카메라 낮음, 뒤에 다른 사람 지나감): 테스트 ----
    # 9 km/h, 0~10초 걷기. 48초 M, 79초 F로 바꿈, 108초쯤 내려옴
    (os.path.join(ORIG, "사람 간섭 + 속도 9km.MOV"), "g2_9k", "videos_test", [
        ("rearfoot", 12, 45), ("midfoot", 51, 76), ("forefoot", 82, 106)]),
    # 25초 M, 55초 F로 바꿈
    (os.path.join(ORIG, "사람 간섭.MOV"), "g2", "videos_test", [
        ("rearfoot", 8, 22), ("midfoot", 28, 52), ("forefoot", 58, 72)]),

    # ---- 헬스장 2, 뒤쪽에서 촬영: 시점 실험 ----
    # 오른쪽 뒤 45도. 22초 M, 46초 F
    (os.path.join(ORIG, "간섭.MOV"), "back45", "videos_view", [
        ("rearfoot", 12, 19), ("midfoot", 25, 43), ("forefoot", 49, 66)]),
    # 정면 뒤 11 km/h. 32초 M, 54초 F
    (os.path.join(ORIG, "속도 11km.MOV"), "back11k", "videos_view", [
        ("rearfoot", 12, 29), ("midfoot", 35, 51), ("forefoot", 57, 77)]),
    # 정면 뒤 12 km/h. 39초 M, 74초 F
    (os.path.join(ORIG, "속도 12km.MOV"), "back12k", "videos_view", [
        ("rearfoot", 12, 36), ("midfoot", 42, 71), ("forefoot", 77, 91)]),
]


def cut(src, ranges, out_paths):
    # ranges: [(시작초, 끝초), ...] 순서대로 한 번만 읽으면서 잘라 씀
    cap = cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)   # 아이폰 세로 영상 회전 반영
    fps = cap.get(cv2.CAP_PROP_FPS)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    jobs = sorted(zip(ranges, out_paths))
    writer, k, i = None, 0, 0
    while i < len(jobs):
        ok, frame = cap.read()
        if not ok:
            break
        t = k / fps
        k += 1
        # 지금 프레임이 현재 구간을 지났으면 파일 닫고 다음 구간으로
        while i < len(jobs) and t >= jobs[i][0][1]:
            if writer is not None:
                writer.release()
                print(f"  {os.path.basename(jobs[i][1])}  {jobs[i][0][0]:.1f}~{jobs[i][0][1]:.1f}s")
            writer, i = None, i + 1
        if i < len(jobs) and t >= jobs[i][0][0]:
            if writer is None:
                path = jobs[i][1]
                os.makedirs(os.path.dirname(path), exist_ok=True)
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
            writer.write(frame)
    if writer is not None:
        writer.release()
        print(f"  {os.path.basename(jobs[i][1])}  {jobs[i][0][0]:.1f}~{k / fps:.1f}s")
    cap.release()


def main():
    for src, tag, split, classes in SOURCES:
        if not os.path.exists(src):
            print("원본 없음:", src)
            continue
        print(os.path.basename(src), "->", split)
        ranges, outs = [], []
        for cls, start, end in classes:
            # 학습용만 조각으로 자르고, 테스트/시점 실험은 구간 통째로
            n = max(1, round((end - start) / SEG_LEN)) if split == "videos" else 1
            step = (end - start) / n
            for j in range(n):
                name = f"{cls}_{tag}_s{j + 1}" if split == "videos" else f"{cls}_{tag}"
                ranges.append((start + j * step, start + (j + 1) * step))
                outs.append(os.path.join(ROOT, "data", split, cls, name + ".mp4"))
        cut(src, ranges, outs)


if __name__ == "__main__":
    main()
