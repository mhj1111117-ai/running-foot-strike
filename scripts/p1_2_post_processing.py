# keypoint 후처리 (수업 p1_2 코드 + 과제 3에서 추가한 방법)
# data/keypoints/<클래스>/*.npz       -> data/processed/<클래스>/*.npy
# data/keypoints_test/<클래스>/*.npz  -> data/processed_test/<클래스>/*.npy
#
# 실행: python scripts/p1_2_post_processing.py [final | target | raw]
#   final  : smoothing + 뒤꿈치까지 포함한 바닥 기준 (기본, 과제 3 최종 방법)
#   target : 수업에서 준 높이 보정만
#   raw    : 후처리 없이 그대로 (비교 실험용)

import os, sys
from glob import glob
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS = [("keypoints", "processed"), ("keypoints_test", "processed_test"), ("keypoints_view", "processed_view")]   # view: 시점 실험용

# smoothing (30fps 기준 9프레임 = 0.3초, 과제 3 window 실험으로 정함)
SMOOTH_WINDOW = 9
SMOOTH_POLY = 2


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []
    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts_seq.append(group[["x","y","z"]].values.astype(np.float64))
    return np.array(pts_seq)   # (T,33,3)


def create_height_corrected_target(raw_seq):
    # 수업에서 준 방법: 발끝(31, 32) 중 낮은 쪽을 0으로, 음수는 clamp
    seq = raw_seq.copy()
    foot_y = np.minimum(seq[:, 31, 1], seq[:, 32, 1])
    seq[:, :, 1] -= foot_y[:, None]
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)
    return seq


# [과제 3 추가] 시간축 smoothing
def smooth_sequence(raw_seq, window=SMOOTH_WINDOW, poly=SMOOTH_POLY):
    return savgol_filter(raw_seq, window, poly, axis=0)


# [과제 3 추가] 바닥 기준에 뒤꿈치(29, 30)도 포함 -> clamp로 잘리는 관절 없음
def create_height_corrected_v2(raw_seq):
    seq = raw_seq.copy()
    foot_y = seq[:, [29, 30, 31, 32], 1].min(axis=1)
    seq[:, :, 1] -= foot_y[:, None]
    return seq


def process(raw_seq, mode):
    if mode == "raw":
        return raw_seq
    if mode == "target":
        return create_height_corrected_target(raw_seq)
    if len(raw_seq) < SMOOTH_WINDOW:
        return create_height_corrected_v2(raw_seq)
    return create_height_corrected_v2(smooth_sequence(raw_seq))


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "final"
    print("mode:", mode)
    for kp_dir, out_dir in SPLITS:
        paths = sorted(glob(os.path.join(ROOT, "data", kp_dir, "*", "*.npz")))
        for path in paths:
            cls = os.path.basename(os.path.dirname(path))
            name = os.path.splitext(os.path.basename(path))[0]
            seq = process(load_raw_keypoints(path), mode)
            save_dir = os.path.join(ROOT, "data", out_dir, cls)
            os.makedirs(save_dir, exist_ok=True)
            np.save(os.path.join(save_dir, f"{name}.npy"), seq.astype(np.float32))
        print(f"{kp_dir}: {len(paths)}개 -> data/{out_dir}/")


if __name__ == "__main__":
    main()
