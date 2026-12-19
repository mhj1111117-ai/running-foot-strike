# 영상 -> MediaPipe BlazePose 3D keypoint (수업 p1 코드 기반)
# data/videos/<클래스>/*.mp4       -> data/keypoints/<클래스>/*.npz       (학습/검증)
# data/videos_test/<클래스>/*.mp4  -> data/keypoints_test/<클래스>/*.npz  (테스트)

import os
import sys
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS = [("videos", "keypoints"), ("videos_test", "keypoints_test"), ("videos_view", "keypoints_view")]   # view: 뒤에서 찍은 시점 실험용
VIDEO_EXT = (".mp4", ".mov", ".avi")

# 러닝머신 영상은 60fps로 찍지만 SEQ_LENGTH(30프레임 = 1초)를 맞추려고 30fps로 줄여서 사용
TARGET_FPS = 30

mp_pose = mp.solutions.pose


# 영상 여러 개를 연속으로 돌리면 앞 영상 tracking이 남아서 영상마다 새로 만듦
def make_pose_model():
    return mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )


def extract_3d_keypoints(video_path, out_path):
    cap = cv2.VideoCapture(video_path)
    # 아이폰 MOV는 회전 정보만 있고 실제 프레임은 누워 있음 -> 자동 회전 켜기 (기본값이 꺼져 있음)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, round(fps / TARGET_FPS))   # 60fps면 2프레임마다 1장
    pose_model = make_pose_model()

    pose_rows = []
    frame_idx, used, missed = 0, 0, 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step == 0:
            res = pose_model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_world_landmarks:
                for i, lm in enumerate(res.pose_world_landmarks.landmark):
                    pose_rows.append({
                        "frame": used,
                        "landmark": i,
                        "x": lm.x,
                        "y": -lm.y,      # flip for unity-like coords
                        "z": lm.z,
                        "visibility": lm.visibility,
                    })
            else:
                missed += 1
            used += 1
        frame_idx += 1
    cap.release()

    df = pd.DataFrame(pose_rows)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(out_path, data=df.to_numpy())
    print(f"  {os.path.basename(video_path)}: {fps:.0f}fps -> {fps / step:.0f}fps, "
          f"{used} frames, 검출 실패 {missed}")


def main():
    for video_dir, kp_dir in SPLITS:
        base = os.path.join(ROOT, "data", video_dir)
        if not os.path.isdir(base):
            continue
        for cls in sorted(os.listdir(base)):
            cls_dir = os.path.join(base, cls)
            if not os.path.isdir(cls_dir):
                continue
            videos = sorted(f for f in os.listdir(cls_dir) if f.lower().endswith(VIDEO_EXT))
            if videos:
                print(f"[{video_dir}/{cls}] {len(videos)}개")
            for v in videos:
                name = os.path.splitext(v)[0]
                out_path = os.path.join(ROOT, "data", kp_dir, cls, f"{name}.npz")
                if os.path.exists(out_path) and "--redo" not in sys.argv:
                    continue   # 이미 뽑은 건 건너뜀 (다시 하려면 --redo)
                extract_3d_keypoints(os.path.join(cls_dir, v), out_path)


if __name__ == "__main__":
    main()
