# 라벨 검증용: 60fps 원본에서 관절 좌표 뽑기 (원본 영상은 저장소에 안 올림, 좌표 npz만 사용)
import cv2, numpy as np, mediapipe as mp, sys, time, os
R = os.path.join(os.path.expanduser("~"), "OneDrive", "Desktop", "러닝_영상") + "/"   # 내 PC 경로가 레포에 안 남게 p0와 같은 방식
for src, out in [("03_테스트/test_rearfoot_9kmh.MOV", "f60_test.npz"), ("01_원본_60fps/9kmh_RMF_원본.MOV", "f60_9k.npz"), ("01_원본_60fps/14kmh_RMF_원본.MOV", "f60_14k.npz")]:
    cap = cv2.VideoCapture(R + src); cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    fps = cap.get(5); pose = mp.solutions.pose.Pose(model_complexity=2, smooth_landmarks=True)
    img, vis, t0 = [], [], time.time()
    while True:
        ok, f = cap.read()
        if not ok: break
        h, w = f.shape[:2]
        r = pose.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        if r.pose_landmarks:
            img.append([[l.x * w, l.y * h] for l in r.pose_landmarks.landmark]); vis.append([l.visibility for l in r.pose_landmarks.landmark])
        else:
            img.append(np.full((33, 2), np.nan)); vis.append(np.zeros(33))
    np.savez(out, img=np.array(img), vis=np.array(vis), fps=fps)
    print(out, len(img), "frames", f"{fps:.2f}fps", f"{time.time()-t0:.0f}s", flush=True)
