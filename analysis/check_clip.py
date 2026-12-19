# 촬영 직후 확인용: 클립의 착지 각도(FSA)를 논문 기준으로 판정해서 내가 의도한 착지와 맞는지 봄
# 사용법: python analysis/check_clip.py <영상 경로> <의도한 클래스: rearfoot|midfoot|forefoot>
import sys, os, tempfile, cv2, numpy as np, mediapipe as mp
sys.path.insert(0, os.path.dirname(__file__))
from fsa60 import contacts, altman

video, want = sys.argv[1], sys.argv[2]
cap = cv2.VideoCapture(video); cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)   # 아이폰 세로 영상 회전
fps = cap.get(cv2.CAP_PROP_FPS)
pose = mp.solutions.pose.Pose(model_complexity=2, smooth_landmarks=True)
img = []
while True:
    ok, f = cap.read()
    if not ok: break
    h, w = f.shape[:2]
    r = pose.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    img.append([[l.x * w, l.y * h] for l in r.pose_landmarks.landmark] if r.pose_landmarks else np.full((33, 2), np.nan))
tmp = os.path.join(tempfile.gettempdir(), "check_clip.npz")
np.savez(tmp, img=np.array(img), fps=fps)

c = [x for x in contacts(tmp)[0] if abs(x[1]) <= 40]       # 40도 넘는 건 관절이 튄 것
F = np.array([x[1] for x in c]); A = [altman(v) for v in F]
match = A.count(want) / max(len(A), 1)
print(f"{os.path.basename(video)}: {fps:.0f}fps, 착지 {len(F)}회, 착지 각도 중앙값 {np.median(F):.1f}°")
print("  논문 기준 판정:", {k: A.count(k) for k in ["rearfoot", "midfoot", "forefoot"]})
print(f"  의도({want})와 일치: {match:.0%}", "-> OK" if match >= 0.7 else "-> 다시 찍기 권장 (70% 미만)")
print("  목표 각도: rearfoot 8° 초과 / midfoot -1.6~8° / forefoot -1.6° 미만")
