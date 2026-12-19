# 데모 영상 만들기: 테스트 영상 위에 예측 결과를 표시
# 먼저 p1 -> p1_2 -> (p2, p3 학습) 까지 돌려서 keypoints_test, processed_test, best_mlp.pth 가 있어야 함
#
# 실행: python scripts/p6_demo_video.py                 (data/videos_test 전체)
#       python scripts/p6_demo_video.py <영상 경로> ...   (지정한 영상만)
#       --no-blur 를 붙이면 배경 흐리기 안 함 (기본: 러너만 선명하고 나머지는 흐리게 -> 뒤에 지나가는 다른 사람 얼굴 가림)
# 결과: data/output/demo/<클래스>_<이름>_demo.mp4  (영상이라 GitHub에는 안 올라감)
#
# 화면 구성
#   왼쪽 위  : 예측 클래스 + 확신도, 정답, 클래스별 확률 막대 (맞으면 초록, 틀리면 빨강)
#   오른쪽 아래: 모델에 들어가는 keypoint를 옆에서 본 모습 (다리 강조)
#   맨 아래  : 영상 전체에서 맞은 구간/틀린 구간 타임라인

import sys
import json
from pathlib import Path
from importlib import import_module

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
ActionMLP = import_module("p3_train_mlp").ActionMLP

LABEL_PATH = ROOT / "data" / "label.json"
OUT_DIR = ROOT / "data" / "output" / "demo"
VIDEO_EXT = (".mp4", ".mov", ".avi")

SEQ_LENGTH = 30
STRIDE = 15
TARGET_FPS = 30      # p1과 같은 값이어야 프레임 번호가 맞음
MAX_WIDTH = 1280     # 4K로 찍어도 데모는 이 폭으로 줄임

GREEN = (80, 200, 80)
RED = (60, 60, 230)
WHITE = (255, 255, 255)
GRAY = (150, 150, 150)

# 옆모습 그릴 때 쓸 뼈 연결 (BlazePose 번호)
BODY = [(11, 12), (11, 23), (12, 24), (23, 24), (11, 13), (13, 15), (12, 14), (14, 16)]
LEGS = [(23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
        (24, 26), (26, 28), (28, 30), (30, 32), (28, 32)]


# 최종 모델(checkpoints/final_model.pth, p3_2에서 저장)이 있으면 그걸 쓰고, 없으면 베이스라인 best_mlp.pth
# 최종 모델은 하체 관절 + 발 특징 + 회전 정렬 + 표준화를 거친 입력을 받아서 p3_2와 같은 변환을 해야 함
def load_model(n, device):
    final = ROOT / "checkpoints" / "final_model.pth"
    if final.exists():
        ck = torch.load(final, map_location=device, weights_only=False)   # 설정값(numpy)도 같이 저장해서 weights_only 끔
        model = ActionMLP(input_size=ck["input_size"], num_classes=n).to(device)
        model.load_state_dict(ck["state"])
        E = import_module("p3_2_experiments")
        prep = lambda X: ((E.make_input(X, ck["joints"], ck["feat"], ck["rot"]) - ck["mean"]) / ck["std"]).astype(np.float32)
        print(f"모델: {ck['exp']} seed {ck['seed']} (val F1 {ck['val_f1']:.3f})")
    else:
        model = ActionMLP(num_classes=n).to(device)
        model.load_state_dict(torch.load(ROOT / "checkpoints" / "best_mlp.pth", map_location=device, weights_only=True))
        prep = lambda X: X
        print("모델: baseline (best_mlp.pth)")
    model.eval()
    return model, prep


def frame_ids(npz_path):
    # processed npy의 i번째 줄이 p1에서 몇 번째 샘플 프레임인지
    # (검출 실패한 프레임은 빠져 있어서 줄 번호 != 프레임 번호)
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    return [int(f) for f, _ in df.groupby("frame")]


def predict_per_frame(model, prep, motion, device):
    # 30프레임 window마다 예측하고, 각 프레임은 자기를 포함하는 window들의 확률 평균
    starts = list(range(0, len(motion) - SEQ_LENGTH + 1, STRIDE))
    wins = np.asarray([motion[s:s + SEQ_LENGTH].reshape(SEQ_LENGTH, 99) for s in starts],
                      dtype=np.float32)
    with torch.no_grad():
        probs = torch.softmax(model(torch.from_numpy(prep(wins)).to(device)), dim=1).cpu().numpy()

    total = np.zeros((len(motion), probs.shape[1]))
    count = np.zeros(len(motion))
    for s, p in zip(starts, probs):
        total[s:s + SEQ_LENGTH] += p
        count[s:s + SEQ_LENGTH] += 1
    # 마지막 window 뒤에 남는 프레임은 마지막 window 결과 사용
    total[count == 0] = probs[-1]
    count[count == 0] = 1
    return total / count[:, None]


def draw_panel(img, probs, labels, gt):
    pred = int(probs.argmax())
    color = WHITE if gt is None else (GREEN if pred == gt else RED)

    h = 95 + 30 * len(labels)
    overlay = img.copy()
    cv2.rectangle(overlay, (15, 15), (430, 15 + h), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)

    cv2.putText(img, f"Pred: {labels[pred]}  {probs[pred] * 100:.0f}%", (30, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    if gt is not None:
        mark = "O" if pred == gt else "X  WRONG"
        cv2.putText(img, f"True: {labels[gt]}   {mark}", (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)

    for i, name in enumerate(labels):
        y = 120 + 30 * i
        cv2.putText(img, name, (30, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
        cv2.rectangle(img, (140, y), (400, y + 18), GRAY, 1)
        cv2.rectangle(img, (140, y), (140 + int(260 * probs[i]), y + 18),
                      color if i == pred else GRAY, -1)


def draw_skeleton(img, pose):
    # x(좌우)와 y(높이)만 써서 옆에서 본 모습. y는 p1_2에서 발바닥이 0이 되도록 맞춰둔 값
    H, W = img.shape[:2]
    bw, bh = 260, 300
    x0, y0 = W - bw - 15, H - bh - 40
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + bw, y0 + bh), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)

    scale = bh * 0.8 / 2.0          # 2m 높이가 박스의 80%
    ground = y0 + bh - 25
    cx = x0 + bw // 2
    pts = [(int(cx + p[0] * scale), int(ground - p[1] * scale)) for p in pose]

    cv2.line(img, (x0 + 10, ground), (x0 + bw - 10, ground), GRAY, 1)
    for a, b in BODY:
        cv2.line(img, pts[a], pts[b], GRAY, 2, cv2.LINE_AA)
    for a, b in LEGS:
        cv2.line(img, pts[a], pts[b], (0, 200, 255), 2, cv2.LINE_AA)
    for i in (29, 30, 31, 32):      # 뒤꿈치, 발끝
        cv2.circle(img, pts[i], 4, (0, 255, 255), -1)
    cv2.putText(img, "model input (side)", (x0 + 10, y0 + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)


def draw_timeline(img, correct, now):
    # 맨 아래 막대: 초록=맞은 구간, 빨강=틀린 구간, 흰 선=현재 위치
    H, W = img.shape[:2]
    n = len(correct)
    for i, ok in enumerate(correct):
        x1, x2 = int(W * i / n), int(W * (i + 1) / n) + 1
        cv2.rectangle(img, (x1, H - 14), (x2, H), GREEN if ok else RED, -1)
    x = int(W * now / max(n - 1, 1))
    cv2.line(img, (x, H - 22), (x, H), WHITE, 3)


# 러너만 선명하게, 나머지는 흐리게: MediaPipe 사람 영역(segmentation mask) 사용
# 박스로 하면 뒤에 지나가는 사람이 박스 안에 들어와서 mask로 바꿈 (p1은 3D 좌표만 저장해서 여기서 다시 검출)
def runner_mask(pose, frame):
    res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if res.segmentation_mask is None:
        return None
    m = (res.segmentation_mask > 0.3).astype(np.uint8)
    m = cv2.dilate(m, np.ones((25, 25), np.uint8))          # 가장자리 조금 넉넉하게
    return cv2.GaussianBlur(m.astype(np.float32), (21, 21), 0)[..., None]


def blur_outside(frame, mask):
    H, W = frame.shape[:2]
    small = cv2.resize(frame, (W // 12, H // 12))
    out = cv2.resize(cv2.GaussianBlur(small, (9, 9), 0), (W, H))
    if mask is None:
        return out
    return (frame * mask + out * (1 - mask)).astype(np.uint8)


def open_writer(path, fps, size):
    # pip opencv에는 H.264(avc1)가 없어서 mp4v 사용 (편집 프로그램에서 다시 내보내면 됨)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError("VideoWriter를 열 수 없음")
    return writer


def make_demo(video_path, model, prep, labels, device):
    cls, name = video_path.parent.name, video_path.stem
    split = {"videos_test": "keypoints_test", "videos_view": "keypoints_view"}.get(video_path.parent.parent.name, "keypoints")
    npz_path = ROOT / "data" / split / cls / f"{name}.npz"
    npy_path = ROOT / "data" / split.replace("keypoints", "processed") / cls / f"{name}.npy"
    if not npz_path.exists() or not npy_path.exists():
        print(f"  {video_path.name}: keypoint 없음 -> p1, p1_2 먼저 실행")
        return

    motion = np.load(npy_path).astype(np.float32)
    if len(motion) < SEQ_LENGTH:
        print(f"  {video_path.name}: 검출된 프레임이 30개 미만이라 건너뜀")
        return

    probs = predict_per_frame(model, prep, motion, device)
    row_of = {f: i for i, f in enumerate(frame_ids(npz_path))}
    gt = labels.index(cls) if cls in labels else None   # 폴더 이름이 정답

    preds = probs.argmax(axis=1)
    correct = np.ones(len(preds), bool) if gt is None else (preds == gt)

    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)   # p1과 같게 (아이폰 세로 영상)
    fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, round(fps / TARGET_FPS))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    r = min(1.0, MAX_WIDTH / W)
    size = (int(W * r) // 2 * 2, int(H * r) // 2 * 2)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{cls}_{name}_demo.mp4"
    writer = open_writer(out_path, fps, size)

    blur = "--no-blur" not in sys.argv
    pose = mp.solutions.pose.Pose(model_complexity=1, enable_segmentation=True) if blur else None
    f, row, box = 0, 0, None
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, size)
        if blur:
            if f % step == 0:
                m = runner_mask(pose, frame)
                box = m if m is not None else box   # 못 찾으면 직전 mask 유지
            frame = blur_outside(frame, box)
        sample = f // step
        if sample in row_of:
            row = row_of[sample]
            draw_panel(frame, probs[row], labels, gt)
            draw_skeleton(frame, motion[row])
        else:
            cv2.putText(frame, "no pose detected", (30, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, GRAY, 2, cv2.LINE_AA)
        draw_timeline(frame, correct, row)
        writer.write(frame)
        f += 1
    cap.release()
    writer.release()

    # 틀린 구간을 초 단위로 출력 (데모에 넣을 실패 장면 찾기용)
    ids = frame_ids(npz_path)
    wrong, start = [], None
    for i, ok in enumerate(list(correct) + [True]):
        if not ok and start is None:
            start = i
        if ok and start is not None:
            wrong.append((ids[start] / TARGET_FPS, ids[i - 1] / TARGET_FPS))
            start = None
    acc = correct.mean() * 100
    print(f"  {video_path.name}: 프레임 정확도 {acc:.1f}% -> {out_path.name}")
    for s, e in wrong:
        print(f"      틀린 구간 {s:.1f}s ~ {e:.1f}s")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(LABEL_PATH, encoding="utf-8") as fp:
        label_map = json.load(fp)
    labels = [k for k, _ in sorted(label_map.items(), key=lambda kv: kv[1])]

    model, prep = load_model(len(labels), device)

    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if args:
        videos = [Path(p).resolve() for p in args]
    else:
        videos = sorted(p for p in (ROOT / "data" / "videos_test").glob("*/*")
                        if p.suffix.lower() in VIDEO_EXT)
    if not videos:
        print("data/videos_test 에 영상이 없음")
        return

    for v in videos:
        make_demo(v, model, prep, labels, device)


if __name__ == "__main__":
    main()
