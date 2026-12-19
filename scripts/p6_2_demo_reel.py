# 제출용 데모 영상(1~3분) 만들기: 테스트 구간 영상에 예측 결과를 그려서 한 편으로 이어 붙임
# 조건: 학습에 안 쓴 영상, 예측 라벨 표시, 처음에 클래스 이름, 틀리는 장면 1개 이상
#
# 디자인: 수업 보고서 템플릿(Final_Project_Report_Template.pptx)을 그대로 씀
#   p6_3_template_slides.ps1이 템플릿 슬라이드를 PNG로 내보내고, 여기서 그 위에 영상과 패널을 얹음 (16:9, 1920x1080)
#   템플릿 색: CAU 파랑 #006CB8, 민트 #60D1C7, 흰 배경, 왼쪽 위 파란 사각형 + 제목
# 장면 화면 (참고: 보행 분석 영상의 슬로모션 + 관절 표시, 행동 분할 논문의 정답/예측 띠)
#   왼쪽 : 원본 영상 (슬로모션 때 뒤꿈치·발끝 표시)
#   오른쪽: 장면 설명, 모델 예측 + 클래스별 확률, 모델 입력(3D 관절), 정답/예측 띠
#
# 실행: 먼저 scripts/p6_3_template_slides.ps1 (PowerShell), 그다음 python scripts/p6_2_demo_reel.py [ffmpeg 경로]
# 결과: data/output/demo/demo_final.mp4  (얼굴이 나와서 레포에는 안 올리고 E-class에만 제출)
# 다른 사람이 나오는 영상이라 러너만 선명하게 두고 나머지는 흐리게 처리 (p6와 같은 방법)

import json
import subprocess
import sys
from pathlib import Path
from importlib import import_module

import cv2
import mediapipe as mp
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
P6 = import_module("p6_demo_video")

DEMO = ROOT / "data" / "output" / "demo"
SLIDES = DEMO / "slides"
OUT = DEMO / "demo_final.mp4"
W, H, FPS = 1920, 1080, 30
FONT = "C:/Windows/Fonts/malgun.ttf"
FONT_B = "C:/Windows/Fonts/malgunbd.ttf"

KO = {"forefoot": "포어풋", "midfoot": "미드풋", "rearfoot": "리어풋"}
EN = {"forefoot": "Forefoot", "midfoot": "Midfoot", "rearfoot": "Rearfoot"}
COL = {"forefoot": (37, 125, 224), "midfoot": (244, 114, 48), "rearfoot": (0, 184, 148)}   # 결과 그림과 같은 색
BLUE, MINT = (0, 108, 184), (96, 209, 199)       # 템플릿 색
INK, SUB, LINE = (38, 38, 38), (127, 127, 127), (217, 222, 228)
NG = (229, 72, 77)

# 장면: (영상, 시작초, 길이초, 자막 1줄, 자막 2줄, 슬로모션 시작초 또는 None, 배경 슬라이드)
# 가이드: 데모에는 모델 설명을 넣지 않음 -> 자막은 클래스와 촬영 조건만 쓰고, 왜 틀렸는지는 보고서에만 씀
SCENES = [
    ("videos_test/rearfoot/rearfoot_g2.mp4", 1, 9, "리어풋 · 헬스장 2", "옆에서 찍은 영상", 3.0, "02_scene1"),
    ("videos_test/forefoot/forefoot_g2.mp4", 3, 9, "포어풋 · 헬스장 2", "옆에서 찍은 영상", None, "03_scene2"),
    ("videos_test/midfoot/midfoot_g2.mp4", 3, 9, "미드풋 · 헬스장 2", "옆에서 찍은 영상", 6.0, "04_scene3"),
    ("videos_test/forefoot/forefoot_g2_9k.mp4", 2, 9, "포어풋 · 헬스장 2", "옆에서 찍은 영상 · 9km/h", None, "05_scene4"),
    ("videos_view/forefoot/forefoot_back11k.mp4", 4, 7, "포어풋 · 헬스장 2", "뒤에서 찍은 영상 · 11km/h", None, "06_scene5"),
]

# 화면 배치: 좌우 여백을 템플릿과 같게 70px씩 (왼쪽 파란 사각형 x=70, 오른쪽 쪽 번호 끝 x=1850)
# 처음엔 영상을 제목 글자(x=270)에 맞췄더니 오른쪽으로 쏠려 보여서 양쪽 여백을 똑같이 맞춤
VX, VY, VW, VH = 70, 230, 600, 800      # 영상 칸
PX, PR = 750, 1850                      # 오른쪽 패널 왼쪽·오른쪽 끝
CB = 1330                               # 패널 두 번째 열 시작


def font(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, size)


def slide(name):
    return Image.open(SLIDES / f"{name}.png").convert("RGB").resize((W, H))


def rows_slide(name, rows, top=300):
    # 템플릿 목차 슬라이드처럼: 작은 사각형 + 굵은 제목 + 회색 설명
    img = slide(name)
    d = ImageDraw.Draw(img)
    for i, (mark, title, sub) in enumerate(rows):
        y = top + i * 150
        d.rectangle((270, y + 8, 300, y + 38), fill=mark)
        d.text((330, y), title, font=font(44, True), fill=INK)
        d.text((330, y + 64), sub, font=font(32), fill=SUB)
    return img


def title_slide():
    img = slide("00_title")
    d = ImageDraw.Draw(img)
    d.text((116, 650), "관절 좌표만으로 리어풋 · 미드풋 · 포어풋 구분하기", font=font(36), fill=(255, 255, 255))
    d.text((116, 715), "AI & ML 2026-2 · 20225155 문희준", font=font(28), fill=MINT)
    return img


def put_video(img, frame):
    # 영상 칸에 비율 유지해서 넣고 남는 곳은 연한 회색
    d = ImageDraw.Draw(img)
    d.rectangle((VX, VY, VX + VW, VY + VH), fill=(238, 242, 246))
    h, w = frame.shape[:2]
    s = min(VW / w, VH / h)
    nw, nh = int(w * s), int(h * s)
    ox, oy = VX + (VW - nw) // 2, VY + (VH - nh) // 2
    f = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    img.paste(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), (ox, oy))
    return ox, oy, s


def panel(img, probs, labels, gt, ribbon, now, cap1, cap2, slow, feet, pose3d, scene_acc):
    d = ImageDraw.Draw(img)
    pred = int(probs.argmax())
    p, g = labels[pred], labels[gt]
    ok = pred == gt

    # 장면 설명
    d.text((PX, 226), cap1, font=font(40, True), fill=INK)
    d.text((PX, 284), cap2, font=font(30), fill=SUB)
    d.line((PX, 350, PR, 350), fill=LINE, width=2)

    # 모델 예측
    d.text((PX, 376), "모델 예측", font=font(26, True), fill=BLUE)
    d.text((PX, 412), KO[p], font=font(84, True), fill=COL[p])
    xw = PX + d.textlength(KO[p], font=font(84, True)) + 22
    d.text((xw, 450), f"{probs[pred] * 100:.0f}%", font=font(44, True), fill=INK)
    if ok:
        d.rounded_rectangle((PX, 538, PX + 104, 584), 23, outline=BLUE, width=3)
        d.text((PX + 52, 561), "맞음", font=font(26, True), fill=BLUE, anchor="mm")
    else:
        d.rounded_rectangle((PX, 538, PX + 104, 584), 23, fill=NG)
        d.text((PX + 52, 561), "틀림", font=font(26, True), fill=(255, 255, 255), anchor="mm")
    d.text((PX + 124, 543), f"정답  {KO[g]}", font=font(30), fill=SUB)

    # 클래스별 확률
    bx = CB
    d.text((bx, 376), "클래스별 확률", font=font(26, True), fill=BLUE)
    for i, c in enumerate(labels):
        y = 432 + i * 52
        d.text((bx, y - 6), KO[c], font=font(28), fill=INK)
        d.rectangle((bx + 100, y + 4, bx + 400, y + 22), fill=(236, 239, 243))
        d.rectangle((bx + 100, y + 4, bx + 100 + max(int(300 * probs[i]), 3), y + 22), fill=COL[c])
        d.text((bx + 416, y - 6), f"{probs[i] * 100:.0f}%", font=font(28), fill=INK)
    d.line((PX, 620, PR, 620), fill=LINE, width=2)

    # 모델 입력 (옆에서 본 3D 관절)
    d.text((PX, 646), "모델 입력 (3D 관절)", font=font(26, True), fill=BLUE)
    x0, y0, bw, bh = PX, 690, CB - 80 - PX, 340
    d.rectangle((x0, y0, x0 + bw, y0 + bh), outline=LINE, width=2)
    if pose3d is not None:
        sc, gy, cx = bh * 0.95 / 2.0, y0 + bh - 26, x0 + bw // 2
        pt = lambda i: (cx + pose3d[i][0] * sc, gy - pose3d[i][1] * sc)
        d.line((x0 + 16, gy, x0 + bw - 16, gy), fill=LINE, width=2)
        for a, b in P6.BODY:
            d.line(pt(a) + pt(b), fill=(176, 183, 192), width=4)
        for a, b in P6.LEGS:
            d.line(pt(a) + pt(b), fill=BLUE, width=4)

    # 정답 / 예측 띠 (행동 분할 논문 방식). 클래스 색으로 칠하고 검은 선이 현재 위치
    rx, rr = CB, PR
    d.text((rx, 646), "장면 전체 흐름", font=font(26, True), fill=BLUE)
    gt_row, pr_row = ribbon
    n = len(pr_row)
    for k, (lab, row) in enumerate([("정답", gt_row), ("예측", pr_row)]):
        y = 700 + k * 64
        d.text((rx, y + 2), lab, font=font(28), fill=INK)
        x0b, x1b = rx + 80, rr
        for i in range(n):
            xa, xb = x0b + (x1b - x0b) * i / n, x0b + (x1b - x0b) * (i + 1) / n + 1
            d.rectangle((xa, y, xb, y + 40), fill=COL[labels[row[i]]])
    xn = rx + 80 + (rr - rx - 80) * now / max(n - 1, 1)
    d.rectangle((xn - 2, 690, xn + 2, 814), fill=INK)
    # 범례 (색만으로 구분하지 않게 이름도 같이)
    lx = rx + 80
    for c in labels:
        d.rectangle((lx, 846, lx + 22, 868), fill=COL[c])
        d.text((lx + 32, 838), KO[c], font=font(26), fill=INK)
        lx += 150
    d.text((rx, 920), "이 장면에서 맞힌 비율", font=font(28), fill=SUB)
    d.text((rx, 960), f"{scene_acc:.0f}%", font=font(56, True), fill=BLUE if scene_acc >= 50 else NG)

    if slow:
        d.rectangle((VX, VY, VX + 220, VY + 54), fill=BLUE)
        d.text((VX + 110, VY + 27), "1/4 속도 다시 보기", font=font(24, True), fill=(255, 255, 255), anchor="mm")
    # 슬로모션 때 뒤꿈치(파랑)·발끝(노랑)과 발 선
    if feet is not None:
        (hx, hy), (tx, ty) = feet
        d.line((hx, hy, tx, ty), fill=(255, 214, 10), width=4)
        d.ellipse((hx - 9, hy - 9, hx + 9, hy + 9), fill=(70, 160, 255), outline=(255, 255, 255), width=2)
        d.ellipse((tx - 9, ty - 9, tx + 9, ty + 9), fill=(255, 214, 10), outline=(255, 255, 255), width=2)
        d.text((hx - 26, hy + 16), "뒤꿈치", font=font(20, True), fill=(255, 255, 255), stroke_width=2, stroke_fill=INK)
        d.text((tx - 16, ty + 16), "발끝", font=font(20, True), fill=(255, 255, 255), stroke_width=2, stroke_fill=INK)
    return img


def video_tag(img, box, probs, labels, gt):
    # 과제 조건 "예측 라벨이 영상 위에 보이게" -> 영상 왼쪽 아래에도 예측 라벨을 작게 얹음
    d = ImageDraw.Draw(img)
    ox, oy, nw, nh = box
    pred = int(probs.argmax())
    p, ok = labels[pred], pred == gt
    x0, y1 = ox + 16, oy + nh - 16
    txt = f"{KO[p]} {probs[pred] * 100:.0f}%"
    x1, y0 = x0 + 88 + int(d.textlength(txt, font=font(30, True))) + 112, y1 - 64   # 글자 길이에 맞춰 너비 정함
    d.rectangle((x0, y0, x1, y1), fill=(255, 255, 255))
    d.rectangle((x0, y0, x0 + 10, y1), fill=COL[p])
    d.text((x0 + 26, y0 + 32), "예측", font=font(24, True), fill=SUB, anchor="lm")
    d.text((x0 + 88, y0 + 32), txt, font=font(30, True), fill=INK, anchor="lm")
    if ok:
        d.rounded_rectangle((x1 - 86, y0 + 14, x1 - 14, y1 - 14), 18, outline=BLUE, width=2)
        d.text((x1 - 50, y0 + 32), "맞음", font=font(22, True), fill=BLUE, anchor="mm")
    else:
        d.rounded_rectangle((x1 - 86, y0 + 14, x1 - 14, y1 - 14), 18, fill=NG)
        d.text((x1 - 50, y0 + 32), "틀림", font=font(22, True), fill=(255, 255, 255), anchor="mm")
    return img


def scene_frames(path, start, dur, cap1, cap2, slow_at, bg, model, prep, labels, device):
    cls, name = path.parent.name, path.stem
    split = {"videos_test": "keypoints_test", "videos_view": "keypoints_view"}[path.parent.parent.name]
    npz = ROOT / "data" / split / cls / f"{name}.npz"
    motion = np.load(ROOT / "data" / split.replace("keypoints", "processed") / cls / f"{name}.npy").astype(np.float32)
    probs = P6.predict_per_frame(model, prep, motion, device)
    row_of = {f: i for i, f in enumerate(P6.frame_ids(npz))}
    gt = labels.index(cls)
    pr = probs.argmax(1)
    base = slide(bg)

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, round(fps / P6.TARGET_FPS))
    s0, s1 = int(start * fps), int((start + dur) * fps)
    # 띠는 이 장면 구간만 보여줌
    rows = [row_of.get(f // step) for f in range(s0, s1, step)]
    rows = [r for r in rows if r is not None]
    ribbon = ([gt] * len(rows), [pr[r] for r in rows])
    acc = (np.array(ribbon[1]) == gt).mean() * 100 if rows else 0
    pose = mp.solutions.pose.Pose(model_complexity=1, enable_segmentation=True)

    def render(frame, k, slow):
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        m = None
        if res.segmentation_mask is not None:
            m = cv2.dilate((res.segmentation_mask > 0.3).astype(np.uint8), np.ones((25, 25), np.uint8))
            m = cv2.GaussianBlur(m.astype(np.float32), (21, 21), 0)[..., None]
        frame = P6.blur_outside(frame, m)
        img = base.copy()
        ox, oy, s = put_video(img, frame)
        feet = None
        if slow and res.pose_landmarks:
            lm = res.pose_landmarks.landmark
            fh, fw = frame.shape[:2]
            feet = [(ox + lm[i].x * fw * s, oy + lm[i].y * fh * s) for i in (30, 32)]
        row = row_of.get(k // step, rows[0] if rows else 0)
        now = max(0, min(len(rows) - 1, (k - s0) // step))
        img = panel(img, probs[row], labels, gt, ribbon, now, cap1, cap2, slow, feet, motion[row], acc)
        fh, fw = frame.shape[:2]
        return video_tag(img, (ox, oy, int(fw * s), int(fh * s)), probs[row], labels, gt)

    # 한 장면이 수백 장이라 리스트에 모으면 메모리가 부족해서 한 장씩 내보냄 (yield)
    cap.set(cv2.CAP_PROP_POS_FRAMES, s0)
    for k in range(s0, s1):
        ok, frame = cap.read()
        if not ok:
            break
        if (k - s0) % step == 0:
            yield render(frame, k, False)
    if slow_at is not None:
        # 한 걸음(0.9초)을 1/4 속도로: 60fps 프레임을 두 번씩 써서 30fps로
        pose = mp.solutions.pose.Pose(model_complexity=1, enable_segmentation=True)   # 앞 장면 추적 기록 초기화
        a = int(slow_at * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, a)
        for k in range(a, a + int(0.9 * fps)):
            ok, frame = cap.read()
            if not ok:
                break
            im = render(frame, k, True)
            yield im
            yield im
    cap.release()
    print(f"  {name}: {start}~{start + dur}s, 이 구간 정답률 {acc:.0f}%")


def fade(frames, n=8):
    # 슬라이드 넘김처럼 흰색으로 0.27초씩 페이드. 끝부분을 알려고 n장만 미리 받아둠
    def mix(a, t):
        return (a.astype(np.float32) * t + 255 * (1 - t)).astype(np.uint8)
    buf, i = [], 0
    for f in frames:
        buf.append(np.asarray(f))
        if len(buf) > n:
            yield mix(buf.pop(0), min(1, (i + 1) / (n + 1)))
            i += 1
    for j, a in enumerate(buf):
        k = min(i + j + 1, len(buf) - j)
        yield mix(a, min(1, k / (n + 1)))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(ROOT / "data" / "label.json", encoding="utf-8") as fp:
        labels = [k for k, _ in sorted(json.load(fp).items(), key=lambda kv: kv[1])]
    model, prep = P6.load_model(len(labels), device)
    if not (SLIDES / "00_title.png").exists():
        sys.exit("슬라이드 이미지가 없음 -> scripts/p6_3_template_slides.ps1 먼저 실행")

    tmp = DEMO / "demo_final_raw.mp4"
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))

    def put(frames):
        for f in fade(frames):
            writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))

    put([title_slide()] * (FPS * 4))
    put([rows_slide("01_classes", [(COL[c], f"{KO[c]}  {EN[c]}", desc) for c, desc in
                                   [("rearfoot", "뒤꿈치가 먼저 닿음"), ("midfoot", "발바닥 전체가 거의 같이 닿음"),
                                    ("forefoot", "앞꿈치가 먼저 닿음")]])] * (FPS * 5))
    for path, s, dur, c1, c2, slow, bg in SCENES:
        put(scene_frames(ROOT / "data" / path, s, dur, c1, c2, slow, bg, model, prep, labels, device))
    put([slide("09_end")] * (FPS * 3))
    writer.release()

    # H.264로 다시 저장 (mp4v는 일부 플레이어에서 안 열림). ffmpeg 경로는 인자로 받거나 PATH에서 찾음
    ffmpeg = sys.argv[1] if len(sys.argv) > 1 else "ffmpeg"
    try:
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-crf", "21",
                        "-pix_fmt", "yuv420p", str(OUT)], check=True)
        tmp.unlink()
    except (FileNotFoundError, subprocess.CalledProcessError):
        tmp.replace(OUT)
        print("ffmpeg 없음 -> mp4v 그대로 저장")
    print("저장:", OUT)


if __name__ == "__main__":
    main()
