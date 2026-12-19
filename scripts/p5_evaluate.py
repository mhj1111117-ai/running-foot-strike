# 테스트 영상으로 평가: 정확도 + 혼동행렬 + precision / recall / F1 (Week 14)
# data/processed_test/<클래스>/*.npy 를 사용 (없으면 data/dataset 의 검증셋으로 대신 평가)
# 실행: python scripts/p5_evaluate.py        (테스트 = 헬스장 2 옆모습)
#       python scripts/p5_evaluate.py view   (뒤쪽 촬영 영상)
# 결과: results/confusion_matrix.png, confusion_matrix_video.png, train_curve.png, test_report.md
# sklearn 없이 numpy로 계산 (confusion_matrix / classification_report 와 같은 값)

import sys
import json
from pathlib import Path
from importlib import import_module

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
ActionMLP = import_module("p3_train_mlp").ActionMLP

RESULT_DIR = ROOT / "results"
RESULT_DIR.mkdir(exist_ok=True)
SEQ_LENGTH = 30
STRIDE = 15

plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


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


def make_windows(motion):
    # p2와 같은 방식으로 30프레임씩, 15프레임 간격
    wins = [motion[s:s + SEQ_LENGTH].reshape(SEQ_LENGTH, 99)
            for s in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE)]
    return np.asarray(wins, dtype=np.float32)


def confusion(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm   # 행 = 정답, 열 = 예측


def prf(cm):
    # 클래스별 precision, recall, f1
    tp = np.diag(cm).astype(float)
    precision = tp / np.maximum(cm.sum(axis=0), 1)
    recall = tp / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return precision, recall, f1


def plot_cm(cm, names, title, path):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)   # 색은 행 비율
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{cm[i, j]}\n({norm[i, j] * 100:.0f}%)", ha="center", va="center",
                    color="white" if norm[i, j] > 0.6 else "black", fontsize=10)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel("예측")
    ax.set_ylabel("정답")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history():
    path = RESULT_DIR / "train_history.csv"
    if not path.exists():
        return
    h = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].plot(h[:, 0], h[:, 1], label="train")
    axes[0].plot(h[:, 0], h[:, 3], label="val")
    axes[0].set_title("loss")
    axes[1].plot(h[:, 0], h[:, 2] * 100, label="train")
    axes[1].plot(h[:, 0], h[:, 4] * 100, label="val")
    axes[1].set_title("accuracy (%)")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "train_curve.png", dpi=150)
    plt.close(fig)


def main():
    with open(ROOT / "data" / "label.json", encoding="utf-8") as f:
        labels = json.load(f)
    names = [k for k, v in sorted(labels.items(), key=lambda kv: kv[1])]
    n = len(names)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, prep = load_model(n, device)

    def predict(X):
        with torch.no_grad():
            return torch.softmax(model(torch.from_numpy(prep(X)).to(device)), dim=1).cpu().numpy()

    # python p5_evaluate.py view -> 뒤쪽 촬영 영상(시점 실험)으로 평가, 결과 파일 이름 뒤에 _view
    split = "view" if "view" in sys.argv[1:] else "test"
    tag = "_view" if split == "view" else ""

    win_true, win_pred, video_rows = [], [], []
    test_files = sorted((ROOT / "data" / f"processed_{split}").glob("*/*.npy"))
    if test_files:
        source = f"{'뒤쪽 촬영 영상' if split == 'view' else '테스트 영상'} (data/processed_{split})"
        for path in test_files:
            cls = path.parent.name
            if cls not in labels:
                print("라벨에 없는 클래스라 건너뜀:", path)
                continue
            X = make_windows(np.load(path))
            if len(X) == 0:
                print("30프레임보다 짧아서 건너뜀:", path.name)
                continue
            prob = predict(X)
            win_true += [labels[cls]] * len(X)
            win_pred += prob.argmax(axis=1).tolist()
            avg = prob.mean(axis=0)
            video_rows.append((path.name, cls, names[int(avg.argmax())], float(avg.max()), len(X)))
    else:
        # 테스트 영상이 아직 없으면 검증셋으로 대신
        source = "검증셋 (data/dataset/X_val) - 테스트 영상 없음"
        X = np.load(ROOT / "data" / "dataset" / "X_val.npy")
        win_true = np.load(ROOT / "data" / "dataset" / "y_val.npy").tolist()
        win_pred = predict(X).argmax(axis=1).tolist()

    cm = confusion(win_true, win_pred, n)
    acc = np.trace(cm) / max(cm.sum(), 1)
    precision, recall, f1 = prf(cm)
    plot_cm(cm, names, f"구간(30프레임) 단위  |  정확도 {acc * 100:.1f}%", RESULT_DIR / f"confusion_matrix{tag}.png")

    lines = ["# 평가 결과", "", f"- 평가 데이터: {source}", f"- 구간(30프레임) 정확도: {acc * 100:.1f}% ({np.trace(cm)}/{cm.sum()})"]
    if video_rows:
        v_true = [labels[r[1]] for r in video_rows]
        v_pred = [labels[r[2]] for r in video_rows]
        vcm = confusion(v_true, v_pred, n)
        vacc = np.trace(vcm) / len(video_rows)
        plot_cm(vcm, names, f"영상 단위 (구간 확률 평균)  |  정확도 {vacc * 100:.0f}%", RESULT_DIR / f"confusion_matrix_video{tag}.png")
        lines.append(f"- 영상 단위 정확도: {vacc * 100:.0f}% ({np.trace(vcm)}/{len(video_rows)})")
    lines += ["", "| 클래스 | precision | recall | F1 | 구간 수 |", "|---|---:|---:|---:|---:|"]
    for i, name in enumerate(names):
        lines.append(f"| {name} | {precision[i]:.2f} | {recall[i]:.2f} | {f1[i]:.2f} | {cm[i].sum()} |")
    lines.append(f"| 평균 | {precision.mean():.2f} | {recall.mean():.2f} | {f1.mean():.2f} | {cm.sum()} |")
    if video_rows:
        lines += ["", "| 영상 | 정답 | 예측 | 확률 | 구간 수 |", "|---|---|---|---:|---:|"]
        for name, cls, pred, p, k in video_rows:
            mark = "" if cls == pred else " ✗"
            lines.append(f"| {name} | {cls} | {pred}{mark} | {p:.2f} | {k} |")
    (RESULT_DIR / f"test_report{tag}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    plot_history()
    print(f"\n결과 저장: {RESULT_DIR}")


if __name__ == "__main__":
    main()
