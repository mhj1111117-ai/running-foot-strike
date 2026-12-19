# 실험용 학습 스크립트 (p3 베이스라인과 같은 MLP, 같은 하이퍼파라미터)
# 실험마다 "바꾼 것 하나"만 다르게 해서 비교하고, seed 3개로 평균 ± 표준편차를 냄
# 모델 선택(best epoch)은 검증 macro F1로만 하고, 테스트는 결과 기록용으로만 봄 (베이스라인만 검증 정확도)
#
# 실행: python scripts/p3_2_experiments.py              (EXPERIMENTS 전부)
#       python scripts/p3_2_experiments.py exp1_lower   (하나만)
# 결과: results/experiments.csv (seed별), results/experiments.md (평균 표)

import sys
import json
from pathlib import Path
from importlib import import_module

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
ActionMLP = import_module("p3_train_mlp").ActionMLP

DATA_DIR = ROOT / "data" / "dataset"
TEST_DIR = ROOT / "data" / "processed_test"   # 헬스장 2 옆모습 (학습에 안 쓴 헬스장)
VIEW_DIR = ROOT / "data" / "processed_view"   # 헬스장 2 뒤쪽 촬영 (시점 실험)
RESULT_DIR = ROOT / "results"

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
SEEDS = [0, 1, 2]
SEQ_LENGTH = 30
STRIDE = 15
CMS = {}   # 실험별 테스트 혼동행렬 (seed 3개 합)
PREDS = {}  # 실험별 테스트 window 예측 (오답 위치 분석용)
CKPT = []   # 최종 실험의 seed별 모델 (val F1 가장 좋은 걸 저장)

FINAL = "exp5_rotate"   # 최종 모델 (실험 1~5, 9 중 val F1 최고). 이 실험은 val F1 가장 좋은 seed를 checkpoints/final_model.pth로 저장
LOWER = list(range(23, 33))   # 골반(23,24) 무릎 발목 뒤꿈치 발끝(31,32) = 하체 10관절

# 실험 이름: (사용할 관절, 표준화 여부, best epoch 고르는 기준, 발 특징 추가 여부, 몸 방향 회전 정렬 여부, 데이터 구성)
# 순서대로 하나씩만 바꿈: 선택 기준 -> 하체 관절 -> 표준화 -> 발 특징 -> 회전 정렬
# 데이터 구성 (실험 6~8은 모델 설정은 그대로 두고 데이터만 바꿈)
#   None      : 학습 = 헬스장 1, 테스트 = 헬스장 2 옆모습 2개
#   mix_gym   : 헬스장 2 영상 하나(g2)를 학습에 넣고 나머지(g2_9k)로 테스트 -> 환경을 조금 섞으면 나아지나
#   mix_gym2  : 반대로 g2_9k를 학습에 넣고 g2로 테스트
#   view      : 학습은 그대로, 테스트만 뒤쪽 촬영 영상 -> 카메라 방향이 바뀌면 어떻게 되나
#   mix_view  : 뒤쪽 촬영 2개(back45, back11k)를 학습에 넣고 남은 하나(back12k)로 테스트
EXPERIMENTS = {
    "baseline": (list(range(33)), False, "acc", False, False, None),
    "exp1_f1select": (list(range(33)), False, "f1", False, False, None),
    "exp2_lower": (LOWER, False, "f1", False, False, None),
    "exp3_lower_norm": (LOWER, True, "f1", False, False, None),
    "exp4_foot_feat": (LOWER, True, "f1", True, False, None),
    "exp5_rotate": (LOWER, True, "f1", True, True, None),
    "exp6_mix_gym": (LOWER, True, "f1", True, False, "mix_gym"),
    "exp6b_mix_gym": (LOWER, True, "f1", True, False, "mix_gym2"),   # 반대로: g2_9k를 학습에, g2로 테스트
    "exp7_view": (LOWER, True, "f1", True, False, "view"),
    "exp8_mix_view": (LOWER, True, "f1", True, False, "mix_view"),
    "exp9_foot_calib": (LOWER, True, "f1", "calib", False, None),   # 발 특징 = "calib": 발 각도 보정
    # 실험 10~12: 최종 모델(exp5) 설정에 학습 방법만 추가 (EXTRA 참고)
    "exp10_cam_aug": (LOWER, True, "f1", True, True, None),
    "exp11_class_weight": (LOWER, True, "f1", True, True, None),
    "exp12_aug_weight": (LOWER, True, "f1", True, True, None),
}
# [실험 10] cam_aug: 녹화마다 카메라 높이·각도가 달라 발 각도가 통째로 밀림(그림 2) -> 학습 window를 카메라가 기울어진 것처럼 돌려서 3배 추가
# [실험 11] class_weight: 학습 window가 리어풋이 많아서(조각 13:10:8) 예측이 리어풋으로 쏠림 -> 손실에 클래스 빈도 역수 가중치
EXTRA = {"exp10_cam_aug": {"aug"}, "exp11_class_weight": {"cw"}, "exp12_aug_weight": {"aug", "cw"}}
AUG_COPIES = 3        # 원본 + 회전 복사본 3개
AUG_PITCH = 10        # 앞뒤 기울기 ±10도 (카메라 높이 차이)
AUG_YAW = 20          # 좌우 방향 ±20도 (exp5의 회전 정렬이 대부분 되돌리지만 정렬 오차 대비)


def make_windows(motion):
    # p2와 같은 방식 (30프레임, 15프레임 간격)
    return np.asarray([motion[s:s + SEQ_LENGTH] for s in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE)],
                      dtype=np.float32)


def load_test(labels, test_dir=TEST_DIR):
    X, y, vid = [], [], []
    for path in sorted(test_dir.glob("*/*.npy")):
        w = make_windows(np.load(path))
        X.append(w)
        y += [labels[path.parent.name]] * len(w)
        vid += [path.stem] * len(w)
    return np.concatenate(X), np.array(y), np.array(vid)


def select(X, joints):
    # (N, 30, 99) 또는 (N, 30, 33, 3) -> 고른 관절만 (N, 30, len*3)
    X = X.reshape(len(X), SEQ_LENGTH, 33, 3)[:, :, joints, :]
    return X.reshape(len(X), SEQ_LENGTH, -1)


# [실험 4] 착지 방식을 직접 나타내는 발 특징 (프레임마다 발 하나당 3개, 양발 6개)
#   발 각도: 뒤꿈치 -> 발끝 선이 수평과 이루는 각도 (+면 발끝이 위, 리어풋일수록 큼)
#   뒤꿈치 높이, 발끝 높이: p1_2에서 발 중 가장 낮은 점을 0으로 맞춘 y
def foot_features(X, calib=False):
    J = X.reshape(len(X), SEQ_LENGTH, 33, 3)
    feats = []
    for heel, toe in [(29, 31), (30, 32)]:
        v = J[:, :, toe] - J[:, :, heel]
        angle = np.degrees(np.arctan2(v[..., 1], np.hypot(v[..., 0], v[..., 2])))
        if calib:
            # [실험 9] 카메라 높이/각도가 바뀌면 발 각도 전체가 같이 밀림 (헬스장 2에서 확인)
            # -> window 안에서 발이 가장 낮게 붙어 있는 5프레임(= 발바닥이 평평할 때)의 각도를 0으로 맞춤
            #    논문(Altman & Davis 2012)이 착지 각도에서 "발이 평평할 때 각도"를 빼는 것과 같은 생각, 라벨 안 씀
            low = np.argsort(np.maximum(J[:, :, heel, 1], J[:, :, toe, 1]), axis=1)[:, :5]
            angle = angle - np.median(np.take_along_axis(angle, low, axis=1), axis=1, keepdims=True)
        feats += [angle, J[:, :, heel, 1], J[:, :, toe, 1]]
    return np.stack(feats, axis=-1).astype(np.float32)   # (N, 30, 6)


# [실험 5] 트레드밀 위 서 있는 위치에 따라 카메라에서 본 각도가 달라짐
# -> window마다 골반 방향(왼쪽 골반 -> 오른쪽 골반)이 항상 같은 방향을 보도록 세로축(y) 기준으로 회전
def rotate_to_body(X):
    J = X.reshape(len(X), SEQ_LENGTH, 33, 3).copy()
    hip = (J[:, :, 24] - J[:, :, 23]).mean(axis=1)          # window 평균 골반 방향 (N, 3)
    th = np.arctan2(hip[:, 2], hip[:, 0])                    # xz 평면에서의 각도
    c, s = np.cos(-th)[:, None, None], np.sin(-th)[:, None, None]
    x, z = J[..., 0].copy(), J[..., 2].copy()
    J[..., 0], J[..., 2] = c * x - s * z, s * x + c * z
    return J.reshape(len(X), SEQ_LENGTH, 99).astype(np.float32)


def macro_f1(y, p, n):
    f1s, recalls = [], []
    for c in range(n):
        tp = ((p == c) & (y == c)).sum()
        prec = tp / max((p == c).sum(), 1)
        rec = tp / max((y == c).sum(), 1)
        f1s.append(0 if tp == 0 else 2 * prec * rec / (prec + rec))
        recalls.append(rec)
    return float(np.mean(f1s)), recalls


# 데이터 구성에 따라 (학습, 검증, 테스트) 만들기. 검증은 항상 헬스장 1 검증 조각 그대로
def make_data(mode, base, test, view):
    X_tr, y_tr, X_va, y_va = base
    if mode is None:
        return (X_tr, y_tr, X_va, y_va, *test)
    if mode == "view":
        return (X_tr, y_tr, X_va, y_va, *view)
    X, y, vid = test if mode.startswith("mix_gym") else view
    X = X.reshape(len(X), SEQ_LENGTH, -1)   # 테스트 window (N,30,33,3) -> 학습과 같은 (N,30,99)
    move = np.array([v.endswith("_g2") for v in vid]) if mode == "mix_gym" else \
        np.array([v.endswith("_g2_9k") for v in vid]) if mode == "mix_gym2" else \
        np.array([("back45" in v) or ("back11k" in v) for v in vid])
    return (np.concatenate([X_tr, X[move]]), np.concatenate([y_tr, y[move]]), X_va, y_va, X[~move], y[~move], vid[~move])


def camera_augment(X, y, seed):
    rng = np.random.default_rng(seed)
    J = X.reshape(len(X), SEQ_LENGTH, 33, 3)
    out_X, out_y = [X], [y]
    for _ in range(AUG_COPIES):
        p = np.radians(rng.uniform(-AUG_PITCH, AUG_PITCH, len(X)))[:, None, None]
        q = np.radians(rng.uniform(-AUG_YAW, AUG_YAW, len(X)))[:, None, None]
        x, yy, z = J[..., 0], J[..., 1], J[..., 2]
        x, z = np.cos(q) * x + np.sin(q) * z, -np.sin(q) * x + np.cos(q) * z      # 세로축(y) 기준 회전
        yy, z = np.cos(p) * yy - np.sin(p) * z, np.sin(p) * yy + np.cos(p) * z    # 좌우축(x) 기준 회전 = 카메라 높이 차이
        R = np.stack([x, yy, z], axis=-1)
        R[..., 1] -= R[:, :, [29, 30, 31, 32], 1].min(axis=2)[..., None]          # p1_2처럼 발 가장 낮은 점을 다시 0으로
        out_X.append(R.reshape(len(X), SEQ_LENGTH, 99).astype(np.float32)); out_y.append(y)
    return np.concatenate(out_X), np.concatenate(out_y)


# window (N,30,99) -> 모델 입력 (회전 정렬, 관절 선택, 발 특징). p5/p6에서도 같은 함수로 변환
def make_input(X, joints, feat, rot):
    X = X.reshape(len(X), SEQ_LENGTH, 99)
    if rot:
        X = rotate_to_body(X)
    if feat:
        return np.concatenate([select(X, joints), foot_features(X, feat == "calib")], axis=2)
    return select(X, joints)


def run(name, joints, norm, metric, feat, rot, seed, data, labels):
    X_tr, y_tr, X_va, y_va, X_te, y_te, vid = data
    extra = EXTRA.get(name, set())
    if "aug" in extra:
        X_tr, y_tr = camera_augment(X_tr.reshape(len(X_tr), SEQ_LENGTH, 99), y_tr, seed)
    X_tr, X_va, X_te = [make_input(x, joints, feat, rot) for x in (X_tr, X_va, X_te)]

    mean, std = np.zeros(X_tr.shape[2]), np.ones(X_tr.shape[2])
    if norm:
        # 학습 데이터에서만 평균/표준편차를 구해서 검증·테스트에도 같은 값으로 적용 (누수 방지)
        mean = X_tr.reshape(-1, X_tr.shape[2]).mean(axis=0)
        std = X_tr.reshape(-1, X_tr.shape[2]).std(axis=0) + 1e-6
        X_tr, X_va, X_te = [(x - mean) / std for x in (X_tr, X_va, X_te)]

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ActionMLP(input_size=SEQ_LENGTH * X_tr.shape[2], num_classes=len(labels)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    weight = None
    if "cw" in extra:
        cnt = np.bincount(y_tr, minlength=len(labels))
        weight = torch.tensor(len(y_tr) / (len(labels) * cnt), dtype=torch.float32).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)

    loader = DataLoader(TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr)),
                        batch_size=BATCH_SIZE, shuffle=True)
    Xv = torch.tensor(X_va, dtype=torch.float32).to(device)
    Xt = torch.tensor(X_te, dtype=torch.float32).to(device)

    best_val, best_state, best_ep = -1, None, 0
    for ep in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb.to(device)), yb.to(device))
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = model(Xv).argmax(1).cpu().numpy()
        val_acc = (pv == y_va).mean()
        val_f1 = macro_f1(y_va, pv, len(labels))[0]
        # 검증 조각이 4개뿐이라 정확도로 고르면 한 클래스로 다 찍은 epoch이 뽑힐 수 있음 -> F1 기준도 비교
        score = val_acc if metric == "acc" else val_f1
        if score > best_val:
            best_val, best_ep, best_acc, best_f1 = score, ep + 1, val_acc, val_f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(Xt).argmax(1).cpu().numpy()
    f1, rec = macro_f1(y_te, pred, len(labels))
    cm = np.zeros((len(labels), len(labels)), dtype=int)   # 행=정답, 열=예측
    for t, q in zip(y_te, pred):
        cm[t, q] += 1
    CMS.setdefault(name, []).append(cm)
    PREDS.setdefault(name, (vid, y_te, []))[2].append(pred)
    if name == FINAL:
        CKPT.append(dict(val_f1=best_f1, seed=seed, best_epoch=best_ep, state=best_state, exp=name,
                         joints=joints, feat=feat, rot=rot, mean=mean.astype(np.float32), std=std.astype(np.float32),
                         input_size=SEQ_LENGTH * X_tr.shape[2], labels=labels))
    return dict(exp=name, seed=seed, best_epoch=best_ep, val_acc=best_acc, val_f1=best_f1,
                test_acc=(pred == y_te).mean(), test_f1=f1,
                **{f"recall_{k}": rec[v] for k, v in labels.items()})


def main():
    with open(ROOT / "data" / "label.json", encoding="utf-8") as f:
        labels = json.load(f)
    base = (np.load(DATA_DIR / "X_train.npy"), np.load(DATA_DIR / "y_train.npy"),
            np.load(DATA_DIR / "X_val.npy"), np.load(DATA_DIR / "y_val.npy"))
    test, view = load_test(labels), load_test(labels, VIEW_DIR)

    names = sys.argv[1:] or list(EXPERIMENTS)
    rows = []
    for name in names:
        joints, norm, metric, feat, rot, mode = EXPERIMENTS[name]
        data = make_data(mode, base, test, view)
        for seed in SEEDS:
            r = run(name, joints, norm, metric, feat, rot, seed, data, labels)
            rows.append(r)
            print(f"{name:18s} seed {seed} | best ep {r['best_epoch']:2d} | val {r['val_acc']:.3f} | val F1 {r['val_f1']:.3f} | "
                  f"test {r['test_acc']:.3f} | F1 {r['test_f1']:.3f}")

    if CKPT:
        # 저장할 seed도 테스트가 아니라 검증 F1로 고름
        best = max(CKPT, key=lambda c: c["val_f1"])
        (ROOT / "checkpoints").mkdir(exist_ok=True)
        torch.save(best, ROOT / "checkpoints" / "final_model.pth")
        print(f"최종 모델 저장: {best['exp']} seed {best['seed']} (val F1 {best['val_f1']:.3f}) -> checkpoints/final_model.pth")

    # seed별 결과는 csv에 누적, 평균 표는 md로
    RESULT_DIR.mkdir(exist_ok=True)
    csv = RESULT_DIR / "experiments.csv"
    keys = list(rows[0].keys())
    old = csv.read_text(encoding="utf-8").splitlines()[1:] if csv.exists() else []
    old = [l for l in old if l.split(",")[0] not in names]   # 같은 실험을 다시 돌리면 덮어씀
    lines = old + [",".join(str(round(r[k], 4)) if isinstance(r[k], float) else str(r[k]) for k in keys) for r in rows]
    csv.write_text(",".join(keys) + "\n" + "\n".join(lines) + "\n", encoding="utf-8")

    table = ["| 실험 | val acc | val F1 | test acc | test macro F1 | " + " | ".join(f"recall {k}" for k in labels) + " |",
             "|---|---:|---:|---:|---:|" + "---:|" * len(labels)]
    all_rows = [l.split(",") for l in lines]
    for name in dict.fromkeys(r[0] for r in all_rows):
        sub = np.array([[float(x) for x in r[3:]] for r in all_rows if r[0] == name])
        m, s = sub.mean(0), sub.std(0)
        table.append(f"| {name} | " + " | ".join(f"{m[i]:.3f} ± {s[i]:.3f}" for i in range(len(m))) + " |")
    # window별 예측 저장: 영상, 시작 시각(초), 정답, seed별 예측
    inv = {v: k for k, v in labels.items()}
    table += ["", "테스트 영상별 정확도 (seed 3개 평균)", "", "| 실험 | 영상 | window 수 | 정확도 |", "|---|---|---:|---:|"]
    for name, (vid, y_te, preds) in PREDS.items():
        starts = np.concatenate([np.arange((vid == v).sum()) * STRIDE / 30 for v in dict.fromkeys(vid)])
        out = ["video,start_sec,true," + ",".join(f"pred_seed{s}" for s in SEEDS)]
        for i in range(len(y_te)):
            out.append(f"{vid[i]},{starts[i]:.1f},{inv[y_te[i]]}," + ",".join(inv[p[i]] for p in preds))
        (RESULT_DIR / f"{name}_test_windows.csv").write_text("\n".join(out) + "\n", encoding="utf-8")
        for v in dict.fromkeys(vid):
            m = vid == v
            table.append(f"| {name} | {v} | {m.sum()} | {np.mean([(p[m] == y_te[m]).mean() for p in preds]):.3f} |")

    # 이번에 돌린 실험의 테스트 혼동행렬 (seed 3개 합친 값)
    names_k = list(labels)
    for name, cms in CMS.items():
        cm = sum(cms)
        table += ["", f"{name} 테스트 혼동행렬 (seed 3개 합, 행=정답, 열=예측)", "",
                  "| 정답 \\ 예측 | " + " | ".join(names_k) + " |", "|---|" + "---:|" * len(names_k)]
        table += [f"| {names_k[i]} | " + " | ".join(str(v) for v in cm[i]) + " |" for i in range(len(names_k))]
    (RESULT_DIR / "experiments.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    print("\n".join(table))


if __name__ == "__main__":
    main()
