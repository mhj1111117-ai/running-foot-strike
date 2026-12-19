# 보고서용 그림 fig1~5, fig7 (fig6은 fig6_label_check.py)
# 실행: python analysis/make_figures.py   (p3_2_experiments.py 결과가 있어야 함)
# 색: 포어풋 파랑 / 미드풋 주황 / 리어풋 초록 (색약 구분 검사한 팔레트)
# 참고한 시각화 원칙
#   - 제목에 결론을 씀 (action title, think-cell / Storytelling with Data)
#   - 나머지는 회색, 강조할 것 하나만 색 (declutter & focus, Knaflic; Ajani et al. 2021 IEEE VIS)
#   - 범례 대신 데이터 옆에 바로 이름 (direct labeling, Wilke "Fundamentals of Data Visualization" 20장)
#   - 두 조건 비교는 slope chart / dumbbell (FT Visual Vocabulary "Change")
HL, CTX = "#257de0", "#c4c4c4"   # 강조색, 배경(맥락)색
import sys, os
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p0_cut_segments import SOURCES, SEG_LEN
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": ["Malgun Gothic"], "axes.unicode_minus": False, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.labelcolor": "#333333", "xtick.color": "#555555", "ytick.color": "#555555"})
CLS = ["forefoot", "midfoot", "rearfoot"]
COL = {"forefoot": "#257de0", "midfoot": "#f47230", "rearfoot": "#00b894"}
KO = {"forefoot": "포어풋", "midfoot": "미드풋", "rearfoot": "리어풋"}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
ex = pd.read_csv(ROOT / "results" / "experiments.csv")
g = ex.groupby("exp").agg(["mean", "std"])

# ---------- 1. 데이터 구성 ----------
# p2 출력에서 확인한 검증 조각 (SEED 42)
VAL = {"forefoot_14k_s4", "forefoot_9k_s1", "midfoot_9k_s3", "midfoot_9k_s5", "rearfoot_9kt_s1", "rearfoot_9kt_s2", "rearfoot_14k_s1"}
NAME = {"14k": "헬스장1 14 km/h", "9k": "헬스장1 9 km/h", "9kt": "헬스장1 9 km/h 리어풋", "g2_9k": "헬스장2 9 km/h (사람 간섭)",
        "g2": "헬스장2 (사람 간섭)", "back45": "헬스장2 뒤 45도", "back11k": "헬스장2 정면 뒤 11 km/h", "back12k": "헬스장2 정면 뒤 12 km/h"}
ROLE = {"videos": "학습/검증", "videos_test": "테스트", "videos_view": "시점 실험"}
fig, ax = plt.subplots(figsize=(12, 4.8))
for y, (src, tag, split, segs) in enumerate(reversed(SOURCES)):
    end = max(b for _, _, b in segs) + 3
    ax.barh(y, end, height=0.55, color="#f0f0f0")
    ax.text(-2, y, f"{NAME[tag]}  [{ROLE[split]}]", ha="right", va="center", fontsize=9.5, color=TXT)
    for cls, a, b in segs:
        n = max(1, round((b - a) / SEG_LEN)) if split == "videos" else 1
        st = (b - a) / n
        for j in range(n):
            name = f"{cls}_{tag}_s{j + 1}"
            hatch = "///" if name in VAL else ("xx" if split == "videos_test" else (".." if split == "videos_view" else None))
            ax.barh(y, st - 0.4, left=a + j * st + 0.2, height=0.55, color=COL[cls], hatch=hatch, edgecolor="white", linewidth=0)
ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlabel("원본 영상 시각 (초)"); ax.set_xlim(-1, 146)
h = [Patch(color=COL[c], label=KO[c]) for c in CLS] + \
    [Patch(facecolor="white", edgecolor="#555", hatch="///", label="검증 조각"), Patch(facecolor="white", edgecolor="#555", hatch="xx", label="테스트"),
     Patch(facecolor="white", edgecolor="#555", hatch="..", label="시점 실험"), Patch(color="#f0f0f0", label="버린 구간")]
ax.legend(handles=h, ncol=7, loc="upper center", bbox_to_anchor=(0.4, 1.13), frameon=False, fontsize=9)
ax.set_title("① 데이터 구성: 헬스장 1로 학습, 학습에 안 쓴 헬스장 2로 테스트", loc="left", color=TXT, pad=28)
fig.text(0.99, -0.03, "학습 24조각 / 검증 7조각 (window 410 / 122), 테스트 6구간 (262), 시점 실험 9구간 (314)", ha="right", color=TXT2, fontsize=9)
plt.tight_layout(); plt.savefig(OUT / "fig1_data_split.png", dpi=150, bbox_inches="tight"); plt.close()

# ---------- 2. 녹화별 발 각도 (3D, 착지 직전 최대값) ----------
def peak_angles(paths):
    out = []
    for p in paths:
        J = np.load(p); v = J[:, 32] - J[:, 30]
        a = np.degrees(np.arctan2(v[:, 1], np.hypot(v[:, 0], v[:, 2])))
        pk, _ = find_peaks(a, distance=12); out += list(a[pk])
    return np.array(out)
recs = [("14k", "processed", "헬스장1\n14 km/h"), ("9k", "processed", "헬스장1\n9 km/h"),
        ("g2", "processed_test", "헬스장2\n(사람 간섭)"), ("g2_9k", "processed_test", "헬스장2\n9 km/h")]
fig, ax = plt.subplots(figsize=(11, 4.8)); rng = np.random.default_rng(0)
for gi, (tag, d, lab) in enumerate(recs):
    for ci, c in enumerate(CLS[::-1]):
        pat = f"{c}_{tag}_s*.npy" if d == "processed" else f"{c}_{tag}.npy"
        v = peak_angles(sorted((ROOT / "data" / d / c).glob(pat)))
        if len(v) == 0: continue
        x = gi * 4 + ci
        ax.scatter(x + rng.uniform(-0.18, 0.18, len(v)), v, s=10, color=COL[c], alpha=0.35, linewidths=0)
        ax.plot([x - 0.3, x + 0.3], [np.median(v)] * 2, color=TXT, lw=2)
        ax.text(x, np.median(v) + 1.5, f"{round(np.median(v)) + 0:.0f}°", ha="center", fontsize=9.5, color=TXT, fontweight="bold")
        ax.text(x, -31, KO[c], ha="center", fontsize=8.5, color=TXT2)
    ax.text(gi * 4 + 1, -42, lab, ha="center", va="top", fontsize=10, color=TXT)
ax.axvline(7.5, color="#bbb", ls="--", lw=1)
ax.text(3.4, 33, "학습", ha="center", color=TXT2); ax.text(11.6, 33, "테스트", ha="center", color=TXT2)
ax.set_xticks([]); ax.set_ylim(-35, 35); ax.set_ylabel("착지 직전 최대 발 각도 (°, 3D)   + 발끝 들림", fontsize=10)
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.annotate("헬스장2 9 km/h의 리어풋(-5°)이\n헬스장1 9 km/h의 포어풋(-5°)과 같은 높이", xy=(12, -5), xytext=(8.3, 20), fontsize=9.5, color=TXT,
            arrowprops=dict(arrowstyle="->", color="#888"))
ax.set_title("② 녹화마다 발 각도가 통째로 밀려서, 각도 값만으로는 다른 녹화의 착지를 판단할 수 없음", loc="left", color=TXT, fontsize=11)
plt.tight_layout(); plt.subplots_adjust(bottom=0.16); plt.savefig(OUT / "fig2_foot_angle.png", dpi=150, bbox_inches="tight"); plt.close()

# ---------- 3. 실험 1~5, 9: 검증 -> 테스트 슬로프 차트 ----------
order = ["baseline", "exp1_f1select", "exp2_lower", "exp3_lower_norm", "exp4_foot_feat", "exp5_rotate", "exp9_foot_calib",
         "exp10_cam_aug", "exp11_class_weight", "exp12_aug_weight"]
short = {"exp10_cam_aug": "실험10 카메라 각도 증강", "exp11_class_weight": "실험11 클래스 가중치", "exp12_aug_weight": "실험12 증강+가중치", "baseline": "베이스라인", "exp1_f1select": "실험1 F1 선택", "exp2_lower": "실험2 하체만", "exp3_lower_norm": "실험3 +표준화",
         "exp4_foot_feat": "실험4 +발 특징", "exp5_rotate": "실험5 +회전 (최종)", "exp9_foot_calib": "실험9 발 각도 보정"}
gg = g.loc[order]
fig, axs = plt.subplots(1, 2, figsize=(14.5, 6.2), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axs[0]
ly, ry = [], []
for e in order:
    v, t = gg.loc[e, ("val_f1", "mean")], gg.loc[e, ("test_f1", "mean")]
    hl = e == "exp5_rotate"
    c = HL if hl else CTX
    ax.plot([0, 1], [v, t], "-o", color=c, lw=3 if hl else 1.5, ms=7 if hl else 5, zorder=3 if hl else 2)
    ly.append([v, e]); ry.append([t, e])
# 라벨 겹침 방지: 값 순서대로 최소 간격 0.028
def spread(items, gap=0.028):
    items = sorted(items); out = {}
    for i, (y, e) in enumerate(items):
        y = max(y, out[items[i - 1][1]] + gap) if i else y
        out[e] = y
    return out
L, R = spread(ly), spread(ry)
for e in order:
    hl = e == "exp5_rotate"
    kw = dict(fontsize=9.5, va="center", color=TXT if hl else TXT2, fontweight="bold" if hl else "normal")
    ax.text(-0.05, L[e], f"{short[e]}  {gg.loc[e, ('val_f1', 'mean')]:.2f}", ha="right", **kw)
    ax.text(1.05, R[e], f"{gg.loc[e, ('test_f1', 'mean')]:.2f}  {short[e]}", ha="left", **kw)
ax.axhline(1 / 3, color="#ddd", ls="--", lw=1, zorder=0); ax.text(0.5, 0.315, "찍기 수준 1/3", ha="center", fontsize=8.5, color=TXT2)
ax.set_xlim(-0.95, 1.95); ax.set_ylim(0.15, 0.92); ax.set_xticks([0, 1])
ax.set_xticklabels(["검증 F1\n(헬스장 1)", "테스트 macro F1\n(헬스장 2)"], fontsize=10)
ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_title("③-1 검증에서 오른 만큼 테스트에서는 오르지 않음", loc="left", color=TXT, fontsize=11.5)

ax = axs[1]   # 클래스별 recall: 회색 = 다른 실험, 큰 점 = 최종 모델
for i, c in enumerate(CLS[::-1]):
    vals = gg[(f"recall_{c}", "mean")]
    ax.hlines(i, 0, 1, color="#f0f0f0", lw=10, zorder=0)
    for e in order:
        if e != "exp5_rotate":
            ax.plot(vals[e], i, "o", color=CTX, ms=7, alpha=0.9)
    ax.plot(vals["exp5_rotate"], i, "o", color=COL[c], ms=15, mec="white", mew=2, zorder=3)
    ax.text(vals["exp5_rotate"], i + 0.3, f"{vals['exp5_rotate']:.2f}", ha="center", fontsize=10, color=TXT, fontweight="bold")
    ax.text(-0.04, i, KO[c], ha="right", va="center", fontsize=11, color=TXT, fontweight="bold")
ax.set_xlim(-0.02, 1.04); ax.set_ylim(-0.6, 2.7); ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_xlabel("테스트 recall (seed 3개 평균)")
ax.text(0.98, 2.55, "큰 점 = 최종 모델, 회색 점 = 다른 실험 9개", ha="right", fontsize=9, color=TXT2)
ax.set_title("③-2 어떤 방법을 써도 리어풋은 거의 다 맞고 미드풋은 거의 못 맞힘", loc="left", color=TXT, fontsize=11.5)
plt.tight_layout(); plt.savefig(OUT / "fig3_experiments.png", dpi=150, bbox_inches="tight"); plt.close()

# ---------- 4. 혼동행렬 ----------
fig, axs = plt.subplots(1, 3, figsize=(13, 4.3))
for ax, (e, t) in zip(axs, [("baseline", "베이스라인"), ("exp4_foot_feat", "실험4 (+ 발 특징)"), ("exp5_rotate", "실험5 = 최종 모델")]):
    d = pd.read_csv(ROOT / "results" / f"{e}_test_windows.csv"); cm = np.zeros((3, 3))
    for s in [c for c in d.columns if c.startswith("pred")]:
        for tr, pr in zip(d.true, d[s]): cm[CLS.index(tr), CLS.index(pr)] += 1
    n = cm / cm.sum(1, keepdims=True)
    ax.imshow(n, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{n[i, j] * 100:.0f}%\n({int(cm[i, j])})", ha="center", va="center", fontsize=10,
                    color="white" if n[i, j] > 0.55 else TXT)
    ax.set_xticks(range(3)); ax.set_yticks(range(3)); ax.set_xticklabels([KO[c] for c in CLS]); ax.set_yticklabels([KO[c] for c in CLS])
    ax.set_xlabel("예측"); ax.set_title(t, color=TXT)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.add_patch(plt.Rectangle((1.5, -0.5), 1, 3, fill=False, ec="#eb6263", lw=2.5))   # 리어풋 예측 열
axs[0].set_ylabel("정답", labelpad=12)
fig.suptitle("④ 모델이 좋아질수록 예측이 '리어풋' 열(빨간 테두리)로 몰림  (헬스장 2 테스트, 행 기준 비율, 괄호 = window 수, seed 3개 합)", x=0.01, ha="left", color=TXT, fontsize=11.5)
plt.tight_layout(); plt.savefig(OUT / "fig4_confusion.png", dpi=150, bbox_inches="tight"); plt.close()

# ---------- 5. 실패 분석: 테스트 영상별로 언제 무엇으로 틀렸나 (최종 모델 실험, seed 다수결) ----------
d = pd.read_csv(ROOT / "results" / "exp5_rotate_test_windows.csv")
seeds = [c for c in d.columns if c.startswith("pred")]
vids = [f"{c}_{t}" for t in ["g2", "g2_9k"] for c in CLS[::-1]]
fig, ax = plt.subplots(figsize=(12, 4.2))
for y, v in enumerate(reversed(vids)):
    r = d[d.video == v]
    for _, row in r.iterrows():
        vote = row[seeds].mode()[0]
        ax.barh(y, 0.5, left=row.start_sec, height=0.6, color=COL[vote], edgecolor="white", linewidth=0.3)
    acc = (r[seeds].values == r.true.values[:, None]).mean()
    cls, tag = v.split("_", 1)
    ax.text(-0.6, y, f"{'헬스장2 9 km/h' if tag == 'g2_9k' else '헬스장2 (사람 간섭)'}  정답 {KO[cls]}", ha="right", va="center", fontsize=9.5, color=TXT)
    ax.text(r.start_sec.max() + 1.6, y, f"{acc * 100:.0f}%", va="center", fontsize=10, color=TXT, fontweight="bold")
ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlabel("구간 안 시각 (초, window 시작)")
ax.legend(handles=[Patch(color=COL[c], label=f"예측 {KO[c]}") for c in CLS[::-1]], ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), fontsize=9)
ax.set_title("⑤ 실패 분석: 틀린 구간은 거의 전부 '리어풋'으로 예측됨 (최종 모델, window 1초·0.5초 간격, seed 3개 다수결)", loc="left", color=TXT, pad=34)
fig.text(0.01, -0.06, "· 미드풋은 두 영상 모두 거의 전부 리어풋으로 예측  ·  카메라가 바닥 근처인 9 km/h 영상은 포어풋도 리어풋으로 예측\n"
         "· 같은 헬스장 2라도 사람 간섭 영상의 포어풋은 80% 맞음 -> 헬스장보다 녹화(카메라 높이·각도) 차이가 큼", fontsize=9.5, color=TXT2, va="top")
plt.tight_layout(); plt.savefig(OUT / "fig5_failure.png", dpi=150, bbox_inches="tight"); plt.close()

# ---------- 7. 환경·시점이 바뀌면: 덤벨 차트 ----------
old = pd.read_csv(ROOT / "results" / "archive_1212" / "experiments.csv")   # 12/12 구성: 같은 헬스장 안에서 테스트
rows = [("실험3 +표준화", "exp3_lower_norm", None), ("실험4 +발 특징", "exp4_foot_feat", "exp7_view"), ("실험5 +회전 (최종)", "exp5_rotate", None)]
fig, ax = plt.subplots(figsize=(11, 3.9))
for i, (lab, e, view) in enumerate(rows[::-1]):
    hl = e == "exp5_rotate"
    same, other = old[old.exp == e].test_f1.mean(), g.loc[e, ("test_f1", "mean")]
    pts = [same, other] + ([g.loc[view, ("test_f1", "mean")]] if view else [])
    ax.plot([min(pts), max(pts)], [i, i], color=HL if hl else CTX, lw=4 if hl else 2.5, zorder=1, solid_capstyle="round")
    ax.plot(same, i, "o", color="#555", ms=12, zorder=3)
    ax.plot(other, i, "o", color=HL, ms=12, zorder=3)
    ax.text(same, i + 0.28, f"{same:.2f}", ha="center", fontsize=10, color=TXT)
    ax.text(other, i + 0.28, f"{other:.2f}", ha="center", fontsize=10, color=TXT, fontweight="bold")
    if view:
        vv = g.loc[view, ("test_f1", "mean")]
        ax.plot(vv, i, "o", color="#eb6263", ms=12, zorder=3)
        ax.text(vv, i + 0.28, f"{vv:.2f}", ha="center", fontsize=10, color=TXT, fontweight="bold")
    ax.text(0.03, i, lab, va="center", fontsize=10.5, color=TXT, fontweight="bold" if hl else "normal")
# 직접 라벨 (범례 대신 맨 위 줄 점 위에)
top = len(rows) - 1
ax.text(old[old.exp == "exp3_lower_norm"].test_f1.mean(), top + 0.62, "같은 헬스장", ha="center", fontsize=9.5, color=TXT, fontweight="bold")
ax.text(g.loc["exp3_lower_norm", ("test_f1", "mean")], top + 0.62, "다른 헬스장", ha="center", fontsize=9.5, color=TXT, fontweight="bold")
ax.text(g.loc["exp7_view", ("test_f1", "mean")], 1 - 0.45, "뒤쪽 촬영", ha="center", fontsize=9.5, color=TXT, fontweight="bold")
ax.axvline(1 / 3, color="#ddd", ls="--", lw=1, zorder=0); ax.text(1 / 3, -0.75, "찍기 수준", ha="center", fontsize=8.5, color=TXT2)
ax.set_xlim(0, 0.85); ax.set_ylim(-0.9, len(rows) - 0.1); ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_xlabel("테스트 macro F1 (seed 3개 평균)")
ax.set_title("⑦ 같은 설정이라도 헬스장이 바뀌면 F1이 절반 가까이, 카메라 방향까지 바뀌면 찍기 수준 아래로", loc="left", color=TXT, fontsize=11.5)
fig.text(0.01, -0.04, "같은 헬스장 값은 12/12 데이터 구성(학습 조각이 조금 적음) 기준. 뒤쪽 촬영은 실험4 설정(실험7)", fontsize=9, color=TXT2)
plt.tight_layout(); plt.savefig(OUT / "fig7_generalization.png", dpi=150, bbox_inches="tight"); plt.close()
print("done")
