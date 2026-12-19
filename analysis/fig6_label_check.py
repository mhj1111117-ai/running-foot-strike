import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fsa60 import SEGS, altman
plt.rcParams.update({"font.family": ["Malgun Gothic"], "axes.unicode_minus": False, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999"})
COL = {"forefoot": "#257de0", "midfoot": "#f47230", "rearfoot": "#00b894"}
KO = {"forefoot": "포어풋", "midfoot": "미드풋", "rearfoot": "리어풋"}
C = json.load(open("fsa60.json")); rng = np.random.default_rng(0)
fig, ax = plt.subplots(figsize=(12, 5.6))
ax.axhspan(8, 42, color=COL["rearfoot"], alpha=0.07); ax.axhspan(-1.6, 8, color=COL["midfoot"], alpha=0.09); ax.axhspan(-42, -1.6, color=COL["forefoot"], alpha=0.07)
for y, t in [(30, "논문 기준 리어풋 (8° 초과)"), (3.2, "논문 기준 미드풋"), (-30, "논문 기준 포어풋 (-1.6° 미만)")]:
    ax.text(10.35, y, t, fontsize=10, color="#444", va="center")
x = 0; ticks = []
for key, name in [("14k", "14 km/h"), ("9k", "9 km/h"), ("test", "테스트.MOV")]:
    start = x
    for lab, a, b in SEGS[key]:
        F = np.array([v[1] for v in C[key] if a <= v[0] < b]); F = F[np.abs(F) <= 40]
        ax.scatter(x + rng.uniform(-0.22, 0.22, len(F)), F, s=16, color=COL[lab], alpha=0.6, linewidths=0)
        ax.plot([x - 0.32, x + 0.32], [np.median(F)] * 2, color="#191919", lw=2.2)
        A = [altman(v) for v in F]; same = A.count(lab) / len(A)
        ax.text(x, 43.5, f"일치 {same:.0%}", ha="center", fontsize=10, color="#191919", fontweight="bold")
        ticks.append((x, f"내 라벨\n{KO[lab]}"))
        x += 1
    ax.text((start + x - 1) / 2, -55, name, ha="center", fontsize=12, fontweight="bold")
    x += 0.8
ax.set_xticks([t[0] for t in ticks]); ax.set_xticklabels([t[1] for t in ticks], fontsize=10)
ax.set_ylim(-42, 47); ax.set_xlim(-0.6, 10.3)
ax.set_ylabel("보정한 착지 각도 FSA (°)\n착지 순간 - 발이 평평할 때", fontsize=10)
ax.set_title("내 라벨 vs 논문 기준(Altman & Davis 2012): 점 = 착지 1회 (60fps), 선 = 중앙값", loc="left", fontsize=12)
plt.tight_layout(); plt.subplots_adjust(bottom=0.17, right=0.83)
plt.savefig("../results/figures/fig6_label_check.png", dpi=150, bbox_inches="tight")
