# 논문(Altman & Davis 2012) 방식 착지 각도: 착지 순간 발 각도 - 발이 평평할 때 각도, 8도 초과 리어풋 / -1.6도 미만 포어풋
import numpy as np, json
from scipy.ndimage import percentile_filter
TOL = 0.06
CLS = ["forefoot", "midfoot", "rearfoot"]
SEGS = {"14k": [("rearfoot", 3, 29), ("midfoot", 35, 75), ("forefoot", 81, 116)],
        "9k": [("rearfoot", 1, 34), ("midfoot", 40, 97), ("forefoot", 103, 143)],
        "test": [("rearfoot", 0, 60)]}

def contacts(path):
    z = np.load(path); img, fps = z["img"], float(z["fps"])
    idx = np.arange(len(img)); ok = ~np.isnan(img[:, 30, 1])
    hx, hy, tx, ty = [np.interp(idx, idx[ok], img[ok, j, k]) for j, k in [(30, 0), (30, 1), (32, 0), (32, 1)]]
    ang = np.degrees(np.arctan2(hy - ty, tx - hx))
    flen = np.median(np.hypot(tx - hx, ty - hy))
    ground = percentile_filter(np.fmax(hy, ty), 95, size=int(fps * 3))
    near_h, near_t = hy > ground - TOL * flen, ty > ground - TOL * flen
    flat_off = np.median(ang[near_h & near_t])               # 발이 평평하게 닿아 있을 때 각도 = 보정값
    stance = near_h | near_t
    air = np.fmax(hy, ty) < ground - 0.25 * flen             # 발이 확실히 떠 있는 프레임 (발 길이의 1/4 이상)
    # 착지 = 발이 확실히 떠 있었다가 처음 바닥에 닿는 프레임 (접지 중 노이즈로 생기는 가짜 착지 제거)
    out, airborne = [], False
    for i in range(1, len(stance)):
        if air[i]: airborne = True
        if airborne and stance[i] and (not out or i / fps - out[-1][0] > 0.4):   # 같은 발 착지는 0.4초 이상 간격 (한 걸음 두 번 세기 방지)
            j = i
            while j < len(stance) and not air[j]: j += 1
            first = "heel" if near_h[i] and not near_t[i] else ("toe" if near_t[i] and not near_h[i] else "both")
            out.append((i / fps, ang[i] - flat_off, (j - i) / fps, first, i))
            airborne = False
    return out, flat_off, flen, fps

def altman(f):
    return "rearfoot" if f > 8.0 else ("forefoot" if f < -1.6 else "midfoot")

if __name__ == "__main__":
    res = {}
    for key, path in [("14k", "f60_14k.npz"), ("9k", "f60_9k.npz"), ("test", "f60_test.npz")]:
        c, off, flen, fps = contacts(path)
        print(f"[{key}] fps {fps:.1f}, 발 길이 {flen:.0f}px, 평평할 때 각도 {off:.1f}°, 착지 {len(c)}회")
        for lab, a, b in SEGS[key]:
            s = [x for x in c if a <= x[0] < b]; F = np.array([x[1] for x in s])
            A = [altman(v) for v in F]; first = [x[3] for x in s]
            print(f"  {lab:9s} n={len(s):3d}  FSA 중앙값 {np.median(F):5.1f}°  논문기준 ->",
                  {k: A.count(k) for k in ["rearfoot", "midfoot", "forefoot"]}, " 먼저 닿은 쪽", {k: first.count(k) for k in ["heel", "both", "toe"]})
        res[key] = [[float(x[0]), float(x[1]), float(x[2]), x[3], int(x[4])] for x in c]
    json.dump(res, open("fsa60.json", "w"))
