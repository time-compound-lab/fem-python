"""第12章 解析報告書 5 通を採点する

実行：python3 ch12.py
"""
import numpy as np
from fem import (assemble, solve, dofs, plane_stress,
                 grid, tri_b, quad, quad_b)

E = 205000
D = plane_stress(E, 0.3)

theory = 500 * 200**3 / 3 / E / (10 * 20**3 / 12)


def arm(nx, ny):
    """3 節点の三角形で解いた、先端のたわみ"""
    X, Q = grid(nx, ny, lambda a, b: (200*a, 20*b))
    parts = []
    for e in np.vstack([Q[:, :3], Q[:, [0, 2, 3]]]):
        B, A = tri_b(X[e])
        parts.append((dofs(e), 10 * A * B.T @ D @ B))
    F = np.zeros(2 * len(X))
    tip = np.flatnonzero(X[:, 0] == 200)
    F[2 * tip + 1] = -500 / ny
    F[2 * tip[[0, -1]] + 1] /= 2
    wall = dofs(np.flatnonzero(X[:, 0] == 0))
    u, _ = solve(assemble(len(F), parts), F,
                 {d: 0 for d in wall})
    return -u[2 * tip + 1].mean()


for nx in (40, 80, 160):
    print(f"報告書の {nx}×1：{arm(nx, 1):.3f} mm")
print(f"手計算 {theory:.3f} mm、",
      f"120×12 なら {arm(120, 12):.3f} mm", sep="")


def strip(E, share):
    """24×8 の帯板。右端の節点の力 share を受け取って解く"""
    X, Q = grid(24, 8, lambda a, b: (300*a, 100*b))
    D = plane_stress(E, 0.3)
    K = assemble(2 * len(X), [
        (dofs(e), quad(X[e], D, 2)) for e in Q])
    F = np.zeros(2 * len(X))
    F[2 * np.flatnonzero(X[:, 0] == 300)] = share
    left = np.flatnonzero(X[:, 0] == 0)
    fixed = {2 * i: 0 for i in left}
    fixed[1] = 0
    u, R = solve(K, F, fixed)
    e = Q[4 * 24 + 12]                 # 板の中央の要素
    s = D @ quad_b(X[e], 0, 0)[0] @ u[dofs(e)]
    return R[0::2].sum(), s[0], u[0::2].max()


half = np.array([1, 2, 2, 2, 2, 2, 2, 2, 1]) * 1250
for E1 in (205, 205000):
    R, s, d = strip(E1, half)
    print(f"E = {E1}：反力 {R:.0f} N  応力 {s:.1f} MPa",
          f"伸び {d:.4g} mm")


R, s, d = strip(205000, 2500)
print(f"反力 {R:.0f} N  応力 {s:.1f} MPa",
      f"伸び {d:.3f} mm")


v = (247.7, 257.2, 259.9)
q = (v[2] - v[1]) / (v[1] - v[0])
goal = v[2] + (v[2] - v[1]) * q / (1 - q)
print(f"q = {q:.2f}、行き先 {goal:.0f} MPa")
print("ヘイウッドの式", 60 * (2 + 0.5**3) / 0.5, "MPa")
