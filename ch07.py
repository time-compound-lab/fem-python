"""第7章 三角形で梁を曲げる：「収束した」のに、3 分の 1

実行：python3 ch07.py
"""
import numpy as np
from fem import (assemble, solve, dofs, plane_stress,
                 tri_b, grid)

E, L, H, t, P = 205000, 100, 10, 10, 100
delta = P * L**3 / 3 / E / (t * H**3 / 12)
D = plane_stress(E, 0.3)


def bend(nx, ny, D=D):
    """三角形の片持ち梁。たわみ（公式の何倍か）と σx"""
    X, Q = grid(nx, ny, lambda a, b: (L * a, H * b))
    T = np.vstack([Q[:, :3], Q[:, [0, 2, 3]]])
    Bs = [tri_b(X[e]) for e in T]
    parts = [(dofs(e), t * A * B.T @ D @ B)
             for e, (B, A) in zip(T, Bs)]
    F = np.zeros(2 * len(X))
    tip = np.flatnonzero(X[:, 0] == L)
    F[2 * tip + 1] = -P / ny
    F[2 * tip[[0, -1]] + 1] /= 2       # 上下の端は半分
    wall = dofs(np.flatnonzero(X[:, 0] == 0))
    u, R = solve(assemble(len(F), parts), F,
                 {d: 0 for d in wall})
    s = [(D @ B @ u[dofs(e)])[0]
         for e, (B, A) in zip(T, Bs)]
    return -u[2 * tip + 1].mean() / delta, max(s)


for n in (1, 2, 4, 8, 16):
    r, s = bend(10 * n, n)
    print(f"{10 * n:3}×{n:2}：たわみ {r:.4f} 倍",
          f"σx の最大 {s:.1f} MPa")


runs = []
for nx in (10, 20, 40, 80, 160):
    r, s = bend(nx, 1)
    note = ""
    if runs:
        note = f"前との差 {r / runs[-1] - 1:.1%}"
    runs.append(r)
    print(f"{nx:3}×1：たわみ {r:.4f} 倍、",
          f"σx の最大 {s:.1f} MPa  {note}", sep="")


c = 3 / (1 - 0.3**2) - 1
print(f"c = {c:.3f}")
for m in (1, 2, 3, 4, 6, 8):
    r, _ = bend(160, m)
    print(f"{m} 段：計算 {r:.3f} 倍  "
          f"予想 {1 / (1 + c / m**2):.3f} 倍")


r, s = bend(160, 2)
print(f"2 段のまま {r:.3f} 倍、",
      f"掛け戻すと {r * (1 + c / 4):.3f} 倍", sep="")


def plane_strain(E, nu):
    return E / (1 + nu) / (1 - 2 * nu) * np.array([
        [1 - nu, nu, 0], [nu, 1 - nu, 0],
        [0, 0, (1 - 2 * nu) / 2]])


for nu in (0.3, 0.45, 0.49, 0.499, 0.4999):
    r, _ = bend(80, 8, plane_strain(E, nu))
    print(f"ν = {nu}: 公式の {r / (1 - nu**2):.3f} 倍")
