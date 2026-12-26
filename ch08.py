"""第8章 四角形要素：計算を手抜きすると、強くなり、そして壊れる

実行：python3 ch08.py
"""
import numpy as np
from fem import (assemble, solve, dofs, plane_stress,
                 grid, quad, quad_b)

E = 205000
D = plane_stress(E, 0.3)


def whole(X, Q, t=1, points=None):
    return assemble(2 * len(X), [
        (dofs(e), quad(X[e], D, t, points))
        for e in Q])


n = 4
X, Q = grid(n, n, lambda a, b: (100 * a, 100 * b))
edge = (X % 100 == 0).any(axis=1)
rng = np.random.default_rng(1)
X[~edge] += rng.uniform(-7, 7, X[~edge].shape)


x, y = X.T
want = np.column_stack([
    1e-3 * x + 4e-4 * y,
    8e-4 * x - 5e-4 * y]).ravel()
out = dofs(np.flatnonzero(edge))
fixed = {d: want[d] for d in out}
u, _ = solve(whole(X, Q), 0 * want, fixed)
print(f"内側の節点のずれ {abs(u - want).max():.0e} mm")


F = 0 * want
right = np.flatnonzero(x == 100)
F[2 * right] = 10000 / n
F[2 * right[[0, -1]]] /= 2
fixed = {2 * i: 0 for i in np.flatnonzero(x == 0)}
fixed[1] = 0
u, _ = solve(whole(X, Q), F, fixed)
sx = [(D @ quad_b(X[e], *c)[0] @ u[dofs(e)])[0]
      for e in Q for c in ((-0.5, -0.5), (0.5, 0.5))]
print("σx", round(min(sx), 6), round(max(sx), 6))


L, H, T, P = 100, 10, 10, 100
delta = P * L**3 / 3 / E / (T * H**3 / 12)


def bend(nx, ny, points=None):
    """四角形の片持ち梁。たわみが公式の何倍か"""
    X, Q = grid(nx, ny, lambda a, b: (L * a, H * b))
    F = np.zeros(2 * len(X))
    tip = np.flatnonzero(X[:, 0] == L)
    F[2 * tip + 1] = -P / ny
    F[2 * tip[[0, -1]] + 1] /= 2
    wall = dofs(np.flatnonzero(X[:, 0] == 0))
    u, _ = solve(whole(X, Q, T, points), F,
                 {d: 0 for d in wall})
    return -u[2 * tip + 1].mean() / delta


print("縦横とも細かく", [round(float(bend(10 * n, n)), 3)
                   for n in (1, 2, 4, 8)])
print("長さだけ細かく", [round(float(bend(n, 1)), 3)
                   for n in (10, 20, 40, 160)])


for nx in (2, 5, 10, 20, 40):
    a = L / nx / H                     # 要素の縦横の比
    guess = (1 - 0.3**2) / (1 + a**2 * (1 - 0.3) / 2)
    print(f"比 {a:4.2f}：計算 {bend(nx, 1):.3f} 倍  "
          f"予想 {guess:.3f} 倍")


D = plane_stress(E, 0)
print("ν = 0", [round(float(bend(n, 1)), 3)
                for n in (10, 20, 40, 160)])
D = plane_stress(E, 0.3)               # 元に戻す


for n in (2, 3, 4, 8):
    print(f"{n} 段：4 点 {bend(10 * n, n):.3f} 倍  "
          f"1 点 {bend(10 * n, n, 1):.3f} 倍  "
          f"予想 {1 / (1 - 1 / n**2):.3f} 倍")


for nx in (5, 10, 20):
    print(f"{nx:2}×4、要素の比 {40 / nx:.0f}："
          f"4 点 {bend(nx, 4):.3f} 倍  "
          f"1 点 {bend(nx, 4, 1):.3f} 倍")


print(f"1 段、1 点：{bend(10, 1, 1):.1e} 倍")


box = np.array([[0, 0], [10, 0], [10, 10], [0, 10]])
for points in (2, 1):
    w, V = np.linalg.eigh(quad(box, D, 1, points))
    print(f"ガウス点 {points**2} 個："
          f"力ゼロの形が {(w < 1).sum()} 個")


def poke(points, n=8):
    X, Q = grid(n, n, lambda a, b: (100 * a, 100 * b))
    F = np.zeros(2 * len(X))
    right = np.flatnonzero(X[:, 0] == 100)
    F[2 * right[n // 2]] = 10000
    left = dofs(np.flatnonzero(X[:, 0] == 0))
    u, R = solve(whole(X, Q, 1, points), F,
                 {d: 0 for d in left})
    s = [D @ quad_b(X[e], 0, 0)[0] @ u[dofs(e)]
         for e in Q]
    return X, Q, u, R, np.array(s)


for points in (2, 1):
    X, Q, u, R, s = poke(points)
    print(f"ガウス点 {points**2} 個  "
          f"反力 {R[0::2].sum():.3f}")
    right = u[0::2][X[:, 0] == 100]
    print("右の辺の動き（1/100 mm）")
    print(*(right * 100).round().astype(int))
    print("中央の列の σx（MPa）")
    print(*s[4::8, 0].round().astype(int))


for d in (0, 4, 6, 8):
    xy = box.astype(float)
    # 右上の角を押し込む
    xy[2] -= d
    J = [quad_b(xy, r, s)[1] for r in (-0.577, 0.577)
         for s in (-0.577, 0.577)]
    w = np.linalg.eigvalsh(quad(xy, D, 1))
    print(f"{d} mm：倍率の最小 {min(J):5.1f}  "
          f"固有値の最小 {w[0]:8.0f}")
