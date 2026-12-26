"""第11章 最大応力は、いくらにでもできる

実行：python3 ch11.py
"""
import numpy as np
from fem import (assemble, solve, plane_stress, mises,
                 dofs, quad, quad_b, grid)

E, nu, t, P = 205000, 0.3, 10, 3000   # MPa, -, mm, N
D = plane_stress(E, nu)


def bracket(X, Q):
    """上端を固定し、右端に下向き P をかけて解く"""
    parts = [(dofs(q), quad(X[q], D, t)) for q in Q]
    K = assemble(2 * len(X), parts)
    F = np.zeros(2 * len(X))
    right = np.flatnonzero(np.isclose(X[:, 0], 100))
    right = right[np.argsort(X[right, 1])]
    for a, b in zip(right, right[1:]):
        # 辺 a-b が受け持つ力を、両端に半分ずつ
        share = P * (X[b, 1] - X[a, 1]) / 50
        F[[2 * a + 1, 2 * b + 1]] -= share / 2
    top = np.flatnonzero(np.isclose(X[:, 1], 100))
    u, R = solve(K, F, {d: 0 for d in dofs(top)})
    return u, R, F


def sharp(h):
    """一辺 h の正方形で、L 形の金具を切る"""
    n = round(100 / h)
    X, Q = grid(n, n, lambda a, b: (100 * a, 100 * b))
    x, y = X[Q].mean(axis=1).T        # 要素の真ん中
    Q = Q[(x < 50) | (y < 50)]
    used, Q = np.unique(Q, return_inverse=True)
    return X[used], Q.reshape(-1, 4)


def stress(X, Q, u):
    """要素の真ん中でのミーゼス応力"""
    return np.array([
        mises(D @ quad_b(X[q], 0, 0)[0] @ u[dofs(q)])
        for q in Q])


print("h(mm) 要素 反力(N) たわみ(mm) 応力(MPa)")
top, drop = [], []
for h in (10, 5, 2.5, 1.25, 0.625, 0.3125):
    X, Q = sharp(h)
    u, R, F = bracket(X, Q)
    top.append(stress(X, Q, u).max())
    drop.append(-u[1::2].min())
    print(f"{h:6} {len(Q):5} {R[1::2].sum():6.1f}",
          f"{drop[-1]:7.5f} {top[-1]:5.1f}")


print([f"{b / a:.3f}" for a, b in zip(top, top[1:])])


from scipy.optimize import brentq


def exponent(degrees):
    """角の角度 → λ（180 度より大きい角に使う）"""
    a = np.radians(degrees)
    def f(x):
        return np.sin(x * a) + x * np.sin(a)
    return brentq(f, 0.3, 0.9999)


print("角度   λ       目を半分にすると")
for deg in (190, 210, 240, 270, 300, 330, 359.9):
    lam = exponent(deg)
    up = 2 ** (1 - lam)
    print(f"{deg:5} {lam:.4f}  {up:.3f} 倍")


def order(target):
    """最大応力がほぼ target になる要素の大きさを返す"""
    h = 1.25 * (top[3] / target) ** (
        1 / (1 - exponent(270)))
    # 50 mm を割り切る
    return 50 / round(50 / h)


print("注文  一辺(mm)  結果")
for target in (60, 100, 150, 200):
    h = order(target)
    X, Q = sharp(h)
    u, R, F = bracket(X, Q)
    print(f"{target:4} {h:9.3f}",
          f"{stress(X, Q, u).max():6.1f}")


def fillet(R, n):
    """角に半径 R の丸みを付けた金具を、10n×5n に切る"""
    def f(a, b):
        # 1 までが丸み、先は直線
        c = abs(4 * a - 2)
        far = (50 - R) * max(c - 1, 0) ** 1.5
        turn = np.radians(45 * (1 + min(c, 1)))
        inner = np.array([
            50 + R - R * np.cos(turn) + far,
            50 + R - R * np.sin(turn)])
        outer = np.array([
            (50 + R) * min(c, 1) + far, 0])
        p = inner + (outer - inner) * (1 - b) ** 1.5
        return p if a > 0.5 else p[::-1]
    return grid(10 * n, 5 * n, f)


def surface(X, Q, u, n):
    """内側の縁に沿ったミーゼス応力の最大（10n 要素ぶん）"""
    return max(
        mises(D @ quad_b(X[q], 0, 1)[0] @ u[dofs(q)])
        for q in Q[-10 * n:])


found = {}
print("R(mm)  最大応力(MPa)。右へ行くほど細かい")
for R in (10, 5, 2.5, 1.25):
    found[R] = []
    for n in (1, 2, 4, 8, 16):
        X, Q = fillet(R, n)
        u, _, F = bracket(X, Q)
        found[R].append(surface(X, Q, u, n))
    print(f"{R:4}", *(f"{s:5.1f}" for s in found[R]))


end = [found[R][-1] for R in (10, 5, 2.5, 1.25)]
print([f"{b / a:.3f}" for a, b in zip(end, end[1:])])


def judge(name, v1, v2, v3):
    q = (v3 - v2) / (v2 - v1)
    if q < 0:
        print(f"{name}：q = {q:.2f} まだ判断できない")
    elif q < 0.9:
        goal = v3 + (v3 - v2) * q / (1 - q)
        print(f"{name}：q = {q:.2f}",
              f"行き先は {goal:.4g}")
    else:
        print(f"{name}：q = {q:.2f} 行き先が見えない")


judge("尖った角の応力", *top[2:5])
judge("尖った角の金具のたわみ", *drop[2:5])
for R in found:
    judge(f"丸み {R} mm の応力", *found[R][-3:])


judge("丸み 1.25 mm（粗い目）", *found[1.25][:3])
judge("丸み 1.25 mm（細かい目）", *found[1.25][-3:])
print([round(s) for s in found[1.25]])


judge("1 段の梁", 0.3034, 0.3082, 0.3094)
judge("LE1 の 32〜512 個", 89.64, 94.00, 94.64)
judge("LE1 の 128〜2048 個", 94.00, 94.64, 94.09)


push, sink = [], []
for n in (10, 20, 40, 80, 160):
    X, Q = grid(n, n, lambda a, b: (100 * a, 100 * b))
    parts = [(dofs(q), quad(X[q], D, t)) for q in Q]
    K = assemble(2 * len(X), parts)
    F = np.zeros(2 * len(X))
    p = n * (n + 1) + n // 2          # 上の辺の真ん中
    F[2 * p + 1] = -P
    bottom = np.flatnonzero(X[:, 1] == 0)
    u, R = solve(K, F, {d: 0 for d in dofs(bottom)})
    push.append(stress(X, Q, u).max())
    sink.append(-u[2 * p + 1])
    print(f"{n:4} 分割 {push[-1]:7.1f} MPa",
          f"{sink[-1]:.5f} mm")
judge("押した点の応力", *push[-3:])
judge("押した点の沈み", *sink[-3:])


near = []
for h in (5, 2.5, 1.25, 0.625, 0.3125):
    X, Q = sharp(h)
    u, R, F = bracket(X, Q)
    away = X[Q].mean(axis=1) - [50, 100]
    near.append(stress(X, Q, u)[
        np.argmin(np.hypot(*away.T))])
print([f"{s:.0f}" for s in near], "MPa")
judge("固定した端の角", *near[-3:])


def edge(h):
    """高さ 80 mm の断面の、内側の縁での縦の応力"""
    X, Q = sharp(h)
    u, R, F = bracket(X, Q)
    for q in Q:
        if np.allclose(X[q[2]], [50, 80]):
            B = quad_b(X[q], 1, 1)[0]
            return (D @ B @ u[dofs(q)])[1]


for h in (5, 2.5, 1.25, 0.625):
    print(f"{h:6} mm  {edge(h):.2f} MPa")
