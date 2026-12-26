"""第9章 8 節点の要素と、公開の検証問題

実行：python3 ch09.py
"""
import numpy as np
from fem import (assemble, solve, dofs, plane_stress,
                 grid, grid8, tri_b, quad, quad_b,
                 shape)

r, s, h = 0.3, -0.7, 1e-6
N, dN = shape(8, r, s)
dr = shape(8, r + h, s)[0] - shape(8, r - h, s)[0]
ds = shape(8, r, s + h)[0] - shape(8, r, s - h)[0]
gap = dN - np.array([dr, ds]) / 2 / h
print("足すと", N.sum().round(12))
print(f"微分のずれ {abs(gap).max():.0e}")


def side_load(X, Q, traction):
    """要素 Q の右の辺（r = 1）にかかる力を、節点に配る"""
    F = np.zeros(2 * len(X))
    g, w = np.polynomial.legendre.leggauss(3)
    for e in Q:
        for s, ws in zip(g, w):
            N, dN = shape(len(e), 1, s)
            fx, fy = traction(*(dN[1] @ X[e]))
            F[2 * e] += N * fx * ws
            F[2 * e + 1] += N * fy * ws
    return F


X, Q = grid8(1, 1)
F = side_load(X, Q, lambda tx, ty: (6 * ty, 0))
print("右の辺の節点の力", F[0::2][X[:, 0] == 1].round(6))


def mesh(kind, nx, ny, f):
    """節点、要素、右の端の列の要素"""
    X, Q = (grid8 if kind == 8 else grid)(nx, ny, f)
    return X, Q, Q[nx - 1::nx]


def stiffness(kind, X, Q, D, t):
    if kind == 3:
        T = np.vstack([Q[:, :3], Q[:, [0, 2, 3]]])
        ks = [(tri_b(X[e]), e) for e in T]
        parts = [(dofs(e), t * A * B.T @ D @ B)
                 for (B, A), e in ks]
    else:
        parts = [(dofs(e), quad(X[e], D, t))
                 for e in Q]
    return assemble(2 * len(X), parts)


def cook(kind, n):
    X, Q, right = mesh(kind, n, n, lambda a, b: (
        48 * a, 44 * a + b * (44 - 28 * a)))
    F = side_load(X, right, lambda tx, ty: (0, ty/16))
    D = plane_stress(1, 1 / 3)
    K = stiffness(kind, X, Q, D, 1)
    wall = dofs(np.flatnonzero(X[:, 0] == 0))
    u, _ = solve(K, F, {d: 0 for d in wall})
    mid = np.isclose(X, [48, 52]).all(axis=1)
    return u[1::2][mid][0]


print("  n   三角形   4 節点   8 節点")
for n in (2, 4, 8, 16, 32, 64):
    v = [f"{cook(k, n):8.2f}" for k in (3, 4, 8)]
    print(f"{n:3}", *v)


def le1(kind, n):
    """要素の数と、点 D の σy（MPa）"""
    def place(a, b):
        q = b * np.pi / 2
        c, s = np.cos(q), np.sin(q)
        return c * (2 + 1.25 * a), s * (1 + 1.75 * a)

    X, Q, outer = mesh(kind, n, 2 * n, place)
    # cos 90° を 0 にそろえる
    X = X.round(12)
    D, t = plane_stress(210000, 0.3), 0.1
    F = side_load(X, outer, lambda tx, ty: (
        10 * t * ty, -10 * t * tx))    # 縁に直角、外向き
    left = np.flatnonzero(X[:, 0] == 0)
    low = np.flatnonzero(X[:, 1] == 0)
    fixed = {d: 0 for d in (*2 * left, *2 * low + 1)}
    K = stiffness(kind, X, Q, D, t)
    u, _ = solve(K, F, fixed)
    # 点 D は最初の要素の角
    e = Q[0]
    B = quad_b(X[e], -1, -1)[0]
    return len(Q), (D @ B @ u[dofs(e)])[1]


for kind in (4, 8):
    print(kind, "節点")
    for n in (2, 4, 6, 8, 16, 32):
        count, s = le1(kind, n)
        print(f"{count:6} 個：{s:.2f} MPa",
              f"（誤差 {s / 92.7 - 1:+.1%}）")
