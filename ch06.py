"""第6章 三角形要素：反力が釣り合っても、要素は壊れている

実行：python3 ch06.py
"""
import numpy as np
from fem import (assemble, solve, dofs, plane_stress,
                 mises, tri_b, grid)

D = plane_stress(205000, 0.3)
B, A = tri_b(np.array([[0, 0], [4, 0], [0, 3]]))
print("面積", A)
print((B * 12).round(6) + 0)
w = np.linalg.eigvalsh(A * B.T @ D @ B)
print("固有値 ÷ 1000", (w / 1000).round(1) + 0)


def split(Q):
    """四角形を対角線で 2 つの三角形に切る"""
    return np.vstack([Q[:, :3], Q[:, [0, 2, 3]]])


n = 4
X, Q = grid(n, n, lambda a, b: (100 * a, 100 * b))
edge = (X % 100 == 0).any(axis=1)      # 外の辺
rng = np.random.default_rng(1)
X[~edge] += rng.uniform(-7, 7, X[~edge].shape)
T = split(Q)


def plate(X, T, t=1):
    parts = []
    for e in T:
        B, A = tri_b(X[e])
        parts.append((dofs(e), t * A * B.T @ D @ B))
    return assemble(2 * len(X), parts)


def stresses(X, T, u):
    return np.array([D @ tri_b(X[e])[0] @ u[dofs(e)]
                     for e in T])


def pull(X, T):
    """左を止め、右を合計 10000 N で引く"""
    F = np.zeros(2 * len(X))
    right = np.flatnonzero(X[:, 0] == 100)
    F[2 * right] = 10000 / n
    F[2 * right[[0, -1]]] /= 2         # 端の節点は半分
    left = np.flatnonzero(X[:, 0] == 0)
    fixed = {2 * i: 0 for i in left}
    fixed[2 * left[0] + 1] = 0
    return solve(plate(X, T), F, fixed)


u, R = pull(X, T)
s = stresses(X, T, u)
print("右の辺の伸び", u[0::2].max().round(6))
print("σx の最小と最大", s[:, 0].min().round(6),
      s[:, 0].max().round(6))
print("反力の合計", R[0::2].sum().round(6))


def linear(X):
    """一定のひずみ (1e-3, -5e-4, 1.2e-3) になる変位"""
    x, y = X.T
    u = 1e-3 * x + 4e-4 * y
    v = 8e-4 * x - 5e-4 * y
    return np.column_stack([u, v]).ravel()


def patch_test(X, T):
    """外の辺だけを動かして、いちばん大きい応力のずれを返す"""
    want = linear(X)
    out = np.flatnonzero((X % 100 == 0).any(axis=1))
    fixed = {d: want[d] for d in dofs(out)}
    u, R = solve(plate(X, T), 0 * want, fixed)
    s = stresses(X, T, u)
    return abs(s - D @ [1e-3, -5e-4, 1.2e-3]).max()


right = D @ [1e-3, -5e-4, 1.2e-3]
print("正しい応力", right.round(1))
print(f"いちばん大きいずれ {patch_test(X, T):.0e} MPa")


def reverse(X, T):
    T = T.copy()
    T[9] = T[9][::-1]
    return X, T


def double(X, T):
    return X, np.vstack([T, T[9]])


def detach(X, T):
    """三角形 9 番の、内側の節点を 1 つだけ離す"""
    T = T.copy()
    k = [i for i in range(3) if not edge[T[9, i]]][0]
    X = np.vstack([X, X[T[9, k]]])
    T[9, k] = len(X) - 1
    return X, T


for name, trick in (("元のまま", lambda X, T: (X, T)),
                    ("逆回り", reverse),
                    ("二重", double), ("離れ", detach)):
    X2, T2 = trick(X, T)
    u, R = pull(X2, T2)
    top = max(mises(s) for s in stresses(X2, T2, u))
    long = u[0::2][X2[:, 0] == 100].max()
    print(f"{patch_test(X2, T2):.0e} {top:4.0f}",
          f"{long:.4f} {R[0::2].sum():.1f}  {name}")


flip = T[:, ::-1]
u, R = pull(X, flip)
s = stresses(X, flip, u)
print("右の辺の動き", u[0::2][X[:, 0] == 100].round(4))
sx = s[:, 0]
print("σx", sx.min().round(3), sx.max().round(3))
print("反力の合計", R[0::2].sum().round(3))
print(f"パッチテスト {patch_test(X, flip):.0e}")
