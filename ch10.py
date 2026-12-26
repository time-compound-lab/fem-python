"""第10章 穴あき板：穴を広げると、応力が下がる

実行：python3 ch10.py
"""
import numpy as np
from fem import (assemble, solve, dofs, plane_stress,
                 grid, quad, quad_b)

D = plane_stress(205000, 0.3)
LOAD = 100                             # 離れた所の応力


def hole(n, rx=10, ry=10, W=100, power=2,
         extra=False):
    """穴あき板の 4 分の 1（n×n 要素、厚さ 1、長さ 3W）"""
    w, h = W / 2, 1.5 * W

    def place(a, b):
        q = b * np.pi / 2
        x0, y0 = rx * np.cos(q), ry * np.sin(q)
        x1 = min(1, 2 - 2 * b) * h
        y1 = min(1, 2 * b) * w
        g = a**power                   # 穴のそばを細かく
        return x0 + (x1 - x0) * g, y0 + (y1 - y0) * g

    X, Q = grid(n, n, place)
    X = X.round(9)
    K = assemble(2 * len(X), [
        (dofs(e), quad(X[e], D, 1)) for e in Q])
    F = np.zeros(2 * len(X))
    end = np.flatnonzero(X[:, 0] == h)
    end = end[np.argsort(X[end, 1])]
    for i, j in zip(end, end[1:]):     # 一様な引っ張り
        c = X[j, 1] - X[i, 1]
        F[[2 * i, 2 * j]] += LOAD * c / 2
    # 縦の切り口
    side = np.flatnonzero(X[:, 0] == 0)
    # 横の切り口
    low = np.flatnonzero(X[:, 1] == 0)
    fixed = {d: 0 for d in (*2 * side, *2 * low + 1)}
    # 10.4 節のいたずら
    if extra:
        fixed |= {d: 0 for d in 2 * side + 1}
    u, R = solve(K, F, fixed)
    return X, Q, u, R


def at(X, Q, u, e, r, s):
    """要素 e の点 (r, s) の応力 (σx, σy, τ)"""
    e = Q[e]
    return D @ quad_b(X[e], r, s)[0] @ u[dofs(e)]


def peak(n, **k):
    """縁の角で読んだ Kt と、要素のまん中で読んだ Kt"""
    X, Q, u, _ = hole(n, **k)
    e = (n - 1) * n
    return (at(X, Q, u, e, -1, 1)[0] / LOAD,
            at(X, Q, u, e, 0, 0)[0] / LOAD)


for n in (4, 8, 16, 32, 64):
    a, b = peak(n)
    print(f"{n:2}×{n:2}：縁の角 {a:.3f}",
          f"要素の中 {b:.3f}")


for W in (40, 50, 100, 200, 400):
    q = 20 / W
    book = (2 + (1 - q)**3) / (1 - q)
    k = peak(32, W=W)[0]
    print(f"d/W = {q:.2f}：計算 {k:.3f}  "
          f"式 {book:.3f}")


n = 32
X, Q, u, R = hole(n, W=400)
for i in (0, 3, 6, 9, 12, 21):
    e = (n - 1) * n + i
    y = X[Q[e][3], 1]
    s = at(X, Q, u, e, -1, 1)[0] / LOAD
    k = (10 / y)**2
    book = 1 + k / 2 + 1.5 * k**2
    print(f"y = {y:5.1f} mm：{s:.3f}  理論 {book:.3f}")
print("縁の、荷重の側の σy ÷ 荷重",
      f"{at(X, Q, u, 0, -1, -1)[1] / LOAD:.3f}")


X, Q, u, R = hole(32, extra=True)
print("反力の合計", R[0::2].sum().round(3),
      " 荷重", LOAD * 50)
print("Kt", round(peak(32, extra=True)[0], 3))


for m in (16, 32, 64, 128):
    print(f"{m:3}×{m:3}："
          f"{peak(m, extra=True)[0]:.2f}")


for extra in (False, True):
    X, Q, u, R = hole(32, extra=extra)
    side = np.flatnonzero(X[:, 0] == 0)
    up = R[2 * side + 1]
    print("間違い" if extra else "正しい",
          f"切り口に沿う反力 {abs(up).max():.1f} N")


for W in (400, 100, 50, 40):
    q = 20 / W
    k = peak(32, W=W)[0]
    print(f"d/W = {q:.2f}：総断面 {k:.2f}  "
          f"純断面 {k * (1 - q):.2f}")


for rx in (5, 10, 15, 20, 30):
    print(f"横の半径 {rx:2} mm：計算 "
          f"{peak(32, rx=rx)[0]:.2f}  "
          f"広い板の式 {1 + 20 / rx:.2f}")
