"""第3章 トラス：手計算と、最後の桁まで合わせる

実行：python3 ch03.py
"""
import numpy as np
from fem import assemble, solve, dofs, bar

E = 205000
X = np.array([[0, 0], [3, 0], [6, 0], [9, 0], [12, 0],
              [3, 4], [6, 4], [9, 4]]) * 1000.0  # mm
bars = [
    # 下の弦
    (0, 1), (1, 2), (2, 3), (3, 4),
    # 上の弦
    (5, 6), (6, 7),
    # 斜め
    (0, 5), (5, 2), (2, 7), (7, 4),
    # 縦
    (1, 5), (2, 6), (3, 7)]


load = np.zeros(16)
# 節点 1, 2, 3 の縦
load[[3, 5, 7]] = -10000
# 左はピン、右は縦だけ
pins = {0: 0, 1: 0, 9: 0}


def truss(bars, A, F=load, X=X, fixed=pins):
    """変位、反力、棒ごとの力（引っ張りが正）を返す"""
    parts = [(dofs(b), bar(E * a, X[b[0]], X[b[1]]))
             for b, a in zip(bars, A)]
    u, R = solve(assemble(len(F), parts), F, fixed)
    N = []
    for (a, b), area in zip(bars, A):
        d = X[b] - X[a]
        L = np.hypot(*d)
        ua, ub = u[dofs([a])], u[dofs([b])]
        N.append(E * area / L * (d / L @ (ub - ua)))
    return u, R, np.array(N)


A = [1000] * len(bars)
u, R, N = truss(bars, A)
print("反力", R[[0, 1, 9]].round(3) + 0)
for b, n in zip(bars, N):
    print(b, f"{n:10.3f} N")


A2 = [10000 if i in (6, 7, 8, 9) else 1000
      for i in range(13)]
_, _, N2 = truss(bars, A2)
print("変わった力の最大", f"{abs(N2 - N).max():.6f} N")


top = 1000.0 * np.array(
    [[-1, 1], [0, 1], [1, 1], [0, 0]])
hang = np.zeros(8)
hang[7] = -10000


def three(r):
    """まん中の棒を r 倍太くしたときの、棒 3 本の力"""
    return truss([(0, 3), (1, 3), (2, 3)],
                 [100, 100 * r, 100], hang, top,
                 {i: 0 for i in range(6)})[2]


for r in (1, 2, 4, 8):
    n = three(r)[1]
    theory = 10000 * r / (r + 2 * 0.5**1.5)
    print(f"{r} 倍：力 {n:8.2f} N（公式 {theory:8.2f}）",
          f"応力 {n / 100 / r:5.2f} MPa")


before = three(1)[1] / 100
after = three(2.7071)[1] / 270.71
print(f"{after / before:.4f} 倍")


less = [b for b in bars if b != (5, 2)]
u, R, N = truss(less, [1000] * 12)
print("変位の最大", f"{abs(u).max():.1e} mm")
print("反力の合計", round(R[[1, 9]].sum()), "N")


def loose(bars):
    """力ゼロで動ける形を返す（列ごとに 1 つ）"""
    parts = [(dofs([a, b]), bar(E * 1000, X[a], X[b]))
             for a, b in bars]
    free = [i for i in range(16) if i not in pins]
    K = assemble(16, parts)[free][:, free].toarray()
    w, V = np.linalg.eigh(K)
    U = np.zeros((16, 13))
    U[free] = V
    return U[:, w < w.max() * 1e-12]


moved = less + [(6, 3)]
for name, b in (("元の橋", bars), ("1 本外す", less),
                ("付け替える", moved)):
    print(f"{name}：棒 {len(b)} 本、",
          f"動ける形 {loose(b).shape[1]} 個", sep="")


I = 1000**2 / (4 * np.pi)
for b, n in zip(bars, truss(bars, A)[2]):
    if n < -1:
        L = np.hypot(*(X[b[1]] - X[b[0]]))
        limit = np.pi**2 * E * I / L**2
        print(b, f"圧縮 {-n:.0f} N／座屈 {limit:.0f} N")
