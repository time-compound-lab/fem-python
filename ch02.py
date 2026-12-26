"""第2章 棒を切る：変位は合うのに、応力が合わない

実行：python3 ch02.py
"""
import numpy as np
from fem import assemble, solve

E = 205000          # MPa（鋼）
one = np.array([[1, -1], [-1, 1]])


def pull(L, A, F):
    """棒を左から順につなぐ。左端を止め、節点の力 F で引く"""
    parts = [([i, i + 1], E * a / l * one)
             for i, (l, a) in enumerate(zip(L, A))]
    u, R = solve(assemble(len(F), parts), F, {0: 0})
    s = E * np.diff(u) / np.array(L)   # 要素ごとの応力
    return u, s, R


F = np.array([0, 0, 20000])
u, s, R = pull([300, 200], [400, 100], F)
print("変位(mm)", u.round(4))
print("応力(MPa)", s.round(2), "反力(N)", R[0].round(3))


A0, A1, L, P = 400, 100, 1000, 20000
exact = P * L / E / (A0 - A1) * np.log(A0 / A1)


def taper(n):
    x = (np.arange(n) + 0.5) / n          # 要素の真ん中
    F = np.zeros(n + 1)
    F[-1] = P
    A = A0 + (A1 - A0) * x
    u, s, R = pull(np.full(n, L / n), A, F)
    return u[-1], s[-1]


print(" n 伸び(mm)  誤差  応力(MPa) 誤差")
for n in (1, 2, 4, 8, 16, 32):
    d, s = taper(n)
    print(f"{n:2} {d:7.5f} {d / exact - 1:7.2%}",
          f"{s:6.1f} {s / 200 - 1:6.1%}")


d8, d16 = taper(8)[0], taper(16)[0]
guess = (4 * d16 - d8) / 3
print(f"8 本と 16 本から {guess:.6f} "
      f"誤差 {guess / exact - 1:.4%}")
for n in (32, 64, 100):
    print(f"{n:3} 本の計算    {taper(n)[0]:.6f} "
          f"誤差 {taper(n)[0] / exact - 1:.4%}")


print(f"{taper(50)[0] / exact - 1:.4%}")


A, w = 100, 20
free_end = w * L**2 / (2 * E * A)      # 右端の変位の公式
print(f"公式 {free_end:.6f} mm")
for n in (1, 2, 4):
    F = np.full(n + 1, w * L / n)
    F[0] = F[-1] = w * L / n / 2
    u, s, R = pull([L / n] * n, [A] * n, F)
    print(f"{n} 本：{u[-1]:.6f} mm  応力", s.round(1))
