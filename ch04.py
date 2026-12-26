"""第4章 梁：たわみは合い、モーメントは外れる

実行：python3 ch04.py
"""
import numpy as np

# 断面を、高さ 1 mm の帯 100 本に切る
y = np.arange(100) - 49.5
print("I   ", (y**2 * 50).sum())
print("公式", round(50 * 100**3 / 12, 1))
# 長さを 1 mm ずつに切り、曲率を 2 回足す
x = np.arange(2000) + 0.5
EI = 205000 * 50 * 100**3 / 12
kappa = 1000 * (2000 - x) / EI
slope = kappa.cumsum()
print(f"たわみ {slope.sum():.3f} mm")


import numpy as np
from fem import assemble, solve, beam

L = 700.0
total = 0
for g in (-1, 1):
    s = (1 + g / np.sqrt(3)) / 2       # 2 点のガウス積分
    B = np.array([[
        12 * s - 6, L * (6 * s - 4),
        6 - 12 * s, L * (6 * s - 2)]]) / L**2
    total = total + B.T @ B * L / 2
gap = abs(total / beam(1, L) - 1).max()
print(f"いちばん大きいずれ {gap:.0e}")


E, b, h = 205000, 50, 100
EI = E * b * h**3 / 12
L, P = 2000, 1000


def cantilever(n, F):
    """長さ L を n 等分。左端のたわみと傾きを止める"""
    k = beam(EI, L / n)
    parts = [(np.arange(4) + 2 * i, k)
             for i in range(n)]
    K = assemble(2 * n + 2, parts)
    return solve(K, F, {0: 0, 1: 0})


u, R = cantilever(1, np.array([0, 0, -P, 0]))
print(f"先端のたわみ {u[2]:.6f} mm",
      f"（公式 {-P * L**3 / 3 / EI:.6f}）")
print(f"壁の力 {R[0]:.1f} N、",
      f"モーメント {R[1]:.0f} N·mm")


w = 5
# 公式のたわみ
tip = w * L**4 / 8 / EI
# 公式の壁のモーメント
root = w * L**2 / 2


def snow(n, moment):
    """一様な荷重。moment=1 なら仕事が同じ配り方"""
    c = L / n
    m = moment * c / 12
    share = -w * c * np.array([1 / 2, m, 1 / 2, -m])
    F = np.zeros(2 * n + 2)
    for i in range(n):
        F[2 * i: 2 * i + 4] += share
    u, R = cantilever(n, F)
    M = (beam(EI, c) @ u[:4])[1]
    return u[-2] / -tip, M / root


for name, moment in (("半分ずつ", 0), ("仕事が同じ", 1)):
    print(name, "（公式の何倍か）")
    for n in (1, 2, 4, 8):
        v, m = snow(n, moment)
        print(f"  {n} 要素：たわみ {v:.4f}",
              f"モーメント {m:.4f}")


for n in (1, 2, 4):
    M = snow(n, 1)[1] * root + w * (L / n)**2 / 12
    print(f"{n} 個：{M / root:.10f}")


# 1 スパンを 2 要素に
c = L / 2
n = 4
parts = [(np.arange(2 * i, 2 * i + 4), beam(EI, c))
         for i in range(n)]
K = assemble(2 * n + 2, parts)
F = np.zeros(2 * n + 2)
for i in range(n):
    F[2 * i: 2 * i + 4] -= w * c * np.array(
        [1 / 2, c / 12, 1 / 2, -c / 12])


def two_span(sink):
    """まん中の支えが sink mm 沈んだときの反力とモーメント"""
    u, R = solve(K, F, {0: 0, 4: -sink, 8: 0})
    M = (beam(EI, c) @ u[4:8])[1] + w * c**2 / 12
    return R[[0, 4, 8]], M


R3, M = two_span(0)
print("反力 ÷ wL", (R3 / w / L).round(4))
print(f"M ÷ (wL²/8) = {M / (w * L**2 / 8):.4f}")


zero = w * L**4 / 24 / EI
for sink in (0, 1, 2, zero, 6):
    R3, M = two_span(sink)
    print(f"沈み {sink:4.2f} mm：反力 {R3[1]:5.0f} N、",
          f"モーメント {M / 1e6:6.2f} kN·m", sep="")
