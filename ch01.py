"""第1章 ばね 3 本で、有限要素法の全部をやる

実行：python3 ch01.py
"""
import numpy as np

# N/mm
ks = [200, 100, 50]
K = np.zeros((4, 4))
one = np.array([[1, -1], [-1, 1]])
# ばね i は節点 i, i+1
for i, k in enumerate(ks):
    K[i:i+2, i:i+2] += k * one
print(K)


F = np.array([0, 0, 0, 100])
try:
    print(np.linalg.solve(K, F))
except np.linalg.LinAlgError as e:
    print("解けない：", e)


print(K @ np.ones(4))


ks4 = [200, 100, 30.1, 7.7]
K4 = np.zeros((5, 5))
for i, k in enumerate(ks4):
    K4[i:i+2, i:i+2] += k * one
u4 = np.linalg.solve(K4, [0, 0, 0, 0, 100])
print(*[f"{v:.1e}" for v in u4])


free = [1, 2, 3]
u = np.zeros(4)
Kff = K[np.ix_(free, free)]
u[free] = np.linalg.solve(Kff, F[free])
print("変位", u)
print("力　", (K @ u).round(9) + 0)


print("ばねの力", ks * np.diff(u))


from fem import assemble, solve


def springs(n, parts, F, fixed):
    """parts = (節点, 節点, ばね定数) の並び"""
    K = assemble(n, [([a, b], k * one)
                     for a, b, k in parts])
    return solve(K, np.array(F, float), fixed)


line = [(0, 1, 200), (1, 2, 100), (2, 3, 50)]
u, R = springs(4, line, [0, 0, 0, 100], {0: 0})
print(u, "反力", round(R[0], 6))


net = [(0, 1, 200), (0, 2, 100), (1, 2, 50),
       (1, 3, 100), (2, 3, 200)]
u, R = springs(4, net, [0, 0, 0, 100], {0: 0})
print("変位", u.round(4), "反力", round(R[0], 6))
for a, b, k in net:
    print(f"ばね {a}-{b}：{k * (u[b] - u[a]):6.2f} N")


print("まん中のばね   右の端(mm)")
errors = []
for e in range(2, 20, 2):
    K = np.zeros((4, 4))
    for i, k in enumerate([100, 100 * 10.0**e, 50]):
        K[i:i+2, i:i+2] += k * one
    u = np.linalg.solve(K[1:, 1:], [0, 0, 100])
    errors.append(abs(u[-1] - 3))
    print(f"100 の 10^{e:<2} 倍 {u[-1]:15.10f}")


print(u)


for e, d in zip(range(2, 20, 2), errors):
    mark = " ← 最小" if d == min(errors) else ""
    print(f"10^{e:<2} 倍：誤差 {d:.0e}{mark}")
