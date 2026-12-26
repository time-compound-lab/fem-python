"""第5章 平面の応力とひずみ：色の図は、何を塗っているのか

実行：python3 ch05.py
"""
import numpy as np


def turn(s, degrees):
    """応力 (σx, σy, τ) を、傾けた軸で見る"""
    a = np.radians(degrees)
    c, k = np.cos(a), np.sin(a)
    Q = np.array([[c, k], [-k, c]])
    x, y, t = s
    T = Q @ np.array([[x, t], [t, y]]) @ Q.T
    return np.array([T[0, 0], T[1, 1], T[0, 1]])


for deg in (0, 30, 45, 90):
    s = turn([100, 0, 0], deg)
    print(f"{deg:2} 度", s.round(1) + 0)


def principal(s):
    x, y, t = s
    return np.linalg.eigvalsh([[x, t], [t, y]])[::-1]


s = [80, 20, 40]
print("主応力", principal(s).round(6) + 0)
print("30 度傾けても",
      principal(turn(s, 30)).round(6) + 0)


from fem import mises

for name, s in (("横に引っ張る", (100, 0, 0)),
                ("横に押す", (-100, 0, 0)),
                ("ゆがめる", (0, 0, 57.735)),
                ("縦横に引っ張る", (100, 100, 0)),
                ("引いて押す", (57.735, -57.735, 0))):
    p, q = principal(s)
    print(f"ミーゼス {mises(s):5.1f}  "
          f"主応力 {p:6.1f} {q:6.1f}  {name}")


from fem import plane_stress

E = 205000
D = plane_stress(E, 0.3)
strain = np.linalg.inv(D) @ [100, 0, 0]
print((strain * E).round(6) + 0)


def plane_strain(E, nu):
    return E / (1 + nu) / (1 - 2 * nu) * np.array([
        [1 - nu, nu, 0], [nu, 1 - nu, 0],
        [0, 0, (1 - 2 * nu) / 2]])


def mises3(x, y, t, z):
    """厚さの向きの応力 z も入れたミーゼス応力"""
    s = (x - y)**2 + (y - z)**2 + (z - x)**2
    return np.sqrt(s / 2 + 3 * t**2)


for nu in (0.3, 0.45, 0.499):
    C = np.linalg.inv(plane_strain(E, nu))
    ratio = C[0, 0] * E
    m = mises3(100, 0, 0, nu * 100)
    print(f"ν = {nu}: 伸びは {ratio:.3f} 倍、",
          f"ミーゼス {m:.1f} MPa")


upper = np.array([100, 0, 0])
lower = np.array([-60, 0, 0])

a = mises((upper + lower) / 2)
b = (mises(upper) + mises(lower)) / 2
print("応力を平均してから、ミーゼスにする:", a)
print("ミーゼスにしてから、応力を平均する:", b)
