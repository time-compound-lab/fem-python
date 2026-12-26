"""有限要素法の道具箱 fem.py"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def assemble(n, parts):
    """(自由度の番号, 要素剛性) の並びから、全体の K を組む"""
    rows, cols, vals = [], [], []
    for d, k in parts:
        rows.append(np.repeat(d, len(d)))
        cols.append(np.tile(d, len(d)))
        vals.append(np.ravel(k))
    ij = np.concatenate(rows), np.concatenate(cols)
    K = coo_matrix((np.concatenate(vals), ij), (n, n))
    return K.tocsr()


def solve(K, F, fixed):
    """fixed = {自由度: 決まった変位}。変位と反力を返す"""
    u = np.zeros(len(F))
    held = list(fixed)
    u[held] = list(fixed.values())
    free = np.setdiff1d(np.arange(len(F)), held)
    A = K[free]
    known = A[:, held] @ u[held]
    u[free] = spsolve(A[:, free], F[free] - known)
    return u, K @ u - F


def dofs(nodes):
    """節点の番号 → 自由度の番号（2n と 2n+1）"""
    d = [[2 * n, 2 * n + 1] for n in nodes]
    return np.ravel(d)


def bar(EA, a, b):
    """節点 a と b を結ぶ、平面トラスの棒（4×4）"""
    d = np.subtract(b, a)
    L = np.hypot(*d)
    c = np.array([-d[0], -d[1], d[0], d[1]]) / L
    return EA / L * np.outer(c, c)


def beam(EI, L):
    """曲げだけの梁（たわみ v と傾き θ、4×4）"""
    return EI / L**3 * np.array([
        [12, 6 * L, -12, 6 * L],
        [6 * L, 4 * L**2, -6 * L, 2 * L**2],
        [-12, -6 * L, 12, -6 * L],
        [6 * L, 2 * L**2, -6 * L, 4 * L**2]])


def plane_stress(E, nu):
    """平面応力の D（ひずみ → 応力）"""
    return E / (1 - nu**2) * np.array([
        [1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])


def mises(s):
    """平面応力 (σx, σy, τ) のミーゼス応力"""
    x, y, t = s
    return np.sqrt(x**2 - x * y + y**2 + 3 * t**2)


def to_b(dN):
    """形状関数の x, y での微分（2×節点数）→ B（3×自由度）"""
    B = np.zeros((3, 2 * dN.shape[1]))
    B[0, 0::2] = B[2, 1::2] = dN[0]
    B[1, 1::2] = B[2, 0::2] = dN[1]
    return B


def tri_b(xy):
    """3 節点三角形の B と面積"""
    M = np.column_stack([np.ones(3), xy])
    B = to_b(np.linalg.inv(M)[1:])
    return B, np.linalg.det(M) / 2


def grid(nx, ny, f=lambda a, b: (a, b)):
    """0〜1 の正方形を nx×ny に切り、f で好きな形に写す"""
    X = [f(i / nx, j / ny) for j in range(ny + 1)
         for i in range(nx + 1)]
    Q = []
    for j in range(ny):
        for i in range(nx):
            # 左下の節点
            a = j * (nx + 1) + i
            # その上
            b = a + nx + 1
            Q.append([a, a + 1, b + 1, b])
    return np.array(X, float), np.array(Q)


CORNER = np.array(
    [[-1, -1], [1, -1], [1, 1], [-1, 1]])


def shape(n, r, s):
    """n 節点の四角形の形状関数と、その r, s での微分"""
    if n == 8:
        return shape8(r, s)               # 第9章で足す
    a, b = CORNER.T
    A, B = 1 + a * r, 1 + b * s
    return A * B / 4, np.array([a * B, b * A]) / 4


def quad_b(xy, r, s):
    """四角形の点 (r, s) での B と、面積の倍率 det J"""
    dN = shape(len(xy), r, s)[1]
    J = dN @ xy
    B = to_b(np.linalg.solve(J, dN))
    return B, np.linalg.det(J)


def quad(xy, D, t, points=None):
    """四角形要素の剛性。points は一方向のガウス点の数"""
    g, w = np.polynomial.legendre.leggauss(
        points or (2 if len(xy) == 4 else 3))
    k = 0
    for r, wr in zip(g, w):
        for s, ws in zip(g, w):
            B, J = quad_b(xy, r, s)
            k = k + B.T @ D @ B * J * wr * ws * t
    return k


def shape8(r, s):
    """8 節点（角 4 つ、下・右・上・左の辺の中央）"""
    N, (dr, ds) = shape(4, r, s)
    r2, s2 = 1 - r * r, 1 - s * s
    M = np.array([r2 * (1 - s), s2 * (1 + r),
                  r2 * (1 + s), s2 * (1 - r)]) / 2
    mr = np.array([-r * (1 - s), s2 / 2,
                   -r * (1 + s), -s2 / 2])
    ms = np.array([-r2 / 2, -s * (1 + r),
                   r2 / 2, -s * (1 - r)])

    # 角から、両どなりの半分を引く
    def join(c, m):
        half = (m + np.roll(m, 1)) / 2
        return np.append(c - half, m)
    dN = np.array([join(dr, mr), join(ds, ms)])
    return join(N, M), dN


def grid8(nx, ny, f=lambda a, b: (a, b)):
    """8 節点の四角形で切る"""
    X, _ = grid(2 * nx, 2 * ny, f)
    w = 2 * nx + 1
    Q = []
    for j in range(0, 2 * ny, 2):
        for i in range(0, 2 * nx, 2):
            a = j * w + i              # 下の列、中、上
            b, c = a + w, a + 2 * w
            Q.append([a, a + 2, c + 2, c,
                      a + 1, b + 2, c + 1, b])
    used, Q = np.unique(Q, return_inverse=True)
    return X[used], Q.reshape(-1, 8)
