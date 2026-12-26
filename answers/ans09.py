"""第9章の演習の解答（付録A）

実行：python3 answers/ans09.py
第9章のコード（ch09.py）を表示なしで動かしてから、その続きとして動かします。
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch09.py").read_text(encoding="utf-8"))

def tug(F):
    X, Q = grid8(2, 2)
    D = plane_stress(1, 0.3)
    left = np.flatnonzero(X[:, 0] == 0)
    fixed = {2 * i: 0 for i in left} | {1: 0}
    u, R = solve(stiffness(8, X, Q, D, 1), F, fixed)
    s = [(D @ quad_b(X[e], a, b)[0] @ u[dofs(e)])[0]
         for e in Q
         for a in (-1, 0, 1) for b in (-1, 0, 1)]
    return R[0::2].sum(), min(s), max(s)


X, Q = grid8(2, 2)
good = side_load(X, Q[1::2],
                 lambda tx, ty: (6 * ty, 0))
bad = np.zeros(2 * len(X))
for e in Q[1::2]:                      # 右の列の、右の辺
    bad[2 * e[[1, 5, 2]]] += 1
for name, F in (("1:4:1", good), ("1:1:1", bad)):
    print(name, "反力 {:.2f} σx {:.2f}〜{:.2f}".format(
        *tug(F)))


L, H, t = 100, 10, 10
X, Q = grid8(5, 1, lambda a, b: (L * a, H * b))
F = side_load(X, Q[4::5],
              lambda tx, ty: (0, -100 * ty / H))
K = stiffness(8, X, Q, plane_stress(205000, 0.3), t)
wall = dofs(np.flatnonzero(X[:, 0] == 0))
u, _ = solve(K, F, {d: 0 for d in wall})
tip = u[2 * np.flatnonzero(X[:, 0] == L) + 1].mean()
delta = 100 * L**3 / 3 / 205000 / (t * H**3 / 12)
print(f"公式の {-tip / delta:.3f} 倍")


def le1_tri(n):
    def place(a, b):
        q = b * np.pi / 2
        c, s = np.cos(q), np.sin(q)
        return c * (2 + 1.25 * a), s * (1 + 1.75 * a)
    X, Q, outer = mesh(3, n, 2 * n, place)
    X = X.round(12)
    D = plane_stress(210000, 0.3)
    F = side_load(X, outer, lambda tx, ty: (ty, -tx))
    left = np.flatnonzero(X[:, 0] == 0)
    low = np.flatnonzero(X[:, 1] == 0)
    fixed = {d: 0 for d in (*2 * left, *2 * low + 1)}
    u, _ = solve(stiffness(3, X, Q, D, 0.1), F, fixed)
    e = Q[0][:3]
    return (D @ tri_b(X[e])[0] @ u[dofs(e)])[1]


print([round(float(le1_tri(n)), 1)
       for n in (2, 4, 8, 16, 32)])
