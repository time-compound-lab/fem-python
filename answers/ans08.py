"""第8章の演習の解答（付録A）

実行：python3 answers/ans08.py
第8章のコード（ch08.py）を表示なしで動かしてから、その続きとして動かします。
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch08.py").read_text(encoding="utf-8"))

odd = np.array([[0, 0], [10, 1], [8, 9], [1, 11]])
for name, xy in (("長方形", box), ("いびつ", odd)):
    a, b = (np.linalg.eigvalsh(quad(xy, D, 1, n))[3:]
            for n in (2, 3))
    print(name, f"差 {abs(b / a - 1).max():.2%}")


def mixed(nx, ny, c):
    X, Q = grid(nx, ny, lambda a, b: (L * a, H * b))
    K = ((1 - c) * whole(X, Q, T, 1)
         + c * whole(X, Q, T, 2))
    F = np.zeros(2 * len(X))
    tip = np.flatnonzero(X[:, 0] == L)
    F[2 * tip + 1] = -P / ny
    F[2 * tip[[0, -1]] + 1] /= 2
    wall = dofs(np.flatnonzero(X[:, 0] == 0))
    u, _ = solve(K, F, {d: 0 for d in wall})
    return -u[2 * tip + 1].mean() / delta


for c in (0.02, 0.1, 0.5, 0.68, 0.7, 0.72):
    print(f"c = {c}: {mixed(20, 2, c):.3f} 倍")


X, Q = grid(8, 8, lambda a, b: (100 * a, 100 * b))
right = np.flatnonzero(X[:, 0] == 100)
F = np.zeros(2 * len(X))
F[2 * right] = 10000 / 8
F[2 * right[[0, -1]]] /= 2
wall = dofs(np.flatnonzero(X[:, 0] == 0))
K = whole(X, Q, 1, 1)
u, _ = solve(K, F, {d: 0 for d in wall})
print((u[2 * right] * 1000).round(1), "μm")
