"""第11章の演習の解答（付録A）

実行：python3 answers/ans11.py
第11章のコード（ch11.py）を表示なしで動かしてから、その続きとして動かします。
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch11.py").read_text(encoding="utf-8"))

print(f"240 度 {2 ** (1 - exponent(240)):.3f} 倍")
deg = brentq(lambda a: 2 ** (1 - exponent(a)) - 1.05,
             181, 270)
print(f"1.05 倍になるのは {deg:.1f} 度")


def pad(n):
    """上の辺の、幅 20 mm に等しく分けて押す"""
    X, Q = grid(n, n, lambda a, b: (100 * a, 100 * b))
    parts = [(dofs(q), quad(X[q], D, t)) for q in Q]
    x, y = X.T
    on = np.flatnonzero(
        (y == 100) & (abs(x - 50) < 10 + 1e-9))
    F = np.zeros(2 * len(X))
    F[2 * on + 1] = -P / (len(on) - 1)
    F[2 * on[[0, -1]] + 1] /= 2
    low = np.flatnonzero(y == 0)
    u, _ = solve(assemble(len(F), parts), F,
                 {d: 0 for d in dofs(low)})
    mid = np.flatnonzero((x == 50) & (y == 100))[0]
    return stress(X, Q, u).max(), -u[2 * mid + 1]


runs = [pad(n) for n in (20, 40, 80, 160)]
print([f"{s:.2f}" for s, _ in runs], "MPa")
judge("応力", *[s for s, _ in runs[-3:]])
judge("沈み", *[d for _, d in runs[-3:]])
