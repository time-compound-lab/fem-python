"""第6章の演習の解答（付録A）

実行：python3 answers/ans06.py
第6章のコード（ch06.py）を表示なしで動かしてから、その続きとして動かします。
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch06.py").read_text(encoding="utf-8"))

good = plate
for t in (1, 10):
    plate = lambda X, T, t=t: good(X, T, t)
    u, _ = pull(X, T)
    print(f"厚さ {t:2}：変位 {patch_test(X, T):.0e}、",
          f"伸び {u[0::2].max():.5f} mm", sep="")
plate = good


def plate_one(X, T):
    parts = []
    for i, e in enumerate(T):
        B, A = tri_b(X[e])
        k = A * B.T @ D @ B * (1.05 if i == 9 else 1)
        parts.append((dofs(e), k))
    return assemble(2 * len(X), parts)


plate = plate_one
print(f"ずれ {patch_test(X, T):.2f} MPa")
plate = good


F = np.zeros(2 * len(X))
F[2 * np.flatnonzero(X[:, 0] == 100)] = 10000 / 5
left = np.flatnonzero(X[:, 0] == 0)
fixed = {2 * i: 0 for i in left} | {1: 0}
u, R = solve(plate(X, T), F, fixed)
sx = stresses(X, T, u)[:, 0]
print("反力", R[0::2].sum().round(3))
print("σx", sx.min().round(1), sx.max().round(1))
