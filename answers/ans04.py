"""第4章の演習の解答（付録A）

実行：python3 answers/ans04.py
第4章のコード（ch04.py）を表示なしで動かしてから、その続きとして動かします。
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch04.py").read_text(encoding="utf-8"))

c = L / 2
K2 = assemble(6, [(np.arange(4) + 2 * i, beam(EI, c))
                  for i in range(2)])
F2 = np.zeros(6)
for i in range(2):
    F2[2*i: 2*i + 4] -= w * c * np.array(
        [1 / 2, c / 12, 1 / 2, -c / 12])
u, R = solve(K2, F2, {d: 0 for d in (0, 1, 4, 5)})
M = (beam(EI, c) @ u[:4])[1] + w * c**2 / 12
print(f"たわみ {-u[2] / (w * L**4 / 384 / EI):.4f} 倍")
print(f"壁のモーメント {M / (w * L**2 / 12):.4f} 倍")


v4, v8 = snow(4, 0)[0], snow(8, 0)[0]
print(f"{v4:.6f} {v8:.6f} → {(4 * v8 - v4) / 3:.6f}")


sink = zero / 2
R3, M = two_span(sink)
k = R3[1] / sink
print(f"k = {k:.0f} N/mm")
print(f"モーメントは {M / (w * L**2 / 8):.3f} 倍")


spring = [([4], [[k]])]
u, R = solve(assemble(10, parts + spring), F,
             {0: 0, 8: 0})
M = (beam(EI, c) @ u[4:8])[1] + w * c**2 / 12
print(f"{M / (w * L**2 / 8):.3f} 倍")
