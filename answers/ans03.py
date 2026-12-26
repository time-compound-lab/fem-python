"""第3章の演習の解答（付録A）

実行：python3 answers/ans03.py
第3章のコード（ch03.py）を表示なしで動かしてから、その続きとして動かします。
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch03.py").read_text(encoding="utf-8"))

one = np.zeros(16)
one[5] = -30000
_, R, N = truss(bars, A, F=one)
print("(0, 5)", N[bars.index((0, 5))].round(3))
print("(5, 6)", N[bars.index((5, 6))].round(3))


more = bars + [(1, 6)]
k = more.index((5, 2))
for r in (1, 10):
    a = [1000] * 14
    a[k] = 1000 * r
    N = truss(more, a)[2]
    print(f"{r:2} 倍：(5, 2) {N[k]:7.0f} N、",
          f"(1, 6) {N[-1]:7.0f} N", sep="")


d = np.sqrt(80**2 - 4000 / np.pi)
I = np.pi / 64 * (80**4 - d**4)
limit = np.pi**2 * E * I / 5000**2
print(f"内径 {d:.1f} mm、座屈 {limit:.0f} N")
