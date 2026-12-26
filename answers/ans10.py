"""第10章の演習の解答（付録A）

実行：python3 answers/ans10.py
第10章のコード（ch10.py）を表示なしで動かしてから、その続きとして動かします。
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch10.py").read_text(encoding="utf-8"))

for r in (10, 1):
    k = peak(32, rx=r, ry=r)[0]
    print(f"直径 {2 * r:2} mm：{k:.3f} 倍")


goal = peak(64)[0]
for power in (2, 1):
    k = peak(16, power=power)[0]
    print(f"{power} 乗：{k:.3f} 倍",
          f"差 {k / goal - 1:+.1%}")
