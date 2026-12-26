"""第12章の演習の解答（付録A）

実行：python3 answers/ans12.py
第12章のコード（ch12.py）を表示なしで動かしてから、その続きとして動かします。
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch12.py").read_text(encoding="utf-8"))

for n in (2, 8, 32):
    print(f"{n:2} 区間：{(n + 1) / n:.3f} 倍")


I = 1000**2 / 4 / np.pi
print(f"座屈する力 {np.pi**2 * E * I / 3000**2:.0f} N")
