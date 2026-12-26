"""第5章の演習の解答（付録A）

実行：python3 answers/ans05.py
第5章のコード（ch05.py）を表示なしで動かしてから、その続きとして動かします。
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch05.py").read_text(encoding="utf-8"))

taus = [turn([80, 20, 40], a)[2] for a in range(181)]
a = int(np.argmax(np.abs(taus)))
p, q = principal([80, 20, 40])
print(f"{a} 度で {abs(taus[a]):.2f} MPa、",
      f"主応力の差の半分 {(p - q) / 2:.2f} MPa", sep="")


e0, e45, e90 = 500e-6, 400e-6, -100e-6
s = D @ [e0, e90, 2 * e45 - e0 - e90]
print("応力", s.round(1), "MPa")
print("ミーゼス", mises(s).round(1), "MPa")
