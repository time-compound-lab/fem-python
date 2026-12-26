"""第2章の演習の解答（付録A）

実行：python3 answers/ans02.py
第2章のコード（ch02.py）を表示なしで動かしてから、その続きとして動かします。
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch02.py").read_text(encoding="utf-8"))

def thin(n):
    x = (np.arange(n) + 1) / n            # 要素の右の端
    F = np.zeros(n + 1)
    F[-1] = P
    A = A0 + (A1 - A0) * x
    u, s, _ = pull([L / n] * n, A, F)
    return u[-1], s[-1]


for n in (4, 8, 16, 32):
    d, s = thin(n)
    print(f"{n:2} 本：伸びの誤差 {d / exact - 1:6.2%}",
          f"応力 {s:.1f} MPa")


s16, s32 = taper(16)[1], taper(32)[1]
print(f"16 本 {s16:.1f}、32 本 {s32:.1f}、",
      f"補外 {2 * s32 - s16:.1f} MPa", sep="")


half = w * L**2 / 8 / E                # wL²/8E
right = half / 50                      # 右半分の伸び
left = 3 * half / 100                  # 左半分の伸び
print(f"公式　　　　　 {left + right:.5f} mm")
F = w * L * np.array([1 / 4, 1 / 2, 1 / 4])
d = pull([L / 2] * 2, [100, 50], F)[0][-1]
print(f"段に合わせた 2 本 {d:.5f} mm")
F = w * L / 6 * np.array([1, 2, 2, 1])
d = pull([L / 3] * 3, [100, 75, 50], F)[0][-1]
print(f"等しく切った 3 本 {d:.5f} mm")
