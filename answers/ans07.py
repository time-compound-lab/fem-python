"""第7章の演習の解答（付録A）

実行：python3 answers/ans07.py
第7章のコード（ch07.py）を表示なしで動かしてから、その続きとして動かします。
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch07.py").read_text(encoding="utf-8"))

r, _ = bend(160, 1, plane_stress(E, 0))
print(f"たわみ {r:.4f} 倍、固さ {1 / r:.2f} 倍")


for nx, ny in ((20, 8), (40, 4), (80, 2)):
    print(f"{nx}×{ny}：{bend(nx, ny)[0]:.3f} 倍")
