"""第1章の演習の解答（付録A）

実行：python3 answers/ans01.py
第1章のコード（ch01.py）を表示なしで動かしてから、その続きとして動かします。
"""
import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
with contextlib.redirect_stdout(io.StringIO()):
    exec((ROOT / "ch01.py").read_text(encoding="utf-8"))

u, R = springs(4, line, [0, 0, 0, 0], {0: 0, 3: 7})
print("変位", u.round(3))
print("反力", R.round(3) + 0)
print("予想", round(7 / (1/200 + 1/100 + 1/50), 3))


def floating(K):
    """力ゼロで動ける動き方の数"""
    w = np.linalg.eigvalsh(K)
    return (abs(w) < abs(w).max() * 1e-10).sum()


print(np.linalg.eigvalsh(K4).round(3) + 0)
print("固定なし", floating(K4), "個")
print("左を固定", floating(K4[1:, 1:]), "個")
