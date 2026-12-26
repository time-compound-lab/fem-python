# 『有限要素法入門　Python で一から書く』のコード

ばね・トラスから二次元の応力解析まで　剛性マトリクスを組んで確かめる構造解析

Time & Compound Lab の本『有限要素法入門　Python で一から書く』（ポール・エスクード）に載っているコードの全部です。

## 手に入れ方

- 緑の「Code」ボタン →「Download ZIP」で、まとめて手に入ります。
- git を使うなら：`git clone https://github.com/time-compound-lab/fem-python.git`

## 動かし方

必要なもの：Python 3.12 以上と numpy・scipy（2.5・1.18 で確認。pip install numpy scipy）

例：

```
python3 ch01.py
python3 answers/ans01.py
```

## フォルダ

`fem.py` は第1〜9章で少しずつ書き足していく道具箱の完成形。`ch01.py`〜`ch12.py` は章ごとのコードで、どれも `fem.py` と同じフォルダに置けば、その章だけで動きます。`answers/` は付録A の演習の解答で、その章のコードを表示なしで動かしてから、続きとして動きます。学ぶためのコードです。実際の構造物の安全を、このコードの答えだけで判断しないでください。

## 使ってよい範囲

MIT ライセンスです。自由に写し、直し、使ってください。
