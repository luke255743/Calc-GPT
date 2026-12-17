[简体中文](README.md) · [English](README.en.md)

[**ブラウザで試す**](https://luke255743.github.io/Calc-GPT/) · [v1.0.0 ダウンロード](https://github.com/luke255743/Calc-GPT/releases/tag/v1.0.0)

![Calc-GPT](media/cover.jpg)

# Calc-GPT v1.0 Ultimate Reasoner

**ECT-003 · Everything Can Be Trained**

合成した算数の例からゼロベースで学習した、2,433,435 パラメータの小型言語モデルです。FP32 の重みと 27 種のトークンを含む単一の HTML をブラウザで実行できます。外部の推論サービスは不要です。

`30+27*3` に直接回答すると `101`、段階的推論では `27*3=81;30+81=111;@111` となります。途中式も最終回答も誤ることがあります。

## ローカルで試す

Python 3.12 でリポジトリのルートから `python3 tools/build.py` を実行します。通常版は dist/index.html、単一ファイル版は dist/Calc-GPT-Offline.html を開き、ヘッダーで日本語を選択します。映像は中国語です。

```sh
python3 -m pip install -r requirements.txt
python3 -m inference.predict '30+27*3' --mode thinking
python3 -m benchmark.run --out recheck
node tests/engine.cjs
```

| 評価 | 各モードの問題数 | 直接回答 | 段階的推論 |
|---|---:|---:|---:|
| 元の評価 | 800 | 82.50% | 99.25% |
| 新しい評価 | 7,153 | 84.03% | 99.34% |
| 範囲外 | 1,000 | 0% | 0% |

採点対象は最終回答です。新しい問題からは再現した元の評価問題を除外しましたが、学習履歴の全件照合はできていません。範囲外の評価では5桁の加減や2桁を掛ける式を使いました。正確な計算には別途検算してください。

[重み](model/model.safetensors) · [モデルカード](MODEL_CARD.md) · [全出力](benchmark/results/predictions.jsonl)

[CC BY-NC-SA 4.0](LICENSE) による非営利での共有です。映像・楽曲とフォントには別の条件が適用されます。[NOTICE](NOTICE.md) をご参照ください。
