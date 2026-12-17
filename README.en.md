[简体中文](README.md) · [日本語](README.ja.md)

[**Try in browser**](https://luke255743.github.io/Calc-GPT/) · [Download v1.0.0](https://github.com/luke255743/Calc-GPT/releases/tag/v1.0.0)

![Calc-GPT](media/cover.jpg)

# Calc-GPT v1.0 Ultimate Reasoner

**ECT-003 · Everything Can Be Trained**

A 2,433,435-parameter arithmetic language model trained from scratch on generated examples. FP32 weights and a 27-token vocabulary fit inside one offline HTML file. The browser generates tokens locally. No external inference endpoint is required.

For `30+27*3`, Instant produces `101`. Thinking produces `27*3=81;30+81=111;@111`. Both the steps and the answer can be wrong.

## Run locally

Run `python3 tools/build.py` from the repository root using Python 3.12. Open dist/index.html for the full website or dist/Calc-GPT-Offline.html for standalone inference. Select English in the header. The optional film is in Chinese.

```sh
python3 -m pip install -r requirements.txt
python3 -m inference.predict '30+27*3' --mode thinking
python3 -m benchmark.run --out recheck
node tests/engine.cjs
```

## Results and limits

| Set | Prompts per mode | Instant | Thinking |
|---|---:|---:|---:|
| Original report | 800 | 82.50% | 99.25% |
| Fresh holdout | 7,153 | 84.03% | 99.34% |
| Out of range | 1,000 | 0% | 0% |

Exact final answers only. New prompts exclude reconstructed original expressions. Historical training rows were unavailable for a complete overlap check. The last set tests five-digit addition and subtraction and two-digit multipliers. Do not rely on this model for precise calculations.

[Weights](model/model.safetensors) · [Model card](MODEL_CARD.md) · [All predictions](benchmark/results/predictions.jsonl) · [Tests](docs/TESTING.md)

Noncommercial sharing under [CC BY-NC-SA 4.0](LICENSE). The film and music are excluded. See [NOTICE](NOTICE.md) for exceptions and font terms.
