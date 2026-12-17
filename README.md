[English](README.en.md) · [日本語](README.ja.md) · [模型卡](MODEL_CARD.md) · [评测数据](benchmark/REPORT.md)

[**在线体验**](https://luke255743.github.io/Calc-GPT/) · [下载 v1.0.0](https://github.com/luke255743/Calc-GPT/releases/tag/v1.0.0)

![Calc-GPT v1.0 终极推理版](media/cover.jpg)

# Calc-GPT v1.0 Ultimate Reasoner

**ECT-003 · Everything Can Be Trained · 万物皆可训练**

同一个模型，面对同一道题，直接回答给出 `101`。让它先写出乘法和加法两步，答案变成了 `111`。

| 算式 | 模式 | 模型输出 |
| --- | --- | --- |
| `30+27*3` | 直接回答 | `101` |
| `30+27*3` | 分步推理 | `27*3=81;30+81=111;@111` |

Calc-GPT 从零学习有限范围内的算术表达式。共 2,433,435 个参数，FP32 张量约 9.28 MiB。网页在本机执行真实权重，逐个生成数字和符号，不调用远端推理服务。答案与步骤都有可能出错。

## 打开网页

如果你已有单文件版，直接在浏览器打开 **Calc-GPT-Offline.html**。无需安装 Python。单文件版包含模型和运行程序，宣传片、源码包与完整评测记录由完整版网站提供。

从本仓库生成静态站，只需要 Python 3.12 标准库。以下命令在仓库根目录执行。

```sh
python3 tools/build.py
python3 -m http.server 8080 --bind 127.0.0.1 --directory dist
```

访问 [本地官网](http://127.0.0.1:8080/)。也可直接打开 dist/index.html。离线版生成在 dist/Calc-GPT-Offline.html。网站使用中、英、日三种语言，宣传片为中文横屏。静态源文件位于 website，构建时注入数据和下载文件。

![直接在浏览器分步推理](media/demo.jpg)

## 核验结果

| 题组 | 每模式题量 | 直接回答 | 分步推理 |
| --- | ---: | ---: | ---: |
| 原始八类算术题 | 800 条 | 82.50% | 99.25% |
| 独立保留题 | 7,153 道 | 84.03% | 99.34% |
| 范围外四类扩展 | 1,000 道 | 0% | 0% |

统计最终答案，未逐步评分。不同题单不能直接用于判断版本进步。训练题型有限，五位数加减和两位数乘数表现出明显局限。见[逐题记录](benchmark/results/predictions.jsonl)与[评测方法](benchmark/REPORT.md)。

## 在 Python 中运行

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m inference.predict '30+27*3' --mode thinking
python -m inference.predict '377/7' --mode instant
python -m unittest discover -s tests -v
python tests/answers.py
python -m benchmark.run --out recheck
```

有 Node.js 22 或更新版本时，可运行 `node tests/engine.cjs` 核验网页引擎，或 `node tests/parity.cjs` 对全部记录逐条复跑。浏览器集成测试见 [验证说明](docs/TESTING.md)。

## 仓库导航

- [模型权重](model/model.safetensors) · [配置](model/config.json) · [词表](model/tokenizer.json)
- [训练源码与复现边界](train/README.md) · [推理实现](inference/README.md)
- [官网预览](media/desktop.jpg) · [移动端预览](media/mobile.jpg) · [宣传片](website/assets/film.mp4)
- [版本记录](CHANGELOG.md) · [发布检查与 Pages 工作流](release/CHECKLIST.md)

## 许可与署名

项目采用 [CC BY-NC-SA 4.0](LICENSE) 非商业共享，署名使用 Everything Can Be Trained（ECT）与产品名。宣传片、专属配乐《Three Counts》及第三方字体适用单独条款，见 [NOTICE](NOTICE.md)。上传代码不会自动部署网站。
