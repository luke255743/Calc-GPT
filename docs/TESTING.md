# 本地验证

先在仓库根目录生成网站。普通构建和静态完整性检查仅使用 Python 标准库。

```sh
python3 tools/build.py
python3 tests/site.py dist
node tests/engine.cjs
node tests/parity.cjs
```

tests/engine.cjs 对原报告的 48 条留存输出分别测试 WASM SIMD 与 JS 路径，核验每次回调只增加一个字符。tests/parity.cjs 在 Node.js 下使用同一个网页内核复跑 benchmark/results/predictions.jsonl 的全部表达式。输出实际差异数和进程内存。

完整浏览器测试另用 Playwright。它临时监听回环地址，关闭外网访问后打开单文件版，记录可复核的本次测量值及截图到 recheck/。不会访问远程项目或发布。

```sh
python3 -m pip install playwright
python3 -m playwright install chromium webkit
python3 tests/browser.py dist
```

浏览器测试检查 9 种视口宽度、三语切换、主题、输入校验、停止、内核回退、例题、视频播放和下载。实际测试与限制见[报告](../benchmark/REPORT.md)。虚拟视口无法替代真机。基准运行受环境和缓存影响，不应将单次速度作为产品承诺。
