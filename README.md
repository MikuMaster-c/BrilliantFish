# BrilliantFish

一个能在本地出招的国际象棋模型。目标是在尽量赢棋的前提下，创造更多经得起最佳防守的弃子组合。使用独立判据标记候选，不承诺得到任何网站的 `!!`。

**当前为 CPU 研究原型。** 68,261 个参数，从随机初始化开始训练。对弈时学生网络排列合法着，自己的搜索负责攻防，Stockfish 仅用于离线标注和复核。回复中的 WDL 数值描述引擎评估，无法代表你本人取胜的概率。

## 本地试用

需要 Python 3.12 和 [uv](https://docs.astral.sh/uv/)。下方命令适用于 Windows PowerShell。在仓库根目录运行。CPU 版 PyTorch 仅在训练或使用模型时加载。没有权重也能使用基础搜索。

```powershell
uv sync --locked --extra learn --extra dev
.\.venv\Scripts\brilliantfish.exe doctor
.\.venv\Scripts\brilliantfish.exe choose --moves e2e4 e7e5 g1f3 --depth 2 --nodes 6000
```

若要验证一手弃子，另行安装 [Stockfish 19](https://stockfishchess.org/download/)，把下方示例路径换成所用的本地程序。上游许可和 NNUE 文件独立于本项目。

```powershell
$env:BRILLIANTFISH_STOCKFISH = 'C:\Engines\stockfish.exe'
$bf = '.\.venv\Scripts\brilliantfish.exe'
& $bf audit --fen '2r3k1/3p1ppp/4Q3/8/8/8/1q4PP/4R2K w - - 0 34' --move e6e8
& $bf opportunities --fen 'r2q4/pp1n1kbp/3P2b1/6N1/6Q1/P3P3/6P1/4K2R b K - 1 21' --moves f7g8
```

第一例白方 **Qe8+**，黑车只能吃后，白车回吃将死。把黑 h 兵移到 h6，同样的献后就有漏洞。见 [14 个原创诊断局面](examples/diagnostics.jsonl)。`audit` 的根着分值以行棋方为准。`accepted` 和 `declined` 以防守方为准，后者包含其余防守，有时也包含另一种吃法。`strict_screen` 另查立即和棋、同格将杀回本等边界，不修改原始结果。

## 从头复现 CPU 小试

```powershell
& $bf fetch
& $bf prepare
& $bf label
& $bf train --epochs 2
& $bf train --epochs 8 --resume
& $bf train --style-weight 0 --output runs/pilot/no_style_loss
& $bf evaluate
$model = 'runs/pilot/student/best.safetensors'
& $bf choose --model $model --moves e2e4 --style
& $bf match runs/pilot/capture.jsonl --model $model
& $bf inspect-match runs/pilot/capture.jsonl
& $bf pgn runs/pilot/capture.jsonl runs/pilot/capture.pgn --events runs/pilot/capture.d12.events.json
.\.venv\Scripts\python.exe -m pytest -q
```

- `fetch` 只接受固定校验值的两段 Lichess CC0 压缩档，每段 2 MiB。题库会更新。若摘要不符，应保留旧快照或重建并注明新实验版本。程序拒绝悄悄换样本。
- `label` 可中断，重复原命令会复用通过校验的分块。训练按已完成的轮次恢复。`--epochs` 是目标总轮数。先检查输入清单和 SHA-256，再比较结果。
- 用棋盘软件加载 UCI 时，可在训练后将 `best.safetensors` 复制为 `.venv\Scripts\brilliantfish.safetensors`，再添加同目录的 `brilliantfish-uci.exe`。也可以设置环境变量 `BRILLIANTFISH_MODEL` 指向模型的绝对路径。无模型时运行纯搜索。默认关闭 `Style`。开关只在完成至少两层搜索、同分且局面不差时偏好献子。
- 所有实验都用于离线练习和复盘。不要在真人在线对局中使用引擎辅助。第三方棋谱、权重、原始对局日志和引擎不随 Git 分发。执行外部 UCI 对手前需自行信任它的可执行文件。

## 研究记录

1. [开工前的证据、数据边界与目标](docs/research/prebuild.md)
2. [预先确定的 CPU 小试方案](docs/research/pilot-protocol.md)
3. [固定模型与压力测试](docs/research/audit-plan.md)
4. [独立样本与后续检验](docs/research/extension-plan.md)

[早期关于 Chess.com 的问答](docs/research/chesscom-brilliant.md)仅保存为历史研究。其示例、复盘、棋谱和平台标签均排除在开发数据、训练、校准和评测之外。项目无关联或官方背书。

## 许可证

BrilliantFish 的自有代码、文档和随本项目发布的自训权重采用 [MITFC-1.0](LICENSE)（`LicenseRef-MITFC-1.0`）。这是源码可用许可。遵守条款可使用、修改、商用和分发。不得直接或间接交给 Claude 等受限系统处理，个人自用、第三方转发和零留存推理也在限制范围内。

分发时须保留 [LICENSE](LICENSE)、[NOTICE](NOTICE) 和适用的署名。[MITFC 发布版原文](https://github.com/MikuMaster-c/MITFC/tree/MITFC-1.0)由 MikuMaster-c 发布。NOTICE 保留上游许可文本的署名与条件。第三方引擎、依赖和资料仍适用各自条款。此前按旧版许可取得的授权不受本次切换影响。
