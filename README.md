# BrilliantFish

一台可以自己训练、用普通 CPU 陪你下棋的国际象棋引擎。它尝试在保住胜势时走出更多经得起防守的弃子。模型负责排序，自有搜索决定落子。实战无需联网，也不调用 Stockfish。

**CPU 试玩版 0.2.0 新增「!! 妙手激进度」。** 设为 3，表示每手愿意为额外弃子牺牲最多 3 个百分点的估算胜率，比如从 65% 降到 62%。默认 0 保留原策略。可选 0 到 20 的整数。不要求花光，也不会随机挑着。即使设为 1 也可能漏算，无法保证整盘胜率或 Chess.com 的 `!!`。

[滑块用法与实验结果](docs/research/brilliance-risk.md) · [逐档数据](docs/results/brilliance-risk.json) · [复现激进度实验](docs/research/reproduce-risk.md) · [大规模训练前小结](docs/research/cpu-results.md) · [模型卡](docs/model-card.md) · [复现完整实验](docs/research/reproduce.md) · [机器可读结果](docs/results/cpu-results.json) · [许可证](LICENSE)

## 先玩一盘

个人 CPU 包中包含原始训练权重、排序器和第二版开局表。解压后直接打开 `BrilliantFish-Risk.html` 即可拖动滑块回放五道预先计算的例题，无需安装或联网。自由对弈请在 Windows 双击 `Start-Windows.cmd`。首次配置需要 [uv](https://docs.astral.sh/uv/) 和依赖下载，已配置的本机棋室可以直接打开。启动后浏览器访问本机随机端口，只监听 `127.0.0.1`。要结束棋室，请在对应窗口按 Ctrl+C。

**半分钟试出区别。** 保留执白和「基础搜索」，点「同局对比」。把「!! 妙手激进度」从 **1 调到 2**。配套模型会从黑方短易位改走 `8...Nxe4`，把黑后留给白象。点「试走 Bxd8」，黑马会吃回白后。点「查看胜率估算」可以比较三个深度。正式对局中，调整从引擎下一手生效。

| 棋室策略 | 适合怎样玩 |
| --- | --- |
| 基础搜索 | 默认选择。先试试能不能打赢它。没有权重时也能下棋。 |
| 弃子寻杀 | 尝试证明弃子后的强制杀，遇到有利的重复局面额外复查。没有排序器时先查将军着。 |
| 开局实验 | 需要配套模型、排序器和开局表。默认保留预设弃马路线。勾选「用激进度决定是否弃马」后，开局表只负责准备着。 |

选「开局实验」并勾选上述选项，点「试算是否弃马」。你执白时试试 15 → 16，你执黑时试试 19 → 20。不勾选时可点「直接从弃马局面练起」，这时表内着优先于滑块。棋室支持点选、拖动、翻转、悔棋和导出 PGN。「精彩复盘」可切换防守变化，方向键逐步查看。

## 实验结论

0.2.0 沿用从随机初始化开始训练的 68,261 参数学生模型。新增三条用实际胜负拟合的曲线和独立的弃子检查。用基础搜索从起点对 Maia-3 5M 的 500 档测试，0、3、20 三档各 128 盘全胜。两个对手档位的 768 盘共触发 13 手额外弃子，没有一手通过深度 16 严格复核。

另做了 1,152 盘只用开局准备着的对照。对模拟 500 档，0、3、20 各 191 胜 1 负。20 点档有 4 盘赢且走出经两次深算都合格的额外弃子，都来自同一局面。高档也有把胜局走输的反例。详见[0.2.0 实验结果与失败案例](docs/research/brilliance-risk.md)。

### 0.1 固定开局表的历史对照

| 从标准起点对 Maia-3 5M | 弃子寻杀 | 开局实验 | 赢且含严格合格弃子的盘数 |
| --- | --- | --- | --- |
| 500 档确认，各 192 盘 | 192 胜 | 192 胜 | 0 → 5 |
| 1500 档压力，各 64 盘 | 48 胜 4 和 12 负 | 51 胜 4 和 8 负 1 未决 | 0 → 1 |

500 档多出的 5 局只涉及两个开局局面和一种战术。1500 档曾出现保留准备着、取消弃马后反而多赢一盘的情况。模拟条件不能换算成人类等级分。在新实战样本上做的 16 次 CPU 训练表明，扩大样本量改善了网络排序，搜索后的严格合格弃子没有增加。保留实验开关，暂缓大规模 GPU 训练。

## 从源码运行

仓库不附带训练权重、原始训练资料、第三方引擎或对手。Windows PowerShell 中进入仓库根目录。使用 Python 3.12 与 uv。

```powershell
uv sync --locked --python 3.12 --extra learn --extra dev
$bf = '.\.venv\Scripts\brilliantfish.exe'
& $bf doctor
& $bf choose --moves e2e4 e7e5 g1f3 --depth 2 --nodes 6000
& $bf play --brilliance-risk 3
```

只使用无网络权重的启发式棋室时可省略 `--extra learn`。若要从零训练，另备 [Stockfish 19](https://stockfishchess.org/download/) 和所需网络。设置环境变量时换成本机可执行文件的真实路径。

```powershell
$env:BRILLIANTFISH_STOCKFISH = 'C:\Engines\stockfish.exe'
& $bf fetch
& $bf prepare
& $bf label --timeout 120
& $bf pack --output runs/pilot/my-cache
& $bf train --input runs/pilot/my-cache --epochs 2
& $bf train --input runs/pilot/my-cache --epochs 8 --resume
& $bf train-ranker
& $bf evaluate
$model = 'runs/pilot/student/best.safetensors'
$ranker = 'runs/pilot/student/ranker.json'
& $bf choose --model $model --proof-order learned --ranker $ranker --moves e2e4
& $bf play --model $model --ranker $ranker --brilliance-risk 3
```

- `fetch` 校验两份 Lichess CC0 压缩前缀，每份 2 MiB。上游题库会刷新。摘要变化时需要原快照才能按原实验重训。程序会拒绝自动换样本。
- 标注按分块恢复。`--epochs` 是目标总轮数。重复训练应另用输出目录。开局表需单独评审，见[复现手册第 6 节](docs/research/reproduce.md)。得到表后可给 `play` 添加 `--book runs/route-confirm/book.json`。
- 在 Lucas Chess 等支持 UCI 的棋盘里，添加 `.venv\Scripts\brilliantfish-uci.exe`。它优先使用指定的模型或环境变量 `BRILLIANTFISH_MODEL`，否则自动查找旁边的 `brilliantfish.safetensors`。相邻的 `brilliantfish-ranker.json` 与模型摘要匹配时，勾选 `Style` 启用学习排序和弃子寻杀，默认关闭。未配排序器时开关只对同分着偏好献子。UCI 遵守棋盘给出的预算，开局表和额外重复复查留在本地棋室。
- UCI 中用 `setoption name BrillianceRisk value 3` 设置激进度，与 `Style` 相互独立。`choose`、`match`、`play`、`uci` 都接受 `--brilliance-risk 3`。时间或节点不足时保留原着。见[参数与完整示例](docs/research/brilliance-risk.md)。
- 仅供离线练习和复盘。请勿在真人在线对局中使用引擎辅助。只运行来源可信的外部对手程序。

### 验证一手弃子

```powershell
& $bf audit --fen '2r3k1/3p1ppp/4Q3/8/8/8/1q4PP/4R2K w - - 0 34' --move e6e8
& $bf opportunities --fen 'r2q4/pp1n1kbp/3P2b1/6N1/6Q1/P3P3/6P1/4K2R b K - 1 21' --moves f7g8
.\.venv\Scripts\python.exe -m pytest -q
```

第一例白方 **Qe8+**，黑车只能吃后，白车回吃将死。把黑 h 兵移到 h6，同样的献后就有漏洞。另有 [14 个原创诊断局面](examples/diagnostics.jsonl)。根着分值以行棋方为准。`accepted` 和 `declined` 以防守方为准，后者包含其余防守，有时也包含另一种吃法。`strict_screen` 加查立即和棋、同格回收等边界。

## 研究记录

- [开工调研及数据授权](docs/research/prebuild.md) · [首轮 CPU 方案](docs/research/pilot-protocol.md) · [复核方案](docs/research/audit-plan.md)
- [新样本](docs/research/extension-plan.md) · [提名与证明](docs/research/proposal-plan.md) · [补查所有实际候选](docs/research/coverage-plan.md)
- [非将杀弃子](docs/research/middlegame-plan.md) · [风险反例与冻结](docs/research/temporary-freeze.md)
- [开局准备](docs/research/opening-plan.md) · [拒吃与续着](docs/research/continuation-plan.md) · [确认赛](docs/research/route-confirmation.md) · [压力赛](docs/research/stress-plan.md) · [分支重放](docs/research/opening-ablation.md)
- [独立月份学习曲线](docs/research/learning-curve-plan.md)
- [胜率换算与单步上限](docs/research/brilliance-risk-plan.md) · [回收与防守复查](docs/research/brilliance-recovery-plan.md) · [只准备开局的验证](docs/research/brilliance-opening-plan.md)

[早期关于 Chess.com 的公开问答](https://github.com/MikuMaster-c/BrilliantFish/blob/main/docs/research/chesscom-brilliant.md)仅保存为历史研究。其示例、棋谱、复盘、平台标签均排除在开发数据、训练、校准及评测之外。本项目没有关联或官方背书。

## 许可证

BrilliantFish 的自有代码、文档和随本项目发布的自训权重采用 [MITFC-1.0](LICENSE)（`LicenseRef-MITFC-1.0`）。这是源码可用许可。遵守条款可使用、修改、商用和分发。不得直接或间接交给 Claude 等受限系统处理，个人自用、第三方转发和零留存推理也在限制范围内。

分发时须保留 [LICENSE](LICENSE)、[NOTICE](NOTICE) 和适用的署名。[MITFC 发布版原文](https://github.com/MikuMaster-c/MITFC/tree/MITFC-1.0)由 MikuMaster-c 发布。NOTICE 保留上游许可文本的署名与条件。第三方引擎、依赖和资料仍适用各自条款。此前按旧版许可取得的授权不受本次切换影响。
