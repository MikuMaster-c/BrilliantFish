# 在 Windows 复现 CPU 实验

用 [BrilliantFish 源码仓库](https://github.com/MikuMaster-c/BrilliantFish) 的独立工作副本，从仓库根目录开始。记下 `git rev-parse HEAD`。以下各段在同一 PowerShell 7.4 或更高版本会话中依次执行。完整流程含 768 盘预设对局和多次引擎复核。只想重训模型可做完第 2 节。整套流程使用 CPU。

## 1. 固定环境和数据

安装 [uv](https://docs.astral.sh/uv/)，另备 [Stockfish 19](https://github.com/official-stockfish/Stockfish/releases/tag/sf_19) 及其所需网络。把示例路径换成本机程序。正式试验使用 Windows x64、CPython 3.12.6、PyTorch 2.9.1+cpu 和 NumPy 1.26.4。

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:PYTHONHASHSEED = '42'
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:BRILLIANTFISH_STOCKFISH = (Resolve-Path -LiteralPath 'C:\Engines\stockfish.exe').Path
uv sync --locked --python 3.12.6 --extra learn --extra dev
$Py = (Resolve-Path -LiteralPath '.venv\Scripts\python.exe').Path
$Bf = (Resolve-Path -LiteralPath '.venv\Scripts\brilliantfish.exe').Path
$Model = 'runs/pilot/student/best.safetensors'
$Ranker = 'runs/pilot/student/ranker.json'
& $Bf doctor
Get-FileHash -LiteralPath $env:BRILLIANTFISH_STOCKFISH -Algorithm SHA256
& $Bf fetch
& $Bf prepare
& $Bf label --timeout 120
```

`fetch` 从 [Lichess CC0](https://database.lichess.org/) 各取压缩档开头 2 MiB。首轮需要题库 `puzzles.part.zst` 和 2026 年 11 月实战 `standard.part.zst`。后续各月命名如 `standard-2026-10.part.zst`。含学习曲线补试在内共九个文件，合计 18 MiB。已有完整匹配的文件放在 `runs/raw/` 即可离线读取。[初始与后续月份摘要](../../src/brilliantfish/fetch.py)和[开局月份摘要](../../experiments/opening_data.py)已固定。若上游更新了题库或不再返回指定字节，须另备旧快照才能精确复现。保留原始字节，勿重新压缩。

`label` 按 64 行分块。中断后重复同一条命令。对照 `runs/pilot/` 下的 `positions.manifest.json` 与 `labels.manifest.json`，原运行有 8,191 个局面，训练、验证、测试分别为 6,546、849、796。

| 核对项 | 原运行 SHA-256 |
| --- | --- |
| Stockfish 19 可执行文件 | `45bc8e4969147db9c2eb533810637994619bff0eacc81ccfd9854394901bcbd0` |
| `positions.jsonl` | `52499ddf363b004aa55c9ff365c2aec7b12f03e16ddf7d86bb1f9b51ca323013` |
| `labels.jsonl` | `2e81f6b97de6c9528eb3d828cb5b36077fb4dec1a3baeb09480b2e167d01dcf1` |

## 2. 训练、断点恢复和对照

```powershell
& $Bf train --epochs 2
& $Bf train --epochs 8 --resume
& $Bf train --epochs 8 --style-weight 0 --output runs/pilot/no_style_loss
& $Py -m experiments.replicate
& $Bf doctor --model $Model
Get-FileHash -LiteralPath $Model -Algorithm SHA256
```

`--epochs` 是目标总轮数。恢复读取同目录的 `resume.safetensors`，仅可改变总轮数。原运行按验证集策略损失选中第 4 轮，模型有 68,261 个参数。`experiments.replicate` 自行把 JSONL 打包到 `runs/pilot/cpu-cache`，在 `cpu-replica` 另训两轮再恢复到第八轮。检查 `replicated-cache.json` 中 `best_identical`、`latest_identical`、`resume_identical` 均为 `true`，模型张量指纹为 `ec2a74396b6b7b16c8caafc0604b16772c8585fc4153029791aed916cb0ea905`。

**先决定要对照哪个快照。** 原学生文件 SHA-256 为 `17b26b5792c6355f20850fea234684c8a640643cfc86f4ebc983fbfaab996c84`。safetensors 元数据次序可能改变文件摘要，数值一致性看张量指纹。公开 Git 不含权重。持有个人交付包时，如需跟原快照逐字节对齐，先保存自己训练的副本，核对张量一致后，在独立复现目录把原始学生文件放到 `$Model`，再运行下段。若同时采用包中的原排序器，将其放到 `$Ranker` 并跳过 `train-ranker`。记录所用文件来自复训还是原包。

```powershell
& $Bf train-ranker
Get-FileHash -LiteralPath $Ranker -Algorithm SHA256
& $Py experiments/holdout.py
& $Py experiments/recheck.py --depth 16
& $Py experiments/opportunities.py --depth 10
```

排序器只使用首轮训练组，原文件摘要为 `441e885d3cf3a3aa6be7ae9cbf253fd615e63bc59cb18d1ff8ec75e0eb19c74e`。检查 `runs/pilot/` 下的 `held-out.json`、`decisions.json`、`recheck-d16.json` 和 `opportunities-d10.json`。`train-ranker` 拒绝覆盖已存在的结果。第一次使用新权重或新输入时请另开工作副本，避免沿用旧评测。

## 3. 开发集与确认集

下面的命令先锁定走法，再读教师评分。使用 `-m experiments.…` 的模块依赖相对导入，要在仓库根目录调用。

```powershell
& $Bf fetch --extension
& $Py -m experiments.challenge prepare
foreach ($Stage in @('dev', 'confirm')) {
    & $Py -m experiments.tactical $Stage --only predict
    & $Py -m experiments.challenge $Stage
    & $Py -m experiments.tactical $Stage --only score
}
Get-FileHash -LiteralPath 'runs/confirm/ranked-predictions.json' -Algorithm SHA256
```

`dev` 用 10 月，`confirm` 用 9 月，各 1,664 个局面。`tactical.json` 记录深度 12 已审集合的命中。另做[深度 16 补查](coverage-plan.md)，它覆盖所有排序的第一提名和最终选择。

```powershell
& $Py -m experiments.coverage_audit --workers 4
```

补查严格要求原确认预测文件的 SHA-256 为 `cf177eca834f0eb724266081ac84151074200053fdce0242289eda270269f418`。文件包含浮点数和权重文件摘要，换平台可能出现差异。若无法还原该快照，可在独立工作副本先登记新预测摘要、环境和版本，再把该副本 [coverage_audit.py](../../experiments/coverage_audit.py) 的 `FROZEN` 设为新登记值，单独运行并标明为新实验。保留原快照限制。跳过补查仍能做后续比赛，但最终汇总需要 `runs/confirm/coverage-d16.json`。

## 4. 准备 Maia-3 本地对手

Maia-3 是独立 UCI 对手。它的 500 和 1500 是采样条件，不能换算为真人等级分。另备 [Maia-3 固定版源码 ZIP](https://codeload.github.com/CSSLab/maia3/zip/1e13597c42d4858b7cfd7cfdae01e297263364b2) 和 [5M 权重](https://huggingface.co/UofTCSSLab/Maia3-5M/resolve/b6559de2398d7140b985f28fd2c19fb5e47ddabe/maia3-5m.pt)。遵循各自条款，参见[源码与许可](https://github.com/CSSLab/maia3/tree/1e13597c42d4858b7cfd7cfdae01e297263364b2)和[模型说明](https://huggingface.co/UofTCSSLab/Maia3-5M/tree/b6559de2398d7140b985f28fd2c19fb5e47ddabe)。第三方程序、权重和逐局记录均不进入 Git。

将两个文件放进仓库外的独立目录，分别命名为 `source.zip`、`maia3-5m.pt`，修改下方 `$Maia`。源码和依赖只需准备一次。

```powershell
$Maia = (Resolve-Path -LiteralPath 'C:\Engines\maia3-eval').Path
$Zip = Join-Path $Maia 'source.zip'
$Checkpoint = Join-Path $Maia 'maia3-5m.pt'
$Source = Join-Path $Maia 'maia3-1e13597c42d4858b7cfd7cfdae01e297263364b2'
$Deps = Join-Path $Maia 'deps'
if ((Get-FileHash -LiteralPath $Zip).Hash -ne 'f5210ea0481aba514d58524f50283496b13e219a715143f97d2d0a62b5e9e3ce') {
    throw 'Maia-3 source archive mismatch'
}
if ((Get-FileHash -LiteralPath $Checkpoint).Hash -ne 'ba14208b2992d85502f5fb501934abf6aaaeb355e9f3fdf90e326911f562524f') {
    throw 'Maia-3 checkpoint mismatch'
}
if (-not (Test-Path -LiteralPath $Source)) {
    Expand-Archive -LiteralPath $Zip -DestinationPath $Maia
}
uv --no-config pip install --python $Py --target $Deps --no-deps --link-mode copy 'chess==1.11.2' 'python-chess==1.999'
```

同一会话中设置以下变量。`--command` 必须放在各条比赛命令末尾，`{seed}` 由比赛程序按每盘种子替换。保留参数数组和绝对路径，可处理有空格的目录。

```powershell
$env:PYTHONPATH = "$Deps;$Source"
$env:HF_HUB_OFFLINE = '1'
$env:HF_HUB_DISABLE_IMPLICIT_TOKEN = '1'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:TORCH_FORCE_WEIGHTS_ONLY_LOAD = '1'
$BaseArgs = @(
  $Py, '-B', '-s', '-P', '-u', '-m', 'maia3.uci',
  '--model', 'maia3-5m', '--checkpoint-path', $Checkpoint,
  '--local-files-only', '--device', 'cpu', '--use-uci-history', '--seed', '{seed}'
)
$Sampling = @('--temperature', '1.0', '--top-p', '1.0', '--multipv', '1')
$Maia500 = $BaseArgs + @('--elo', '500') + $Sampling
$Maia1500 = $BaseArgs + @('--elo', '1500') + $Sampling
'uci', 'isready', 'quit' | & $Py -B -s -P -u -m maia3.uci --model maia3-5m --checkpoint-path $Checkpoint --local-files-only --device cpu --use-uci-history --seed 42 --elo 500 --temperature 1.0 --top-p 1.0 --multipv 1
```

确认出现 `uciok` 和 `readyok`。正式比赛每盘重启对手，发送完整棋局历史。棋局进行中 BrilliantFish 不调用 Stockfish。

## 5. 四组基线比赛及非将杀实验

每组使用 10 个开局，两个版本各执两色，共 40 盘。默认两层、6,000 个搜索节点。后两组的实验方另有最多 3,000 次将杀证明探测。

```powershell
$Proof = @('--proof-order', 'learned', '--ranker', $Ranker)
& $Bf match runs/pilot/capture.jsonl --model $Model --seeds 42 --opponent capture
& $Bf match runs/pilot/maia3-5m-500.jsonl --model $Model --seeds 42 --opponent maia3-5m-500 --command @Maia500
& $Bf match runs/pilot/proof-500.jsonl --model $Model @Proof --seeds 2718 --opponent maia3-5m-500 --command @Maia500
& $Bf match runs/pilot/proof-1500.jsonl --model $Model @Proof --seeds 2027 --opponent maia3-5m-1500 --command @Maia1500
& $Py experiments/verify_games.py
& $Py experiments/opportunities.py --match runs/pilot/maia3-5m-500.jsonl
```

`match` 要求新的输出文件。四组完成后，`verify_games.py` 生成深度 12 和 16 的逐局审核及 PGN，挑选通过或已有其他稳赢走法的候选追加深度 20 复核。最后一条命令单独检查 500 档首组基础版的已走局面。

```powershell
& $Py -m experiments.challenge middle
foreach ($Stage in @('aug', 'jul')) {
    & $Py -m experiments.temporary $Stage --only choose
    & $Py -m experiments.challenge $Stage
    & $Py -m experiments.temporary $Stage --only score
}
& $Py -m experiments.temporary replay
& $Py -m experiments.temporary_deep
```

8 月和 7 月各 1,024 个实战局面。`replay` 重放已看过的 500 档基础版决策，仅作反事实诊断。`runs/pilot/temporary-deeper.json` 保存换招的深度 20 复核。这个分支没有接入对弈策略，参见[冻结理由](temporary-freeze.md)。

## 6. 冻结开局表、确认赛和压力测试

用 6 月频次建表，冻结后用 5 月样本评估覆盖。首轮 24 个种子从 11101 到 11124。开局实验从标准起点出发，每个种子四盘，基础搜索和将杀证明合用 6,000 节点。

```powershell
& $Py -m experiments.opening_scan --workers 4
& $Py -m experiments.opening_book build --workers 4
& $Py -m experiments.opening_book evaluate
& $Py -B -s -P -u experiments/opening_match.py all --workers 4 --command @Maia500
```

确认 `runs/route/book.json` 有 4 条准备、5 条目标。保留第一轮 96 盘。检查每个目标后对方所有合法应手及我方下一手，核对重复局面，再冻结第二版开局表。

```powershell
& $Py -m experiments.continuations --workers 4
& $Py -m experiments.repetition
& $Py -m experiments.prepare_routes --workers 4
Get-FileHash -LiteralPath 'runs/route-confirm/book.json' -Algorithm SHA256
& $Py -B -s -P -u experiments/route_confirm.py all --workers 4 --book runs/route-confirm/book.json --output runs/route-confirm/match --command @Maia500
& $Py -B -s -P -u experiments/stress_match.py all --workers 4 --command @Maia1500
```

第二版原表摘要为 `082804427e49a9a1835ba5be3568db100581d98d94057529f91459cfe473b002`，含 4 条准备、16 条目标和 300 条后续。[确认赛](route-confirmation.md)使用种子 12001–12096，384 盘。[压力测试](stress-plan.md)沿用第二版表，使用 13001–13032，128 盘。两组均允许符合条件的重复局面再用至多 18,000 节点复查。

三个比赛脚本的 `all` 依次执行 `play` 和 `audit`。中断后可用原命令续跑，程序检查种子分片、输入、代码和命令摘要。更换机器、绝对路径、模型或代码后应从全新目录开始。只复查棋局时，把 `all` 换成 `audit` 并移除 `--command` 和之后的参数。核对 `runs/route/`、`runs/route-confirm/`、`runs/stress/` 各自 `match/` 里的 `games.jsonl`、`games.d16.pgn` 和 `results.json`。三组分开解读。

### 分支重放和试玩核对

下列命令使用与原赛完全相同的解释器、对手、路径和代码字节。事后消融要求两个正式赛程的棋谱和事件摘要都与预先锁定值相同。若从不同系统重新建赛，不能把新输出接到旧分片。代码的行尾也会影响原赛配置摘要。学习曲线和正式比赛的初始模型从头复现时，优先核对张量指纹。

```powershell
& $Py -B -s -P -u experiments/opening_ablation.py plan --checkpoint $Checkpoint
& $Py -B -s -P -u experiments/opening_ablation.py all --checkpoint $Checkpoint
& $Py -m experiments.reachability
& $Py -m experiments.replay_practice --workers 4
```

[事后消融](opening-ablation.md)只重放 9 个实际改变的分支。后两条命令核对 7 条可达的开局目标历史和两组正式赛里棋室应重现的 12,923 次落子，不需要重新启动 Maia 或教师。

## 7. 另一次 CPU 学习曲线

[预设方案](learning-curve-plan.md)用 4 月另取的随机实战和按实际弃子筛选的两个层次。以下命令需要此前样本清单、开局频次表与原始 5 月档案。运行 16 个新模型。交付的种子 42 模型不改动。预测和教师标注可以分别运行，汇总必须在预测文件冻结之后。

```powershell
& $Py -m experiments.curve_data prepare
& $Py -m experiments.curve_train --workers 4
& $Py -m experiments.curve_predict --workers 6
& $Py -m experiments.curve_data label
& $Py -m experiments.curve_audit --workers 5
& $Py -m experiments.curve_score
```

4 月样本表摘要为 `75346a3bedd5434d4d5b56a1d2a906e0ce8bcb46c092a7dc39e7755cc1a7eccd`。原机共有 1,024 个自然层和 512 个筛选层决策，133 个实际选择有分歧的局面用深度 16 重查。输出为 `runs/curve/results.json`。选用更少并行进程只会减少同时工作的任务数。

## 8. 第二引擎和总表

另备 [Patricia 4.0](https://github.com/Adam-Kulju/Patricia/tree/601a91f03adb6f3a35941d00a001ed440dd853dd)，原试验用 Lucas Chess 所附版本，程序 SHA-256 为 `942cc48ec6017a2612bede52c90f59fe5e6b147461903163fb253e358be12cf0`。它在深度 16 和 20 复核 500 档确认赛的指定改动及两道新增杀棋，只比较排名。

```powershell
$Patricia = (Resolve-Path -LiteralPath 'C:\Engines\Patricia.exe').Path
& $Py experiments/patricia.py --engine $Patricia --workers 3
& $Py -m experiments.report --out runs/cpu-results.json
```

汇总读取前述目录，检查数据划分、模型与输入对应关系、比赛和评审摘要。前五组共 13,567 个不同局面、12,974 个母局。加上学习曲线的 4 月样本应为 15,103 个局面、14,510 个母局。计时、命令摘要和部分文件摘要依赖硬件与环境，优先逐项比较样本数、张量、选着、胜和负、未决与经复核的弃子。若已有另一份总表，保留它并为 `--out` 选择新的 JSON 文件名。

公开脚本不生成原机的资源采样和独立棋库重放日志，总表不依赖这些本地脚本。公开 Git 不包含原始快照、对局明细、第三方引擎或权重。缺少固定快照时应注明差异，不能将另一批数据的结果归入原试验。
