# 在 Windows 复现妙手激进度实验

[返回研究报告](brilliance-risk.md)

个人试玩或调节滑块无需运行实验。以下步骤按 0.2.0 的原始研究顺序执行，使用 PowerShell 7.4 以上、Git 完整历史和 Windows 的 `tar.exe`。只下载源码压缩包时，可以验证交付版和运行测试，重放历史版本还需要第 2 节的三个 Git 提交。

## 1. 输入

在独立的 0.2.0 工作副本中从仓库根目录开始。按[CPU 复现手册](reproduce.md)第 1 至 7 节准备相同的样本、模型、排序器、教师、Maia-3 和开局表。保持同一终端里的 `$Py`、`$Checkpoint`、`$Deps`、`$Source` 和环境变量。既有基线结果也可直接使用，须保留母局和抽样位置。对局中对手只在本机运行。复核需要 Stockfish 19 及匹配网络。

- [实战档案摘要和下载范围](../../experiments/win_calibration.py)已固定。校准取四个月各 8 MiB。抽样取 2026 年 2、3、8、9、10 月各 2 MiB 和 11 月 4 MiB。样本存放在 `runs/win-risk/raw`。只从有完整记录的对局中抽样。
- `runs/pilot/student` 下使用 `best.safetensors` 和 `ranker.json`，可对照[模型卡](../model-card.md)中的摘要。首次训练的张量等价不一定意味着文件头字节相同。使用 `runs/route-confirm/book.json` 研究原表，其摘要为 `082804427e49a9a1835ba5be3568db100581d98d94057529f91459cfe473b002`。试玩包表额外包含两个文件摘要。
- 复现时使用独立目录保留初次结果。下方命令默认以 `runs` 为根。生成预测、汇总或重新复核会写到对应目录，比赛脚本可以接着跑已完成的分组。不要混用不同版本的旧文件。

```powershell
& $Py -B -m experiments.win_calibration --workers 8
& $Py -B -m experiments.win_calibration --auxiliary --workers 8
foreach ($Panel in @('development','check','august','september','october','november')) {
    & $Py -B -m experiments.risk_audit prepare $Panel
}
```

核对 `runs/win-risk/calibration.json` 和 `auxiliary.json` 与[主要](../results/win-calibration.json)、[辅助](../results/win-auxiliary.json)统计。按指定顺序准备六个月份，后面的抽样会排除前面已使用的母局与局面。每月应当得到 3,072 行，不能调低配额填补缺失样本。

## 2. 还原冻结时的三个选择器

初版用 `00ef1b3`，回收版用 `3e98b0a`，防守版用 `0bbdf50`。最后一个快照与交付版的选择器相同，棋室仍是增加开局准备选项前的版本。按当时的代码指纹重建对局后，再用当前棋室核对全部落子。这些命令将文件提取到独立目录，不切换工作分支。

```powershell
$Snapshots = Join-Path (Get-Location) ("runs/risk-code-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $Snapshots | Out-Null
foreach ($Revision in @('00ef1b3','3e98b0a','0bbdf50')) {
    $Dir = Join-Path $Snapshots $Revision
    $Archive = Join-Path $Snapshots "$Revision.tar"
    New-Item -ItemType Directory -Path $Dir | Out-Null
    git archive --format=tar --output="$Archive" $Revision src experiments
    tar.exe -xf "$Archive" -C "$Dir"
}
$First = Join-Path $Snapshots '00ef1b3'
$Recovery = Join-Path $Snapshots '3e98b0a'
$Defence = Join-Path $Snapshots '0bbdf50'
$Current = (Resolve-Path -LiteralPath 'src').Path
```

逐组检查上限和候选，复核所有改变的着法。当前工作副本提供实验脚本，`PYTHONPATH` 指定引擎。首轮的开发月份只做深度 16，其余两次复核分别保存。

```powershell
foreach ($Variant in @($First, $Recovery, $Defence)) {
    $env:PYTHONPATH = "$Variant\src;$Deps;$Source"
    $Panels = if ($Variant -eq $First) {
        @('development','check','august','september')
    } else {
        @('august','september','october','november')
    }
    foreach ($Panel in $Panels) {
        & $Py -B -m experiments.risk_audit predict $Panel --workers 4
        & $Py -B -m experiments.risk_audit score $Panel
        if ($Panel -ne 'development') {
            & $Py -B -m experiments.risk_audit score $Panel --review-depth 20
        }
    }
}
```

不同选择器使用同一局面清单。预测记录含 21 档选择、未舍入价格和额外节点数。后两个版本在单独的子目录保存结果。审核程序还会比较每版的原始走法。

## 3. 对局与重放

初版的 384 盘由当时的实验脚本产生。这里专门使用 `-P` 让历史脚本优先加载。其余命令使用当前仓库的实验脚本。回收版与防守版对照的是同一批对局，发生分歧的棋局按原种子重打。教材的五个起始局面直接读取棋室页面。

```powershell
$env:PYTHONPATH = "$First\src;$First;$Deps;$Source"
& $Py -B -P -m experiments.risk_games $Checkpoint --workers 4

$env:PYTHONPATH = "$Recovery\src;$Deps;$Source"
& $Py -B -m experiments.risk_games $Checkpoint --workers 4
& $Py -B -m experiments.risk_studies $Checkpoint --workers 3

$env:PYTHONPATH = "$Defence\src;$Deps;$Source"
& $Py -B -m experiments.risk_replay confirmation $Checkpoint --workers 4
& $Py -B -m experiments.risk_replay studies $Checkpoint --workers 4

$env:PYTHONPATH = "$Current;$Deps;$Source"
& $Py -B -m experiments.risk_games $Checkpoint --prepare --workers 5
foreach ($Suite in @('confirmation','studies','preparation')) {
    & $Py -B -m experiments.risk_verify $Suite --workers 3
}
& $Py -B -m experiments.replay_practice --workers 3
& $Py -B -m experiments.risk_report --out runs/win-risk/results.json
```

`--prepare` 使用原开局表的准备着，分别检查深度 16 和 20。[新增赛程方案](brilliance-opening-plan.md)含对照定义。`risk_verify` 核对三组最终对局的全部引擎决策，包括节点数、走法、解释和价格。`replay_practice` 则复核 0.1 棋室的 512 盘对局。确认当前 `PYTHONPATH` 已恢复到交付版再运行汇总。

与[公开汇总](../results/brilliance-risk.json)逐项对照。先看输入、样本摘要、选择器、母局去重、选择和复评，再看每个档位的比赛结果。复现结果如有差异，保留本地记录并注明环境。原始对局、外部对手和模型不随 Git 仓库分发。

## 4. 生成独立的滑块演示

```powershell
& $Py -B -m experiments.risk_preview --out runs/BrilliantFish-Risk.html
```

这一步读取配套学生模型、排序器与仓库公开的例题统计，核对每一档的选择和接受弃子后的实际回应。打开生成的 HTML 即可在离线环境切换预先计算的两条变化并导出 PGN。要自由落子请使用实时棋室。
