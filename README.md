# BrilliantFish

BrilliantFish 是一个国际象棋 AI 实验项目，目标是在保持胜算的前提下，走出更多值得标记为 `!!` 的精彩着法。

## 研究思路

- 用 Stockfish 复核候选着法，检验对手采取最佳应对后，弃子或战术组合是否依然成立。
- 在胜算接近的候选着法中，优先选择有战术创意的走法。
- 在相同对手和用时下，比较胜率与每局精彩着法数，评估棋风变化对棋力的影响。

项目处于规划阶段。精彩着法的判定标准将由项目自行定义。

## 调研记录

- [Chess.com 怎样判定精彩着法（!!）](docs/research/chesscom-brilliant.md) · [三组复盘棋谱](docs/research/brilliant-examples.pgn)

## 许可证

本项目采用 [MIT + NO CLAUDE License 1.0](LICENSE)（`LicenseRef-MITNC-1.0`）。第 2 条将 Anthropic 及条款定义的相关主体排除在授权范围之外。其他使用者可按条款商用和再分发。

[上游 v1.0 原文](https://github.com/the-shop/mitnc/blob/5230ebdd3ca877695d18482a0c079fd1074df595/LICENSE)仅替换了版权署名。第三方引擎和资料按各自的许可或使用条款处理。
