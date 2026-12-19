# 股票预测多智能体系统

系统预测美股下一交易日收盘价相对前一个交易日收盘价的方向。四个分析师提供报告，Reflection 回顾已完成的历史预测，Manager 汇总并输出 `UP`、`DOWN` 或 `INSUFFICIENT`。

| Agent | 输入 | 输出 |
| --- | --- | --- |
| News | 上一交易日至预测日前一天的全部去敏新闻标题 | 按事件组织的一份简报，关键事实附标题编号 |
| K-line | 预测日前 20 个交易日的 OHLCV 图和匿名技术统计 | 技术分析报告 |
| Relation | 截至预测日前一交易日的 504 个日收益率、关联股最近收益和同一预测窗口的 News 与 K-line 简报 | 匿名 Top 5 关系表和简报 |
| Market | 预测日前 20 个交易日的 S&P 500、VIX 和 10 年期美债收益率 | 市场环境报告 |
| Reflection | 同一股票最近五个已过去交易日中的有效预测、分析和实际方向 | 历史反思 |
| Manager | 当日分析报告和可用的历史反思 | 方向和理由 |

新闻按自然日收集，跨周末或休市时合并该区间。新闻报告保存在 news/0001.json，其中 headlines 按 H001、H002 等编号顺序记录输入。实际涨跌只用来评价当日预测，以及在后续交易日复盘。

同一预测日，每只股票的 News 和 K-line 简报各生成一次。Relation 通过匿名别名读取 Top 5 股票的简报。缺少关联股新闻文件时，标为缺失并保留其 K-line 简报。每个预测日所用的滚动关系窗口包含此前连续 505 个市场交易日的收盘价。

## 目录

- `agents/` 保存六个 Agent 及各自的提示词。
- `skills/stock-relationship/` 保存 Relation 的 `SKILL.md` 和计算脚本。`tools/relation_tool.py` 组装本地价格并返回匿名关系表。
- `tools/kline_tool.py` 计算窗口内价位、5 日振幅和成交量比较，以及收盘价相对可用均线的距离。
- `dataflows/` 读取数据、生成图表。`backtest/` 评价方向预测。
- `run_experiment.py` 是单日或区间实验入口。详细输入路径见 [数据说明](data/README.md)。
- `run_analysts.py` 和 `run_analysts_batch.py` 用于单独检查 News 和 K-line 的输入与输出。

## 运行实验

```bash
conda env create -f environment.yml
conda activate stock-market-mas
cp .env.example .env
```

将服务地址和凭据配置在本地 `.env` 中。接口需支持 Chat Completions、图片输入和工具调用。

```bash
python run_experiment.py --prepare-only
python run_experiment.py --start 2021-02-02 --end 2021-02-03 --stocks BAC --workers 1 --run-id bac_smoke
python run_experiment.py --start 2021-02-01 --end 2021-02-28 --model deepseek-flash --workers 8 --run-id us_2021_02_deepseek_flash_top5
```

默认预测范围是 2021 年 2 月，按交易日历运行 2 月 1 日至 2 月 26 日的 19 个交易日。未指定模型时先读取 `MODEL_NAME`，再回退到 `deepseek-flash`。默认输入目录为 `data/`，可用 `--data-root` 指定其他位置。输出缓存按 Agent 存在 `outputs/analysts_with_reasons/<run-id>/`，逐日 CSV 和准确率存在 `output_summary/<run-id>/`。中断后用相同的命令续跑，模型或实验口径变化时使用新的 `--run-id`。同一个 `run-id` 一次运行一个进程。
