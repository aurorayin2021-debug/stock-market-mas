# 股票预测多智能体系统

系统预测美股下一交易日收盘价相对前一个交易日收盘价的方向。四个分析师提供报告，Reflection 回顾已完成的历史预测，Manager 汇总并输出 `UP`、`DOWN` 或 `INSUFFICIENT`。

| Agent | 输入 | 输出 |
| --- | --- | --- |
| News | 上一交易日至预测日前一天的全部去敏新闻标题 | 按事件组织的一份简报，关键事实附标题编号 |
| K-line | 预测日前 20 个交易日的 OHLCV 图和匿名技术统计 | 技术分析报告 |
| Relation | 2018–2020 年收益估计的标准转移熵及一日滞后相关，加上最近已知收益率 | 匿名 Top 30 关系表和简短解读 |
| Market | 预测日前 20 个交易日的 S&P 500、VIX 和 10 年期美债收益率 | 市场环境报告 |
| Reflection | 同一股票最近五个已过去交易日中的有效预测、分析和实际方向 | 历史反思 |
| Manager | 当日分析报告和可用的历史反思 | 方向和理由 |

新闻按自然日收集，跨周末或休市时合并该区间。新闻报告保存在 news/0001.json，其中 headlines 按 H001、H002 等编号顺序记录输入。实际涨跌只用来评价当日预测，以及在后续交易日复盘。

## 目录

- `agents/` 保存六个 Agent 及各自的提示词。
- `skills/stock-relationship/` 保存 Relation 的 `SKILL.md` 和计算脚本。`tools/relation_tool.py` 组装本地价格并返回匿名关系表。
- `tools/kline_tool.py` 计算窗口内价位、5 日振幅和成交量比较，以及收盘价相对可用均线的距离。
- `dataflows/` 读取数据、生成图表。`backtest/` 评价方向预测。
- `run_experiment.py` 是单日或区间实验入口。详细输入路径见 [数据说明](data/README.md)。
- `run_analysts.py` 和 `run_analysts_batch.py` 用于单独检查 News 和 K-line 的输入与输出。

## 服务器运行

```bash
conda env create -f environment.yml
conda activate stock-market-mas
cp .env.example .env
```

在 `.env` 填写本机推理服务地址和实际服务模型名。若本机服务启用了鉴权，再填写服务所需的 token。接口需支持 Chat Completions、图片输入和工具调用。

```bash
python run_experiment.py --prepare-only
python run_experiment.py --start 2021-02-02 --end 2021-02-03 --stocks BAC --workers 1 --run-id bac_smoke
python run_experiment.py --start 2021-02-02 --end 2021-03-31 --run-id us_feb_mar
```

默认输入目录为 `data/`，可用 `--data-root` 指定其他位置。输出缓存按 Agent 存在 `outputs/analysts_with_reasons/<run-id>/`，逐日 CSV 和准确率存在 `output_summary/<run-id>/`。中断后用相同的命令续跑，模型或实验口径变化时使用新的 `--run-id`。同一个 `run-id` 一次运行一个进程。
