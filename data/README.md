# 美股实验数据

运行前按以下路径放置研究数据。`--data-root` 可以指向单独的数据目录，目录内部结构按下表。

| 路径（相对 data 根目录） | 内容 |
| --- | --- |
| `US/news/masked/{股票}/{日期}` | 公历日 JSONL，每行只有 `created_at` 和去敏后的 `text`。空文件表示该日源数据无记录。首批随实验准备 2021-02-01 至 2021-03-30。 |
| `CMIN-Dataset/CMIN-US/price/raw/{股票}.csv` | CMIN-US 日行情，包含 `Date`、`Open`、`High`、`Low`、`Close`、`Volume`。保留 2018–2021 年行情。 |
| `US/market_index/sp500_2018_2021.csv` | `date,close` 两列，包含实际交易日、按日排序。保留 2018–2021 年序列。 |
| `US/market_index/market_context_2018_2021.csv` | 按 S&P 500 交易日对齐的 `date,sp500_close,vix_close,dgs10_pct`。保留缺失值，收益率使用百分比单位。 |
| `US/labels_clean/{预测日期}.csv` | `run_experiment.py --prepare-only` 由行情和交易日历生成；方向以相邻市场交易日的 Close 计算。 |

股票代码仅按大小写对齐。找不到对应证券的代码记录为 `news_only` 或 `price_only`。当前日实际收益和方向留在本地评价流程，Reflection 只读取已过去交易日的结果。

数据来源见 [CMIN-Dataset](https://github.com/BigRoddy/CMIN-Dataset)、[CMIN 论文](https://aclanthology.org/2023.acl-long.679/) 和 [FRED SP500 序列](https://fred.stlouisfed.org/series/SP500)。FRED 页面列出了指数数据的再分发条款。公开仓库通过这份说明记录数据来源和布局，研究数据保存在获准访问的环境。

Market Agent 的新增数据来自 [FRED VIXCLS](https://fred.stlouisfed.org/series/VIXCLS) 和 [FRED DGS10](https://fred.stlouisfed.org/series/DGS10)。三联图使用预测日前最近 20 个交易日。S&P 500 首日设为 100，VIX 保留原刻度，国债收益率以窗口内首个有效读数为基准，显示基点变化。
