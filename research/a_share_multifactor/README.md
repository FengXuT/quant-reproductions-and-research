# 沪深主板五因子选股

模型按价值、现金流质量、承压日相对波动、中期动量和低换手等权打分，选择得分最高的五分之一股票。资金分为 20 份，每个交易日轮换一份。2024 年 10 月至 2026 年 7 月，策略扣费年化收益为 13.93%，同期中证 500 全收益指数为 13.58%。

下载后用浏览器打开[最终报告](REPORT.html)，可查看选股规则、分组收益、组合净值及市场下跌时的表现。

## 目录与运行

[five_factor_final.py](five_factor_final.py) 是个人五因子回测入口，[study.py](study.py) 计算评分，[portfolio.py](portfolio.py) 处理成交、持仓与费用，[fundamentals.py](fundamentals.py) 按披露时间整理财报。比赛版独立维护。

先按[承压因子项目](../../research/pressure_relative_volatility/)的说明准备上游行情 DuckDB 和指数文件。将个人研究目录的 data 放在本目录下，安装依赖后运行：

```powershell
python -m pip install -r requirements.txt
python five_factor_final.py
python report.py
```

本地 data 含 financial_states.parquet 和 market 下的市值、涨跌停面板。回测生成的逐日明细写入 results/five_factor_final。已有最终报告可直接离线阅读。重新采集原始财报可使用 python run.py --from-sources，需要安装 Poppler 的 pdftotext，在线数据版本可能变化。
