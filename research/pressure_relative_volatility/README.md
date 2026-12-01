# A 股承压日相对波动因子

个人单因子选股研究。在中证 500 当日及近五日均下跌时，衡量个股相对沪深主板同类的收益偏离。近 20 个交易日的承压日里，偏离越小，得分越高。

[单因子回测报告](FACTOR_REPORT.html)包含研究假设、选股规则、分组收益与扣费后的组合净值。2023 年 1 月至 2026 年 9 月，组合扣费年化收益为 11.29%，同期中证 500 全收益指数为 9.04%。

## 复算

在本目录安装依赖并执行以下命令。首次运行下载行情和指数数据，结果写入 outputs/factor。报告可下载后离线阅读。

```powershell
python -m pip install -r requirements.txt
python factor_backtest.py --download
```

[五因子选股研究](../a_share_multifactor/)沿用这里的指标和行情处理方法。研究思路的来源见[华泰期货研报复现](../../research_reports/02_huatai_stabilization/)。
