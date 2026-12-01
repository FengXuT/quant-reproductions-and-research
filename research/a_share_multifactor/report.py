"""生成个人研究版的多因子选股回测报告。"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
START = "2024-10-01"
END = "2026-07-31"
PERIODS = {"样本外": "2024 年 10 月至 2026 年 7 月"}
MODELS = {"VQPML": "五因子"}

def table(headers, rows):
    head = "".join(f"<th>{cell}</th>" for cell in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f"<div class='table'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def run():
    trial = OUT / "five_factor_final"
    reference = ROOT.parents[1] / "research_reports/02_huatai_stabilization/FACTOR_REPORT.html"
    css = reference.read_text(encoding="utf-8").split("<style>", 1)[1].split("</style>", 1)[0]
    scores, returns, stress, groups = [], [], [], []
    tapes = {}
    for model, name in MODELS.items():
        path = trial if model == "VQPML" else OUT
        daily = pd.read_csv(path / "daily_ic.csv.gz")
        portfolio = pd.read_csv(path / "portfolio.csv.gz")
        grouped = pd.read_csv(path / "groups.csv.gz")
        for tag, period in PERIODS.items():
            tape = portfolio[(portfolio.segment == tag) & (portfolio.model == model)].set_index("date").sort_index()
            tape = tape.loc[START:END]
            tapes[tag, model] = tape
            end = tape.index[-1]
            ic = daily.loc[(daily.segment == tag) & (daily.model == model) & (daily.date >= START) & (daily.exit_date <= end), "ic"].dropna()
            scores.append([period, name, len(ic), f"{ic.mean():.3f}", f"{ic.mean()/ic.std():.3f}", f"{(ic>0).mean():.1%}"])
            annual = (tape.nav.iloc[-1]/tape.nav.iloc[0])**(252/(len(tape)-1))-1
            bench = (tape.benchmark.iloc[-1]/tape.benchmark.iloc[0])**(252/(len(tape)-1))-1
            returns.append([period, name, f"{annual:.2%}", f"{bench:.2%}", f"{100*(annual-bench):+.2f}", f"{-(tape.nav/tape.nav.cummax()-1).min():.2%}"])
            if tag == "样本外":
                g = grouped[(grouped.segment == tag) & (grouped.model == model) & (grouped.date >= START) & (grouped.exit_date <= end)]
                means = g[[f"G{i}" for i in range(1,6)]].mean()
                groups.append([name, *(f"{x:.2%}" for x in means), f"{100*(means.iloc[-1]-means.iloc[0]):+.2f}"])
    for tag, period in PERIODS.items():
        b = tapes[tag, "VQPML"].benchmark
        trough = (b/b.cummax()-1).idxmin()
        worst = b.pct_change().idxmin()
        for event, start, stop in [("最大一轮下跌", b.loc[:trough].idxmax(), trough), ("最大单日下跌", b.index[b.index.get_loc(worst)-1], worst)]:
            row = [event, f"{start} 至 {stop}", f"{b[stop]/b[start]-1:.2%}"]
            for model in MODELS:
                nav = tapes[tag, model].nav
                row.append(f"{nav[stop]/nav[start]-1:.2%}")
            stress.append(row)

    # 以同一起点比较实际净值，坐标轴保留原始净值尺度。
    final = tapes["样本外", "VQPML"]
    lines = [(final.nav, "五因子组合", "#165c69"),
             (final.benchmark, "中证 500 全收益", "#53616b")]
    ymax = max((s/s.iloc[0]).max() for s,_,_ in lines)
    ymin = min((s/s.iloc[0]).min() for s,_,_ in lines)
    chart = ["<svg viewBox='0 0 840 255' role='img' aria-label='五因子与中证500的累计净值'>"]
    for value in range(int(ymin*10)+1, int(ymax*10)+1):
        y = 210-185*(value/10-ymin)/(ymax-ymin)
        chart.append(f"<path d='M44 {y}h780' stroke='#dce4e7'/><text x='3' y='{y+4}'>{value/10:.1f}</text>")
    for s,_,color in lines:
        points = " ".join(f"{44+780*i/(len(s)-1):.1f},{210-185*(v-ymin)/(ymax-ymin):.1f}" for i,v in enumerate(s/s.iloc[0]))
        chart.append(f"<polyline points='{points}' fill='none' stroke='{color}' stroke-width='2'/>")
    chart.append("<text x='44' y='241'>2024 年 10 月</text><text x='824' y='241' text-anchor='end'>2026 年 7 月</text></svg>")
    legend = "　".join(f"<span style='color:{c}'>━ {n}</span>" for _,n,c in lines)
    page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>哪些沪深主板股票值得买入？多因子选股回测</title><style>{css}</style></head><body><main>
<header><h1>哪些沪深主板股票值得买入？</h1><p class="subtitle">沪深主板五因子选股</p>
<p class="lede">2024 年 10 月至 2026 年 7 月，五因子组合扣费后年化收益为 {returns[-1][2]}，同期中证 500 全收益指数为 {returns[-1][3]}，相差 {returns[-1][4]} 个百分点。组合最大回撤为 {returns[-1][5]}。</p><p class="small">验证期为 2019 年 1 月至 2024 年 9 月底。组合从现金开始建仓。</p></header>
<h2>研究假设</h2><p>市场下跌时，有些股票的涨跌幅始终接近同类，有些却忽高忽低。前一类股票随后一个月的收益往往更高。在这些股票中，如果进一步挑选价格相对便宜、盈利有现金流支撑的公司，能否提高组合收益？如果再要求股价此前走势较强、换手较低，又会怎样？</p>
<h2>因子和回测口径</h2>
{table(["选股依据","怎样打分"],[["承压表现","近 20 个交易日内，找出中证 500 当日和近五日均下跌的日子。个股涨跌偏离主板非 ST 股票中位数的幅度越小，得分越高。"],["价值","最近四个季度的归母净利润除以总市值。相同市值对应的利润越高，得分越高。"],["盈利质量","最近四个季度的经营现金流净额减去合并净利润，再除以平均总资产。得分越高，经营现金流相对账面利润越充足。"],["动量","跳过最近五个交易日，比较此前 60 个交易日的累计涨幅。涨幅越大，得分越高。"],["低换手","最近 20 个交易日的平均换手率越低，得分越高。"]])}
<p>研究范围为沪深主板。股票须在选股当天正常交易、未被标记为 ST、收盘价至少 3 元，近 20 日成交额中位数至少 2,000 万元，近 60 日至少交易 57 天。财报从披露后的下一交易日起使用。</p>
<p>每天收盘后，先把各项指标两端 1% 的极端数值限制在相应分位点，再按当天股票的平均值和标准差换算为可比较的分数。在五项数据齐全的股票中，将五项得分等权平均，得到每只股票的综合分数。</p>
<h2>排序效果与稳健性</h2><p>每个交易日，把股票得分与随后 20 个交易日的收益作比较。两者的相关系数称为 IC，正值表示高分股票总体上表现更好。ICIR 是每天 IC 的平均值除以其标准差，用来衡量这种关系有多稳定。</p>
{table(["期间","选股方法","观测天数","平均 IC","ICIR","IC 为正的天数占比"],sorted(scores,key=lambda r:r[0]))}
<p>把股票按得分由低到高分成五组，更容易看清这种差异。下表是样本外各组随后 20 个交易日的平均收益，尚未扣除交易费用。</p>
{table(["选股方法","最低分组","第二组","第三组","第四组","最高分组","首尾差（百分点）"],groups)}
<h2>多头组合与中证 500</h2><p>资金等分为 20 份。每个交易日开盘轮换一份，等权买入上一日得分最高的约 20% 股票，每份持有约 20 个交易日。买卖各计 0.10% 费用，卖出另计印花税。停牌时暂停交易，开盘涨停时跳过买入，跌停时推迟卖出。</p>
{table(["期间","选股方法","扣费年化收益","中证 500 年化收益","年化收益差（百分点）","最大回撤"],sorted(returns,key=lambda r:r[0]))}
<figure>{''.join(chart)}<figcaption>{legend}<br>样本外累计净值，起点为 1。最大回撤指从此前高点到随后低点的最大损失。</figcaption></figure>
<h3>市场跌得最深时，组合表现如何？</h3><p>在所选区间内找出中证 500 全收益指数跌幅最大的一段行情，以及跌幅最大的一个交易日。下表比较五因子组合与指数在相同起止收盘之间的收益。</p>
{table(["市场行情","起止收盘","中证 500","五因子"],stress)}
</main></body></html>"""
    page = page.replace("</style>", ".table:first-of-type td:nth-child(2){white-space:normal;text-align:left}svg{display:block;width:100%;height:auto}svg text{font:13px sans-serif;fill:#506069}</style>",1)
    (ROOT/"REPORT.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    run()
