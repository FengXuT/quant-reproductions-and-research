"""从逐日轨迹独立核对研究输出。"""
import numpy as np
import pandas as pd
from fundamentals import OUT

def check():
    trades=pd.read_csv(OUT/"portfolio.csv.gz",parse_dates=["date"])
    ic=pd.read_csv(OUT/"daily_ic.csv.gz",parse_dates=["date","exit_date"])
    perf=pd.read_csv(OUT/"performance.csv").set_index(["period","model"])
    stats=pd.read_csv(OUT/"ic_summary.csv").set_index(["period","model"])
    coverage=pd.read_csv(OUT/"coverage.csv.gz",parse_dates=["date"]).set_index("date")
    assert trades.groupby(["segment","date"]).candidates.nunique().eq(1).all()
    for (period,model),g in trades.groupby(["segment","model"]):
        g=g.sort_values("date")
        expected=coverage.common.reindex(g.date).shift(1,fill_value=0).to_numpy()
        np.testing.assert_array_equal(g.candidates,expected)
        row=perf.loc[period,model]
        for series,annual,dd in [(g.nav,row.cagr,row.max_drawdown),(g.benchmark,row.benchmark_cagr,row.benchmark_drawdown)]:
            assert np.isclose((series.iloc[-1]/series.iloc[0])**(252/(len(series)-1))-1,annual)
            assert np.isclose((series/series.cummax()-1).min(),dd)
    for (period,model),g in ic.groupby(["segment","model"]):
        v=g.loc[g.exit_date.le(g.date.max()),"ic"].dropna()
        row=stats.loc[period,model]
        assert len(v)==row.days
        assert np.isclose(v.mean()/v.std(),row.icir,equal_nan=True)
    for period,start,end in [("验证","2019-01-01","2024-12-31"),("后段","2025-01-01","2026-08-31")]:
        window=coverage.loc[start:end]
        blocked=window[window.pressure.ge(40)&window.common.lt(40)]
        assert blocked.empty, (period,blocked.index.strftime("%Y-%m-%d").tolist())
        observed=ic[(ic.segment==period)&(ic.model=="VQP")&ic.ic.notna()&ic.exit_date.le(end)]
        assert observed.date.between(start,end).all()
        assert observed.date.dt.year.nunique()==pd.Timestamp(end).year-pd.Timestamp(start).year+1
        if period=="后段":
            assert observed.date.nunique()>=240 and (observed.date.max()-observed.date.min()).days>=365
    scores=pd.read_csv(OUT/"scores_20260831.csv",dtype={"symbol":str})
    assert scores.symbol.is_unique and scores.equal_weight_score.is_monotonic_decreasing
    np.testing.assert_allclose(scores.equal_weight_score,scores[["V_z","Q_z","P_z"]].mean(axis=1))
    assert scores.top_quintile.sum()==(len(scores)+4)//5
    print("逐日同池、次日用分、各段净值、回撤、有效 IC 日和截止日排序核对通过。")

if __name__=="__main__":check()
