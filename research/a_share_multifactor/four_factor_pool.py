"""生成研究截止日的价值、质量、承压和中期动量四因子池。"""
import numpy as np
import pandas as pd
from study import base,OUT

def run(include_turnover=False):
    pool=pd.read_csv(OUT/"scores_20260831.csv",dtype={"symbol":str})
    dates=pd.to_datetime(pool.signal_date.unique())
    assert len(dates)==1
    day=dates[0]
    panel,_=base.load_panel(str((day-pd.Timedelta(days=180)).date()),str(day.date()),"main")
    active,_,_,ret,_,_=base.prepare(panel)
    # 跳过最近五个交易日，在此前六十个市场交易日内要求每日有有效收益。
    window=ret.where(active).iloc[-65:-5]
    assert len(window)==60 and panel.index[-1]==day
    momentum=np.expm1(window.sum(min_count=60))
    pool["M_raw"]=pool.symbol.map(momentum)
    pool=pool.dropna(subset=["M_raw"]).copy()
    factors="VQPM"
    if include_turnover:
        import duckdb
        from study import DB
        with duckdb.connect(str(DB),read_only=True) as db:
            data=db.execute("select symbol,trade_date,turn,tradestatus from bars join security_master using(security_id) where trade_date between ? and ?",[panel.index[-20].date(),day.date()]).df()
        turnover=data.pivot(index="trade_date",columns="symbol",values="turn").reindex(panel.index[-20:])
        trading=data.pivot(index="trade_date",columns="symbol",values="tradestatus").reindex(panel.index[-20:])
        available=turnover.where(trading.eq(1)&turnover.ge(0))
        pool["L_raw"]=pool.symbol.map(-available.sum(min_count=20)/20)
        pool=pool.dropna(subset=["L_raw"]).copy()
        factors+="L"
    for k in factors:
        raw=pool[k+"_raw"]
        clipped=raw.clip(raw.quantile(.01),raw.quantile(.99))
        pool[k+"_z"]=(clipped-clipped.mean())/clipped.std(ddof=0)
    pool["equal_weight_score"]=pool[[k+"_z" for k in factors]].mean(axis=1,skipna=False)
    assert np.isfinite(pool.equal_weight_score).all()
    pool=pool.sort_values(["equal_weight_score","symbol"],ascending=[False,True])
    pool["rank"]=np.arange(1,len(pool)+1)
    pool["top_quintile"]=pool["rank"]<=(len(pool)+4)//5
    pool.to_csv(OUT/("five_factor_pool_20260831.csv" if include_turnover else "four_factor_pool_20260831.csv"),index=False)
    print(len(pool),window.index[0],window.index[-1])
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--five",action="store_true")
    run(parser.parse_args().five)
