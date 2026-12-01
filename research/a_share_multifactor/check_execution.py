"""用真实、连续可成交的股票日与原轮换算法逐日对账。"""
import json
import sys
import numpy as np
import pandas as pd
from fundamentals import UPSTREAM,OUT,DATA,DB
import duckdb
from portfolio import Portfolio

def run():
    sys.path.insert(0,str(UPSTREAM))
    import factor_backtest as base
    panel,delist=base.load_panel("2023-02-01","2023-05-31","main")
    active,st,_,_,_,_=base.prepare(panel)
    ratio=panel["open"]/panel["prev"]
    good=(active&~st&ratio.gt(.93)&ratio.lt(1.07)).all()
    names=good[good].index[:80]
    if len(names)<40:raise AssertionError("insufficient stocks for reconciliation")
    panel=panel.loc[:,panel.columns.get_level_values(1).isin(names)]
    prices=base.prepare(panel)
    names=panel["open"].columns
    signal=prices[3]
    old=base.trade_portfolio(signal,panel,delist,prices,("2023-02-01","2023-05-31"))
    new=Portfolio(len(names))
    yes=np.ones(len(names),bool);no=~yes
    for i,day in enumerate(panel.index):
        night=panel["open"].iloc[i].to_numpy(dtype=float)/panel["prev"].iloc[i].to_numpy(dtype=float)
        intra=panel["close"].iloc[i].to_numpy(dtype=float)/panel["open"].iloc[i].to_numpy(dtype=float)
        new.step(day,None if i==0 else signal.iloc[i-1].to_numpy(),night,intra,yes,yes,no,.001)
    v=np.array([r[1] for r in new.trace]);err=np.max(abs(old.nav.to_numpy()-v))
    if err>2e-6:raise AssertionError(err)
    result=dict(start=str(panel.index[0].date()),end=str(panel.index[-1].date()),stocks=len(names),
                sessions=len(v),max_abs_nav_difference=err,old_final=old.nav.iloc[-1],new_final=v[-1])
    (OUT/"execution_reconciliation.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    limits={k:pd.read_parquet(DATA/"market"/(k+".parquet")) for k in ["up_limit","down_limit"]}
    checks=[]
    with duckdb.connect(str(DB),read_only=True) as db:
        ex=db.sql("""select trade_date,close,preclose from bars join security_master using(security_id)
                     where symbol='600519' and trade_date in ('2023-06-29','2023-06-30') order by 1""").df()
        assert np.isclose(ex.iloc[0].close-ex.iloc[1].preclose,25.91,atol=.001)
        ex.to_csv(OUT/"dividend_reference_example.csv",index=False)
        for day in ["2026-07-03","2026-07-06"]:
            t=db.execute("""select symbol,preclose from bars join security_master using(security_id)
                where trade_date=? and isST=1 and volume>0 and regexp_matches(symbol,?)""",
                         [day,base.BOARDS["main"]]).df().set_index("symbol")
            ratios={k:(frame.loc[day].reindex(t.index)/t.preclose-1).median() for k,frame in limits.items()}
            checks.append(dict(date=day,st_trading=len(t),median_upper_pct=ratios["up_limit"]*100,
                               median_lower_pct=ratios["down_limit"]*100))
    assert np.allclose([r["median_upper_pct"] for r in checks],[5,10],atol=.05)
    pd.DataFrame(checks).to_csv(OUT/"st_limit_change.csv",index=False)
    print(result)

if __name__=="__main__":
    run()

