"""本地同池比较五因子基线、五日反转 R 和二十日日内强度 I。"""
import time
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import psutil
import study

def extra_scores(panel,active,ret,days):
    with duckdb.connect(str(study.DB),read_only=True) as db:
        df=db.execute("select symbol,trade_date,turn from bars join security_master using(security_id) where trade_date between ? and ?",[panel.index[0].date(),panel.index[-1].date()]).df()
    turn=df.pivot(index="trade_date",columns="symbol",values="turn").reindex_like(active)
    return {k:v.loc[days] for k,v in {
        "M":np.expm1(ret.shift(5).rolling(60).sum()),
        "L":-turn.where(active & turn.ge(0)).rolling(20).mean(),
        "R":-np.expm1(ret.rolling(5).sum()),
        "I":np.log(panel["close"]/panel["open"]).where(active).rolling(20).mean()
    }.items()}

def main():
    started=time.monotonic()
    study.OUT=study.OUT/"candidate_trial"
    study.OUT.mkdir(exist_ok=True)
    study.PERIODS={k:v for k,v in study.PERIODS.items() if k in ("验证","后段")}
    study.NAMES=["R","I","VQPML","VQPMLR","VQPMLI","VQPMLRI"]
    study.run(extra_scores=extra_scores)
    ic=pd.read_csv(study.OUT/"daily_ic.csv.gz")
    tape=pd.read_csv(study.OUT/"portfolio.csv.gz")
    rows=[]
    for (segment,model),g in tape.groupby(["segment","model"]):
        if model not in study.NAMES:continue
        g=g.sort_values("date")
        x=ic[(ic.segment==segment)&(ic.model==model)&ic.exit_date.le(g.date.max())].ic.dropna()
        rows.append(dict(segment=segment,model=model,days=len(x),icir=x.mean()/x.std(),
                         cagr=(g.nav.iloc[-1]/g.nav.iloc[0])**(252/(len(g)-1))-1,
                         drawdown=(g.nav/g.nav.cummax()-1).min()))
    out=pd.DataFrame(rows)
    assert out.groupby("segment").days.nunique().eq(1).all()
    out.to_csv(study.OUT/"comparison.csv",index=False)
    print(out.to_string(index=False))
    print("seconds",round(time.monotonic()-started),"peak GiB",round(psutil.Process().memory_info().peak_wset/2**30,2))
if __name__=="__main__":main()
