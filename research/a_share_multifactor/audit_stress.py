"""复核 2026-06-30 至 07-30 三因子组合逐股损益。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import study

START=pd.Timestamp("2026-06-30")
END=pd.Timestamp("2026-07-30")

def run():
    out=study.OUT
    tape=pd.read_csv(out/"portfolio.csv.gz",parse_dates=["date"])
    tape=tape[(tape.segment=="后段")&(tape.model=="VQP")].set_index("date")
    initial=tape.at[START,"nav"]
    details=[]
    daily=[]
    def audit(day,codes,book,signal,args):
        if not START<=day<=END:
            book.step(day,signal,*args)
            return
        night,intra,_,_,expired,stamp=args
        before=book.position.copy()
        prior=before.sum()+book.cash.sum()
        book.step(day,signal,*args)
        end=book.position.sum(axis=0)
        nav=end.sum()+book.cash.sum()
        np.testing.assert_allclose([nav,end.sum()/nav],[tape.at[day,"nav"],1-tape.at[day,"cash"]],rtol=1e-11)
        opening=before*night
        loss=opening[:,expired].sum(axis=0)
        writeoff=np.zeros(len(codes))
        writeoff[expired]=loss
        opening[:,expired]=0
        traded=book.position/intra-opening
        bought=np.maximum(traded,0).sum(axis=0)
        sold=np.maximum(-traded,0).sum(axis=0)
        fees=bought*book.fee+sold*(book.fee+stamp)
        overnight=before.sum(axis=0)*(night-1)
        intraday=(book.position/intra).sum(axis=0)*(intra-1)
        net=overnight+intraday-writeoff-fees
        np.testing.assert_allclose(net.sum(),nav-prior,atol=1e-12)
        opening_nav=prior+overnight.sum()-writeoff.sum()
        np.testing.assert_allclose([bought.sum(),sold.sum(),fees.sum()],tape.loc[day,["buy","sell","cost"]].to_numpy(float)*opening_nav,atol=1e-12)
        used=(before.sum(axis=0)>0)|(end>0)
        frame=pd.DataFrame(dict(date=day,symbol=codes,prior_close_weight=before.sum(axis=0)/prior,close_weight=end/nav,buy=bought,sell=sold,overnight_return=night-1,intraday_return=intra-1,overnight_pnl=overnight,intraday_pnl=intraday,fees=fees,writeoff=writeoff,net_contribution_pp=net/initial*100))
        details.append(frame[used])
        daily.append(dict(date=day,nav=nav,benchmark=tape.at[day,"benchmark"],stocks=int((end>1e-12).sum()),stock_weight=end.sum()/nav,net_return=nav/prior-1,contribution_pp=net.sum()/initial*100))
    with TemporaryDirectory() as tmp:
        study.OUT=Path(tmp)
        study.PERIODS={"后段":("2025-01-01","2026-08-31")}
        study.run(audit=audit)
    d=pd.DataFrame(daily).set_index("date")
    assert d.index.equals(tape.loc[START:END].index)
    f=pd.concat(details,ignore_index=True)
    active=f[f.date>START]
    period=active.groupby("symbol").agg(net_contribution_pp=("net_contribution_pp","sum"),avg_close_weight=("close_weight","sum"))
    period.avg_close_weight/=len(d)-1
    period=period.sort_values("net_contribution_pp",ascending=False)
    np.testing.assert_allclose(period.net_contribution_pp.sum()/100,d.nav.iloc[-1]/initial-1)
    d["benchmark_return"]=d.benchmark.pct_change()
    d.loc[START,["net_return","contribution_pp"]]=np.nan
    f.loc[f.date==START,["net_contribution_pp"]]=np.nan
    dest=out/"stress_202607";dest.mkdir(exist_ok=True)
    for table,name,index in [(d,"daily",True),(f,"holdings",False),(period,"contributions",True)]:
        table.to_csv(dest/(name+".csv"),index=index)
    print(d.stock_weight.agg(["min","max","mean"]),d.stocks.agg(["min","max"]),period.head(),period.tail(),flush=True)
if __name__=="__main__":run()
