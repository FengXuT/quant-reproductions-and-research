"""在共同可用股票池上比较三因子及其全部剔除组合。"""
from itertools import combinations
import sys
import numpy as np
import pandas as pd
import duckdb

from fundamentals import DATA, DB, OUT, UPSTREAM
from portfolio import Portfolio
sys.path.insert(0,str(UPSTREAM))
import factor_backtest as base

NAMES=["V","Q","P","VQ","VP","QP","VQP"]
ALIASES=["000022","000043"]  # 同一证券已在 001872、001914 的行情中保留完整历史
PERIODS={"研究":("2012-01-01","2018-12-31"),"验证":("2019-01-01","2024-12-31"),
         "后段":("2025-01-01","2026-08-31")}

def financial_panel(index,cols,states):
    matrices={k:np.full((len(index),len(cols)),np.nan) for k in ["parent_ttm","profit_ttm","cash_ttm","avg_assets","quarter"]}
    for c,s in enumerate(cols):
        if s not in states: continue
        days,values=states[s]
        pos=days.searchsorted(index.values,side="right")-1
        valid=pos>=0
        for j,key in enumerate(matrices):
            matrices[key][valid,c]=values[pos[valid],j]
    return {k:pd.DataFrame(a,index=index,columns=cols) for k,a in matrices.items()}

def annualize(nav):
    return (nav.iloc[-1]/nav.iloc[0])**(252/(len(nav)-1))-1

def run(audit=None, extra_scores=None):
    with duckdb.connect(str(DB),read_only=True) as db:
        cal=pd.DatetimeIndex(db.sql("select calendar_date from trade_calendar where is_trading_day=1 order by 1").df().iloc[:,0])
        master=db.execute("select symbol,delist_date from security_master where regexp_matches(symbol,?) order by symbol",[base.BOARDS["main"]]).df().set_index("symbol").drop(ALIASES)
    codes=master.index
    expiry=master.delist_date.values
    states=pd.read_parquet(DATA/"financial_states.parquet").sort_values("effective")
    vals=["parent_ttm","profit_ttm","cash_ttm","avg_assets","quarter"]
    states={s:(g.effective.to_numpy(),g[vals].to_numpy()) for s,g in states.groupby("symbol")}
    market={k:pd.read_parquet(DATA/"market"/(k+".parquet")) for k in ["total_mv","up_limit","down_limit"]}
    daily_ic=[];groups=[];corr=[];coverage=[];tapes=[]
    audits=[]
    audit_sample=[]
    for tag,(start,end) in PERIODS.items():
        first=cal.searchsorted(pd.Timestamp(start))
        last=cal.searchsorted(pd.Timestamp(end),side="right")-1
        books={name:Portfolio(len(codes)) for name in NAMES}
        high_cost=Portfolio(len(codes),25)
        previous={name:None for name in NAMES}
        for year in range(cal[first].year,cal[last].year+1):
            days=cal[first:last+1];days=days[days.year==year]
            a=cal.get_loc(days[0]); b=cal.get_loc(days[-1])
            panel,_=base.load_panel(str(cal[a-85].date()),str(cal[min(last,b+21)].date()),"main")
            panel=panel.loc[:,~panel.columns.get_level_values(1).isin(ALIASES)]
            # Older quotations can carry a price but no trade-status flag.
            panel["active"]=panel["active"].astype("boolean").fillna(False).astype(bool)
            panel["st"]=panel["st"].astype("boolean").fillna(True).astype(bool)
            active,st,eligible,ret,op,cl=base.prepare(panel)
            symbols=active.columns
            index=base.index_close("000905",panel.index)
            if index.isna().any(): raise ValueError("missing price index")
            pressure,_=base.pressure_score(ret.sub(ret.where(~st).median(axis=1),axis=0),index,eligible)
            target=base.forward(op,active,20)
            mark=cl.where(active).ffill()
            exit_open=op.where(active).fillna(mark.shift())
            marked=np.expm1(exit_open.shift(-21)-op.shift(-1)).where(active.shift(-1,fill_value=False))
            exit_dates=pd.Series(panel.index,index=panel.index).shift(-21)
            gone=exit_dates.to_numpy()[:,None] > master.delist_date.reindex(symbols).to_numpy()[None,:]
            marked=marked.mask(gone & active.shift(-1,fill_value=False),-1.)
            target,marked=target.loc[days],marked.loc[days]
            fin=financial_panel(days,symbols,states)
            cap=market["total_mv"].reindex(index=days,columns=symbols).astype("float64")*10000
            value=fin["parent_ttm"]/cap.where(cap>0)
            quality=(fin["cash_ttm"]-fin["profit_ttm"])/fin["avg_assets"].where(fin["avg_assets"]>0)
            score={"V":value.astype("float64"),"Q":quality.astype("float64"),"P":pressure.loc[days].astype("float64")}
            if extra_scores is not None:
                score.update(extra_scores(panel,active,ret,days))
            common=np.isfinite(score["V"])
            for values in score.values():
                common &= np.isfinite(values)
            cs_count=common.sum(axis=1)
            common=common & cs_count.ge(base.MIN_CROSS_SECTION).to_numpy()[:,None]
            z={}
            for name,x in score.items():
                x=x.where(common)
                score[name]=x
                trimmed=x.clip(x.quantile(.01,axis=1),x.quantile(.99,axis=1),axis=0)
                z[name]=trimmed.sub(trimmed.mean(axis=1),axis=0).div(trimmed.std(axis=1,ddof=0).replace(0,np.nan),axis=0)
            undefined=pd.Series(False,index=days)
            for k in score:
                undefined |= (common & ~np.isfinite(z[k])).any(axis=1)
            if undefined.any():
                # A constant clipped cross-section has no z-score. All models use
                # the same session eligibility, including the raw single-factor IC.
                common.loc[undefined,:]=False
                for k in score:
                    score[k]=score[k].where(common)
                    z[k]=z[k].where(common)
            for k in score:
                if (np.isfinite(z[k])!=common).to_numpy(dtype=bool).any():
                    raise ValueError(f"non-comparable {k} mask in {year}")
            cov=pd.DataFrame({"eligible":eligible.loc[days].sum(axis=1),"pressure":pressure.loc[days].notna().sum(axis=1),
                "cap":(eligible.loc[days]&cap.gt(0)).sum(axis=1),"common":common.sum(axis=1),
                "with_label":(common&marked.notna()).sum(axis=1),"both_ends_trading":(common&target.notna()).sum(axis=1),
                "later_delisted":common.loc[:,master.delist_date.reindex(symbols).le("2026-08-31").fillna(False)].sum(axis=1)})
            departed=master.delist_date.reindex(symbols).le("2026-08-31").fillna(False)
            cov["later_delisted_eligible"]=eligible.loc[days,departed].sum(axis=1)
            for ex,prefix in [("SH","6"),("SZ","0")]:
                mask=symbols.str.startswith(prefix)
                cov[ex+"_eligible"]=eligible.loc[days,mask].sum(axis=1)
                cov[ex+"_common"]=common.loc[:,mask].sum(axis=1)
            cov["median_report_age_quarters"]=(year*4+(days.quarter.to_numpy()-1)-fin["quarter"].where(common).median(axis=1))
            cov["undefined_standardization"]=undefined
            coverage.append(cov)
            for name in (n for n in NAMES if len(n)>1):
                z[name]=sum(z[k] for k in name)/len(name)
                score[name]=z[name]
            if extra_scores is None and days[-1]==pd.Timestamp("2026-08-31"):
                day=days[-1]
                snapshot=pd.DataFrame({"symbol":symbols,"signal_date":day,"total_mv_yuan":cap.loc[day].values})
                for k in score:
                    snapshot[k+"_raw"]=score[k].loc[day].to_numpy()
                    snapshot[k+"_z"]=z[k].loc[day].to_numpy()
                snapshot["equal_weight_score"]=z["VQP"].loc[day].to_numpy()
                snapshot=snapshot.dropna(subset=["equal_weight_score"]).sort_values(
                    ["equal_weight_score","symbol"],ascending=[False,True])
                snapshot["rank"]=np.arange(1,len(snapshot)+1)
                snapshot["top_quintile"]=snapshot["rank"]<=(len(snapshot)+4)//5
                snapshot.to_csv(OUT/"scores_20260831.csv",index=False)
            for left,right in combinations("VQP",2):
                corr.append(pd.DataFrame({"date":days,"pair":left+right,"raw":base.pearson(score[left],score[right]),
                    "winsorized":base.pearson(z[left],z[right])}))
            for name in NAMES:
                x=score[name]
                ic=pd.DataFrame({"date":days,"model":name,"segment":tag,"ic":base.pearson(x,marked),
                    "processed_ic":base.pearson(z[name],marked),"traded_exit_ic":base.pearson(x,target),
                    "exit_date":exit_dates.loc[days].values})
                daily_ic.append(ic)
                # Split ties deterministically by stock code, using only signals at the close.
                rank=z[name].rank(axis=1,method="first",ascending=False)
                count=z[name].count(axis=1).replace(0,np.nan)
                bucket=5-np.floor((rank-1).mul(5).div(count,axis=0))
                gr=pd.DataFrame({f"G{k}":marked.where(bucket.eq(k)).mean(axis=1) for k in range(1,6)},index=days)
                gr=gr.where(pd.Series(np.isfinite(ic.ic.to_numpy()),index=days),axis=0)
                gr["model"]=name;gr["segment"]=tag;gr["exit_date"]=exit_dates.loc[days]
                groups.append(gr.rename_axis("date").reset_index())
            rawopen=panel["open"].loc[days].to_numpy(dtype=float)
            prev=panel["prev"].loc[days].to_numpy(dtype=float)
            rawclose=panel["close"].loc[days].to_numpy(dtype=float)
            live=active.loc[days].to_numpy()
            st_arr=st.loc[days].to_numpy()
            up,down=[market[k].reindex(index=days,columns=symbols).to_numpy() for k in ["up_limit","down_limit"]]
            opened=np.rint(rawopen*100)
            upper=np.rint(up.astype(float)*100);lower=np.rint(down.astype(float)*100)
            bounded=(upper>0)&(lower>0)&(upper>lower)
            inside=bounded & (opened>=lower) & (opened<=upper)
            buyable=live & inside & (opened<upper) & ~st_arr
            sellable=live & inside & (opened>lower)
            audits.append(dict(year=year,active_rows=int(live.sum()),missing_limits=int((live&~bounded).sum()),
                open_at_upper=int((live&bounded&(opened==upper)).sum()),open_at_lower=int((live&bounded&(opened==lower)).sum()),
                open_outside=int((live&bounded&((opened>upper)|(opened<lower))).sum())))
            loc=codes.get_indexer(symbols)
            for key,mask in [("limit_buy",live&bounded&(opened==upper)),("limit_sell",live&bounded&(opened==lower)),
                             ("suspended",~live & np.isfinite(rawclose))]:
                hits=np.argwhere(mask)
                if len(hits):
                    i,j=hits[len(hits)//2]
                    audit_sample.append((year,key,days[i],symbols[j],rawopen[i,j],up[i,j],down[i,j],live[i,j],buyable[i,j],sellable[i,j]))
            for i,day in enumerate(days):
                night=np.ones(len(codes));intra=np.ones(len(codes))
                good=loc[live[i]]
                night[good]=rawopen[i,live[i]]/prev[i,live[i]]
                intra[good]=rawclose[i,live[i]]/rawopen[i,live[i]]
                can_buy=np.zeros(len(codes),bool);can_sell=can_buy.copy()
                can_buy[loc]=buyable[i];can_sell[loc]=sellable[i]
                expired=day.to_datetime64()>expiry
                stamp=.001 if day<pd.Timestamp("2023-08-28") else .0005
                args=(night,intra,can_buy,can_sell,expired,stamp)
                for name,book in books.items():
                    if audit is not None and name=="VQP":
                        audit(day,codes,book,previous[name],args)
                    else:
                        book.step(day,previous[name],*args)
                    if name=="VQP": high_cost.step(day,previous[name],*args)
                    signal=np.full(len(codes),np.nan)
                    signal[loc]=z[name].iloc[i].to_numpy()
                    previous[name]=signal
            print(f"{year}: median common {cov.common.median():.0f}",flush=True)
        reported_books=dict(books)
        if high_cost.trace:
            reported_books["VQP_25bp"]=high_cost
        for name,book in reported_books.items():
            port=pd.DataFrame(book.trace,columns=["date","nav","cash","buy","sell","cost","candidates","positions",
                                          "blocked_buy","blocked_sell","delist_writeoff"]).set_index("date")
            bench=base.index_close("H00905",port.index)
            if bench.isna().any():raise ValueError("missing H00905")
            port["benchmark"]=bench/bench.iloc[0];port["model"]=name;port["segment"]=tag
            tapes.append(port)
    for name,parts,idx in [("daily_ic",daily_ic,False),("groups",groups,False),("correlations",corr,False),
                           ("coverage",coverage,True),("portfolio",tapes,True)]:
        pd.concat(parts).to_csv(OUT/(name+".csv.gz"),index=idx,index_label="date" if idx else None)
    pd.DataFrame(audits).to_csv(OUT/"execution_counts.csv",index=False)
    pd.DataFrame(audit_sample,columns=["year","case","date","symbol","open","upper","lower","active","buyable","sellable"]).to_csv(OUT/"execution_examples.csv",index=False)

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--original-validation",action="store_true")
    if parser.parse_args().original_validation:
        import summarize
        PERIODS={"原四年验证":("2019-01-01","2022-12-31")}
        OUT=OUT/"validation_2019_2022"
        OUT.mkdir(exist_ok=True)
        run()
        summarize.OUT=OUT
        summarize.run()
    else:
        run()
