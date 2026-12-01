"""从逐日结果产生各阶段、逐年表现和配对剔除对照。"""
from itertools import combinations
import numpy as np
import pandas as pd
from fundamentals import OUT

def paired_ci(pair, *, log_returns=False):
    a,b=pair.dropna().to_numpy().T
    n=len(a)
    if n<40:return np.nan,np.nan
    rng=np.random.default_rng(20261119)
    deltas=[]
    for _ in range(20):
        start=rng.integers(0,n,size=(100,(n+39)//40))
        ids=((start[:,:,None]+np.arange(40))%n).reshape(100,-1)[:,:n]
        x,y=a[ids],b[ids]
        if log_returns:
            deltas.extend(np.expm1(252*x.mean(1))-np.expm1(252*y.mean(1)))
        else:
            deltas.extend(x.mean(1)/x.std(1,ddof=1)-y.mean(1)/y.std(1,ddof=1))
    return np.quantile(deltas,[.025,.975])

def run():
    ic=pd.read_csv(OUT/"daily_ic.csv.gz",parse_dates=["date","exit_date"])
    groups=pd.read_csv(OUT/"groups.csv.gz",parse_dates=["date","exit_date"])
    port=pd.read_csv(OUT/"portfolio.csv.gz",parse_dates=["date"])
    corr=pd.read_csv(OUT/"correlations.csv.gz",parse_dates=["date"])
    cov=pd.read_csv(OUT/"coverage.csv.gz",parse_dates=["date"])
    stats=[];returns=[];groupstats=[];cs=[];ablation=[];cover=[]
    for tag,window in port.groupby("segment",sort=False):
        for period,frame in [(tag,window),*((str(y),g) for y,g in window.groupby(window.date.dt.year))]:
            first,last=frame.date.min(),frame.date.max()
            sample=ic[ic.date.between(first,last)&ic.exit_date.le(last)]
            group=groups[groups.date.between(first,last)&groups.exit_date.le(last)]
            for model,g in sample.groupby("model"):
                v=g.ic.dropna()
                stats.append(dict(period=period,model=model,days=len(v),mean_ic=v.mean(),ic_sd=v.std(),
                    icir=v.mean()/v.std(),positive=(v>0).mean(),processed_icir=g.processed_ic.mean()/g.processed_ic.std(),
                    traded_exit_icir=g.traded_exit_ic.mean()/g.traded_exit_ic.std()))
            for model,g in group.groupby("model"):
                v=g[["G1","G2","G3","G4","G5"]].mean()
                groupstats.append(dict(period=period,model=model,**v.to_dict(),spread=v.G5-v.G1))
            annual={}
            for model,g in frame.groupby("model"):
                g=g.sort_values("date")
                prior=window[(window.model==model)&(window.date<first)].tail(1)
                net=pd.concat([prior,g]) if len(prior) else g
                nav=net.nav.to_numpy()/net.nav.iloc[0]
                ben=net.benchmark.to_numpy()/net.benchmark.iloc[0]
                n=len(nav)-1
                a,b=nav[-1]**(252/n)-1,ben[-1]**(252/n)-1
                rel=nav/ben
                mdd=min(nav/np.maximum.accumulate(nav)-1)
                dd=min(rel/np.maximum.accumulate(rel)-1)
                record=dict(period=period,model=model,start=first.date(),end=last.date(),intervals=n,
                    cagr=a,benchmark_cagr=b,excess_pp=a-b,relative_cagr=rel[-1]**(252/n)-1,
                    max_drawdown=mdd,benchmark_drawdown=min(ben/np.maximum.accumulate(ben)-1),relative_drawdown=dd,
                    turnover_annual=(g.buy+g.sell).sum()/2*252/n,cost_annual=g.cost.sum()*252/n,
                    mean_holdings=g.positions.mean(),mean_cash=g.cash.mean(),blocked_buy=g.blocked_buy.sum(),
                    blocked_sell=g.blocked_sell.sum(),writeoff=g.delist_writeoff.sum())
                returns.append(record)
                annual[model]=record
            pairs=sample.pivot(index="date",columns="model",values="ic")
            daily_log=np.log(window.pivot(index="date",columns="model",values="nav").sort_index()).diff().loc[first:last]
            for add,without in [("V","QP"),("Q","VP"),("P","VQ")]:
                p=pairs[["VQP",without]].dropna()
                diff=p.mean()/p.std()
                ci=paired_ci(p) if period==tag else (np.nan,np.nan)
                cagr_ci=paired_ci(daily_log[["VQP",without]],log_returns=True) if period==tag else (np.nan,np.nan)
                ablation.append(dict(cagr_ci_low=cagr_ci[0],cagr_ci_high=cagr_ci[1],period=period,added=add,without=without,days=len(p),
                    delta_icir=diff.iloc[0]-diff.iloc[1],ci_low=ci[0],ci_high=ci[1],
                    delta_cagr=annual["VQP"]["cagr"]-annual[without]["cagr"],
                    delta_drawdown=annual["VQP"]["max_drawdown"]-annual[without]["max_drawdown"]))
            for pair,g in corr[corr.date.between(first,last)].groupby("pair"):
                cs.append(dict(period=period,pair=pair,raw=g.raw.mean(),winsorized=g.winsorized.mean()))
            c=cov[cov.date.between(first,last)]
            cover.append(dict(period=period,sessions=len(c),unscored_sessions=int(c.common.eq(0).sum()),min_common=c.common.min(),median_common=c.common.median(),
                eligible_stock_days=c.eligible.sum(),scored_stock_days=c.common.sum(),coverage=c.common.sum()/c.eligible.sum(),
                label_ratio=c.with_label.sum()/c.common.sum() if c.common.sum() else np.nan,later_delisted_stock_days=c.later_delisted.sum(),
                delisted_eligible=c.later_delisted_eligible.sum(),
                delisted_coverage=c.later_delisted.sum()/c.later_delisted_eligible.sum() if c.later_delisted_eligible.sum() else np.nan,
                other_coverage=(c.common.sum()-c.later_delisted.sum())/max(1,c.eligible.sum()-c.later_delisted_eligible.sum()),
                sh_coverage=c.SH_common.sum()/max(1,c.SH_eligible.sum()),sz_coverage=c.SZ_common.sum()/max(1,c.SZ_eligible.sum()),
                median_quarter_age=c.median_report_age_quarters.median()))
    for name,rows in [("ic_summary",stats),("performance",returns),("quintiles",groupstats),("factor_correlations",cs),
                      ("marginal",ablation),("coverage_summary",cover)]:
        pd.DataFrame(rows).to_csv(OUT/(name+".csv"),index=False)

if __name__=="__main__":
    run()

