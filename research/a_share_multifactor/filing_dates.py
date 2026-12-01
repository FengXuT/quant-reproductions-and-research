"""按公告目录核定后来文件的发布日期；不能核实的文件不提供额外早期数值。"""
from concurrent.futures import ThreadPoolExecutor
import threading
import numpy as np
import pandas as pd
import requests
from download import DATA,session

def published_dates(proofs,source):
    keys=["parent","profit","cash","assets"]
    d=proofs.merge(source,on=["symbol","period"])
    d=d[d.code.eq(d.INFO_CODE)].copy()
    d["indexed"]=pd.to_datetime(d.code.str[2:10],format="%Y%m%d",errors="coerce")
    d=d[d.indexed.gt(pd.to_datetime(d.announcement)) & d.indexed.le("2026-09-24")].copy()
    # A report older than the four prior quarters cannot enter later TTM scores.
    history={s:g.sort_values("announcement") for s,g in source.groupby("symbol")}
    relevant=pd.Series(False,index=d.index)
    for symbol,g in d.groupby("symbol"):
        hist=history[symbol]
        days=pd.to_datetime(hist.announcement).to_numpy()
        latest=pd.PeriodIndex(hist.period,freq="Q").asi8
        last=np.maximum.accumulate(latest)[np.maximum(days.searchsorted(g.indexed,side="right")-1,0)]
        relevant.loc[g.index]=pd.PeriodIndex(g.period,freq="Q").asi8>=last-4
    useful=pd.Series(False,index=d.index)
    for k in keys:
        base_known=np.isclose(d[k],d[k+"_cs"],rtol=1e-10,atol=.005)&d[k+"_flags"].isna()
        later_known=np.isclose(d[k],d[k+"_em"],rtol=1e-10,atol=.005)&pd.to_datetime(d[k+"_update"]).le(d.indexed)
        useful |= d[k].notna() & ~(base_known|later_known)
    wanted=d[relevant & useful]
    path=DATA/"filing_dates.parquet"
    old=pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["code","published","title"])
    resolved=old.loc[old.published.notna()].copy()
    used=set(resolved.code)
    if "catalog_checked" in old:used.update(old.loc[old.catalog_checked.notna(),"code"])
    jobs=[(dt,g) for dt,g in wanted[~wanted.code.isin(used)].groupby("indexed")]
    paused=threading.Event()
    def lookup(job):
        date,rows=job
        wanted_codes=set(rows.code)
        result={}
        completed=False
        if not paused.is_set():
            try:
                with session() as http:
                    params=dict(ann_type="A",sr=-1,stock_list=",".join(sorted(set(rows.symbol))),
                                begin_time=str(date.date()),end_time=str((date+pd.Timedelta(days=7)).date()),
                                page_size=100,client_source="web")
                    for page in range(1,100):
                        if paused.is_set():break
                        r=http.get("https://np-anotice-stock.eastmoney.com/api/security/ann",
                                   params={**params,"page_index":page},timeout=(10,25))
                        if r.status_code in (403,429,567):
                            paused.set();break
                        r.raise_for_status();batch=r.json()["data"]
                        for notice in batch["list"]:
                            code=notice["art_code"]
                            if code in wanted_codes:
                                result[code]=(notice["notice_date"][:10],notice["title"])
                        if page*100>=batch["total_hits"] or len(result)==len(wanted_codes):
                            completed=True;break
            except (requests.RequestException,KeyError,TypeError,ValueError):
                pass
        return [(c,*result.get(c,(None,None)),completed) for c in wanted_codes]
    rows=[]
    with ThreadPoolExecutor(3) as pool:
        for part in pool.map(lookup,jobs): rows.extend(part)
    extra=pd.DataFrame(rows,columns=["code","published","title","catalog_checked"])
    out=pd.concat([old,extra],ignore_index=True).drop_duplicates("code",keep="last")
    tmp=path.with_suffix(".tmp");out.to_parquet(tmp,index=False);tmp.replace(path)
    print("Dated later filing links:",int(out.published.notna().sum()),flush=True)
    return out.set_index("code").published

