"""从发行人的年度报告摘要恢复年末总资产，补齐后段更正过的季度报表。"""
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from download import DATA, session
from filings import collect,ITEMS


def annual_ids(day):
    entries=[]
    params=dict(ann_type="A",begin_time=day,end_time=day,page_size=100,sr=-1,
                f_node=1,s_node=1,client_source="web")
    with session() as http:
        for index in range(1,200):
            r=http.get("https://np-anotice-stock.eastmoney.com/api/security/ann",
                       params={**params,"page_index":index},timeout=30)
            r.raise_for_status()
            result=r.json()["data"]
            for a in result["list"]:
                title=a["title"]
                is_summary=any(c["column_name"]=="年度报告摘要" for c in a["columns"])
                if not is_summary or "2025" not in title or any(k in title for k in ["英文","更正","修订","更新","取消"]):
                    continue
                for sec in a["codes"]:
                    entries.append((sec["stock_code"],day,a["art_code"],title))
            if index*100>=result["total_hits"]:break
    return entries

def recover(frame):
    annual=frame[(frame.period=="2025-12-31")&frame.announcement.le("2026-09-24")].copy()
    manifest=DATA/"annual_summary_ids.parquet"
    if not manifest.exists():
        rows=[]
        with ThreadPoolExecutor(8) as pool:
            for group in pool.map(annual_ids,sorted(annual.announcement.unique())):rows.extend(group)
        ids=pd.DataFrame(rows,columns=["symbol","announcement","code","title"]).drop_duplicates(["symbol","announcement"])
        tmp=manifest.with_suffix(".tmp");ids.to_parquet(tmp,index=False);tmp.replace(manifest)
    ids=pd.read_parquet(manifest)
    papers=annual.merge(ids,on=["symbol","announcement"])
    jobs=[]
    for r in papers.to_dict("records"):
        r["INFO_CODE"]=r["code"]
        jobs.append((r["symbol"],r["period"],r))
    print("FY2025 issuer summaries:",len(jobs),flush=True)
    collect(jobs,"annual_2025")
    cached=pd.concat([pd.read_parquet(p) for p in (DATA/"filings"/"annual_2025").glob("*.parquet")],ignore_index=True)
    complete_assets=set(cached.loc[cached.reindex(columns=["assets"]).assets.notna(),"symbol"])
    # Annual assets enter the live TTM denominator only until the next quarterly release.
    # The full-year flow totals also enter 2026 quarterly TTM and need their original print.
    q1=frame[frame.period=="2026-03-31"].set_index("symbol").announcement
    jobs=[]
    for r in frame[frame.period.isin(["2025-12-31","2026-03-31","2026-06-30"])&frame.INFO_CODE.notna()].to_dict("records"):
        first=r["announcement"]
        late=[k for k in ITEMS if isinstance(r[k+"_update"],str) and r[k+"_update"]>first]
        if r["period"]=="2025-12-31" and "assets" in late:
            if r["symbol"] in complete_assets or q1.get(r["symbol"],"9999")<=first:late.remove("assets")
        if late: jobs.append((r["symbol"],r["period"],r))
    print("Later-period full filings:",len(jobs),flush=True)
    collect(jobs,"recent_full")

if __name__=="__main__":
    recover(pd.read_parquet(DATA/"source_rows.parquet"))

