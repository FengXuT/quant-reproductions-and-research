"""构建逐公告财务事件，并在同一信息截面内换算 TTM。"""
from argparse import ArgumentParser
from pathlib import Path
from itertools import groupby
import re
import hashlib
import json
import sys

import duckdb
import numpy as np
import pandas as pd

from download import DATA, ROOT
from filings import ITEMS, collect, sources

UPSTREAM=ROOT.parents[1]/"research_reports"/"02_huatai_stabilization"
DB=UPSTREAM/"data"/"factor"/"ashare_pit.duckdb"
OUT=ROOT/"results"
OUT.mkdir(exist_ok=True)
FNS=list(ITEMS)
EM_KEYS={"parent":"归属于母公司所有者的净利润(元)","profit":"净利润(元)",
         "cash":"经营活动产生的现金流量净额(元)","assets":"资产总计(元)"}

def disclosure_calendar(db):
    sessions=pd.DatetimeIndex(db.sql("select calendar_date from trade_calendar where is_trading_day=1 order by 1").df().iloc[:,0])
    # The local calendar starts in 2010; 2009 disclosures predate it.
    prices=json.loads((UPSTREAM/"data"/"raw"/"000905.json").read_text(encoding="utf-8"))["data"]
    observed=pd.DatetimeIndex(pd.to_datetime([r["tradeDate"] for r in prices],format="%Y%m%d")).unique().sort_values()
    overlap=observed[(observed>=sessions[0]) & (observed<"2012-01-01")]
    actual=sessions[sessions<"2012-01-01"]
    assert len(actual.difference(overlap))==len(overlap.difference(actual))==0
    before=observed[(observed>="2009-01-01") & (observed<sessions[0])]
    assert (before.weekday<5).all()
    return before.union(sessions)


def input_frame():
    hashes={"income":"a664a1c59b46211291ce97151dd00ad6c4bdf21f2e4de96b6c559f6fbb9b876e",
            "cashflow":"3ce27ca4624ccef19a6365d8eb392355a0697aaac91d4d3e42baca49b4d1db34",
            "balance":"335a79acbe5d60af0a7abc9d8c8b770f1f16a756d3f37d45660668772020a34b"}
    for name,digest in hashes.items():
        with (DATA/(name+".csv")).open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest()!=digest:
                raise ValueError(f"source checksum mismatch: {name}")
    frame=sources()
    for name,keys in [("income",["parent","profit"]),("cashflow",["cash"]),("balance",["assets"])]:
        cols=["证券代码","统计截止日期","报表类型","是否发生差错更正","差错更正披露日期"]
        cols += [EM_KEYS[k] for k in keys]
        raw=pd.read_csv(DATA/(name+".csv"),usecols=cols,dtype={"证券代码":str},low_memory=False)
        raw=raw.loc[raw["报表类型"].eq("A") & raw["证券代码"].str.match(r"^(60[0135]|00[0123])")
            & raw["统计截止日期"].between("2009-01-01","2026-06-30")
            & raw["统计截止日期"].str.endswith(("03-31","06-30","09-30","12-31"))].copy()
        raw=raw.rename(columns={"证券代码":"symbol","统计截止日期":"period"}).set_index(["symbol","period"])
        if not raw.index.is_unique: raise ValueError(f"duplicate consolidated statement: {name}")
        parts={}
        for k in keys:
            parts[k+"_cs"]=raw[EM_KEYS[k]]
            parts[k+"_flags"]=raw["差错更正披露日期"].where(raw["是否发生差错更正"].eq(1))
            parts[k+"_uncertain"]=raw["是否发生差错更正"].eq(1) & raw["差错更正披露日期"].isna()
        frame=frame.join(pd.DataFrame(parts),how="outer")
    # A release schedule supplies the actual date. If absent, use the latest first-notice
    # date across available statements, never a reservation or a fiscal period end.
    first=frame[[k+"_notice" for k in FNS]].fillna("").max(axis=1)
    frame["announcement"]=frame.ACTUAL_PUBLISH_DATE.fillna(first).replace("",np.nan)
    frame=frame.reset_index()
    frame=frame[frame.announcement.notna() & (frame.announcement>=frame.period)]
    frame.to_parquet(DATA/"source_rows.parquet",index=False)
    return frame

def original_jobs(frame):
    jobs=[]
    flagged=frame[[k+"_flags" for k in FNS]].notna().any(axis=1) | frame[[k+"_uncertain" for k in FNS]].eq(True).any(axis=1)
    for row in frame.loc[flagged & frame.INFO_CODE.notna()].to_dict("records"):
        if not isinstance(row["INFO_CODE"],str) or row["period"]>"2024-12-31": continue
        for k in FNS:
            flags=re.findall(r"\d{4}-\d{2}-\d{2}",str(row[k+"_flags"]))
            has_original=(pd.notna(row[k+"_em"]) and row[k+"_update"]==row["announcement"])
            if not has_original and (any(v>row["announcement"] for v in flags) or row[k+"_uncertain"]==True):
                jobs.append((row["symbol"],row["period"],row))
                break
    return jobs

def build_events(frame, destination=DATA):
    records=[]
    columns=frame.columns.tolist()
    for row in frame.itertuples(index=False,name=None):
        r=dict(zip(columns,row))
        s,p,initial=r["symbol"],r["period"],r["announcement"]
        records.append((s,p,initial,"released",1.,"announcement",0))
        for k in FNS:
            em=r[k+"_em"]
            dates=sorted(set(re.findall(r"\d{4}-\d{2}-\d{2}",str(r[k+"_flags"]))))
            later=[day for day in dates if day>initial]
            for day in later:
                records.append((s,p,day,k,np.nan,"correction_amount_unverified",2))
            n,u=r[k+"_notice"],r[k+"_update"]
            if pd.notna(em) and pd.notna(n) and pd.notna(u):
                version_day=max(n,u,initial)
                records.append((s,p,version_day,k,em,"dated_Eastmoney",6 if u>n and version_day>initial else 3))
    # The specialized income tables occasionally retain a different dated comparison.
    # Keep both snapshots on their own disclosure dates.
    sector_files=[file for sector in ("B","I","S") for file in (DATA/("eastmoney_"+sector)).glob("*_inc.parquet")]
    sector=pd.concat([pd.read_parquet(file) for file in sector_files],ignore_index=True)
    sector["period"]=sector.REPORT_DATE.str[:10]
    sector=sector.merge(frame[["symbol","period","announcement","parent_em","profit_em","parent_update","parent_notice"]],
                        left_on=["SECURITY_CODE","period"],right_on=["symbol","period"])
    for r in sector.itertuples():
        if pd.isna(r.NOTICE_DATE) or pd.isna(r.UPDATE_DATE): continue
        notice,update=r.NOTICE_DATE[:10],r.UPDATE_DATE[:10]
        day=max(r.announcement,notice,update)
        for k,v in [("parent",r.PARENT_NETPROFIT),("profit",r.NETPROFIT)]:
            if pd.notna(v): records.append((r.symbol,r.period,day,k,v,"financial_sector_Eastmoney",6 if day>r.announcement else 3))
    for name,field,item in [("profit_sheet","n_income","profit"),
                            ("cash_flow","n_cashflow_act","cash"),
                            ("balance_sheet","total_assets","assets")]:
        raw=pd.read_parquet(DATA/"tushare_dated"/(name+".parquet"))
        if "report_type" in raw:
            raw=raw[raw.report_type.eq("1")]
        raw["symbol"]=raw.ts_code.str[:6]
        raw["period"]=pd.to_datetime(raw.end_date,format="%Y%m%d").dt.strftime("%Y-%m-%d")
        raw=raw.merge(frame[["symbol","period","announcement"]],on=["symbol","period"],validate="many_to_one")
        dates=["ann_date"]+(["f_ann_date"] if "f_ann_date" in raw else [])
        raw=raw.dropna(subset=dates+[field])
        day=pd.to_datetime(raw[dates].max(axis=1),format="%Y%m%d").dt.strftime("%Y-%m-%d")
        raw["version"]=day
        raw=raw[raw.version.ge(raw.announcement)].drop_duplicates(["symbol","period","version",field])
        raw=raw[~raw.duplicated(["symbol","period","version"],keep=False)]
        records.extend((code,period,day,item,value,"Tushare_"+name,5)
                       for code,period,day,value in raw[["symbol","period","version",field]].itertuples(index=False,name=None))
    sina=pd.concat([pd.read_parquet(f) for f in sorted((DATA/"sina_income").glob("*.parquet"))],ignore_index=True)
    sina["period"]=pd.to_datetime(sina.period,format="%Y%m%d").dt.strftime("%Y-%m-%d")
    sina["published"]=pd.to_datetime(sina.published,format="%Y%m%d").dt.strftime("%Y-%m-%d")
    sina=sina.merge(frame[["symbol","period","announcement"]],on=["symbol","period"],validate="many_to_one")
    sina["version"]=sina[["published","updated","announcement"]].max(axis=1)
    records.extend((s,p,d,"parent",v,"Sina_dated_income",0) for s,p,d,v in
                   sina[["symbol","period","version","amount"]].itertuples(index=False,name=None))
    from sse_disclosures import read as read_exchange
    exchange=read_exchange().merge(frame[["symbol","period","announcement"]],on=["symbol","period"],validate="many_to_one")
    exchange["version"]=exchange[["version","announcement"]].max(axis=1)
    records.extend((s,p,d,"parent",v,"SSE_XBRL",1) for s,p,d,v in
                   exchange[["symbol","period","version","amount"]].itertuples(index=False,name=None))
    papers=pd.read_parquet(DATA/"issuer_income_verified.parquet")
    papers=papers.merge(frame[["symbol","period","announcement"]],on=["symbol","period","announcement"],validate="many_to_one")
    records.extend((s,p,d,"parent",v,"issuer_income_row",7) for s,p,d,v in
                   papers[["symbol","period","announcement","amount"]].itertuples(index=False,name=None))
    official=pd.read_csv(ROOT/"issuer_versions.csv",dtype={"symbol":str})
    for r in official.itertuples():
        records.append((r.symbol,r.period,r.announcement,r.item,r.amount,"issuer_crosscheck",8))
    ledger=pd.DataFrame(records,columns=["symbol","period","announcement","item","amount","source","priority"])
    # Preserve dated observations when a provider replaces a row on refresh.
    journal=destination/"dated_observations.parquet"
    if journal.exists():
        archive=pd.read_parquet(journal)
        ledger=pd.concat([archive,ledger],ignore_index=True)
    identity=["symbol","period","item","announcement"]
    for extra in ["source","priority"]:
        key=identity+[extra]
        variants=ledger[key+["amount"]].drop_duplicates()
        conflicts=variants[variants.duplicated(key,keep=False)]
        if not conflicts.empty:
            raise ValueError(f"同日版本金额冲突，请核对来源与更正日：{conflicts.head(4).to_dict('records')}")
    observations=ledger.drop_duplicates(identity+["source"],keep="first")
    vendor=observations[observations.source.isin(["Tushare_profit_sheet","Tushare_cash_flow","Tushare_balance_sheet",
                                                  "Sina_dated_income","dated_Eastmoney","financial_sector_Eastmoney"])]
    spread=vendor.groupby(identity,sort=False).amount.agg(["min","max"])
    ambiguous=spread[(spread["max"]-spread["min"]).gt(.02)].reset_index()[identity]
    official_rows=observations[observations.source.isin(["SSE_XBRL","issuer_income_row","issuer_crosscheck"])]
    preferred=official_rows.sort_values("priority",kind="stable").drop_duplicates(identity,keep="last")
    ambiguous=ambiguous.merge(preferred[identity+["amount","source"]],on=identity,how="left",validate="one_to_one")
    ambiguous["source"]=ambiguous.source.fillna("conflicting_vendors")
    ambiguous["priority"]=9
    ledger=pd.concat([observations,ambiguous],ignore_index=True).sort_values(
        ["symbol","period","item","announcement","priority","source"],kind="stable")
    ledger=ledger.drop_duplicates(["symbol","period","item","announcement"],keep="last")
    with duckdb.connect(str(DB),read_only=True) as con:
        cal=disclosure_calendar(con)
    idx=cal.searchsorted(pd.to_datetime(ledger.announcement),side="right")
    ledger=ledger[idx<len(cal)].reset_index(drop=True)
    ledger["effective"]=cal[idx[idx<len(cal)]]
    assert (ledger.effective>pd.to_datetime(ledger.announcement)).all()
    pending=journal.with_suffix(".tmp")
    observations.to_parquet(pending,index=False)
    pending.replace(journal)
    ledger.to_parquet(destination/"events.parquet",index=False)
    if destination==DATA:
        ledger.groupby(["source","item"]).size().rename("events").to_csv(OUT/"version_counts.csv")
    return ledger

def ttm_states(ledger, destination=DATA):
    ledger=ledger.sort_values(["symbol","effective","announcement","priority"])
    dates=pd.to_datetime(ledger.period)
    ledger["q"]=dates.dt.year*4+dates.dt.quarter-1
    fields={k:i for i,k in enumerate(FNS)}
    changes=[]
    for symbol,rows in ledger.groupby("symbol",sort=False):
        books={}
        front=0
        previous=None
        stream=rows[["effective","q","item","amount"]].itertuples(index=False,name=None)
        for effective,events in groupby(stream,key=lambda v:v[0]):
            for _,q,item,amount in events:
                if q not in books: books[q]=np.full(4,np.nan)
                if item=="released": front=max(front,q)
                else: books[q][fields[item]]=amount
            if front==0: continue
            now=books[front]
            lastyear=books.get(front-4)
            if lastyear is None: lastyear=np.full(4,np.nan)
            final=front-front%4-1
            if front%4==3: flows=now[:3]
            elif final in books: flows=now[:3]+books[final][:3]-lastyear[:3]
            else: flows=np.full(3,np.nan)
            avg=(now[3]+lastyear[3])/2
            current=(front,*flows,avg)
            if previous is None or not np.array_equal(previous,current,equal_nan=True):
                changes.append((symbol,effective,*current))
                previous=current
    df=pd.DataFrame(changes,columns=["symbol","effective","quarter","parent_ttm","profit_ttm","cash_ttm","avg_assets"])
    df.to_parquet(destination/"financial_states.parquet",index=False)

if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("step",choices=["prepare","originals","build"])
    step=parser.parse_args().step
    if step=="prepare": input_frame()
    else:
        frame=pd.read_parquet(DATA/"source_rows.parquet")
        if step=="originals":
            income=[]
            for r in frame[frame.profit_flags.notna() & frame.INFO_CODE.notna() & frame.ACTUAL_PUBLISH_DATE.notna()].to_dict("records"):
                dates=re.findall(r"\d{4}-\d{2}-\d{2}",str(r["profit_flags"]))
                if any(d>r["ACTUAL_PUBLISH_DATE"] for d in dates) and r["parent_update"]!=r["ACTUAL_PUBLISH_DATE"]:
                    # This pass checks original earnings against both income sources.
                    # Cash and assets are cross-checked against the dated F10 statement.
                    r["cash_cs"]=r["assets_cs"]=np.nan
                    income.append((r["symbol"],r["period"],r))
            collect(income,"income_flagged")
            known={(s,p,r["INFO_CODE"]) for s,p,r in income}
            rest=[job for job in original_jobs(frame) if (job[0],job[1],job[2]["INFO_CODE"]) not in known]
            for prefix,market in [("0","SZ"),("6","SH")]:
                collect([job for job in rest if job[0].startswith(prefix)],"flagged_"+market)
        else: ttm_states(build_events(frame))

