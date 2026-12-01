"""从巨潮资讯的定期报告公告补回后段仍缺少的当期数字。"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import re
import time
import subprocess
import threading

import numpy as np
import pandas as pd
import requests

from download import DATA, session
from filings import ITEMS, extract, references
from statement_rows import original_amounts

LOCAL=threading.local()
SETTINGS={
    "annual_summary":("年度报告摘要","category_ndbg_szsh","2025"),
    "annual":("年度报告","category_ndbg_szsh","2025"),
    "annual_2024":("年度报告","category_ndbg_szsh","2024"),
    "q1":("第一季度报告","category_yjdbg_szsh","2026"),
    "h1":("半年度报告","category_bndbg_szsh","2026"),
}
def http():
    if not hasattr(LOCAL,"http"):LOCAL.http=session()
    return LOCAL.http

def catalog(task):
    kind,day=task
    keyword,category,year=SETTINGS[kind]
    cache=DATA/"cninfo_catalog"/f"{kind}_{day}.parquet"
    if cache.exists():return pd.read_parquet(cache)
    cache.parent.mkdir(parents=True,exist_ok=True)
    entries=[]
    for page in range(1,400):
        p=dict(pageNum=page,pageSize=30,tabName="fulltext",column="szse",plate="",
               searchkey=keyword,seDate=day+"~"+day,category=category,isHLtitle="false",sortName="time",sortType="asc")
        time.sleep(.45)
        r=http().post("https://www.cninfo.com.cn/new/hisAnnouncement/query",data=p,timeout=35)
        if r.status_code in (403,429):
            time.sleep(max(12,int(r.headers.get("Retry-After","0") or 0)))
            r=http().post("https://www.cninfo.com.cn/new/hisAnnouncement/query",data=p,timeout=35)
        if r.status_code in (403,429):
            print("catalog temporarily unavailable",kind,day,flush=True)
            break
        r.raise_for_status();j=r.json()
        for a in j.get("announcements") or []:
            title=re.sub("<[^>]+>","",a["announcementTitle"])
            if year not in title or any(s in title for s in ["英文","修订","取消","更正","补充","审计报告","核查"]):continue
            if kind!="annual_summary" and "摘要" in title:continue
            if keyword not in title or not a.get("adjunctUrl"):continue
            published=str(pd.to_datetime(a["announcementTime"],unit="ms",utc=True).tz_convert("Asia/Shanghai").date())
            entries.append((a["secCode"],published,a["announcementId"],title,"https://static.cninfo.com.cn/"+a["adjunctUrl"]))
        if page*30>=j["totalAnnouncement"]:break
    df=pd.DataFrame(entries,columns=["symbol","announcement","id","title","url"])
    tmp=cache.with_suffix(".tmp");df.to_parquet(tmp,index=False);tmp.replace(cache)
    return df

def fetch(job):
    kind,r=job
    record={k:r[k] for k in ["symbol","period","announcement","id","title","url"]}
    record["published"]=r.get("published",r["announcement"])
    try:
        res=http().get(r["url"],timeout=(12,45));res.raise_for_status()
        if not res.content.startswith(b"%PDF-"):raise ValueError("not PDF")
        text=subprocess.run(["pdftotext","-layout","-enc","UTF-8","-","-"],input=res.content,
              check=True,capture_output=True,timeout=65).stdout.decode("utf-8","replace")
        record["sha256"]=hashlib.sha256(res.content).hexdigest()
        matches=extract(text,references(r))
        # Standard issuer summary: current-year column followed by prior year.
        # Accept a different original only with an explicit monetary unit and ordered headers.
        if kind=="annual_summary" and "assets" not in matches:
            lines=text.splitlines()
            for i,line in enumerate(lines):
                row=re.match(r"^\s*(?:总资产|资产总计)\s*(?:[（(]([^）)]*)[）)])?\s{2,}([\d,，]+(?:\.\d+)?)",line)
                if not row:continue
                context="\n".join(lines[max(0,i-40):i+1])
                if not re.search(r"2025\s*年(?:末|度|\s*12\s*月\s*31\s*日)?[^\n]*2024\s*年",context):continue
                units=re.findall(r"单位\s*[:：]\s*(?:人民币)?\s*(百万元|千元|亿元|万元|元)",context)
                unit=row.group(1) or (units[-1] if units else "")
                scale={"元":1,"千元":1000,"万元":10000,"百万元":1000000,"亿元":100000000}.get(unit)
                if scale:
                    matches["assets"]=(float(row[2].replace(",","").replace("，",""))*scale,line.strip())
                    break
        if kind=="annual_2024":
            unassisted=original_amounts(text,2024)
            conflicts=[]
            for k,(amount,line) in unassisted.items():
                if k in matches:
                    if not np.isclose(matches[k][0],amount,rtol=1e-6,atol=.01):conflicts.append(k)
                else:matches[k]=(amount,line)
            record["direct_conflicts"]=",".join(conflicts)
        for k,(n,line) in matches.items(): record[k]=n;record[k+"_line"]=line
        record["status"]="read"
    except (requests.RequestException,subprocess.SubprocessError,ValueError) as exc:
        record["status"]=type(exc).__name__
    return record

def recover(fy2024=False):
    f=pd.read_parquet(DATA/"source_rows.parquet")
    q1=f[f.period=="2026-03-31"].set_index("symbol").announcement
    existing={}
    for group in ["annual_2025","recent_full"]:
        for path in (DATA/"filings"/group).glob("*.parquet"):
            for r in pd.read_parquet(path).to_dict("records"):
                key=(r["symbol"],r["period"])
                existing.setdefault(key,set()).update(k for k in ITEMS if pd.notna(r.get(k)))
    needed=[]
    for r in f[f.period.isin(["2025-12-31","2026-03-31","2026-06-30"]) & f.announcement.le("2026-09-24")].to_dict("records"):
        first=r["announcement"];key=(r["symbol"],r["period"])
        late={k for k in ITEMS if isinstance(r[k+"_update"],str) and r[k+"_update"]>first}-existing.get(key,set())
        if r["period"]=="2025-12-31":
            if q1.get(r["symbol"],"9999")<=first:late.discard("assets")
            if not late: continue
            kind="annual_summary" if late=={"assets"} else "annual"
        else:
            if not late:continue
            kind="q1" if r["period"].endswith("03-31") else "h1"
        needed.append((kind,r))
    if fy2024:
        needed=[]
        for r in f[(f.period=="2024-12-31") & f.announcement.le("2026-09-24")].to_dict("records"):
            first=r["announcement"]
            cs_missing=any(pd.isna(r[k+"_cs"]) for k in ITEMS)
            late_or_missing=any(pd.isna(r[k+"_update"]) or r[k+"_update"]>first for k in ITEMS)
            if cs_missing and late_or_missing:
                needed.append(("annual_2024",r))
    tasks=sorted({(kind,r["announcement"]) for kind,r in needed})
    with ThreadPoolExecutor(1) as pool:
        catalogues=dict(zip(tasks,pool.map(catalog,tasks)))
    indices={kind:pd.concat([d for (k,_),d in catalogues.items() if k==kind],ignore_index=True).drop_duplicates("id")
             for kind in sorted({k for k,_ in tasks})}
    def select(d,r):
        pool=d[d.symbol==r["symbol"]].copy()
        distance=(pd.to_datetime(pool.announcement)-pd.Timestamp(r["announcement"])).abs()
        pool=pool.loc[distance.le(pd.Timedelta(days=7))]
        if pool.empty:return None
        pool["distance"]=distance.loc[pool.index]
        doc=pool.sort_values(["distance","announcement","id"]).iloc[0].to_dict()
        doc["published"]=doc["announcement"]
        doc["announcement"]=max(r["announcement"],doc["published"])
        return {**r,**doc}
    jobs=[];missing=[]
    for kind,r in needed:
        doc=select(indices[kind],r)
        if doc is None: missing.append((kind,r))
        else:jobs.append((kind,doc))
    targeted=DATA/("cninfo_targeted_2024.parquet" if fy2024 else "cninfo_targeted_catalog.parquet")
    if missing and not targeted.exists():
        universe=http().get("https://www.cninfo.com.cn/new/data/szse_stock.json",timeout=25)
        universe.raise_for_status()
        org={x["code"]:x["orgId"] for x in universe.json()["stockList"]}
        paused=threading.Event()
        def by_stock(job):
            kind,r=job;sym=r["symbol"];day=pd.Timestamp(r["announcement"])
            if sym not in org or paused.is_set():return []
            keyword,category,year=SETTINGS[kind]
            p=dict(pageNum=1,pageSize=30,tabName="fulltext",column="szse",plate="",stock=sym+","+org[sym],
                   searchkey="",category=category,isHLtitle="false",
                   seDate=str((day-pd.Timedelta(days=5)).date())+"~"+str((day+pd.Timedelta(days=5)).date()))
            try:
                time.sleep(.4)
                resp=http().post("https://www.cninfo.com.cn/new/hisAnnouncement/query",data=p,timeout=25)
                if resp.status_code in (403,429,567):paused.set();return []
                resp.raise_for_status()
                docs=[]
                for a in resp.json().get("announcements") or []:
                    t=re.sub(r"\s|<[^>]+>","",a["announcementTitle"])
                    if year not in t or a["secCode"]!=sym or not a.get("adjunctUrl") or any(x in t for x in ["英文","修订","取消","更正","补充","核查","审计"]):continue
                    if keyword not in t and not (kind=="annual_summary" and "年报摘要" in t):continue
                    if kind!="annual_summary" and "摘要" in t:continue
                    pub=str(pd.to_datetime(a["announcementTime"],unit="ms",utc=True).tz_convert("Asia/Shanghai").date())
                    docs.append((kind,sym,pub,a["announcementId"],t,"https://static.cninfo.com.cn/"+a["adjunctUrl"]))
                return docs
            except requests.RequestException:return []
        entries=[]
        with ThreadPoolExecutor(2) as pool:
            for block in pool.map(by_stock,missing):entries.extend(block)
        tmp=targeted.with_suffix(".tmp")
        pd.DataFrame(entries,columns=["kind","symbol","announcement","id","title","url"]).to_parquet(tmp,index=False);tmp.replace(targeted)
    if targeted.exists():
        other=pd.read_parquet(targeted)
        for kind,r in missing:
            doc=select(other[other.kind==kind],r)
            if doc is not None:jobs.append((kind,doc))
    print(f"CNINFO originals {len(jobs)} matched / {len(needed)} needed",flush=True)
    dest=DATA/("cninfo_fy2024" if fy2024 else "cninfo_originals");dest.mkdir(exist_ok=True)
    jobs.sort(key=lambda j:(j[0],j[1]["symbol"],j[1]["period"]))
    cached={}
    for p in dest.glob("*.parquet"):
        for r in pd.read_parquet(p).to_dict("records"):
            if r["status"]=="read":cached[r["id"]]=r
    with ThreadPoolExecutor(6) as pool:
        for i in range(0,len(jobs),50):
            block=jobs[i:i+50]
            for r in pool.map(fetch,[j for j in block if j[1]["id"] not in cached]):
                cached[r["id"]]=r
            out=dest/f"{i//50:04d}.parquet";tmp=out.with_suffix(".tmp")
            pd.DataFrame([cached[r["id"]] for _,r in block]).to_parquet(tmp,index=False);tmp.replace(out)
            if i%500==0:print(i+len(block),flush=True)

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--fy2024",action="store_true")
    recover(parser.parse_args().fy2024)

