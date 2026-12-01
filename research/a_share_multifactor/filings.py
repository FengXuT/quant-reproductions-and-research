"""用原公告中的当期金额验证版本。保存公告编号、原文行和印刷精度下的金额。"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import re
import subprocess
import threading

import numpy as np
import pandas as pd
import requests

from download import DATA, session

ITEMS = {"parent":"PARENT_NETPROFIT","profit":"NETPROFIT","cash":"NETCASH_OPERATE","assets":"TOTAL_ASSETS"}
LABELS = {
    "parent":r"归属(?:于)?(?:母公司(?:所有者|股东)|上市公司股东|本公司股东|本公司拥有人).*?(?:净利润|净亏损)",
    "profit":r"^(?:[四五六七八][、.．])?净(?:利润|亏损)(?:$|[（(：:])",
    "cash":r"经营活动产生的现金流量净额",
    "assets":r"^(?:资产总计|资产总额|总资产)(?:$|[（(])",
}
LOCAL = threading.local()
SOURCE_PAUSED = threading.Event()

def east(kind):
    files = [f for folder in ("eastmoney", "eastmoney_SZ", "eastmoney_SH", "eastmoney_B", "eastmoney_I", "eastmoney_S") for f in sorted((DATA/folder).glob(f"*_{kind}.parquet"))]
    chunks = [pd.read_parquet(f) for f in files]
    frame = pd.concat([df for df in chunks if len(df)],ignore_index=True)
    frame = frame.loc[frame.SECURITY_CODE.str.match(r"^(60[0135]|00[0123])") & frame.SECUCODE.str.endswith((".SH",".SZ"))].copy()
    frame.rename(columns={"SECURITY_CODE":"symbol","REPORT_DATE":"period"},inplace=True)
    for col in ["period","NOTICE_DATE","UPDATE_DATE","ACTUAL_PUBLISH_DATE"]:
        if col in frame: frame[col] = frame[col].str[:10]
    frame=frame[frame.SECUCODE.eq(frame.symbol+np.where(frame.symbol.str.startswith("6"),".SH",".SZ"))]
    return frame.drop_duplicates(["symbol","period"],keep="first").set_index(["symbol","period"])

def sources():
    data = east("release")[["ACTUAL_PUBLISH_DATE","INFO_CODE"]]
    for kind,names in [("inc",["parent","profit"]),("cf",["cash"]),("bs",["assets"])]:
        t=east(kind)
        cols={}
        for n in names:
            cols[n+"_em"]=t[ITEMS[n]]
            cols[n+"_notice"]=t.NOTICE_DATE
            cols[n+"_update"]=t.UPDATE_DATE
        data=data.join(pd.DataFrame(cols),how="outer")
    return data

def references(frame):
    refs = {key:[] for key in ITEMS}
    for key in refs:
        for field in [key+"_cs",key+"_em"]:
            n=frame.get(field)
            if pd.notna(n) and n != 0: refs[key].append(float(n))
    return refs

def extract(text,refs):
    # Only the first amount in a labelled row can establish the current-period value.
    # The later comparison columns often contain a different vintage.
    found={}
    units=(1,1000,10000,1000000,100000000)
    lines=text.splitlines()
    for index,line in enumerate(lines):
        if index+1<len(lines) and re.match(r'^\s{3,}[(（−－\-]?[\d,]+(?:\.\d+)?[)）]?\s{2,}',lines[index+1]) and not re.search(r'\d[\d,]*\.\d{2}',line):
            line=line.rstrip()+'    '+lines[index+1].strip()
        parts=re.split(r"\s{2,}|\t+",line.strip())
        if len(parts)<2: continue
        label=parts[0].replace(" ","").lstrip("0123456789.．")
        for key,expr in LABELS.items():
            if key in found or not refs[key] or not re.search(expr,label): continue
            for col in parts[1:]:
                match=re.fullmatch(r"[\(（]?[−－\-]?[\d,，]+(?:\.\d+)?[\)）]?",col.strip())
                if not match: continue
                raw=match[0].replace(",","").replace("，","").translate(str.maketrans("−－（）","--()"))
                if "." not in raw and len(raw.strip("-()"))<4: continue
                v=float(raw.strip("()"))*(-1 if raw.startswith("(") else 1)
                decimals=len(raw.split(".")[1].rstrip(")")) if "." in raw else 0
                for scale in units:
                    digits=10**(-decimals)
                    if any(abs(ref/scale-v)<=digits*.501+abs(v)*1e-13 for ref in refs[key]):
                        found[key]=(v*scale,line.strip())
                        break
                break
    return found

def fetch(item):
    symbol,period,row=item
    code=row["INFO_CODE"]
    record=dict(symbol=symbol,period=period,code=code)
    url=f"https://pdf.dfcfw.com/pdf/H2_{code}_1.pdf"
    if not hasattr(LOCAL,"http"): LOCAL.http=session()
    try:
        if SOURCE_PAUSED.is_set():
            record["status"]="source_unavailable"
            return record
        r=LOCAL.http.get(url,timeout=(10,35))
        if r.status_code in (403,429,567):
            SOURCE_PAUSED.set()
            record["status"]="source_unavailable"
            return record
        r.raise_for_status()
        if r.content[:5]!=b"%PDF-": raise ValueError("not PDF")
        conv=subprocess.run(["pdftotext","-layout","-enc","UTF-8","-","-"],input=r.content,
                            capture_output=True,timeout=60,check=True)
        text=conv.stdout.decode("utf-8","replace")
        record["sha256"]=hashlib.sha256(r.content).hexdigest()
        record["bytes"]=len(r.content)
        doc=re.sub(r"\s+","",text[:8000])
        yr,month=period[:4],period[5:7]
        titles={"03":("第一季度","一季度","第1季度"),"06":("半年度","中期","中期业绩","中报"),
                "09":("第三季度","三季度","第3季度"),"12":("年度报告","年年度","年报")}
        if yr not in doc or not any(s in doc for s in titles[month]):
            record["status"]="title_unconfirmed"
            return record
        matches=extract(text,references(row))
        for key,(value,line) in matches.items():
            record[key]=value
            record[key+"_line"]=line
        record["status"]="read"
    except (requests.RequestException,ValueError,subprocess.SubprocessError) as error:
        record["status"]=type(error).__name__
    return record

def collect(jobs,label):
    from itertools import islice
    path=DATA/"filings"/label
    path.mkdir(exist_ok=True,parents=True)
    auto=iter(sorted(jobs,key=lambda job:job[:2]))
    cached={}
    for old in sorted(path.glob("*.parquet")):
        frame=pd.read_parquet(old)
        if "parser" not in frame: continue
        for r in frame.to_dict("records"):
            if r["status"] in ("read","title_unconfirmed","ValueError","HTTPError","source_unavailable"):
                cached[(r["symbol"],r["period"],r["code"])]=r
    with ThreadPoolExecutor(12) as pool:
        i=0
        while batch:=list(islice(auto,64)):
            out=path/f"{i:04d}.parquet"
            i+=1
            keys=[(s,p,r["INFO_CODE"]) for s,p,r in batch]
            missing=[job for job,key in zip(batch,keys) if key not in cached]
            for r in pool.map(fetch,missing):
                cached[(r["symbol"],r["period"],r["code"])]=r
            if not missing and out.exists():
                old=pd.read_parquet(out,columns=["symbol","period","code"])
                if list(old.itertuples(index=False,name=None))==keys: continue
            df=pd.DataFrame([cached[key] for key in keys])
            df["parser"]=2
            tmp=out.with_suffix(".tmp")
            df.to_parquet(tmp,index=False)
            tmp.replace(out)
            if i%10==0:print(label,i*64,flush=True)

if __name__=="__main__":
    frame=sources().reset_index()
    frame=frame[frame.period.isin(["2025-03-31","2025-06-30","2025-09-30"]) & frame.INFO_CODE.notna()]
    jobs=[(r["symbol"],r["period"],r) for r in frame.to_dict("records")]
    collect(jobs,"2025")
    # Earlier research caches may predate the bank, insurer and broker tables.
    specialized=set()
    for kind in ("B","I","S"):
        for path in (DATA/("eastmoney_"+kind)).glob("2025-*_bs.parquet"):
            specialized.update(pd.read_parquet(path,columns=["SECURITY_CODE"]).SECURITY_CODE)
    primary=pd.concat([pd.read_parquet(path) for path in (DATA/"filings"/"2025").glob("*.parquet")])
    missing=set(primary.loc[primary.reindex(columns=list(ITEMS)).isna().any(axis=1),"code"])
    collect([j for j in jobs if j[0] in specialized and j[2]["INFO_CODE"] in missing],"financial_2025")

