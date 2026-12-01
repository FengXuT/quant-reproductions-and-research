"""从有日期的发行人定期报告提取合并利润表的当期归母净利润。"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import re
import subprocess
import threading
import sys
import pandas as pd
import requests
from download import DATA

NUMBER=r"[\-−－]?[\d,，]+(?:\.\d+)?"
LABEL=re.compile(r"归属于?母公司(?:股东|所有者)(?:的)?净(?:利润|亏损)")
UNITS={"元":1,"千元":1000,"万元":10000,"百万元":1000000,"亿元":100000000}
LOCAL=threading.local()

def parse(text,period):
    year,month=int(period[:4]),int(period[5:7])
    lines=[line for line in text.splitlines() if line.strip()]
    clean=[re.sub(r"\s+","",l) for l in lines]
    for i,line in enumerate(clean):
        title=re.sub(r"^(?:[一二三四五六七八九十\d]+[、.．]|[（(][一二三四五六七八九十\d]+[）)])","",line)
        if not re.fullmatch(r"合并(?:年初[至到]报告期末)?利润表",title):continue
        head="".join(clean[i:i+22])
        if month==9 and "年初" not in title and not re.search(r"1[至到\-－—–~～至]9月|1月[至到\-－—–~～]9月|前三季度|1月1日.{0,12}9月30日",head):continue
        if "本期发生额" not in head and str(year)+"年" not in head:continue
        units=set(re.findall(r"(?:单位[:：])(?:人民币)?(百万元|千元|万元|亿元|元)",head))
        if len(units)!=1:continue
        for j in range(i+1,min(i+145,len(lines))):
            if re.fullmatch(r"(?:[\d一二三四五六七八九十]+[、.．])?(?:母公司|合并)(?:资产负债表|利润表|现金流量表)",clean[j]):break
            cells=re.split(r"\s{2,}",lines[j].strip())
            if not LABEL.search(cells[0].replace(" ","")):continue
            vals=[c for c in cells[1:] if re.fullmatch(NUMBER,c) or c in ("—","-")]
            if not vals and j+1<len(lines):
                following=re.split(r"\s{2,}",lines[j+1].strip())
                if len(following)==2 and all(re.fullmatch(NUMBER,c) or c in ("—","-") for c in following):
                    vals=following
            if len(vals)==3 and re.fullmatch(r"\d{1,3}",vals[0]):vals=vals[1:]
            if len(vals)!=2 or not re.fullmatch(NUMBER,vals[0]):continue
            val=float(vals[0].replace(",","").replace("，","").replace("−","-").replace("－","-"))
            return val*UNITS[next(iter(units))],title+" | "+next(iter(units))+" | "+lines[j].strip()+" | "+" / ".join(vals)
    if month==9:
        # Some Shanghai reports give a four-column profit statement and a separate
        # two-period year-to-date table in the front-page financial highlights.
        for j,line in enumerate(lines[:280]):
            cells=re.split(r"\s{2,}",line.strip())
            label=cells[0].replace(" ","")
            if not re.fullmatch(r"归属于上市公司股东的净利润(?:[（(]元[）)])?",label):continue
            before="".join(clean[max(0,j-35):j+1])
            header="".join(clean[max(0,j-7):j])
            if not re.search(r"年初至报告期末.{0,14}上年初至上年报告期末",header):continue
            if not any(t in before for t in ("主要会计数据","主要财务数据","主要财务指标")):continue
            units=set(re.findall(r"单位[:：](?:人民币)?(百万元|千元|万元|亿元|元)",before))
            if label.endswith(("（元）","(元)")):units.add("元")
            if len(units)!=1:continue
            if len(cells)<3 or not all(re.fullmatch(NUMBER,c) for c in cells[1:3]):continue
            val=float(cells[1].replace(",","").replace("，","").replace("−","-").replace("－","-"))
            return val*UNITS[next(iter(units))],"年初至报告期末 | "+next(iter(units))+" | "+line.strip()
    return None

def read(job,url=None):
    code,period,day,doc=job
    url=url or f"https://pdf.dfcfw.com/pdf/H2_{doc}_1.pdf"
    record=dict(symbol=code,period=period,announcement=day,document=doc,url=url)
    if not hasattr(LOCAL,"s"):LOCAL.s=requests.Session()
    try:
        r=LOCAL.s.get(url,timeout=(8,20))
        r.raise_for_status()
        if not r.content.startswith(b"%PDF-"):return dict(record,status="not_pdf")
        t=subprocess.run(["pdftotext","-layout","-enc","UTF-8","-","-"],input=r.content,capture_output=True,timeout=100,check=True).stdout.decode("utf8")
        cover=re.sub(r"\s+","",t[:4200])
        title={"03":r"年(?:第?一季度|第1季度)报告","06":r"年(?:半年度|中期)报告",
               "09":r"年(?:第?三季度|第3季度)报告","12":r"年(?:年)?度报告"}[period[5:7]]
        if not re.search(period[:4]+title,cover):return dict(record,status="title")
        if any(k in cover[:450] for k in ("更正后","修订版","修订稿","更新后")):return dict(record,status="revision")
        hit=parse(t,period)
        if hit:return dict(record,status="accepted",amount=hit[0],line=hit[1],sha256=hashlib.sha256(r.content).hexdigest())
        return dict(record,status="no_unambiguous_row")
    except (requests.RequestException,subprocess.SubprocessError) as exc:
        return dict(record,status=type(exc).__name__)

def main():
    folder=DATA/"issuer_income";folder.mkdir(exist_ok=True)
    f=pd.read_parquet(DATA/"source_rows.parquet",columns=["symbol","period","announcement","INFO_CODE"])
    f=f[f.period.between("2017-01-01","2026-06-30") & f.INFO_CODE.notna()].copy()
    indexed=pd.to_datetime(f.INFO_CODE.str.extract(r"^AN(\d{8})",expand=False),format="%Y%m%d",errors="coerce")
    diff=(pd.to_datetime(f.announcement)-indexed).dt.days
    f=f[diff.between(0,1)]
    # Fixed order across dates, independent of scores, returns and future listing status.
    ids=sorted(f.symbol.unique(),key=lambda s:hashlib.sha256(s.encode()).hexdigest())
    early=len(sys.argv)>1 and sys.argv[1]=="early"
    if early:
        older=set(f.loc[f.period.eq("2017-09-30"),"symbol"])
        selected=[s for s in ids[192:] if s in older][:160]
        f=f[f.period.isin(["2017-09-30","2017-12-31","2018-09-30","2018-12-31","2019-09-30","2019-12-31","2020-09-30"])]
    else:
        selected=ids[:int(sys.argv[1])] if len(sys.argv)>1 else ids
    done=set()
    for file in folder.glob("*.parquet"):
        g=pd.read_parquet(file,columns=None)
        if "parser" not in g:g=g[g.status.isin(["accepted","revision"])]
        done.update(g.loc[g.status.isin(["accepted","revision","title","no_unambiguous_row"]),"document"])
    rows=f[f.symbol.isin(selected) & ~f.INFO_CODE.isin(done)]
    with ThreadPoolExecutor(5 if early else 12) as pool:
        for j in range(0,len(rows),64):
            batch=rows.iloc[j:j+64]
            out=pd.DataFrame(pool.map(read,batch.itertuples(index=False,name=None)))
            out["parser"]=2
            name=hashlib.sha256("|".join(batch.INFO_CODE).encode()).hexdigest()[:14]
            tmp=folder/(name+".part")
            out.to_parquet(tmp,index=False);tmp.replace(folder/(name+".parquet"))
            print(j+len(out),out.status.value_counts().to_dict(),flush=True)
            if out.status.isin(["HTTPError","ProxyError","ConnectionError"]).all():break
def alternate():
    folder=DATA/"issuer_income"
    raw=pd.concat([pd.read_parquet(f) for f in folder.glob("*.parquet")],ignore_index=True)
    known=set(raw.loc[raw.status.isin(["accepted","title","revision","no_unambiguous_row"]),"document"])
    pending=raw[~raw.document.isin(known)].drop_duplicates("document")
    if pending.empty:return
    with requests.Session() as http:
        ids=http.get("https://www.cninfo.com.cn/new/data/szse_stock.json",timeout=20).json()["stockList"]
        org={r["code"]:r["orgId"] for r in ids}
        results=[]
        for r in pending.itertuples():
            if r.symbol not in org:continue
            params=dict(stock=r.symbol+","+org[r.symbol],pageNum=1,pageSize=50,tabName="fulltext",column="szse",
                        seDate=r.announcement+"~"+r.announcement,isHLtitle="false")
            response=http.post("https://www.cninfo.com.cn/new/hisAnnouncement/query",data=params,timeout=25)
            response.raise_for_status()
            names={"03":r"(?:第一|一)季度","06":"半年度","09":r"(?:第三|三)季度","12":"年度"}
            title=names[r.period[5:7]]
            matched=[]
            for entry in response.json().get("announcements") or []:
                name=entry["announcementTitle"]
                if entry["secCode"]!=r.symbol or r.period[:4] not in name or not re.search(title+"报告",name):continue
                if any(w in name for w in ["摘要","更正","英文","修订","H股","更新","取消"]):continue
                if entry["adjunctUrl"].startswith("finalpage/"+r.announcement+"/"):matched.append(entry)
            if len(matched)!=1:continue
            url="https://static.cninfo.com.cn/"+matched[0]["adjunctUrl"]
            results.append(read((r.symbol,r.period,r.announcement,r.document),url))
        if results:
            out=pd.DataFrame(results).assign(parser=4)
            name=hashlib.sha256("|".join(out.document).encode()).hexdigest()[:12]
            target=folder/("cninfo_"+name+".parquet")
            tmp=target.with_suffix(".part");out.to_parquet(tmp,index=False);tmp.replace(target)
            print(out.status.value_counts().to_dict(),flush=True)

def freeze():
    batches=sorted((DATA/"issuer_income").glob("*.parquet"))
    raw=pd.concat([pd.read_parquet(f) for f in batches],ignore_index=True)
    used=raw[raw.status.eq("accepted")].drop_duplicates(["symbol","period","announcement","document","amount"])
    key=["symbol","period","announcement"]
    assert not used.drop_duplicates(key+["amount"]).duplicated(key).any()
    used=used.drop_duplicates(key).sort_values(key)
    used.to_parquet(DATA/"issuer_income_verified.parquet",index=False)
    print("原始合并利润表",len(used),"份",used.symbol.nunique(),"家公司",flush=True)

if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="alternate":alternate()
    elif len(sys.argv)>1 and sys.argv[1]=="q3":
        folder=DATA/"issuer_income"
        raw=pd.concat([pd.read_parquet(f) for f in folder.glob("*.parquet")],ignore_index=True)
        parser=raw.get("parser",pd.Series(index=raw.index,dtype=float))
        settled=raw.status.isin(["title","revision","no_unambiguous_row"])
        complete=set(raw.loc[raw.status.eq("accepted") | (parser.eq(4)&settled)
                             | (parser.eq(3)&raw.status.eq("no_unambiguous_row")),"document"])
        jobs=raw[((raw.status.eq("no_unambiguous_row") & raw.period.str.endswith("09-30")) | raw.status.eq("title")) & ~raw.document.isin(complete)]
        jobs=jobs.drop_duplicates("document")[["symbol","period","announcement","document"]]
        with ThreadPoolExecutor(6) as pool:
            for start in range(0,len(jobs),64):
                batch=jobs.iloc[start:start+64]
                out=pd.DataFrame(pool.map(read,batch.itertuples(index=False,name=None))).assign(parser=4)
                target=folder/("checked_"+batch.document.iloc[0]+".parquet")
                tmp=target.with_suffix(".part");out.to_parquet(tmp,index=False);tmp.replace(target)
    elif len(sys.argv)>1 and sys.argv[1]=="freeze":freeze()
    else:main()

