"""获取研究用固定快照和带版本日期的公开财报，保留实际取回的行。"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
CAP_REV = "ee0fa6b2299cb5e927d2df491888c84f6c9c027a"
FS_REV = "70d8d7b4de81323363e100c520c4d029872ed037"
API = "https://datacenter-web.eastmoney.com/api/data/v1/get"
TABLES = {
    "release": ("RPT_PUBLIC_BS_APPOIN", "ACTUAL_PUBLISH_DATE,INFO_CODE"),
    "inc": ("RPT_F10_FINANCE_GINCOME", "NOTICE_DATE,UPDATE_DATE,PARENT_NETPROFIT,NETPROFIT"),
    "cf": ("RPT_F10_FINANCE_GCASHFLOW", "NOTICE_DATE,UPDATE_DATE,NETCASH_OPERATE"),
    "bs": ("RPT_F10_FINANCE_GBALANCE", "NOTICE_DATE,UPDATE_DATE,TOTAL_ASSETS"),
}

def session():
    s = requests.Session()
    s.mount("https://", HTTPAdapter(max_retries=Retry(total=5, backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504])))
    return s

def snapshot(name, url):
    path = DATA / name
    if path.exists():
        return
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix(path.suffix+".part")
    with session().get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with tmp.open("wb") as out:
            for chunk in response.iter_content(2**20):
                out.write(chunk)
    tmp.replace(path)

def quarter(job):
    kind, period, market = job
    folder = DATA / ("eastmoney" if market=="A" else "eastmoney_"+market)
    folder.mkdir(exist_ok=True)
    path = folder / f"{period}_{kind}.parquet"
    if path.exists():
        return
    tab, fields = TABLES[kind]
    params = dict(reportName=tab, columns="SECUCODE,SECURITY_CODE,REPORT_DATE,"+fields,
                  filter=f"(REPORT_DATE='{period}')(SECURITY_TYPE_CODE=\"058001001\")",
                  sortColumns="SECUCODE", sortTypes="1", pageSize=500)
    if market in ("B","I","S"):
        params["reportName"]=tab.replace("FINANCE_G","FINANCE_"+market)
        params["filter"]=f"(REPORT_DATE='{period}')"
    elif market!="A":
        bound='(SECURITY_CODE<"004000")' if market=="SZ" else '(SECURITY_CODE>="600000")(SECURITY_CODE<"606000")'
        params["filter"]=f"(REPORT_DATE='{period}')(SECURITY_TYPE_CODE!=\"058001001\"){bound}"
    rows = []
    with session() as http:
        for page in range(1, 1000):
            response = http.get(API, params={**params, "pageNumber":page}, timeout=45)
            response.raise_for_status()
            payload = response.json()
            if payload.get("code") == 9201:
                break
            if not payload.get("success"):
                raise ValueError((period, tab, payload))
            result = payload["result"]
            rows.extend(result["data"])
            if page >= result["pages"]:
                if len(rows) != result["count"]:
                    raise ValueError((period, tab, "pagination"))
                break
    df = pd.DataFrame(rows, columns=params["columns"].split(","))
    if market in ("B","I","S"):
        df=df[df.SECUCODE.str.endswith((".SH",".SZ"),na=False)]
    if df.SECUCODE.duplicated().any():
        raise ValueError((period, tab, "duplicate securities"))
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp,index=False)
    tmp.replace(path)

def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--statements-only",action="store_true")
    p.add_argument("--supplement-only",action="store_true")
    p.add_argument("--financial-only",action="store_true")
    a = p.parse_args()
    if not (a.statements_only or a.supplement_only or a.financial_only):
        evidence={
            "vanke_2022":"https://static.cninfo.com.cn/finalpage/2023-03-31/1216273928.PDF",
            "vanke_restated":"https://static.cninfo.com.cn/finalpage/2024-03-29/1219444708.PDF",
            "kangmei_2017":"https://static.cninfo.com.cn/finalpage/2018-04-26/1204793690.PDF",
            "kangmei_2018":"https://static.cninfo.com.cn/finalpage/2019-04-30/1206168292.PDF",
            "kangmei_correction":"https://static.cninfo.com.cn/finalpage/2019-04-30/1206168283.PDF"}
        for label,url in evidence.items(): snapshot("evidence/"+label+".pdf",url)
        url = f"https://huggingface.co/datasets/Zion-HF/csmar-legacy/resolve/{FS_REV}/公司研究系列/财务报表"
        for name, cn in [("income","利润表"),("cashflow","现金流量表(直接法)"),("balance","资产负债表")]:
            from ranges import complete
            sizes={"income":236436004,"cashflow":263238473,"balance":433523692}
            complete(DATA/(name+".csv"),f"{url}/{cn}/{cn}.csv",sizes[name])
        complete(DATA/"market.zip.prefix",f"https://huggingface.co/datasets/joshuaxql/qlib_data/resolve/{CAP_REV}/cn_data.zip",369125561,883089271)
    for table in ("profit_sheet","balance_sheet","cash_flow"):
        snapshot("tushare_dated/"+table+".parquet",
                 "https://huggingface.co/datasets/yifishbossman/financial-analyst-data-lite/resolve/"
                 "23a09b3e54df3f7318787075dd3f9ccc6a3da9ce/parquet/financial/"+table+".parquet")
    periods = pd.period_range("2009Q1","2026Q2",freq="Q")
    markets=["SZ","SH"] if a.supplement_only else ["A","SZ","SH","B","I","S"]
    if a.financial_only: markets=["B","I","S"]
    jobs = [(kind,str(p.end_time.date()),m) for p in periods for kind in TABLES for m in markets if kind!="release" or m not in ("B","I","S")]
    with ThreadPoolExecutor(6) as pool:
        for i,_ in enumerate(pool.map(quarter,jobs),1):
            if i%25==0: print(f"{i}/{len(jobs)} partitions",flush=True)

if __name__ == "__main__":
    main()

