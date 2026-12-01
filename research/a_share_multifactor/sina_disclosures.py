"""保存新浪合并利润表中带报告发布日期与更新时间的归母净利润。"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone,timedelta
import threading
import pandas as pd
import requests
from download import DATA,session

URL="https://quotes.sina.cn/cn/api/openapi.php/CompanyFinanceService.getFinanceReport2022"
LOCAL=threading.local()
def get(code):
    if not hasattr(LOCAL,"http"):LOCAL.http=session()
    paper=("sh" if code.startswith("6") else "sz")+code
    resp=LOCAL.http.get(URL,params=dict(paperCode=paper,source="lrb",type=0,page=1,num=100),timeout=20)
    resp.raise_for_status()
    j=resp.json()["result"]
    if j["status"]["code"]!=0:raise ValueError((paper,j["status"]))
    reports=j.get("data") or {}
    if not isinstance(reports,dict):return []
    table=reports.get("report_list") or {}
    out=[]
    for p,r in table.items():
        if not "20090101"<=p<="20260630" or r.get("rType")!="合并期末" or r.get("rCurrency")!="CNY" or r.get("data_source")!="定期报告":continue
        ts=r.get("update_time");date=r.get("publish_date")
        if not str(ts).isdigit() or int(ts)<=0 or not str(date).isdigit() or len(str(date))!=8:continue
        for v in r["data"]:
            if v["item_field"]=="PARENETP" and v["item_title"]=="归属于母公司所有者的净利润" and v["item_value"] not in (None,"","--"):
                updated=datetime.fromtimestamp(int(ts),timezone(timedelta(hours=8))).date().isoformat()
                out.append((code,p,str(date),updated,float(v["item_value"])))
    return out
def main():
    folder=DATA/"sina_income";folder.mkdir(exist_ok=True)
    codes=sorted(pd.read_parquet(DATA/"source_rows.parquet",columns=["symbol"]).symbol.unique())
    with ThreadPoolExecutor(6) as pool:
        for start in range(0,len(codes),32):
            subset=codes[start:start+32];dest=folder/f"{subset[0]}_{subset[-1]}.parquet"
            if dest.is_file():continue
            rows=[r for group in pool.map(get,subset) for r in group]
            df=pd.DataFrame(rows,columns=["symbol","period","published","updated","amount"])
            tmp=dest.with_suffix(".part");df.to_parquet(tmp,index=False);tmp.replace(dest)
            if start%320==0:print(start,len(codes),flush=True)
if __name__=="__main__":main()
