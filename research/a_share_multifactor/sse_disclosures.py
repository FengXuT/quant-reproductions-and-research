"""读取上交所上市公司XBRL业绩概览以及相应报告的实际披露日期。"""
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from download import DATA,session

URL="https://query.sse.com.cn/commonSoaQuery.do"
def collect(year):
    dest=DATA/"sse_xbrl";dest.mkdir(exist_ok=True)
    with session() as http:
        http.headers["Referer"]="https://www.sse.com.cn/disclosure/listedinfo/listedcompanies/"
        for key,params in [("dates",dict(sqlId="COMMON_SSE_PL_XBRL_YJGL",startYear=year,endYear=year,type="inParams"))]:
            file=dest/f"{year}_{key}.parquet"
            if file.exists():continue
            rows=[]
            for page in range(1,1000):
                result=http.get(URL,params={**params,"isPagination":"true","pageHelp.pageNo":page,"pageHelp.pageSize":300},timeout=30)
                result.raise_for_status();j=result.json()["pageHelp"]
                assert j["pageNo"]==page
                rows.extend(j["data"])
                if page>=j["pageCount"]:break
            assert len(rows)==j["total"]
            df=pd.DataFrame(rows)
            tmp=file.with_suffix(".part");df.to_parquet(tmp,index=False);tmp.replace(file)
            print(year,key,len(df),flush=True)

def read():
    folder=DATA/"sse_xbrl"
    dates=pd.concat([pd.read_parquet(f) for f in sorted(folder.glob("*_dates.parquet"))],ignore_index=True)
    vals=pd.concat([pd.read_parquet(f) for f in sorted(folder.glob("stocks_*.parquet"))],ignore_index=True)
    ids=["STOCK_ID","REPORT_YEAR","REPORT_PERIOD_ID"]
    dates=dates.groupby(ids,as_index=False).ACTUAL_DATE.max()
    vals=vals[ids+["S2090_0040"]].drop_duplicates()
    vals=vals[~vals.duplicated(ids,keep=False)]
    rows=vals.merge(dates,on=ids,validate="one_to_one")
    ends=rows.REPORT_PERIOD_ID.map({"1000":"-06-30","5000":"-12-31"})
    rows["period"]=rows.REPORT_YEAR+ends
    rows["amount"]=pd.to_numeric(rows.S2090_0040.str.replace(",",""),errors="coerce")*10000
    return rows.dropna(subset=["amount","period","ACTUAL_DATE"]).rename(columns={"STOCK_ID":"symbol","ACTUAL_DATE":"version"})
def company(symbol):
    params=dict(sqlId="COMMON_SSE_PL_XBRL_YJGL_XQ",reportYear=",".join(map(str,range(2017,2027))),stockId=symbol,isPagination="false")
    with session() as http:
        response=http.get(URL,params=params,headers={"Referer":"https://www.sse.com.cn/"},timeout=25)
        response.raise_for_status()
        j=response.json()
        records=j.get("result") or []
        assert all(x.get("STOCK_ID")==symbol for x in records)
        return records

if __name__=="__main__":
    with ThreadPoolExecutor(4) as pool:list(pool.map(collect,range(2018,2027)))
    folder=DATA/"sse_xbrl"
    dates=pd.concat([pd.read_parquet(f) for f in folder.glob("*_dates.parquet")],ignore_index=True)
    codes=sorted(s for s in dates.STOCK_ID.unique() if s.startswith(("600","601","603","605")))
    with ThreadPoolExecutor(8) as pool:
        for i in range(0,len(codes),40):
            subset=codes[i:i+40];out=folder/f"stocks_{subset[0]}_{subset[-1]}.parquet"
            if out.exists():continue
            records=[r for result in pool.map(company,subset) for r in result]
            tmp=out.with_suffix(".part")
            pd.DataFrame(records).to_parquet(tmp,index=False);tmp.replace(out)
            if i%200==0:print(i,len(codes),flush=True)
