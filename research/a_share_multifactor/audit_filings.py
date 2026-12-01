"""用两个交易所的原公告，抽查报表快照与现值一致和不一致的记录。"""
import numpy as np
import pandas as pd
from filings import DATA, collect
from fundamentals import FNS, OUT

def run():
    d=pd.read_parquet(DATA/"source_rows.parquet")
    d=d[d.period.le("2024-12-31") & d.INFO_CODE.notna() & d.parent_cs.notna() & d.parent_em.notna()].copy()
    d["era"]=(d.period.str[:4].astype(int)-2009)//4
    d["exchange"]=d.symbol.str[:1]
    d["parent_changed"]=(d.parent_em-d.parent_cs).abs()>.01
    rng=np.random.default_rng(20261119)
    groups=[]
    for _,g in d.groupby(["era","exchange","parent_changed"],sort=True):
        groups.append(g.iloc[rng.choice(len(g),min(3,len(g)),replace=False)])
    chosen=pd.concat(groups)
    collect([(r["symbol"],r["period"],r) for r in chosen.to_dict("records")],"spot")
    p=pd.concat([pd.read_parquet(f) for f in (DATA/"filings"/"spot").glob("*.parquet")],ignore_index=True)
    sample=chosen.merge(p,on=["symbol","period"])
    rows=[]
    for r in sample.to_dict("records"):
        for k in FNS:
            verified=r.get(k,np.nan)
            rows.append(dict(symbol=r["symbol"],period=r["period"],announcement=r["announcement"],item=k,
                csmar=r[k+"_cs"],latest=r[k+"_em"],latest_date=r[k+"_update"],issuer_value=verified,
                source_line=r.get(k+"_line"),url=f"https://pdf.dfcfw.com/pdf/H2_{r['code']}_1.pdf",status=r["status"]))
    pd.DataFrame(rows).to_csv(OUT/"pdf_spot_checks.csv",index=False)

if __name__=="__main__":
    run()

