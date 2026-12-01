"""核对公告时序、不同财务版本、TTM 算式和历史证券覆盖。"""
import json
from pathlib import Path
import hashlib
import re
import shutil
import subprocess
import numpy as np
import pandas as pd
import duckdb

from fundamentals import DATA, DB, OUT, ROOT, disclosure_calendar

def run():
    events=pd.read_parquet(DATA/"events.parquet")
    states=pd.read_parquet(DATA/"financial_states.parquet")
    events.loc[events.source.eq("conflicting_vendors"),["symbol","period","item","announcement","effective"]].to_csv(OUT/"unresolved_vendor_conflicts.csv",index=False)
    with duckdb.connect(str(DB),read_only=True) as db:
        calendar=disclosure_calendar(db)
        master=db.sql("""select symbol,list_date,delist_date from security_master where
            regexp_matches(symbol,'^(60[0135]|00[0123])') and list_date<='2026-09-24'
            and (delist_date is null or delist_date>='2012-01-01')""").df().set_index("symbol")
        sample=db.sql("""select symbol,close,preclose,open from bars join security_master using(security_id)
            where trade_date='2023-04-03' and symbol in ('600519','000002')""").df().set_index("symbol")
    derived=calendar[calendar.searchsorted(pd.to_datetime(events.announcement),side="right")]
    assert np.array_equal(derived.values,events.effective.values)
    samples=pd.read_csv(ROOT/"issuer_versions.csv",dtype={"symbol":str})
    pdf_names={"9179778":"longda_2022","1216273928":"vanke_2022","1219444708":"vanke_restated",
               "1204793690":"kangmei_2017","1206168292":"kangmei_2018"}
    docs=[]
    for url,g in samples.groupby("document"):
        paper=DATA/"evidence"/(pdf_names[Path(url).stem]+".pdf")
        if shutil.which("pdftotext"):
            txt=subprocess.run(["pdftotext","-layout","-enc","UTF-8",str(paper),"-"],
                               check=True,capture_output=True).stdout.decode("utf-8")
            compact=re.sub(r"[\s,，]","",txt)
            assert all(f"{abs(n):.2f}" in compact for n in g.amount),url
            check="PDF amount present"
        else:
            check="PDF archived"
        docs.append(dict(source=url,file=paper.name,sha256=hashlib.sha256(paper.read_bytes()).hexdigest(),
                         amounts=len(g),check=check))
    pd.DataFrame(docs).to_csv(OUT/"issuer_documents.csv",index=False)
    merged=samples.merge(events,on=["symbol","period","item","announcement"],validate="one_to_one")
    assert len(merged)==len(samples) and np.allclose(merged.amount_x,merged.amount_y,rtol=0,atol=.005)
    merged[["symbol","period","announcement","effective","item","amount_x","document"]].rename(
        columns={"amount_x":"amount"}).to_csv(OUT/"issuer_examples.csv",index=False)
    external=events[(events.symbol=="002726")&(events.period=="2022-12-31")&(events.item=="parent")].sort_values(["effective","announcement","priority"])
    revised=external[external.effective.le("2026-02-02")].iloc[-1]
    assert abs(revised.amount-52665888.10)<.01
    earlier=external[external.effective.lt("2026-02-02")]
    assert not earlier.amount.eq(52665888.10).any()
    external.to_csv(OUT/"linked_replacement_example.csv",index=False)
    cap=pd.read_parquet(DATA/"market"/"total_mv.parquet")
    for k in ["open","close"]:
        quotes=pd.read_parquet(DATA/"market"/(k+".parquet"),columns=list(sample.index))
        assert np.allclose(quotes.loc["2023-04-03",sample.index],sample[k],atol=.005)
    sample["market_cap_yuan"]=cap.loc["2023-04-03",sample.index].astype(float)*10000
    sample["implied_total_shares"]=sample.market_cap_yuan/sample.close
    assert abs(sample.loc["600519","implied_total_shares"]/1256197800-1)<1e-6
    sample.to_csv(OUT/"market_cap_examples_20230403.csv")

    # Independently reconstruct a sample from the last visible row for every fiscal period.
    records=[];tested=0
    examples=states[states.parent_ttm.notna() & states.profit_ttm.notna() & states.cash_ttm.notna()
                    & states.avg_assets.gt(0)].sample(160,random_state=20261119)
    m=examples[examples.quarter.mod(4).ne(3)].head(1)
    audit_day=m.effective.iloc[0]
    example_rows=pd.concat([m,examples])
    by_symbol={s:g for s,g in events[events.symbol.isin(example_rows.symbol)].groupby("symbol")}
    for row in example_rows.itertuples():
        g=by_symbol[row.symbol]
        g=g[g.effective.le(row.effective)].sort_values(["announcement","priority"])
        cur=g.loc[g.item.eq("released"),"period"].max()
        q=pd.Period(cur,freq="Q")
        back=str((q-4).end_time.date()); annual=f"{q.year-1}-12-31"
        values=g.drop_duplicates(["period","item"],keep="last").set_index(["period","item"])
        def number(p,k):
            return values.at[(p,k),"amount"]
        for k in ["parent","profit","cash"]:
            val=number(cur,k)
            if q.quarter!=4: val+=number(annual,k)-number(back,k)
            assert np.isclose(val,getattr(row,k+"_ttm"),rtol=1e-11,atol=.005),(row.symbol,cur,k)
        assert np.isclose((number(cur,"assets")+number(back,"assets"))/2,row.avg_assets)
        tested+=1
        if row.Index==m.index[0]:
            for p in sorted({cur,annual,back}):
                for k in ["parent","profit","cash","assets"]:
                    if (p,k) not in values.index: continue
                    v=values.loc[(p,k)]
                    records.append(dict(symbol=row.symbol,score_date=audit_day.date(),report=p,item=k,
                                  announcement=v.announcement,effective=v.effective.date(),source=v.source,amount=v.amount))
            for k in ["parent_ttm","profit_ttm","cash_ttm","avg_assets"]:
                records.append(dict(symbol=row.symbol,score_date=audit_day.date(),report=cur,item=k,amount=getattr(row,k)))
    pd.DataFrame(records).to_csv(OUT/"ttm_example.csv",index=False)
    f=pd.read_parquet(DATA/"source_rows.parquet")
    for item in ["parent","profit","cash","assets"]:
        f[item+"_different"]=(f[item+"_cs"]-f[item+"_em"]).abs()>.01
    flags=[k+"_different" for k in ["parent","profit","cash","assets"]]
    byyear=f.assign(year=f.period.str[:4]).groupby("year")
    table=byyear[flags].sum()
    table["stock_reports"]=byyear.size()
    table.to_csv(OUT/"vintage_differences.csv")
    journal=pd.read_parquet(DATA/"dated_observations.parquet")
    added=journal[journal.source.str.startswith("Tushare_") & journal.amount.notna()]
    initial=samples.sort_values("announcement").drop_duplicates(["symbol","period","item"])
    comparisons=initial.merge(added,on=["symbol","period","item","announcement"],suffixes=("_issuer","_vendor"))
    expected=initial[initial.item.isin(["profit","cash","assets"])]
    assert len(comparisons)==len(expected) and not comparisons.duplicated(["symbol","period","item"]).any()
    np.testing.assert_allclose(comparisons.amount_vendor,comparisons.amount_issuer,rtol=0,atol=.02)
    comparisons.to_csv(OUT/"backfill_issuer_checks.csv",index=False)
    supplemental=journal[journal.source.isin(["SSE_XBRL","issuer_income_row","Sina_dated_income"]) & journal.amount.notna()]
    supplemental=pd.concat([added,supplemental],ignore_index=True)
    anchors=f[f.parent_update.eq(f.announcement)&f.parent_notice.eq(f.announcement)&f.parent_em.notna()]
    x=journal[journal.source.eq("SSE_XBRL")].merge(anchors,on=["symbol","period","announcement"])
    x["difference_yuan"]=x.amount-x.parent_em
    x[["symbol","period","announcement","amount","parent_em","difference_yuan"]].to_csv(OUT/"exchange_disclosure_checks.csv",index=False)
    assert len(x)>1000 and x.difference_yuan.abs().max()<=50.01
    paper_rows=pd.read_parquet(DATA/"issuer_income_verified.parquet")
    compared=paper_rows.merge(anchors,on=["symbol","period","announcement"])
    compared["difference_yuan"]=compared.amount-compared.parent_em
    compared[["symbol","period","announcement","amount","parent_em","difference_yuan","document","line"]].to_csv(
        OUT/"issuer_income_row_checks.csv",index=False)
    gaps=[]
    for k in ["parent","profit","cash","assets"]:
        by_source=supplemental.loc[supplemental.item.eq(k),["symbol","period","announcement"]].drop_duplicates()
        r=f.merge(by_source.assign(new_at_release=True),how="left",on=["symbol","period","announcement"])
        r["available_in_old_statement"]=r[k+"_em"].notna() & r[k+"_notice"].fillna("9999").le(r.announcement) & r[k+"_update"].fillna("9999").le(r.announcement)
        r["new_at_release"]=r.new_at_release.eq(True)
        selected=events.loc[events.item.eq(k) & events.amount.notna(),["symbol","period","announcement"]]
        r=r.merge(selected.assign(usable=True),how="left",on=["symbol","period","announcement"],validate="one_to_one")
        r["usable"]=r.usable.eq(True)
        r["newly_recovered"]=r.new_at_release & r.usable & ~r.available_in_old_statement
        stats=r.groupby(r.period.str[:4]).agg(reports=("symbol","size"),old_at_release=("available_in_old_statement","sum"),
                                              supplemental_at_release=("new_at_release","sum"),usable_at_release=("usable","sum"),newly_recovered=("newly_recovered","sum"))
        gaps.append(stats.assign(item=k))
    pd.concat(gaps).to_csv(OUT/"historical_filing_gaps.csv")
    with_cap=master.index.isin(cap.columns)
    expired=master.delist_date.notna()
    audit=f.merge(master.reset_index(),on="symbol")
    audit=audit[~audit.symbol.isin(["000022","000043"]) & audit.announcement.between("2011-01-01","2026-09-24")]
    announced=pd.to_datetime(audit.announcement)
    audit=audit[announced.ge(audit.list_date) & (audit.delist_date.isna()|announced.le(audit.delist_date))]
    timing=[]
    for k in ["parent","profit","cash","assets"]:
        obs=events[(events.item==k)&events.amount.notna()&events.announcement.le("2026-09-24")]
        earliest=obs.groupby(["symbol","period"]).announcement.min().rename("first_value")
        tmp=audit[["symbol","period","announcement",k+"_flags"]].join(earliest,on=["symbol","period"])
        correction=tmp[k+"_flags"].fillna("").map(lambda text:max(re.findall(r"\d{4}-\d{2}-\d{2}",str(text)),default=""))
        tmp["later_correction"]=correction.gt(tmp.announcement)
        for year,a in [("汇总",tmp),*tmp.groupby(tmp.announcement.str[:4])]:
            ontime=a.first_value.notna() & a.first_value.fillna("9999").le(a.announcement)
            timing.append(dict(year=year,item=k,reports=len(a),first_day=int(ontime.sum()),
                         delayed=int((a.first_value.notna()&~ontime).sum()),unavailable=int(a.first_value.isna().sum()),
                         first_day_ratio=ontime.mean(),with_later_correction=int(a.later_correction.sum()),
                         uncertain_original=int((a.later_correction & ~ontime).sum())))
    pd.DataFrame(timing).to_csv(OUT/"publication_coverage.csv",index=False)
    base24=audit[audit.period.eq("2024-12-31")].copy()
    for k in ["parent","profit","cash","assets"]:
        first=events[(events.period=="2024-12-31") & events.item.eq(k) & events.amount.notna()].groupby("symbol").announcement.min()
        base24[k+"_available"]=base24.symbol.map(first).fillna("9999").le(base24.announcement)
    fields=["parent","profit","cash"]
    base24["csmar_has_all_flows"]=base24[[k+"_cs" for k in fields]].notna().all(axis=1)
    base24["all_flows_on_notice"]=base24[[k+"_available" for k in fields]].all(axis=1)
    base24[["symbol","period","announcement","csmar_has_all_flows","all_flows_on_notice","assets_available"]].to_csv(OUT/"fy2024_ttm_inputs.csv",index=False)
    annual=audit[audit.period.eq("2025-12-31")].copy()
    q1=audit[audit.period.eq("2026-03-31")].set_index("symbol").announcement.reindex(annual.symbol)
    first_pos=calendar.searchsorted(pd.to_datetime(annual.announcement),side="right")
    next_pos=calendar.searchsorted(pd.to_datetime(q1),side="right")
    annual=annual.loc[next_pos>first_pos]
    asset_dates=events[(events.period=="2025-12-31") & events.item.eq("assets") & events.amount.notna()].groupby("symbol").announcement.min()
    annual=annual.assign(first_verified_asset=annual.symbol.map(asset_dates))
    annual["at_annual_notice"]=annual.first_verified_asset.fillna("9999").le(annual.announcement)
    annual[["symbol","period","announcement","first_verified_asset","at_annual_notice"]].to_csv(OUT/"fy2025_asset_coverage.csv",index=False)
    papers=[]
    for folder in [*(DATA/"filings").iterdir(),DATA/"cninfo_originals",DATA/"cninfo_fy2024"]:
        files=list(folder.glob("*.parquet"))
        if not files:continue
        docs=pd.concat([pd.read_parquet(path) for path in files],ignore_index=True)
        papers.append(dict(collection=folder.name,documents=len(docs),read=int(docs.status.eq("read").sum()),
                           **{k:int(docs[k].notna().sum()) if k in docs else 0 for k in ["parent","profit","cash","assets"]}))
    pd.DataFrame(papers).to_csv(OUT/"issuer_file_coverage.csv",index=False)
    # A partially blocked sell must retain the intended holding when it reopens.
    from portfolio import Portfolio
    book=Portfolio(40,0)
    book.position[0,0]=.012
    book.cash[0]-=.012
    score=np.arange(40,0,-1,dtype=float)
    ones=np.ones(40);no=np.zeros(40,dtype=bool);yes=~no
    day=pd.Timestamp("2023-04-03")
    book.step(day,score,ones,ones,no,no,no,0)
    assert np.isclose(book.position[0,0],.012) and np.isclose(book.pending[0,0],.012-.05/8)
    overnight=ones.copy();overnight[0]=1.02
    book.step(day+pd.Timedelta(days=1),score,overnight,ones,no,yes,no,0)
    assert np.isclose(book.position[0,0],.05/8*1.02) and book.pending[0,0]==0
    verification=dict(blocked_partial_sale_checked=True,ttm_states_checked=tested,financial_events=len(events),financial_symbols=events.symbol.nunique(),
        first_report=events.period.min(),last_report=events.period.max(),daily_cap_stock_days=int(cap.count().sum()),
        market_symbols=len(master),market_symbols_with_cap=int(with_cap.sum()),expired_symbols=int(expired.sum()),
        expired_with_cap=int((expired&with_cap).sum()),all_dates_next_session=True,
        issuer_checks=len(merged),initial_vs_latest_different_reports=int(f[flags].any(axis=1).sum()))
    (OUT/"data_checks.json").write_text(json.dumps(verification,ensure_ascii=False,indent=2),encoding="utf-8")
    print(verification,flush=True)

if __name__=="__main__":
    run()

