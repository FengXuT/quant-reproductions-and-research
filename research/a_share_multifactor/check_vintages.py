"""实际证券更正回放：供应商替换行并增加更正日期后，比较截止日前的完整记录。"""
from tempfile import TemporaryDirectory
from pathlib import Path
import pandas as pd
from fundamentals import DATA,build_events,ttm_states

def check():
    src=pd.read_parquet(DATA/"source_rows.parquet")
    names=sorted(src.loc[src.period.eq("2026-06-30") & src.parent_update.le("2026-08-31"),"symbol"].drop_duplicates())[:300]
    frame=src[src.symbol.isin(names)].copy()
    mask=frame.period.eq("2025-12-31") & frame.parent_em.notna() & frame.parent_update.lt("2026-09-01")
    assert mask.any()
    with TemporaryDirectory() as directory:
        dst=Path(directory)
        def replay(inputs):
            ledger=build_events(inputs,dst)
            ttm_states(ledger,dst)
            states=pd.read_parquet(dst/"financial_states.parquet")
            return ledger,states
        old,states=replay(frame)
        again,repeated=replay(frame)
        pd.testing.assert_frame_equal(old,again)
        pd.testing.assert_frame_equal(states,repeated)
        invalid=frame.copy()
        invalid.loc[mask,"parent_em"]+=12345
        try:
            replay(invalid)
        except ValueError as exc:
            if "同日版本金额冲突" not in str(exc):raise
        else:
            raise AssertionError("同日不同金额未被检出")
        pd.testing.assert_frame_equal(old,pd.read_parquet(dst/"events.parquet"))
        modified=frame.copy()
        modified.loc[mask,"parent_flags"]="2026-09-01"
        modified.loc[mask,"parent_update"]="2026-09-01"
        modified.loc[mask,"parent_em"]*=.9
        new,changed=replay(modified)
        cutoff=pd.Timestamp("2026-09-02")
        for a,b in [(old,new),(states,changed)]:
            pd.testing.assert_frame_equal(a[a.effective<cutoff].reset_index(drop=True),b[b.effective<cutoff].reset_index(drop=True))
        later=new[new.effective.eq(cutoff)&new.period.eq("2025-12-31")&new.item.eq("parent")]
        assert set(modified.loc[mask,"symbol"])<=set(later.symbol)
        cap=pd.read_parquet(DATA/"market"/"total_mv.parquet").loc["2026-08-31"]*10000
        def scores(table):
            g=table[table.effective.le("2026-08-31")].groupby("symbol").tail(1).set_index("symbol")
            return pd.DataFrame({"value":g.parent_ttm/cap.reindex(g.index),"quality":(g.cash_ttm-g.profit_ttm)/g.avg_assets.where(g.avg_assets>0)}).dropna().sort_index()
        left,right=scores(states),scores(changed)
        assert len(left)>=40
        pd.testing.assert_frame_equal(left,right)
        print("更正前逐股价值、质量及有效名单一致：",len(left))
        assert (states.parent_ttm.notna()&states.cash_ttm.notna()).any()
    print("更正前的全部财务事件及逐股 TTM 状态逐行一致，更正从下一交易日生效。")

if __name__=="__main__":check()
