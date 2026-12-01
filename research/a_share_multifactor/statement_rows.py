"""从发行人的合并年报表中读取本年金额，要求表名、列顺序和货币单位均明确。"""
import re

HEADINGS={"合并资产负债表":"balance","合并利润表":"income","合并现金流量表":"cash"}
SCALE={"元":1,"千元":1_000,"万元":10_000,"百万元":1_000_000,"亿元":100_000_000}
NUMBER=re.compile(r"[\(（]?[−－\-]?[\d,，]+(?:\.\d+)?[\)）]?")
ROW={
    "assets":r"^资产总计$",
    "cash":r"^经营活动产生的现金流量净额",
    "profit":r"^(?:[四五六七八][、.．])?净(?:利润|亏损)(?:$|[（(：:])",
    "parent":r"^(?:(?:\d+|[一二])[.、．])?归属于?母公司(?:股东|所有者).*?净(?:利润|亏损)",
}

def original_amounts(text,year):
    lines=text.splitlines()
    out={}
    for idx,line in enumerate(lines):
        title=re.sub(r"\s","",line)
        title=re.sub(r"^(?:\d+[、.．]|[（(][一二三四五六七八0-9]+[）)]|[一二三四五六七八]+、)","",title)
        if title not in HEADINGS:continue
        section=HEADINGS[title]
        header=re.sub(r"\s","", "\n".join(lines[idx:idx+22]))
        explicit=re.findall(r"(?:单位[:：]|金额单位(?:为|[:：]))(?:人民币|人民币单位)?(百万元|亿元|万元|千元|元)",header)
        if len(set(explicit))!=1:continue
        ordered=(re.search(str(year)+r"年.{0,60}"+str(year-1)+r"年",header) is not None or
                 re.search(r"本期(?:发生额|金额).{0,28}上期(?:发生额|金额)",header) is not None or
                 re.search(r"期末余额.{0,28}(?:期初余额|上年年末余额)",header) is not None)
        if not ordered:continue
        fields={"balance":["assets"],"income":["profit","parent"],"cash":["cash"]}[section]
        for j in range(idx+1,min(len(lines),idx+240)):
            line=lines[j]
            norm=re.sub(r"\s","",line)
            if re.fullmatch(r"(?:\d+[、.．])?(?:母公司|合并)(?:利润表|资产负债表|现金流量表|所有者权益变动表)",norm):break
            parts=re.split(r"\s{2,}|\t+",line.strip())
            label=parts[0].replace(" ","")
            for field in fields:
                if field in out or not re.search(ROW[field],label):continue
                cells=parts[1:]
                if j+1<len(lines) and not any(NUMBER.fullmatch(c.strip()) for c in cells):
                    cells=re.split(r"\s{2,}|\t+",lines[j+1].strip())
                amounts=[c.strip() for c in cells if NUMBER.fullmatch(c.strip()) or c.strip() in ("-","—","–")]
                if len(amounts)==3 and re.fullmatch(r"\d{1,3}",amounts[0]):amounts=amounts[1:]
                if len(amounts)!=2 or not NUMBER.fullmatch(amounts[0]):continue
                raw=amounts[0].replace(",","").replace("，","").translate(str.maketrans("−－（）","--()"))
                amount=float(raw.strip("()"))*(-1 if raw.startswith("(") else 1)*SCALE[explicit[0]]
                out[field]=(amount,title+" / "+explicit[0]+" / "+line.strip()+" "+(" ".join(cells) if len(parts)==1 else ""))
    return out


def rounding_agrees(value, printed_line, direct):
    """Two prints agree if the precise figure rounds to the quoted cell."""
    import math
    for text in re.split(r"\s+",printed_line.strip()):
        if not NUMBER.fullmatch(text):continue
        raw=text.replace(",","").replace("，","").translate(str.maketrans("−－（）","--()"))
        v=float(raw.strip("()"))*(-1 if raw.startswith("(") else 1)
        if v==0:continue
        digits=len(raw.split(".")[1].rstrip(")")) if "." in raw else 0
        for scale in SCALE.values():
            if math.isclose(v*scale,value,rel_tol=1e-12,abs_tol=.005):
                return abs(direct-value)<=.501*scale*10**(-digits)+.005
    return False


def verified_rounding(data):
    """Recheck differing prints against the same archived PDF and its source hash."""
    import hashlib
    import subprocess
    import pandas as pd
    import requests
    out=data/"annual_direct_checks.parquet"
    cache=pd.read_parquet(out).to_dict("records") if out.exists() else []
    seen={(r["id"],r["item"]) for r in cache}
    for p in sorted((data/"cninfo_fy2024").glob("*.parquet")):
        rows=pd.read_parquet(p)
        if "direct_conflicts" not in rows:continue
        for r in rows[rows.direct_conflicts.fillna("").ne("")].to_dict("records"):
            keys=[k for k in r["direct_conflicts"].split(",") if (r["id"],k) not in seen]
            if not keys:continue
            try:
                result=requests.get(r["url"],timeout=35);result.raise_for_status()
                if hashlib.sha256(result.content).hexdigest()!=r["sha256"]:continue
                text=subprocess.run(["pdftotext","-layout","-enc","UTF-8","-","-"],
                                    input=result.content,capture_output=True,check=True,timeout=65).stdout.decode("utf8","replace")
            except (requests.RequestException,subprocess.SubprocessError):continue
            direct=original_amounts(text,2024)
            for k in keys:
                if k not in direct:continue
                amount,line=direct[k]
                accepted=rounding_agrees(r[k],r[k+"_line"],amount)
                cache.append(dict(id=r["id"],symbol=r["symbol"],item=k,reported=r[k],direct=amount,
                                  published=r["announcement"],url=r["url"],source_line=line,rounding_match=accepted))
                seen.add((r["id"],k))
    frame=pd.DataFrame(cache,columns=["id","symbol","item","reported","direct","published","url","source_line","rounding_match"])
    frame.to_parquet(out,index=False)
    return {(r.id,r.item):r.direct for r in frame.itertuples() if r.rounding_match}
