"""读取固定 ZIP 的行情成员，检查 ZIP 校验码与行情口径。"""
import struct
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from download import DATA

PREFIX_SIZE=369125561
FIELDS=("total_mv","up_limit","down_limit","open","close")

def build():
    prefix=DATA/"market.zip.prefix"
    if prefix.stat().st_size != PREFIX_SIZE:
        raise ValueError("market prefix length")
    data={f:{} for f in FIELDS}
    with prefix.open("rb") as stream:
        while stream.tell()<PREFIX_SIZE:
            h=struct.unpack("<IHHHHHIIIHH",stream.read(30))
            if h[0]!=0x04034b50 or h[3]!=8:
                raise ValueError("unsupported ZIP member")
            name=stream.read(h[-2]).decode()
            stream.read(h[-1])
            parts=name.split("/")
            field=parts[-1].split(".")[0]
            price=len(parts)==4 and parts[1]=="features" and field in FIELDS and parts[2].endswith((".SH",".SZ"))
            if not price and name!="cn_data/calendars/day.txt":
                stream.seek(h[7],1)
                continue
            blob=zlib.decompress(stream.read(h[7]),-15)
            if len(blob)!=h[8] or zlib.crc32(blob)!=h[6]: raise ValueError(name)
            if not price:
                days=pd.to_datetime(blob.decode().splitlines())
                continue
            instrument=parts[2].split(".")[0]
            if not instrument.startswith(("600","601","603","605","000","001","002","003")):continue
            values=np.frombuffer(blob,dtype="<f4")
            start=int(values[0])
            data[field][instrument]=pd.Series(values[1:],index=days[start:start+len(values)-1])
    out=DATA/"market"
    out.mkdir(exist_ok=True)
    for field,stocks in data.items():
        table=pd.DataFrame(stocks,index=days).sort_index(axis=1)
        table.to_parquet(out/(field+".parquet"))
        print(field,table.shape,int(table.count().sum()),flush=True)

if __name__=="__main__":
    build()

