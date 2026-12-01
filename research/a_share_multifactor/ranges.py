"""断点续传固定版本文件。连接中断时，已校验区间头并落盘的字节保留。"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import requests

def complete(path: Path, url: str, size: int, remote_size=None):
    if path.exists() and path.stat().st_size==size:
        return
    part=path.with_suffix(path.suffix+".part")
    directory=path.parent/(path.name+".ranges")
    directory.mkdir(exist_ok=True)
    start=part.stat().st_size if part.exists() else 0
    chunk=256*1024
    def fetch(offset):
        last=min(size,offset+chunk)-1
        block=directory/str(offset)
        for attempt in range(12):
            have=block.stat().st_size if block.exists() else 0
            begin=offset+have
            if begin==last+1: return block
            if begin>last: raise ValueError(f"invalid cached block {block}")
            try:
                with requests.get(url,params={"part":begin},headers={"Range":f"bytes={begin}-{last}"},
                                  stream=True,timeout=(15,30)) as result:
                    result.raise_for_status()
                    if result.headers.get("Content-Range")!=f"bytes {begin}-{last}/{remote_size or size}":
                        raise ValueError("unexpected range")
                    with block.open("ab") as out:
                        for buf in result.iter_content(8192): out.write(buf)
                if block.stat().st_size==last-offset+1: return block
            except (requests.RequestException,ValueError):
                if attempt==11: raise
                time.sleep(min(12,attempt+1))
        raise OSError(f"incomplete block {block.name}")
    with part.open("ab") as out,ThreadPoolExecutor(16) as pool:
        for block in pool.map(fetch,range(start,size,chunk)):
            out.write(block.read_bytes())
            out.flush()
            block.unlink()
    if part.stat().st_size!=size: raise ValueError("incomplete source file")
    part.replace(path)
    if not any(directory.iterdir()):directory.rmdir()

