"""Download pinned official shards into a private workspace. Restart verified ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import urllib.request

LOCK=Path("configs/hub-lock.json")
ROOT=Path("work/assets")
CHUNK=8*1024**2

def checksum(path, oid):
    alg=hashlib.sha256() if len(oid)==64 else hashlib.sha1()
    if len(oid)==40:
        alg.update(f"blob {path.stat().st_size}\0".encode())
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):
            alg.update(block)
    return alg.hexdigest()

def get(entry):
    key=entry['path']
    dest=ROOT/entry['group']/Path(key).name
    dest.parent.mkdir(parents=True,exist_ok=True)
    rev=entry['revision']; size=entry['size']; oid=entry['digest']
    receipt=dest.with_suffix(dest.suffix+'.verified')
    with dest.with_suffix(dest.suffix+'.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if dest.exists() and dest.stat().st_size==size:
            if receipt.exists() and receipt.read_text()==oid: return
            if checksum(dest,oid)==oid:
                receipt.write_text(oid)
                return
        # Match content-addressed Hub cache directly; symlinks stay server-local.
        cached=Path.home()/'.cache/huggingface/hub'/((entry['kind']+'--'+entry['repo'].replace('/','--'))+'/blobs')/oid
        if cached.is_file() and cached.stat().st_size==size and checksum(cached,oid)==oid:
            dest.unlink(missing_ok=True)
            dest.symlink_to(cached)
            receipt.write_text(oid)
            return
        tmp=dest.with_suffix(dest.suffix+'.partial')
        parts=dest.with_suffix(dest.suffix+'.parts')
        parts.mkdir(exist_ok=True)
        if not tmp.exists():
            if shutil.disk_usage(dest.parent).free<size+4*1024**3:
                raise OSError(f"Missing disk space for {dest.name}")
            for marker in parts.iterdir():marker.unlink()
            with tmp.open('wb') as f:f.truncate(size)
        prefix="datasets/" if entry['kind']=="datasets" else ""
        def chunk(start):
            stop=min(size,start+CHUNK)-1
            marker=parts/str(start)
            if marker.exists():return
            for attempt in range(8):
                host=("hf-mirror.com","huggingface.co")[attempt%2]
                url=f"https://{host}/{prefix}{entry['repo']}/resolve/{rev}/{key}?part={start}&try={attempt//2}"
                try:
                    req=urllib.request.Request(url,headers={'Range':f'bytes={start}-{stop}','Accept-Encoding':'identity'})
                    with urllib.request.urlopen(req,timeout=55) as resp:
                        if resp.status==206 and resp.headers.get("Content-Range")!=f"bytes {start}-{stop}/{size}":
                            raise IOError("Unexpected remote offset")
                        if resp.status!=206 and (resp.status!=200 or start!=0 or stop+1!=size):
                            raise IOError("Range request unsupported")
                        block=resp.read(stop-start+2)
                    if len(block)!=stop-start+1:raise IOError("Short response")
                    with tmp.open('r+b',buffering=0) as f:
                        f.seek(start); f.write(block); os.fsync(f.fileno())
                    marker.touch()
                    return
                except (OSError,TimeoutError) as err:
                    if attempt==7:raise RuntimeError(f"Download {key} offset {start}: {type(err).__name__}") from None
                    time.sleep(min(1+attempt,6))
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(chunk,range(0,size,CHUNK)))
        if checksum(tmp,oid)!=oid:
            shutil.rmtree(parts)
            tmp.unlink()
            raise IOError(f"Digest mismatch {key}")
        os.replace(tmp,dest)
        receipt.write_text(oid)
        shutil.rmtree(parts)
        print("verified",dest,size,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('groups',nargs='*')
    args=p.parse_args()
    entries=json.loads(LOCK.read_text())
    groups=args.groups or ['amazon','embedding','base']
    for group in groups:
        if group == 'embedding-tokenizer':
            subset = [e for e in entries if e['group'] == 'embedding' and
                      not e['path'].startswith('model')]
        else:
            subset=[e for e in entries if e['group']==group]
        if not subset:raise ValueError(group)
        for e in subset:get(e)
