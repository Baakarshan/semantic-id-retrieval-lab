"""Private memory-mapped token pairs shared by the two local DDP ranks."""
import fcntl
import os
from pathlib import Path
import tempfile

import numpy as np


class TokenPairs:
    def __init__(self, folder):
        self.index=np.load(folder/'index.npy',mmap_mode='r',allow_pickle=False)
        self.tokens=np.memmap(folder/'tokens.bin',dtype='<u4',mode='r')
        if self.index.shape[1] != 2 or self.index[-1,1] != len(self.tokens):
            raise ValueError('Truncated CPU token cache')

    def __len__(self):
        return len(self.index)

    def longest(self,width):
        ends=self.index[:,1]
        sizes=np.diff(ends,prepend=0)
        targets=ends-self.index[:,0]
        # Match Python's stable sort on descending (total length, response length).
        ids=np.lexsort((np.arange(len(self)),-targets,-sizes))[:width]
        return [self[int(i)] for i in ids]

    def __getitem__(self,i):
        if i < 0:
            i+=len(self)
        if i < 0 or i >= len(self):
            raise IndexError(i)
        start=self.index[i-1,1] if i else 0
        split,end=self.index[i]
        return self.tokens[start:split].tolist(),self.tokens[split:end].tolist()


def materialize(folder, rows, count):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'write.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (folder/'index.npy').exists():
            index=np.zeros((count,2),dtype=np.int64)
            cursor=0
            written=0
            with (folder/'tokens.building').open('wb') as dest:
                for start in range(0,count,128):
                    chunk=rows(start,min(start+128,count))
                    packed=[]
                    for prompt,target in chunk:
                        cursor+=len(prompt)
                        index[written,0]=cursor
                        cursor+=len(target)
                        index[written,1]=cursor
                        packed.extend(prompt)
                        packed.extend(target)
                        written+=1
                    np.asarray(packed,dtype='<u4').tofile(dest)
                dest.flush()
                os.fsync(dest.fileno())
            if count!=written:
                raise RuntimeError("SFT cache row count disagrees with training corpus")
            os.replace(folder/'tokens.building',folder/'tokens.bin')
            with tempfile.NamedTemporaryFile(dir=folder,delete=False) as f:
                np.save(f,index,allow_pickle=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(f.name,folder/'index.npy')
    return TokenPairs(folder)
