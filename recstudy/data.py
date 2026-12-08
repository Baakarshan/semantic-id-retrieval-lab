"""Convert the frozen train-window catalogue and original prompts to token IDs."""
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

DATA = Path("work/data")
CUTOFF = 256
MAX_NEW_TOKENS = 6
SFT_ARMS = ("sft", "sft-nrl")


def quantizer_for(arm):
    return "nrl" if arm == "sft-nrl" else "rqvae"


def sid_file(arm):
    return Path("work/quant/full") / quantizer_for(arm) / "sid.json"


def recent_requests(rows, limit=20_000):
    ordered = sorted(enumerate(rows), key=lambda entry: (entry[1]["timestamp"], entry[0]))
    return [row for _, row in ordered[-limit:]]


def clip_target_pair(prompt, target):
    """Keep the response and EOS intact within the token budget."""
    room = CUTOFF - len(target) - 1
    if room < 1:
        raise ValueError("Target exceeds the training context")
    return prompt[-room:], target

def write(path, value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as out:
        json.dump(value,out,ensure_ascii=False,allow_nan=False)
        out.flush()
        os.fsync(out.fileno())
    os.replace(out.name,path)

def read(path):return json.loads(Path(path).read_text())

def rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]

def fingerprint(arm):
    h=hashlib.sha256()
    for file in (sid_file(arm),DATA/"items.jsonl",DATA/"train.jsonl",DATA/"valid.jsonl",DATA/"test.jsonl"):
        with file.open("rb") as f:
            for block in iter(lambda:f.read(1<<20),b""):h.update(block)
    return h.hexdigest()

def stage(label,done,total,**extra):
    if int(os.environ.get("RANK",0))==0:
        write("work/train-progress.json",dict(stage=label,done=int(done),total=int(total),updated=time.time(),**extra))

class Corpus:
    def __init__(self,tok,arm):
        self.tok=tok
        self.sid=read(sid_file(arm))
        self.paths=[tok.convert_tokens_to_ids(path) for path in self.sid]
        for names,ids in zip(self.sid,self.paths):
            if not ids or tok.encode("".join(names),add_special_tokens=False)!=ids:
                raise ValueError("SID token identity changed")
        if len(set(tuple(p) for p in self.paths))!=len(self.paths):
            raise ValueError("Collision ordinal required for full catalogue scoring")
        self.items=sorted(rows(DATA/"items.jsonl"),key=lambda item:item["item"])
        if [r["item"] for r in self.items]!=list(range(len(self.sid))):raise ValueError("Catalogue is not contiguous")
        self.queries={s:rows(DATA/f"{s}.jsonl") for s in ("train","valid","test")}
        self.seen=sorted({item for row in self.queries["train"] for item in [row["item"],*row["history"]]})
        self.names=["".join(s) for s in self.sid]

    def encode(self,x):return self.tok.encode(x,add_special_tokens=False)
    def instruction(self,text,question):
        return self.encode("Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.\n\n### Instruction:\n"+question+"\n\n### Input:\n"+text+"\n\n### Response:\n")[-(CUTOFF - MAX_NEW_TOKENS):]

    def prompt(self,row):
        history=", ".join(self.names[i] for i in row["history"][-10:])
        return self.instruction("The user has interacted with items "+history+" in chronological order.","Predict the semantic ID of the next item.")

    def sft_examples(self):
        requests=self.queries["train"]
        prompts=[self.prompt(r) for r in requests]
        examples=[(p,self.paths[r["item"]]) for p,r in zip(prompts,requests)]
        for i in self.seen:
            title=str(self.items[i].get("title") or self.names[i])
            description=str(self.items[i].get("description") or "")[:1200]
            examples.append((self.instruction(title+" "+description,"Identify the product by its semantic ID."),self.paths[i]))
            examples.append((self.instruction(self.names[i],"Give the product title."),self.encode(title)[:64]))
        for row in requests:
            rec="; ".join(self.names[i] for i in row["history"][-10:])
            target=str(self.items[row["item"]].get("title") or self.names[row["item"]])
            examples.append((self.instruction(rec,"Predict the title of the next product given the chronological history."),self.encode(target)[:64]))
        return [clip_target_pair(p,t) for p,t in examples]
