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
        write(os.getenv("SID_PROGRESS","work/train-progress.json"),dict(stage=label,done=int(done),total=int(total),updated=time.time(),**extra))

class Corpus:
    def __init__(self,tok,arm):
        self.tok=tok
        self.arm=arm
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
    @staticmethod
    def instruction_text(text,question):
        return ("Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.\n\n### Instruction:\n"+question+"\n\n### Input:\n"+text+"\n\n### Response:\n")

    def instruction(self,text,question):
        return self.encode(self.instruction_text(text,question))[-(CUTOFF-MAX_NEW_TOKENS):]

    def prompt(self,row):
        history=", ".join(self.names[i] for i in row["history"][-10:])
        return self.instruction("The user has interacted with items "+history+" in chronological order.","Predict the semantic ID of the next item.")

    def sft_examples(self):
        from .token_cache import materialize
        dataset_key=fingerprint(self.arm)
        # The fast tokenizer serializes normalization, vocabulary, and added SID tokens.
        tokenizer_key=hashlib.sha256(self.tok.backend_tokenizer.to_str().encode()).hexdigest()
        implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        key=hashlib.sha256((dataset_key+tokenizer_key+implementation).encode()).hexdigest()
        requests=self.queries["train"]
        text_begin=len(requests)
        fusion_begin=text_begin+2*len(self.seen)
        def examples(start,end):
            prompts=[]
            targets=[]
            titles=[]
            title_positions=[]
            for index in range(start,end):
                if index<text_begin:
                    row=requests[index]
                    hist=", ".join(self.names[i] for i in row["history"][-10:])
                    prompt=self.instruction_text("The user has interacted with items "+hist+" in chronological order.","Predict the semantic ID of the next item.")
                    target=self.paths[row["item"]]
                elif index<fusion_begin:
                    offset=index-text_begin
                    item=self.seen[offset//2]
                    title=str(self.items[item].get("title") or self.names[item])
                    if offset%2:
                        prompt=self.instruction_text(self.names[item],"Give the product title.")
                        target=title
                    else:
                        description=str(self.items[item].get("description") or "")[:1200]
                        prompt=self.instruction_text(title+" "+description,"Identify the product by its semantic ID.")
                        target=self.paths[item]
                else:
                    row=requests[index-fusion_begin]
                    hist="; ".join(self.names[i] for i in row["history"][-10:])
                    prompt=self.instruction_text(hist,"Predict the title of the next product given the chronological history.")
                    target=str(self.items[row["item"]].get("title") or self.names[row["item"]])
                if isinstance(target,str):
                    titles.append(target)
                    title_positions.append(index-start)
                targets.append(target)
                prompts.append(prompt)
            encoded=self.tok(prompts,add_special_tokens=False)["input_ids"]
            if titles:
                encoded_titles=self.tok(titles,add_special_tokens=False)["input_ids"]
                for i,tokens in zip(title_positions,encoded_titles):
                    targets[i]=tokens[:64]
            return [clip_target_pair(p[-(CUTOFF-MAX_NEW_TOKENS):],t) for p,t in zip(encoded,targets)]
        return materialize(Path("work/token-cache")/key,examples,fusion_begin+len(requests))
