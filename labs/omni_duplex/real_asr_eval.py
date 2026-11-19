#!/usr/bin/env python3
"""Real Waxal clips: 300M/1B int4 WER/CER, per language."""
from __future__ import annotations
import argparse, json, string, time
from pathlib import Path
import numpy as np, soundfile as sf


def norm(s): return " ".join(s.lower().translate(str.maketrans("", "", string.punctuation)).split())
def lev(a,b):
    d=list(range(len(b)+1))
    for i,ca in enumerate(a,1):
        nd=[i]
        for j,cb in enumerate(b,1): nd.append(min(d[j]+1,nd[j-1]+1,d[j-1]+(ca!=cb)))
        d=nd
    return d[-1]
def wer(r,h): return lev(norm(r).split(),norm(h).split())/max(1,len(norm(r).split()))
def cer(r,h): return lev(norm(r).replace(" ",""),norm(h).replace(" ",""))/max(1,len(norm(r).replace(" ","")))


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--clips",required=True); ap.add_argument("--out",required=True)
    ap.add_argument("--omni300",required=True); ap.add_argument("--omni1b",required=True)
    ap.add_argument("--tokens300",required=True); ap.add_argument("--tokens1b",required=True)
    a=ap.parse_args()
    import torch
    from frankenstein2.omni.torch_asr import OmniTorchASR
    clips=json.loads(Path(a.clips).read_text()); models={}
    for tag,w,t in [("300m_int4",a.omni300,a.tokens300),("1b_int4",a.omni1b,a.tokens1b)]:
        print("LOAD",tag,flush=True); asr=OmniTorchASR(w,t,device="cuda",precision="int4",batch_size=4)
        for c in clips:
            x,sr=sf.read(c["wav"],dtype="float32")
            if sr!=16000:
                import torchaudio.functional as AF
                x=AF.resample(torch.from_numpy(x)[None],sr,16000)[0].numpy()
            t0=time.perf_counter(); hyp=asr(x); dt=time.perf_counter()-t0
            r={"lang":c["lang"],"ref":c["ref"],"hyp":hyp,"wer":round(wer(c["ref"],hyp),3),
               "cer":round(cer(c["ref"],hyp),3),"s":round(dt,3)}
            models.setdefault(tag,[]).append(r); print(tag,c["lang"],r,flush=True)
        asr.close(); del asr; torch.cuda.empty_cache()
    summary={}
    for tag,rows in models.items():
        summary[tag]={}
        for lang in ("sw","sn","lg"):
            rr=[r for r in rows if r["lang"]==lang]
            summary[tag][lang]={"n":len(rr),"wer":round(float(np.mean([r["wer"] for r in rr])),3),
                                "cer":round(float(np.mean([r["cer"] for r in rr])),3),
                                "s":round(float(np.mean([r["s"] for r in rr])),3)}
    out={"clips":clips,"rows":models,"summary":summary}; Path(a.out).write_text(json.dumps(out,ensure_ascii=False,indent=1)); print(json.dumps(summary,indent=1))


if __name__=="__main__": main()
