#!/usr/bin/env python3
"""Real Waxal clips: WER/CER per language for any set of Omni models (v1/v2, 300M/1B/3B, bf16/int8/int4)."""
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
    ap=argparse.ArgumentParser(); ap.add_argument("--clips",required=True,help="clips.json (wav names relative to it)")
    ap.add_argument("--audio-dir",default="",help="where the wavs are (default: next to clips.json)")
    ap.add_argument("--model",action="append",required=True,
                    help="TAG=weights.safetensors:tokens.txt:precision (repeatable; e.g. 1b_v2_int4=...:...:int4)")
    ap.add_argument("--out",required=True)
    a=ap.parse_args()
    import torch
    from math import gcd
    from scipy.signal import resample_poly
    from frankenstein2.omni.torch_asr import OmniTorchASR
    clips=json.loads(Path(a.clips).read_text()); models={}
    audio=Path(a.audio_dir) if a.audio_dir else Path(a.clips).parent
    for spec in a.model:
        tag,_,rest=spec.partition("="); w,t,prec=rest.split(":")
        print("LOAD",tag,flush=True); asr=OmniTorchASR(w,t,device="cuda",precision=prec,batch_size=4)
        asr(np.zeros(16000,np.float32))                                    # warm-up, not timed
        for c in clips:
            x,sr=sf.read(audio/Path(c["wav"]).name,dtype="float32")
            if sr!=16000:
                g=gcd(16000,sr); x=resample_poly(x,16000//g,sr//g).astype(np.float32)
            t0=time.perf_counter(); hyp=asr(x); dt=time.perf_counter()-t0
            r={"lang":c["lang"],"ref":c["ref"],"hyp":hyp,"wer":round(wer(c["ref"],hyp),3),
               "cer":round(cer(c["ref"],hyp),3),"s":round(dt,3),"audio_s":round(len(x)/16000,2)}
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
