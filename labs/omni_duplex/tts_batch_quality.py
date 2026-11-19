#!/usr/bin/env python3
"""Compare AfricaTTS single vs true per-row batch by round-trip ASR CER."""
from __future__ import annotations
import argparse, json, re, string, time
from pathlib import Path
import numpy as np

TEXTS = {"swh": "Habari yako? Jina langu ni Amina.", "sna": "Mhoro, unonzi Amai.",
         "lug": "Oli otya? Nze Amina."}


def norm(s):
    return " ".join(s.lower().translate(str.maketrans("", "", string.punctuation)).split())


def lev(a,b):
    d=list(range(len(b)+1))
    for i,ca in enumerate(a,1):
        nd=[i]
        for j,cb in enumerate(b,1): nd.append(min(d[j]+1,nd[j-1]+1,d[j-1]+(ca!=cb)))
        d=nd
    return d[-1]


def cer(ref,hyp):
    r,h=norm(ref).replace(" ",""),norm(hyp).replace(" ",""); return lev(r,h)/max(1,len(r))


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--omni",required=True); ap.add_argument("--tokens",required=True); ap.add_argument("--out",required=True)
    a=ap.parse_args()
    import torch, torchaudio.functional as AF
    from africa_tts import AfricaTTS
    from africa_tts.frontend import to_ipa
    from frankenstein2.tts.africa_batch import AfricaBatchTTS
    from frankenstein2.omni.torch_asr import OmniTorchASR
    t=AfricaTTS.load(device="cuda",download=True); b=AfricaBatchTTS(t)
    asr=OmniTorchASR(a.omni,a.tokens,device="cuda",precision="int4",batch_size=4)
    rows=[]
    for code,text in TEXTS.items():
        ipa=to_ipa(text,code)
        t0=time.time(); single=t.generate(ipa,lang=code,ipa=True); st=time.time()-t0
        t0=time.time(); batch=b.generate([(to_ipa(TEXTS[c],c),c,str(t.default_voice(c))) for c in TEXTS])
        bt=time.time()-t0
        x=torch.from_numpy(single)[None]; x=AF.resample(x,24000,16000)[0].numpy(); hs=asr(x)
        idx=list(TEXTS).index(code); xb=batch[idx]; xb=torch.from_numpy(xb)[None]; xb=AF.resample(xb,24000,16000)[0].numpy(); hb=asr(xb)
        rows.append({"lang":code,"text":text,"single_s":round(st,3),"batch_total_s":round(bt,3),
                     "single_audio_s":round(len(single)/24000,2),"batch_audio_s":round(len(batch[idx])/24000,2),
                     "single_hyp":hs,"batch_hyp":hb,"single_cer":round(cer(text,hs),3),"batch_cer":round(cer(text,hb),3)})
        print(code,rows[-1],flush=True)
    Path(a.out).write_text(json.dumps({"rows":rows,"batch_n":len(TEXTS)},ensure_ascii=False,indent=1)); asr.close(); print("wrote",a.out)


if __name__=="__main__": main()
