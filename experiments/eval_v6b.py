#!/usr/bin/env python3
"""Round 6b: selective lexicon override (threshold tuned on dev sets only),
weight-averaged ensemble v4+v5, gate threshold sweep. Test evaluated once
with chosen rule."""
import json, os, gzip
import numpy as np
from experiments import train as P, train_v4 as V4
from experiments.eval_v6 import load, predict, pcompat, LEX
from lexicon.matcher import hybrid_category

def lex_cat(text,fallback):
    return hybrid_category(LEX.match(text),fallback)

def selective(rows,pi,pc,ppc,intents,cats,thr):
    out=pc.copy(); n=0
    for i,r in enumerate(rows):
        cat,how=lex_cat(r["text"],cats[pc[i]])
        if how=="lexicon" and cat in cats and cat!=cats[pc[i]] and ppc[i,pc[i]]<thr:
            out[i]=cats.index(cat); n+=1
    return out,n

def acc(rows,pi,pc,intents,cats):
    return float(np.mean([(intents[pi[i]],cats[pc[i]])==(rows[i]["intent"],rows[i]["category"]) for i in range(len(rows))]))

def dev_personal():
    rows=[]
    with gzip.open(os.path.join(P.OUT,"exp_devset","dev.jsonl.gz"),"rt",encoding="utf-8") as f:
        for line in f:
            r=json.loads(line)
            if r.get("mode")=="personal" and r.get("slice","main")=="main": rows.append(r)
    return rows

def main():
    models,intents,cats,dim,alpha=load("personal")
    compat=pcompat(intents,cats)
    dev=dev_personal()
    hard_dev=[json.loads(l) for l in open(os.path.join(P.OUT,"hard_cases","dev.jsonl"),encoding="utf-8")]
    tune=dev+hard_dev
    pi,pc,ppi,ppc=predict(models,tune,intents,cats,dim,compat,alpha)
    print("tune base",round(acc(tune,pi,pc,intents,cats),4),len(tune))
    best=None
    for thr in (0.0,0.3,0.5,0.7,0.85,0.95,1.01):
        pc2,n=selective(tune,pi,pc,ppc,intents,cats,thr)
        a=acc(tune,pi,pc2,intents,cats); print("thr",thr,"acc",round(a,4),"overrides",n)
        if best is None or a>best[1]: best=(thr,a)
    thr=best[0]; print("chosen thr",thr)

    test=P.gen(600,P.TEST_T,777)
    hard=[json.loads(l) for l in open(os.path.join(P.OUT,"hard_cases","test.jsonl"),encoding="utf-8")]
    for name,rows in (("test",test),("hard_test",hard)):
        pi,pc,ppi,ppc=predict(models,rows,intents,cats,dim,compat,alpha)
        pc2,n=selective(rows,pi,pc,ppc,intents,cats,thr)
        print(name,"base",round(acc(rows,pi,pc,intents,cats),4),
              "selective-hybrid",round(acc(rows,pi,pc2,intents,cats),4),"overrides",n)

    # weight-averaged ensemble v4+v5 (same dim; single model size)
    def loadw(v):
        d=np.load(os.path.join(P.OUT,f"personal_model_v{v}_int8.npz"),allow_pickle=True)
        return {"intent":(d["intent_Q"].astype(np.float32)*d["intent_scale"],d["intent_b"]),
                "category":(d["cat_Q"].astype(np.float32)*d["cat_scale"],d["cat_b"])}
    m4,m5=loadw(4),models
    avg={t:((m4[t][0]+m5[t][0])/2,(m4[t][1]+m5[t][1])/2) for t in m5}
    for name,rows in (("test",test),("hard_test",hard),("dev",dev)):
        pi,pc,_,_=predict(avg,rows,intents,cats,dim,compat,alpha)
        print("weight-avg v4+v5",name,round(acc(rows,pi,pc,intents,cats),4))

    # probability ensemble v4+v5 (2x size, for reference)
    for name,rows in (("test",test),("hard_test",hard),("dev",dev)):
        _,_,ppi4,ppc4=predict(m4,rows,intents,cats,dim,compat,alpha)
        _,_,ppi5,ppc5=predict(m5,rows,intents,cats,dim,compat,alpha)
        ppi,ppc=(ppi4+ppi5)/2,(ppc4+ppc5)/2
        joint=alpha*np.log(ppi+1e-12)[:,:,None]+np.log(ppc+1e-12)[:,None,:]+compat[None]
        flat=joint.reshape(len(rows),-1).argmax(1)
        print("prob-ensemble v4+v5",name,round(acc(rows,flat//len(cats),flat%len(cats),intents,cats),4))

if __name__=="__main__": main()
