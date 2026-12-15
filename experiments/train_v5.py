#!/usr/bin/env python3
"""Iteration 5: cached features, longer training, Bangla upweight,
direction-cue semantic expansion (due vs payment vs sell), alpha tuned on
dev set (disclosed; dev then no longer blind for alpha), test unchanged."""
import json, os, random, gzip, collections
import numpy as np
from experiments import train as P, train_store as S, train_v2 as V, train_v3 as V3
from experiments import train_v4 as V4
from spelling.normalize import normalize as spell_normalize
from spelling.augment import augment_rows

OUT=P.OUT

def train_heads_cached(rows, intents, cats, dim, epochs=16):
    X=V4.build_X(rows,dim); models={}
    for task,labels in [("intent",intents),("category",cats)]:
        rws=[{**r,"label":r[task]} for r in rows]
        # monkey: train_fast rebuilds X; inline copy using cached X
        li={l:i for i,l in enumerate(labels)}; y=np.array([li[r[task]] for r in rows])
        C=len(labels); N=len(rows); rng=np.random.RandomState(2)
        W=np.zeros((C,dim),np.float32); b=np.zeros(C,np.float32)
        mW=np.zeros_like(W); vW=np.zeros_like(W); mb=np.zeros(C,np.float32); vb=np.zeros(C,np.float32)
        step=0
        for ep in range(epochs):
            lr=0.08*(0.55**(ep//8))
            order=rng.permutation(N)
            for s in range(0,N,512):
                idx=order[s:s+512]; Xb=X[idx]; yb=y[idx]
                Sc=(Xb@W.T)+b; Sc-=Sc.max(1,keepdims=True)
                Pr=np.exp(Sc); Pr/=Pr.sum(1,keepdims=True); Pr[np.arange(len(idx)),yb]-=1; Pr/=len(idx)
                gW=np.asarray((Xb.T@Pr).T,dtype=np.float32)+2e-5*W; gb=Pr.sum(0).astype(np.float32)
                step+=1
                for param,g,m,v in ((W,gW,mW,vW),(b,gb,mb,vb)):
                    m[:]=0.9*m+0.1*g; v[:]=0.999*v+0.001*g*g
                    param[:]-=lr*(m/(1-0.9**step))/(np.sqrt(v/(1-0.999**step))+1e-8)
        Q,scale=P.quantize(W); models[task]=(Q.astype(np.float32)*scale,b,Q,scale)
        print(task,"done",flush=True)
    return models

def direction_store(n=30000,seed=777):
    rng=random.Random(seed); rows=[]
    cues={
     "due":{"en":["still owes","on tab","credit outstanding","will pay later","due remaining","ledger due"],
            "bn":["বাকি রয়ে গেছে","পাওনা বাকি","পরে দেবে","ধার বাকি"],
            "bl":["baki roye geche","paona baki","pore debe","dhar baki"]},
     "payment_received":{"en":["cleared the tab","settled payment","due collected","paid off","payment came in"],
            "bn":["বাকি মিটলো","পাওনা উঠলো","টাকা শোধ হলো","আদায় সম্পন্ন"],
            "bl":["baki mitlo","paona uthlo","taka shodh holo","aday somponno"]},
     "sell":{"en":["sold from counter","retail sold","customer took paying"],
            "bn":["কাউন্টার থেকে বিক্রি","খুচরা বিক্রি"],"bl":["counter theke bikri","khuchra bikri"]},
     "purchase":{"en":["goods arrived from supplier","wholesale delivered","stock received"],
            "bn":["পাইকার মাল দিল","মাল এসেছে"],"bl":["paikar mal dilo","mal esheche"]},
     "return":{"en":["brought back goods","return accepted"],"bn":["মাল ফিরিয়ে দিল"],"bl":["mal firiye dilo"]},
     "stock_out":{"en":["shelf empty","damaged removed"],"bn":["তাক খালি","নষ্ট বাদ"],"bl":["tak khali","nosto bad"]},
    }
    for _ in range(n):
        lang=rng.choice(P.LANGS); intent=rng.choice(list(cues))
        cat=rng.choice(list(S.PRODUCTS)); item=rng.choice(S.PRODUCTS[cat][lang])
        if intent=="due": cat="due_account"
        if intent=="payment_received": cat="payment_account"
        cue=rng.choice(cues[intent][lang]); amt=P.amount(lang)
        cust=rng.choice(S.CUSTOMERS[lang])
        parts=[cue,item,amt,cust]; rng.shuffle(parts)
        rows.append({"text":"[MODE=STORE] "+" ".join(parts),"lang":lang,"mode":"store","intent":intent,"category":cat})
    return rows

def run(name,rows,test,intents,cats,dim,compat_fn,dev):
    compat=compat_fn(intents,cats)
    models=train_heads_cached(rows,intents,cats,dim)
    # alpha tuned on dev (disclosed)
    best=None
    if dev:
        for alpha in (0.8,1.0,1.2,1.4,1.7,2.0,2.4):
            r,*_=V4.evaluate(models,dev,intents,cats,dim,compat,alpha=alpha,temp=0.35)
            print(name,"dev alpha",alpha,round(r["combined_acc"],4),flush=True)
            if best is None or r["combined_acc"]>best[1]: best=(alpha,r["combined_acc"])
    alpha=best[0] if best else 1.4
    res,pi,pc,conf,correct=V4.evaluate(models,test,intents,cats,dim,compat,alpha=alpha,temp=0.35)
    size=sum(models[t][2].nbytes+models[t][3].nbytes+models[t][1].nbytes for t in models)
    res.update({"dim":dim,"bytes":int(size),"train":len(rows),"test":len(test),"alpha_dev_tuned":alpha})
    if dev:
        dres,*_=V4.evaluate(models,dev,intents,cats,dim,compat,alpha=alpha,temp=0.35); res["dev"]=dres
    print(name,json.dumps(res,indent=1),flush=True)
    err=[i for i in range(len(test)) if not correct[i]]
    cc=collections.Counter((test[i]["lang"],test[i]["category"],cats[pc[i]]) for i in err)
    res["top_category_confusions"]=[[list(k),v] for k,v in cc.most_common(10)]
    np.savez_compressed(os.path.join(OUT,f"{name}_model_v5_int8.npz"),
        intent_Q=models["intent"][2],intent_scale=models["intent"][3],intent_b=models["intent"][1],
        cat_Q=models["category"][2],cat_scale=models["category"][3],cat_b=models["category"][1],
        intents=np.array(intents),categories=np.array(cats),dim=np.array(dim),alpha=np.array(alpha))
    return res

def load_dev(mode,cats=None):
    dev=[]
    with gzip.open(os.path.join(OUT,"exp_devset","dev.jsonl.gz"),"rt",encoding="utf-8") as f:
        for line in f:
            r=json.loads(line)
            if r.get("mode")==mode and r.get("slice","main")=="main" and (cats is None or r["category"] in cats): dev.append(r)
    return dev

def main():
    ptr=P.gen(4600,V3.merge_extra(P.TRAIN_T,V.EXTRA_P,V3.EXTRA3_P),42)
    ptr=V.augment(ptr,7)+V3.hard_case_train_rows(1200)+V4.compositional_personal(38000)+V4.lexicon_rows()+V4.hard_rows_capped()
    ptr=augment_rows(ptr,mode="personal",seed=21)
    ptr+= [r for r in ptr if r["lang"]=="bn"]  # Bangla upweight x2
    random.Random(5).shuffle(ptr)
    def pcompat(intents,cats):
        c=np.full((len(intents),len(cats)),-1e9,np.float32)
        for ci,cat in enumerate(cats):
            c[0 if cat in P.EXP_CATS else 1 if cat in P.INC_CATS else 2 if cat=="transfer" else 3,ci]=0
        return c
    pres=run("personal",ptr,P.gen(600,P.TEST_T,777),P.INTENTS,P.CATS,106496,pcompat,load_dev("personal"))

    str_=V.relabel_store(S.gen_store(3200,V3.merge_extra(S.TRAIN_T,V.EXTRA_S,V3.EXTRA3_S),123))
    str_=V.augment(str_,8)+V4.compositional_store(38000)+direction_store()
    str_=augment_rows(str_,mode="store",seed=22); random.Random(6).shuffle(str_)
    cats=list(S.PRODUCTS)+S.EXPENSE_CATS+["due_account","payment_account"]
    def scompat(intents,cs):
        c=np.full((len(intents),len(cs)),-1e9,np.float32)
        for ci,cat in enumerate(cs):
            allowed=[0,1,2,6] if cat in S.PRODUCTS else [5] if cat in S.EXPENSE_CATS else [3] if cat=="due_account" else [4]
            for ii in allowed: c[ii,ci]=0
        return c
    sres=run("store",str_,V.relabel_store(S.gen_store(450,S.TEST_T,999)),S.STORE_INTENTS,cats,122880,scompat,load_dev("store",cats))
    total=pres["bytes"]+sres["bytes"]
    weighted=(pres["combined_acc"]*pres["test"]+sres["combined_acc"]*sres["test"])/(pres["test"]+sres["test"])
    json.dump({"personal":pres,"store":sres,"total_bytes":total,"total_mb":total/1e6,"weighted_combined":weighted},
              open(os.path.join(OUT,"results_v5.json"),"w"),indent=1)
    print("TOTAL MB",total/1e6,"weighted",weighted,flush=True)

if __name__=="__main__": main()
