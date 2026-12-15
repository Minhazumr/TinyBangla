#!/usr/bin/env python3
"""Iteration 4 (coordinator loop): compositional grammar data + spelling
augmentation + phonetic normalization at train/test + balanced hard-case
oversampling (capped) + lexicon brand rows (soft_drink->dining canonical
subcategory). Held-out test template families unchanged. Dev set
(exp_devset) evaluated as secondary generalization check, never trained on.
Fast sparse minibatch Adam trainer to allow iteration; int8 quantized eval.
"""
import json, os, random, re, sys, collections, gzip
import numpy as np
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "spelling"))
from experiments import train as P
from experiments import train_store as S
from experiments import train_v2 as V
from experiments import train_v3 as V3  # sets P.features = features_v3
from normalize import normalize as spell_normalize
from augment import augment_rows

OUT = P.OUT

# ---------- fast trainer ----------
def build_X(rows, dim):
    from scipy import sparse
    indptr=[0]; indices=[]; data=[]
    for r in rows:
        ids, vals = P.features(spell_normalize(r["text"]), dim)
        indices.extend(ids.tolist()); data.extend(vals.tolist()); indptr.append(len(indices))
    return sparse.csr_matrix((np.array(data,np.float32),np.array(indices),np.array(indptr)),shape=(len(rows),dim))

def train_fast(rows, labels, dim, epochs=14, lr=0.08, l2=2e-5, seed=1, class_weight=None):
    li={l:i for i,l in enumerate(labels)}
    X=build_X(rows,dim); y=np.array([li[r["label"]] for r in rows])
    C=len(labels); N=len(rows); rng=np.random.RandomState(seed)
    W=np.zeros((C,dim),np.float32); b=np.zeros(C,np.float32)
    mW=np.zeros_like(W); vW=np.zeros_like(W); mb=np.zeros(C,np.float32); vb=np.zeros(C,np.float32)
    cw=np.ones(C,np.float32) if class_weight is None else class_weight
    step=0
    for ep in range(epochs):
        order=rng.permutation(N)
        for s in range(0,N,512):
            idx=order[s:s+512]; Xb=X[idx]; yb=y[idx]
            Sc=(Xb@W.T)+b; Sc-=Sc.max(1,keepdims=True)
            Pr=np.exp(Sc); Pr/=Pr.sum(1,keepdims=True)
            Pr[np.arange(len(idx)),yb]-=1
            Pr*=cw[yb][:,None]
            Pr/=len(idx)
            gW=np.asarray((Xb.T@Pr).T,dtype=np.float32)+l2*W
            gb=Pr.sum(0).astype(np.float32)
            step+=1
            for param,g,m,v in ((W,gW,mW,vW),(b,gb,mb,vb)):
                m[:]=0.9*m+0.1*g; v[:]=0.999*v+0.001*g*g
                mh=m/(1-0.9**step); vh=v/(1-0.999**step)
                param[:]-=lr*mh/(np.sqrt(vh)+1e-8)
        # print(ep, flush=True)
    return W,b

def logscores(models, task, rows, dim):
    W,b=models[task][0],models[task][1]; out=[]
    for r in rows:
        ids,vals=P.features(spell_normalize(r["text"]),dim); sc=W[:,ids]@vals+b
        sc=sc-sc.max(); out.append(sc-np.log(np.exp(sc).sum()))
    return np.array(out)

def evaluate(models, rows, intents, cats, dim, compat, alpha=1.4, temp=0.35):
    joint=alpha*logscores(models,"intent",rows,dim)[:,:,None]+logscores(models,"category",rows,dim)[:,None,:]+compat[None]
    flat_j=joint.reshape(len(rows),-1)
    z=np.where(flat_j<-1e8,-1e9,flat_j/temp)
    mx=z.max(1,keepdims=True); pr=np.exp(z-mx); pr/=pr.sum(1,keepdims=True)
    conf=pr.max(1); flat=np.argmax(flat_j,axis=1)
    pi,pc=flat//len(cats),flat%len(cats)
    yi=np.array([intents.index(r["intent"]) for r in rows]); yc=np.array([cats.index(r["category"]) for r in rows])
    correct=(pi==yi)&(pc==yc)
    order=np.argsort(-conf); cum=np.cumsum(correct[order])/np.arange(1,len(conf)+1)
    cov={}
    for t in (0.99,0.98,0.95):
        ok=np.where(cum>=t)[0]; cov[str(t)]=float((ok.max()+1)/len(conf)) if len(ok) else 0.0
    res={"intent_acc":float((pi==yi).mean()),"category_acc":float((pc==yc).mean()),
         "combined_acc":float(correct.mean()),"coverage_at_precision":cov,"per_lang":{}}
    for lang in P.LANGS:
        m=np.array([r["lang"]==lang for r in rows])
        if m.sum(): res["per_lang"][lang]={"combined":float(correct[m].mean()),
            "intent":float((pi[m]==yi[m]).mean()),"category":float((pc[m]==yc[m]).mean())}
    return res,pi,pc,conf,correct

# ---------- compositional data ----------
def compositional_personal(n=26000, seed=555):
    """Slot-order permutations with general direction cues. Not test templates."""
    rng=random.Random(seed); rows=[]
    cues={("expense","en"):["bought","paid for","spent on","cost of","charge for","money out"],
          ("expense","bn"):["কিনলাম","খরচ","দাম","ব্যয়","টাকা লেগেছে"],
          ("expense","bl"):["kinlam","khoroch","dam","bey","taka legeche"],
          ("income","en"):["received","earned","credited","money in","got paid"],
          ("income","bn"):["পেলাম","আয়","জমা হলো","হাতে পেলাম"],
          ("income","bl"):["pelam","ay","joma holo","hate pelam"]}
    for _ in range(n):
        lang=rng.choice(P.LANGS); intent=rng.choice(["expense","income","transfer","query"])
        amt=P.amount(lang); acc=rng.choice(P.ACCOUNTS[lang]); person=rng.choice(P.PEOPLE[lang])
        if intent in ("expense","income"):
            cat=rng.choice(P.EXP_CATS if intent=="expense" else P.INC_CATS)
            item=rng.choice(P.LEX[cat][lang if rng.random()>0.15 else rng.choice(P.LANGS)])
            cue=rng.choice(cues[(intent,lang)])
            parts=[item,cue,amt]
            rng.shuffle(parts); s=" ".join(parts)
            if rng.random()<0.3: s+=" "+acc
        elif intent=="transfer":
            cat="transfer"
            verb={"en":["send to","sent to","transfer to","give to"],"bn":["কে পাঠালাম","কে দিলাম","এর কাছে পাঠানো"],"bl":["ke pathalam","ke dilam","er kache pathano"]}[lang]
            s=f"{rng.choice(verb)} {person} {amt} {acc}" if lang=="en" else f"{person} {rng.choice(verb)} {amt} {acc}"
        else:
            cat=rng.choice(["balance_query","spending_query"])
            if cat=="balance_query":
                s={"en":f"{acc} balance amount","bn":f"{acc} ব্যালেন্স পরিমাণ","bl":f"{acc} balance poriman"}[lang]
            else:
                s={"en":"total spending amount month","bn":"মাসে মোট ব্যয় পরিমাণ","bl":"mase mot bey poriman"}[lang]
        rows.append({"text":P.noise(s,lang),"lang":lang,"intent":intent,"category":cat})
    return rows

def compositional_store(n=26000, seed=556):
    rng=random.Random(seed); rows=[]
    cues={("sell","en"):["sold","sale done","customer bought"],"sell_bn":["বিক্রি হলো","বিক্রয়"],
          ("purchase","en"):["stock bought","goods in","restock"],"purchase_bn":["মাল কিনলাম","স্টক ঢুকল"],
          ("due","en"):["credit due","baki owed","pay later"],"due_bn":["বাকি পাওনা","ধারে নিল"],
          ("payment_received","en"):["due paid","payment collected","baki cleared"],"payment_received_bn":["বাকি শোধ","পাওনা আদায়"],
          ("return","en"):["goods returned","refund return"],"return_bn":["মাল ফেরত","ফেরত এলো"],
          ("stock_out","en"):["damaged stock","spoiled goods","stock finished"],"stock_out_bn":["নষ্ট মাল","স্টক শেষ"]}
    for _ in range(n):
        lang=rng.choice(P.LANGS); intent=rng.choice(S.STORE_INTENTS)
        amt=P.amount(lang); qty=rng.choice(S.QTY[lang])
        cust=rng.choice(S.CUSTOMERS[lang]); supp=rng.choice(S.SUPPLIERS[lang])
        if intent=="store_expense":
            ci=rng.randrange(len(S.EXPENSE_CATS)); cat=S.EXPENSE_CATS[ci]; item=S.EXPENSE_ITEMS[lang][ci]
            s=f"[MODE=STORE] {item} {amt} shop cost" if lang!="bn" else f"[MODE=STORE] দোকান {item} {amt}"
        else:
            cat=rng.choice(list(S.PRODUCTS)); item=rng.choice(S.PRODUCTS[cat][lang])
            if intent=="due": cat="due_account"
            if intent=="payment_received": cat="payment_account"
            key=(intent,lang) if (intent,lang) in cues else (intent+"_bn",)
            cue=rng.choice(cues.get(key,cues.get((intent,"en"),[""])))
            parts=[cue,item,qty,amt]
            if intent in ("due","payment_received","sell","return"): parts.append(cust)
            if intent=="purchase": parts.append(supp)
            rng.shuffle(parts); s="[MODE=STORE] "+" ".join(parts)
        rows.append({"text":P.noise(s,lang),"lang":lang,"mode":"store","intent":intent,"category":cat})
    return rows

def lexicon_rows(seed=557):
    rng=random.Random(seed); rows=[]
    try:
        lex=json.load(open(os.path.join(OUT,"lexicon","lexicon.json"),encoding="utf-8"))
        entries=lex["entries"] if isinstance(lex,dict) else lex
    except Exception as e:
        print("lexicon load fail",e); return rows
    for e in entries:
        cat=e.get("category_proposed") or e.get("category")
        if cat=="soft_drink": cat="dining"
        if cat not in P.CATS: continue
        for v in e.get("variants",[])[:6]:
            for tmpl in ["{v} {amt} taka","spent {amt} on {v}","{v} {amt}"]:
                rows.append({"text":tmpl.format(v=v,amt=rng.choice([40,60,100,250,500])),
                             "lang":"bl","intent":"expense","category":cat})
    rng.shuffle(rows); return rows

def hard_rows_capped(n=900):
    rows=[]
    try:
        for line in open(os.path.join(OUT,"hard_cases","train.jsonl"),encoding="utf-8"):
            r=json.loads(line)
            if r["category"] in P.CATS and r["intent"] in P.INTENTS:
                rows.append({"text":r["text"],"lang":r["lang"],"intent":r["intent"],"category":r["category"]})
    except Exception as e: print("hard load",e)
    random.Random(1).shuffle(rows); return rows[:n]

def run(name, train_rows, test_rows, intents, cats, dim, compat_fn, alpha=1.4, temp=0.35, dev_rows=None):
    compat=compat_fn(intents,cats); models={}
    for task,labels in [("intent",intents),("category",cats)]:
        rows=[{**r,"label":r[task]} for r in train_rows]
        W,b=train_fast(rows,labels,dim)
        Q,scale=P.quantize(W); models[task]=(Q.astype(np.float32)*scale,b,Q,scale)
    res,pi,pc,conf,correct=evaluate(models,test_rows,intents,cats,dim,compat,alpha,temp)
    size=sum(models[t][2].nbytes+models[t][3].nbytes+models[t][1].nbytes for t in models)
    res.update({"dim":dim,"bytes":int(size),"train":len(train_rows),"test":len(test_rows)})
    if dev_rows:
        dres,*_=evaluate(models,dev_rows,intents,cats,dim,compat,alpha,temp)
        res["dev"]=dres
    print(name,json.dumps(res,indent=1),flush=True)
    err=[i for i in range(len(test_rows)) if not correct[i]]
    cc=collections.Counter((test_rows[i]["lang"],test_rows[i]["category"],cats[pc[i]]) for i in err)
    res["top_category_confusions"]=[[list(k),v] for k,v in cc.most_common(10)]
    np.savez_compressed(os.path.join(OUT,f"{name}_model_v4_int8.npz"),
        intent_Q=models["intent"][2],intent_scale=models["intent"][3],intent_b=models["intent"][1],
        cat_Q=models["category"][2],cat_scale=models["category"][3],cat_b=models["category"][1],
        intents=np.array(intents),categories=np.array(cats),dim=np.array(dim))
    return res

def main():
    # personal v3 data recipe + compositional + lexicon + capped hard + spelling aug
    ptr=P.gen(4200,V3.merge_extra(P.TRAIN_T,V.EXTRA_P,V3.EXTRA3_P),42)
    ptr=V.augment(ptr,7)+V3.hard_case_train_rows(1200)+compositional_personal()+lexicon_rows()+hard_rows_capped()
    ptr=augment_rows(ptr,mode="personal",seed=11)
    random.Random(3).shuffle(ptr)
    pte=P.gen(600,P.TEST_T,777)
    dev=[]
    try:
        with gzip.open(os.path.join(OUT,"exp_devset","dev.jsonl.gz"),"rt",encoding="utf-8") as f:
            for line in f:
                r=json.loads(line)
                if r.get("mode")=="personal" and r.get("slice","main")=="main": dev.append(r)
    except Exception as e: print("dev load",e)
    def pcompat(intents,cats):
        c=np.full((len(intents),len(cats)),-1e9,np.float32)
        for ci,cat in enumerate(cats):
            ii=0 if cat in P.EXP_CATS else 1 if cat in P.INC_CATS else 2 if cat=="transfer" else 3
            c[ii,ci]=0
        return c
    pres=run("personal",ptr,pte,P.INTENTS,P.CATS,106496,pcompat,dev_rows=dev or None)

    str_=V.relabel_store(S.gen_store(3000,V3.merge_extra(S.TRAIN_T,V.EXTRA_S,V3.EXTRA3_S),123))
    str_=V.augment(str_,8)+compositional_store()
    str_=augment_rows(str_,mode="store",seed=12)
    random.Random(4).shuffle(str_)
    ste=V.relabel_store(S.gen_store(450,S.TEST_T,999))
    cats=list(S.PRODUCTS)+S.EXPENSE_CATS+["due_account","payment_account"]
    def scompat(intents,cs):
        c=np.full((len(intents),len(cs)),-1e9,np.float32)
        for ci,cat in enumerate(cs):
            if cat in S.PRODUCTS: allowed=[0,1,2,6]
            elif cat in S.EXPENSE_CATS: allowed=[5]
            elif cat=="due_account": allowed=[3]
            else: allowed=[4]
            for ii in allowed: c[ii,ci]=0
        return c
    sdev=[]
    try:
        with gzip.open(os.path.join(OUT,"exp_devset","dev.jsonl.gz"),"rt",encoding="utf-8") as f:
            for line in f:
                r=json.loads(line)
                if r.get("mode")=="store" and r.get("slice","main")=="main" and r["category"] in cats: sdev.append(r)
    except Exception: pass
    sres=run("store",str_,ste,S.STORE_INTENTS,cats,122880,scompat,dev_rows=sdev or None)
    total=pres["bytes"]+sres["bytes"]
    weighted=(pres["combined_acc"]*pres["test"]+sres["combined_acc"]*sres["test"])/(pres["test"]+sres["test"])
    out={"personal":pres,"store":sres,"total_bytes":total,"total_mb":total/1e6,"weighted_combined":weighted}
    json.dump(out,open(os.path.join(OUT,"results_v4.json"),"w"),indent=1)
    print("TOTAL MB",total/1e6,"weighted",weighted,flush=True)

if __name__=="__main__": main()
