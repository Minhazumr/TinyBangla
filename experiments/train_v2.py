#!/usr/bin/env python3
"""Iteration 2: expanded phrasing diversity + corrected store category schema
+ confidence calibration. Test template families unchanged from v0.1 (held out).
Store due/payment rows carry no product in text, so product category there is
unknowable; v2 labels them due_account/payment_account (inherited from due
record in real app). Old-schema ceiling reported in EVAL.md."""
import json, os, random, re
import numpy as np
from experiments import train as P
from experiments import train_store as S

# ---- expanded TRAIN phrasing (test templates untouched/disjoint) ----
EXTRA_P = {
 ("expense","en"):["{item} charged {amt}","cost me {amt} for {item}","payment {amt} {item}","gave {amt} for {item}","settled {item} {amt}","{item} bill {amt} paid","outflow {amt} {item}","{amt} tk {item}","purchased {item} {amt}","{item} purchase {amt}","money spent {item} {amt}","{item} - {amt}","{amt} spent {item}","for {item} paid {amt}","{item} expense amt {amt}"],
 ("expense","bn"):["{item} বিল {amt} টাকা পরিশোধ","{item} এর দাম {amt} টাকা","{amt} টাকা দিয়ে {item} নিলাম","{item} কিনতে {amt} টাকা খরচ হলো","{item} {amt} টাকায় কিনেছি","খরচ {item} {amt} টাকা"],
 ("expense","bl"):["{item} bill {amt} taka porishodh","{item} er dam {amt} taka","{amt} taka diye {item} nilam","{item} kinte {amt} taka khoroch holo","{item} {amt} takay kinechi","khoroch {item} {amt} taka","{item} kinte gelam {amt} taka","{amt} tk diye {item} kena"],
 ("income","en"):["{item} credited {amt}","earned {amt} {item}","{amt} earned from {item}","income received {item} {amt}","{item} payout {amt}","deposited {amt} {item}","{amt} deposit {item}","money in {amt} {item}"],
 ("income","bn"):["{item} থেকে {amt} টাকা আয় হলো","{amt} টাকা জমা {item}","{item} বাবদ {amt} টাকা পাওয়া গেছে","আয় হলো {amt} টাকা {item} থেকে"],
 ("income","bl"):["{item} theke {amt} taka ay holo","{amt} taka joma {item}","{item} babod {amt} taka paoya geche","ay holo {amt} taka {item} theke","{amt} tk income {item}"],
 ("transfer","en"):["gave {amt} to {person}","{person} received {amt} from me","paid {person} {amt}","{amt} for {person}","money sent {person} {amt}","{person} ke dilam {amt}"],
 ("transfer","bn"):["{person} কে {amt} টাকা দিলাম","{person} আমার থেকে {amt} টাকা পেল","{amt} টাকা {person} এর জন্য"],
 ("transfer","bl"):["{person} ke {amt} taka dilam","{person} amar theke {amt} taka pelo","{amt} taka {person} er jonno","{person} ke pathano {amt} tk"],
 ("query","en"):["check {acc} balance","{acc} balance check","spending this month total","how much spent","expense summary month"],
 ("query","bn"):["{acc} ব্যালেন্স চেক","এই মাসের মোট খরচ","কত খরচ হয়েছে","খরচের হিসাব"],
 ("query","bl"):["{acc} balance check","ei maser mot khoroch","koto khoroch hoyeche","khoroch er hisab","bal koto {acc}"],
}
EXTRA_S = {
 ("sell","en"):["selling {item} {qty} {amt}","{customer} purchased {item} {amt}","handed {item} to {customer} {amt}","shop sale {amt} {item}","{amt} sale {item} {qty}","counter sale {item} {amt}","{item} {qty} price {amt} sold","retail sale {item} {amt}"],
 ("sell","bn"):["{item} বিক্রয় {amt} টাকা","{customer} {item} কিনল {amt} টাকায়","দোকানে বিক্রি {item} {amt}","{qty} {item} বিক্রি করে {amt} পেলাম"],
 ("sell","bl"):["{item} bikroy {amt} taka","{customer} {item} kinlo {amt} takay","dokane bikri {item} {amt}","{qty} {item} bikri kore {amt} pelam","sell {item} {amt} tk","{item} sell holo {amt}"],
 ("purchase","en"):["procured {item} {qty} {amt}","restocked {item} {amt} from {supplier}","ordered {item} {qty} bill {amt}","wholesale buy {item} {amt}","{supplier} supply {item} {amt}","goods in {item} {qty} {amt}","inventory purchase {item} {amt}","bought from {supplier} {item} {amt}"],
 ("purchase","bn"):["{supplier} থেকে মাল কিনলাম {item} {amt}","পাইকারি কিনলাম {item} {qty} {amt}","{item} অর্ডার করলাম {amt} টাকা","মাল ঢুকল দোকানে {item} {amt}"],
 ("purchase","bl"):["{supplier} theke mal kinlam {item} {amt}","paikari kinlam {item} {qty} {amt}","{item} order korlam {amt} taka","mal dhuklo dokane {item} {amt}","stock kinlam {item} {amt} tk"],
 ("stock_out","en"):["{item} {qty} spoiled","damaged goods {item} {qty}","{item} out of stock","no stock {item}","{qty} {item} wasted","inventory loss {item} {amt}"],
 ("stock_out","bn"):["{item} {qty} পচে গেছে","ক্ষতিগ্রস্ত মাল {item} {qty}","{item} স্টক নেই","{qty} {item} ফেলে দিতে হলো"],
 ("stock_out","bl"):["{item} {qty} poche geche","khotigrosto mal {item} {qty}","{item} stock nei","{qty} {item} fele dite holo","{item} sesh hoye geche"],
 ("due","en"):["{customer} credit {amt} {item}","on credit {item} to {customer} {amt}","{customer} baki {amt}","due amount {customer} {amt}","{item} given on due {customer} {amt}"],
 ("due","bn"):["{customer} বাকি নিল {item} {amt}","বাকিতে দিলাম {item} {customer} {amt}","{customer} এর ধার {amt} টাকা"],
 ("due","bl"):["{customer} baki nilo {item} {amt}","bakite dilam {item} {customer} {amt}","{customer} er dhar {amt} taka","baki roilo {customer} {amt} tk"],
 ("payment_received","en"):["{customer} repaid {amt}","payment in {amt} {customer}","{amt} received against baki {customer}","customer payment {amt} {customer}","baki payment {customer} {amt}"],
 ("payment_received","bn"):["{customer} ধার শোধ দিল {amt}","বাকির টাকা পেলাম {customer} {amt}","{customer} টাকা পরিশোধ করল {amt}"],
 ("payment_received","bl"):["{customer} dhar shodh dilo {amt}","bakir taka pelam {customer} {amt}","{customer} taka porishodh korlo {amt}","payment elo {customer} {amt} tk"],
 ("store_expense","en"):["shop cost {item} {amt}","paid shop {item} {amt}","business expense {item} {amt}","{item} for store {amt}"],
 ("store_expense","bn"):["দোকানের ব্যয় {item} {amt}","ব্যবসার খরচ {item} {amt} টাকা"],
 ("store_expense","bl"):["dokaner bey {item} {amt}","bebshar khoroch {item} {amt} taka","shop khoroch {item} {amt} tk"],
 ("return","en"):["returned goods {item} {amt} {customer}","{item} return refund {amt}","customer return {item} {qty} {amt}","sent back {item} to {supplier} {amt}"],
 ("return","bn"):["ফেরত মাল {item} {amt} {customer}","{item} ফেরত টাকা {amt}","ক্রেতা ফেরত দিল {item} {amt}"],
 ("return","bl"):["ferot mal {item} {amt} {customer}","{item} ferot taka {amt}","kreta ferot dilo {item} {amt}","mal back elo {item} {amt}"],
}

def expand(base, extra):
    out={}
    for k,v in base.items(): out[k]=list(v)+extra.get(k,[])
    return out

def augment(rows, seed):
    """Word dropout / abbreviation / order noise on train only."""
    random.seed(seed); out=[]
    abbr={"taka":"tk","balance":"bal","expense":"exp","payment":"paymnt","bikri":"bkri","khoroch":"khoroc","customer":"cust","supplier":"supp"}
    for r in rows:
        out.append(r)
        s=r["text"]
        for a,b in abbr.items():
            if a in s and random.random()<0.3: s=s.replace(a,b)
        w=s.split()
        if len(w)>3 and random.random()<0.35:
            w2=w[:]; i=random.randrange(len(w2)); w2.pop(i); s=" ".join(w2)
        if s!=r["text"]: out.append({**r,"text":s})
    random.shuffle(out); return out

def relabel_store(rows):
    for r in rows:
        if r["intent"]=="due": r["category"]="due_account"
        if r["intent"]=="payment_received": r["category"]="payment_account"
    return rows

def run(name, train_rows, test_rows, intents, cats, dim, compat_fn):
    models={}
    for task,labels in [("intent",intents),("category",cats)]:
        rows=[{**r,"label":r[task]} for r in train_rows]
        W,b=P.train(rows,labels,dim,l2=1e-4)
        Q,scale=P.quantize(W); models[task]=(Q.astype(np.float32)*scale,b,Q,scale)
    compat=compat_fn(intents,cats)
    def logscores(task):
        W,b=models[task][0],models[task][1]; out=[]
        for r in test_rows:
            ids,vals=P.features(r["text"],dim); sc=W[:,ids]@vals+b
            sc=sc-sc.max(); out.append(sc-np.log(np.exp(sc).sum()))
        return np.array(out)
    joint=logscores("intent")[:,:,None]+logscores("category")[:,None,:]+compat[None]
    flat_j=joint.reshape(len(test_rows),-1)
    # confidence = softmax over allowed combos
    mx=flat_j.max(1,keepdims=True); pr=np.exp(flat_j-mx); pr/=pr.sum(1,keepdims=True)
    conf=pr.max(1); flat=np.argmax(flat_j,axis=1)
    pi=flat//len(cats); pc=flat%len(cats)
    yi=np.array([intents.index(r["intent"]) for r in test_rows])
    yc=np.array([cats.index(r["category"]) for r in test_rows])
    correct=(pi==yi)&(pc==yc)
    size=sum(models[t][2].nbytes+models[t][3].nbytes+models[t][1].nbytes for t in models)
    # calibration: coverage at precision targets + threshold table
    order=np.argsort(-conf); cum=np.cumsum(correct[order])/np.arange(1,len(conf)+1)
    cov={}
    for target in (0.99,0.98,0.95,0.90):
        ok=np.where(cum>=target)[0]
        cov[str(target)]=float((ok.max()+1)/len(conf)) if len(ok) else 0.0
    thresh={}
    for t in (0.5,0.7,0.8,0.9,0.95,0.99):
        m=conf>=t
        thresh[str(t)]={"coverage":float(m.mean()),
                        "precision":float(correct[m].mean()) if m.sum() else None}
    res={"dim":dim,"bytes":int(size),"train":len(train_rows),"test":len(test_rows),
      "intent_acc":float((pi==yi).mean()),"category_acc":float((pc==yc).mean()),
      "combined_acc":float(correct.mean()),
      "per_lang":{},"coverage_at_precision":cov,"thresholds":thresh}
    for lang in P.LANGS:
        m=np.array([r["lang"]==lang for r in test_rows])
        res["per_lang"][lang]={"intent":float((pi[m]==yi[m]).mean()),
          "category":float((pc[m]==yc[m]).mean()),"combined":float(correct[m].mean())}
    # ECE (10 bins)
    ece=0.0
    for lo in np.arange(0,1,0.1):
        m=(conf>=lo)&(conf<lo+0.1)
        if m.sum(): ece+=m.mean()*abs(correct[m].mean()-conf[m].mean())
    res["ece"]=float(ece)
    print(name,json.dumps(res,indent=1))
    conf_ex=[{**r,"pred_intent":intents[a],"pred_category":cats[c],"conf":float(cf)}
      for r,a,c,cf in zip(test_rows,pi,pc,conf) if intents[a]!=r["intent"] or cats[c]!=r["category"]]
    json.dump(conf_ex[:60],open(os.path.join(P.OUT,f"{name}_confusions_v2.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=1)
    np.savez_compressed(os.path.join(P.OUT,f"{name}_model_v2_int8.npz"),
      intent_Q=models["intent"][2],intent_scale=models["intent"][3],intent_b=models["intent"][1],
      cat_Q=models["category"][2],cat_scale=models["category"][3],cat_b=models["category"][1],
      intents=np.array(intents),categories=np.array(cats),dim=np.array(dim))
    return res

def main():
    # personal: expanded train templates, original test templates
    ptr=P.gen(3600,expand(P.TRAIN_T,EXTRA_P),42)
    # gen() generic augmentation only triggers for original TRAIN_T identity; add ours
    ptr=augment(ptr,7)
    pte=P.gen(600,P.TEST_T,777)
    def pcompat(intents,cats):
        c=np.full((len(intents),len(cats)),-1e9,np.float32)
        for ci,cat in enumerate(cats):
            ii=0 if cat in P.EXP_CATS else 1 if cat in P.INC_CATS else 2 if cat=="transfer" else 3
            c[ii,ci]=0
        return c
    pres=run("personal",ptr,pte,P.INTENTS,P.CATS,106496,pcompat)

    str_ =relabel_store(S.gen_store(2600,expand(S.TRAIN_T,EXTRA_S),123))
    str_=augment(str_,8)
    ste=relabel_store(S.gen_store(450,S.TEST_T,999))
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
    sres=run("store",str_,ste,S.STORE_INTENTS,cats,122880,scompat)
    total=pres["bytes"]+sres["bytes"]
    weighted=(pres["combined_acc"]*pres["test"]+sres["combined_acc"]*sres["test"])/(pres["test"]+sres["test"])
    out={"personal":pres,"store":sres,"total_bytes":total,"total_mb":total/1e6,
         "weighted_combined":weighted}
    json.dump(out,open(os.path.join(P.OUT,"results_v2.json"),"w"),indent=1)
    print("TOTAL MB",total/1e6,"weighted",weighted)

if __name__=="__main__": main()
