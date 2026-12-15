#!/usr/bin/env python3
"""Round 6: hybrid system eval on v5 models — lexicon override, ambiguity/
missing-information gate, hard-case + spelling slices, canonical IDs.
No training; measures the deployed system, test sets unchanged."""
import json, os, gzip, re, collections
import numpy as np
from experiments import train as P, train_store as S, train_v4 as V4
from lexicon.matcher import Lexicon, hybrid_category
LEX=Lexicon.load()
from taxonomy.taxonomy import Taxonomy
TAX=Taxonomy.load()

OUT=P.OUT
def load(name):
    d=np.load(os.path.join(OUT,f"{name}_model_v5_int8.npz"),allow_pickle=True)
    models={"intent":(d["intent_Q"].astype(np.float32)*d["intent_scale"],d["intent_b"]),
            "category":(d["cat_Q"].astype(np.float32)*d["cat_scale"],d["cat_b"])}
    return models,list(d["intents"]),list(d["categories"]),int(d["dim"]),float(d["alpha"])

def predict(models,rows,intents,cats,dim,compat,alpha):
    X=V4.build_X(rows,dim)
    li=(X@models["intent"][0].T)+models["intent"][1]
    lc=(X@models["category"][0].T)+models["category"][1]
    def sm(a):
        a=a-a.max(1,keepdims=True); e=np.exp(a); return e/e.sum(1,keepdims=True)
    pi,pc=sm(li),sm(lc)
    joint=alpha*np.log(pi+1e-12)[:,:,None]+np.log(pc+1e-12)[:,None,:]+compat[None]
    flat=joint.reshape(len(rows),-1).argmax(1)
    return flat//len(cats),flat%len(cats),pi,pc

def pcompat(intents,cats):
    c=np.full((len(intents),len(cats)),-1e9,np.float32)
    for ci,cat in enumerate(cats):
        c[0 if cat in P.EXP_CATS else 1 if cat in P.INC_CATS else 2 if cat=="transfer" else 3,ci]=0
    return c

LEXMAP={"soft_drink":"dining","snack":"dining"}
def lex_override(rows,pc_idx,cats):
    out=pc_idx.copy(); hits=0
    for i,r in enumerate(rows):
        m=LEX.match(r["text"])
        cat,how=hybrid_category(m,cats[out[i]])
        if how=="lexicon" and cat in cats: out[i]=cats.index(cat); hits+=1
    return out,hits

AMB=re.compile(r'^\s*(\S+\s+)?\d[\d,]*\s*(taka|tk|টাকা)?\s*$',re.I)
def gate(rows,conf,thr=0.90):
    """Ask user if low confidence or bare amount/person (missing direction)."""
    ask=[]
    for i,r in enumerate(rows):
        bare=bool(AMB.match(re.sub(r'\[MODE=\w+\]','',r["text"]).strip()))
        ask.append(conf[i]<thr or bare)
    return np.array(ask)

def main():
    models,intents,cats,dim,alpha=load("personal")
    test=P.gen(600,P.TEST_T,777)
    pi,pc,ppi,ppc=predict(models,test,intents,cats,dim,pcompat(intents,cats),alpha)
    conf=np.exp(alpha*np.log(ppi[np.arange(len(test)),pi]+1e-12)+np.log(ppc[np.arange(len(test)),pc]+1e-12))
    base=np.mean([(intents[pi[i]],cats[pc[i]])==(test[i]["intent"],test[i]["category"]) for i in range(len(test))])
    pc2,hits=lex_override(test,pc,cats)
    hyb=np.mean([(intents[pi[i]],cats[pc2[i]])==(test[i]["intent"],test[i]["category"]) for i in range(len(test))])
    ask=gate(test,conf)
    auto=[i for i in range(len(test)) if not ask[i]]
    auto_acc=np.mean([(intents[pi[i]],cats[pc2[i]])==(test[i]["intent"],test[i]["category"]) for i in auto])
    print(f"personal test base {base:.4f} lexicon-hybrid {hyb:.4f} (hits {hits}) "
          f"gate: auto {len(auto)/len(test):.3f} coverage, auto-acc {auto_acc:.4f}, ask {ask.mean():.3f}")

    # hard-case slice
    hard=[json.loads(l) for l in open(os.path.join(OUT,"hard_cases","test.jsonl"),encoding="utf-8")]
    hi,hc,_,_=predict(models,hard,intents,cats,dim,pcompat(intents,cats),alpha)
    hc2,_=lex_override(hard,hc,cats)
    for label,idx in (("model",hc),("hybrid",hc2)):
        acc=np.mean([(intents[hi[i]],cats[idx[i]])==(hard[i]["intent"],hard[i]["category"]) for i in range(len(hard))])
        print(f"hard-case {label} combined {acc:.4f} n={len(hard)}")

    # spelling slices
    rows=[]
    with gzip.open(os.path.join(OUT,"spelling","slices.jsonl.gz"),"rt",encoding="utf-8") as f:
        for line in f:
            r=json.loads(line)
            if r.get("mode")=="personal": rows.append({**r,"text":r["noisy_text"]})
    si,sc,_,_=predict(models,rows,intents,cats,dim,pcompat(intents,cats),alpha)
    by=collections.defaultdict(list)
    for i,r in enumerate(rows):
        by[r.get("level","?")].append((intents[si[i]],cats[sc[i]])==(r["intent"],r["category"]))
    for k in sorted(by): print(f"spelling personal {k}: {np.mean(by[k]):.4f} n={len(by[k])}")

    # canonical IDs emitted
    canon=collections.Counter()
    for c in cats:
        try: canon[TAX.resolve(c,mode="personal")]+=1
        except Exception as e: canon[f"UNRESOLVED:{c}"]+=1
    print("canonical mapping:",dict(canon))
    json.dump({"personal_base":float(base),"personal_hybrid":float(hyb),"lexicon_hits":hits,
               "gate_coverage":float(len(auto)/len(test)),"gate_auto_acc":float(auto_acc)},
              open(os.path.join(OUT,"results_v6.json"),"w"),indent=1)

if __name__=="__main__": main()
