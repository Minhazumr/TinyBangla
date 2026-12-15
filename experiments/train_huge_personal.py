#!/usr/bin/env python3
"""Huge synthetic scaling, personal head: fresh chunks, 1 pass each,
eval after cumulative stages until plateau. Candidate only.
Fast features = identical features_v3 with md5 hash cache (parity asserted).
"""
import gzip, hashlib, json, os, random, re, sys, time
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,ROOT); sys.path.insert(0,os.path.join(ROOT,'experiments')); sys.path.insert(0,os.path.join(ROOT,'spelling'))
import numpy as np
from scipy import sparse
from experiments import train as P, train_v2 as V, train_v3 as V3, train_v4 as V4
from spelling.augment import augment_rows
from spelling.normalize import normalize as spell_normalize
from noise import apply_noise
from lexicon.matcher import Lexicon, normalize

DIM=106496; ALPHA=0.8
_cache={}
def fast_features(text,dim=DIM):
    s=" "+re.sub(r'\s+',' ',text.lower().strip())+" "
    s=re.sub(r'[0-9০-৯,]+','#',s)
    feats=[]
    for n in (2,3,4,5,6):
        feats += [s[i:i+n] for i in range(len(s)-n+1)]
    words=s.split()
    feats+=words+[words[i]+" "+words[i+1] for i in range(len(words)-1)]
    for w in words:
        if len(w)>=4:
            feats.append("suf3="+w[-3:]); feats.append("suf4="+w[-4:]); feats.append("pre3="+w[:3])
        if any('\u0980'<=ch<='\u09ff' for ch in w): feats.append("shape=bn")
        elif w.isalpha(): feats.append("shape=lat")
    if words: feats.append("first="+words[0]); feats.append("last="+words[-1])
    idx={}
    for f in feats:
        h=_cache.get(f)
        if h is None:
            h=int(hashlib.md5(f.encode()).hexdigest()[:8],16)%dim; _cache[f]=h
        idx[h]=idx.get(h,0)+1.0
    ids=np.array(sorted(idx),dtype=np.int64)
    vals=np.array([idx[i] for i in ids],dtype=np.float32); vals/=np.linalg.norm(vals)
    return ids,vals

def build_X(rows):
    indptr=[0]; indices=[]; data=[]
    for r in rows:
        ids,vals=fast_features(spell_normalize(r["text"]))
        indices.extend(ids.tolist()); data.extend(vals.tolist()); indptr.append(len(indices))
    return sparse.csr_matrix((np.array(data,np.float32),np.array(indices),np.array(indptr)),shape=(len(rows),DIM))

# ---------- data ----------
LEX=json.load(open(os.path.join(ROOT,'lexicon/lexicon.json'),encoding='utf-8'))['entries']
LEX=[e for e in LEX if e.get('category_current') in P.CATS and e.get('variants')]
TMPL=["{v} {amt} taka","{v} babod {amt} taka gelo","spent {amt} on {v}","{v} kinlam {amt} taka",
 "{v} {amt}","ajke {v} {amt} taka khoroch","{v} er jonno {amt} taka dilam","{amt} taka {v}",
 "{v} kinte {amt} taka laglo","{amt} tk {v}","{v} {amt} tk khoroch holo"]
BN_TMPL=["{v} {amt} টাকা","{v} কিনলাম {amt} টাকা","আজকে {v} {amt} টাকা খরচ","{v} {amt}","{v} বাবদ {amt} টাকা গেল"]
def lang_of(v): return 'bn' if re.search(r'[\u0980-\u09ff]',v) else 'bl'
def lexicon_sample(n,rng):
    rows=[]
    for _ in range(n):
        e=rng.choice(LEX); v=rng.choice(e['variants']); cat=e['category_current']
        lang=lang_of(v); t=rng.choice(BN_TMPL if lang=='bn' else TMPL)
        rows.append({"text":t.format(v=v,amt=rng.choice([30,50,80,100,200,350,500,750,1000,2000])),
                     "lang":lang,"intent":'income' if cat in P.INC_CATS else 'expense',"category":cat})
    return rows

EXTRA_TMPL=[ # agent-authored paraphrase frames, slot-filled from P.LEX
 ("expense","bl","{item} nite giye {amt} taka ber hoye gelo"),("expense","bl","{amt} taka diye {item} anlam"),
 ("expense","bl","bazar theke {item} {amt} taka"),("expense","bl","{item} er dam {amt} taka porlo"),
 ("expense","bn","{item} নিতে গিয়ে {amt} টাকা বের হয়ে গেল"),("expense","bn","{amt} টাকা দিয়ে {item} আনলাম"),
 ("expense","en","picked up {item} for {amt}"),("expense","en","{item} cost me {amt} today"),
 ("income","bl","{item} theke {amt} taka aslo"),("income","bl","{amt} taka {item} babod pelam"),
 ("income","bn","{item} থেকে {amt} টাকা আসলো"),("income","en","{amt} came in from {item}"),
 ("transfer","bl","{person} er kache {amt} taka pathiye dilam {acc} e"),
 ("transfer","bn","{person} এর কাছে {amt} টাকা পাঠিয়ে দিলাম"),
 ("transfer","en","moved {amt} to {person} via {acc}"),
 ("query","bl","{acc} e ekhon koto taka ache"),("query","bn","{acc} এ এখন কত টাকা আছে"),
 ("query","en","what is my {acc} balance now")]
def extra_sample(n,rng):
    rows=[]
    for _ in range(n):
        intent,lang,t=rng.choice(EXTRA_TMPL)
        cat=('transfer' if intent=='transfer' else 'balance_query' if intent=='query'
             else rng.choice(P.EXP_CATS if intent=='expense' else P.INC_CATS))
        item=rng.choice(P.LEX[cat][lang]) if cat in P.LEX else ''
        rows.append({"text":t.format(item=item,amt=rng.choice([50,100,250,500,1000,3000]),
                     person=rng.choice(P.PEOPLE[lang]),acc=rng.choice(P.ACCOUNTS[lang])),
                     "lang":lang,"intent":intent,"category":cat})
    return rows

def chunk_rows(k):
    rng=random.Random(10000+k)
    rows=V4.compositional_personal(20000,seed=5000+k)
    rows+=P.gen(1250,V3.merge_extra(P.TRAIN_T,V.EXTRA_P,V3.EXTRA3_P),7000+k)  # 15k
    rows+=lexicon_sample(8000,rng)+extra_sample(6000,rng)
    rows+=V3.hard_case_train_rows(600) if k==0 else []
    rows=augment_rows(rows,mode="personal",seed=2100+k)
    rows+=[r for r in rows if r["lang"]=="bn"]
    rng.shuffle(rows); return rows

# ---------- train state ----------
class Head:
    def __init__(self,C):
        self.W=np.zeros((C,DIM),np.float32); self.b=np.zeros(C,np.float32)
        self.mW=np.zeros_like(self.W); self.vW=np.zeros_like(self.W)
        self.mb=np.zeros(C,np.float32); self.vb=np.zeros(C,np.float32); self.step=0
    def train_batch(self,Xb,yb,lr):
        Sc=(Xb@self.W.T)+self.b; Sc-=Sc.max(1,keepdims=True)
        Pr=np.exp(Sc); Pr/=Pr.sum(1,keepdims=True)
        loss=-np.log(Pr[np.arange(len(yb)),yb]+1e-12).mean()
        Pr[np.arange(len(yb)),yb]-=1; Pr/=len(yb)
        gW=np.asarray((Xb.T@Pr).T,dtype=np.float32)+2e-5*self.W; gb=Pr.sum(0).astype(np.float32)
        self.step+=1
        for param,g,m,v in ((self.W,gW,self.mW,self.vW),(self.b,gb,self.mb,self.vb)):
            m[:]=0.9*m+0.1*g; v[:]=0.999*v+0.001*g*g
            param[:]-=lr*(m/(1-0.9**self.step))/(np.sqrt(v/(1-0.999**self.step))+1e-8)
        return float(loss)
    def quantized(self):
        Q,scale=P.quantize(self.W); return (Q.astype(np.float32)*scale,self.b.copy(),Q,scale)

def compat():
    c=np.full((len(P.INTENTS),len(P.CATS)),-1e9,np.float32)
    for ci,cat in enumerate(P.CATS):
        c[0 if cat in P.EXP_CATS else 1 if cat in P.INC_CATS else 2 if cat=='transfer' else 3,ci]=0
    return c
COMPAT=compat()

def eval_sets():
    dev=[json.loads(l) for l in gzip.open(os.path.join(ROOT,'exp_devset/dev.jsonl.gz'),'rt',encoding='utf-8')]
    personal=[r for r in dev if r['mode']=='personal' and r.get('slice')=='main']
    sets={"dev_main":personal,
          "dev_unseen_item":[r for r in dev if r['mode']=='personal' and r.get('slice')=='unseen_item']}
    src=[r for r in personal if r['lang'] in ('bl','bn')]
    for lvl in ('light','medium','heavy'):
        sets[f"noisy_{lvl}"]=[{**r,'text':apply_noise(r['text'],r['lang'],lvl,mode='misspell-eval',index=i)} for i,r in enumerate(src)]
    for name,fn in [("unseen_brand","lexicon/unseen_brand_test.jsonl"),
                    ("variant_robustness","lexicon/variant_robustness_test.jsonl")]:
        sets[name]=[{'text':r['text'],'intent':r['intent'],'category':r['category_current'],'lang':lang_of(r['text'])}
                    for r in map(json.loads,open(os.path.join(ROOT,fn),encoding='utf-8'))]
    sets["synthetic_test"]=P.gen(600,P.TEST_T,777)
    out={}
    for name,rows in sets.items():
        rows=[r for r in rows if r['category'] in P.CATS and r['intent'] in P.INTENTS]
        out[name]=(rows,build_X(rows))
    return out

LEXMATCH=Lexicon(LEX)
def evaluate(models,sets):
    out={}
    for name,(rows,X) in sets.items():
        joint=ALPHA*(X@models['intent'][0].T+models['intent'][1])[:,:,None] \
              +(X@models['category'][0].T+models['category'][1])[:,None,:]+COMPAT[None]
        flat=np.argmax(joint.reshape(len(rows),-1),axis=1)
        pi,pc=flat//len(P.CATS),flat%len(P.CATS)
        yi=np.array([P.INTENTS.index(r['intent']) for r in rows]); yc=np.array([P.CATS.index(r['category']) for r in rows])
        # confidence for hybrid gate (temp .35 as prior)
        z=np.where(joint.reshape(len(rows),-1)<-1e8,-1e9,joint.reshape(len(rows),-1)/0.35)
        z-=z.max(1,keepdims=True); pr=np.exp(z); pr/=pr.sum(1,keepdims=True); conf=pr.max(1)
        hyb=0
        for i,r in enumerate(rows):
            hc=P.CATS[pc[i]]; m=LEXMATCH.match(r['text'])
            if m and m['entry']['category_current']!='ambiguous' and conf[i]<0.85:
                hc=m['entry']['category_current']
            hyb+=(P.INTENTS[pi[i]]==r['intent'] and hc==r['category'])
        out[name]={"n":len(rows),"model_acc":round(float(((pi==yi)&(pc==yc)).mean()),4),
                   "hybrid_acc":round(hyb/len(rows),4)}
    return out

def shipped():
    d=np.load(os.path.join(ROOT,'personal_model_v5_int8.npz'))
    return {"intent":(d['intent_Q'].astype(np.float32)*d['intent_scale'],d['intent_b'],d['intent_Q'],d['intent_scale']),
            "category":(d['cat_Q'].astype(np.float32)*d['cat_scale'],d['cat_b'],d['cat_Q'],d['cat_scale'])}

def save(models,path):
    np.savez_compressed(path,intent_Q=models["intent"][2],intent_scale=models["intent"][3],intent_b=models["intent"][1],
        cat_Q=models["category"][2],cat_scale=models["category"][3],cat_b=models["category"][1],
        intents=np.array(P.INTENTS),categories=np.array(P.CATS),dim=np.array(DIM),alpha=np.array(ALPHA))

def main():
    max_chunks=int(os.environ.get('HUGE_CHUNKS','20'))
    # parity
    for t in ["bazar 500 taka","আম্মুর ওষুধ ৪৫০ টাকা","Arif ke bkash e 200 pathailam"]:
        a=P.features(spell_normalize(t),DIM); b=fast_features(spell_normalize(t))
        assert np.array_equal(a[0],b[0]) and np.allclose(a[1],b[1]), t
    print("feature parity OK",flush=True)
    sets=eval_sets(); print("eval sets built",{k:len(v[0]) for k,v in sets.items()},flush=True)
    base={"shipped_v5":evaluate(shipped(),sets)}
    print("shipped",json.dumps(base),flush=True)
    heads={"intent":Head(len(P.INTENTS)),"category":Head(len(P.CATS))}
    li={l:i for i,l in enumerate(P.INTENTS)}; lc={l:i for i,l in enumerate(P.CATS)}
    stages=[]; total=0; t0=time.time()
    eval_at={1,2,3,4,6,8,10,12,16,20}
    for k in range(max_chunks):
        rows=chunk_rows(k); total+=len(rows)
        X=build_X(rows); yi=np.array([li[r['intent']] for r in rows]); yc=np.array([lc[r['category']] for r in rows])
        lr=0.08 if k<4 else 0.05 if k<8 else 0.03 if k<12 else 0.02
        rng=np.random.RandomState(k); order=rng.permutation(len(rows)); losses=[]
        for s in range(0,len(rows),1024):
            idx=order[s:s+1024]
            losses.append(heads['intent'].train_batch(X[idx],yi[idx],lr))
            losses.append(heads['category'].train_batch(X[idx],yc[idx],lr))
        print(f"chunk {k+1} rows={len(rows)} cum={total} lr={lr} loss={np.mean(losses):.4f} "
              f"elapsed={time.time()-t0:.0f}s cache={len(_cache)}",flush=True)
        del X,rows
        if k+1 in eval_at or k+1==max_chunks:
            models={t:h.quantized() for t,h in heads.items()}
            ev=evaluate(models,sets)
            stage={"chunks":k+1,"cum_rows":total,"lr":lr,"elapsed_s":round(time.time()-t0),"eval":ev}
            stages.append(stage); print("STAGE",json.dumps(stage),flush=True)
            save(models,os.path.join(ROOT,f'experiments/outputs/huge_personal_c{k+1}_int8.npz'))
            json.dump({"shipped":base,"stages":stages},
                      open(os.path.join(ROOT,'experiments/outputs/huge_personal_scaling.json'),'w'),indent=1)
    print("DONE",total,flush=True)

if __name__=='__main__': main()
