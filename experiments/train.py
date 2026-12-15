#!/usr/bin/env python3
"""Tiny trilingual transaction classifier prototype.
Hashed char+word n-gram logistic regression (pure numpy), int8 quantized.
Dataset: synthetic templates; test split by template family (unseen phrasing).
"""
import json, random, re, hashlib, gzip, os, itertools
import numpy as np

random.seed(42); np.random.seed(42)
# Archived under experiments/; outputs still land in the repo root.
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# category -> {lang: items}
LEX = {
 "groceries": {"en":["rice","vegetables","fish","meat","eggs","milk","oil","groceries","potato","onion","flour","sugar"],
   "bn":["চাল","সবজি","মাছ","মাংস","ডিম","দুধ","তেল","বাজার","আলু","পেঁয়াজ","আটা","চিনি"],
   "bl":["chal","sobji","mach","mangsho","dim","dudh","tel","bazar","alu","peyaj","ata","chini"]},
 "dining": {"en":["lunch","dinner","breakfast","tea","coffee","restaurant","biryani","burger","snacks","fuchka"],
   "bn":["দুপুরের খাবার","রাতের খাবার","নাস্তা","চা","কফি","রেস্টুরেন্ট","বিরিয়ানি","বার্গার","স্ন্যাকস","ফুচকা"],
   "bl":["dupurer khabar","rater khabar","nasta","cha","coffee","restaurant","biryani","burger","snacks","fuchka"]},
 "transport": {"en":["rickshaw","bus fare","cng","uber","pathao","train ticket","fuel","petrol","boat fare","metro"],
   "bn":["রিকশা","বাস ভাড়া","সিএনজি","উবার","পাঠাও","ট্রেনের টিকিট","জ্বালানি","পেট্রোল","নৌকা ভাড়া","মেট্রো"],
   "bl":["rickshaw","bus vara","cng","uber","pathao","train ticket","jalani","petrol","nouka vara","metro"]},
 "bills": {"en":["electricity bill","internet bill","mobile recharge","gas bill","water bill","wifi bill","phone bill"],
   "bn":["বিদ্যুৎ বিল","ইন্টারনেট বিল","মোবাইল রিচার্জ","গ্যাস বিল","পানির বিল","ওয়াইফাই বিল","ফোন বিল"],
   "bl":["biddut bill","internet bill","mobile recharge","gas bill","panir bill","wifi bill","phone bill"]},
 "rent": {"en":["house rent","room rent","flat rent","shop rent","office rent"],
   "bn":["বাসা ভাড়া","রুম ভাড়া","ফ্ল্যাট ভাড়া","দোকান ভাড়া","অফিস ভাড়া"],
   "bl":["basa vara","room vara","flat vara","dokan vara","office vara"]},
 "health": {"en":["medicine","doctor visit","hospital","pharmacy","blood test","dental"],
   "bn":["ওষুধ","ডাক্তার","হাসপাতাল","ফার্মেসি","রক্ত পরীক্ষা","দাঁতের চিকিৎসা"],
   "bl":["oshudh","doctor","hospital","pharmacy","rokto porikkha","dater chikitsa"]},
 "education": {"en":["tuition fee","books","course fee","exam fee","school fee","stationery"],
   "bn":["টিউশন ফি","বই","কোর্স ফি","পরীক্ষার ফি","স্কুল ফি","খাতা কলম"],
   "bl":["tuition fee","boi","course fee","porikkhar fee","school fee","khata kolom"]},
 "shopping": {"en":["shirt","shoes","dress","pants","bag","watch","phone cover","cosmetics"],
   "bn":["শার্ট","জুতা","পোশাক","প্যান্ট","ব্যাগ","ঘড়ি","ফোন কভার","কসমেটিকস"],
   "bl":["shirt","juta","poshak","pant","bag","ghori","phone cover","cosmetics"]},
 "entertainment": {"en":["movie ticket","game","concert","netflix","spotify","picnic"],
   "bn":["সিনেমার টিকিট","গেম","কনসার্ট","নেটফ্লিক্স","স্পটিফাই","পিকনিক"],
   "bl":["cinemar ticket","game","concert","netflix","spotify","picnic"]},
 "salary": {"en":["salary","monthly pay","wages","bonus"],
   "bn":["বেতন","মাসিক বেতন","মজুরি","বোনাস"],
   "bl":["beton","masik beton","mojuri","bonus"]},
 "business_income": {"en":["freelance payment","client payment","shop sales","business income","project payment"],
   "bn":["ফ্রিল্যান্স পেমেন্ট","ক্লায়েন্ট পেমেন্ট","দোকানের বিক্রি","ব্যবসার আয়","প্রজেক্ট পেমেন্ট"],
   "bl":["freelance payment","client payment","dokaner bikri","bebshar ay","project payment"]},
 "remittance": {"en":["remittance","money from abroad","brother sent money","father sent money"],
   "bn":["রেমিট্যান্স","বিদেশ থেকে টাকা","ভাই টাকা পাঠিয়েছে","বাবা টাকা পাঠিয়েছে"],
   "bl":["remittance","bidesh theke taka","vai taka pathiyeche","baba taka pathiyeche"]},
 "gift": {"en":["gift money","eid salami","birthday gift"],
   "bn":["উপহারের টাকা","ঈদ সালামি","জন্মদিনের উপহার"],
   "bl":["upoharer taka","eid salami","jonmodiner upohar"]},
 "refund": {"en":["refund","money back","cashback"],
   "bn":["রিফান্ড","টাকা ফেরত","ক্যাশব্যাক"],
   "bl":["refund","taka ferot","cashback"]},
}
EXP_CATS = ["groceries","dining","transport","bills","rent","health","education","shopping","entertainment"]
INC_CATS = ["salary","business_income","remittance","gift","refund"]
CATS = EXP_CATS + INC_CATS + ["transfer","balance_query","spending_query"]
INTENTS = ["expense","income","transfer","query"]
LANGS = ["en","bn","bl"]
ACCOUNTS = {"en":["cash","bank","bkash","nagad","rocket"],"bn":["নগদ","ব্যাংক","বিকাশ","নগদ একাউন্ট","রকেট"],
            "bl":["cash","bank","bkash","nagad","rocket"]}
PEOPLE = {"en":["Rahim","Karim","mother","father","brother","friend","landlord"],
          "bn":["রহিম","করিম","মা","বাবা","ভাই","বন্ধু","বাড়িওয়ালা"],
          "bl":["Rahim","Karim","ma","baba","vai","bondhu","bariwala"]}
BN_DIGITS = str.maketrans("0123456789","০১২৩৪৫৬৭৮৯")

def amount(lang):
    a = random.choice([20,30,40,50,60,80,100,120,150,200,250,300,400,450,500,600,750,800,1000,1200,1500,2000,2500,3000,5000,8000,10000,15000,20000,25000,30000,50000])
    s = f"{a:,}" if random.random()<0.2 and a>=1000 else str(a)
    if lang=="bn" and random.random()<0.7: s = s.translate(BN_DIGITS)
    return s

# template families: train vs test disjoint phrasing
TRAIN_T = {
 ("expense","en"):["spent {amt} on {item}","paid {amt} for {item}","{item} cost {amt}","bought {item} for {amt}","{amt} for {item} today"],
 ("expense","bn"):["{item} {amt} টাকা খরচ","{item} কিনলাম {amt} টাকায়","{amt} টাকা {item} এ দিলাম","আজ {item} {amt} টাকা"],
 ("expense","bl"):["{item} {amt} taka khoroch","{item} kinlam {amt} takay","{amt} taka {item} e dilam","ajke {item} {amt} taka"],
 ("income","en"):["received {amt} {item}","{item} {amt} received","got {amt} from {item}","{amt} {item} came in"],
 ("income","bn"):["{item} {amt} টাকা পেলাম","{amt} টাকা {item} পেয়েছি","{item} থেকে {amt} টাকা এলো"],
 ("income","bl"):["{item} {amt} taka pelam","{amt} taka {item} peyechi","{item} theke {amt} taka elo"],
 ("transfer","en"):["sent {amt} to {person}","transferred {amt} to {person}","{amt} sent to {person} via {acc}"],
 ("transfer","bn"):["{person} কে {amt} টাকা পাঠালাম","{amt} টাকা {person} কে পাঠিয়েছি","{acc} এ {person} কে {amt}"],
 ("transfer","bl"):["{person} ke {amt} taka pathalam","{amt} taka {person} ke pathiyechi","{acc} e {person} ke {amt}"],
 ("query","en"):["what is my {acc} balance","how much did I spend this month","show my balance","total expense this week"],
 ("query","bn"):["আমার {acc} ব্যালেন্স কত","এই মাসে খরচ কত","ব্যালেন্স দেখাও","এই সপ্তাহে মোট খরচ কত"],
 ("query","bl"):["amar {acc} balance koto","ei mase khoroch koto","balance dekhao","ei soptahe mot khoroch koto"],
}
TEST_T = {
 ("expense","en"):["{amt} taka gone for {item}","expense {amt} {item}","just paid for {item} {amt} tk","{item} took {amt} from me"],
 ("expense","bn"):["{item} বাবদ {amt} টাকা গেল","আজ {item} এ {amt} খরচ হলো","{item} এর জন্য {amt} টাকা লাগলো"],
 ("expense","bl"):["{item} babod {amt} taka gelo","ajke {item} e {amt} khoroch holo","{item} er jonno {amt} taka laglo"],
 ("income","en"):["{amt} credited as {item}","income {amt} {item}","{item} brought in {amt}"],
 ("income","bn"):["{item} হিসেবে {amt} টাকা জমা হলো","আয় {amt} টাকা {item}","{item} থেকে আয় {amt}"],
 ("income","bl"):["{item} hisebe {amt} taka joma holo","ay {amt} taka {item}","{item} theke ay {amt}"],
 ("transfer","en"):["{amt} transferred over to {person}","please note {amt} to {person}","{person} got {amt} from me"],
 ("transfer","bn"):["{person} এর কাছে {amt} টাকা পাঠানো হলো","{amt} টাকা গেল {person} এর কাছে"],
 ("transfer","bl"):["{person} er kache {amt} taka pathano holo","{amt} taka gelo {person} er kache"],
 ("query","en"):["balance in {acc} please","monthly spending total","how much balance do I have"],
 ("query","bn"):["{acc} এ কত টাকা আছে","মাসিক খরচের হিসাব দাও","আমার কাছে কত ব্যালেন্স আছে"],
 ("query","bl"):["{acc} e koto taka ache","masik khorocher hisab dao","amar kache koto balance ache"],
}

def noise(s, lang):
    if random.random()<0.12: s = s + random.choice([".","!"," ajke"," today"," please"])
    if lang=="bl":
        for a,b in [("khoroch","khoroc"),("taka","tk"),("kinlam","kinlm"),("pathalam","pathalm"),("balance","balence"),("koto","kto")]:
            if random.random()<0.25: s=s.replace(a,b)
    if random.random()<0.08: # drop a vowel in a latin word
        words=s.split(); i=random.randrange(len(words))
        words[i]=re.sub(r'[aeiou](?=[a-z]{2,})','',words[i],count=1); s=" ".join(words)
    if random.random()<0.1: s=s.lower()
    return s

def gen(n_per_lang_intent, templates, seed):
    random.seed(seed); rows=[]
    for lang in LANGS:
        for intent in INTENTS:
            for _ in range(n_per_lang_intent):
                if intent=="expense": cat=random.choice(EXP_CATS)
                elif intent=="income": cat=random.choice(INC_CATS)
                elif intent=="transfer": cat="transfer"
                else: cat=random.choice(["balance_query","spending_query"])
                item=""
                if cat in LEX:
                    il = lang
                    if random.random()<0.15: il=random.choice(LANGS)  # mixed language
                    item=random.choice(LEX[cat][il])
                t=random.choice(templates[(intent,lang)])
                if templates is TRAIN_T and random.random()<0.45:
                    generic={
                     ("expense","en"):["{item} {amt}","{amt} {item}","today {item} {amt}","{item} payment {amt}"],
                     ("expense","bn"):["{item} {amt}","{amt} টাকা {item}","আজকে {item} {amt}"],
                     ("expense","bl"):["{item} {amt}","{amt} taka {item}","ajke {item} {amt}"],
                     ("income","en"):["{item} {amt}","{amt} {item}","today {item} {amt}"],
                     ("income","bn"):["{item} {amt}","{amt} টাকা {item}","আজকে {item} {amt}"],
                     ("income","bl"):["{item} {amt}","{amt} taka {item}","ajke {item} {amt}"],
                     ("transfer","en"):["{person} {amt}","{amt} to {person}","{person} {acc} {amt}"],
                     ("transfer","bn"):["{person} {amt}","{amt} টাকা {person}","{person} {acc} {amt}"],
                     ("transfer","bl"):["{person} {amt}","{amt} taka {person}","{person} {acc} {amt}"],
                     ("query","en"):["{acc} balance","balance {acc}","monthly expense total"],
                     ("query","bn"):["{acc} ব্যালেন্স","ব্যালেন্স {acc}","মাসের খরচ মোট"],
                     ("query","bl"):["{acc} balance","balance {acc}","maser khoroch mot"]}
                    t=random.choice(generic[(intent,lang)])
                # query category consistency: balance vs spending templates contain cues; keep label by cue
                s=t.format(amt=amount(lang), item=item,
                           person=random.choice(PEOPLE[lang]), acc=random.choice(ACCOUNTS[lang]))
                if intent=="query":
                    cat = "spending_query" if any(k in s for k in ["spend","expense","খরচ","khoroch","spending"]) else "balance_query"
                if intent in ("expense","income") and random.random()<0.25:
                    s += random.choice([" via "," from "," "])+random.choice(ACCOUNTS[lang])
                rows.append({"text":noise(s,lang),"lang":lang,"intent":intent,"category":cat})
    random.shuffle(rows); return rows

def features(text, dim):
    s=" "+re.sub(r'\s+',' ',text.lower().strip())+" "
    s=re.sub(r'[0-9০-৯,]+','#',s)  # amount -> placeholder (rules guard amount)
    feats=[]
    for n in (2,3,4,5,6):
        for i in range(len(s)-n+1):
            feats.append(s[i:i+n])
    words=s.split()
    feats+=words+[words[i]+" "+words[i+1] for i in range(len(words)-1)]
    idx={}
    for f in feats:
        h=int(hashlib.md5(f.encode()).hexdigest()[:8],16)%dim
        idx[h]=idx.get(h,0)+1.0
    ids=np.array(sorted(idx),dtype=np.int64)
    vals=np.array([idx[i] for i in ids],dtype=np.float32)
    vals/=np.linalg.norm(vals)
    return ids,vals

def train(rows, labels, dim, epochs=25, lr=0.6, l2=3e-4):
    from scipy import sparse
    from scipy.optimize import minimize
    li={l:i for i,l in enumerate(labels)}
    X=[features(r["text"],dim) for r in rows]
    y=np.array([li[r["label"]] for r in rows]); C=len(labels); N=len(rows)
    indptr=[0]; indices=[]; data=[]
    for ids,vals in X:
        indices.extend(ids.tolist()); data.extend(vals.tolist()); indptr.append(len(indices))
    Xs=sparse.csr_matrix((np.array(data,np.float32),np.array(indices),np.array(indptr)),shape=(N,dim))
    Y=np.zeros((N,C),np.float32); Y[np.arange(N),y]=1
    def fg(w):
        W=w[:-C].reshape(C,dim); b=w[-C:]
        S=Xs@W.T+b; S-=S.max(1,keepdims=True)
        P=np.exp(S); P/=P.sum(1,keepdims=True)
        loss=-np.log(P[np.arange(N),y]+1e-12).mean()+l2*np.sum(W*W)
        G=(P-Y)/N
        gW=(Xs.T@G).T+2*l2*W; gb=G.sum(0)
        return loss, np.concatenate([gW.ravel(),gb]).astype(np.float64)
    res=minimize(fg,np.zeros(C*dim+C),jac=True,method="L-BFGS-B",
                 options={"maxiter":400,"ftol":1e-12})
    W=res.x[:-C].reshape(C,dim).astype(np.float32); b=res.x[-C:].astype(np.float32)
    return W,b

def quantize(W):
    scale=np.abs(W).max(axis=1,keepdims=True)/127.0; scale[scale==0]=1
    Q=np.round(W/scale).astype(np.int8)
    return Q,scale.astype(np.float32)

def predict(W,b,rows,dim):
    out=[]
    for r in rows:
        ids,vals=features(r["text"],dim)
        out.append(int(np.argmax(W[:,ids]@vals+b)))
    return np.array(out)

def main():
    train_rows=gen(2200,TRAIN_T,42)   # 2200*3*4=26400
    test_rows=gen(600,TEST_T,777)     # 7200
    for name,rows in [("train",train_rows),("test",test_rows)]:
        with gzip.open(os.path.join(OUT,f"{name}.jsonl.gz"),"wt",encoding="utf-8") as f:
            for r in rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")
    results={}
    for dim in (131072,):
        models={}
        for task,labels in [("intent",INTENTS),("category",CATS)]:
            rows=[{**r,"label":r[task]} for r in train_rows]
            W,b=train(rows,labels,dim)
            Q,scale=quantize(W); Wq=Q.astype(np.float32)*scale
            models[task]=(Wq,b,Q,scale)
        pred={t:predict(models[t][0],models[t][1],test_rows,dim) for t in models}
        # joint decoding with intent<->category compatibility (system design)
        compat=np.full((len(INTENTS),len(CATS)),-1e9,np.float32)
        for ci,c in enumerate(CATS):
            ii=0 if c in EXP_CATS else 1 if c in INC_CATS else 2 if c=="transfer" else 3
            compat[ii,ci]=0
        def scores(task):
            W,b=models[task][0],models[task][1]; out=[]
            for r in test_rows:
                ids,vals=features(r["text"],dim); sc=W[:,ids]@vals+b
                sc=sc-sc.max(); out.append(sc-np.log(np.exp(sc).sum()))
            return np.array(out)
        joint=scores("intent")[:,:,None]+scores("category")[:,None,:]+compat[None]
        flat=np.argmax(joint.reshape(len(test_rows),-1),axis=1)
        pred["intent"]=flat//len(CATS); pred["category"]=flat%len(CATS)
        yi=np.array([INTENTS.index(r["intent"]) for r in test_rows])
        yc=np.array([CATS.index(r["category"]) for r in test_rows])
        size=sum(models[t][2].nbytes+models[t][3].nbytes+models[t][1].nbytes for t in models)
        res={"dim":dim,"model_bytes_int8":int(size),
             "intent_acc":float((pred["intent"]==yi).mean()),
             "category_acc":float((pred["category"]==yc).mean()),
             "combined_acc":float(((pred["intent"]==yi)&(pred["category"]==yc)).mean()),
             "per_lang":{}}
        for lang in LANGS:
            m=np.array([r["lang"]==lang for r in test_rows])
            res["per_lang"][lang]={"intent":float((pred["intent"][m]==yi[m]).mean()),
              "category":float((pred["category"][m]==yc[m]).mean()),
              "combined":float(((pred["intent"][m]==yi[m])&(pred["category"][m]==yc[m])).mean())}
        results[str(dim)]=res
        print(json.dumps(res,indent=1))
        if dim==131072:  # chosen: save weights + confusion examples
            np.savez_compressed(os.path.join(OUT,"model_int8.npz"),
                intent_Q=models["intent"][2],intent_scale=models["intent"][3],intent_b=models["intent"][1],
                cat_Q=models["category"][2],cat_scale=models["category"][3],cat_b=models["category"][1],
                intents=np.array(INTENTS),categories=np.array(CATS),dim=np.array(dim))
            conf=[]
            for r,pi,pc in zip(test_rows,pred["intent"],pred["category"]):
                if INTENTS[pi]!=r["intent"] or CATS[pc]!=r["category"]:
                    conf.append({**r,"pred_intent":INTENTS[pi],"pred_category":CATS[pc]})
            with open(os.path.join(OUT,"confusions.json"),"w",encoding="utf-8") as f:
                json.dump(conf[:60],f,ensure_ascii=False,indent=1)
            results["confusion_count"]=len(conf)
    results["train_size"]=len(train_rows); results["test_size"]=len(test_rows)
    results["model_file_bytes"]=os.path.getsize(os.path.join(OUT,"model_int8.npz"))
    with open(os.path.join(OUT,"results.json"),"w") as f: json.dump(results,f,indent=1)
    print("saved model bytes",results["model_file_bytes"])

if __name__=="__main__": main()
