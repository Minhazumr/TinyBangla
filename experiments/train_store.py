#!/usr/bin/env python3
"""Store-mode head: separate from personal. Mode is an input feature/context;
records never mix across modes. Reuses hashed n-gram logistic regression."""
import json, random, gzip, os
import numpy as np
from experiments.train import features, train, quantize, predict, amount, noise, LANGS, OUT

STORE_INTENTS=["sell","purchase","stock_out","due","payment_received","store_expense","return"]
PRODUCTS={
 "grocery_goods":{"en":["rice 25kg bag","soybean oil carton","sugar sack","flour bag","lentil sack","egg tray"],
  "bn":["চালের বস্তা ২৫ কেজি","সয়াবিন তেলের কার্টন","চিনির বস্তা","আটার বস্তা","ডালের বস্তা","ডিমের ট্রে"],
  "bl":["chaler bosta 25kg","soybean teler carton","chinir bosta","atar bosta","daler bosta","dimer tray"]},
 "clothing":{"en":["shirt dozen","saree bundle","pants lot","t-shirt pack"],
  "bn":["শার্টের ডজন","শাড়ির বান্ডিল","প্যান্টের লট","টি-শার্ট প্যাক"],
  "bl":["shirter dozen","sharir bundle","panter lot","tshirt pack"]},
 "electronics":{"en":["mobile charger box","earphone pack","bulb carton","fan unit"],
  "bn":["মোবাইল চার্জারের বাক্স","ইয়ারফোন প্যাক","বাল্বের কার্টন","ফ্যান"],
  "bl":["mobile charger box","earphone pack","bulber carton","fan"]},
 "medicine":{"en":["paracetamol strip box","vitamin bottle","syrup carton","bandage pack"],
  "bn":["প্যারাসিটামলের বাক্স","ভিটামিনের বোতল","সিরাপের কার্টন","ব্যান্ডেজ প্যাক"],
  "bl":["paracetamol box","vitamin bottle","syrup carton","bandage pack"]},
 "stationery":{"en":["notebook bundle","pen box","paper rim","file pack"],
  "bn":["খাতার বান্ডিল","কলমের বাক্স","কাগজের রিম","ফাইল প্যাক"],
  "bl":["khatar bundle","kolomer box","kagojer rim","file pack"]},
 "hardware":{"en":["nail kg pack","paint gallon","pipe bundle","cement bag"],
  "bn":["পেরেকের প্যাকেট","রঙের গ্যালন","পাইপের বান্ডিল","সিমেন্টের বস্তা"],
  "bl":["pereker packet","ronger gallon","piper bundle","cementer bosta"]},
 "cosmetics":{"en":["soap carton","shampoo bottle pack","cream box","perfume pack"],
  "bn":["সাবানের কার্টন","শ্যাম্পুর প্যাক","ক্রিমের বাক্স","পারফিউম প্যাক"],
  "bl":["sabaner carton","shampoo pack","creamer box","perfume pack"]},
 "general_goods":{"en":["plastic chair","bucket pack","broom bundle","towel dozen"],
  "bn":["প্লাস্টিক চেয়ার","বালতির প্যাক","ঝাড়ুর বান্ডিল","তোয়ালের ডজন"],
  "bl":["plastic chair","baltir pack","jharur bundle","towaler dozen"]},
}
STORE_CATS=list(PRODUCTS)+["shop_rent","staff_salary","transport_cost","utility_bill","other_store"]
CUSTOMERS={"en":["Rahim","Karim","a customer","Hasan store","local buyer"],
 "bn":["রহিম","করিম","একজন ক্রেতা","হাসান স্টোর","স্থানীয় ক্রেতা"],
 "bl":["Rahim","Karim","ekjon kreta","Hasan store","sthanio kreta"]}
SUPPLIERS={"en":["supplier","wholesaler","Dhaka distributor","company agent"],
 "bn":["সরবরাহকারী","পাইকার","ঢাকার ডিস্ট্রিবিউটর","কোম্পানির এজেন্ট"],
 "bl":["sorborahokari","paikar","Dhaka distributor","company agent"]}
QTY={"en":["5 pcs","10 kg","2 carton","12 pcs","3 dozen","20 litre"],
 "bn":["৫ পিস","১০ কেজি","২ কার্টন","১২ পিস","৩ ডজন","২০ লিটার"],
 "bl":["5 pcs","10 kg","2 carton","12 pcs","3 dozen","20 litre"]}

TRAIN_T={
 ("sell","en"):["sold {qty} {item} for {amt}","sale {item} {qty} {amt} taka","{customer} bought {item} {amt}"],
 ("sell","bn"):["{qty} {item} বিক্রি {amt} টাকা","বিক্রি {item} {qty} {amt} টাকা","{customer} {item} নিল {amt} টাকায়"],
 ("sell","bl"):["{qty} {item} bikri {amt} taka","bikri {item} {qty} {amt} taka","{customer} {item} nilo {amt} takay"],
 ("purchase","en"):["bought stock {qty} {item} for {amt} from {supplier}","purchase {item} {qty} {amt}","stock in {item} {amt}"],
 ("purchase","bn"):["{supplier} থেকে {qty} {item} কিনলাম {amt} টাকা","ক্রয় {item} {qty} {amt}","স্টকে ঢুকল {item} {amt} টাকা"],
 ("purchase","bl"):["{supplier} theke {qty} {item} kinlam {amt} taka","kroy {item} {qty} {amt}","stock e dhuklo {item} {amt} taka"],
 ("stock_out","en"):["{qty} {item} damaged","stock out {item} {qty}","{item} expired {qty} loss {amt}"],
 ("stock_out","bn"):["{qty} {item} নষ্ট হয়ে গেছে","স্টক শেষ {item} {qty}","{item} মেয়াদ শেষ {qty} ক্ষতি {amt}"],
 ("stock_out","bl"):["{qty} {item} nosto hoye geche","stock sesh {item} {qty}","{item} meyad sesh {qty} khoti {amt}"],
 ("due","en"):["{customer} due {amt} for {item}","baki {amt} {customer}","{customer} took {item} on credit {amt}"],
 ("due","bn"):["{customer} এর বাকি {amt} টাকা {item}","বাকি {amt} {customer}","{customer} বাকিতে {item} নিল {amt}"],
 ("due","bl"):["{customer} er baki {amt} taka {item}","baki {amt} {customer}","{customer} bakite {item} nilo {amt}"],
 ("payment_received","en"):["{customer} paid due {amt}","received payment {amt} from {customer}","due collected {amt} {customer}"],
 ("payment_received","bn"):["{customer} বাকির {amt} টাকা দিল","{customer} থেকে পেমেন্ট পেলাম {amt}","বাকি আদায় {amt} {customer}"],
 ("payment_received","bl"):["{customer} bakir {amt} taka dilo","{customer} theke payment pelam {amt}","baki aday {amt} {customer}"],
 ("store_expense","en"):["shop expense {item} {amt}","paid {amt} for shop {item}","store cost {item} {amt}"],
 ("store_expense","bn"):["দোকানের খরচ {item} {amt} টাকা","দোকানের {item} বাবদ {amt} দিলাম"],
 ("store_expense","bl"):["dokaner khoroch {item} {amt} taka","dokaner {item} babod {amt} dilam"],
 ("return","en"):["{customer} returned {item} refund {amt}","return {item} {qty} {amt}","supplier return {item} {amt}"],
 ("return","bn"):["{customer} {item} ফেরত দিল {amt} টাকা","ফেরত {item} {qty} {amt}","সরবরাহকারীকে ফেরত {item} {amt}"],
 ("return","bl"):["{customer} {item} ferot dilo {amt} taka","ferot {item} {qty} {amt}","supplier ke ferot {item} {amt}"],
}
TEST_T={
 ("sell","en"):["{item} {qty} sold at {amt}","today sale {amt} {item}"],
 ("sell","bn"):["আজ বিক্রি হলো {item} {amt} টাকা","{item} বিক্রি করে পেলাম {amt}"],
 ("sell","bl"):["aj bikri holo {item} {amt} taka","{item} bikri kore pelam {amt}"],
 ("purchase","en"):["new stock arrived {item} cost {amt}","{supplier} delivered {item} {qty} bill {amt}"],
 ("purchase","bn"):["নতুন মাল এলো {item} দাম {amt}","{supplier} মাল দিল {item} বিল {amt}"],
 ("purchase","bl"):["notun mal elo {item} dam {amt}","{supplier} mal dilo {item} bill {amt}"],
 ("stock_out","en"):["write off {qty} {item} damaged goods","{item} stock finished {qty}"],
 ("stock_out","bn"):["{qty} {item} বাদ দিতে হবে নষ্ট","{item} আর স্টকে নেই {qty}"],
 ("stock_out","bl"):["{qty} {item} bad dite hobe nosto","{item} ar stock e nei {qty}"],
 ("due","en"):["credit sale to {customer} {amt} {item}","{customer} owes {amt}"],
 ("due","bn"):["ধারে বিক্রি {customer} {amt} টাকা","{customer} এর কাছে পাওনা {amt}"],
 ("due","bl"):["dhare bikri {customer} {amt} taka","{customer} er kache paona {amt}"],
 ("payment_received","en"):["collected {amt} from {customer} against due","{customer} cleared {amt} payment"],
 ("payment_received","bn"):["{customer} পাওনা শোধ করল {amt}","আদায় হলো {amt} {customer} থেকে"],
 ("payment_received","bl"):["{customer} paona shodh korlo {amt}","aday holo {amt} {customer} theke"],
 ("store_expense","en"):["store overhead {item} {amt} paid","{amt} spent for the shop {item}"],
 ("store_expense","bn"):["দোকান চালানোর খরচ {item} {amt}","{amt} টাকা দোকানের জন্য {item}"],
 ("store_expense","bl"):["dokan chalanor khoroch {item} {amt}","{amt} taka dokaner jonno {item}"],
 ("return","en"):["goods returned by {customer} {item} {amt}","{item} came back refund {amt}"],
 ("return","bn"):["মাল ফেরত এলো {customer} {item} {amt}","{item} ফিরে এলো টাকা ফেরত {amt}"],
 ("return","bl"):["mal ferot elo {customer} {item} {amt}","{item} fire elo taka ferot {amt}"],
}
EXPENSE_ITEMS={"en":["rent","staff salary","transport","electricity bill","other cost"],
 "bn":["ভাড়া","কর্মচারীর বেতন","পরিবহন","বিদ্যুৎ বিল","অন্য খরচ"],
 "bl":["vara","kormocharir beton","poribohon","biddut bill","onno khoroch"]}
EXPENSE_CATS=["shop_rent","staff_salary","transport_cost","utility_bill","other_store"]

def gen_store(n,templates,seed):
    random.seed(seed); rows=[]
    for lang in LANGS:
        for intent in STORE_INTENTS:
            for _ in range(n):
                if intent=="store_expense":
                    ci=random.randrange(len(EXPENSE_CATS)); cat=EXPENSE_CATS[ci]
                    item=EXPENSE_ITEMS[lang][ci]
                else:
                    cat=random.choice(list(PRODUCTS)); item=random.choice(PRODUCTS[cat][lang])
                t=random.choice(templates[(intent,lang)])
                s=t.format(amt=amount(lang),item=item,qty=random.choice(QTY[lang]),
                           customer=random.choice(CUSTOMERS[lang]),supplier=random.choice(SUPPLIERS[lang]))
                rows.append({"text":"[MODE=STORE] "+noise(s,lang),"lang":lang,"mode":"store",
                             "intent":intent,"category":cat})
    random.shuffle(rows); return rows

def main():
    train_rows=gen_store(1600,TRAIN_T,123)  # 1600*3*7=33600
    test_rows=gen_store(450,TEST_T,999)     # 9450
    for name,rows in [("store_train",train_rows),("store_test",test_rows)]:
        with gzip.open(os.path.join(OUT,f"{name}.jsonl.gz"),"wt",encoding="utf-8") as f:
            for r in rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")
    out={}
    for dim in (98304,):
        models={}
        for task,labels in [("intent",STORE_INTENTS),("category",STORE_CATS)]:
            rows=[{**r,"label":r[task]} for r in train_rows]
            W,b=train(rows,labels,dim); Q,scale=quantize(W)
            models[task]=(Q.astype(np.float32)*scale,b,Q,scale)
        compat=np.full((len(STORE_INTENTS),len(STORE_CATS)),-1e9,np.float32)
        for ci,c in enumerate(STORE_CATS):
            allowed=[0,1,2,3,4,6] if c in PRODUCTS else [5]
            for ii in allowed: compat[ii,ci]=0
        def scores(task):
            W,b=models[task][0],models[task][1]; out=[]
            for r in test_rows:
                ids,vals=features(r["text"],dim); sc=W[:,ids]@vals+b
                sc=sc-sc.max(); out.append(sc-np.log(np.exp(sc).sum()))
            return np.array(out)
        joint=scores("intent")[:,:,None]+scores("category")[:,None,:]+compat[None]
        flat=np.argmax(joint.reshape(len(test_rows),-1),axis=1)
        pi=flat//len(STORE_CATS); pc=flat%len(STORE_CATS)
        yi=np.array([STORE_INTENTS.index(r["intent"]) for r in test_rows])
        yc=np.array([STORE_CATS.index(r["category"]) for r in test_rows])
        size=sum(models[t][2].nbytes+models[t][3].nbytes+models[t][1].nbytes for t in models)
        res={"dim":dim,"store_head_bytes_int8":int(size),
             "intent_acc":float((pi==yi).mean()),"category_acc":float((pc==yc).mean()),
             "combined_acc":float(((pi==yi)&(pc==yc)).mean()),"per_lang":{}}
        for lang in LANGS:
            m=np.array([r["lang"]==lang for r in test_rows])
            res["per_lang"][lang]={"intent":float((pi[m]==yi[m]).mean()),
              "category":float((pc[m]==yc[m]).mean()),
              "combined":float(((pi[m]==yi[m])&(pc[m]==yc[m])).mean())}
        out[str(dim)]=res; print(json.dumps(res,indent=1))
        if dim==98304:
            np.savez_compressed(os.path.join(OUT,"store_model_int8.npz"),
              intent_Q=models["intent"][2],intent_scale=models["intent"][3],intent_b=models["intent"][1],
              cat_Q=models["category"][2],cat_scale=models["category"][3],cat_b=models["category"][1],
              intents=np.array(STORE_INTENTS),categories=np.array(STORE_CATS),dim=np.array(dim))
            conf=[{**r,"pred_intent":STORE_INTENTS[a],"pred_category":STORE_CATS[c]}
                  for r,a,c in zip(test_rows,pi,pc) if STORE_INTENTS[a]!=r["intent"] or STORE_CATS[c]!=r["category"]]
            json.dump(conf[:60],open(os.path.join(OUT,"store_confusions.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=1)
            out["confusion_count"]=len(conf)
    out["train_size"]=len(train_rows); out["test_size"]=len(test_rows)
    out["store_model_file_bytes"]=os.path.getsize(os.path.join(OUT,"store_model_int8.npz"))
    json.dump(out,open(os.path.join(OUT,"store_results.json"),"w"),indent=1)
    print("store model file",out["store_model_file_bytes"])

if __name__=="__main__": main()
