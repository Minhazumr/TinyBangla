#!/usr/bin/env python3
"""Extract BASE LocalNlpDictionary as teacher lexicon for TinyBangla.
Selective override only when model conf<0.85 (existing policy)."""
import gzip, json, re, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'experiments'))
import numpy as np
import train as P
from lexicon.matcher import Lexicon, normalize

BASE = os.path.expanduser('~/workspace/base-live/app/src/main/java/com/example/data/ai/LocalNlpDictionary.kt')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MAP = {  # (root, sub) -> TinyBangla personal category; None = skip (no schema fit)
 ('Food & Dining','Groceries'):'groceries', ('Food & Dining','Cafe & Tea'):'dining',
 ('Food & Dining','Snacks & Fast Food'):'dining', ('Food & Dining','Sweets & Desserts'):'dining',
 ('Food & Dining','Fast Food'):'dining', ('Food & Dining','Dining'):'dining',
 ('Transportation',None):'transport', ('Health & Medical',None):'health',
 ('Utilities & Bills','Rent'):'rent', ('Utilities & Bills',None):'bills',
 ('Shopping',None):'shopping', ('Education',None):'education',
 ('Entertainment',None):'entertainment', ('Travel & Lodging',None):'entertainment',
 ('Personal Care',None):'shopping', ('Salary & Income',None):'salary',
}
def cat(root, sub):
    return MAP.get((root,sub), MAP.get((root,None)))

def extract():
    src = open(BASE, encoding='utf-8').read()
    items = re.findall(r'NlpDictionaryItem\("([^"]*)",\s*"([^"]*)",\s*"([^"]*)",\s*"([^"]*)",\s*"([^"]*)"\)', src)
    entries, skipped = [], {}
    seen = {}
    for en,bn,bl,root,sub in items:
        c = cat(root,sub)
        if not c:
            skipped[root+'/'+sub] = skipped.get(root+'/'+sub,0)+1; continue
        variants = sorted({v for v in (bn, bl) if v and len(v)>2})  # Bangla/Banglish only; generic English breaks dev
        # ambiguity: same variant mapping to different category -> drop variant later
        entries.append({"canonical":bl or en.lower(),"category_proposed":c,"category_current":c,
                        "subcategory":sub,"variants":variants,"source":"BASE LocalNlpDictionary"})
    # drop ambiguous variants
    var_cat = {}
    for e in entries:
        for v in e['variants']:
            var_cat.setdefault(normalize(v), set()).add(e['category_current'])
    amb = {v for v,cs in var_cat.items() if len(cs)>1}
    for e in entries:
        e['variants'] = [v for v in e['variants'] if normalize(v) not in amb]
    entries = [e for e in entries if e['variants']]
    return items, entries, skipped, amb

class Model:
    def __init__(self):
        d = np.load(os.path.join(ROOT,'personal_model_v5_int8.npz'))
        self.dim=int(d['dim']); self.intents=list(d['intents']); self.cats=list(d['categories'])
        self.Wi=d['intent_Q'].astype(np.float32)*d['intent_scale']; self.bi=d['intent_b']
        self.Wc=d['cat_Q'].astype(np.float32)*d['cat_scale']; self.bc=d['cat_b']
        compat=np.full((len(self.intents),len(self.cats)),-1e9,np.float32)
        for ci,c in enumerate(self.cats):
            compat[0 if c in P.EXP_CATS else 1 if c in P.INC_CATS else 2 if c=='transfer' else 3,ci]=0
        self.compat=compat
    def predict(self,text):
        # v5 spelling normalize: reuse train_v5 if available
        try:
            from spelling.normalize import normalize as _sn; text=_sn(text)
        except Exception: pass
        from train_v3 import features_v3; ids,vals=features_v3(text,self.dim)
        def logp(W,b):
            sc=W[:,ids]@vals+b; sc=sc-sc.max(); return sc-np.log(np.exp(sc).sum())
        joint=0.8*logp(self.Wi,self.bi)[:,None]+logp(self.Wc,self.bc)[None,:]+self.compat
        flat=joint.ravel(); z=np.where(flat<-1e8,-1e9,flat/0.35); pr=np.exp(z-z.max()); pr/=pr.sum(); k=int(np.argmax(flat))
        return self.intents[k//len(self.cats)], self.cats[k%len(self.cats)], float(pr[k])

def evaluate(rows, lex, model, thresh=0.85):
    stats=dict(n=0,model=0,hybrid=0,overrides=0,fix=0,break_=0)
    for r in rows:
        pi,pc,conf=model.predict(r['text'])
        hc,hi=pc,pi
        m=lex.match(r['text']) if lex else None
        if m and m['entry']['category_current']!='ambiguous' and conf<thresh:
            hc=m['entry']['category_current']
            if hc!=pc:
                stats['overrides']+=1
                if hc==r['category'] and pc!=r['category']: stats['fix']+=1
                if hc!=r['category'] and pc==r['category']: stats['break_']+=1
            # expense categories imply expense intent only if model intent expense/income ambiguous? keep model intent
        stats['n']+=1
        stats['model']+= (pi==r['intent'] and pc==r['category'])
        stats['hybrid']+= (pi==r['intent'] and hc==r['category'])
    n=stats['n']
    return {**stats,'model_acc':round(stats['model']/n,4),'hybrid_acc':round(stats['hybrid']/n,4)}

def main():
    items, base_entries, skipped, amb = extract()
    existing = json.load(open(os.path.join(ROOT,'lexicon/lexicon.json'),encoding='utf-8'))['entries']
    # merged: existing wins on variant collision (Lexicon setdefault order)
    merged = existing + base_entries
    model=Model()
    dev=[json.loads(l) for l in gzip.open(os.path.join(ROOT,'exp_devset/dev.jsonl.gz'),'rt',encoding='utf-8')]
    personal=[r for r in dev if r['mode']=='personal' and r.get('slice')=='main']
    golden=[]
    gpath=os.path.expanduser('~/workspace/base-live/app/src/test/resources/parser_golden/golden.jsonl')
    gmap={'groceries':'groceries','transport':'transport','salary':'salary','transfer':'transfer','rent':'rent','mobile':'bills','food':'dining','health':'health','freelance':'business_income','utilities':'bills','education':'education','clothing':'shopping'}
    gint={'expense':'expense','income':'income','transfer':'transfer'}
    for l in open(gpath,encoding='utf-8'):
        g=json.loads(l)
        if g['category_hint'] in gmap and g['type'] in gint:
            golden.append({'text':g['input'],'intent':gint[g['type']],'category':gmap[g['category_hint']]})
    exv={normalize(v) for e in existing for v in e['variants']}
    probe=[{'text':f"{v} 500 taka",'intent':'expense','category':e['category_current']}
           for e in base_entries for v in e['variants'] if normalize(v) not in exv]
    out={'novel_probe':{'n':len(probe),'existing_lexicon':evaluate(probe,Lexicon(existing),model),
                        'merged':evaluate(probe,Lexicon(merged),model)},
         'base_items':len(items),'base_entries_mapped':len(base_entries),'skipped':skipped,
         'ambiguous_variants_dropped':len(amb),'existing_entries':len(existing),
         'dev_personal':{'existing_lexicon':evaluate(personal,Lexicon(existing),model),
                         'base_teacher':evaluate(personal,Lexicon(base_entries),model),
                         'merged':evaluate(personal,Lexicon(merged),model)},
         'base_golden':{'n':len(golden),'existing_lexicon':evaluate(golden,Lexicon(existing),model),
                        'merged':evaluate(golden,Lexicon(merged),model)}}
    # write teacher lexicon candidate (not shipped lexicon.json)
    with open(os.path.join(ROOT,'lexicon/base_teacher_lexicon.json'),'w',encoding='utf-8') as f:
        json.dump({'version':'candidate','source':'BASE LocalNlpDictionary.kt (owner-authorized extraction)','entries':base_entries},f,ensure_ascii=False,indent=1)
    with open(os.path.join(ROOT,'docs/BASE-TEACHER.md'),'w',encoding='utf-8') as f:
        f.write('# BASE parser teacher\n\nOwner-authorized extraction from BASE `LocalNlpDictionary.kt` '
                f'({len(items)} items, {len(base_entries)} mapped entries; ambiguous variants dropped: {len(amb)}; '
                f'skipped no-schema-fit: {skipped}). Candidate: `lexicon/base_teacher_lexicon.json`. '
                'Selective override conf<0.85 only; model intent unchanged; parser remains amount/date guardrail.\n\n'
                '```json\n'+json.dumps(out,ensure_ascii=False,indent=1)+'\n```\n')
    print(json.dumps(out,ensure_ascii=False,indent=1))

if __name__=='__main__': main()
