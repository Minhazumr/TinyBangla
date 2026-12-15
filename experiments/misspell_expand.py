#!/usr/bin/env python3
"""Expand common Banglish+Bangla misspellings (owner order 2026-12-15).

Two candidate artifacts (not merged into shipped lexicon/normalisation,
pending Gemini/critic review, same gate as BASE teacher):
  A) lexicon/misspellings.json   - category entries (existing + BASE teacher)
     with systematically generated misspelled variants, ambiguity-filtered.
  B) spelling/misspell_map.json  - variant -> canonical for common
     transaction words (verbs/time/money/accounts/store terms) that carry
     no category, for normalisation/augmentation use.

Transforms (single-edit, attested-style):
  Banglish: sh/s ch/c kh/k gh/g bh/b th/t dh/d jh/j ph/f z/j v/b, ee/i oo/u
    aa/a, final y/i, h-drop, interior vowel-drop, consonant doubling,
    final-e drop/add, -lam/-lum, -chi/-ci, skeleton abbreviation (len>=5).
  Bangla: ি/ী ু/ূ ে/ৈ ো/ৌ ই/ঈ উ/ঊ এ/ঐ ও/ঔ, ঁ/ং, য়/য, ড়/র, ঢ়/র,
    শ/ষ/স, ণ/ন, ট/ত, ড/দ, nukta drop, hasant (্) drop = conjunct break,
    া/ি matra drop.
Held OUT of expansion (probe-only, honest generalisation check):
  adjacent-letter swap and single-letter deletion.

Filters: variant mapping to >1 category dropped; variant colliding with an
existing variant/canonical of another category dropped; stoplist dropped;
cap 60 generated variants/entry. Selective override conf<0.85 unchanged.
"""
import gzip, json, os, re, sys, unicodedata
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'experiments'))
sys.path.insert(0, os.path.join(ROOT, 'spelling'))
from lexicon.matcher import Lexicon, normalize          # noqa: E402
from base_teacher import Model, evaluate                 # noqa: E402
from noise import apply_noise                            # noqa: E402

STOP = {'taka','tk','aj','kal','e','er','ke','te','theke','jonno','ache','holo',
        'amar','ami','tumi','se','eta','ota','ki','na','ha','bhalo','valo',
        'টাকা','আজ','কাল','আছে','হলো','আমার','এ','এর','কে','থেকে','জন্য'}
LATIN_SUBS = [('sh','s'),('ch','c'),('kh','k'),('gh','g'),('bh','b'),('bh','v'),
              ('th','t'),('dh','d'),('jh','j'),('ph','f'),('z','j'),('v','b'),
              ('ee','i'),('oo','u'),('aa','a'),('ai','ay'),('oi','oy')]
BN_SUBS = [('ী','ি'),('ি','ী'),('ূ','ু'),('ু','ূ'),('ৈ','ে'),('ে','ৈ'),
           ('ৌ','ো'),('ো','ৌ'),('ঈ','ই'),('ঊ','উ'),('ঐ','এ'),('ঔ','ও'),
           ('ঁ','ং'),('ং','ঁ'),('য়','য'),('ড়','র'),('ঢ়','র'),('শ','স'),
           ('ষ','স'),('স','শ'),('ণ','ন'),('ট','ত'),('ড','দ'),('়',''),
           ('্',''),('া',''),('ি','')]

def latin_variants(w):
    out = set()
    for a, b in LATIN_SUBS:
        i = 0
        while True:
            j = w.find(a, i)
            if j < 0: break
            out.add(w[:j] + b + w[j+len(a):]); i = j + 1
    if w.endswith('y'): out.add(w[:-1] + 'i')
    if w.endswith('i'): out.add(w[:-1] + 'y')
    if w.endswith('e') and len(w) > 3: out.add(w[:-1])
    elif len(w) >= 4: out.add(w + 'e')
    for i, c in enumerate(w):
        if c == 'h' and i > 0: out.add(w[:i] + w[i+1:])
        if c in 'aeiou' and 0 < i < len(w) - 1 and len(w) >= 4:
            out.add(w[:i] + w[i+1:])                      # vowel drop
        if c not in 'aeiou' and len(w) >= 4:
            out.add(w[:i+1] + c + w[i+1:])                # doubling
    for a, b in [('lam','lum'),('lam','lm'),('chi','ci'),('che','ce'),
                 ('bo','bu'),('be','ba'),('to','tu'),('te','ta')]:
        if w.endswith(a): out.add(w[:-len(a)] + b)
    if len(w) >= 5:
        sk = re.sub(r'[aeiou]', '', w)
        if len(sk) >= 3: out.add(sk)                      # skeleton abbrev
        for i in range(len(w) - 1):                       # adjacent swap
            if w[i] != w[i+1]: out.add(w[:i] + w[i+1] + w[i] + w[i+2:])
        for i in range(1, len(w)):                        # letter deletion
            out.add(w[:i] + w[i+1:])
    return {v for v in out if len(v) >= 3 and v != w}

def bn_variants(w):
    out = set()
    for a, b in BN_SUBS:
        i = 0
        while True:
            j = w.find(a, i)
            if j < 0: break
            out.add(w[:j] + b + w[j+len(a):]); i = j + 1
    return {v for v in out if len(v) >= 2 and v != w}

def word_variants(w):
    if re.search(r'[\u0980-\u09ff]', w): return bn_variants(w)
    if re.fullmatch(r"[a-z']+", w): return latin_variants(w)
    return set()

def phrase_variants(v):
    """One word misspelled at a time + squashed form."""
    toks = normalize(v).split()
    out = set()
    if len(toks) > 1: out.add(''.join(toks))
    for i, t in enumerate(toks):
        if t in STOP or len(t) < 3: continue
        for mv in word_variants(t):
            out.add(' '.join(toks[:i] + [mv] + toks[i+1:]))
    return out

# --- B: common transaction words (no category) ------------------------------
COMMON = """kinlam kinte kinechi kinbo kinlen khoroch khorocher khorochta dilam dilen
dibe dibo diyechi pelam peyechi pabo paben pathalam pathiyechi pathabo pathano
niyechi nilam nilen nibo ferot ferotlam baki bakite bakir paona paonar dhar
dhare dharer shodh porishodh aday joma jomar uthalam tulam tulbo rekhechi
ache chilo thakbe holo hoyeche hobe gelo esheche elo jabe asbe laglo lagbe
lagche chai lagto dorkar proyojon taka takay takar tk hajar lakh koti sho
ek dui tin char pach choy sat at noy dos egaro baro tero chouddo ponero sholo
sotero atharo unish bish trish challish ponchash shat sottor ashi nobboi
ajke ajker kalke gotokal agamikal porshu soptaho mas mash maser masik bochor
sokal dupur bikel sondha rat ratre sokale dupure bikele sondhay
bkash nagad rocket upay bank account hisab hisebe balance cash card cheque
mobile recharge internet wifi biddut pani gas basha vara bhara dokan dokane
dokaner bikri bikrir kena becha lav khoti munafa dam dame damer sosta dami
customer kreta supplier paikar khuchra wholesale retail stock mal maler
carton bosta packet dozen kg gram liter meter piece jora set
ammur abbur mayer babar bhai bon apu vaiya boner strir shamir cheler meyer
poribar bondhu bondhur office bashay bari barite gram shohor rasta
salary beton beton­er bonus overtime commission remittance pathano bidesh
doctor hospital oshudh osudher pharmacy clinic test report chikitsa
school college university boi khata kolom tuition coaching exam vorti
rickshaw bus train launch ferry ticket vara tel petrol diesel cng auto
bazar bajare bajarer sobji mach mangsho dim dudh chal dal tel chini lobon
peyaj rosun ada morich holud moshla atta moyda ruti biscuit cha coffee
shokal nasta dupurer rater khabar hotel restaurant biryani khichuri
koto kotota keno kivabe kokhon kothay kar kake kader amar tomar tar amader
dekhao bolo janaw bujhlam bujhi nai hya na thik ache accha obosshoi
mone hoy monehoy jani janina parbo parbona hobe hobena lagbe lagbena
notun purano purono boro choto beshi kom onek olpo shob shobai protidin
প্রতিদিন কিনলাম কিনতে কিনেছি খরচ খরচের দিলাম দিয়েছি পেলাম পেয়েছি পাঠালাম
পাঠিয়েছি নিয়েছি নিলাম ফেরত বাকি বাকিতে পাওনা ধার ধারে শোধ পরিশোধ আদায়
জমা তুললাম আছে ছিল হবে হলো হয়েছে গেল এসেছে এলো যাবে আসবে লাগলো লাগবে
চাই দরকার প্রয়োজন টাকা টাকায় হাজার লাখ কোটি শো এক দুই তিন চার পাঁচ ছয়
সাত আট নয় দশ বিশ ত্রিশ চল্লিশ পঞ্চাশ ষাট সত্তর আশি নব্বই আজকে কালকে
গতকাল আগামীকাল সপ্তাহ মাস মাসের মাসিক বছর সকাল দুপুর বিকেল সন্ধ্যা রাত
বিকাশ নগদ রকেট উপায় ব্যাংক হিসাব ব্যালেন্স নগদ কার্ড চেক মোবাইল রিচার্জ
ইন্টারনেট বিদ্যুৎ পানি গ্যাস বাসা ভাড়া দোকান দোকানে দোকানের বিক্রি কেনা
বেচা লাভ ক্ষতি মুনাফা দাম দামে সস্তা দামি ক্রেতা পাইকার খুচরা স্টক মাল
কার্টন বস্তা প্যাকেট ডজন কেজি গ্রাম লিটার আম্মুর আব্বুর মায়ের বাবার ভাই
বোন আপু ভাইয়া স্ত্রীর স্বামীর ছেলের মেয়ের পরিবার বন্ধু অফিস বাসায় বাড়ি
বেতন বোনাস কমিশন রেমিট্যান্স বিদেশ ডাক্তার হাসপাতাল ওষুধ ফার্মেসি ক্লিনিক
স্কুল কলেজ বিশ্ববিদ্যালয় বই খাতা কলম টিউশন কোচিং পরীক্ষা ভর্তি রিকশা
বাস ট্রেন লঞ্চ ফেরি টিকিট তেল পেট্রোল ডিজেল বাজার বাজারে সবজি মাছ মাংস
ডিম দুধ চাল ডাল তেল চিনি লবণ পেঁয়াজ রসুন আদা মরিচ হলুদ মসলা আটা ময়দা
রুটি বিস্কুট চা কফি নাস্তা খাবার হোটেল রেস্টুরেন্ট বিরিয়ানি খিচুড়ি কত
কেন কিভাবে কখন কোথায় কার কাকে আমার তোমার তার আমাদের দেখাও বলো জানাও
নতুন পুরানো বড় ছোট বেশি কম অনেক অল্প সব সবাই""".split()

def build():
    existing = json.load(open(os.path.join(ROOT,'lexicon/lexicon.json'),encoding='utf-8'))['entries']
    base = json.load(open(os.path.join(ROOT,'lexicon/base_teacher_lexicon.json'),encoding='utf-8'))['entries']
    entries = existing + base
    # existing variant -> categories (collision guard)
    var_cats, canon_cats = {}, {}
    for e in entries:
        canon_cats.setdefault(normalize(e['canonical']), set()).add(e['category_current'])
        for v in e['variants']:
            var_cats.setdefault(normalize(v), set()).add(e['category_current'])
    gen = []   # (variant, entry_index)
    for idx, e in enumerate(entries):
        if not e['category_current']: continue
        cand = set()
        for v in e['variants']:
            cand |= phrase_variants(v)
        cand = {c for c in cand if c not in STOP and normalize(c) not in var_cats}
        for c in sorted(cand)[:120]:
            gen.append((c, idx))
    # ambiguity: generated variant claimed by >1 category -> drop
    claim = {}
    for c, idx in gen:
        claim.setdefault(c, set()).add(entries[idx]['category_current'])
    amb = {c for c, cs in claim.items() if len(cs) > 1}
    # collision with another entry's canonical of different category -> drop
    gen = [(c, i) for c, i in gen if c not in amb
           and canon_cats.get(c, {entries[i]['category_current']}) == {entries[i]['category_current']}]
    out_entries = []
    by_idx = {}
    for c, i in gen: by_idx.setdefault(i, []).append(c)
    for i, e in enumerate(entries):
        if i in by_idx:
            out_entries.append({**e, 'variants': sorted(set(e['variants']) | set(by_idx[i])),
                                'generated_variants': len(by_idx[i])})
    # B: common-word map
    cmap, camb = {}, set()
    canon_set = set(COMMON)
    for w in COMMON:
        for mv in word_variants(normalize(w)):
            if mv in canon_set or mv in STOP: continue
            if mv in cmap and cmap[mv] != w: camb.add(mv)
            else: cmap[mv] = w
    for mv in camb: cmap.pop(mv, None)
    return existing, base, out_entries, cmap, len(amb), len(camb)

def heldout_variants(w):
    """Double-edit (swap+deletion, two deletions): NOT used in expansion."""
    out = set()
    for i in range(len(w) - 1):
        if w[i] != w[i+1]:
            s = w[:i] + w[i+1] + w[i] + w[i+2:]
            for j in range(1, len(s)): out.add(s[:j] + s[j+1:])
    for i in range(1, len(w)):
        for j in range(i + 1, len(w)):
            out.add(w[:i] + w[i+1:j] + w[j+1:])
    return {v for v in out if len(v) >= 3 and v != w}

def main():
    existing, base, expanded, cmap, n_amb, n_camb = build()
    with open(os.path.join(ROOT,'lexicon/misspellings.json'),'w',encoding='utf-8') as f:
        json.dump({'version':'candidate','source':'generated misspellings of lexicon+BASE teacher entries; ambiguity-filtered',
                   'entries':expanded}, f, ensure_ascii=False, separators=(',',':'))
    with open(os.path.join(ROOT,'spelling/misspell_map.json'),'w',encoding='utf-8') as f:
        json.dump({'version':'candidate','map':cmap}, f, ensure_ascii=False, separators=(',',':'), sort_keys=True)
    model = Model(); cache = {}
    orig = model.predict
    model.predict = lambda t: cache.setdefault(t, orig(t))
    dev = [json.loads(l) for l in gzip.open(os.path.join(ROOT,'exp_devset/dev.jsonl.gz'),'rt',encoding='utf-8')]
    personal = [r for r in dev if r['mode']=='personal' and r.get('slice')=='main']
    lex_old, lex_base, lex_new = Lexicon(existing), Lexicon(existing+base), Lexicon(expanded)
    res = {'entries_expanded': len(expanded),
           'variants_total': sum(len(e['variants']) for e in expanded),
           'variants_generated': sum(e['generated_variants'] for e in expanded),
           'ambiguous_dropped': n_amb,
           'common_map_size': len(cmap), 'common_map_ambiguous_dropped': n_camb,
           'size_bytes': {p: os.path.getsize(os.path.join(ROOT,p))
                          for p in ('lexicon/misspellings.json','spelling/misspell_map.json')},
           'dev_personal': {'existing': evaluate(personal, lex_old, model),
                            'plus_base': evaluate(personal, lex_base, model),
                            'expanded': evaluate(personal, lex_new, model)},
           'noisy_dev_bl_bn': {}}
    noisy_src = [r for r in personal if r['lang'] in ('bl','bn')]
    for lvl in ('light','medium','heavy'):
        rows = [{**r, 'text': apply_noise(r['text'], r['lang'], lvl, mode='misspell-eval', index=i)}
                for i, r in enumerate(noisy_src)]
        res['noisy_dev_bl_bn'][lvl] = {'plus_base': evaluate(rows, lex_base, model),
                                       'expanded': evaluate(rows, lex_new, model)}
    # probes: coverage (generated forms) + held-out transforms, single-word variants
    cov, held = [], []
    for e in expanded:
        for v in e['variants']:
            if ' ' not in normalize(v) and len(normalize(v)) >= 4:
                cov.append({'text': f"{v} 500 taka", 'intent':'expense', 'category':e['category_current']})
    seen = {normalize(v) for e in expanded for v in e['variants']}
    for e in existing + base:
        if not e['category_current']: continue
        for v in e['variants']:
            nv = normalize(v)
            if ' ' in nv or len(nv) < 5: continue
            for hv in sorted(heldout_variants(nv))[:2]:
                if hv not in seen:
                    held.append({'text': f"{hv} 500 taka", 'intent':'expense', 'category':e['category_current']})
    res['coverage_probe'] = {'n': len(cov), 'plus_base': evaluate(cov, lex_base, model),
                             'expanded': evaluate(cov, lex_new, model)}
    res['heldout_probe'] = {'n': len(held), 'plus_base': evaluate(held, lex_base, model),
                            'expanded': evaluate(held, lex_new, model)}
    with open(os.path.join(ROOT,'docs/MISSPELLINGS.md'),'w',encoding='utf-8') as f:
        f.write('# Banglish+Bangla misspellings expansion (candidate)\n\n'
                'Owner order 2026-12-15: add as many common misspelled Banglish/Bangla as feasible. '
                'Generated single-edit variants (phonetic/matra/conjunct/vowel-drop/doubling/skeleton) '
                'of every lexicon + BASE-teacher variant, ambiguity- and collision-filtered, cap 120/entry, swap/deletion len>=5. '
                'Artifacts: `lexicon/misspellings.json` (category entries), `spelling/misspell_map.json` '
                '(variant->canonical common transaction words, for normalisation/augmentation). '
                'NOT merged into shipped lexicon/normalisation pending Gemini/critic review. '
                'Selective override conf<0.85 unchanged. Coverage probe = generated forms (coverage proof, '
                'not blind); held-out probe = double-edit transforms excluded from expansion.\n\n```json\n'
                + json.dumps(res, ensure_ascii=False, indent=1) + '\n```\n')
    print(json.dumps(res, ensure_ascii=False, indent=1))

if __name__ == '__main__':
    main()
