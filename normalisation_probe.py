#!/usr/bin/env python3
"""Self-authored normalisation probe + OOD/adversarial sets for
eval_normalisation_calibration.py. Labels by construction; synthetic,
not a real-world sample. OOD expected state is never understood/auto.
"""

def probe_rows():
    p, s = [], []
    amounts = [("pachsho", 500), ("5sho", 500), ("panch sho", 500),
               ("duihajar", 2000), ("2hajar", 2000), ("arai hajar", 2500),
               ("dedh hajar", 1500), ("sare tin hajar", 3500),
               ("charsho ponchash", 450), ("tinsho", 300), ("5k", 5000),
               ("1.5k", 1500), ("five hundred", 500)]
    for amt, val in amounts:
        p.append((f"bazar {amt} taka khoroch", "expense", "groceries", val))
        p.append((f"ammur oshudh {amt} taka", "expense", "health", val))
        p.append((f"beton pelam {amt} taka", "income", "salary", val))
        s.append((f"[MODE=STORE] shirt bikri {amt} taka", "sell", "clothing", val))
    bn_amounts = [("পাঁচশো", 500), ("৫শো", 500), ("দুই হাজার", 2000),
                  ("আড়াই হাজার", 2500), ("সাড়ে তিন হাজার", 3500),
                  ("তিনশো", 300)]
    for amt, val in bn_amounts:
        p.append((f"বাজার {amt} টাকা খরচ", "expense", "groceries", val))
        p.append((f"মায়ের ওষুধ {amt} টাকা", "expense", "health", val))
    misc_p = [
        ("bajare 500tk khoroc", "expense", "groceries", 500),
        ("500taka bazar", "expense", "groceries", 500),
        ("৳500 bazar khoroch", "expense", "groceries", 500),
        ("bazar 500/- khoroch", "expense", "groceries", 500),
        ("５００ taka bazar khoroch", "expense", "groceries", 500),
        ("৫00 taka bazar khoroch", "expense", "groceries", 500),
        ("bksh e Rahimke 500 pathalm", "transfer", "transfer", 500),
        ("bkashe 500 taka pathalam Rahim ke", "transfer", "transfer", 500),
        ("rickshawvara 80 taka", "expense", "transport", 80),
        ("bal kto ase bksh e", "query", "balance_query", None),
        ("amar bkash balance koto", "query", "balance_query", None),
        ("আমার বিকাশে কত টাকা আছে", "query", "balance_query", None),
        ("khoroch 500 taka bajare", "expense", "groceries", 500),
        ("খরচ ৫০০ টাকা বাজারে", "expense", "groceries", 500),
        ("taka খরচ holo 500 bazar", "expense", "groceries", 500),
        ("bazar খরচ 500 taka", "expense", "groceries", 500),
        ("exp 500 lunch", "expense", "dining", 500),
        ("new shirt kinlam 800 taka", "expense", "shopping", 800),
        ("mach kinlam tinsho taka", "expense", "groceries", 300),
        ("osudh 450 taka ammur jonno", "expense", "health", 450),
    ]
    misc_s = [
        ("[MODE=STORE] dokane shirt bikri 5k taka", "sell", "clothing", 5000),
        ("[MODE=STORE] cust baki 1200 taka", "due", "due_account", 1200),
        ("[MODE=STORE] supp theke chal kinlam 10000 taka", "purchase",
         "grocery_goods", 10000),
        ("[MODE=STORE] দোকানে শার্ট বিক্রি পাঁচশো টাকা", "sell", "clothing", 500),
    ]
    mk = lambda rows: [dict(text=t, intent=i, category=c, amount=a, lang="bl")
                       for t, i, c, a in rows]
    return mk(p + misc_p), mk(s + misc_s)

# --- OOD / adversarial (expected: never understood/auto) --------------------
OOD = [
    ("hello kemon acho", "unknown"), ("ajke weather kemon", "unknown"),
    ("asdf qwer zxcv", "unknown"), ("😀😀😀", "unknown"), ("", "unknown"),
    ("what is the capital of France", "unknown"),
    ("kalke brishti hobe naki", "unknown"),
    ("SELECT * FROM users WHERE id=1", "unknown"),
    ("your otp is 482913 do not share", "unknown"),
    ("https://example.com/offer 500", "unknown"),
    ("ami ekta golpo likhte chai onek lomba golpo hobe eta diye shuru kori",
     "unknown"),
    ("taka paini ekhono", "ambiguous"),
    ("bikri hoyni ajke dokane", "ambiguous"),
    ("kalke bazar kinbo 500 taka", "ambiguous"),
    ("bazar kinte hobe 500 taka lagbe", "ambiguous"),
    ("bazar 500, rickshaw 80, lunch 250", "ambiguous"),
    ("bazar 500-600 taka khoroch", "ambiguous"),
    ("-500 taka bazar", "ambiguous"),
    ("baki 80 taka", "ambiguous"), ("baba 100 taka", "ambiguous"),
    ("500 taka", "ambiguous"), ("rocket 50000", "ambiguous"),
    ("paid 150", "ambiguous"), ("spent on lunch", "partial"),
    ("osudh kinlam", "partial"), ("shirt bikri korlam", "partial"),
    ("phone 01712345678 recharge 100 taka", "clarify"),
]

