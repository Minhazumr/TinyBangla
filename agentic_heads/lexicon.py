"""Cue lexicon for the agentic heads (data only, no logic).

Weights are hand-set evidence strengths for the rule layer of the
rule+trained hybrid (see heads.py / model.py), not probabilities.
Bangla script, Banglish and English cues sit side by side; matching
is whole-phrase. Label semantics:

- reminder:   ask the system/other to surface something later
              ("mone koriye dio", "remind me", "bhule jeyo na").
- task:       an action to be done, no promise and no purchase
              ("report ta pathate hobe", "bank e jete hobe").
- commitment: the speaker promises a future action, often to someone
              ("ami kalke taka dibo", "kotha dilam, asbo").
- order:      goods/services requested for delivery to the speaker
              ("2kg chal pathao", "ekta pizza order dao").
- query:      a question seeking information ("dam koto?", "kobe
              asbe", "jante chai").
"""

LABELS = ("reminder", "task", "commitment", "order", "query")

# label -> tuple of (phrase, weight). Strong defining cues weigh 4-5,
# supporting cues 2-3, weak context 1.
CUES = {
    "reminder": (
        ("mone koriye", 5), ("mone koriye dio", 5), ("mone koriye dao", 5),
        ("mone korie", 5), ("remind me", 5), ("remind koro", 5),
        ("reminder dao", 5), ("reminder set", 5), ("alarm dao", 4),
        ("alarm set", 4), ("bhule jeyo na", 4), ("bhule jeo na", 4),
        ("vule jeyo na", 4), ("bhule jaben na", 4), ("mone rakhio", 4),
        ("mone rekho", 4), ("janiye dio", 3), ("janiye dao", 3),
        ("মনে করিয়ে", 5), ("মনে করিয়ে দিও", 5), ("রিমাইন্ডার", 5),
        ("ভুলে যেও না", 4), ("ভুলে যাবেন না", 4), ("মনে রেখো", 4),
        ("জানিয়ে দিও", 3), ("অ্যালার্ম", 4),
        ("don't forget", 4), ("do not forget", 4), ("remind", 4),
        ("reminder", 4), ("wake me", 4), ("ghum theke jagiye", 4),
        ("nudge me", 5), ("buzz me", 5), ("make sure i remember", 5),
        ("kheyal rekho", 4), ("খেয়াল রেখো", 4), ("নাড়া দিও", 4),
        ("mathay rekho", 5), ("মাথায় রেখো", 5), ("nara dio", 4),
        ("give me a heads up", 5), ("heads up", 2),
    ),
    "task": (
        ("korte hobe", 4), ("pathate hobe", 4), ("jete hobe", 4),
        ("korte hbe", 4), ("lagbe korte", 3), ("kaj ta", 2),
        ("kaaj ta", 2), ("todo", 4), ("to-do", 4), ("task", 3),
        ("করতে হবে", 4), ("পাঠাতে হবে", 4), ("যেতে হবে", 4),
        ("কাজটা", 2), ("need to", 3), ("have to", 3), ("must", 3),
        ("kore felo", 3), ("kore felte", 3), ("shesh korte", 3),
        ("complete koro", 3), ("complete korte", 3), ("joma dite", 3),
        ("joma dao", 3), ("জমা দিতে", 3), ("শেষ করতে", 3),
        ("check korte", 2), ("dekhte hobe", 3), ("likhte hobe", 3),
        ("porte hobe", 3), ("kinte hobe", 3), ("ante hobe", 3),
        ("dite hobe", 3), ("hobe", 1),
        ("kaj baki roilo", 5), ("কাজ বাকি রইল", 5),
        ("baki kaj", 5), ("বাকি কাজ", 5), ("pending work", 5),
        ("jot down", 5), ("likhe nao", 5), ("লিখে নাও", 5),
        ("thing on the plate", 4), ("on my plate", 4), ("on your plate", 4), ("baki kajer", 5), ("বাকি কাজের", 5),
        ("keep track", 4),
    ),
    "commitment": (
        ("kotha dilam", 5), ("promise", 5), ("promis", 4),
        ("কথা দিলাম", 5), ("প্রমিজ", 5), ("ami dibo", 4),
        ("ami pathabo", 4), ("ami korbo", 4), ("ami asbo", 4),
        ("ami jabo", 3), ("ami kinbo", 3), ("ami anbo", 3),
        ("ami diye dibo", 4), ("diye dibo", 4), ("pathiye dibo", 4),
        ("kore dibo", 4), ("ferot dibo", 4), ("ফেরত দিব", 4),
        ("আমি দিব", 4), ("আমি পাঠাব", 4), ("আমি করব", 4),
        ("আমি আসব", 4), ("দিয়ে দিব", 4), ("পাঠিয়ে দিব", 4),
        ("i will", 4), ("i'll", 4), ("i promise", 5),
        ("will send", 3), ("will pay", 3), ("will come", 3),
        ("dibo", 3), ("pathabo", 3), ("korbo", 2), ("asbo", 2),
        ("দিব", 3), ("পাঠাব", 3), ("করব", 2), ("আসব", 2),
        ("nischoi dibo", 4), ("obossoi dibo", 4), ("অবশ্যই দিব", 4),
        ("i am on it", 5), ("i'm on it", 5), ("im on it", 5),
        ("rest assured", 5),
        ("consider it done", 5), ("bhorosa rakho", 5),
        ("bhorosa rakhen", 5), ("ভরসা রাখো", 5), ("ভরসা রাখেন", 5),
        ("ami lege gechi", 4), ("আমি লেগে গেছি", 4),
        ("peye jaba", 4), ("peye jaben", 4), ("পেয়ে যাবেন", 4),
        ("peye jabe", 3), ("dhore nao", 3), ("ধরে নাও", 3),
        ("you will have it", 5), ("you'll have it", 5),
        ("পেয়ে যাবে", 3),
    ),
    "order": (
        ("order dao", 5), ("order koro", 5), ("order korte", 4),
        ("order", 4), ("অর্ডার", 5), ("delivery dao", 4),
        ("deliver koro", 4), ("home delivery", 4), ("pathiye dao", 3),
        ("pathao", 2), ("পাঠাও", 2), ("পাঠিয়ে দাও", 3),
        ("lagbe", 2), ("লাগবে", 2), ("chai", 1), ("চাই", 1),
        ("dao", 1), ("দাও", 1), ("din", 1), ("ano", 2), ("আনো", 2),
        ("dokane order", 5), ("book koro", 3), ("booking dao", 3),
        ("reserve koro", 3), ("table book", 3),
        ("ship", 3), ("reserve", 3), ("রিজার্ভ রাখো", 4),
        ("রিজার্ভ", 3), ("হোম ডেলিভারি", 4),
        ("can i get", 4), ("sent over", 3),
    ),
    "query": (
        ("koto", 3), ("kobe", 3), ("kothay", 3), ("keno", 3),
        ("kivabe", 3), ("konta", 3), ("kokhon", 3), ("kemon", 3), ("jante chai", 4),
        ("jan te chai", 4), ("bolte parben", 3), ("bolte parbe", 3),
        ("কত", 3), ("কবে", 3), ("কোথায়", 3), ("কেন", 3),
        ("কীভাবে", 3), ("কোনটা", 3), ("কখন", 3), ("কেমন", 3), ("জানতে চাই", 4),
        ("how much", 4), ("how many", 4), ("when", 3), ("where", 3),
        ("why", 3), ("how", 3), ("what", 3), ("which", 3), ("who", 3),
        ("ki", 2), ("কি", 2), ("naki", 2), ("নাকি", 2), ("ki hobe", 2), ("ki ache", 2), ("ache ki", 2), ("hobe ki", 2),
        ("parbe ki", 2), ("parben ki", 2), ("আছে কি", 2),
        ("tell me if", 5), ("tell me whether", 5),
        ("kina janao", 5), ("কিনা জানাও", 5),
        ("kina", 2), ("কিনা", 2),
    ),
}

# First-person future verb endings (Banglish/Bangla): speaker commits.
SELF_FUTURE = ("dibo", "pathabo", "korbo", "asbo", "jabo", "kinbo",
               "anbo", "dekhbo", "likhbo", "porbo", "khelbo", "thakbo",
               "দিব", "পাঠাব", "করব", "আসব", "যাব", "কিনব", "আনব")
# Second-person imperative endings: other acts.
OTHER_IMPERATIVE = ("dao", "koro", "pathao", "ano", "dekhao", "kholo", "dio", "dis", "den", "দিও",
                    "bondho", "rakho", "banao", "likho", "poro",
                    "দাও", "করো", "পাঠাও", "আনো", "দেখাও", "খোলো")
# Obligation forms: actor is whoever the context names (often self).
OBLIGATION = ("korte hobe", "pathate hobe", "jete hobe", "dite hobe",
              "kinte hobe", "ante hobe", "dekhte hobe", "likhte hobe",
              "করতে হবে", "পাঠাতে হবে", "যেতে হবে", "দিতে হবে")

# Direction-of-flow verb stems: who gives/receives.
GIVE_VERBS = ("dibo", "pathabo", "diye dibo", "pathiye dibo", "ferot dibo",
              "dao", "pathao", "din", "দিব", "পাঠাব", "দাও", "পাঠাও",
              "give", "send", "pay", "deliver")
RECEIVE_VERBS = ("pabo", "paben", "asbe", "ashbe", "peyechi", "peye",
                 "পাব", "আসবে", "পেয়েছি", "receive", "get", "arrive")
BUY_VERBS = ("kinbo", "kinte", "kine", "anbo", "আনব", "কিনব", "কিনতে", "buy", "order")
SELL_VERBS = ("bikri", "বিক্রি", "sell")

# Subjects decide the actor; possessives/recipients (amar, amake,
# tomar) do not -- "ami tomar taka dibo" is still self-acted.
SELF_SUBJECTS = ("ami", "আমি", "i", "we")
OTHER_SUBJECTS = ("tumi", "apni", "তুমি", "আপনি", "you")
SELF_RECIPIENTS = ("amake", "amar jonno", "আমাকে", "me", "for me")

NEGATIONS = ("na", "nai", "nei", "not", "never", "don't", "না", "নাই",
             "নেই", "parbo na", "hobe na", "dibo na", "korbo na")
CONDITIONALS = ("jodi", "if", "যদি", "hole", "হলে", "whenever")

# Words stripped when forming the residual action phrase (slots.py).
STOPWORDS = frozenset(
    "ami amar tumi tomar apni apnar ekta ekjon ta ti gulo gula the a an "
    "to for of in on at e te ke er r o ar ebong and please doya kore "
    "আমি আমার তুমি তোমার আপনি আপনার একটা টা টি গুলো এ তে কে এর আর এবং "
    "hobe hbe ache ase chilo".split())

EN_IMPERATIVE = frozenset(
    "call send buy bring finish submit check write read visit meet "
    "prepare clean arrange confirm update".split())
