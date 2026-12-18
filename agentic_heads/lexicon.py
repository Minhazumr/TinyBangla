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
        ("মনে করাইয়া", 5), ("মনে করাইও", 5), ("মনে করাই দিও", 5),
        ("মনে করাস", 5), ("মনে করাইয়া দিও", 5), ("জানাইও", 4),
        ("খেয়াল করাই", 4), ("নক দিও", 5), ("নক দিয়ো", 5),
        ("knock dio", 5), ("nok dio", 5), ("knock diyo", 5),
        ("nok diyo", 5), ("ভুলিস না", 4),
        ("মনে রাখিস", 4), ("mone koraiya", 5), ("mone koraio", 5),
        ("mone koray", 5), ("janaiyo", 4), ("alarm dio", 4),
        ("ping me", 5), ("don't let me forget", 5),
        ("do not let me forget", 5), ("bhule gele mone", 4),
        ("mone rakhis", 4), ("bolis", 2), ("বলিস", 2),
        ("মনে করাও", 5), ("কইও আমারে", 4), ("mone korio", 5),
        ("koio amake", 4), ("mone koraiya dio", 5),
        ("mone korai", 5), ("mone koraba", 5), ("মনে করাবা", 5),
        # Regional: Sylheti mono khorai/korai, Chattogram mon ot
        # rakhai (keep in mind) beside standard mone koriye/rekho.
        ("mono khorai", 5), ("mono korai", 5), ("mon ot rakhai", 5),
        ("মনো খরাই", 5), ("মনত রাখাই", 5), ("মনোত রাখাই", 5),
        ("janais", 4), ("janaiyen", 4), ("janaben", 4), ("janio", 4),
        ("janaiya dis", 5), ("janaiya dio", 5), ("janaiya diyen", 5),
        ("জানাইস", 4), ("জানাইয়েন", 4), ("জানাবেন", 4), ("জানিও", 4),
        ("জানাইয়া দিস", 5), ("জানাইয়া দিও", 5),
        ("khobor dis", 5), ("khobor dio", 5), ("khobor diyen", 5),
        ("খবর দিস", 5), ("খবর দিও", 5), ("খবর দিয়েন", 5),
        ("call dis", 4), ("call dio", 4), ("call diyen", 4),
        ("text dis", 4), ("text dio", 4), ("message dio", 4),
        ("message diyen", 4), ("মেসেজ দিও", 4), ("মেসেজ দিয়েন", 4),
        ("ping dio", 5), ("ping dis", 5), ("let me know", 5),
        ("uthai dio", 5), ("uthai dis", 5), ("উঠাই দিও", 5),
        ("dak diyen", 4), ("ডাক দিয়েন", 4), ("koiya dis", 4),
        ("কইয়া দিস", 4), ("mone koraben", 5), ("মনে করাবেন", 5),
        ("mone korais", 5), ("phone kore janais", 5),
        # Notify variants: Sylheti koio (tell me), phone/text me,
        # mone korai dis -- same notify-me frame, other morphology.
        ("koio", 4), ("কইও", 4), ("koiyen", 4), ("কইয়েন", 4), ("phone dis", 4), ("phone dio", 4),
        ("phone diyen", 4), ("ফোন দিস", 4), ("ফোন দিও", 4),
        ("ফোন দিয়েন", 4), ("text diyen", 4), ("mone korai dis", 5),
        ("মনে করাই দিস", 5), ("janai dis", 5), ("জানাই দিস", 5),
        ("ping kore dio", 5), ("ping koro", 5),
        # Notify-me morphology variants (2026-12-17 22:00 general
        # frames): janiye/phone/message + dis/diyo/deben, wake-me
        # deke dis, mone koraiyo beside koraiya/koraio.
        ("janiye dis", 5), ("janiye diyo", 5), ("janiye deben", 5),
        ("janiye diben", 5), ("জানিয়ে দিস", 5), ("জানিয়ে দিয়ো", 5),
        ("জানিয়ে দেবেন", 5), ("জানিয়ে দাও", 4), ("janash", 4),
        ("janas", 4), ("জানাস", 4), ("mone koraiyo", 5),
        ("মনে করাইয়ো", 5), ("message dis", 5), ("মেসেজ দিস", 5),
        ("text me", 5), ("message me", 5), ("call me", 4),
        ("deke dis", 4), ("deke dio", 4), ("ডেকে দিস", 4),
        ("ডেকে দিও", 4), ("knock dis", 5), ("নক দিস", 5),
        ("phone kore janiye", 5), ("ফোন করে জানিয়ে", 5),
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
        ("বানাইয়া দাও", 4), ("বানাও", 3), ("সাজাইয়া দাও", 4),
        ("গুছাইয়া", 3), ("তুলনা করে দাও", 4), ("লিখে দাও", 3),
        ("করা বাকি", 4), ("হয় নাই", 2), ("summarize", 4),
        ("translate", 4), ("banao", 3), ("banaiya dao", 4),
        ("sajaiya dao", 4), ("guchaiya", 3), ("likhe dao", 3),
        ("kora baki", 4), ("hoy nai", 2),
        ("summary dao", 4), ("kore dao", 4), ("করে দাও", 4),
        ("pore dekho", 3),
        ("point kore bolo", 3),
        ("baniye felo", 4), ("upload dao", 3),
        # Regional obligation -te oibo/oibe (Noakhali/Barishal
        # jaite oibo, dite oibe) + kam ache (work pending).
        ("jaite oibo", 4), ("jaite oibe", 4), ("যাইতে অইবো", 4),
        ("dite oibe", 4), ("দিতে অইবে", 4), ("kam ache", 3),
        ("কাম আছে", 3),
        # Task-list nominal ("report likha, mail pathano, tin tai
        # ajker kaj"): the list header names the label.
        ("ajker kaj", 5), ("আজকের কাজ", 5), ("ajker kam", 4),
        ("diye asho", 4), ("diye ashish", 4), ("diye asis", 4),
        ("দিয়ে আসো", 4), ("দিয়ে আসিস", 4), ("rekhe dao", 4),
        ("রেখে দাও", 4), ("rekhe jao", 4), ("রেখে যাও", 4),
        ("bondho kore", 3), ("বন্ধ করে", 3), ("thik kore", 3),
        ("ঠিক করে", 3), ("guchiye rakho", 4), ("guchiye rakhen", 4),
        ("গুছিয়ে রাখো", 4), ("lagiye dio", 4), ("লাগিয়ে দিও", 4),
        ("dhukiye dio", 4), ("ঢুকিয়ে দিও", 4), ("joma diye", 4),
        ("জমা দিয়ে", 4), ("ferot diye", 3), ("ফেরত দিয়ে", 3),
        ("niye jao", 3), ("নিয়ে যাও", 3), ("pouchhe dio", 4),
        ("পৌঁছে দিও", 4), ("help me", 4), ("forward", 3),
        # Benefit-conditional request ("kore dile upokar hoy") and
        # don't-forget-the-object ("tiffin box nite bhulo na").
        ("upokar hoy", 4), ("উপকার হয়", 4), ("upokar hobe", 4),
        ("উপকার হবে", 4), ("bhulo na", 4), ("ভুলো না", 4),
        ("bhulben na", 4), ("ভুলবেন না", 4),
        ("banaiya dio", 4), ("banaiya dis", 4), ("baniye dio", 4),
        ("বানাইয়া দিও", 4), ("বানিয়ে দিও", 4), ("তৈরি করে দিও", 4),
        ("bebostha koro", 4), ("ব্যবস্থা করো", 4),
        ("chalu koro", 4), ("চালু করো", 4),
        ("bondho kore dao", 4), ("বন্ধ করে দাও", 4),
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
        ("যাবো", 3), ("করবো", 3), ("দিবো", 3), ("পাঠাবো", 3),
        ("আসবো", 3), ("থাকবো", 3), ("হবো", 2), ("দিমু", 4),
        ("যামু", 4), ("করমু", 4), ("থাকমু", 4), ("যামুই", 5),
        ("দেখামুই", 5), ("দেখামু", 4), ("dimu", 4), ("jamu", 4),
        ("kormu", 4), ("anmu", 4), ("thakmu", 4), ("koirum", 4),
        ("কইরুম", 4), ("ঠিকই যাবো", 5), ("দেখে নিও", 3),
        # Standard literary future (দেব/দেবো, নেব/নেবো; debo/nebo)
        # beside dialect দিব/dibo -- করে দেবো had no cue and abstained.
        ("debo", 3), ("nebo", 3), ("দেব", 3), ("নেব", 3),
        ("kore debo", 4), ("diye debo", 4), ("pathiye debo", 4),
        ("ferot debo", 4), ("কথা দিচ্ছি", 5), ("kotha dicchi", 5),
        ("kotha dichhi", 5),
        # Don't-worry assurance beside a promise.
        ("chinta koiro na", 4), ("chinta koro na", 4),
        ("চিন্তা করো না", 4), ("চিন্তা করবেন না", 4),
        ("tension nio na", 4), ("tension niben na", 4),
        ("টেনশন নিও না", 4),
        # Chattogram promise: hota dilam (gave my word) + -yum
        # 1st-person future (diyum) beside kotha dilam/dimu.
        ("hota dilam", 5), ("হতা দিলাম", 5),
        ("diyum", 4), ("দিয়ুম", 4),
        ("charbo na", 5), ("ছাড়ব না", 5), ("planning to", 4),
        ("no matter what", 4), ("no matter how", 4),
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
        ("পাঠাইয়া দেন", 5), ("পাঠাই দেন", 5), ("পাঠাইয়া", 3),
        ("আনাইয়া দাও", 5), ("আনাইয়া", 3), ("রিচার্জ করে দাও", 5),
        ("পাঠানোর ব্যবস্থা", 4), ("লাগবো", 2), ("book me", 5),
        ("parcel koren", 5), ("pathaiya den", 5), ("pathai den", 5),
        ("anaiya dao", 5), ("recharge kore dao", 5), ("dako", 3),
        ("rakhen", 2), ("রাখেন", 2), ("lagbo", 2),
        ("পাঠান", 3), ("দিয়েন", 3), ("pathan", 3), ("diyen", 3),
        ("ডেলিভারি দিতে", 4), ("delivery dite", 4),
        ("পাঠিয়ে দিন", 5), ("pathiye din", 5), ("dakho", 3),
        # Regional fetch/serve: kinna anis (buy and bring),
        # banaiya deo / deo (make/give to me, Sylheti/Chattogram).
        ("kinna anis", 5), ("কিন্না আনিস", 5), ("kinna ano", 4),
        ("banaiya deo", 4), ("বানাইয়া দেও", 4),
        ("deo", 2), ("দেও", 2),
        ("book kore", 4), ("বুক করে", 4), ("book a", 4),
        ("vara korte", 4), ("ভাড়া নিতে", 4), ("ভাড়া করে", 4),
        ("recharge kore den", 5), ("রিচার্জ করে দেন", 5),
        ("cash on delivery", 4), ("ক্যাশ অন ডেলিভারি", 4),
        ("want to buy", 4), ("pathaben", 3), ("পাঠাবেন", 3),
        ("diye jan", 3), ("দিয়ে যান", 3), ("diya jao", 4),
        ("দিয়া যাও", 4), ("delivery dite hobe", 4),
        ("ডেলিভারি দিতে হবে", 4),
        # Polite hire/serve imperatives (daken/deke den) beside dako.
        ("daken", 3), ("dakun", 3), ("ডাকেন", 3), ("deke den", 4),
        ("ডেকে দেন", 4), ("deke dao", 4), ("ডেকে দাও", 4),
        ("delivery charge", 3), ("ডেলিভারি চার্জ", 3),
        ("book kore dao", 5), ("বুক করে দাও", 5),
        ("vara kore rakho", 5), ("ভাড়া করে রাখো", 5),
        ("kine ano", 5), ("কিনে আনো", 5), ("kine dao", 5),
        ("কিনে দাও", 5), ("kine rakho", 5), ("কিনে রাখো", 5),
        ("kine esho", 5), ("কিনে এসো", 5), ("kine eno", 5),
        ("কিনে এনো", 5), ("hire", 3),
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
        ("দেখাও", 3), ("দেখতে চাই", 4), ("dekhte chai", 4),
        ("কী", 2),
        ("কী কী", 3), ("kotokhon", 3), ("kotokkhon", 3),
        ("কতক্ষণ", 3),
    ),
}

# First-person future verb endings (Banglish/Bangla): speaker commits.
SELF_FUTURE = ("dibo", "pathabo", "korbo", "asbo", "jabo", "kinbo",
               "anbo", "dekhbo", "likhbo", "porbo", "khelbo", "thakbo",
               "debo", "nebo", "hobo",
               "দিব", "পাঠাব", "করব", "আসব", "যাব", "কিনব", "আনব",
               "দেব", "নেব", "হব")
# Second-person imperative endings: other acts.
OTHER_IMPERATIVE = ("dao", "koro", "pathao", "ano", "dekhao", "kholo", "dio", "dis", "den", "দিও",
                    "bondho", "rakho", "banao", "likho", "poro",
                    "দাও", "করো", "পাঠাও", "আনো", "দেখাও", "খোলো", "দেন",
                    "পাঠাইয়া", "আনাইয়া", "koren", "dako", "rakhen", "jeyo", "jeo", "যেও",
                    # Bangla-script imperative morphology beside the
                    # Banglish forms: esho/eno/dis/diyo/bolo/dako.
                    "এসো", "এনো", "দিস", "দিয়ো", "বলো", "ডাকো", "জানাও",
                    "নিও", "আসিস", "যেয়ো", "রাখো", "করো",
                    "esho", "eno", "diyo", "bolo", "janao", "nio",
                    "ashish", "aishis", "de")
# Obligation forms: actor is whoever the context names (often self).
OBLIGATION = ("korte hobe", "pathate hobe", "jete hobe", "dite hobe",
              "kinte hobe", "ante hobe", "dekhte hobe", "likhte hobe",
              "করতে হবে", "পাঠাতে হবে", "যেতে হবে", "দিতে হবে")

# Direction-of-flow verb stems: who gives/receives.
GIVE_VERBS = ("dibo", "pathabo", "diye dibo", "pathiye dibo", "ferot dibo",
              "debo", "diye debo", "pathiye debo", "ferot debo",
              "dao", "pathao", "din", "দিব", "পাঠাব", "দাও", "পাঠাও", "দেব",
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
    "prepare clean arrange confirm update summarize translate "
    "compare review draft organize make plan print upload "
    "keep scan photocopy store forward drop fix help lock throw "
    "wash iron sign move delete remove open close "
    "water feed edit transfer start stop turn switch collect "
    "charge pick hire book get sort fold pack organise summarise "
    "format tidy dust mop sweep hang lay stack file recharge "
    "wipe tie draw "
    "arrange".split())
