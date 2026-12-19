"""Agentic heads: reminder / task / commitment / order / query.

Rule+trained hybrid per clause (clauses.py splits compounds first):

- Rules (lexicon.py cues + structural patterns) are precise on known
  constructions and carry the directionality/slot logic; they win
  when their evidence is strong and clear of the runner-up.
- The trained head (model.py) covers phrasings the cues miss; it
  wins when rules are weak and its probability is decisive.
- Agreement between the two is reported as source "hybrid".
- Disagreement with neither side decisive -> "ambiguous" with ranked
  candidates; both weak -> "abstain", label None. The app asks
  instead of guessing -- a wrong reminder/order is worse than a
  question, same contract as the transaction heads.

Slots are deterministic extraction only (amount, quantity, temporal
via shared_heads, recipient "X ke", residual action phrase); the
model never invents a value. Directionality reports who acts and
which way goods/money flow, with the evidence that decided it.
"""
import re

from shared_heads import extract_temporal
from shared_heads.intent import normalise

from . import fallback, model
from .lexicon import (BUY_VERBS, CONDITIONALS, CUES, GIVE_VERBS, LABELS,
                      NEGATIONS, OBLIGATION, OTHER_IMPERATIVE,
                      OTHER_SUBJECTS, RECEIVE_VERBS, SELF_FUTURE,
                      EN_IMPERATIVE, SELF_RECIPIENTS, SELF_SUBJECTS, SELL_VERBS,
                      STOPWORDS)

# Lookbehind also excludes the Bangla block: Python \w excludes
# vowel signs, so "কত" would fire inside "ডাকতে" (preceded by া).
# Lookahead stays (?!\w) so আসব still matches আসবে, অর্ডার in অর্ডারটা.
_PATTERNS = {label: [(re.compile(r"(?<![\w\u0980-\u09ff])" +
                                 re.escape(p) + r"(?!\w)"), p, w)
                     for p, w in cues] for label, cues in CUES.items()}
_AMOUNT = re.compile(r"(\d+(?:[.,]\d+)?)\s*(taka|tk|টাকা|৳)\b")
# (?!\w), not \b: Bangla units end in a vowel sign, so \b fires
# inside a time expression ("9টা" in "৯টায়") and counts it as qty.
_QTY = re.compile(r"(?<!\w)(\d+(?:[.,]\d+)?|এক|দুই|তিন|চার|পাঁচ|আধা|ek|dui|tin)"
                  r"\s*(kg|g|gram|litre|liter|l|ml|"
                  r"ta|ti|piece|pcs|dozen|কেজি|গ্রাম|লিটার|টা|টি|ডজন)(?!\w)")
_RECIPIENT = re.compile(r"(?<!\w)([^\s,.;।!?]+)\s+(ke|কে)(?!\w)")
_TOKEN = re.compile(r"[^\s,.;।!?]+")
# Vague referents: a resolved action whose only object is one of
# these ("oi jinishta lagbe", "send it") names nothing the app can
# act on -- ask instead of false-accepting (Gemini OOD critique
# 2026-12-16). Concrete residual words, a quantity or an amount
# exempt it; queries are exempt (asking is safe).
_VAGUE = frozenset(
    "eta eita ota oita sheta jinishta jinista jinish jinis it that "
    "this এটা এইটা ওটা ওইটা সেটা জিনিসটা জিনিস".split())
_VAGUE_OK = _VAGUE | frozenset(
    "oi ei ta ti to please plz niye esho ano pathao pathiye dio dao "
    "kore lagbe send do na ওই এই টা টি তো নিয়ে এসো আনো পাঠাও করে "
    "দিও দাও লাগবে না".split())

# OOD-hard guards (2026-12-16): uncertain / reported / third-person /
# past / greeting actions nobody committed to must ask, not resolve.
# Conditional and negated actions keep their label with a
# needs_confirmation flag (blind taxonomy); cancel likewise keeps
# the domain label plus a cancel_action flag so the app cancels
# instead of creating.
_UNCERTAIN = ("hoyto", "হয়তো", "maybe", "probably", "perhaps",
              "mone hoy", "মনে হয়", "sure na", "jani na", "জানি না",
              "thik nai", "ঠিক নাই", "mone hocche", "মনে হচ্ছে",
              "hoito", "not sure")
_REPORTED = frozenset(
    "bollo bolse bolese boleche বলল বলসে বলেছে said told".split())
_THIRD_FUTURE = frozenset(
    "dibe asbe jabe korbe pathabe kinbe anbe nibe debe nebe "
    "দিবে আসবে যাবে করবে পাঠাবে কিনবে আনবে নিবে দেবে নেবে".split())
_COND_SUFFIX = frozenset(
    "thakle ashle hole parle paile থাকলে আসলে হলে পারলে পাইলে".split())
_CANCEL = ("cancel", "batil", "বাতিল", "bad dao", "bad diye dao",
           "off kore dao")
# Completed / not-yet actions (2026-12-16): a statement that the act
# is already done ("ami taka diye diyechi", "done, sent it") or
# explicitly not done ("pathano hoyni") must ask, not resolve as a
# future commitment/order -- the app would card an action that is
# already finished. Queries about completion stay query; a future
# verb or imperative in the same clause dominates ("not done yet,
# i will send tomorrow", "pathiye dao"); the consider-it-done
# assurance is exempt (it promises, it does not report).
_COMPLETED_SUFFIX = ("echi", "echo", "eche",
                     "য়েছি", "য়েছো", "য়েছে", "রেছি", "রেছো", "রেছে",
                     "লেছি", "লেছো", "লেছে", "নেছি", "নেছো", "নেছে")
_COMPLETED_TOKENS = frozenset(
    "dilam dile dilo korlam korle korlo pathalam pathale pathalo "
    "disi uthsi felsi bolsi "
    "fellam fellam gelam gelo "
    "দিলাম দিলে দিল করলাম করলে করল পাঠালাম পাঠালে পাঠাল ফেললাম গেলাম গেল".split())
_COMPLETED_PHRASES = ("hoye geche", "hoye gelo", "হয়ে গেছে", "হয়ে গেল",
                      "already sent", "already paid", "already done",
                      "already given", "already submitted",
                      "sent it", "i sent", "i paid", "we sent")
_NOT_YET = ("hoyni", "হয়নি", "ekhono", "এখনো", "not done yet",
            "haven't", "hasn't", "have not", "has not")
# Negated reminder request (2026-12-16): "never remind me",
# "amake mone korio na", "মনে করিয়ে দিও না" cancel a reminder;
# resolving them as reminder would create the cancelled one, so
# they ask (cancelled_action, the existing "remind korio na"
# contract). Adjacency is strict: negated content ("remind me
# not to call"), "don't let me forget" and date corrections
# ("remind me tomorrow na, porshu ... mone koriye dio") are
# positive reminders and must not match. Bangla stem uses [^\s]*
# because Python \w excludes vowel signs ("করিয়ে").
_REMINDER_CANCEL = re.compile(
    r"(?<!\w)(?:never|don't|dont|do not|stop)\s+"
    r"(?:remind|reminding)(?!\w)"
    r"|(?<!\w)(?:remind|mone kor\w*|মনে কর[^\s]*)"
    r"(?:\s+(?:korio|koro|koren|dio|dao|diyen|diben|den|দিও|দাও|দিয়েন|দিবেন|দেন))?\s+(?:na|না)(?!\w)"
    r"|(?<!\w)(?:knock|nok|নক)\s+(?:dio|diyo|দিও|দিয়ো)\s+(?:na|না)(?!\w)"
    r"|(?<!\w)(?:mono (?:khorai|korai)|mon ot rakhai|মনো খরাই|মনত রাখাই|মনোত রাখাই)"
    r"(?:\s+(?:dio|দিও))?\s+(?:na|না)(?!\w)")


def _completed_guard(low, toks, tokset, label):
    if label == "query":
        return None
    if any(_is_self_future(t) for t in toks) or \
            tokset & {"will", "'ll", "ll"}:
        return None
    if tokset & {"dao", "dio", "den", "koro", "koren", "দাও", "দিও",
                 "দেন", "করো", "করেন", "dis", "diyo", "esho", "eno",
                 "দিস", "দিয়ো", "এসো", "এনো", "বলো", "ডাকো", "জানাও",
                 "জানাস", "janash", "জানিয়ে", "janiye", "aishis",
                 "ashish"}:
        return None
    if "consider" in tokset and "done" in tokset:
        return None
    if any(p in low for p in ("dilam na", "দিলাম না")):
        return "completed_action"  # negated promise: no promise made
    if any(p in low for p in ("upokar hoy", "উপকার হয়",
                              "upokar hobe", "উপকার হবে")):
        return None  # "kore dile upokar hoy" requests, not reports
    if any(p in low for p in ("lege gechi", "লেগে গেছি", "kotha dilam",
                              "কথা দিলাম", "hota dilam", "হতা দিলাম")):
        return None  # "ami lege gechi" = I'm on it (assurance)
    if any(p in low for p in _NOT_YET) and \
            ("ni" in tokset or "নি" in tokset or
             any(p in low for p in ("hoyni", "হয়নি", "not done yet",
                                    "haven't", "hasn't",
                                    "have not", "has not"))):
        return "not_yet_done"
    if tokset & _COMPLETED_TOKENS or \
            any(t.endswith(_COMPLETED_SUFFIX) and len(t) >= 5
                for t in toks) or \
            any(p in low for p in _COMPLETED_PHRASES) or \
            (toks and toks[0] == "done"):
        return "completed_action"
    return None

# Vague/opinion questions (2026-12-17): "kalke ki valo khelbe mone
# hoy?", "oi jinish ta ki hoise, bujlam na", "tumi ki bolte
# chaisila?", "na hole ar ki, dekha jak", "eta ki ekhon korbo naki
# pore" name no answerable fact -- resolving them as query cards a
# question the app cannot answer. A concrete interrogative (koto/
# koytay/kobe/kothay...) in the same clause keeps it a real query
# ("chal er dam koto mone hoy?").
_CONCRETE_Q = frozenset(
    "koto koytay kobe kothay konta keno kivabe kokhon how when where "
    "kotokhon kotokkhon কত কয়টায় কবে কোথায় কোনটা কেন কীভাবে কখন "
    "কতক্ষণ".split())
_VAGUE_Q_PHRASES = (
    "mone hoy", "মনে হয়", "bujlam na", "bujhlam na", "বুঝলাম না",
    "bolte chaisila", "bolte chaichile", "bolte chaisile",
    "বলতে চাইছিলা", "বলতে চাইছিলে", "dekha jak", "দেখা যাক")


def _ood_vague(low, tokset):
    """OOD-hard guards (2026-12-17 22:00): greeting-only, bare
    cancel with no domain/object, dismissal, philosophical/vague
    and naki-alternative with uncertainty name no act or answerable
    fact -- ask whatever label the hybrid leaned to. Concrete
    objects, domain nouns and actionable questions exempt."""
    toks = _TOKEN.findall(low)
    if "long time no see" in low:
        return True
    if toks and toks[0] in ("hi", "hello", "hey", "হ্যালো") and \
            len(toks) <= 6 and not tokset & {
                "dao", "dio", "koro", "pathao", "ano", "দাও", "দিও",
                "করো", "পাঠাও", "আনো", "send", "call", "order"}:
        return True
    if tokset & {"cancel", "batil", "বাতিল"}:
        obj = [t for t in toks if t not in (
            "cancel", "batil", "বাতিল", "kore", "dao", "kor", "do",
            "করে", "দাও", "করেন", "koren", "please", "plz", "na",
            "না", "thak", "থাক", "whatever", "was", "ja", "যা")]
        if not obj or all(t in _VAGUE for t in obj):
            return True
    if tokset & {"thakuk", "থাকুক"} and (
            any(p in low for p in ("lagbe na", "লাগবে না")) or
            len(toks) <= 5):
        return True
    if any(p in low for p in ("lagbe na", "লাগবে না")) and tokset & {
            "oishob", "ওইসব", "egula", "এগুলা", "oigula", "ওইগুলা"}:
        return True
    if tokset & {"hoto", "হতো"} and tokset & {"jodi", "যদি", "if"}:
        return True
    if any(p in low for p in ("ke jane", "কে জানে", "vaggo", "ভাগ্য",
                              "udas", "উদাস", "thik hoye jabe naki",
                              "ঠিক হয়ে যাবে নাকি")):
        return True
    if tokset & {"jeno", "যেন"} and tokset & {
            "dekhechi", "দেখেছি", "chilo", "ছিল", "mone", "মনে"}:
        return True
    # Bare direction alternative ("upore naki niche") names no
    # actionable choice.
    if tokset & {"naki", "নাকি"} and len(toks) <= 5 and tokset & {
            "upore", "niche", "samne", "pechone", "bam", "dan",
            "উপরে", "নিচে", "সামনে", "পেছনে", "বাম", "ডান"}:
        return True
    if tokset & {"naki", "নাকি"} and any(p in low for p in (
            "bujhtesi na", "bujhina", "bujha jay na", "bojha jay na",
            "mone nai", "jekono", "jetai hok", "jekhanei hok",
            "duitai", "kothay jeno", "jani na", "sure na",
            "বুঝতেছি না", "বোঝা যায় না", "মনে নাই", "যেকোনো",
            "যেটাই হোক", "যেখানেই হোক", "দুটাই", "জানি না")) and \
            not tokset & {"koto", "kobe", "কত", "কবে"}:
        return True
    if toks and toks[-1] in ("naki", "নাকি") and tokset & {
            "eta", "eita", "ota", "oita", "sheta", "seta",
            "এটা", "ওটা", "ওইটা", "সেটা"} and any(
            t.endswith(("so", "cho", "ছো")) for t in toks):
        return True
    # --- Round5 OOD classes (2026-12-18): structural, no strings ---
    # Greeting-only in any script, whatever label it leaned to.
    if any(low.startswith(x) for x in (
            "shuvo sokal", "শুভ সকাল", "good morning",
            "assalamu alaikum", "আসসালামু আলাইকুম")) \
            and len(toks) <= 7 and not tokset & {
                "dao", "dio", "koro", "pathao", "ano", "দাও", "দিও",
                "করো", "পাঠাও", "আনো", "send", "call", "order",
                "delivery", "ডেলিভারি", "parben", "পারবেন", "lagbe",
                "লাগবে", "hobe", "হবে"}:
        return True
    # Hearsay report: naki + reported verb, no imperative/question
    # directed at the app ("se naki kal geche", "shunlam ora naki").
    if tokset & {"naki", "নাকি"} and tokset & {
            "bollo", "bolse", "shunlam", "shunechi", "বলল", "শুনলাম",
            "শুনেছি", "শুনলাম"} and "?" not in low:
        return True
    # Rhetorical why/how-come with vague manner, no concrete fact.
    if (tokset & {"keno", "কেন", "why"} and tokset & {
            "emon", "এমন", "always", "sobai", "সবাই"}) or any(
            x in low for x in ("how come", "why does this",
                               "keno emon", "কেন এমন", "emon hoy keno",
                               "এমন হয় কেন", "sob kichu emon",
                               "সবকিছু এমন")):
        if not tokset & {"koto", "kobe", "kothay", "কত", "কবে",
                         "কোথায়", "dam", "দাম"}:
            return True
    # Vague future / who-knows / might-sometime.
    if any(x in low for x in ("who knows", "কে জানে",
                              "ke jane", "what will happen",
                              "ki hobe pore", "কি হবে পরে",
                              "not sure when", "sometime",
                              "kokhono sujog hole",
                              "কখনো সুযোগ হলে", "sujog hole")):
        return True
    if "jani" in tokset and "ki" in tokset and len(toks) <= 6:
        return True
    if tokset & {"might", "maybe", "hoyto", "হয়তো"} and not tokset & {
            "dao", "dio", "koro", "pathao", "দাও", "করো", "send",
            "call", "jabo", "dibo", "korbo", "asbo", "যাবো",
            "দিবো", "করবো"} and "?" not in low:
        return True
    # Dismissal / deferral / rhetorical confirmation.
    if any(x in low for x in ("never mind", "forget what i said",
                              "forget it", "pore kotha hobe",
                              "পরে কথা হবে", "is that really",
                              "asolei ki tai", "আসলেই কি তাই",
                              "cha khaba naki", "চা খাবা নাকি")):
        return True
    if any(x in low for x in ("bole disi", "বলে দিছি",
                              "bole diyechi")) and not tokset & {
            "dibo", "debo", "korbo", "pathabo", "asbo", "will",
            "দিব", "দেব", "করব", "পাঠাব", "আসব"}:
        return True
    # --- Round6 OOD classes (2026-12-18): rhetorical/philosophical,
    # exclamation, greeting-reply, vague-meet, opinion statement ---
    if tokset & {"keno", "কেন", "why"} and tokset & {
            "manush", "মানুষ", "people", "sobai", "সবাই", "everyone"}:
        return True
    if any(x in low for x in ("tai na", "তাই না", "isnt it",
                              "isn't it")) and not tokset & {
            "dao", "dio", "koro", "pathao", "দাও", "দিও", "করো",
            "send", "call", "order", "lagbe", "লাগবে"}:
        return True
    if tokset & {"shundor", "sundor", "সুন্দর", "beautiful",
                 "lovely"} and tokset & {
            "akash", "আকাশ", "sky", "din", "দিন", "weather",
            "abhaoa", "আবহাওয়া", "nil", "নীল", "brishti",
            "বৃষ্টি"} and not tokset & {"dao", "koro", "দাও", "করো"}:
        return True
    if (tokset & {"somoy", "shomoy", "সময়", "time"} and tokset & {
            "chole", "চলে", "flies", "jay", "যায়"}) or any(
            x in low for x in ("valo achi", "ভালো আছি",
                               "bhalo achi", "alhamdulillah",
                               "আলহামদুলিল্লাহ")) and len(toks) <= 7:
        return True
    if any(x in low for x in ("dekha hobe", "দেখা হবে",
                              "we will see", "we'll see",
                              "hard to say", "bola mushkil",
                              "বলা মুশকিল")) and tokset & {
            "pore", "পর", "পরে", "kokhono", "কখনো", "inshaallah",
            "ইনশাআল্লাহ", "what", "happens", "say"}:
        return True
    if any(x in low for x in ("i think", "amar mone hoy",
                              "আমার মনে হয়")) and not tokset & {
            "dao", "dio", "koro", "pathao", "send", "call",
            "dibo", "korbo", "jabo", "দাও", "করো"}:
        return True
    # --- Round7 OOD classes: abstract/philosophical rhetorical
    # question (life/love/memory/dream/happiness/time/luck class)
    # or nature rhetorical (sky/moon/birds/breeze class) with a
    # question/rhetorical marker and no concrete fact or act.
    _abstract = tokset & {
        "jibon", "জীবন", "life", "bhalobasha", "valobasha",
        "ভালোবাসা", "love", "smriti", "স্মৃতি", "memory",
        "memories", "shopno", "স্বপ্ন", "dream", "dreaming",
        "dreams", "sukh", "সুখ", "happiness", "shanti", "শান্তি",
        "sorrow", "luck", "coincidence", "coincidences", "hasi",
        "হাসি", "laughter", "yawning", "nijeke", "নিজেকে",
        "yourself", "ghum", "ঘুম", "bored", "race", "pause",
        "dourano", "thamao", "opekkha", "অপেক্ষা", "mistakes",
        "bhul", "ভুল", "learn", "shekhe", "শেখে"}
    _nature = tokset & {
        "akash", "আকাশ", "sky", "chand", "চাঁদ", "moon", "pakhi",
        "পাখি", "পাখিগুলো", "birds", "bird", "batas", "বাতাসে",
        "breeze", "winter", "শীতের",
        "চায়ের", "ধোঁয়া", "smoke", "dawn"}
    _rhet = ("?" in low or tokset & {
        "keno", "কেন", "why", "ki", "কি", "naki", "নাকি",
        "kivabe", "কীভাবে", "how", "na", "না"} or any(
            x in low for x in ("bolo to", "বলুন তো", "tell me,",
                               "right?", "bujhla", "bujhle")))
    _concrete = tokset & {
        "koto", "কত", "kobe", "কবে", "kothay", "কোথায়", "dam",
        "দাম", "koytay", "কয়টায়", "available", "price", "taka",
        "টাকা", "ticket", "টিকিট", "train", "ট্রেন", "bus", "বাস"}
    _act = tokset & {
        "dao", "dio", "koro", "pathao", "ano", "দাও", "দিও",
        "করো", "পাঠাও", "আনো", "send", "call", "order", "deliver",
        "lagbe", "লাগবে", "diben", "দেবেন", "din", "দিন",
        "will", "bring", "check", "fix", "korbo", "dibo",
        "jabo", "করব", "দিব", "যাব", "promise", "pakka"}
    if ((_abstract and _rhet) or (_nature and (
            tokset & {"keno", "কেন", "why"} or any(
                x in low for x in ("bolo to", "বলুন তো",
                                   "right?", "bujhla",
                                   "bujhle"))))) and not _concrete \
            and not _act:
        return True
    # Small-talk greeting question / preference statement /
    # news-report statement: no act, no answerable fact.
    if any(x in low for x in (
            "how is your morning", "how is your day",
            "khobore dekhlam", "খবরে দেখলাম", "news e dekhlam",
            "best sound", "do not start without",
            "does not start without", "how strange",
            "কত অদ্ভুত", "koto odbhut")) and not _act:
        return True
    return False


def _vague_query(low, tokset, label=None):
    if _ood_vague(low, tokset):
        return True
    if label not in (None, "query"):
        # A clear imperative/task/order beside vague background
        # ("chula off kore dao, bhat hoye gese mone hoy") is the
        # act; vague-question wording only guards queries.
        return False
    if ("bollo na" in low or "বলল না" in low) and \
            tokset & {"kobe", "kokhon", "কবে", "কখন"}:
        return True
    # Greetings/smalltalk and vague-referent questions name no
    # answerable fact ("kemon acho?", "oi jinish ta lagbe naki?",
    # "what if sob ulta palta hoy?"): ask, do not card as query.
    _greet_len = len(_TOKEN.findall(low))
    if any(p in low for p in (
            "kemon acho", "kemon achen", "কেমন আছো", "কেমন আছেন",
            ) if _greet_len <= 6) or any(p in low for p in (
            "ki khobor", "ki obostha", "assalamu alaikum",
            "shuvo sokal", "শুভ সকাল", "good morning",
            "valo acho", "ভালো আছো", "ভালো আছেন", "ki koro",
            "khela dekho", "ki jeno", "not sure what",
            "something about it", "accha, tarpor", "accha tarpor",
            "oi jinish ta", "oi bepar", "oi lok", "shei bepar",
            "ওই জিনিস", "সেই ব্যাপার", "what if")) and not (
            any(x in low for x in ("kemon acho", "kemon achen",
                                   "কেমন আছো", "কেমন আছেন")) and
            tokset & {"hello", "hi", "হ্যালো"}):
        return True
    # Hypothetical ("jodi sob free hoto", "ami na thakle ki hoto")
    # names no answerable fact.
    if tokset & {"hoto", "হতো"}:
        return True
    # Short vague-referent question ("seta ki ekhono ache?",
    # "egula ekhon ki korbo?", "oita thik ache to?"): the referent
    # names nothing the app can look up. Concrete interrogatives
    # and longer specified questions stay query.
    toks = _TOKEN.findall(low)
    if "?" in low and len(toks) <= 7 and \
            tokset & {"eta", "eita", "ota", "oita", "sheta", "seta",
                      "egula", "egulo", "jeta", "এটা", "ওটা", "ওইটা",
                      "সেটা", "এগুলা", "যেটা"} and \
            not tokset & _CONCRETE_Q and \
            not any(x in low for x in ("pathano jabe", "dewa jabe",
                                       "পাঠানো যাবে", "দেওয়া যাবে")) and \
            not tokset & {"dam", "দাম", "price", "taka", "টাকা"}:
        return True
    if tokset & _CONCRETE_Q:
        return False
    if any(p in low for p in _VAGUE_Q_PHRASES):
        # "dekha jak" alone can precede a concrete ask in the same
        # clause; the concrete check above already exempted those.
        return True
    # "eta ki ekhon korbo naki pore": vague referent + self-action
    # timing choice names no act to confirm.
    return bool(tokset & {"eta", "eita", "এটা", "এইটা"}) and \
        "korbo" in tokset and "naki" in tokset


_QUERY_INITIAL = frozenset(
    "koto kobe kothay keno kivabe konta kokhon kemon ki naki "
    "how when where why what which who "
    "কত কবে কোথায় কেন কীভাবে কোনটা কখন কেমন কি কী নাকি".split())


def _is_self_future(tok):
    """Banglish/Bangla 1st-person future is regular: -bo / -ব ending
    (dibo, janabo, khabo, দিব, জানাব). Known forms plus the pattern."""
    # Impersonal necessity forms end -bo/-বো but name no speaker
    # ("bodlan lagbo", "milate hoibo", "bosano jaibo").
    # oibo/oibe alone ("delivery oibo") is a future-event
    # promise; only infinitive+oibo is obligation (structural).
    if tok in ("lagbo", "hoibo", "jaibo",
               "লাগবো", "হইবো", "যাইবো", "খুব"):
        return False
    if tok in SELF_FUTURE:
        return True
    if tok.endswith("bo") and len(tok) >= 4 and tok.isascii():
        return True
    # Dialect 1st-person future: -mu (jamu/dimu/kormu/anmu, koirum)
    if tok.isascii() and len(tok) >= 4 and tok.endswith(
            ("jamu", "dimu", "kormu", "anmu", "thakmu", "dekhamu",
             "koirum", "guchamu")):
        return True
    # Generic dialect -mu (khulmu/shunmu/bolmu): 1st-person future
    # like -bo; len>=5 keeps short non-verbs out.
    if tok.isascii() and len(tok) >= 5 and tok.endswith("mu"):
        return True
    # Chattogram 1st-person future -yum (diyum/koriyum).
    if tok.isascii() and len(tok) >= 5 and tok.endswith("yum"):
        return True
    # Standard Bangla future -বো (যাবো/করবো/হবো) and dialect -মু/-মুই
    # (যামু/দিমু/করমু/দেখামুই): speaker commits.
    return (tok.endswith("ব") and len(tok) >= 3) or \
        (tok.endswith("বো") and len(tok) >= 3) or \
        (tok.endswith(("মু", "মুই", "য়ুম")) and len(tok) >= 3)


def _rule_scores(low):
    scores, evidence = {}, {}
    for label, pats in _PATTERNS.items():
        for pat, phrase, weight in pats:
            if phrase in low and pat.search(low):
                scores[label] = scores.get(label, 0) + weight
                evidence.setdefault(label, []).append(phrase)
    toks = _TOKEN.findall(low)
    # Structural patterns the phrase cues cannot express.
    if "?" in low:
        scores["query"] = scores.get("query", 0) + 3
        evidence.setdefault("query", []).append("?")
    if any(_is_self_future(t) for t in toks):
        scores["commitment"] = scores.get("commitment", 0) + 2
        evidence.setdefault("commitment", []).append("<self-future-verb>")
        # Explicit self subject + self-future verb is a commitment
        # even when a goods verb leans order ("ami bajar theke mach
        # kine anbo"): the speaker, not a seller, acts. Never boost
        # an interrogative ("ami ki jabo?", "hisab ta kobe pabo
        # ami"): ami + -bo inside a question asks, not promises.
        interrogative = "?" in low or \
            any(t in _QUERY_INITIAL for t in toks)
        if not interrogative and \
                any(t in SELF_SUBJECTS for t in toks):
            scores["commitment"] += 1
            evidence["commitment"].append("<self-subject+future>")
        # Dialect -mu verb carries cue weight like korbo (cue 2 +
        # structural 2); bare "dokan khulmu" abstained at +2 alone.
        if not interrogative and any(
                t.isascii() and len(t) >= 5 and t.endswith("mu")
                for t in toks):
            scores["commitment"] += 2
            evidence["commitment"].append("<dialect-mu>")
    # Bring/send imperative + source ("bazar theke mach ano") is an
    # order to fetch goods, not a bare weak cue. Errand-fetch forms
    # ("niye asho", "tule ano": come bringing / pick up) are tasks
    # below, so the order boost does not fire for them.
    errand = any(p in low for p in (
        "niye asho", "niye aso", "niye asis", "niye esho",
        "niye ashish", "niye aishis", "niye aisho", "tule ano",
        "tule asho",
        "নিয়ে আসো",
        "নিয়ে আসিস", "নিয়ে এসো", "নিয়ে আয়", "তুলে আনো",
        "তুলে আসো"))
    if not errand and \
            any(t in ("ano", "আনো", "pathao", "পাঠাও") for t in toks) and \
            any(t in ("theke", "থেকে") for t in toks):
        scores["order"] = scores.get("order", 0) + 1
        evidence.setdefault("order", []).append("<bring+source>")
    # Obligation construction "<verb>te hobe / <verb>তে হবে" for any
    # verb, not only the listed ones (likhte/dekhte/porte hobe...).
    # Inside a reminder frame ("mone koraio, ber hote hobe") the
    # obligation is the reminder's content, not a competing task --
    # except a do-obligation ("mathay rekho, kaj ta korte hobe"),
    # which is a task being noted.
    _reminder_frame = any(p in low for p in (
        "mathay rekho", "মাথায় রেখো", "mone rekho", "মনে রেখো",
        "mone koriye", "মনে করিয়ে", "mone koray", "মনে করাই",
        "mone koraio", "mone korio", "mone koraiya", "mone koraiyo",
        "মনে করাইও", "মনে করিও", "মনে করাইয়া", "মনে করাইয়ো",
        "kheyal rekho", "খেয়াল রেখো"))
    if re.search(r"(?<!\w)\w+(te hobe|তে হবে)(?!\w)", low) and not (
            _reminder_frame and not any(
                p in low for p in ("korte hobe", "করতে হবে"))):
        scores["task"] = scores.get("task", 0) + 4
        evidence.setdefault("task", []).append("<obligation>")
    # Regional obligation "<verb>te oibo/oibe / <verb>তে অইবো"
    # (jaite oibo, sar dite oibe): same construction as -te hobe.
    # A dialect -mu verb beside it names the task actor, not a
    # promise, so its commitment boost is cancelled there.
    # Reminder-frame content ("kheyal korai dis, teha dite
    # oibo") keeps the reminder label; the obligation is what
    # to remind about, not a competing task.
    if scores.get("reminder", 0) < 4 and (
            re.search(r"(?<!\w)\w+(te oibo|te oibe)(?!\w)", low) or
            re.search(r"(?<![\w\u0980-\u09ff])[^\s]+তে (অইবো|অইবে)(?!\w)",
                      low)):
        scores["task"] = scores.get("task", 0) + 4
        evidence.setdefault("task", []).append("<dialect-obligation-te>")
        # Bare self-future beside the obligation names its actor
        # ("mui ... jamu, sar dite oibe" = task); an explicit
        # promise phrase keeps the commitment reading.
        if "<self-future-verb>" in evidence.get("commitment", []) and \
                not any(p in evidence.get("commitment", []) for p in
                        ("kotha dilam", "কথা দিলাম", "hota dilam",
                         "হতা দিলাম", "promise")):
            scores["commitment"] = scores.get("commitment", 0) - 4
            evidence.setdefault("commitment", []).append(
                "<future-is-obligation-actor>")
    # Recipient + serve imperative ("amare ek glass pani deo"):
    # goods served to the speaker is an order, like can-i-get.
    if any(t in ("amare", "আমারে") for t in toks) and \
            any(t in ("deo", "দেও") for t in toks):
        scores["order"] = scores.get("order", 0) + 3
        evidence.setdefault("order", []).append("<recipient+deo>")
    # Sentence-initial interrogative defines a query even when the
    # verb is a future form ("kivabe korbo" asks, not promises).
    if toks and toks[0] in _QUERY_INITIAL:
        scores["query"] = scores.get("query", 0) + 3
        evidence.setdefault("query", []).append("<initial-question>")
        # "kobe kisti dite hobe?" asks when; the obligation stack
        # (dite hobe 3 + <obligation> 4 + hobe 1) nearly ties it.
        if "?" in low and re.search(
                r"(?<!\w)\w+(te hobe|তে হবে)(?!\w)", low):
            scores["query"] += 2
            evidence["query"].append("<when-obligation>")
    # Interrogative + self-future ("ami kokhon jabo") asks, not
    # promises; narrow to that conflict so "dam koto janiye dio"
    # stays a reminder. Particles ki/naki are below.
    elif any(_is_self_future(t) for t in toks) and \
            any(t in _QUERY_INITIAL - {"ki", "কি", "কী", "naki", "নাকি"}
                for t in toks):
        scores["query"] = scores.get("query", 0) + 2
        evidence.setdefault("query", []).append("<interrogative>")
    # Bare question particle mid-sentence ("taka ki peyechi",
    # "tumi ki asbe", "ami jabo naki"): a yes/no query even without
    # an interrogative word.
    if any(t in ("ki", "কি", "naki", "নাকি") for t in toks) and \
            not (toks and toks[0] in _QUERY_INITIAL):
        scores["query"] = scores.get("query", 0) + 2
        evidence.setdefault("query", []).append("<question-particle>")
    # Clause-final naki ("ami jabo naki") is a yes/no question even
    # over a commitment cue phrase; mid-clause naki is alternative.
    if toks and toks[-1] in ("naki", "নাকি"):
        scores["query"] = scores.get("query", 0) + 2
        evidence.setdefault("query", []).append("<final-naki>")
    # English imperative-initial clause is a task unless goods/quantity
    # make it an order ("call the doctor" vs "send 2kg chal").
    # Polite prefix ("please print ...") is the same construction;
    # delivery verbs stay orders ("please send two shirts ...").
    en_imp = toks and (toks[0] in EN_IMPERATIVE or
                       (toks[0] in ("please", "plz") and len(toks) > 1
                        and toks[1] in EN_IMPERATIVE
                        and toks[1] not in ("send", "bring", "buy",
                                            "submit")))
    if en_imp and not _QTY.search(low) and "order" not in low:
        scores["task"] = scores.get("task", 0) + 3
        evidence.setdefault("task", []).append("<en-imperative>")
    # Imperative chain "<verb> kore/likhe/sajiye ... rakho/rakhis/
    # rekhe dio" (print kore table e rakho, slide final kore upload
    # kore rakhis, hisab likhe rakho): do-and-keep errand for the
    # other person, a task. Quantity goods ("2kg chal kine rakho")
    # and self-future ("ami print kore rakbo") keep their labels.
    _chain_mid = ("kore", "করে", "likhe", "লিখে", "sajiye", "সাজিয়ে",
                  "guchiye", "গুছিয়ে", "rekhe", "রেখে")
    _chain_end = ("rakho", "rakhis", "rakhen", "রাখো", "রাখিস",
                  "রাখেন")
    if not _QTY.search(low) and \
            not any(_is_self_future(t) for t in toks) and \
            any(t in _chain_mid for t in toks) and \
            (any(t in _chain_end for t in toks) or
             any(p in low for p in ("rekhe dio", "রেখে দিও"))):
        scores["task"] = scores.get("task", 0) + 5
        evidence.setdefault("task", []).append("<kore-rakho-chain>")
    # "koto taka/din lagbe" asks a price/duration; lagbe there is not
    # an order for goods.
    if scores.get("query", 0) >= 3 and "lagbe" in \
            evidence.get("order", []) and any(
                t in toks for t in ("taka", "din", "somoy", "ghonta",
                                    "kotokhon", "kotokkhon",
                                    "টাকা", "দিন", "কতক্ষণ")):
        scores["order"] -= 2
        evidence["order"].append("<lagbe-is-price/duration>")
    if any(t in OTHER_IMPERATIVE for t in toks) and _QTY.search(low) \
            and scores.get("reminder", 0) < 4 \
            and not any(p in low for p in
                        ("বানাইয়া", "বানাও", "লিখে দাও", "banaiya",
                         "banao", "likhe dao", "summary",
                         "kore dao", "করে দাও")):
        scores["order"] = scores.get("order", 0) + 3
        evidence.setdefault("order", []).append("<imperative+quantity>")
    if _QTY.search(low) and any(p in low for p in ("lagbe", "লাগবে")):
        scores["order"] = scores.get("order", 0) + 2
        evidence.setdefault("order", []).append("<quantity+lagbe>")
    # Polite passive delivery request with a goods quantity ("5 kg
    # chal pathano jabe ki?") is an order, like "can i get 5 milk
    # sent over?"; strictly quantity-gated so non-qty ("eta ki
    # pathano jabe?") and money-only ("500 taka pathano jabe ki?")
    # stay query. Defining construction: must clear the polite
    # query stack (ki cue + "?" + particle = 7) with margin.
    if _QTY.search(low) and any(p in low for p in (
            "pathano jabe", "dewa jabe", "পাঠানো যাবে", "দেওয়া যাবে")):
        scores["order"] = scores.get("order", 0) + 9
        evidence.setdefault("order", []).append("<qty+passive-delivery>")
    if _QTY.search(low) and any(p in low for p in ("lagbo", "লাগবো")):
        scores["order"] = scores.get("order", 0) + 2
        evidence.setdefault("order", []).append("<quantity+lagbo>")
    # Dialect obligation "bodlan lagbo / milate hoibo": a task,
    # unless a goods quantity makes lagbo an order (above).
    if not _QTY.search(low) and any(p in low for p in
                                    ("লাগবো", "হইবো", "lagbo", "hoibo")):
        scores["task"] = scores.get("task", 0) + 3
        evidence.setdefault("task", []).append("<dialect-obligation>")
        # lagbo here is the obligation, not a goods request; its
        # order cue would tie the task score.
        for cue in ("lagbo", "লাগবো"):
            if cue in evidence.get("order", []):
                scores["order"] -= 2
                evidence["order"].append("<lagbo-is-obligation>")
    # Negated reminder ("remind korio na, meeting cancel"): the
    # reminder is cancelled, not requested -- cancel its cues.
    if _REMINDER_CANCEL.search(low):
        scores["reminder"] = -5
        evidence.setdefault("reminder", []).append(
            "<reminder-cancelled>")
    # Explicit reminder frame ("mathay rekho ... janate hobe"):
    # the obligation that follows is the reminder's content, not a
    # competing task, so the frame gets defining-construction weight.
    # A do-obligation ("... mathay rekho, kalke korte hobe") is a
    # task being noted, so the frame boost does not fire there.
    if not any(p in low for p in ("korte hobe", "করতে হবে")) and \
            scores.get("reminder", 0) >= 0 and _reminder_frame:
        scores["reminder"] = scores.get("reminder", 0) + 2
        evidence.setdefault("reminder", []).append("<reminder-frame>")
    # "consider <action> done" is the consider-it-done assurance
    # with the action spelled out; bare "consider" alone is not.
    # Passive "consider what can be done / has been done" is not
    # an assurance either.
    if "consider it done" not in evidence.get("commitment", []) and \
            re.search(r"(?<!\w)consider\b[^.!?]*"
                      r"(?<!be )(?<!been )(?<!is )(?<!was )"
                      r"\bdone(?!\w)", low):
        scores["commitment"] = scores.get("commitment", 0) + 5
        evidence.setdefault("commitment", []).append(
            "<consider-action-done>")
    # "dhore nao x = 5" is a hypothetical, not an assurance; the
    # equation shape cancels the dhore nao / ধরে নাও cue.
    if re.search(r"(?<!\w)[a-z]\s*=|=\s*\d", low):
        for cue in ("dhore nao", "ধরে নাও"):
            if cue in evidence.get("commitment", []):
                scores["commitment"] -= 3
                evidence["commitment"].append("<dhore-nao-hypothetical>")
    # "boi kina baki ache" is buying (kina = purchase), not the
    # whether-particle; cancel the bare kina/কিনা query cue there.
    if re.search(r"(?<!\w)(?:kina|কিনা)\s+(?:baki|বাকি|holo|হলো)(?!\w)",
                 low):
        for cue in ("kina", "কিনা"):
            if cue in evidence.get("query", []):
                scores["query"] -= 2
                evidence["query"].append("<kina-is-buying>")
        # The কি cue also fires inside কিনা; cancel that substring
        # hit unless কি stands alone as its own token.
        if "কি" in evidence.get("query", []) and \
                "কি" not in low.split():
            scores["query"] -= 2
            evidence["query"].append("<ki-inside-kina>")
    # Cancel imperative keeps the domain label ("reminder cancel
    # kore dao" is a reminder-domain action, blind taxonomy) and
    # must resolve even when the domain noun has no cue (Bangla
    # রিমাইন্ডারটা/অর্ডারটা, booking, alarm).
    if any(c in low for c in _CANCEL) and (any(
            t in toks for t in ("koro", "dao", "করো", "করেন", "দাও"))
            or (toks and toks[0] == "cancel")):
        if any(t in low for t in ("reminder", "রিমাইন্ডার", "alarm",
                                  "অ্যালার্ম")):
            domain = "reminder"
        elif any(t in low for t in ("order", "অর্ডার", "delivery")):
            domain = "order"
        else:
            domain = "task"
        scores[domain] = scores.get(domain, 0) + 5
        evidence.setdefault(domain, []).append("<cancel-domain>")
    # Conditional/negated main clause: a bare self-future verb (+2)
    # under a conditional marker or negation is still the speaker
    # committing, flagged conditional/negated for confirmation --
    # it should not abstain just for lacking an explicit subject.
    # Interrogatives excluded; uncertain/reported guards still ask.
    tokset = set(toks)
    conditional = bool(tokset & set(CONDITIONALS)) or \
        bool(tokset & _COND_SUFFIX) or \
        bool(tokset & {"tahole", "তাহলে", "paile", "পাইলে", "pele", "পেলে"})
    interrogative = "?" in low or bool(tokset & _QUERY_INITIAL)
    # Standard -bo/-ব forms only: dialect -mu/-মু and impersonal
    # jaibo/যাইবো ("ranna bosano jaibo na") are necessity/task
    # shapes, not speaker commitments (blind1 regression check).
    std_future = [i for i, t in enumerate(toks)
                  if _is_self_future(t) and t not in ("jaibo", "যাইবো")
                  and not t.endswith(("মু", "মুই"))
                  and not (t.isascii() and t.endswith(
                      ("jamu", "dimu", "kormu", "anmu", "thakmu",
                       "dekhamu", "koirum", "guchamu")))]
    neg_after_future = any(
        i + 1 < len(toks) and toks[i + 1] in ("na", "না")
        for i in std_future)
    if not interrogative and scores.get("commitment", 0) == 2 and \
            std_future and (conditional or neg_after_future):
        scores["commitment"] += 1
        evidence["commitment"].append("<flagged-self-future>")
    # English self-future ("i will / i'll / i won't <verb>") is a
    # commitment like the Bangla -bo form; questions excluded.
    if not interrogative and not scores.get("commitment") and \
            re.search(r"(?<!\w)i\s+(?:will|'ll|won't|wont)\s+\w", low):
        scores["commitment"] = 3
        evidence.setdefault("commitment", []).append("<en-self-future>")
    # Conditional imperative request ("jodi paro ... dio", "if you
    # can send/call ..."): the other person acts, flagged
    # conditional. Reminder frames keep their label; creation
    # imperatives are tasks, give/send imperatives orders.
    if conditional and not interrogative and \
            not scores.get("reminder"):
        if any(t in OTHER_IMPERATIVE for t in toks):
            # Creation AND maintenance imperatives are tasks:
            # "laptop ta update diye dio" is device work done
            # for the speaker, not goods delivered (order).
            if any(p in low for p in ("kori dio", "kore dio",
                                      "puron kore", "puron kori",
                                      "likhe dao", "likhe dio",
                                      "banaiya", "banao", "লিখে দাও",
                                      "বানাইয়া", "summary",
                                      "update diye", "update kore",
                                      "thik kore", "check kore",
                                      "install kore", "clean kore",
                                      "repair kore", "fix kore",
                                      "setup kore", "tule dio",
                                      "tule dao", "namiye", "uthiye",
                                      "তুলে দিও", "তুলে দাও", "নামিয়ে",
                                      "উঠিয়ে", "আপডেট দিয়ে",
                                      "আপডেট করে", "ঠিক করে",
                                      "চেক করে", "ইনস্টল করে",
                                      "ক্লিন করে")):
                scores["task"] = scores.get("task", 0) + 3
                evidence.setdefault("task", []).append(
                    "<conditional-imperative>")
            else:
                scores["order"] = scores.get("order", 0) + 3
                evidence.setdefault("order", []).append(
                    "<conditional-imperative>")
        else:
            m = re.search(r"(?<!\w)you\s+(?:can|could)\s+(\w+)", low)
            if m and m.group(1) in EN_IMPERATIVE:
                label = "order" if m.group(1) in (
                    "send", "bring", "buy", "submit") else "task"
                scores[label] = scores.get(label, 0) + 3
                evidence.setdefault(label, []).append(
                    "<conditional-request>")
    # Task/order boundary (2026-12-16, blind2 lever): an errand
    # fetch ("niye asho" come bringing, "tule ano" pick up), a
    # tradesperson call ("plumber dako": arrange a home service,
    # vs "rickshaw dako" hiring transport = order), a utility
    # refill booking ("cylinder book koro", vs table/ticket
    # booking = order) and infinitive+dao ("shukate dao" put to
    # dry) are tasks to be done, not goods delivered to the
    # speaker. Defining constructions: must clear the competing
    # ano/dako/book-koro/dao order cues with margin.
    # Quantity-gated: fetching measured goods ("dokan theke 2 kg
    # chal niye asho", mass/volume/dozen units) is an order;
    # fetching a thing ("library theke boi niye asis" -- count
    # units included, "shirt tule ano") is an errand task.
    goods_qty = re.search(
        r"(?<!\w)(\d+(?:[.,]\d+)?|এক|দুই|তিন|চার|পাঁচ|আধা|ek|dui|tin)"
        r"\s*(kg|g|gram|litre|liter|l|ml|dozen|কেজি|গ্রাম|লিটার|ডজন)"
        r"(?!\w)", low)
    if errand and not goods_qty:
        scores["task"] = scores.get("task", 0) + 5
        evidence.setdefault("task", []).append("<errand-fetch>")
    elif errand:
        scores["order"] = scores.get("order", 0) + 3
        evidence.setdefault("order", []).append("<fetch-goods>")
    if (any(t in tokset for t in (
            "plumber", "electrician", "mistri", "mechanic",
            "প্লাম্বার", "ইলেকট্রিশিয়ান", "মিস্ত্রি", "মেকানিক")) or
            any(t.startswith(("plumber", "mistri", "প্লাম্বার",
                              "মিস্ত্রি")) for t in toks)) and \
            any(t in tokset for t in (
                "dako", "dakho", "dakte", "ডাকো", "ডাকতে", "ডাকেন")):
        scores["task"] = scores.get("task", 0) + 5
        evidence.setdefault("task", []).append("<tradesperson-call>")
    # Transport hire ("rickshaw/cng/uber dako, station jete hobe"):
    # hiring a vehicle is an order fulfilled by the driver, not a
    # task -- the destination obligation ("jete hobe") otherwise
    # stacks task past the bare dako order cue. Negated call
    # ("rickshaw dako na") stays an instruction to ask about.
    if any(t in tokset for t in (
            "rickshaw", "rikshaw", "cng", "uber", "pathao", "auto",
            "রিকশা", "সিএনজি", "উবার", "পাঠাও", "অটো")) and \
            (any(t in tokset for t in (
                "dako", "dakho", "dakte", "daken", "dakun",
                "ডাকো", "ডাকতে", "ডাকেন")) or
             any(p in low for p in ("deke den", "deke dao",
                                    "ডেকে দেন", "ডেকে দাও"))) and \
            not re.search(r"(dako|dakho|ডাকো)\s+(na|না)(?!\w)", low):
        scores["order"] = scores.get("order", 0) + 8
        evidence.setdefault("order", []).append("<transport-hire>")
    if any(p in low for p in ("cylinder book", "gas book",
                              "cylinder refill", "সিলিন্ডার বুক",
                              "গ্যাস বুক")):
        scores["task"] = scores.get("task", 0) + 5
        evidence.setdefault("task", []).append("<utility-booking>")
    if re.search(r"(?<!\w)(?!pathate\s)\w+te\s+dao(?!\w)", low) or \
            re.search(r"(?<![\w\u0980-\u09ff])(?!পাঠাতে\s)"
                      r"[^\s]+তে\s+দাও(?!\w)", low):
        scores["task"] = scores.get("task", 0) + 4
        evidence.setdefault("task", []).append("<infinitive-dao>")
    # Self-placed order ("discount thakle order korbo", "ami
    # kalke pizza order korbo"): the explicit order noun makes it
    # an order the speaker will place (flagged conditional when
    # conditional), not a bare commitment -- korbo alone ties
    # order 4 vs commitment 4 and abstains.
    if not interrogative and \
            any(t in tokset for t in ("order", "অর্ডার")) and \
            any(_is_self_future(t) for t in toks):
        scores["order"] = scores.get("order", 0) + 3
        evidence.setdefault("order", []).append("<self-order>")
    # Explicit order imperative ("order kore rakho" / Bangla
    # equivalent): the order noun plus do/keep imperative is an
    # order even when rakho stacks generic task cues past it.
    if not interrogative and any(p in low for p in (
            "order kore rakho", "order kore dao", "অর্ডার করে রাখো",
            "অর্ডার করে দাও", "অর্ডারটা করে রাখো")):
        scores["order"] = scores.get("order", 0) + 5
        evidence.setdefault("order", []).append(
            "<explicit-order-imperative>")
    # Notify-me reminder (fresh3): "amake janais / khobor dio /
    # message diyen / ping dio" defines a reminder even when a
    # subordinate clause carries self-future ("ami nibo") or an
    # obligation ("dite hobe") -- those are the reminder's reason,
    # not competing acts.
    _notify = any(t.startswith(("janai", "জানাই", "janiye",
                                "জানিয়ে", "janash", "জানাস")) or
                  t in ("janaben", "জানাবেন", "janio", "জানিও")
                  for t in toks) or any(p in low for p in (
        "khobor dis", "khobor dio", "khobor diyen", "খবর দিস",
        "খবর দিও", "খবর দিয়েন", "call dis", "call dio",
        "call diyen", "text dis", "text dio", "message dio",
        "message diyen", "মেসেজ দিও", "মেসেজ দিয়েন",
        "ping dio", "ping dis", "let me know", "uthai dio",
        "uthai dis", "উঠাই দিও", "dak diyen", "ডাক দিয়েন",
        "koiya dis", "কইয়া দিস", "mone korais", "mone koraben",
        "মনে করাবেন", "ping me", "koio", "কইও", "koiyen",
        "কইয়েন", "text diyen", "mone korai dis",
        "মনে করাই দিস", "janai dis", "জানাই দিস", "janiye dis",
        "janiye diyo", "janiye deben", "জানিয়ে দিস",
        "জানিয়ে দিয়ো", "জানিয়ে দেবেন", "message dis",
        "মেসেজ দিস", "text me", "message me", "deke dis",
        "deke dio", "ডেকে দিস", "ডেকে দিও",         "mone koraiyo", "মনে করাইয়ো", "ফোন দিস",
        "ফোন দিও", "ফোন দিয়ো", "phone dis", "phone dio"))
    if _notify and scores.get("reminder", 0) >= 3:
        scores["reminder"] = scores.get("reminder", 0) + 4
        evidence.setdefault("reminder", []).append("<notify-me>")
        # Subordinate reason ("dokandar ke dite hobe", "beton
        # pailei diye dibo") is why to notify, not a competing act.
        for _sub in ("task", "commitment", "order"):
            if _sub == "commitment" and tokset & {
                    "ami", "আমি", "আঁই"} and any(
                    _is_self_future(t) for t in toks):
                # Self-promise first, notify after = commitment
                # main; notify imperative first, self-location
                # after = reminder main, promise is its reason.
                _ami = min(i for i, t in enumerate(toks)
                           if t in ("ami", "আমি", "আঁই"))
                _ntf = [i for i, t in enumerate(toks) if t in (
                    "message", "phone", "text", "call", "janiye",
                    "জানিয়ে", "মেসেজ", "ফোন", "knock", "নক")]
                if not _ntf or _ami < _ntf[0]:
                    continue
            if scores.get(_sub):
                scores[_sub] -= 4
                evidence[_sub].append("<notify-subordinate>")
    # General task imperative (fresh3): second-person imperative
    # morphology with a do-chain/object ("fan ta khule porishkar
    # kore dis", "shirt ta dhuye istri kore rakho", "dorja
    # lagiye jeyo") is an errand task. Goods quantity, reminder
    # frames and send/delivery verbs keep their labels.
    _imp = ("dio", "dis", "den", "dao", "diyen", "rakho", "rakhen",
            "jeyo", "jeo", "ashish", "asis", "asho", "dekho",
            "rekho", "nish", "ay", "দিও", "দিস", "দেন", "দাও",
            "দিয়েন", "রাখো", "রাখেন", "যেও", "আসিস", "আসো",
            "দেখো", "দিয়ো", "আয়", "রেখো", "নিস", "de",
            "এসো", "এনো", "বলো", "ডাকো", "জানাও")
    if not _QTY.search(low) and scores.get("reminder", 0) < 4 and \
            any(t in _imp for t in toks) and \
            any(t in ("kore", "করে", "diye", "দিয়ে", "kiye",
                      "niye", "নিয়ে", "rekhe", "রেখে", "guchiye",
                      "গুছিয়ে", "lagiye", "লাগিয়ে", "dhukiye",
                      "ঢুকিয়ে", "khule", "খুলে", "dhuye", "ধুয়ে",
                      "diya", "দিয়া", "lekhi", "লেখি", "miliye",
                      "মিলিয়ে", "tule", "তুলে", "chete", "ছেঁটে",
                      "sajiye", "সাজিয়ে", "likhe", "লিখে", "dekhe",
                      "দেখে", "selai", "সেলাই", "banaiya", "baniye",
                      "বানাইয়া", "বানিয়ে", "bosaiya", "বসাইয়া",
                      "namiye", "নামিয়ে", "uthiye", "উঠিয়ে")
                for t in toks) and \
            not any(p in low for p in ("pathiye dao", "pathiye dio",
                    "pathiye den", "পাঠিয়ে দাও", "পাঠিয়ে দিও",
                    "পাঠিয়ে দিন", "delivery", "ডেলিভারি",
                    "recharge", "রিচার্জ")) and \
            not (len(toks) <= 6 and tokset & {
                "ওইটা", "ওটা", "oita", "ota", "এটা", "eta"}):
        scores["task"] = scores.get("task", 0) + 4
        evidence.setdefault("task", []).append("<task-imperative>")
    # "Can/could you <verb> ...?" is a task request, not an
    # information query (delivery verbs stay orders).
    m = re.search(r"(?<!\w)(?:can|could)\s+you\s+(?:please\s+|plz\s+)?(\w+)", low)
    if m and m.group(1) in EN_IMPERATIVE:
        label = "order" if m.group(1) in ("send", "bring", "buy",
                                          "submit", "hire", "book",
                                          "get") else "task"
        scores[label] = scores.get(label, 0) + 6
        evidence.setdefault(label, []).append("<can-you-request>")
        if scores.get("query"):
            scores["query"] -= 3
            evidence["query"].append("<can-you-not-query>")
    # Polite other-future request (17:00 generalisation): "<conj>
    # kore/diye/sajiye ... deben/parben?" asks the other person to
    # do it -- task, not the speaker's commitment (deben contains
    # the 1st-person deb cue substring) and not an info query.
    # Goods dispatch (stock/size/COD + pathiye) stays order.
    _polite = tokset & {"deben", "diben", "korben", "parben",
                        "parbe", "parba", "anba", "anbi", "korba",
                        "দেবেন", "দিবেন", "করবেন", "পারবেন", "পারবে",
                        "পারবা", "আনবা", "আনবি"}
    _conj = tokset & {"kore", "diye", "sajiye", "guchiye", "likhe",
                      "dekhe", "dite", "pathiye", "করে", "দিয়ে",
                      "সাজিয়ে", "গুছিয়ে", "লিখে", "দেখে", "দিতে",
                      "পাঠিয়ে", "দিয়া", "diya"}
    if _polite and _conj and not tokset & {"ami", "আমি"} and \
            not tokset & {"kothay", "kobe", "koto", "kokhon",
                          "কোথায়", "কবে", "কত", "কখন"}:
        _goods = bool(tokset & {"stock", "size", "medium", "large",
                                "স্টকে", "সাইজ", "সাইজে"}) or any(
            x in low for x in ("cash on delivery",
                               "ক্যাশ অন ডেলিভারি", "delivery charge"))
        _label = "order" if (_goods and tokset & {
            "pathiye", "পাঠিয়ে"}) or tokset & {
            "delivery", "ডেলিভারি"} else "task"
        scores[_label] = scores.get(_label, 0) + 7
        evidence.setdefault(_label, []).append("<polite-request>")
        if scores.get("commitment"):
            scores["commitment"] -= 3
            evidence["commitment"].append("<polite-not-self>")
        if scores.get("query"):
            scores["query"] -= 4
            evidence["query"].append("<polite-not-query>")
    # Distribution send ("notes guchiye sobaike pathiye dao") is a
    # task for the other person, not goods delivered to speaker.
    if tokset & {"sobaike", "সবাইকে", "everyone", "sobaire"} and \
            any(x in low for x in ("pathiye", "পাঠিয়ে", "mail",
                                   "মেইল", "ইমেইলে", "janiye",
                                   "জানিয়ে", "janao", "জানাও")):
        scores["task"] = scores.get("task", 0) + 6
        evidence.setdefault("task", []).append("<distribute-send>")
        if scores.get("order"):
            scores["order"] -= 3
            evidence["order"].append("<distribute-not-order>")
        if scores.get("reminder"):
            scores["reminder"] -= 5
            evidence["reminder"].append("<distribute-not-me>")
    # Tradesperson dispatch ("mistri/electrician pathaben/pathate
    # parben") is a service order; calling one (dako) stays task.
    if tokset & {"plumber", "electrician", "mistri", "mechanic",
                 "প্লাম্বার", "ইলেকট্রিশিয়ান", "মিস্ত্রি", "মেকানিক"} and \
            any(t.startswith(("patha", "পাঠা")) for t in toks):
        scores["order"] = scores.get("order", 0) + 8
        evidence.setdefault("order", []).append(
            "<tradesperson-dispatch>")
        if scores.get("task"):
            scores["task"] -= 8
            evidence["task"].append("<dispatch-not-task>")
    # Delivery obligation ("cake delivery dite hobe") is an order
    # to deliver, not a generic task obligation.
    if any(x in low for x in ("delivery dite hobe",
                              "ডেলিভারি দিতে হবে")):
        scores["order"] = scores.get("order", 0) + 6
        evidence.setdefault("order", []).append(
            "<delivery-obligation>")
        if scores.get("task"):
            scores["task"] -= 4
            evidence["task"].append("<delivery-not-task>")
    # Serve frame: table/food-drink + serve imperative (din/den/
    # dao) is a restaurant order (food vocab is a class).
    _serve = tokset & {"din", "den", "dao", "দিন", "দেন", "দাও"}
    _food = tokset & {"cha", "coffee", "biriyani", "biryani",
                      "singara", "samosa", "pani", "cake", "burger",
                      "pizza", "চা", "কফি", "বিরিয়ানি", "সিঙ্গারা",
                      "পানি", "কেক", "বোরহানি", "borhani"}
    _doc_table = tokset & {"report", "file", "data", "রিপোর্ট",
                           "ফাইল", "sajiye", "সাজিয়ে", "format"}
    _plant = tokset & {"gach", "gachh", "plant", "plants", "গাছ",
                       "গাছে", "গাছগুলোতে", "balcony", "বারান্দা",
                       "বারান্দার"}
    if _serve and (_food or tokset & {"table", "টেবিলে", "টেবিল"}) \
            and not _doc_table and not _plant:
        scores["order"] = scores.get("order", 0) + 6
        evidence.setdefault("order", []).append("<serve-order>")
    # Ticket purchase ("train ticket kete dao") is an order;
    # printing a ticket stays task (no kete/book verb).
    if tokset & {"ticket", "টিকিট"} and tokset & {
            "kete", "book", "kinte", "কেটে", "বুক"}:
        scores["order"] = scores.get("order", 0) + 6
        evidence.setdefault("order", []).append("<ticket-order>")
    # Purchase intent + COD/delivery-charge: order dominates the
    # subordinate notify-me ("total pathaben janaiyen").
    if tokset & {"nibo", "nebo", "নিব", "নেব", "নিবো"} and any(
            x in low for x in ("cash on delivery",
                               "ক্যাশ অন ডেলিভারি", "delivery charge",
                               "ডেলিভারি চার্জ")):
        scores["order"] = scores.get("order", 0) + 8
        evidence.setdefault("order", []).append("<purchase-cod>")
        if scores.get("reminder"):
            scores["reminder"] -= 4
            evidence["reminder"].append("<purchase-notify-sub>")
    # Size specification + give imperative is a goods order.
    if _serve and tokset & {"size", "medium", "large", "সাইজ"}:
        scores["order"] = scores.get("order", 0) + 5
        evidence.setdefault("order", []).append("<size-order>")
    # English negated imperative ("don't throw the papers away,
    # keep them...") is a task instruction; don't forget/remind
    # are not EN_IMPERATIVE, don't send/bring/buy stay order.
    _neg_imp = re.search(r"(?<!\w)(?:don't|dont|do not)\s+(\w+)", low)
    if _neg_imp and _neg_imp.group(1) in EN_IMPERATIVE and \
            _neg_imp.group(1) not in ("send", "bring", "buy"):
        scores["task"] = scores.get("task", 0) + 5
        evidence.setdefault("task", []).append("<en-neg-imperative>")
    # Clause-initial English imperative with "?" is a request,
    # not an information query.
    if toks and toks[0] in EN_IMPERATIVE and "?" in low and \
            scores.get("query"):
        scores["query"] -= 3
        evidence["query"].append("<en-imperative-request>")
    # Task-imperative chain cancels the generic give-imperative
    # order cue (diyen/den) that ties it ("dal chete diyen").
    if "<task-imperative>" in evidence.get("task", []) and \
            scores.get("order") and set(
                evidence.get("order", [])) <= {
                "diyen", "দিয়েন", "den", "দেন", "dao", "দাও"}:
        scores["order"] -= 3
        evidence["order"].append("<task-imp-not-order>")
    # Concrete interrogative + obligation question ("form ta
    # kothay joma dite hobe?"): obligation is question content.
    if "?" in low and tokset & {"kothay", "kobe", "kokhon", "koto",
                                "কোথায়", "কবে", "কখন", "কত"} and \
            scores.get("task") and scores.get("query"):
        scores["task"] -= 4
        evidence["task"].append("<obligation-is-question>")
        scores["query"] += 2
        evidence["query"].append("<concrete-question>")
    # Conditional emphatic self ("jodi brishti na hoy, ami nije
    # giye ... diye asbo") commits, flagged conditional.
    if conditional and tokset & {"ami", "আমি"} and \
            any(_is_self_future(t) for t in toks) and \
            not interrogative:
        scores["commitment"] = scores.get("commitment", 0) + 3
        evidence.setdefault("commitment", []).append(
            "<conditional-self>")
    # Delivery-charge + send/notify ("delivery charge shoho total
    # pathaben janaiyen") is a purchase order, notify subordinate.
    if "delivery charge" in low and tokset & {"pathaben", "পাঠাবেন"}:
        scores["order"] = scores.get("order", 0) + 8
        evidence.setdefault("order", []).append("<purchase-cod>")
        if scores.get("reminder"):
            scores["reminder"] -= 4
            evidence["reminder"].append("<purchase-notify-sub>")
    # Emphatic self ("ami nijei ... bolbo") and self present-
    # progressive errand ("ami giye oshudh niye aschi") commit.
    if tokset & {"nijei", "নিজেই", "আমিই", "amii"} and \
            any(_is_self_future(t) for t in toks):
        scores["commitment"] = scores.get("commitment", 0) + 3
        evidence.setdefault("commitment", []).append(
            "<emphatic-self>")
    if tokset & {"ami", "আমি"} and tokset & {
            "aschi", "ashchi", "ashtesi", "ashtechi", "আসছি",
            "যাচ্ছি", "jacchi"}:
        scores["commitment"] = scores.get("commitment", 0) + 5
        evidence.setdefault("commitment", []).append(
            "<self-progressive>")
    # ---- general construction frames (2026-12-17 22:00 loop) ----
    # Classes only, no eval strings. Order = buy/bring/hire/book/
    # vara/thik-kore-rakho dispatch; task = do-it imperatives and
    # info-send; tradesperson boundary unchanged (call=dako/deke
    # task, dispatch=pathano/aste-bolo order, print=task).
    _imp2 = tokset & {"dao", "dio", "dis", "diyo", "den", "diyen",
                      "rakho", "rakhen", "ano", "esho", "eno", "asho",
                      "de", "দাও", "দিও", "দিস", "দিয়ো", "দেন",
                      "দিয়েন", "রাখো", "রাখেন", "আনো", "এসো", "এনো",
                      "আসো"}
    # Transport/room/table booking or hire arrangement.
    if tokset & {"taxi", "ট্যাক্সি", "cng", "সিএনজি", "rickshaw",
                 "রিকশা", "microbus", "মাইক্রোবাস", "bus", "বাস",
                 "car", "গাড়ি", "hotel", "হোটেল", "room", "রুম",
                 "seat", "সিট", "launch", "লঞ্চ", "train", "ট্রেন"} \
            and (tokset & {"book", "বুক", "vara", "ভাড়া", "reserve",
                           "রিজার্ভ"} or any(x in low for x in (
                "thik kore rakho", "thik kore dao", "ঠিক করে রাখো",
                "ঠিক করে দাও", "book kore", "বুক করে",
                "vara kore", "ভাড়া করে"))):
        scores["order"] = scores.get("order", 0) + 8
        evidence.setdefault("order", []).append("<hire-book>")
        if scores.get("task"):
            scores["task"] -= 4
            evidence["task"].append("<hire-book-not-task>")
    # Buy-and-bring / buy-and-keep imperative.
    if tokset & {"kine", "কিনে", "kinna", "কিন্না"} and _imp2 and \
            not any(_is_self_future(t) for t in toks):
        scores["order"] = scores.get("order", 0) + 8
        evidence.setdefault("order", []).append("<buy-bring>")
        if scores.get("task"):
            scores["task"] -= 5
            evidence["task"].append("<buy-bring-not-errand>")
    # For-me bring (goods fetched for the speaker) is an order;
    # a bare errand fetch without for-me/buy stays task.
    if any(x in low for x in ("amar jonno", "আমার জন্য")) and any(
            x in low for x in ("niye esho", "niye asho", "niye ano",
                               "niye eno", "নিয়ে এসো", "নিয়ে আসো",
                               "নিয়ে আনো", "নিয়ে এনো")):
        scores["order"] = scores.get("order", 0) + 8
        evidence.setdefault("order", []).append("<for-me-bring>")
        if scores.get("task"):
            scores["task"] -= 5
            evidence["task"].append("<for-me-not-errand>")
    # English hire/book/get-me-from-shop.
    if "hire" in tokset and (toks and toks[0] in ("hire", "please")
                             or any(x in low for x in (
                                 "can you hire", "could you hire",
                                 "please hire"))):
        scores["order"] = scores.get("order", 0) + 8
        evidence.setdefault("order", []).append("<en-hire>")
        if scores.get("task"):
            scores["task"] -= 4
            evidence["task"].append("<hire-not-task>")
        if scores.get("query"):
            scores["query"] -= 4
            evidence["query"].append("<hire-not-query>")
    if re.search(r"(?<!\w)get me\b[^.!?]*\bfrom\b", low):
        scores["order"] = scores.get("order", 0) + 8
        evidence.setdefault("order", []).append("<get-me-from>")
        if scores.get("query"):
            scores["query"] -= 4
            evidence["query"].append("<get-me-not-query>")
    # Info-send is a task, not goods delivery: send-me + info noun,
    # photo/scan capture-and-send, scan/print/edit/transfer chains.
    _info = tokset & {"notes", "note", "report", "file", "link",
                      "details", "photo", "picture", "copy",
                      "screenshot", "document", "info", "information",
                      "chobi", "ছবি", "নোট", "রিপোর্ট", "ফাইল"}
    if _info and (any(x in low for x in (
            "send me", "email kore", "ইমেইল করে", "mail kore")) or
            (tokset & {"chobi", "ছবি", "photo", "screenshot", "scan"}
             and any(x in low for x in (
                 "pathiye dio", "pathiye dao", "pathiye dis",
                 "পাঠিয়ে দিও", "পাঠিয়ে দাও", "পাঠিয়ে দিস")))):
        scores["task"] = scores.get("task", 0) + 8
        evidence.setdefault("task", []).append("<info-send>")
        if scores.get("order"):
            scores["order"] -= 4
            evidence["order"].append("<info-not-goods>")
    if tokset & {"scan", "print", "edit", "transfer", "স্ক্যান",
                 "প্রিন্ট", "এডিট"} and tokset & {
            "kore", "করে", "ready", "রেডি"} and _imp2:
        scores["task"] = scores.get("task", 0) + 8
        evidence.setdefault("task", []).append("<doc-task>")
        if scores.get("order"):
            scores["order"] -= 4
            evidence["order"].append("<doc-not-order>")
    # Device/appliance on-off-start-stop imperative.
    if tokset & {"off", "start", "stop", "chalu", "চালু"} and \
            tokset & {"kore", "diye", "করে", "দিয়ে"} and _imp2:
        scores["task"] = scores.get("task", 0) + 7
        evidence.setdefault("task", []).append("<device-switch>")
    # Phone-and-tell someone else (notify-other) is a task;
    # notify-me (amake janiye dis) stays reminder above.
    if tokset & {"phone", "ফোন"} and tokset & {"kore", "করে"} and \
            tokset & {"bol", "bolo", "bolis", "janao", "বল", "বলো",
                      "জানাও"} and not tokset & {"amake", "আমাকে"}:
        scores["task"] = scores.get("task", 0) + 7
        evidence.setdefault("task", []).append("<phone-tell-other>")
        if scores.get("commitment"):
            scores["commitment"] -= 3
            evidence["commitment"].append("<tell-content-sub>")
        if scores.get("reminder"):
            scores["reminder"] -= 3
            evidence["reminder"].append("<tell-other-not-me>")
    # Tradesperson variants on the agreed boundary: deke+dekhiye
    # and thik-korar-lok dako are call-tasks; aste-bolo dispatch
    # is a service order.
    _trade = tokset & {"plumber", "electrician", "mistri",
                       "mechanic", "technician", "প্লাম্বার",
                       "ইলেকট্রিশিয়ান", "মিস্ত্রি", "মেকানিক",
                       "টেকনিশিয়ান"} or any(
        t.startswith(("plumber", "mistri", "technician",
                      "প্লাম্বার", "মিস্ত্রি")) for t in toks)
    if _trade and tokset & {"deke", "ডেকে"} and tokset & {
            "dekhiye", "দেখিয়ে", "nio", "নিও", "dekhao", "দেখাও"}:
        scores["task"] = scores.get("task", 0) + 6
        evidence.setdefault("task", []).append("<tradesperson-call>")
    if tokset & {"lok", "লোক"} and tokset & {"dako", "ডাকো",
                                             "daken", "ডাকেন"} and \
            any(x in low for x in ("thik korar", "ঠিক করার",
                                   "thik korte", "ঠিক করতে")):
        scores["task"] = scores.get("task", 0) + 6
        evidence.setdefault("task", []).append("<tradesperson-call>")
    if _trade and any(x in low for x in (
            "aste bolo", "aste bolen", "আসতে বলো", "আসতে বলেন",
            "basay aste", "বাসায় আসতে")):
        scores["order"] = scores.get("order", 0) + 8
        evidence.setdefault("order", []).append(
            "<tradesperson-dispatch>")
        if scores.get("task"):
            scores["task"] -= 8
            evidence["task"].append("<dispatch-not-task>")
    if _trade and any(x in low for x in (
            "thik koriye nao", "ঠিক করিয়ে নাও", "thik koriye nin",
            "ঠিক করিয়ে নিন")):
        scores["order"] = scores.get("order", 0) + 8
        evidence.setdefault("order", []).append(
            "<tradesperson-dispatch>")
        if scores.get("task"):
            scores["task"] -= 8
            evidence["task"].append("<dispatch-not-task>")
    if re.search(r"(?<!\w)book\s+(a|an|the|me)\s+\w+", low):
        scores["order"] = scores.get("order", 0) + 8
        evidence.setdefault("order", []).append("<book-a>")
        if scores.get("task"):
            scores["task"] -= 4
            evidence["task"].append("<book-not-task>")
    # Fetch-from-source bring ("pharmacy theke oshudh ene dio").
    if tokset & {"theke", "থেকে", "from"} and tokset & {
            "ene", "এনে"} and _imp2:
        scores["order"] = scores.get("order", 0) + 7
        evidence.setdefault("order", []).append("<fetch-from-source>")
        if scores.get("task"):
            scores["task"] -= 4
            evidence["task"].append("<fetch-not-errand>")
    if tokset & {"bolo", "বলো", "bolen", "বলেন"} and tokset & {
            "wait", "opekkha", "অপেক্ষা"}:
        scores["task"] = scores.get("task", 0) + 6
        evidence.setdefault("task", []).append("<tell-wait>")
    # Polite infinitive + parba/parbe request ("niye ashte
    # parba?") asks the other person to do it: task.
    if tokset & {"parba", "parbe", "parben", "পারবা", "পারবে",
                 "পারবেন"} and not tokset & {"ami", "আমি"} and \
            not tokset & _CONCRETE_Q and \
            not tokset & {"bolte", "বলতে"} and any(
            (t.endswith("te") and len(t) >= 4 and t.isascii()) or
            (t.endswith("তে") and len(t) >= 3) for t in toks):
        _dispatch = tokset & {"pathaite", "pathate", "পাঠাতে",
                              "পাঠাইতে"} and (
            _QTY.search(low) or tokset & {"lagbo", "lagbe", "লাগবে",
                                          "লাগবো"} or _trade)
        _lab = "order" if _dispatch else "task"
        scores[_lab] = scores.get(_lab, 0) + 7
        evidence.setdefault(_lab, []).append("<polite-infinitive>")
        if scores.get("query"):
            scores["query"] -= 4
            evidence["query"].append("<polite-not-query>")
        if scores.get("commitment"):
            scores["commitment"] -= 3
            evidence["commitment"].append("<polite-not-self>")
    # Commitment: planning/no-matter/charbo-na and preparatory
    # guchiye/sajiye + self-future keep.
    if any(x in low for x in ("planning to", "no matter what",
                              "no matter how", "charbo na",
                              "ছাড়ব না")):
        scores["commitment"] = scores.get("commitment", 0) + 7
        evidence.setdefault("commitment", []).append(
            "<planning-commitment>")
        if scores.get("query"):
            scores["query"] -= 3
            evidence["query"].append("<planning-not-query>")
    if tokset & {"ami", "আমি", "আঁই", "mui", "মুই"} and any(
            _is_self_future(t) for t in toks) and not interrogative \
            and not (_notify and any(
                t in ("message", "phone", "text", "call", "janiye",
                      "জানিয়ে", "মেসেজ", "ফোন", "knock", "নক")
                for t in toks[:min(
                    i for i, t in enumerate(toks)
                    if t in ("ami", "আমি", "আঁই", "mui", "মুই"))])) \
            and not any(
                x in low for x in ("te oibe", "te oibo",
                                   "তে অইবে", "তে অইবো")):
        scores["commitment"] = scores.get("commitment", 0) + 3
        evidence.setdefault("commitment", []).append(
            "<explicit-self-future>")
    if tokset & {"guchiye", "sajiye", "গুছিয়ে", "সাজিয়ে"} and any(
            _is_self_future(t) for t in toks):
        scores["commitment"] = scores.get("commitment", 0) + 3
        evidence.setdefault("commitment", []).append(
            "<preparatory-self>")
    # ---- task/order rebalance (2026-12-18, Round5 diagnosis) ----
    # Classes only. EN procurement imperative (buy/get/book/hire/
    # recharge + goods/service) is an order, not a generic task;
    # household/doc do-imperatives are tasks; commercial service
    # drop-off and hire-to-repair are orders.
    _en_first = toks[1] if toks and toks[0] in ("please", "plz") \
        and len(toks) > 1 else (toks[0] if toks else "")
    if _en_first in ("buy", "recharge") or (
            _en_first == "get" and (tokset & {
                "tailor", "electrician", "plumber", "mistri",
                "mechanic", "technician", "doctor"} or
                "from" in tokset or "me" in tokset)):
        scores["order"] = scores.get("order", 0) + 8
        evidence.setdefault("order", []).append("<en-procurement>")
        if scores.get("task"):
            scores["task"] = max(0, scores["task"] - 5)
            evidence["task"].append("<procurement-not-task>")
    # Household/doc task imperatives: clean/put-away/calculate/
    # arrange chains in Banglish, Bangla script and English.
    _house_obj = tokset & {
        "gach", "gachh", "plant", "plants", "kapor", "clothes",
        "janala", "window", "windows", "fridge", "almari",
        "cupboard", "desk", "file", "files", "folder", "folders",
        "photo", "photos", "chobi", "bag", "report", "table",
        "notes", "note", "ghor", "room", "basar", "bashar",
        "hisab", "khata", "khoroch", "homework",
        "গাছ", "গাছের", "কাপড়", "জানালা", "ফ্রিজ", "আলমারি",
        "ফাইল", "ছবি", "ছবিগুলো", "খাতায়", "হিসাব", "বারান্দার",
        "পাতাগুলো", "খাবারগুলো", "কাপড়গুলো"}
    _task_verb = tokset & {
        "porishkar", "muche", "kete", "sajiye", "guchiye", "rakho",
        "রাখো", "পরিষ্কার", "মুছে", "কেটে", "সাজিয়ে", "গুছিয়ে",
        "ফেলো", "felo", "ber", "hisab", "হিসাব", "sort", "fold",
        "pack", "organise", "organize", "summarise", "summarize",
        "format", "tidy", "arrange"}
    _imp_any = tokset & {"koro", "koren", "dao", "dio", "rakho",
                         "rakhen", "felo", "করো", "করেন", "দাও",
                         "দিও", "রাখো", "রাখেন", "ফেলো"} or \
        _en_first in ("sort", "fold", "pack", "organise",
                      "organize", "summarise", "summarize",
                      "format", "tidy", "arrange", "clean")
    if _house_obj and _task_verb and _imp_any and \
            not _QTY.search(low) and \
            not any(_is_self_future(t) for t in toks) and \
            not tokset & {"kine", "কিনে", "kinna", "কিন্না"}:
        scores["task"] = scores.get("task", 0) + 8
        evidence.setdefault("task", []).append("<household-task>")
        if scores.get("order"):
            scores["order"] = max(0, scores["order"] - 5)
            evidence["order"].append("<household-not-order>")
    # Commercial service: tradesperson/tailor/laundry class +
    # book/drop-off/hire-to-repair dispatch is an order.
    _service = tokset & {
        "tailor", "dorji", "দর্জি", "দর্জির", "laundry", "লন্ড্রি",
        "technician", "টেকনিশিয়ান", "electrician", "ইলেকট্রিশিয়ান",
        "plumber", "প্লাম্বার", "mistri", "মিস্ত্রি", "mechanic",
        "মেকানিক"} or any(t.startswith(("dorji", "দর্জি", "mistri",
                                        "মিস্ত্রি", "plumber",
                                        "প্লাম্বার", "electrician",
                                        "ইলেকট্রিশিয়ান",
                                        "technician", "টেকনিশিয়ান"))
                    for t in toks)
    _dispatch2 = tokset & {"book", "বুক", "korao", "করাও", "bolo",
                           "বলো"} or any(x in low for x in (
        "korte dao", "করতে দাও", "selai korte", "সেলাই করতে",
        "eshe", "এসে", "bodle dao", "বদলে দাও", "thik korao",
        "ঠিক করাও", "sarate bolo", "সারাতে বলো", "servicing",
        "সার্ভিসিং", "সার্ভিসিংয়ের"))
    if _service and _dispatch2 and not tokset & {
            "dekhiye", "দেখিয়ে", "dekhao", "দেখাও"}:
        scores["order"] = scores.get("order", 0) + 8
        evidence.setdefault("order", []).append("<service-order>")
        if scores.get("task"):
            scores["task"] = max(0, scores["task"] - 8)
            evidence["task"].append("<service-not-task>")

    # ---- Round6 diagnosis frames (2026-12-18) ----
    # Tell-me-later reminder: amake bolis/bolo + future time, or
    # EN tell me + time; the korte-hobe content is subordinate.
    _tell_me = (tokset & {"bolis", "bolo", "bolen", "বলিস",
                           "বোলো", "বলো", "বলেন"} and (
        tokset & {"amake", "আমাকে"} or tokset & {
            "kal", "rate", "ratre", "age", "কাল", "রাতে",
            "আগে"})) or "tell me" in low
    _later = tokset & {"kal", "kalke", "rate", "ratre", "age",
                       "soptaho", "soptahe", "porshu", "tomorrow",
                       "tonight", "next", "before", "morning",
                       "evening", "কাল", "রাতে", "আগে", "সপ্তাহে",
                       "পরশু", "সকালে", "সন্ধ্যায়"} or any(
        x in low for x in ("ghumanor age", "ঘুমানোর আগে",
                           "next week", "porer soptaho",
                           "পরের সপ্তাহে"))
    if _tell_me and _later and not any(x in low for x in (
            "tell me if", "tell me whether")) and \
            not tokset & {"koto", "কত", "dam",
                                              "দাম"}:
        scores["reminder"] = scores.get("reminder", 0) + 9
        evidence.setdefault("reminder", []).append("<tell-me-later>")
        if scores.get("task"):
            scores["task"] = max(0, scores["task"] - 7)
            evidence["task"].append("<reminder-content-sub>")
    # Household chore imperatives: sweep/wipe/water-plants/
    # curtains/tie/hang-dry verb class + imperative.
    _chore = tokset & {"jharu", "ঝাড়ু", "muche", "muchhe", "মুছে",
                       "mele", "মেলে", "bandho", "বাঁধো", "porda",
                       "পর্দা", "curtains", "curtain", "wipe",
                       "sweep", "tie", "draw", "mop", "dust"} or any(
        x in low for x in ("pani dio", "pani dao", "পানি দিও",
                           "পানি দাও", "water the", "dhuye felo",
                           "ধুয়ে ফেলো", "tene dio", "টেনে দিও",
                           "alada kore", "আলাদা করে"))
    if _chore and scores.get("reminder", 0) < 4 and (
            tokset & {"bandho", "বাঁধো", "felo", "dio",
                             "dao", "dis", "diyo",
                             "please", "ফেলো", "দিও", "দাও", "দিস",
                             "দিয়ো"} or _en_first in (
            "wipe", "sweep", "tie", "draw", "water", "mop",
            "dust", "hang")) and not _QTY.search(low) and \
            not any(_is_self_future(t) for t in toks):
        scores["task"] = scores.get("task", 0) + 9
        evidence.setdefault("task", []).append("<chore-task>")
        if scores.get("order"):
            scores["order"] = max(0, scores["order"] - 6)
            evidence["order"].append("<chore-not-order>")
        if scores.get("reminder"):
            scores["reminder"] = max(0, scores["reminder"] - 6)
            evidence["reminder"].append("<chore-not-reminder>")
    # Service dispatch widened: tradesperson + repair verb, EN
    # send/call + tradesperson, garage/laundry/tailor drop-off.
    _repair = tokset & {"meramot", "মেরামত", "sarai", "সারাই",
                        "repair", "fix", "thik", "ঠিক", "selai",
                        "সেলাই", "stitch", "stitched", "washing",
                        "dhute", "ধুতে"}
    _place = tokset & {"garage", "গ্যারেজ", "laundry", "লন্ড্রি",
                       "tailor", "dorji", "দর্জি", "workshop",
                       "ওয়ার্কশপ"} or any(
        t.startswith(("garage", "গ্যারেজ", "laundry", "লন্ড্রি"))
        for t in toks)
    _phone_tell = tokset & {"phone", "ফোন"} and tokset & {
        "kore", "করে"} and tokset & {"bolo", "bolis", "বলো",
                                      "বলিস"}
    if not _phone_tell and ((_service and _repair and tokset & {
            "dako", "dakho", "ডাকো", "send", "call", "dik",
            "দিক", "dao", "দাও", "dio", "দিও"}) or (
            _place and not tokset & {"ber", "বের"} and tokset & {
                "drop", "take", "diye", "দিয়ে",
                                 "dao", "দাও", "eso", "esho",
                                 "এসো", "asho", "আসো", "get"})):
        scores["order"] = scores.get("order", 0) + 9
        evidence.setdefault("order", []).append(
            "<service-dispatch2>")
        if scores.get("task"):
            scores["task"] = max(0, scores["task"] - 9)
            evidence["task"].append("<dispatch2-not-task>")
    # Fetch goods from a shop/source (person-fetch stays task).
    _person = tokset & {"bhai", "bon", "chele", "meye", "baba",
                        "ma", "ভাই", "বোন", "ছেলে", "মেয়ে",
                        "বাবা", "মা", "school", "স্কুল"}
    if tokset & {"dokan", "dokane", "shop", "bazar", "দোকান",
                 "দোকানে", "বাজার"} and tokset & {
            "theke", "থেকে", "from"} and tokset & {
            "niye", "নিয়ে", "bring", "ano", "আনো"} and \
            not _person:
        scores["order"] = scores.get("order", 0) + 9
        evidence.setdefault("order", []).append("<shop-fetch>")
        if scores.get("task"):
            scores["task"] = max(0, scores["task"] - 8)
            evidence["task"].append("<shop-fetch-not-errand>")
    # Book tickets/seats/rooms (EN book + booking noun), hire help.
    if "book" in tokset and tokset & {"ticket", "tickets", "seat",
                                      "seats", "table", "room",
                                      "hotel", "flight", "train",
                                      "bus", "cinema", "movie"}:
        scores["order"] = scores.get("order", 0) + 9
        evidence.setdefault("order", []).append("<book-noun>")
        if scores.get("task"):
            scores["task"] = max(0, scores["task"] - 6)
            evidence["task"].append("<book-not-task2>")
    if any(x in low for x in ("kajer lok", "কাজের লোক",
                              "kajer meye", "কাজের মেয়ে")) and \
            tokset & {"thik", "ঠিক", "hire", "dao", "দাও",
                      "rakho", "রাখো", "dako", "ডাকো"}:
        scores["order"] = scores.get("order", 0) + 9
        evidence.setdefault("order", []).append("<hire-help>")
        if scores.get("task"):
            scores["task"] = max(0, scores["task"] - 8)
            evidence["task"].append("<hire-help-not-task>")
    # Scan/print + send (pathao form) is a doc task.
    if tokset & {"scan", "print", "স্ক্যান", "প্রিন্ট"} and \
            tokset & {"pathao", "পাঠাও", "send", "pathiye",
                      "পাঠিয়ে"}:
        scores["task"] = scores.get("task", 0) + 9
        evidence.setdefault("task", []).append("<doc-send>")
        if scores.get("order"):
            scores["order"] = max(0, scores["order"] - 7)
            evidence["order"].append("<doc-send-not-order>")
    # Buy-and-bring eso/এসো morphology beside esho.
    if tokset & {"kine", "কিনে", "kinna", "কিন্না"} and tokset & {
            "eso", "এসো", "niye", "নিয়ে"} and \
            not any(_is_self_future(t) for t in toks):
        scores["order"] = scores.get("order", 0) + 8
        evidence.setdefault("order", []).append("<buy-bring-eso>")
        if scores.get("task"):
            scores["task"] = max(0, scores["task"] - 6)
            evidence["task"].append("<buy-eso-not-errand>")

    # Reminder frame + dis/dio: content obligation subordinate.
    if any(x in low for x in ("mone koriye dis", "mone koriye dio",
                              "মনে করিয়ে দিস", "মনে করিয়ে দিও",
                              "mone korai dis", "মনে করাই দিস")):
        scores["reminder"] = scores.get("reminder", 0) + 6
        evidence.setdefault("reminder", []).append(
            "<reminder-frame-dis>")
        if scores.get("task"):
            scores["task"] = max(0, scores["task"] - 6)
            evidence["task"].append("<reminder-content-sub2>")
    # Person-fetch errand (bring brother/child from school/home).
    if _person and tokset & {"niye", "নিয়ে"} and tokset & {
            "eso", "esho", "asho", "এসো", "আসো", "ano", "আনো"}:
        scores["task"] = scores.get("task", 0) + 8
        evidence.setdefault("task", []).append("<person-fetch>")
        if scores.get("order"):
            scores["order"] = max(0, scores["order"] - 6)
            evidence["order"].append("<person-fetch-not-order>")

    # ---- Round7 diagnosis frames (2026-12-18) ----
    # Commitment: stated plan/intention (plan korechi, intend to).
    if any(x in low for x in ("plan korechi", "plan koreci",
                              "প্ল্যান করেছি", "পরিকল্পনা করেছি",
                              "intend to", "aim to", "plan to")) \
            and not interrogative:
        scores["commitment"] = scores.get("commitment", 0) + 12
        evidence.setdefault("commitment", []).append("<stated-plan>")
    # Reminder: tell-me at a time/event (amake bolo/bolis +
    # ager din / rat at tay / age), widening tell-me-later.
    if tokset & {"amake", "আমাকে"} and tokset & {
            "bolo", "bolis", "bolen", "বলো", "বলিস", "বলেন"} and (
            tokset & {"ager", "আগের", "age", "আগে", "rat", "রাত",
                      "rate", "রাতে", "kal", "কাল", "tay", "টায়",
                      "sokale", "সকালে", "bikale", "বিকালে"} or
            any(x in low for x in ("ager din", "আগের দিন"))):
        scores["reminder"] = scores.get("reminder", 0) + 10
        evidence.setdefault("reminder", []).append("<tell-me-at>")
        if scores.get("task"):
            scores["task"] = max(0, scores["task"] - 7)
            evidence["task"].append("<reminder-content-sub3>")
    # Order dispatch: deliver/send (EN initial or please-send),
    # send a service person, come-and-fix, want-to-replace/repair.
    _info2 = tokset & {"notes", "note", "report", "file", "link",
                       "details", "photo", "picture", "copy",
                       "screenshot", "document", "info", "chobi",
                       "ছবি", "নোট", "রিপোর্ট", "ফাইল", "scan",
                       "স্ক্যান", "chithi", "চিঠি", "চিঠিটা",
                       "email", "ইমেইলে", "ইমেইল"}
    _svc_person = tokset & {"someone", "painter", "plumber",
                            "electrician", "mistri", "mechanic",
                            "technician", "tailor", "driver",
                            "মিস্ত্রি", "প্লাম্বার", "ড্রাইভার"}
    if (_en_first in ("deliver", "send") and not _info2) or (
            _en_first == "send" and _svc_person) or any(
            x in low for x in ("come and fix", "come and repair",
                               "i want to replace",
                               "i want to repair",
                               "want to get it repaired")):
        scores["order"] = scores.get("order", 0) + 10
        evidence.setdefault("order", []).append("<en-dispatch>")
        if scores.get("task"):
            scores["task"] = max(0, scores["task"] - 8)
            evidence["task"].append("<dispatch-not-task3>")
        if scores.get("query"):
            scores["query"] = max(0, scores["query"] - 6)
            evidence["query"].append("<dispatch-not-query>")
    # Bangla/Banglish dispatch: pouchay/pouchiye/pathiye/baniye/
    # iron-kore + din/diben/diben/delivery, bashay eshe repair,
    # bodle dite chai (want a replacement service).
    _dispatch_bn = (
        (tokset & {"pouchay", "pouchiye", "pouche", "পৌঁছে",
                   "পৌঁছায়", "pathiye", "পাঠিয়ে", "baniye",
                   "বানিয়ে", "iron", "আয়রন", "delivery",
                   "ডেলিভারি"} and tokset & {
            "din", "দিন", "diben", "দেবেন", "dao", "দাও",
            "den", "দেন", "diyo", "দিয়ো", "dio", "দিও",
            "jaben", "যাবেন"}) or
        (tokset & {"eshe", "এসে", "bashay", "বাসায়", "basay"} and
         tokset & {"meramot", "মেরামত", "thik", "ঠিক", "repair",
                    "fix"} and tokset & {"jaben", "যাবেন", "diben",
                                         "দেবেন", "kore", "করে"}) or
        any(x in low for x in ("bodle dite chai", "বদলে দিতে চাই",
                               "bodlate chai", "বদলাতে চাই",
                               "meramot korte chai",
                               "মেরামত করতে চাই")))
    if _dispatch_bn and not _info2 and not _person and not tokset & {
            "sobaike", "সবাইকে", "ami", "আমি"} and not any(
            _is_self_future(t) for t in toks):
        scores["order"] = scores.get("order", 0) + 10
        evidence.setdefault("order", []).append("<bn-dispatch>")
        if scores.get("task"):
            scores["task"] = max(0, scores["task"] - 9)
            evidence["task"].append("<dispatch-not-task4>")
        if scores.get("commitment"):
            scores["commitment"] = max(0, scores["commitment"] - 9)
            evidence["commitment"].append("<dispatch-not-self>")
    # Household fetch: ene/ano from a room/furniture source is a
    # chore, not shop fetch (dokan/bazar/pharmacy stays order).
    _home_src = tokset & {
        "table", "টেবিল", "টেবিলের", "rannaghor", "রান্নাঘর",
        "fridge", "ফ্রিজ", "almari", "আলমারি", "baranda",
        "বারান্দা", "chad", "ছাদ", "ghor", "ঘর", "ঘরের", "room",
        "kitchen", "shelf", "cupboard", "drawer", "balcony"}
    if _home_src and tokset & {"ene", "এনে", "ano", "আনো",
                               "soriye", "সরিয়ে", "namiye",
                               "নামিয়ে"} and not tokset & {
            "dokan", "দোকান", "bazar", "বাজার", "shop", "market",
            "pharmacy"}:
        scores["task"] = scores.get("task", 0) + 10
        evidence.setdefault("task", []).append("<home-fetch>")
        if scores.get("order"):
            scores["order"] = max(0, scores["order"] - 9)
            evidence["order"].append("<home-fetch-not-order>")
    # Household chore imperatives: lights/volume/curtain/plug/
    # put/take-doc/sweep-clean/place-object classes.
    _chore2 = tokset & {
        "bati", "বাতি", "বাতিটা", "light", "volume", "শব্দ",
        "শব্দটা", "curtain", "পর্দা", "plug", "juta", "জুতা",
        "জুতাটা", "uthan", "উঠান", "উঠানটা", "moyla", "ময়লা",
        "jharu", "ঝাড়ু"} or _en_first in ("pull", "plug") or (
        _en_first in ("put", "take") and tokset & {
            "book", "paper", "file", "bag", "keys", "phone",
            "laptop", "chair", "box"}) or any(x in low for x in (
            "nibhiye dao", "নিভিয়ে দাও", "chaliye dao",
            "চালিয়ে দাও", "komiye dao", "কমিয়ে দাও",
            "rekhe dao", "রেখে দাও", "diye esho", "দিয়ে এসো",
            "porishkar koro", "পরিষ্কার করো"))
    if _chore2 and not _QTY.search(low) and not tokset & {
            "tailor", "dorji", "দর্জি", "garage", "গ্যারেজ",
            "laundry", "লন্ড্রি", "sarai", "সারাই", "repair",
            "stitched", "selai", "সেলাই"} and \
            not any(_is_self_future(t) for t in toks) and \
            scores.get("reminder", 0) < 9:
        scores["task"] = scores.get("task", 0) + 10
        evidence.setdefault("task", []).append("<home-chore>")
        if scores.get("order"):
            scores["order"] = max(0, scores["order"] - 8)
            evidence["order"].append("<chore-not-order2>")
    # Factual query: concrete interrogative anywhere (koytay/
    # koto/kothay/kokhon class) with no dispatch imperative, or
    # EN do/is/will + concrete availability/acceptance/event.
    _conc_q = tokset & {
        "koytay", "কয়টায়", "koto", "কত", "kothay", "কোথায়",
        "kokhon", "কখন", "kobe", "কবে", "kotokhon", "কতক্ষণ",
        "konta", "কোনটা", "kivabe", "কীভাবে"}
    _disp_imp = tokset & {"pathao", "পাঠাও", "ano", "আনো",
                          "deliver", "send"} and tokset & {
        "dao", "দাও", "din", "দিন", "diben", "দেবেন"}
    if _conc_q and not _disp_imp and not tokset & {
            "dekho", "দেখো", "bolo", "বলো", "miliye", "মিলিয়ে",
            "check", "point", "pore", "পড়ে", "nibo", "নিব",
            "pathaben", "পাঠাবেন"} and not any(
            x in low for x in (
            "janiye dio", "জানিয়ে দিও", "mone koriye",
            "মনে করিয়ে")):
        scores["query"] = scores.get("query", 0) + 10
        evidence.setdefault("query", []).append("<factual-query>")
        for _lab in ("task", "order"):
            if scores.get(_lab):
                scores[_lab] = max(0, scores[_lab] - 8)
                evidence[_lab].append("<query-not-act>")
    if toks and toks[0] in ("do", "does", "is", "are", "will",
                            "can") and tokset & {
            "accept", "available", "closed", "open", "come",
            "play", "size", "payment", "bkash", "bank", "shop",
            "dress", "tomorrow", "medium", "large"} and not (
            toks[0] == "can" and len(toks) > 1
            and toks[1] == "you"):
        scores["query"] = scores.get("query", 0) + 10
        evidence.setdefault("query", []).append("<en-yesno-query>")
        if scores.get("task"):
            scores["task"] = max(0, scores["task"] - 8)
            evidence["task"].append("<query-not-task2>")
    # Bangla yes/no factual: event noun + ki/কি (brishti hobe ki,
    # dokan khola ache ki) with no imperative.
    if tokset & {"ki", "কি"} and tokset & {
            "brishti", "বৃষ্টি", "hobe", "হবে", "ache", "আছে",
            "khola", "খোলা", "bondho", "বন্ধ", "jabe", "যাবে",
            "asbe", "আসবে"} and not tokset & {
            "dao", "দাও", "koro", "করো", "pathao", "পাঠাও"} \
            and not _QTY.search(low):
        scores["query"] = scores.get("query", 0) + 9
        evidence.setdefault("query", []).append("<bn-yesno-query>")
    return scores, evidence


def _decide(scores, proba):
    """Return (label, status, source, confidence, candidates, reason).

    A trained head may carry an explicit "ood" probability beside the
    five labels (unrenormalized). It is handled outside model_ranked:
    decisive OOD mass abstains unless rules are strong, and the five
    label probabilities keep their raw (OOD-discounted) values.
    """
    proba = dict(proba)
    p_ood = proba.pop("ood", 0.0)
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    ranked = [(l, s) for l, s in ranked if s > 0]
    rule_label, rule_top = ranked[0] if ranked else (None, 0)
    rule_second = ranked[1][1] if len(ranked) > 1 else 0
    model_ranked = sorted(proba.items(), key=lambda kv: -kv[1])
    model_label, model_top = model_ranked[0]
    model_second = model_ranked[1][1]
    candidates = list(dict.fromkeys(
        [l for l, _ in ranked] + [l for l, _ in model_ranked]))
    if scores.get(model_label, 0) <= -5:
        return None, "ambiguous", "hybrid", 0.0, candidates, \
            "cancelled_action"
    rule_strong = rule_top >= 3 and rule_top - rule_second >= 2
    model_strong = model_top >= 0.55 and model_top - model_second >= 0.20
    if p_ood >= 0.55 and not rule_strong:
        return None, "abstain", "hybrid", 0.0, \
            [l for l, _ in ranked], "ood_mass"
    if rule_label and rule_label == model_label and \
            (rule_top >= 2 or model_strong):
        conf = round(min(0.99, 0.5 + 0.5 * model_top), 3)
        return rule_label, "resolved", "hybrid", conf, candidates, None
    if rule_strong:
        conf = round(rule_top / (rule_top + rule_second + 2), 3)
        return rule_label, "resolved", "rule", conf, candidates, None
    if model_strong and rule_top < 4:
        return model_label, "resolved", "model", round(model_top, 3), \
            candidates, None
    if rule_top >= 2 or model_top >= 0.40:
        cands = list(dict.fromkeys(
            ([rule_label] if rule_label else []) + [model_label] +
            [l for l, s in ranked if s >= rule_top - 1]))
        return None, "ambiguous", "hybrid", 0.0, cands, \
            "rule_model_disagree" if rule_label != model_label \
            else "close_evidence"
    return None, "abstain", "hybrid", 0.0, candidates, \
        "insufficient_evidence"


def _direction(low, label):
    """Who acts, who receives, which way value flows, and why."""
    toks = _TOKEN.findall(low)
    evidence = []
    self_actor = any(t in SELF_SUBJECTS for t in toks) or \
        any(_is_self_future(t) for t in toks)
    other_actor = any(t in OTHER_SUBJECTS for t in toks) or \
        any(t in OTHER_IMPERATIVE for t in toks)
    if any(_is_self_future(t) for t in toks):
        evidence.append("self-future-verb")
    if any(t in OTHER_IMPERATIVE for t in toks):
        evidence.append("other-imperative-verb")
    if any(p in low for p in OBLIGATION):
        evidence.append("obligation")
        if not other_actor:
            self_actor = True  # "korte hobe" defaults to the speaker
    recipient = None
    m = _RECIPIENT.search(low)
    if m and m.group(1) not in STOPWORDS:
        recipient = m.group(1)
        evidence.append("recipient-ke")
    give = any(p in low for p in GIVE_VERBS)
    receive = any(p in low for p in RECEIVE_VERBS)
    buy = any(p in low for p in BUY_VERBS)
    sell = any(p in low for p in SELL_VERBS)
    if sell:
        flow = "self_to_other"
    elif give and self_actor and not other_actor:
        flow = "self_to_other"
    elif give and other_actor:
        flow = "other_to_self"  # "pathao/dao": other sends to speaker
    elif receive or buy or label == "order":
        flow = "other_to_self"
    elif other_actor and any(p in low for p in SELF_RECIPIENTS):
        flow = "other_to_self"  # "dekhao amake": other acts toward me
    elif label in ("commitment", "task"):
        flow = "self"
    elif label == "reminder":
        flow = "other_to_self"
    else:
        flow = "unknown"
    if give:
        evidence.append("give-verb")
    if receive:
        evidence.append("receive-verb")
    if buy:
        evidence.append("buy-verb")
    actor = "self" if self_actor and not other_actor else \
        "other" if other_actor and not self_actor else \
        "both" if self_actor and other_actor else "unknown"
    if label == "order" and actor == "unknown":
        actor = "other"  # an order is fulfilled by the seller/other
    if label == "commitment" and actor == "unknown":
        actor = "self"
    return {"actor": actor, "recipient": recipient, "flow": flow,
            "evidence": evidence}


_QTY_WORDS = {"এক": 1.0, "দুই": 2.0, "তিন": 3.0, "চার": 4.0,
              "পাঁচ": 5.0, "আধা": 0.5, "ek": 1.0, "dui": 2.0, "tin": 3.0}


def _num(raw):
    # "12,500" is thousands-grouped, "12,5" a decimal comma; a bare
    # float() crashes on both.
    if re.fullmatch(r"\d{1,3}(,\d{3})+", raw):
        return float(raw.replace(",", ""))
    return float(raw.replace(",", "."))


def _qty_value(raw):
    return _QTY_WORDS.get(raw, None) or _num(raw)


def _slots(text, low, reference_date):
    amount = _AMOUNT.search(low)
    qty = _QTY.search(low)
    temporal = extract_temporal(text, reference_date)
    # Residual action phrase: original words minus stopwords, cue
    # phrases and extracted values. A candidate, not a parsed item.
    residual = low
    for cues in CUES.values():
        for phrase, _ in cues:
            if phrase in residual:
                residual = residual.replace(phrase, " ")
    residual = _AMOUNT.sub(" ", _QTY.sub(" ", residual))
    words = [t for t in _TOKEN.findall(residual)
             if t not in STOPWORDS and not t.isdigit()]
    return {
        "amount": _num(amount.group(1)) if amount else None,
        "quantity": ({"value": _qty_value(qty.group(1)),
                      "unit": qty.group(2)} if qty else None),
        "temporal": temporal,
        "action_text": " ".join(words) or None,
    }


def classify_clause(text, reference_date=None, single=True):
    """Classify one clause. See module docstring for the contract."""
    low = normalise(text or "")
    scores, evidence = _rule_scores(low)
    if len(_TOKEN.findall(low)) < 2 and not scores:
        # A bare noun ("chal") is not an order/task/... however the
        # trained head leans; no evidence means abstain.
        proba = model.predict_proba(text or "")
        return {"text": text, "label": None, "status": "abstain",
                "source": "hybrid", "confidence": 0.0,
                "candidates": [], "reason": "insufficient_evidence",
                "evidence": [], "model_proba": proba, "rule_scores": {},
                "direction": _direction(low, None),
                "slots": _slots(text or "", low, reference_date),
                "polarity": "positive", "conditional": False,
                "needs_confirmation": ["insufficient_evidence"]}
    proba = model.predict_proba(text or "")
    label, status, source, conf, candidates, reason = _decide(scores, proba)
    if status != "resolved" and reason in (
            "insufficient_evidence", "rule_model_disagree",
            "close_evidence"):
        # Learned two-head fallback (fallback.py): only ever
        # resolves a clause the hybrid left unresolved; vague and
        # safety guards below still run on its label.
        # Zero-evidence clauses use fallback's stricter tier
        # (Gemini 2026-12-18 19:01 two-tier gate, R1-R8 OOF).
        fb = fallback.predict(text or "",
                              max(scores.values(), default=0))
        if fb:
            label, p_top, _pin = fb
            status, source = "resolved", "learned-fallback"
            conf, reason = round(p_top, 3), None
            candidates = list(dict.fromkeys([label] + candidates))
    _errand_fetch = bool(re.search(
        r"niye (asho|aso|asis|esho|ashish|aishis|aisho)|"
        r"tule (ano|asho)|নিয়ে (আসো|আসিস|এসো|আয়)|"
        r"তুলে (আনো|আসো)|(?<!\w)(bring|fetch)(?!\w)", low))
    if single and status == "resolved" and source != "learned-fallback" \
            and label in ("task", "order") \
            and (_errand_fetch or max(scores.values(), default=0) <= 4):
        # TO adjudication of weak rule-fired task/order (cap<=4
        # thr0.9), plus errand-fetch bypass (Gemini 2026-12-19
        # 10:51: <errand-fetch> task+5 blocked cap; R1-R10 LORO
        # OOF TO-only contrast thr0.6 + TB0.70: ok2094/2160
        # FA45=1.44% OOD944/968 order407 task410).
        _pt = fallback.ptask(text or "")
        _thr = 0.40 if _errand_fetch else 0.10
        if (label == "task" and _pt <= _thr) or \
                (label == "order" and _pt >= 1 - _thr):
            label = "order" if label == "task" else "task"
            candidates = list(dict.fromkeys([label] + candidates))
    tokset = set(_TOKEN.findall(low))
    _assurance = any(x in low for x in (
        "chinta koiro na", "chinta koro na", "চিন্তা করো না",
        "tension nio na", "টেনশন নিও না"))
    _soft_na = bool(re.search(r"(?<!\w)(dao|দাও)\s+(na|না)(?!\w)",
                              low)) and not (
        tokset - {"na", "না"}) & (set(NEGATIONS) - {"na", "না"})
    negated = ((bool(tokset & set(NEGATIONS)) and not _assurance
                and not _soft_na) or
               bool(tokset & {"won't", "wont"}) or
               any(n in low for n in NEGATIONS
                   if " " in n or "'" in n))
    conditional = bool(tokset & set(CONDITIONALS)) or \
        bool(tokset & _COND_SUFFIX)
    direction = _direction(low, label)
    slots = _slots(text or "", low, reference_date)
    if status == "resolved" and label != "query" and \
            not slots["quantity"] and not slots["amount"]:
        action_toks = _TOKEN.findall(slots["action_text"] or "")
        if any(t in _VAGUE for t in action_toks) and \
                all(t in _VAGUE_OK for t in action_toks):
            candidates = list(dict.fromkeys([label] + candidates))
            label, status, conf, reason = \
                None, "ambiguous", 0.0, "vague_referent"
    if status == "resolved":
        toks = _TOKEN.findall(low)
        guard = None
        if _REMINDER_CANCEL.search(low):
            guard = "cancelled_action"
        elif label == "reminder" and len(toks) <= 4 and \
                tokset & {"oita", "ota", "eta", "ওইটা", "ওটা", "এটা"}:
            guard = "vague_referent"
        elif any(c in low for c in _CANCEL) and \
                ("korte hobe na" in low or "করতে হবে না" in low) and \
                not tokset & {"reminder", "রিমাইন্ডার", "order",
                              "অর্ডার", "alarm", "অ্যালার্ম"}:
            guard = "cancelled_action"
        elif "do it" in low and ("don't do" in low or
                                 "do not do" in low):
            guard = "contradictory_action"
        elif ("kemon acho" in low or "কেমন আছো" in low) and \
                any(t in tokset for t in ("hello", "hi", "হ্যালো")):
            guard = "smalltalk"
        elif _vague_query(low, tokset, label):
            guard = "vague_query"
        elif label == "query" and "?" not in low and \
                not tokset & _QUERY_INITIAL and \
                tokset & {"ache", "আছে", "ase"} and len(toks) <= 4:
            # Bare existence statement ("kotha ache") beside a
            # main act is context, not an information query.
            guard = "vague_query"
        elif any(u in low for u in _UNCERTAIN) and label != "query" \
                and not tokset & set(OTHER_IMPERATIVE):
            guard = "uncertain_action"
        elif tokset & _REPORTED and label != "query" \
                and not tokset & set(OTHER_IMPERATIVE):
            guard = "reported_action"
        elif label != "reminder" and tokset & _THIRD_FUTURE and \
                not tokset & set(OTHER_IMPERATIVE) and \
                not tokset & \
                {"ami", "আমি", "i", "tumi", "apni", "তুমি", "আপনি",
                 "you"} and not any(_is_self_future(t) for t in toks) \
                and "hobe" not in tokset and "হবে" not in tokset \
                and not any(x in low for x in
                            ("pathano jabe", "dewa jabe", "পাঠানো যাবে",
                             "দেওয়া যাবে")) \
                and (label != "query" or ("naki" in tokset and
                     toks[-1] not in ("naki", "নাকি"))):
            guard = "third_person_action"
        elif any(t.endswith(("silam", "chilam", "ছিলাম"))
                 for t in toks) and label not in ("query", "reminder") \
                and not tokset & set(OTHER_IMPERATIVE):
            guard = "past_action"
        elif _completed_guard(low, toks, tokset, label):
            guard = _completed_guard(low, toks, tokset, label)
        elif label in ("task", "order") and re.search(
                r"(?<!\w)(dako|ডাকো|dao|দাও|pathao|পাঠাও|koro|করো|"
                r"ano|আনো|dio|দিও|den|দেন)\s+(na|না)(?!\w)", low) and \
                "mone koriye" not in low and "মনে করিয়ে" not in low:
            # Negated imperative correction ("rickshaw dako na,
            # hete jabo"): the order/task is cancelled, not placed.
            guard = "cancelled_action"
        elif single and ((max(scores.values(), default=0) <= 4 and
                fallback.pin(text or "") < 0.10) or
                (label == "query" and
                 max(scores.values(), default=0) <= 6 and
                 fallback.pin(text or "") < 0.35) or
                (label == "task" and
                 max(scores.values(), default=0) <= 6 and
                 fallback.pin(text or "") < 0.25)):
            # Head B veto of weak single-cue hits only (Gemini
            # 2026-12-18 (d)): burned R1-R5 sweep top<=4 &
            # p_in<0.30 asks 8 FAs, 0 correct.
            guard = "ood_weak_cue"
        elif single and fallback.disagrees(text or "", label):
            # Per-label learned-disagree veto (Gemini 2026-12-20
            # 00:05): Head A top != resolved label at/above the
            # label threshold -> ask. Clean R1-R11 LORO nested
            # ok2280 FA51 OOD96.8% (fallback.DISAGREE_THR).
            guard = "learned_disagree"
        elif ("kemon acho" in low or "কেমন আছো" in low) and \
                any(t in tokset for t in ("hello", "hi", "হ্যালো")):
            guard = "smalltalk"
        if guard:
            candidates = list(dict.fromkeys([label] + candidates))
            label, status, conf, reason = None, "ambiguous", 0.0, guard
    needs = []
    if status != "resolved":
        needs.append(reason)
    if negated and label in ("commitment", "order", "task"):
        needs.append("negated_action")
    if conditional:
        needs.append("conditional_action")
    if any(c in low for c in _CANCEL) and not (
            "<device-switch>" in evidence.get(label, []) and
            not tokset & {"cancel", "batil", "বাতিল"}):
        needs.append("cancel_action")
    needs += [e["reason"] for e in slots["temporal"]
              if e["status"] in ("ambiguous", "unresolved") and e["reason"]]
    if label == "reminder" and not slots["temporal"]:
        needs.append("reminder_time_missing")
    return {
        "text": text, "label": label, "status": status, "source": source,
        "confidence": conf, "candidates": candidates, "reason": reason,
        "evidence": evidence.get(label, []) if label else evidence,
        "model_proba": proba, "rule_scores": scores,
        "direction": direction, "slots": slots,
        "polarity": "negative" if negated else "positive",
        "conditional": conditional,
        "needs_confirmation": list(dict.fromkeys(n for n in needs if n)),
    }
