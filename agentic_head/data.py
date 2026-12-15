"""Synthetic data for the agentic intent head prototype.

Labels: reminder / task / commitment / order / query / ood (abstain class).
  reminder   = ask the system to notify me later
  task       = a todo / work item to be done (no purchase, no notification)
  commitment = the speaker promises to do/pay/deliver something
  order      = place a purchase / delivery order for goods
  query      = ask for information (price, status, time, place, person)
  ood        = greetings, opinions, past statements, transaction logs, etc.

Split is by TEMPLATE FAMILY: train/dev/test template strings are disjoint
(asserted in generate()). Slot vocabularies (items, persons, times, acts)
are shared across splits, and cue lexemes (e.g. "reminder", "order",
"mone koriye") necessarily recur -- this measures construction
generalisation on synthetic data, not real-world accuracy. No user data.
"""
import random
import re

LABELS = ("reminder", "task", "commitment", "order", "query", "ood")
LANGS = ("en", "bl", "bn")

SLOTS = {
    "en": {
        "act": ["call the bank", "pay the electricity bill", "submit the report",
                "email the client", "renew my passport", "check the parcel",
                "fix the ceiling fan", "book the train ticket", "water the plants",
                "attend the meeting", "print the documents", "visit the doctor"],
        "actn": ["calling the bank", "paying the electricity bill", "submitting the report",
                 "emailing the client", "renewing my passport", "checking the parcel",
                 "fixing the ceiling fan", "booking the train ticket", "watering the plants",
                 "attending the meeting", "printing the documents", "visiting the doctor"],
        "item": ["rice", "chicken biryani", "headphones", "a blue shirt", "cooking oil",
                 "fresh fish", "notebooks", "a phone charger", "mangoes", "milk",
                 "eggs", "a ceiling fan"],
        "person": ["arif", "rahim", "ammu", "the boss", "karim", "nusrat",
                   "my brother", "the landlord"],
        "time": ["tomorrow at 5 pm", "tonight at 9", "on friday morning", "next monday",
                 "this evening", "tomorrow morning", "on sunday afternoon", "at 7 am tomorrow"],
        "day": ["friday", "monday", "sunday", "tomorrow", "next week", "thursday"],
        "place": ["the office", "the market", "my home", "the pharmacy", "the station", "the bank"],
        "qty": ["2 kg", "1", "3", "5 kg", "2", "10"],
        "amount": ["500", "1200", "300", "2000", "750", "5000"],
    },
    "bl": {
        "act": ["bank e call kora", "biddut bill deya", "report joma deya",
                "client ke email kora", "passport renew kora", "parcel check kora",
                "fan thik kora", "train er ticket kata", "gach e pani deya",
                "meeting e jog deya", "document print kora", "doctor dekhano"],
        "item": ["chal", "murgi", "headphone", "nil shirt", "tel", "mach",
                 "khata", "charger", "aam", "dudh", "dim", "fan"],
        "person": ["arif", "rahim", "ammu", "boss", "karim", "nusrat", "bhaiya", "bariwala"],
        "time": ["agamikal bikal 5tay", "ajke rate 9tay", "shukrobar sokale", "agami sombar",
                 "ajke sondhay", "agamikal sokale", "robibar dupure", "agamikal sokal 7tay"],
        "day": ["shukrobar", "sombar", "robibar", "agamikal", "agami soptaho", "brihoshpotibar"],
        "place": ["office", "bajar", "basha", "pharmacy", "station", "bank"],
        "qty": ["2 kg", "1 ta", "3 ta", "5 kg", "2 ta", "10 ta"],
        "amount": ["500", "1200", "300", "2000", "750", "5000"],
    },
    "bn": {
        "act": ["ব্যাংকে কল করা", "বিদ্যুৎ বিল দেওয়া", "রিপোর্ট জমা দেওয়া",
                "ক্লায়েন্টকে ইমেইল করা", "পাসপোর্ট নবায়ন করা", "পার্সেল চেক করা",
                "ফ্যান ঠিক করা", "ট্রেনের টিকিট কাটা", "গাছে পানি দেওয়া",
                "মিটিংয়ে যোগ দেওয়া", "ডকুমেন্ট প্রিন্ট করা", "ডাক্তার দেখানো"],
        "item": ["চাল", "মুরগি", "হেডফোন", "নীল শার্ট", "তেল", "মাছ",
                 "খাতা", "চার্জার", "আম", "দুধ", "ডিম", "ফ্যান"],
        "person": ["আরিফ", "রহিম", "আম্মু", "বস", "করিম", "নুসরাত", "ভাইয়া", "বাড়িওয়ালা"],
        "time": ["আগামীকাল বিকাল ৫টায়", "আজকে রাতে ৯টায়", "শুক্রবার সকালে", "আগামী সোমবার",
                 "আজকে সন্ধ্যায়", "আগামীকাল সকালে", "রবিবার দুপুরে", "আগামীকাল সকাল ৭টায়"],
        "day": ["শুক্রবার", "সোমবার", "রবিবার", "আগামীকাল", "আগামী সপ্তাহ", "বৃহস্পতিবার"],
        "place": ["অফিস", "বাজার", "বাসা", "ফার্মেসি", "স্টেশন", "ব্যাংক"],
        "qty": ["২ কেজি", "১টা", "৩টা", "৫ কেজি", "২টা", "১০টা"],
        "amount": ["৫০০", "১২০০", "৩০০", "২০০০", "৭৫০", "৫০০০"],
    },
}
SLOTS["bl"]["actn"] = SLOTS["bl"]["act"]
SLOTS["bn"]["actn"] = SLOTS["bn"]["act"]

# label -> split -> [(lang, template), ...]; template strings are disjoint
# across splits by construction and asserted at generation time.
TEMPLATES = {
    "reminder": {
        "train": [
            ("en", "remind me to {act} {time}"), ("en", "set a reminder to {act} {time}"),
            ("en", "ping me {time} about {actn}"), ("en", "don't let me forget to {act} {time}"),
            ("en", "remind me {time} that i have to {act}"),
            ("bl", "{time} amake {act} mone koriye dio"), ("bl", "{act} er jonno {time} reminder dao"),
            ("bl", "mone koriye dio {time}, {act} ache"), ("bl", "{time} ekta alarm dao {act} er jonno"),
            ("bl", "bhule jeno na jai, {time} {act} mone koriye dio"),
            ("bn", "{time} আমাকে {act} মনে করিয়ে দিও"), ("bn", "{act} এর জন্য {time} রিমাইন্ডার দাও"),
            ("bn", "মনে করিয়ে দিও {time}, {act} আছে"), ("bn", "{time} একটা অ্যালার্ম দাও {act} এর জন্য"),
            ("bn", "ভুলে যেন না যাই, {time} {act} মনে করিয়ে দিও"),
        ],
        "dev": [
            ("en", "nudge me {time} to {act}"), ("en", "make sure i remember to {act} {time}"),
            ("bl", "{time} janiye dio jeno {act} bhule na jai"),
            ("bl", "ektu kheyal rekho, {time} {act} mone korate hobe"),
            ("bn", "{time} জানিয়ে দিও যেন {act} ভুলে না যাই"),
            ("bn", "একটু খেয়াল রেখো, {time} {act} মনে করাতে হবে"),
        ],
        "test": [
            ("en", "give me a heads-up {time} before i {act}"),
            ("en", "buzz me {time}, i need to {act}"),
            ("en", "{time} drop me a note so i don't miss {actn}"),
            ("bl", "{time} ekta signal dio, {act} baki ache"),
            ("bl", "{act} er age {time} amake janiye dio to"),
            ("bl", "mathay rekho {time} {act} er kotha bolte hobe"),
            ("bn", "{time} একটা সংকেত দিও, {act} বাকি আছে"),
            ("bn", "{act} এর আগে {time} আমাকে জানিয়ে দিও তো"),
            ("bn", "মাথায় রেখো {time} {act} এর কথা বলতে হবে"),
        ],
    },
    "task": {
        "train": [
            ("en", "i need to {act} {time}"), ("en", "add a task: {act} {time}"),
            ("en", "{actn} is still pending, do it {time}"), ("en", "todo: {act} by {day}"),
            ("en", "put {actn} on my list for {day}"),
            ("bl", "{act} korte hobe {time}"), ("bl", "kaj list e rakho: {act} {day}"),
            ("bl", "{act} baki ache, {time} korte hobe"), ("bl", "todo te add koro {act}"),
            ("bl", "{day} er moddhe {act} sesh korte hobe"),
            ("bn", "{act} করতে হবে {time}"), ("bn", "কাজের লিস্টে রাখো: {act} {day}"),
            ("bn", "{act} বাকি আছে, {time} করতে হবে"), ("bn", "টুডুতে যোগ করো {act}"),
            ("bn", "{day} এর মধ্যে {act} শেষ করতে হবে"),
        ],
        "dev": [
            ("en", "{actn} needs doing {time}"), ("en", "schedule {actn} for {day}"),
            ("bl", "{act} ta {day} er kaj hishebe likhe rakho"), ("bl", "ajker kaj: {act}"),
            ("bn", "{act} টা {day} এর কাজ হিসেবে লিখে রাখো"), ("bn", "আজকের কাজ: {act}"),
        ],
        "test": [
            ("en", "note it down, {actn} {time}"),
            ("en", "{day} i should {act}, keep track of that"),
            ("en", "one more thing on the plate: {act} {time}"),
            ("bl", "likhe nao, {time} {act}"),
            ("bl", "{act} ta mathay rekho, {day} korte hobe"),
            ("bl", "kaj baki roilo: {act}"),
            ("bn", "লিখে নাও, {time} {act}"),
            ("bn", "{act} টা মাথায় রেখো, {day} করতে হবে"),
            ("bn", "কাজ বাকি রইল: {act}"),
        ],
    },
    "commitment": {
        "train": [
            ("en", "i will {act} {time}"), ("en", "i promise to {act} by {day}"),
            ("en", "i'll send {amount} taka to {person} {time}"),
            ("en", "count on me, i will {act} {time}"),
            ("en", "i am committing to {actn} {time}"),
            ("bl", "ami {time} {act} kore dibo"), ("bl", "kotha dilam, {day} er moddhe {act} hobe"),
            ("bl", "{person} ke {amount} taka {time} diye dibo"),
            ("bl", "ami obosshoi {act} korbo {time}"),
            ("bl", "promise korlam {act} {time} sesh hobe"),
            ("bn", "আমি {time} {act} করে দিব"), ("bn", "কথা দিলাম, {day} এর মধ্যে {act} হবে"),
            ("bn", "{person} কে {amount} টাকা {time} দিয়ে দিব"),
            ("bn", "আমি অবশ্যই {act} করব {time}"),
            ("bn", "প্রমিস করলাম {act} {time} শেষ হবে"),
        ],
        "dev": [
            ("en", "you have my word, {actn} will be done {time}"),
            ("en", "i shall {act} {time}, for sure"),
            ("bl", "nishchit thako, {time} {act} kore felbo"),
            ("bl", "amar dayitto, {act} {day} er agei hobe"),
            ("bn", "নিশ্চিত থাকো, {time} {act} করে ফেলব"),
            ("bn", "আমার দায়িত্ব, {act} {day} এর আগেই হবে"),
        ],
        "test": [
            ("en", "leave it to me, {actn} by {day}"),
            ("en", "by {day} you will have it, i guarantee {actn}"),
            ("en", "i'm on it, {actn} finishes {time}"),
            ("bl", "amar upor chere dao, {day} er moddhe {act} hoye jabe"),
            ("bl", "{time} {act} na hole amar dosh"),
            ("bl", "dayitto nilam, {act} {time} kore dichhi"),
            ("bn", "আমার উপর ছেড়ে দাও, {day} এর মধ্যে {act} হয়ে যাবে"),
            ("bn", "{time} {act} না হলে আমার দোষ"),
            ("bn", "দায়িত্ব নিলাম, {act} {time} করে দিচ্ছি"),
        ],
    },
    "order": {
        "train": [
            ("en", "order {qty} {item} for me"), ("en", "please deliver {qty} {item} to {place}"),
            ("en", "i want to buy {qty} {item}, place the order"),
            ("en", "send {qty} {item} to my home {time}"),
            ("en", "book {qty} {item} from the shop"),
            ("bl", "{qty} {item} order koro amar jonno"),
            ("bl", "doya kore {qty} {item} {place} pathiye dao"),
            ("bl", "{qty} {item} kinte chai, order diye dao"),
            ("bl", "bashay {qty} {item} pathao {time}"),
            ("bl", "dokane {qty} {item} booking dao"),
            ("bn", "{qty} {item} অর্ডার করো আমার জন্য"),
            ("bn", "দয়া করে {qty} {item} {place} পাঠিয়ে দাও"),
            ("bn", "{qty} {item} কিনতে চাই, অর্ডার দিয়ে দাও"),
            ("bn", "বাসায় {qty} {item} পাঠাও {time}"),
            ("bn", "দোকানে {qty} {item} বুকিং দাও"),
        ],
        "dev": [
            ("en", "get me {qty} {item} from {place}"),
            ("en", "i'd like {qty} {item} delivered {time}"),
            ("bl", "{place} theke {qty} {item} ene dao"),
            ("bl", "{qty} {item} lagbe, bashay pouchiye dio {time}"),
            ("bn", "{place} থেকে {qty} {item} এনে দাও"),
            ("bn", "{qty} {item} লাগবে, বাসায় পৌঁছে দিও {time}"),
        ],
        "test": [
            ("en", "put in an order for {qty} {item}"),
            ("en", "{qty} {item}, cash on delivery please"),
            ("en", "can i get {qty} {item} sent over {time}?"),
            ("bl", "{qty} {item} er order ta confirm koro"),
            ("bl", "{item} {qty} ta lagbe, delivery {time}"),
            ("bl", "online e {qty} {item} chaite hobe, tumi dao"),
            ("bn", "{qty} {item} এর অর্ডারটা কনফার্ম করো"),
            ("bn", "{item} {qty} টা লাগবে, ডেলিভারি {time}"),
            ("bn", "অনলাইনে {qty} {item} চাইতে হবে, তুমি দাও"),
        ],
    },
    "query": {
        "train": [
            ("en", "how much is {item}?"), ("en", "when does {place} open?"),
            ("en", "what is the status of {actn}?"), ("en", "where is {person} now?"),
            ("en", "how many {item} are left?"),
            ("bl", "{item} er dam koto?"), ("bl", "{place} kokhon khulbe?"),
            ("bl", "{act} er khobor ki?"), ("bl", "{person} ekhon kothay?"),
            ("bl", "koyta {item} baki ache?"),
            ("bn", "{item} এর দাম কত?"), ("bn", "{place} কখন খুলবে?"),
            ("bn", "{act} এর খবর কী?"), ("bn", "{person} এখন কোথায়?"),
            ("bn", "কয়টা {item} বাকি আছে?"),
        ],
        "dev": [
            ("en", "any update on {actn}?"), ("en", "is {person} available {time}?"),
            ("bl", "{act} niye update ache ki?"), ("bl", "{person} ki {time} free ache?"),
            ("bn", "{act} নিয়ে আপডেট আছে কি?"), ("bn", "{person} কি {time} ফ্রি আছে?"),
        ],
        "test": [
            ("en", "what will {item} cost me in total?"),
            ("en", "tell me if {place} is open {time}"),
            ("en", "has {person} replied about {actn} yet?"),
            ("bl", "{item} kinte mot koto porbe?"),
            ("bl", "{place} {time} khola thakbe kina janao"),
            ("bl", "{person} ki {act} niye kichu bolse?"),
            ("bn", "{item} কিনতে মোট কত পড়বে?"),
            ("bn", "{place} {time} খোলা থাকবে কিনা জানাও"),
            ("bn", "{person} কি {act} নিয়ে কিছু বলেছে?"),
        ],
    },
    "ood": {
        "train": [
            ("en", "good morning {person}"), ("en", "the weather in {place} is lovely today"),
            ("en", "i paid {amount} taka for groceries yesterday"),
            ("en", "that movie with {person} was really boring"),
            ("en", "{person} called me yesterday evening"),
            ("en", "the food at {place} was delicious"),
            ("en", "i spent {amount} taka on the rickshaw"),
            ("en", "what a beautiful sunset at {place} today"),
            ("bl", "assalamu alaikum {person}, kemon acho"),
            ("bl", "ajke {place} e onek gorom porse"),
            ("bl", "gotokal bajar e {amount} taka khoroch hoise"),
            ("bl", "ei gaan ta {person} er o khub priyo"),
            ("bl", "{person} gotokal sondhay call disilo"),
            ("bl", "{place} er khabar ta darun chilo"),
            ("bl", "rickshaw te {amount} taka laglo ajke"),
            ("bl", "{place} er akash ta ajke khub sundor"),
            ("bn", "আসসালামু আলাইকুম {person}, কেমন আছো"),
            ("bn", "আজকে {place} এ অনেক গরম পড়েছে"),
            ("bn", "গতকাল বাজারে {amount} টাকা খরচ হয়েছে"),
            ("bn", "এই গানটা {person} এরও খুব প্রিয়"),
            ("bn", "{person} গতকাল সন্ধ্যায় কল দিয়েছিল"),
            ("bn", "{place} এর খাবারটা দারুণ ছিল"),
            ("bn", "রিকশায় {amount} টাকা লাগল আজকে"),
            ("bn", "{place} এর আকাশটা আজকে খুব সুন্দর"),
        ],
        "dev": [
            ("en", "thank you so much {person}"), ("en", "it is raining near {place} now"),
            ("en", "see you later {person}"), ("en", "the tea at {place} was too sweet today"),
            ("bl", "onek dhonnobad {person}"), ("bl", "{place} er kache brishti hocche ekhon"),
            ("bl", "pore dekha hobe {person}"), ("bl", "{place} er cha ta ajke beshi misti chilo"),
            ("bn", "অনেক ধন্যবাদ {person}"), ("bn", "{place} এর কাছে বৃষ্টি হচ্ছে এখন"),
            ("bn", "পরে দেখা হবে {person}"), ("bn", "{place} এর চাটা আজকে বেশি মিষ্টি ছিল"),
        ],
        "test": [
            ("en", "happy birthday to {person}"),
            ("en", "the traffic near {place} was terrible this morning"),
            ("en", "i feel tired after the long journey to {place}"),
            ("en", "congratulations {person}, great news"),
            ("en", "lunch at {place} was heavy today"),
            ("en", "i slept very well last night {person}"),
            ("bl", "{person} er jonmodin ajke, shubho kamona"),
            ("bl", "sokale {place} er rastay onek jam chilo"),
            ("bl", "{place} theke lomba journey kore khub klanto lagche"),
            ("bl", "obhinondon {person}, darun khobor"),
            ("bl", "ajke {place} e dupurer khabar bhari chilo"),
            ("bl", "gotokal rate khub bhalo ghum hoise {person}"),
            ("bn", "{person} এর জন্মদিন আজকে, শুভ কামনা"),
            ("bn", "সকালে {place} এর রাস্তায় অনেক জ্যাম ছিল"),
            ("bn", "{place} থেকে লম্বা জার্নি করে খুব ক্লান্ত লাগছে"),
            ("bn", "অভিনন্দন {person}, দারুণ খবর"),
            ("bn", "আজকে {place} এ দুপুরের খাবার ভারী ছিল"),
            ("bn", "গতকাল রাতে খুব ভালো ঘুম হয়েছে {person}"),
        ],
    },
}

# target rows per label per split (balanced classes incl. ood)
TARGETS = {"train": 480, "dev": 240, "test": 480}
# neutral discourse prefix, shared across labels/splits (no label signal);
# multiplies surface variety for low-slot templates (query/ood)
PREFIX = {"en": ["", "hey, ", "listen, ", "one thing, "],
          "bl": ["", "accha, ", "shono, ", "ekta kotha, "],
          "bn": ["", "আচ্ছা, ", "শোনো, ", "একটা কথা, "]}
_SLOT_RE = re.compile(r"\{(\w+)\}")


def _fill(template, lang, rng):
    body = _SLOT_RE.sub(lambda m: rng.choice(SLOTS[lang][m.group(1)]), template)
    return rng.choice(PREFIX[lang]) + body


def generate(seed=20261215):
    """Return {split: [{text,label,lang,template_id}]}; asserts disjoint
    template strings and disjoint surface texts across splits."""
    seen_templates, seen_texts = {}, set()
    for label, splits in TEMPLATES.items():
        for split, tpls in splits.items():
            for lang, tpl in tpls:
                assert tpl not in seen_templates, f"template reused: {tpl}"
                seen_templates[tpl] = (label, split)
    out = {}
    for split in ("train", "dev", "test"):
        rng = random.Random(f"{seed}-{split}")
        rows = []
        for label in LABELS:
            tpls = TEMPLATES[label][split]
            # cap per-template rows at its slot-combination count, then
            # redistribute the remainder to templates with capacity left
            caps = []
            for lang, tpl in tpls:
                combos = 1
                for slot in _SLOT_RE.findall(tpl):
                    combos *= len(SLOTS[lang][slot])
                caps.append(combos * len(PREFIX[lang]))
            alloc = [min(TARGETS[split] // len(tpls), c) for c in caps]
            left = TARGETS[split] - sum(alloc)
            while left > 0:
                room = [i for i in range(len(tpls)) if alloc[i] < caps[i]]
                if not room:
                    break
                for i in room:
                    if left == 0:
                        break
                    alloc[i] += 1
                    left -= 1
            got = 0
            for ti, (lang, tpl) in enumerate(tpls):
                per = alloc[ti]
                made, attempts = 0, 0
                while made < per and attempts < per * 30:
                    attempts += 1
                    text = _fill(tpl, lang, rng)
                    if text in seen_texts:
                        continue
                    seen_texts.add(text)
                    rows.append({"text": text, "label": label, "lang": lang,
                                 "template_id": f"{label}/{split}/{ti}"})
                    made += 1
                got += made
            assert got >= TARGETS[split] * 0.9, (split, label, got)
        rng.shuffle(rows)
        out[split] = rows
    return out


def template_counts():
    return {label: {s: len(t) for s, t in splits.items()}
            for label, splits in TEMPLATES.items()}
