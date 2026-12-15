"""Huge synthetic data for agentic/multi-clause scaling (candidate only).

Labels: reminder/task/commitment/order/query/ood, plus a direction task
(self_to_other/other_to_self/self_only/other_to_other/unknown).
Split is by TEMPLATE FAMILY: train/dev/test template strings are disjoint
(asserted) and surface texts are disjoint across splits (asserted in
generate()). Slot vocabularies and cue lexemes necessarily recur across
splits, so this measures construction generalisation on synthetic data,
not real-world accuracy. No user utterances. Train-only mild noise
(discourse prefix, punctuation, occasional typo) is applied after the
disjointness check on the clean surface.
"""
import random
import re

LABELS = ("reminder", "task", "commitment", "order", "query", "ood")
DIR_LABELS = ("self_to_other", "other_to_self", "self_only",
              "other_to_other", "unknown")
LANGS = ("en", "bl", "bn")

_EN_VERB = "call pay submit email renew check fix book water attend print visit send collect update clean prepare review charge file sign".split()
_EN_OBJ = ["the report", "the bill", "the parcel", "the client", "the passport",
           "the fan", "the ticket", "the plants", "the meeting", "the documents",
           "the doctor", "the file", "the form", "the invoice", "the application",
           "the room", "the car", "the phone", "the list", "the package"]
_BL_OBJ = "report bill parcel client passport fan ticket gach meeting document doctor file form invoice application room gari phone list package".split()
_BL_VERB = ["joma deya", "check kora", "pathano", "thik kora", "renew kora",
            "print kora", "dekhano", "update kora", "porishkar kora", "tayar kora",
            "sign kora", "collect kora"]
_BN_OBJ = "রিপোর্ট বিল পার্সেল ক্লায়েন্ট পাসপোর্ট ফ্যান টিকিট গাছ মিটিং ডকুমেন্ট ডাক্তার ফাইল ফর্ম ইনভয়েস আবেদন রুম গাড়ি ফোন লিস্ট প্যাকেজ".split()
_BN_VERB = ["জমা দেওয়া", "চেক করা", "পাঠানো", "ঠিক করা", "নবায়ন করা",
            "প্রিন্ট করা", "দেখানো", "আপডেট করা", "পরিষ্কার করা", "তৈয়ার করা",
            "সাইন করা", "সংগ্রহ করা"]

SLOTS = {
    "en": {
        "act": [f"{v} {o}" for v in _EN_VERB for o in _EN_OBJ],
        "item": ["rice", "dal", "cooking oil", "fresh fish", "chicken", "eggs", "milk",
                 "mangoes", "bananas", "potatoes", "onions", "sugar", "tea leaves",
                 "notebooks", "pens", "a blue shirt", "headphones", "a phone charger",
                 "soap", "shampoo", "medicine", "a ceiling fan", "batteries", "candles",
                 "flour", "salt", "chillies", "ginger", "garlic", "yoghurt", "bread",
                 "butter", "honey", "a notebook", "printer paper", "ink"],
        "person": ["arif", "rahim", "karim", "nusrat", "sakib", "tanvir", "farhana",
                   "ammu", "abbu", "apu", "bhaiya", "the boss", "the landlord",
                   "the teacher", "the driver", "my sister", "my brother", "my friend",
                   "the manager", "the neighbour"],
        "time": [f"{d} at {h}" for d in ("tomorrow", "tonight", "on friday", "on monday",
                                         "on sunday", "next week", "on thursday", "this evening")
                 for h in ("5 pm", "9 am", "7 pm", "noon")][:32],
        "day": ["friday", "monday", "sunday", "tomorrow", "next week", "thursday",
                "saturday", "tuesday"],
        "place": ["the office", "the market", "my home", "the pharmacy", "the station",
                  "the bank", "the school", "the hospital", "the shop", "the bazaar",
                  "the library", "the mosque", "the university", "the airport",
                  "the restaurant", "the village", "the town", "the clinic"],
        "qty": ["1", "2", "3", "5", "10", "2 kg", "1 kg", "5 kg", "500 g", "2 litre",
                "1 dozen", "4"],
        "amount": ["100", "200", "300", "450", "500", "750", "1000", "1200", "2000",
                   "3500", "5000", "10000"],
    },
    "bl": {
        "act": [f"{o} {v}" for o in _BL_OBJ for v in _BL_VERB],
        "item": ["chal", "dal", "tel", "mach", "murgi", "dim", "dudh", "aam", "kola",
                 "alu", "peyaj", "chini", "cha pata", "khata", "kolom", "nil shirt",
                 "headphone", "charger", "shaban", "shampoo", "osudh", "fan", "battery",
                 "mombati", "ata", "lobon", "morich", "ada", "roshun", "doi", "ruti",
                 "makhon", "modhu", "notebook", "kagoj", "kali"],
        "person": ["arif", "rahim", "karim", "nusrat", "sakib", "tanvir", "farhana",
                   "ammu", "abbu", "apu", "bhaiya", "boss", "bariwala", "sir",
                   "driver", "bon", "bhai", "bondhu", "manager", "protibeshi"],
        "time": [f"{d} {h}" for d in ("agamikal", "ajke rate", "shukrobar", "sombar",
                                      "robibar", "agami soptaho", "brihoshpotibar", "ajke sondhay")
                 for h in ("bikal 5tay", "sokal 9tay", "rate 7tay", "dupure")][:32],
        "day": ["shukrobar", "sombar", "robibar", "agamikal", "agami soptaho",
                "brihoshpotibar", "shonibar", "mongolbar"],
        "place": ["office", "bajar", "basha", "pharmacy", "station", "bank", "school",
                  "hospital", "dokan", "library", "mosjid", "university", "airport",
                  "restaurant", "gram", "shohor", "clinic", "market"],
        "qty": ["1 ta", "2 ta", "3 ta", "5 ta", "10 ta", "2 kg", "1 kg", "5 kg",
                "500 gram", "2 litre", "1 dozen", "4 ta"],
        "amount": ["100", "200", "300", "450", "500", "750", "1000", "1200", "2000",
                   "3500", "5000", "10000"],
    },
    "bn": {
        "act": [f"{o} {v}" for o in _BN_OBJ for v in _BN_VERB],
        "item": ["চাল", "ডাল", "তেল", "মাছ", "মুরগি", "ডিম", "দুধ", "আম", "কলা", "আলু",
                 "পেঁয়াজ", "চিনি", "চা পাতা", "খাতা", "কলম", "নীল শার্ট", "হেডফোন",
                 "চার্জার", "সাবান", "শ্যাম্পু", "ওষুধ", "ফ্যান", "ব্যাটারি", "মোমবাতি",
                 "আটা", "লবণ", "মরিচ", "আদা", "রসুন", "দই", "রুটি", "মাখন", "মধু",
                 "নোটবুক", "কাগজ", "কালি"],
        "person": ["আরিফ", "রহিম", "করিম", "নুসরাত", "সাকিব", "তানভীর", "ফারহানা",
                   "আম্মু", "আব্বু", "আপু", "ভাইয়া", "বস", "বাড়িওয়ালা", "স্যার",
                   "ড্রাইভার", "বোন", "ভাই", "বন্ধু", "ম্যানেজার", "প্রতিবেশী"],
        "time": [f"{d} {h}" for d in ("আগামীকাল", "আজকে রাতে", "শুক্রবার", "সোমবার",
                                      "রবিবার", "আগামী সপ্তাহ", "বৃহস্পতিবার", "আজকে সন্ধ্যায়")
                 for h in ("বিকাল ৫টায়", "সকাল ৯টায়", "রাতে ৭টায়", "দুপুরে")][:32],
        "day": ["শুক্রবার", "সোমবার", "রবিবার", "আগামীকাল", "আগামী সপ্তাহ",
                "বৃহস্পতিবার", "শনিবার", "মঙ্গলবার"],
        "place": ["অফিস", "বাজার", "বাসা", "ফার্মেসি", "স্টেশন", "ব্যাংক", "স্কুল",
                  "হাসপাতাল", "দোকান", "লাইব্রেরি", "মসজিদ", "বিশ্ববিদ্যালয়",
                  "বিমানবন্দর", "রেস্টুরেন্ট", "গ্রাম", "শহর", "ক্লিনিক", "মার্কেট"],
        "qty": ["১টা", "২টা", "৩টা", "৫টা", "১০টা", "২ কেজি", "১ কেজি", "৫ কেজি",
                "৫০০ গ্রাম", "২ লিটার", "১ ডজন", "৪টা"],
        "amount": ["১০০", "২০০", "৩০০", "৪৫০", "৫০০", "৭৫০", "১০০০", "১২০০",
                   "২০০০", "৩৫০০", "৫০০০", "১০০০০"],
    },
}
# Expand slot vocabularies combinatorially (modifiers / names / areas) so
# low-slot templates still have large unique-surface capacity at huge scale.
_MOD = {"en": ["", "fresh ", "local ", "good "], "bl": ["", "taja ", "deshi ", "bhalo "],
        "bn": ["", "তাজা ", "দেশি ", "ভালো "]}
_AREA = {"en": ["mirpur", "uttara", "dhanmondi", "banani", "motijheel", "farmgate",
                "jatrabari", "badda", "mohammadpur", "gulshan", "khilgaon", "savar"],
         "bl": ["mirpur", "uttara", "dhanmondi", "banani", "motijheel", "farmgate",
                "jatrabari", "badda", "mohammadpur", "gulshan", "khilgaon", "savar"],
         "bn": ["মিরপুর", "উত্তরা", "ধানমন্ডি", "বনানী", "মতিঝিল", "ফার্মগেট",
                "যাত্রাবাড়ী", "বাড্ডা", "মোহাম্মদপুর", "গুলশান", "খিলগাঁও", "সাভার"]}
_FIRST = {"en": "arif rahim karim nusrat sakib tanvir farhana hasan imran sharmin rony sumon priya arman nabila rubel shanto mehedi tania fahim".split(),
          "bl": "arif rahim karim nusrat sakib tanvir farhana hasan imran sharmin rony sumon priya arman nabila rubel shanto mehedi tania fahim".split(),
          "bn": "আরিফ রহিম করিম নুসরাত সাকিব তানভীর ফারহানা হাসান ইমরান শারমিন রনি সুমন প্রিয়া আরমান নাবিলা রুবেল শান্ত মেহেদী তানিয়া ফাহিম".split()}
_LAST = {"en": "islam ahmed khan rahman chowdhury hassan ali mia sheikh das".split(),
         "bl": "islam ahmed khan rahman chowdhury hassan ali mia sheikh das".split(),
         "bn": "ইসলাম আহমেদ খান রহমান চৌধুরী হাসান আলী মিয়া শেখ দাস".split()}
for _lang in LANGS:
    _s = SLOTS[_lang]
    _s["item"] = [m + i.removeprefix("a ") for m in _MOD[_lang] for i in _s["item"]]
    _s["person"] = _s["person"] + [f"{f} {l}" for f in _FIRST[_lang] for l in _LAST[_lang]]
    if _lang == "en":
        _s["place"] = _s["place"] + [f"the {a} {p.removeprefix('the ')}"
                                     for a in _AREA[_lang] for p in _s["place"][:12]]
    elif _lang == "bl":
        _s["place"] = _s["place"] + [f"{a} er {p}" for a in _AREA[_lang] for p in _s["place"][:12]]
    else:
        _s["place"] = _s["place"] + [f"{a}ের {p}" for a in _AREA[_lang] for p in _s["place"][:12]]
    _s["amount"] = sorted({str(v) for v in
                           [50, 80, 100, 120, 150, 180, 200, 250, 300, 350, 400, 450,
                            500, 600, 700, 750, 800, 900, 1000, 1200, 1500, 1800, 2000,
                            2500, 3000, 3500, 4000, 5000, 6000, 7500, 8000, 10000, 15000, 20000]},
                          key=int) if _lang != "bn" else _s["amount"]
    _s["person2"] = _s["person"]

# label -> split -> lang -> templates. Train 12 / dev 4 / test 6 per lang.
T = {
"reminder": {
 "train": {
  "en": ["remind me to {act} {time}", "set a reminder for {act} {time}",
         "ping me {time} about {act}", "do not let me forget to {act} {time}",
         "alert me {time} so i can {act}", "reminder: {act} {time}",
         "wake me up {time} for {act}", "notify me {time} about {act}",
         "send me a reminder {time} to {act}", "make an alarm {time} for {act}",
         "tell me {time} that {act} is due", "remind me {time}, i must {act}"],
  "bl": ["{time} amake {act} mone koriye dio", "{act} er jonno {time} reminder dao",
         "mone koriye dio {time}, {act} ache", "{time} ekta alarm dao {act} er jonno",
         "bhule jeno na jai, {time} {act} mone koriye dio",
         "{time} janiye dio, {act} korte hobe", "reminder set koro {time} {act}",
         "{act} er age amake signal dio {time}", "alarm bajiye dio {time} {act} er jonno",
         "{time} phone kore mone koriye dio {act}", "kheyal koriye dio {time} {act}",
         "mone rekho {time} amake {act} bolte hobe"],
  "bn": ["{time} আমাকে {act} মনে করিয়ে দিও", "{act} এর জন্য {time} রিমাইন্ডার দাও",
         "মনে করিয়ে দিও {time}, {act} আছে", "{time} একটা অ্যালার্ম দাও {act} এর জন্য",
         "ভুলে যেন না যাই, {time} {act} মনে করিয়ে দিও",
         "{time} জানিয়ে দিও, {act} করতে হবে", "রিমাইন্ডার সেট করো {time} {act}",
         "{act} এর আগে আমাকে সংকেত দিও {time}", "অ্যালার্ম বাজিয়ে দিও {time} {act} এর জন্য",
         "{time} ফোন করে মনে করিয়ে দিও {act}", "খেয়াল করিয়ে দিও {time} {act}",
         "মনে রেখো {time} আমাকে {act} বলতে হবে"]},
 "dev": {
  "en": ["nudge me {time} to {act}", "make sure i remember to {act} {time}",
         "buzz me {time} before {act}", "give me a heads up {time} about {act}"],
  "bl": ["{time} ektu nara dio, {act} baki", "mathay rekho {time} {act} janate hobe",
         "{act} bhule gele {time} mone koriye dis", "ektu kheyal rekho {time} {act}"],
  "bn": ["{time} একটু নাড়া দিও, {act} বাকি", "মাথায় রেখো {time} {act} জানাতে হবে",
         "{act} ভুলে গেলে {time} মনে করিয়ে দিস", "একটু খেয়াল রেখো {time} {act}"]},
 "test": {
  "en": ["drop me a note {time} so i do not miss {act}", "call out {time} when {act} comes up",
         "keep {act} in mind and tell me {time}", "a little warning {time} before i {act} please",
         "flag {act} for me {time}", "chime in {time} about {act}"],
  "bl": ["{time} ekta khobor dio, {act} miss jeno na hoy",
         "{act} er somoy hole {time} dak dio", "bolte bhulo na {time} {act} er kotha",
         "{time} age theke janiye rekho {act}", "ghonta bajiye janio {time} {act}",
         "{act} niye {time} ekbar bollei hobe"],
  "bn": ["{time} একটা খবর দিও, {act} মিস যেন না হয়",
         "{act} এর সময় হলে {time} ডাক দিও", "বলতে ভুলো না {time} {act} এর কথা",
         "{time} আগে থেকে জানিয়ে রেখো {act}", "ঘণ্টা বাজিয়ে জানিও {time} {act}",
         "{act} নিয়ে {time} একবার বললেই হবে"]}},
"task": {
 "train": {
  "en": ["i need to {act} {time}", "add a task: {act} {time}", "todo: {act} by {day}",
         "put {act} on my list for {day}", "{act} is pending for {time}",
         "schedule {act} for {time}", "task for {day}: {act}",
         "i have to {act} {time}", "note down {act} for {day}",
         "{act} needs doing {time}", "plan: {act} {time}", "work item: {act} {time}"],
  "bl": ["{act} korte hobe {time}", "kaj list e rakho: {act} {day}",
         "{act} baki ache, {time} korte hobe", "todo te add koro {act}",
         "{day} er moddhe {act} sesh korte hobe", "ajker kaj: {act}",
         "{act} ta {day} er kaj hishebe likhe rakho", "kaj: {act} {time}",
         "{time} {act} kortei hobe", "list e tolo {act} {day}",
         "{act} pending roilo {time}", "plan koro {act} {time}"],
  "bn": ["{act} করতে হবে {time}", "কাজের লিস্টে রাখো: {act} {day}",
         "{act} বাকি আছে, {time} করতে হবে", "টুডুতে যোগ করো {act}",
         "{day} এর মধ্যে {act} শেষ করতে হবে", "আজকের কাজ: {act}",
         "{act} টা {day} এর কাজ হিসেবে লিখে রাখো", "কাজ: {act} {time}",
         "{time} {act} করতেই হবে", "লিস্টে তোলো {act} {day}",
         "{act} পেন্ডিং রইল {time}", "প্ল্যান করো {act} {time}"]},
 "dev": {
  "en": ["one more thing on the plate: {act} {time}", "{day} i should {act}, keep track",
         "jot down {act} for {time}", "pending work: {act} by {day}"],
  "bl": ["likhe nao, {time} {act}", "kaj baki roilo: {act} {time}",
         "{act} ta mathay rekho, {day} korte hobe", "baki kajer moddhe {act} {time}"],
  "bn": ["লিখে নাও, {time} {act}", "কাজ বাকি রইল: {act} {time}",
         "{act} টা মাথায় রেখো, {day} করতে হবে", "বাকি কাজের মধ্যে {act} {time}"]},
 "test": {
  "en": ["chalk up {act} for {day}", "{act} goes on the board for {time}",
         "another chore: {act} {time}", "file {act} under {day} work",
         "queue {act} for {time}", "the list grows: {act} by {day}"],
  "bl": ["khata te tolo {act} {day}", "{act} ta board e likho {time}",
         "aro ekta jhamela: {act} {time}", "{day} er file e rakho {act}",
         "serial e rakho {act} {time}", "list lomba hocche: {act} {day}"],
  "bn": ["খাতায় তোলো {act} {day}", "{act} টা বোর্ডে লিখো {time}",
         "আরো একটা ঝামেলা: {act} {time}", "{day} এর ফাইলে রাখো {act}",
         "সিরিয়ালে রাখো {act} {time}", "লিস্ট লম্বা হচ্ছে: {act} {day}"]}},
"commitment": {
 "train": {
  "en": ["i will {act} {time}", "i promise to {act} by {day}",
         "i will send {amount} taka to {person} {time}", "count on me, i will {act} {time}",
         "i am committing to {act} {time}", "you have my word, {act} {time}",
         "i shall {act} {time} for sure", "leave {act} to me {time}",
         "i guarantee {act} by {day}", "my responsibility: {act} {time}",
         "i will pay {person} {amount} taka {time}", "i take charge of {act} {time}"],
  "bl": ["ami {time} {act} kore dibo", "kotha dilam, {day} er moddhe {act} hobe",
         "{person} ke {amount} taka {time} diye dibo", "ami obosshoi {act} korbo {time}",
         "promise korlam {act} {time} sesh hobe", "nishchit thako, {time} {act} kore felbo",
         "amar dayitto, {act} {day} er agei hobe", "amar upor chere dao, {act} {time} hobe",
         "ami {person} ke {amount} taka pathiye dibo {time}", "dayitto nilam, {act} {time}",
         "{time} {act} na hole amar dosh", "ami nije {act} kore dibo {time}"],
  "bn": ["আমি {time} {act} করে দিব", "কথা দিলাম, {day} এর মধ্যে {act} হবে",
         "{person} কে {amount} টাকা {time} দিয়ে দিব", "আমি অবশ্যই {act} করব {time}",
         "প্রমিস করলাম {act} {time} শেষ হবে", "নিশ্চিত থাকো, {time} {act} করে ফেলব",
         "আমার দায়িত্ব, {act} {day} এর আগেই হবে", "আমার উপর ছেড়ে দাও, {act} {time} হবে",
         "আমি {person} কে {amount} টাকা পাঠিয়ে দিব {time}", "দায়িত্ব নিলাম, {act} {time}",
         "{time} {act} না হলে আমার দোষ", "আমি নিজে {act} করে দিব {time}"]},
 "dev": {
  "en": ["rest assured, {act} by {day}", "i am on it, {act} finishes {time}",
         "by {day} you will have it: {act}", "consider {act} done {time}"],
  "bl": ["bhorosa rakho, {day} er moddhe {act}", "ami lege gechi, {act} {time} sesh",
         "{day} er moddhe peye jaba: {act}", "{act} hoye geche dhore nao {time}"],
  "bn": ["ভরসা রাখো, {day} এর মধ্যে {act}", "আমি লেগে গেছি, {act} {time} শেষ",
         "{day} এর মধ্যে পেয়ে যাবে: {act}", "{act} হয়ে গেছে ধরে নাও {time}"]},
 "test": {
  "en": ["my word on it, {act} {time}", "i owe you {act} by {day} and will deliver",
         "hand {act} over to me, done {time}", "swear it: {act} {time}",
         "i stand by this, {act} by {day}", "mark my words, {act} {time}"],
  "bl": ["amar kotha pakka, {act} {time}", "{act} amar kase paona, {day} diye dibo",
         "{act} amar hate dao, {time} sesh", "shopoth korlam: {act} {time}",
         "ei kothay ottol ami, {act} {day}", "likhe rakho, {act} {time} hobei"],
  "bn": ["আমার কথা পাকা, {act} {time}", "{act} আমার কাছে পাওনা, {day} দিয়ে দিব",
         "{act} আমার হাতে দাও, {time} শেষ", "শপথ করলাম: {act} {time}",
         "এই কথায় অটল আমি, {act} {day}", "লিখে রাখো, {act} {time} হবেই"]}},
"order": {
 "train": {
  "en": ["order {qty} {item} for me", "please deliver {qty} {item} to {place}",
         "i want to buy {qty} {item}, place the order", "send {qty} {item} to my home {time}",
         "book {qty} {item} from the shop", "get me {qty} {item} from {place}",
         "i would like {qty} {item} delivered {time}", "put in an order for {qty} {item}",
         "{qty} {item}, cash on delivery please", "bring {qty} {item} {time}",
         "i need {qty} {item} at {place}", "deliver {item} {qty} to {person}"],
  "bl": ["{qty} {item} order koro amar jonno", "doya kore {qty} {item} {place} pathiye dao",
         "{qty} {item} kinte chai, order diye dao", "bashay {qty} {item} pathao {time}",
         "dokane {qty} {item} booking dao", "{place} theke {qty} {item} ene dao",
         "{qty} {item} lagbe, bashay pouchiye dio {time}", "{qty} {item} er order confirm koro",
         "{item} {qty} lagbe, delivery {time}", "{qty} {item} niye asho {time}",
         "amar {qty} {item} dorkar {place} e", "{person} ke {qty} {item} pouchiye dao"],
  "bn": ["{qty} {item} অর্ডার করো আমার জন্য", "দয়া করে {qty} {item} {place} পাঠিয়ে দাও",
         "{qty} {item} কিনতে চাই, অর্ডার দিয়ে দাও", "বাসায় {qty} {item} পাঠাও {time}",
         "দোকানে {qty} {item} বুকিং দাও", "{place} থেকে {qty} {item} এনে দাও",
         "{qty} {item} লাগবে, বাসায় পৌঁছে দিও {time}", "{qty} {item} এর অর্ডার কনফার্ম করো",
         "{item} {qty} লাগবে, ডেলিভারি {time}", "{qty} {item} নিয়ে আসো {time}",
         "আমার {qty} {item} দরকার {place} এ", "{person} কে {qty} {item} পৌঁছে দাও"]},
 "dev": {
  "en": ["can i get {qty} {item} sent over {time}?", "home delivery of {qty} {item} please",
         "reserve {qty} {item} for {time}", "ship {qty} {item} to {place}"],
  "bl": ["{qty} {item} bashay pathano jabe ki {time}?", "home delivery dao {qty} {item}",
         "{time} er jonno {qty} {item} reserve rakho", "{place} e {qty} {item} pathiye dio"],
  "bn": ["{qty} {item} বাসায় পাঠানো যাবে কি {time}?", "হোম ডেলিভারি দাও {qty} {item}",
         "{time} এর জন্য {qty} {item} রিজার্ভ রাখো", "{place} এ {qty} {item} পাঠিয়ে দিও"]},
 "test": {
  "en": ["add {qty} {item} to my cart and checkout", "a delivery of {qty} {item} to {place}, please",
         "fetch {qty} {item} from {place} {time}", "{item} please, {qty}, to {place}",
         "arrange {qty} {item} for {person} {time}", "stock me up with {qty} {item}"],
  "bl": ["cart e {qty} {item} diye checkout koro", "{place} e {qty} {item} delivery chai",
         "{place} theke {qty} {item} tule ano {time}", "{item} dao, {qty}, {place} e",
         "{person} er jonno {qty} {item} bebostha koro {time}", "bashay {qty} {item} stock kore dao"],
  "bn": ["কার্টে {qty} {item} দিয়ে চেকআউট করো", "{place} এ {qty} {item} ডেলিভারি চাই",
         "{place} থেকে {qty} {item} তুলে আনো {time}", "{item} দাও, {qty}, {place} এ",
         "{person} এর জন্য {qty} {item} ব্যবস্থা করো {time}", "বাসায় {qty} {item} স্টক করে দাও"]}},
"query": {
 "train": {
  "en": ["how much is {item}?", "when does {place} open?", "what is the status of {act}?",
         "where is {person} now?", "how many {item} are left?", "any update on {act}?",
         "is {person} available {time}?", "what will {item} cost in total?",
         "has {person} replied about {act} yet?", "which {item} is available at {place}?",
         "how long will {act} take?", "who is at {place} now?"],
  "bl": ["{item} er dam koto?", "{place} kokhon khulbe?", "{act} er khobor ki?",
         "{person} ekhon kothay?", "koyta {item} baki ache?", "{act} niye update ache ki?",
         "{person} ki {time} free ache?", "{item} kinte mot koto porbe?",
         "{person} ki {act} niye kichu bolse?", "{place} e kon {item} ache?",
         "{act} korte kotokhon lagbe?", "{place} e ekhon ke ache?"],
  "bn": ["{item} এর দাম কত?", "{place} কখন খুলবে?", "{act} এর খবর কী?",
         "{person} এখন কোথায়?", "কয়টা {item} বাকি আছে?", "{act} নিয়ে আপডেট আছে কি?",
         "{person} কি {time} ফ্রি আছে?", "{item} কিনতে মোট কত পড়বে?",
         "{person} কি {act} নিয়ে কিছু বলেছে?", "{place} এ কোন {item} আছে?",
         "{act} করতে কতক্ষণ লাগবে?", "{place} এ এখন কে আছে?"]},
 "dev": {
  "en": ["tell me if {place} is open {time}", "do you know the price of {item}?",
         "when will {person} arrive?", "is {item} in stock at {place}?"],
  "bl": ["{place} {time} khola thakbe kina janao", "{item} er dam jano ki?",
         "{person} kokhon asbe?", "{place} e {item} stock ache ki?"],
  "bn": ["{place} {time} খোলা থাকবে কিনা জানাও", "{item} এর দাম জানো কি?",
         "{person} কখন আসবে?", "{place} এ {item} স্টক আছে কি?"]},
 "test": {
  "en": ["i wonder what {item} sells for at {place}", "any idea when {person} gets back?",
         "curious about {act}, what happened?", "the rate for {item} today, anyone?",
         "has the {place} crowd thinned out?", "what time does {person} usually call?"],
  "bl": ["{place} e {item} koto kore bikri hocche jante chai", "{person} kobe firbe idea ache?",
         "{act} niye curious, ki holo?", "ajke {item} er rate koto, keu jano?",
         "{place} er bhir komse ki?", "{person} sadharonoto kokhon call dey?"],
  "bn": ["{place} এ {item} কত করে বিক্রি হচ্ছে জানতে চাই", "{person} কবে ফিরবে আইডিয়া আছে?",
         "{act} নিয়ে কৌতূহল, কী হলো?", "আজকে {item} এর রেট কত, কেউ জানো?",
         "{place} এর ভিড় কমেছে কি?", "{person} সাধারণত কখন কল দেয়?"]}},
"ood": {
 "train": {
  "en": ["good morning {person}", "the weather near {place} is lovely today",
         "i paid {amount} taka for groceries yesterday", "that movie with {person} was boring",
         "{person} called me yesterday evening", "the food at {place} was delicious",
         "i spent {amount} taka on the rickshaw", "what a beautiful sunset at {place}",
         "thank you so much {person}", "it is raining near {place} now",
         "happy birthday to {person}", "the traffic near {place} was terrible"],
  "bl": ["assalamu alaikum {person}, kemon acho", "ajke {place} e onek gorom porse",
         "gotokal bajar e {amount} taka khoroch hoise", "ei gaan ta {person} er khub priyo",
         "{person} gotokal sondhay call disilo", "{place} er khabar ta darun chilo",
         "rickshaw te {amount} taka laglo ajke", "{place} er akash ta khub sundor",
         "onek dhonnobad {person}", "{place} er kache brishti hocche ekhon",
         "{person} er jonmodin ajke, shubho kamona", "sokale {place} er rastay onek jam chilo"],
  "bn": ["আসসালামু আলাইকুম {person}, কেমন আছো", "আজকে {place} এ অনেক গরম পড়েছে",
         "গতকাল বাজারে {amount} টাকা খরচ হয়েছে", "এই গানটা {person} এর খুব প্রিয়",
         "{person} গতকাল সন্ধ্যায় কল দিয়েছিল", "{place} এর খাবারটা দারুণ ছিল",
         "রিকশায় {amount} টাকা লাগল আজকে", "{place} এর আকাশটা খুব সুন্দর",
         "অনেক ধন্যবাদ {person}", "{place} এর কাছে বৃষ্টি হচ্ছে এখন",
         "{person} এর জন্মদিন আজকে, শুভ কামনা", "সকালে {place} এর রাস্তায় অনেক জ্যাম ছিল"]},
 "dev": {
  "en": ["see you later {person}", "the tea at {place} was too sweet today",
         "congratulations {person}, great news", "i slept very well last night {person}"],
  "bl": ["pore dekha hobe {person}", "{place} er cha ta beshi misti chilo",
         "obhinondon {person}, darun khobor", "gotokal rate khub bhalo ghum hoise {person}"],
  "bn": ["পরে দেখা হবে {person}", "{place} এর চাটা বেশি মিষ্টি ছিল",
         "অভিনন্দন {person}, দারুণ খবর", "গতকাল রাতে খুব ভালো ঘুম হয়েছে {person}"]},
 "test": {
  "en": ["lunch at {place} was heavy today", "i feel tired after the journey to {place}",
         "the old house near {place} looks haunted", "my childhood near {place} was happy",
         "that song reminds me of {person}", "winter mornings at {place} are foggy"],
  "bl": ["ajke {place} e dupurer khabar bhari chilo", "{place} theke journey kore klanto lagche",
         "{place} er purano basha ta bhuter moto lage", "{place} er kache shoishob khub sundor chilo",
         "ei gaan shunle {person} er kotha mone pore", "shiter sokale {place} e kuasha thake"],
  "bn": ["আজকে {place} এ দুপুরের খাবার ভারী ছিল", "{place} থেকে জার্নি করে ক্লান্ত লাগছে",
         "{place} এর পুরানো বাসাটা ভূতের মতো লাগে", "{place} এর কাছে শৈশব খুব সুন্দর ছিল",
         "এই গান শুনলে {person} এর কথা মনে পড়ে", "শীতের সকালে {place} এ কুয়াশা থাকে"]}},
}

# Direction templates: flow -> split -> lang -> templates (6/3/4 per lang).
D = {
"self_to_other": {
 "train": {
  "en": ["i will send {amount} taka to {person} {time}", "i am giving {item} to {person}",
         "i will pay {person} {amount} taka {time}", "i sent the parcel to {person} {time}",
         "i will hand {item} over to {person}", "i transferred {amount} taka to {person}"],
  "bl": ["ami {person} ke {amount} taka dibo {time}", "ami {person} ke {item} dichhi",
         "{person} ke {amount} taka pathiye dibo {time}", "ami parcel ta {person} ke pathalam",
         "{item} ta {person} er hate diye dibo", "ami {person} ke taka ferot dibo {time}"],
  "bn": ["আমি {person} কে {amount} টাকা দিব {time}", "আমি {person} কে {item} দিচ্ছি",
         "{person} কে {amount} টাকা পাঠিয়ে দিব {time}", "আমি পার্সেলটা {person} কে পাঠালাম",
         "{item} টা {person} এর হাতে দিয়ে দিব", "আমি {person} কে টাকা ফেরত দিব {time}"]},
 "dev": {
  "en": ["{person} gets {amount} taka from me {time}", "my {item} goes to {person} {time}",
         "i owe {person} {amount} taka, paying {time}"],
  "bl": ["{person} amar theke {amount} taka pabe {time}", "amar {item} {person} er kache jabe",
         "{person} amar kase {amount} taka pay, {time} dibo"],
  "bn": ["{person} আমার থেকে {amount} টাকা পাবে {time}", "আমার {item} {person} এর কাছে যাবে",
         "{person} আমার কাছে {amount} টাকা পায়, {time} দিব"]},
 "test": {
  "en": ["from my pocket to {person}: {amount} taka {time}", "i am the one paying {person} {time}",
         "{person} will receive {item} from my hands", "sending my {item} out to {person} {time}"],
  "bl": ["amar pocket theke {person} er kache {amount} taka {time}", "ami nijei {person} ke pay korbo",
         "{person} amar hat theke {item} pabe", "amar {item} {person} er dike pathachhi {time}"],
  "bn": ["আমার পকেট থেকে {person} এর কাছে {amount} টাকা {time}", "আমি নিজেই {person} কে পে করব",
         "{person} আমার হাত থেকে {item} পাবে", "আমার {item} {person} এর দিকে পাঠাচ্ছি {time}"]}},
"other_to_self": {
 "train": {
  "en": ["{person} will send me {amount} taka {time}", "send me {qty} {item} {time}",
         "{person} gave me {item} yesterday", "deliver {qty} {item} to my home",
         "i received {amount} taka from {person}", "{person} is bringing {item} for me"],
  "bl": ["{person} amake {amount} taka dibe {time}", "amake {qty} {item} pathao {time}",
         "{person} gotokal amake {item} dilo", "bashay {qty} {item} delivery dao",
         "ami {person} er theke {amount} taka pelam", "{person} amar jonno {item} anche"],
  "bn": ["{person} আমাকে {amount} টাকা দিবে {time}", "আমাকে {qty} {item} পাঠাও {time}",
         "{person} গতকাল আমাকে {item} দিল", "বাসায় {qty} {item} ডেলিভারি দাও",
         "আমি {person} এর থেকে {amount} টাকা পেলাম", "{person} আমার জন্য {item} আনছে"]},
 "dev": {
  "en": ["{amount} taka is coming to me from {person}", "my {item} arrives from {place} {time}",
         "{person} owes me {amount} taka"],
  "bl": ["{amount} taka {person} er theke amar kache ashche", "amar {item} {place} theke ashbe {time}",
         "{person} amar kase {amount} taka rini"],
  "bn": ["{amount} টাকা {person} এর থেকে আমার কাছে আসছে", "আমার {item} {place} থেকে আসবে {time}",
         "{person} আমার কাছে {amount} টাকা ঋণী"]},
 "test": {
  "en": ["into my hands from {person}: {item}", "i am the one receiving {amount} taka {time}",
         "{person} hands {item} over to me {time}", "incoming for me: {qty} {item} from {place}"],
  "bl": ["{person} er hat theke amar hate {item}", "ami nijei {amount} taka pachhi {time}",
         "{person} {item} amar hate tule dibe {time}", "amar jonno ashche {qty} {item} {place} theke"],
  "bn": ["{person} এর হাত থেকে আমার হাতে {item}", "আমি নিজেই {amount} টাকা পাচ্ছি {time}",
         "{person} {item} আমার হাতে তুলে দিবে {time}", "আমার জন্য আসছে {qty} {item} {place} থেকে"]}},
"self_only": {
 "train": {
  "en": ["i will go to {place} {time}", "i am buying {item} for myself {time}",
         "i need to {act} {time}", "i will study at {place} {time}",
         "i cooked {item} for myself", "i am saving {amount} taka every month"],
  "bl": ["ami {place} e jabo {time}", "ami nijer jonno {item} kinbo {time}",
         "amar {act} korte hobe {time}", "ami {place} e porashona korbo {time}",
         "ami nijer jonno {item} ranna korlam", "ami proti mashe {amount} taka jomachhi"],
  "bn": ["আমি {place} এ যাব {time}", "আমি নিজের জন্য {item} কিনব {time}",
         "আমার {act} করতে হবে {time}", "আমি {place} এ পড়াশোনা করব {time}",
         "আমি নিজের জন্য {item} রান্না করলাম", "আমি প্রতি মাসে {amount} টাকা জমাচ্ছি"]},
 "dev": {
  "en": ["my own plan: {act} {time}", "i keep {amount} taka aside for myself",
         "going to {place} alone {time}"],
  "bl": ["amar nijer plan: {act} {time}", "nijer jonno {amount} taka alada rakhi",
         "eka {place} e jachhi {time}"],
  "bn": ["আমার নিজের প্ল্যান: {act} {time}", "নিজের জন্য {amount} টাকা আলাদা রাখি",
         "একা {place} এ যাচ্ছি {time}"]},
 "test": {
  "en": ["solo trip to {place} {time}, just me", "i treat myself to {item} {time}",
         "my savings grow by {amount} taka", "i walk to {place} every morning"],
  "bl": ["eka eka {place} trip {time}, shudhu ami", "nijeke {item} diye treat kori {time}",
         "amar savings {amount} taka barlo", "ami protidin sokale {place} e hati"],
  "bn": ["একা একা {place} ট্রিপ {time}, শুধু আমি", "নিজেকে {item} দিয়ে ট্রিট করি {time}",
         "আমার সেভিংস {amount} টাকা বাড়ল", "আমি প্রতিদিন সকালে {place} এ হাঁটি"]}},
"other_to_other": {
 "train": {
  "en": ["{person} will send {amount} taka to {person2} {time}",
         "{person} gave {item} to {person2} yesterday",
         "{person} is delivering {qty} {item} to {person2}",
         "the shop sent {item} to {person} {time}",
         "{person} paid {person2} {amount} taka", "{person} handed the parcel to {person2}"],
  "bl": ["{person} {person2} ke {amount} taka dibe {time}",
         "{person} gotokal {person2} ke {item} dilo",
         "{person} {person2} ke {qty} {item} delivery dichhe",
         "dokan theke {item} {person} er kache gelo {time}",
         "{person} {person2} ke {amount} taka dilo", "{person} parcel ta {person2} ke dilo"],
  "bn": ["{person} {person2} কে {amount} টাকা দিবে {time}",
         "{person} গতকাল {person2} কে {item} দিল",
         "{person} {person2} কে {qty} {item} ডেলিভারি দিচ্ছে",
         "দোকান থেকে {item} {person} এর কাছে গেল {time}",
         "{person} {person2} কে {amount} টাকা দিল", "{person} পার্সেলটা {person2} কে দিল"]},
 "dev": {
  "en": ["{amount} taka moves from {person} to {person2}", "{person2} receives {item} from {person}",
         "{person} owes {person2} {amount} taka"],
  "bl": ["{amount} taka {person} theke {person2} er kache jachhe",
         "{person2} {person} er theke {item} pachhe", "{person} {person2} er kase {amount} taka rini"],
  "bn": ["{amount} টাকা {person} থেকে {person2} এর কাছে যাচ্ছে",
         "{person2} {person} এর থেকে {item} পাচ্ছে", "{person} {person2} এর কাছে {amount} টাকা ঋণী"]},
 "test": {
  "en": ["between them: {person} pays {person2} {time}", "{item} changes hands from {person} to {person2}",
         "their deal: {qty} {item} for {amount} taka", "{person2} collects {item} from {person} {time}"],
  "bl": ["tader moddhe: {person} {person2} ke pay korbe {time}",
         "{item} hat bodol hocche {person} theke {person2}", "tader deal: {qty} {item} {amount} taka",
         "{person2} {person} er theke {item} collect korbe {time}"],
  "bn": ["তাদের মধ্যে: {person} {person2} কে পে করবে {time}",
         "{item} হাত বদল হচ্ছে {person} থেকে {person2}", "তাদের ডিল: {qty} {item} {amount} টাকা",
         "{person2} {person} এর থেকে {item} কালেক্ট করবে {time}"]}},
"unknown": {
 "train": {
  "en": ["good morning {person}", "the weather near {place} is nice", "just {item}",
         "that film was long", "it rained at {place}", "nice day today"],
  "bl": ["shuvo sokal {person}", "{place} er abhawa bhalo", "shudhu {item}",
         "cinema ta lomba chilo", "{place} e brishti holo", "ajke din ta sundor"],
  "bn": ["শুভ সকাল {person}", "{place} এর আবহাওয়া ভালো", "শুধু {item}",
         "সিনেমাটা লম্বা ছিল", "{place} এ বৃষ্টি হলো", "আজকে দিনটা সুন্দর"]},
 "dev": {
  "en": ["see you {person}", "cloudy over {place}", "hmm, interesting"],
  "bl": ["dekha hobe {person}", "{place} er upor megh", "hmm, mojar bepar"],
  "bn": ["দেখা হবে {person}", "{place} এর উপর মেঘ", "হুম, মজার ব্যাপার"]},
 "test": {
  "en": ["foggy morning at {place}", "what a song, {person}", "the old road near {place}"],
  "bl": ["{place} e kuashar sokal", "ki gaan, {person}", "{place} er purano rasta"],
  "bn": ["{place} এ কুয়াশার সকাল", "কী গান, {person}", "{place} এর পুরানো রাস্তা"]}},
}

_SCENE = {"en": ["", "today", "this morning", "yesterday", "last night", "at home",
                 "in the village", "near the river", "after lunch", "before sunset",
                 "on friday", "in winter"],
          "bl": ["", "ajke", "ajke sokale", "gotokal", "gotokal rate", "bashay",
                 "grame", "nodir kache", "dupurer khabarer pore", "suryaster age",
                 "shukrobar", "shite"],
          "bn": ["", "আজকে", "আজকে সকালে", "গতকাল", "গতকাল রাতে", "বাসায়",
                 "গ্রামে", "নদীর কাছে", "দুপুরের খাবারের পরে", "সূর্যাস্তের আগে",
                 "শুক্রবার", "শীতে"]}
for _lang in LANGS:
    SLOTS[_lang]["scene"] = _SCENE[_lang]
# Neutral scene adjunct on low-slot families (ood/query/unknown) in every
# split: shared variation, no label signal, expands unique-surface capacity.
for _table, _label in ((T, "ood"), (T, "query"), (D, "unknown")):
    for _split in _table[_label]:
        for _lang in LANGS:
            _table[_label][_split][_lang] = [
                (t[:-1] + " {scene}?" if t.endswith("?") else t + " {scene}")
                for t in _table[_label][_split][_lang]]

PREFIX = {"en": ["", "hey, ", "listen, ", "one thing, ", "please, ", "ok so, "],
          "bl": ["", "accha, ", "shono, ", "ekta kotha, ", "please, ", "hmm, "],
          "bn": ["", "আচ্ছা, ", "শোনো, ", "একটা কথা, ", "প্লিজ, ", "হুম, "]}
_SLOT_RE = re.compile(r"\{(\w+)\}")


def _typo(text, rng):
    words = text.split()
    cand = [i for i, w in enumerate(words) if len(w) > 4]
    if not cand:
        return text
    i = rng.choice(cand)
    w = words[i]
    op = rng.random()
    if op < 0.4:  # drop a vowel (latin) or a character
        pos = [j for j, c in enumerate(w) if c in "aeiou"] or list(range(1, len(w)))
        j = rng.choice(pos)
        w = w[:j] + w[j + 1:]
    elif op < 0.7 and len(w) > 3:  # adjacent swap
        j = rng.randrange(len(w) - 1)
        w = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    else:
        j = rng.randrange(1, len(w))
        w = w[:j] + w[j] + w[j:]
    words[i] = w
    return " ".join(words)


def _fill(tpl, lang, rng, noise):
    body = _SLOT_RE.sub(lambda m: rng.choice(SLOTS[lang][m.group(1)]), tpl)
    # Neutral discourse prefix is part of the clean surface in every split
    # (shared, no label signal); it also multiplies low-slot capacity.
    body = rng.choice(PREFIX[lang]) + body
    body = re.sub(r"\s+", " ", body).replace(" ?", "?").strip()
    if not noise:
        return body
    if rng.random() < 0.35:
        body = rng.choice(PREFIX[lang]) + body
    body = re.sub(r"\s+", " ", body).replace(" ?", "?").strip()
    if rng.random() < 0.12:
        body = _typo(body, rng)
    if rng.random() < 0.15 and not body.endswith(("?", "।")):
        body += rng.choice([".", "!", "।"] if lang == "bn" else [".", "!"])
    return body


def _gen(table, labels, per_label, seed, noise_train=True):
    seen_tpl, seen_text = {}, set()
    for label in labels:
        for split, langs in table[label].items():
            for lang, tpls in langs.items():
                for tpl in tpls:
                    assert tpl not in seen_tpl, f"template reused: {tpl}"
                    seen_tpl[tpl] = (label, split)
    out = {}
    for split in ("dev", "test", "train"):  # held-out fixed vs train size
        rng = random.Random(f"{seed}-{split}")
        rows = []
        for label in labels:
            pool = [(lang, i, tpl) for lang in LANGS
                    for i, tpl in enumerate(table[label][split][lang])]
            # Capacity-aware allocation: equal per template, capped at 85%
            # of its slot-combination count, remainder redistributed.
            caps = []
            for lang, _i, tpl in pool:
                c = 1
                for slot in _SLOT_RE.findall(tpl):
                    c *= len(SLOTS[lang][slot])
                caps.append(max(1, int(c * len(PREFIX[lang]) * 0.85)))
            alloc = [0] * len(pool)
            left = per_label[split]
            while left > 0:
                room = [i for i in range(len(pool)) if alloc[i] < caps[i]]
                assert room, (split, label, "capacity exhausted", left)
                share = max(1, left // len(room))
                for i in room:
                    add = min(share, caps[i] - alloc[i], left)
                    alloc[i] += add
                    left -= add
                    if left == 0:
                        break
            order = list(range(len(pool)))
            rng.shuffle(order)
            for oi in order:
                lang, ti, tpl = pool[oi]
                made, attempts = 0, 0
                while made < alloc[oi]:
                    attempts += 1
                    assert attempts < alloc[oi] * 80 + 100, (split, label, tpl, made)
                    clean = _fill(tpl, lang, rng, noise=False)
                    if clean in seen_text:
                        continue
                    seen_text.add(clean)
                    text = clean
                    if split == "train" and noise_train:
                        if rng.random() < 0.12:
                            text = _typo(text, rng)
                        if rng.random() < 0.15 and not text.endswith(("?", "।")):
                            text += rng.choice([".", "!", "।"] if lang == "bn" else [".", "!"])
                    rows.append({"text": text, "label": label, "lang": lang,
                                 "template_id": f"{label}/{split}/{lang}/{ti}"})
                    made += 1
        rng.shuffle(rows)
        out[split] = rows
    return out


def generate(per_label, seed=20261215):
    """per_label: {split: rows per label}. Returns {split: rows}."""
    return _gen(T, LABELS, per_label, seed)


def generate_direction(per_label, seed=20261216):
    return _gen(D, DIR_LABELS, per_label, seed)


def template_counts(table=None, labels=None):
    table, labels = (T, LABELS) if table is None else (table, labels)
    return {label: {s: sum(len(v) for v in table[label][s].values())
                    for s in table[label]} for label in labels}


CONNECTORS = {"en": [" and ", " then ", ", and then ", " but ", "; "],
              "bl": [" ar ", " tarpor ", ", ar ", " kintu ", "; "],
              "bn": [" আর ", " তারপর ", ", আর ", " কিন্তু ", "; "]}


def compose_compound(rows, n, seed):
    """Compose 2-3 clause compounds from single-clause rows (same lang,
    in-domain labels only). Returns [{text, labels, lang}]."""
    rng = random.Random(seed)
    by_lang = {lang: [r for r in rows if r["lang"] == lang and r["label"] != "ood"]
               for lang in LANGS}
    out, seen = [], set()
    while len(out) < n:
        lang = rng.choice(LANGS)
        k = 2 if rng.random() < 0.75 else 3
        parts = [rng.choice(by_lang[lang]) for _ in range(k)]
        texts = []
        for p in parts:
            t = p["text"].strip().rstrip(".!।")
            for pre in PREFIX[lang]:
                if pre and t.startswith(pre):
                    t = t[len(pre):]
                    break
            texts.append(t.replace(",", ""))
        text = texts[0]
        for t in texts[1:]:
            conn = "; " if text.endswith("?") else rng.choice(CONNECTORS[lang])
            text += conn + t
        if text in seen:
            continue
        seen.add(text)
        out.append({"text": text, "labels": [p["label"] for p in parts],
                    "parts": texts, "lang": lang})
    return out
