"""Cue lexicon for the shared-heads prototype (data only, no logic).

Weights are hand-set evidence strengths, not learned parameters and not
probabilities. Bangla script, Banglish (romanised Bangla) and English
cues sit side by side; matching is whole-phrase (see intent.py).
"""

# label -> tuple of (phrase, weight)
INTENT_CUES = {
    "correction": (
        ("actually", 3), ("i meant", 3), ("not that", 3), ("wrong", 3),
        ("correction", 3), ("bhul", 3), ("vul", 3), ("আসলে", 3),
        ("ভুল", 3), ("instead", 2), ("rather", 2), ("eta na", 2),
        ("ota na", 2), ("seta na", 2), ("এটা না", 2), ("ওটা না", 2),
        ("thik kore", 2), ("ঠিক করে", 2), ("bodle", 2), ("বদলে", 2),
        ("change kore", 2), ("sorry", 1), ("maf korben", 1),
    ),
    "confirmation": (
        ("yes", 3), ("thik ache", 3), ("thik ase", 3), ("ঠিক আছে", 3),
        ("হ্যাঁ", 3), ("হ্যা", 3), ("confirmed", 3), ("ha", 2),
        ("hae", 2), ("hya", 2), ("ok", 2), ("okay", 2), ("confirm", 2),
        ("cholbe", 2), ("চলবে", 2), ("raji", 2), ("রাজি", 2),
        ("sure", 2), ("obosshoi", 2), ("অবশ্যই", 2), ("accha", 1),
        ("আচ্ছা", 1), ("done", 1), ("hobe", 1),
    ),
    "rejection": (
        ("lagbe na", 3), ("chai na", 3), ("লাগবে না", 3), ("চাই না", 3),
        ("cancel", 3), ("batil", 3), ("বাতিল", 3), ("never mind", 3),
        ("no thanks", 3), ("na thak", 3), ("na dhonnobad", 3),
        ("no", 2), ("bad dao", 2), ("বাদ দাও", 2), ("hobe na", 2),
        ("হবে না", 2), ("parbo na", 2), ("don't", 2), ("do not", 2),
        ("manbo na", 2), ("thak", 1), ("থাক", 1),
    ),
    "comparison": (
        ("konta bhalo", 3), ("konta valo", 3), ("which is better", 3),
        ("compare", 3), ("tulona", 3), ("তুলনা", 3), ("কোনটা ভালো", 3),
        ("konta sosta", 3), ("vs", 3), ("versus", 3), ("cheye", 3),
        ("চেয়ে", 3), ("cheaper", 2), ("better", 2), ("parthokko", 2),
        ("পার্থক্য", 2), ("difference", 2), ("duitar moddhe", 2),
        ("konta nibo", 2), ("কোনটা নিব", 2),
    ),
    "followup": (
        ("ar ki", 3), ("আর কি", 3), ("what about", 3), ("then what", 3),
        ("tarpor", 2), ("erpor", 2), ("তারপর", 2), ("এরপর", 2),
        ("ar ekta", 2), ("aro", 2), ("আরও", 2), ("porer ta", 2),
        ("পরেরটা", 2), ("oitar", 2), ("agertar", 2), ("oita", 1),
        ("ওটা", 1), ("seta", 1),
    ),
    "question": (
        ("koto", 2), ("kobe", 2), ("kothay", 2), ("keno", 2), ("ken", 2),
        ("kivabe", 2), ("konta", 2), ("what", 2), ("when", 2),
        ("where", 2), ("why", 2), ("how", 2), ("which", 2), ("who", 2),
        ("কি", 2), ("কী", 2), ("কত", 2), ("কবে", 2), ("কোথায়", 2),
        ("কেন", 2), ("কীভাবে", 2), ("কোনটা", 2), ("ki", 1), ("ke", 2),
        ("কে", 2),
    ),
    "request": (
        ("please", 3), ("doya kore", 3), ("দয়া করে", 3), ("kindly", 3),
        ("can you", 3), ("could you", 3), ("parben ki", 3),
        ("পারবেন কি", 3), ("onugroho", 3), ("অনুগ্রহ", 3),
        ("parbe ki", 2), ("request", 2), ("jodi paren", 2),
        ("sahajjo", 2), ("সাহায্য", 2), ("ektu", 1), ("একটু", 1),
    ),
    "command": (
        ("dao", 2), ("koro", 2), ("korun", 2), ("pathao", 2),
        ("dekhao", 2), ("kholo", 2), ("bondho", 2), ("add", 2),
        ("delete", 2), ("remove", 2), ("show", 2), ("open", 2),
        ("close", 2), ("send", 2), ("create", 2), ("update", 2),
        ("banao", 2), ("rakho", 2), ("soriye", 2), ("দাও", 2),
        ("করো", 2), ("করুন", 2), ("পাঠাও", 2), ("দেখাও", 2),
        ("খোলো", 2), ("বন্ধ", 2), ("যোগ", 2), ("মুছে", 2),
        ("বানাও", 2), ("din", 1),
    ),
}

# Generic speech-act forms; a specific intent (correction, comparison,
# ...) with comparable evidence beats these instead of tying with them.
GENERIC_LABELS = ("question", "command")
LABELS = tuple(INTENT_CUES)

BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

# Small number words, enough for temporal offsets and quantities.
NUMBER_WORDS = {
    "ek": 1, "dui": 2, "tin": 3, "char": 4, "pach": 5, "choy": 6,
    "shat": 7, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "এক": 1, "দুই": 2, "তিন": 3, "চার": 4,
    "পাঁচ": 5, "ছয়": 6, "সাত": 7,
}
