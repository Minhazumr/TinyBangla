package tinymodel


/**
 * Parity port of agentic_heads/heads.py + __init__.analyze_agentic
 * (2026-12-16). Rule+trained hybrid: strong rules win, decisive
 * model wins when rules weak, disagreement ambiguous, both weak
 * abstain -- the app asks instead of guessing. Slots are
 * deterministic extraction only; the model never invents a value.
 * Additive/opt-in; TinyModel.predict untouched.
 */
data class AgenticDirection(
    var actor: String, val recipient: String?, val flow: String,
    val evidence: MutableList<String>,
)
data class AgenticQuantity(val value: Double, val unit: String)
data class AgenticSlots(
    val amount: Double?, val quantity: AgenticQuantity?,
    val temporal: List<TemporalEntry>, val actionText: String?,
)
data class AgenticResult(
    val text: String?, var label: String?, var status: String,
    var source: String, val confidence: Double,
    val candidates: List<String>, var reason: String?,
    val evidence: Any, val modelProba: Map<String, Double>,
    val ruleScores: Map<String, Int>, val direction: AgenticDirection,
    val slots: AgenticSlots, val polarity: String,
    val conditional: Boolean,
    var needsConfirmation: List<String>,
    var span: IntRange? = null, var connector: String? = null,
    var relation: String? = null,
)
data class AgenticAnalysis(
    val text: String?, val status: String,
    val clauses: List<AgenticResult>, val labels: List<String?>,
    val needsConfirmation: List<String>,
)

/** Python round(): half-even on the exact binary double. */
internal fun pyRound(x: Double, digits: Int): Double =
    java.math.BigDecimal(x)
        .setScale(digits, java.math.RoundingMode.HALF_EVEN).toDouble()

object AgenticHeads {
    private val PATTERNS: Map<String, List<Triple<java.util.regex.Pattern, String, Int>>> =
        AgenticLexicon.CUES.mapValues { (_, cues) ->
            cues.map { (p, w) -> Triple(AgenticRegex.wholePhrase(p), p, w) }
        }
    private val AMOUNT = AgenticRegex.compile(
        """(\d+(?:[.,]\d+)?)\s*(taka|tk|টাকা|৳)\b""")
    // (?!\w), not \b: Bangla units end in a vowel sign, so \b fires
    // inside a time expression ("9টা" in "৯টায়") and counts it as qty.
    private val QTY = AgenticRegex.compile(
        """(?<!\w)(\d+(?:[.,]\d+)?|এক|দুই|তিন|চার|পাঁচ|আধা|ek|dui|tin)\s*(kg|g|gram|litre|liter|l|ml|ta|ti|piece|pcs|dozen|কেজি|গ্রাম|লিটার|টা|টি|ডজন)(?!\w)""")
    private val QTY_WORDS = mapOf("এক" to 1.0, "দুই" to 2.0, "তিন" to 3.0,
        "চার" to 4.0, "পাঁচ" to 5.0, "আধা" to 0.5, "ek" to 1.0,
        "dui" to 2.0, "tin" to 3.0)
    private val RECIPIENT = AgenticRegex.compile(
        """(?<!\w)([^\s,.;।!?]+)\s+(ke|কে)(?!\w)""")
    // Vague referents (heads.py _VAGUE): resolved action whose only
    // object is one of these asks instead of false-accepting.
    private val VAGUE = setOf(
        "eta", "eita", "ota", "oita", "sheta", "jinishta", "jinista",
        "jinish", "jinis", "it", "that", "this",
        "এটা", "এইটা", "ওটা", "ওইটা", "সেটা", "জিনিসটা", "জিনিস")
    private val VAGUE_OK = VAGUE + setOf(
        "oi", "ei", "ta", "ti", "to", "please", "plz", "niye", "esho",
        "ano", "pathao", "pathiye", "dio", "dao", "kore", "lagbe",
        "send", "do", "na", "না", "ওই", "এই", "টা", "টি", "তো", "নিয়ে", "এসো",
        "আনো", "পাঠাও", "করে", "দিও", "দাও", "লাগবে")
    // OOD-hard guards (heads.py): uncertain/reported/third-person/
    // past/greeting ask; conditional/negated/cancel keep label+flag.
    private val UNCERTAIN = listOf(
        "hoyto", "হয়তো", "maybe", "probably", "perhaps", "mone hoy",
        "মনে হয়", "sure na", "jani na", "জানি না", "thik nai", "ঠিক নাই",
        "mone hocche", "মনে হচ্ছে", "hoito", "not sure")
    private val REPORTED = setOf(
        "bollo", "bolse", "bolese", "boleche", "বলল", "বলসে", "বলেছে",
        "said", "told")
    private val THIRD_FUTURE = setOf(
        "dibe", "asbe", "jabe", "korbe", "pathabe", "kinbe", "anbe",
        "nibe", "debe", "nebe", "দিবে", "আসবে", "যাবে", "করবে", "পাঠাবে", "কিনবে", "দেবে", "নেবে",
        "আনবে", "নিবে")
    private val COND_SUFFIX = setOf(
        "thakle", "ashle", "hole", "parle", "paile", "থাকলে", "আসলে",
        "হলে", "পারলে", "পাইলে")
    private val CANCEL = listOf(
        "cancel", "batil", "বাতিল", "bad dao", "bad diye dao",
        "off kore dao")
    // Completed / not-yet actions (heads.py): already-done or
    // explicitly-not-done statements ask, not resolve as future
    // commitment/order. Query/future/imperative/consider-done exempt.
    private val COMPLETED_SUFFIX = listOf(
        "echi", "echo", "eche", "য়েছি", "য়েছো", "য়েছে", "রেছি", "রেছো",
        "রেছে", "লেছি", "লেছো", "লেছে", "নেছি", "নেছো", "নেছে")
    private val COMPLETED_TOKENS = setOf(
        "dilam", "dile", "dilo", "korlam", "korle", "korlo", "pathalam",
        "pathale", "pathalo", "fellam", "gelam", "gelo",
        "disi", "uthsi", "felsi", "bolsi",
        "দিলাম", "দিলে", "দিল", "করলাম", "করলে", "করল", "পাঠালাম",
        "পাঠালে", "পাঠাল", "ফেললাম", "গেলাম", "গেল")
    private val COMPLETED_PHRASES = listOf(
        "hoye geche", "hoye gelo", "হয়ে গেছে", "হয়ে গেল",
        "already sent", "already paid", "already done",
        "already given", "already submitted",
        "sent it", "i sent", "i paid", "we sent")
    private val NOT_YET = listOf(
        "hoyni", "হয়নি", "ekhono", "এখনো", "not done yet",
        "haven't", "hasn't", "have not", "has not")
    // Negated reminder request (heads.py _REMINDER_CANCEL):
    // "never remind me" / "mone korio na" / "মনে করিয়ে দিও না"
    // ask (cancelled_action), never create the cancelled
    // reminder. Strict adjacency keeps negated content, "don't
    // let me forget" and date corrections positive.
    private val REMINDER_CANCEL = AgenticRegex.compile(
        """(?<!\w)(?:never|don't|dont|do not|stop)\s+(?:remind|reminding)(?!\w)|(?<!\w)(?:remind|mone kor\w*|মনে কর[^\s]*)(?:\s+(?:korio|koro|koren|dio|dao|diyen|diben|den|দিও|দাও|দিয়েন|দিবেন|দেন))?\s+(?:na|না)(?!\w)|(?<!\w)(?:knock|nok|নক)\s+(?:dio|diyo|দিও|দিয়ো)\s+(?:na|না)(?!\w)|(?<!\w)(?:mono (?:khorai|korai)|mon ot rakhai|মনো খরাই|মনত রাখাই|মনোত রাখাই)(?:\s+(?:dio|দিও))?\s+(?:na|না)(?!\w)""")

    private fun completedGuard(low: String, toks: List<String>,
                               tokset: Set<String>,
                               label: String?): String? {
        if (label == "query") return null
        if (toks.any { isSelfFuture(it) } ||
            tokset.intersect(setOf("will", "'ll", "ll")).isNotEmpty())
            return null
        if (tokset.intersect(setOf("dao", "dio", "den", "koro", "koren",
                "দাও", "দিও", "দেন", "করো", "করেন", "dis", "diyo",
                "esho", "eno", "দিস", "দিয়ো", "এসো", "এনো", "বলো",
                "ডাকো", "জানাও", "জানাস", "janash", "জানিয়ে",
                "janiye", "aishis", "ashish")).isNotEmpty())
            return null
        if ("consider" in tokset && "done" in tokset) return null
        if (listOf("dilam na", "দিলাম না").any { it in low })
            return "completed_action"  // negated promise
        if (listOf("upokar hoy", "উপকার হয়", "upokar hobe",
                "উপকার হবে").any { it in low })
            return null  // benefit-conditional request
        if (listOf("lege gechi", "লেগে গেছি", "kotha dilam", "কথা দিলাম", "hota dilam", "হতা দিলাম").any { it in low })
            return null  // "ami lege gechi" = I'm on it (assurance)
        if (NOT_YET.any { it in low } &&
            ("ni" in tokset || "নি" in tokset ||
             listOf("hoyni", "হয়নি", "not done yet", "haven't",
                    "hasn't", "have not", "has not").any { it in low }))
            return "not_yet_done"
        if (tokset.intersect(COMPLETED_TOKENS).isNotEmpty() ||
            toks.any { t -> t.length >= 5 &&
                COMPLETED_SUFFIX.any { t.endsWith(it) } } ||
            COMPLETED_PHRASES.any { it in low } ||
            toks.firstOrNull() == "done")
            return "completed_action"
        return null
    }
    // Vague/opinion questions (heads.py _vague_query): no
    // answerable fact named; concrete interrogative exempts.
    private val CONCRETE_Q = setOf(
        "koto", "koytay", "kobe", "kothay", "konta", "keno", "kivabe",
        "kokhon", "how", "when", "where", "kotokhon", "kotokkhon",
        "কত", "কয়টায়", "কবে", "কোথায়", "কোনটা", "কেন", "কীভাবে", "কখন",
        "কতক্ষণ")
    private val VAGUE_Q_PHRASES = listOf(
        "mone hoy", "মনে হয়", "bujlam na", "bujhlam na", "বুঝলাম না",
        "bolte chaisila", "bolte chaichile", "bolte chaisile",
        "বলতে চাইছিলা", "বলতে চাইছিলে", "dekha jak", "দেখা যাক")

    // OOD-hard guards (Python _ood_vague): greeting-only, bare
    // cancel, dismissal, philosophical, naki-uncertainty ask.
    private fun oodVague(low: String, tokset: Set<String>): Boolean {
        val toks = AgenticRegex.tokens(low)
        if ("long time no see" in low) return true
        if (toks.isNotEmpty() &&
            toks[0] in listOf("hi", "hello", "hey", "হ্যালো") &&
            toks.size <= 6 && tokset.intersect(setOf(
                "dao", "dio", "koro", "pathao", "ano", "দাও", "দিও",
                "করো", "পাঠাও", "আনো", "send", "call", "order"))
                .isEmpty()) return true
        if (tokset.intersect(setOf("cancel", "batil", "বাতিল"))
                .isNotEmpty()) {
            val obj = toks.filter { it !in listOf(
                "cancel", "batil", "বাতিল", "kore", "dao", "kor", "do",
                "করে", "দাও", "করেন", "koren", "please", "plz", "na",
                "না", "thak", "থাক", "whatever", "was", "ja", "যা") }
            if (obj.isEmpty() || obj.all { it in VAGUE }) return true
        }
        if (tokset.intersect(setOf("thakuk", "থাকুক")).isNotEmpty() &&
            (listOf("lagbe na", "লাগবে না").any { it in low } ||
             toks.size <= 5)) return true
        if (listOf("lagbe na", "লাগবে না").any { it in low } &&
            tokset.intersect(setOf("oishob", "ওইসব", "egula",
                "এগুলা", "oigula", "ওইগুলা")).isNotEmpty()) return true
        if (tokset.intersect(setOf("hoto", "হতো")).isNotEmpty() &&
            tokset.intersect(setOf("jodi", "যদি", "if"))
                .isNotEmpty()) return true
        if (listOf("ke jane", "কে জানে", "vaggo", "ভাগ্য", "udas",
                "উদাস", "thik hoye jabe naki", "ঠিক হয়ে যাবে নাকি")
                .any { it in low }) return true
        if (tokset.intersect(setOf("jeno", "যেন")).isNotEmpty() &&
            tokset.intersect(setOf("dekhechi", "দেখেছি", "chilo",
                "ছিল", "mone", "মনে")).isNotEmpty()) return true
        if (tokset.intersect(setOf("naki", "নাকি")).isNotEmpty() &&
            toks.size <= 5 && tokset.intersect(setOf(
                "upore", "niche", "samne", "pechone", "bam", "dan",
                "উপরে", "নিচে", "সামনে", "পেছনে", "বাম", "ডান"))
                .isNotEmpty()) return true
        if (tokset.intersect(setOf("naki", "নাকি")).isNotEmpty() &&
            listOf("bujhtesi na", "bujhina", "bujha jay na",
                "bojha jay na", "mone nai", "jekono", "jetai hok",
                "jekhanei hok", "duitai", "kothay jeno", "jani na",
                "sure na", "বুঝতেছি না", "বোঝা যায় না", "মনে নাই",
                "যেকোনো", "যেটাই হোক", "যেখানেই হোক", "দুটাই",
                "জানি না").any { it in low } &&
            tokset.intersect(setOf("koto", "kobe", "কত", "কবে"))
                .isEmpty()) return true
        if (toks.isNotEmpty() &&
            toks.last() in listOf("naki", "নাকি") &&
            tokset.intersect(setOf("eta", "eita", "ota", "oita",
                "sheta", "seta", "এটা", "ওটা", "ওইটা", "সেটা"))
                .isNotEmpty() &&
            toks.any { it.endsWith("so") || it.endsWith("cho") ||
                it.endsWith("ছো") }) return true
        // Round5 OOD classes (2026-12-18), Python _ood_vague.
        if (listOf("shuvo sokal", "শুভ সকাল", "good morning",
                "assalamu alaikum", "আসসালামু আলাইকুম")
                .any { low.startsWith(it) } && toks.size <= 7 &&
            tokset.intersect(setOf("dao", "dio", "koro", "pathao",
                "ano", "দাও", "দিও", "করো", "পাঠাও", "আনো", "send",
                "call", "order", "delivery", "ডেলিভারি", "parben",
                "পারবেন", "lagbe", "লাগবে", "hobe", "হবে")).isEmpty())
            return true
        if (tokset.intersect(setOf("naki", "নাকি")).isNotEmpty() &&
            tokset.intersect(setOf("bollo", "bolse", "shunlam",
                "shunechi", "বলল", "শুনলাম", "শুনেছি")).isNotEmpty() &&
            "?" !in low) return true
        if (((tokset.intersect(setOf("keno", "কেন", "why"))
                .isNotEmpty() && tokset.intersect(setOf("emon",
                "এমন", "always", "sobai", "সবাই")).isNotEmpty()) ||
            listOf("how come", "why does this", "keno emon",
                "কেন এমন", "emon hoy keno", "এমন হয় কেন",
                "sob kichu emon", "সবকিছু এমন").any { it in low }) &&
            tokset.intersect(setOf("koto", "kobe", "kothay", "কত",
                "কবে", "কোথায়", "dam", "দাম")).isEmpty()) return true
        if (listOf("who knows", "কে জানে", "ke jane",
                "what will happen", "ki hobe pore", "কি হবে পরে",
                "not sure when", "sometime", "kokhono sujog hole",
                "কখনো সুযোগ হলে", "sujog hole").any { it in low })
            return true
        if ("jani" in tokset && "ki" in tokset && toks.size <= 6)
            return true
        if (tokset.intersect(setOf("might", "maybe", "hoyto",
                "হয়তো")).isNotEmpty() && tokset.intersect(setOf(
                "dao", "dio", "koro", "pathao", "দাও", "করো", "send",
                "call", "jabo", "dibo", "korbo", "asbo", "যাবো",
                "দিবো", "করবো")).isEmpty() && "?" !in low) return true
        if (listOf("never mind", "forget what i said", "forget it",
                "pore kotha hobe", "পরে কথা হবে", "is that really",
                "asolei ki tai", "আসলেই কি তাই", "cha khaba naki",
                "চা খাবা নাকি").any { it in low }) return true
        if (listOf("bole disi", "বলে দিছি", "bole diyechi")
                .any { it in low } && tokset.intersect(setOf("dibo",
                "debo", "korbo", "pathabo", "asbo", "will", "দিব",
                "দেব", "করব", "পাঠাব", "আসব")).isEmpty()) return true
        // Round6 OOD classes.
        if (tokset.intersect(setOf("keno", "কেন", "why")).isNotEmpty() &&
            tokset.intersect(setOf("manush", "মানুষ", "people", "sobai",
                "সবাই", "everyone")).isNotEmpty()) return true
        if (listOf("tai na", "তাই না", "isnt it", "isn't it")
                .any { it in low } && tokset.intersect(setOf("dao",
                "dio", "koro", "pathao", "দাও", "দিও", "করো", "send",
                "call", "order", "lagbe", "লাগবে")).isEmpty())
            return true
        if (tokset.intersect(setOf("shundor", "sundor", "সুন্দর",
                "beautiful", "lovely")).isNotEmpty() &&
            tokset.intersect(setOf("akash", "আকাশ", "sky", "din",
                "দিন", "weather", "abhaoa", "আবহাওয়া", "nil", "নীল",
                "brishti", "বৃষ্টি")).isNotEmpty() &&
            tokset.intersect(setOf("dao", "koro", "দাও", "করো"))
                .isEmpty()) return true
        if ((tokset.intersect(setOf("somoy", "shomoy", "সময়", "time"))
                .isNotEmpty() && tokset.intersect(setOf("chole", "চলে",
                "flies", "jay", "যায়")).isNotEmpty()) ||
            (listOf("valo achi", "ভালো আছি", "bhalo achi",
                "alhamdulillah", "আলহামদুলিল্লাহ").any { it in low } &&
             toks.size <= 7)) return true
        if (listOf("dekha hobe", "দেখা হবে", "we will see",
                "we'll see", "hard to say", "bola mushkil",
                "বলা মুশকিল").any { it in low } &&
            tokset.intersect(setOf("pore", "পর", "পরে", "kokhono",
                "কখনো", "inshaallah", "ইনশাআল্লাহ", "what",
                "happens", "say")).isNotEmpty()) return true
        if (listOf("i think", "amar mone hoy", "আমার মনে হয়")
                .any { it in low } && tokset.intersect(setOf("dao",
                "dio", "koro", "pathao", "send", "call", "dibo",
                "korbo", "jabo", "দাও", "করো")).isEmpty()) return true
        // Round7 OOD: abstract/nature rhetorical, small-talk.
        val abstract = tokset.intersect(setOf("jibon", "জীবন",
            "life", "bhalobasha", "valobasha", "ভালোবাসা", "love",
            "smriti", "স্মৃতি", "memory", "memories", "shopno",
            "স্বপ্ন", "dream", "dreaming", "dreams", "sukh", "সুখ",
            "happiness", "shanti", "শান্তি", "sorrow", "luck",
            "coincidence", "coincidences", "hasi", "হাসি",
            "laughter", "yawning", "nijeke", "নিজেকে", "yourself",
            "ghum", "ঘুম", "bored", "race", "pause", "dourano",
            "thamao", "opekkha", "অপেক্ষা", "mistakes", "bhul",
            "ভুল", "learn", "shekhe", "শেখে")).isNotEmpty()
        val nature = tokset.intersect(setOf("akash", "আকাশ",
            "sky", "chand", "চাঁদ", "moon", "pakhi", "পাখি",
            "পাখিগুলো", "birds", "bird", "batas", "বাতাসে",
            "breeze", "winter", "শীতের", "চায়ের", "ধোঁয়া",
            "smoke", "dawn")).isNotEmpty()
        val rhet = "?" in low || tokset.intersect(setOf("keno",
            "কেন", "why", "ki", "কি", "naki", "নাকি", "kivabe",
            "কীভাবে", "how", "na", "না")).isNotEmpty() ||
            listOf("bolo to", "বলুন তো", "tell me,", "right?",
                "bujhla", "bujhle").any { it in low }
        val concrete = tokset.intersect(setOf("koto", "কত",
            "kobe", "কবে", "kothay", "কোথায়", "dam", "দাম",
            "koytay", "কয়টায়", "available", "price", "taka",
            "টাকা", "ticket", "টিকিট", "train", "ট্রেন", "bus",
            "বাস")).isNotEmpty()
        val act = tokset.intersect(setOf("dao", "dio", "koro",
            "pathao", "ano", "দাও", "দিও", "করো", "পাঠাও", "আনো",
            "send", "call", "order", "deliver", "lagbe", "লাগবে",
            "diben", "দেবেন", "din", "দিন", "will", "bring",
            "check", "fix", "korbo", "dibo", "jabo", "করব",
            "দিব", "যাব", "promise", "pakka")).isNotEmpty()
        if (((abstract && rhet) || (nature &&
                (tokset.intersect(setOf("keno", "কেন", "why"))
                    .isNotEmpty() || listOf("bolo to", "বলুন তো",
                    "right?", "bujhla", "bujhle").any {
                    it in low }))) && !concrete && !act) return true
        if (listOf("how is your morning", "how is your day",
                "khobore dekhlam", "খবরে দেখলাম", "news e dekhlam",
                "best sound", "do not start without",
                "does not start without", "how strange", "কত অদ্ভুত",
                "koto odbhut").any { it in low } && !act)
            return true
        return false
    }

    private fun vagueQuery(low: String, tokset: Set<String>,
                           label: String? = null): Boolean {
        if (oodVague(low, tokset)) return true
        if (label != null && label != "query") return false
        if (("bollo na" in low || "বলল না" in low) &&
            tokset.intersect(setOf("kobe", "kokhon", "কবে", "কখন"))
                .isNotEmpty()) return true
        val greetLen = AgenticRegex.tokens(low).size
        if ((greetLen <= 6 && listOf("kemon acho", "kemon achen",
                "কেমন আছো", "কেমন আছেন").any { it in low }) ||
            listOf("ki khobor", "ki obostha",
                "assalamu alaikum", "shuvo sokal", "শুভ সকাল",
                "good morning", "valo acho", "ভালো আছো",
                "ভালো আছেন", "ki koro", "khela dekho", "ki jeno",
                "not sure what", "something about it",
                "accha, tarpor", "accha tarpor",
                "oi jinish ta", "oi bepar", "oi lok",
                "shei bepar", "ওই জিনিস", "সেই ব্যাপার", "what if")
                .any { it in low } && !(listOf("kemon acho",
                "kemon achen", "কেমন আছো", "কেমন আছেন")
                .any { it in low } &&
                tokset.intersect(setOf("hello", "hi", "হ্যালো"))
                    .isNotEmpty())) return true
        if (tokset.intersect(setOf("hoto", "হতো")).isNotEmpty())
            return true
        val vtoks = AgenticRegex.tokens(low)
        if ("?" in low && vtoks.size <= 7 &&
            tokset.intersect(setOf("eta", "eita", "ota", "oita",
                "sheta", "seta", "egula", "egulo", "jeta", "এটা",
                "ওটা", "ওইটা", "সেটা", "এগুলা", "যেটা")).isNotEmpty() &&
            tokset.intersect(CONCRETE_Q).isEmpty() &&
            listOf("pathano jabe", "dewa jabe", "পাঠানো যাবে",
                "দেওয়া যাবে").none { it in low } &&
            tokset.intersect(setOf("dam", "দাম", "price", "taka",
                "টাকা")).isEmpty()) return true
        if (tokset.intersect(CONCRETE_Q).isNotEmpty()) return false
        if (VAGUE_Q_PHRASES.any { it in low }) return true
        return tokset.intersect(setOf("eta", "eita", "এটা", "এইটা"))
            .isNotEmpty() && "korbo" in tokset && "naki" in tokset
    }
    private val QUERY_INITIAL = setOf(
        "koto", "kobe", "kothay", "keno", "kivabe", "konta", "kokhon",
        "kemon", "ki", "naki", "how", "when", "where", "why", "what",
        "which", "who", "কত", "কবে", "কোথায়", "কেন", "কীভাবে", "কোনটা",
        "কখন", "কেমন", "কি", "কী", "নাকি")

    private fun isSelfFuture(tok: String): Boolean {
        // Impersonal necessity (lagbo/hoibo/jaibo) names no speaker.
        if (tok in listOf("lagbo", "hoibo", "jaibo",
                "লাগবো", "হইবো", "যাইবো", "খুব")) return false
        if (tok in AgenticLexicon.SELF_FUTURE) return true
        if (tok.endsWith("bo") && tok.length >= 4 &&
            tok.all { it.code < 128 }) return true
        if (tok.all { it.code < 128 } && tok.length >= 4 &&
            listOf("jamu", "dimu", "kormu", "anmu", "thakmu",
                   "dekhamu", "koirum", "guchamu")
                .any { tok.endsWith(it) }) return true
        // Generic dialect -mu (khulmu/shunmu), 1st-person future.
        if (tok.all { it.code < 128 } && tok.length >= 5 &&
            tok.endsWith("mu")) return true
        // Chattogram 1st-person future -yum (diyum).
        if (tok.all { it.code < 128 } && tok.length >= 5 &&
            tok.endsWith("yum")) return true
        return (tok.endsWith("ব") && tok.length >= 3) ||
            (tok.endsWith("বো") && tok.length >= 3) ||
            ((tok.endsWith("মু") || tok.endsWith("মুই") ||
              tok.endsWith("য়ুম")) && tok.length >= 3)
    }

    private fun ruleScores(low: String):
            Pair<LinkedHashMap<String, Int>, LinkedHashMap<String, MutableList<String>>> {
        val scores = LinkedHashMap<String, Int>()
        val evidence = LinkedHashMap<String, MutableList<String>>()
        fun add(label: String, w: Int, ev: String) {
            scores[label] = (scores[label] ?: 0) + w
            evidence.getOrPut(label) { ArrayList() }.add(ev)
        }
        for ((label, pats) in PATTERNS) {
            for ((pat, phrase, weight) in pats) {
                if (phrase in low && pat.matcher(low).find())
                    add(label, weight, phrase)
            }
        }
        val toks = AgenticRegex.tokens(low)
        if ("?" in low) add("query", 3, "?")
        if (toks.any { isSelfFuture(it) }) {
            add("commitment", 2, "<self-future-verb>")
            val interrogative = "?" in low ||
                toks.any { it in QUERY_INITIAL }
            if (!interrogative &&
                toks.any { it in AgenticLexicon.SELF_SUBJECTS })
                add("commitment", 1, "<self-subject+future>")
            // Dialect -mu carries cue weight like korbo.
            if (!interrogative && toks.any {
                    it.all { c -> c.code < 128 } &&
                    it.length >= 5 && it.endsWith("mu") })
                add("commitment", 2, "<dialect-mu>")
        }
        // Errand-fetch forms are tasks below (Python errand);
        // the bring+source order boost does not fire for them.
        val errand = listOf(
            "niye asho", "niye aso", "niye asis", "niye esho",
            "niye ashish", "niye aishis", "niye aisho", "tule ano",
            "tule asho", "নিয়ে আসো",
            "নিয়ে আসিস", "নিয়ে এসো", "নিয়ে আয়", "তুলে আনো",
            "তুলে আসো")
            .any { it in low }
        if (!errand &&
            toks.any { it in listOf("ano", "আনো", "pathao", "পাঠাও") } &&
            toks.any { it in listOf("theke", "থেকে") })
            add("order", 1, "<bring+source>")
        // Reminder frame + non-do obligation: obligation is the
        // reminder's content (Python _reminder_frame gate).
        val reminderFrame = listOf(
            "mathay rekho", "মাথায় রেখো", "mone rekho", "মনে রেখো",
            "mone koriye", "মনে করিয়ে", "mone koray", "মনে করাই",
            "mone koraio", "mone korio", "mone koraiya",
            "mone koraiyo", "মনে করাইও", "মনে করিও", "মনে করাইয়া",
            "মনে করাইয়ো",
            "kheyal rekho", "খেয়াল রেখো").any { it in low }
        if (AgenticRegex.compile("""(?<!\w)\w+(te hobe|তে হবে)(?!\w)""")
                .matcher(low).find() && !(reminderFrame &&
                listOf("korte hobe", "করতে হবে").none { it in low }))
            add("task", 4, "<obligation>")
        // Regional obligation -te oibo/oibe (Python
        // <dialect-obligation-te>); bare self-future beside it
        // names the task actor unless a promise phrase is present.
        if ((scores["reminder"] ?: 0) < 4 &&
            (AgenticRegex.compile("""(?<!\w)\w+(te oibo|te oibe)(?!\w)""")
                .matcher(low).find() ||
            AgenticRegex.compile(
                """(?<![\w\u0980-\u09ff])[^\s]+তে (অইবো|অইবে)(?!\w)""")
                .matcher(low).find())) {
            add("task", 4, "<dialect-obligation-te>")
            val cev = evidence["commitment"] ?: emptyList()
            if ("<self-future-verb>" in cev &&
                listOf("kotha dilam", "কথা দিলাম", "hota dilam",
                       "হতা দিলাম", "promise").none { it in cev })
                add("commitment", -4, "<future-is-obligation-actor>")
        }
        // Recipient + serve imperative (Python <recipient+deo>).
        if (toks.any { it in listOf("amare", "আমারে") } &&
            toks.any { it in listOf("deo", "দেও") })
            add("order", 3, "<recipient+deo>")
        if (toks.isNotEmpty() && toks[0] in QUERY_INITIAL) {
            add("query", 3, "<initial-question>")
            // "kobe kisti dite hobe?" asks when (Python
            // <when-obligation>).
            if ("?" in low && AgenticRegex.compile(
                    """(?<!\w)\w+(te hobe|তে হবে)(?!\w)""")
                    .matcher(low).find())
                add("query", 2, "<when-obligation>")
        } else if (toks.any { isSelfFuture(it) } &&
            toks.any { it in QUERY_INITIAL -
                setOf("ki", "কি", "কী", "naki", "নাকি") }) {
            add("query", 2, "<interrogative>")
        }
        if (toks.any { it in listOf("ki", "কি", "naki", "নাকি") } &&
            !(toks.isNotEmpty() && toks[0] in QUERY_INITIAL))
            add("query", 2, "<question-particle>")
        if (toks.isNotEmpty() && toks.last() in listOf("naki", "নাকি"))
            add("query", 2, "<final-naki>")
        // Polite prefix is the same construction; delivery verbs
        // stay orders ("please send two shirts ...").
        val enImp = toks.isNotEmpty() &&
            (toks[0] in AgenticLexicon.EN_IMPERATIVE ||
             (toks[0] in listOf("please", "plz") && toks.size > 1 &&
              toks[1] in AgenticLexicon.EN_IMPERATIVE &&
              toks[1] !in listOf("send", "bring", "buy", "submit")))
        if (enImp && !QTY.matcher(low).find() && "order" !in low)
            add("task", 3, "<en-imperative>")
        // Imperative chain kore/likhe/sajiye ... rakho/rakhis/
        // rekhe dio (Python <kore-rakho-chain>): qty goods and
        // self-future keep their labels.
        if (!QTY.matcher(low).find() &&
            toks.none { isSelfFuture(it) } &&
            toks.any { it in listOf("kore", "করে", "likhe", "লিখে",
                "sajiye", "সাজিয়ে", "guchiye", "গুছিয়ে",
                "rekhe", "রেখে") } &&
            (toks.any { it in listOf("rakho", "rakhis", "rakhen",
                "রাখো", "রাখিস", "রাখেন") } ||
             listOf("rekhe dio", "রেখে দিও").any { it in low }))
            add("task", 5, "<kore-rakho-chain>")
        if ((scores["query"] ?: 0) >= 3 &&
            "lagbe" in (evidence["order"] ?: emptyList()) &&
            toks.any { it in listOf("taka", "din", "somoy", "ghonta",
                                    "kotokhon", "kotokkhon",
                                    "টাকা", "দিন", "কতক্ষণ") }) {
            scores["order"] = (scores["order"] ?: 0) - 2
            evidence.getOrPut("order") { ArrayList() }
                .add("<lagbe-is-price/duration>")
        }
        if (toks.any { it in AgenticLexicon.OTHER_IMPERATIVE } &&
            QTY.matcher(low).find() &&
            (scores["reminder"] ?: 0) < 4 &&
            listOf("বানাইয়া", "বানাও", "লিখে দাও", "banaiya", "banao",
                   "likhe dao", "summary", "kore dao", "করে দাও")
                .none { it in low })
            add("order", 3, "<imperative+quantity>")
        if (QTY.matcher(low).find() &&
            listOf("lagbe", "লাগবে").any { it in low })
            add("order", 2, "<quantity+lagbe>")
        // Polite passive delivery request, quantity-gated (Python
        // <qty+passive-delivery>): non-qty/money-only stays query.
        if (QTY.matcher(low).find() && listOf(
                "pathano jabe", "dewa jabe", "পাঠানো যাবে", "দেওয়া যাবে")
                .any { it in low })
            add("order", 9, "<qty+passive-delivery>")
        if (QTY.matcher(low).find() &&
            listOf("lagbo", "লাগবো").any { it in low })
            add("order", 2, "<quantity+lagbo>")
        if (!QTY.matcher(low).find() &&
            listOf("লাগবো", "হইবো", "lagbo", "hoibo").any { it in low }) {
            add("task", 3, "<dialect-obligation>")
            // lagbo is the obligation, not a goods request.
            for (cue in listOf("lagbo", "লাগবো")) {
                if (cue in (evidence["order"] ?: emptyList())) {
                    scores["order"] = (scores["order"] ?: 0) - 2
                    evidence.getOrPut("order") { ArrayList() }
                        .add("<lagbo-is-obligation>")
                }
            }
        }
        if (REMINDER_CANCEL.matcher(low).find()) {
            scores["reminder"] = -5
            evidence.getOrPut("reminder") { ArrayList() }
                .add("<reminder-cancelled>")
        }
        // Explicit reminder frame: following obligation is its
        // content, not a competing task (Python <reminder-frame>).
        if (listOf("korte hobe", "করতে হবে").none { it in low } &&
            (scores["reminder"] ?: 0) >= 0 && reminderFrame)
            add("reminder", 2, "<reminder-frame>")
        // "consider <action> done" assurance (Python
        // <consider-action-done>); bare "consider" is not.
        if ("consider it done" !in (evidence["commitment"]
                ?: emptyList()) &&
            AgenticRegex.compile(
                """(?<!\w)consider\b[^.!?]*(?<!be )(?<!been )(?<!is )(?<!was )\bdone(?!\w)""")
                .matcher(low).find())
            add("commitment", 5, "<consider-action-done>")
        // "dhore nao x = 5" hypothetical cancels the assurance cue.
        if (AgenticRegex.compile("""(?<!\w)[a-z]\s*=|=\s*\d""")
                .matcher(low).find()) {
            for (cue in listOf("dhore nao", "ধরে নাও")) {
                if (cue in (evidence["commitment"] ?: emptyList())) {
                    scores["commitment"] =
                        (scores["commitment"] ?: 0) - 3
                    evidence.getOrPut("commitment") { ArrayList() }
                        .add("<dhore-nao-hypothetical>")
                }
            }
        }
        // "boi kina baki ache" is buying, not whether-particle.
        if (AgenticRegex.compile(
                """(?<!\w)(?:kina|কিনা)\s+(?:baki|বাকি|holo|হলো)(?!\w)""")
                .matcher(low).find()) {
            for (cue in listOf("kina", "কিনা")) {
                if (cue in (evidence["query"] ?: emptyList())) {
                    scores["query"] = (scores["query"] ?: 0) - 2
                    evidence.getOrPut("query") { ArrayList() }
                        .add("<kina-is-buying>")
                }
            }
            if ("কি" in (evidence["query"] ?: emptyList()) &&
                "কি" !in low.split(Regex("\\s+"))) {
                scores["query"] = (scores["query"] ?: 0) - 2
                evidence.getOrPut("query") { ArrayList() }
                    .add("<ki-inside-kina>")
            }
        }
        // Cancel imperative keeps domain label (Python
        // <cancel-domain>), resolves cue-less domain nouns too.
        if (CANCEL.any { it in low } && (toks.any {
                it in listOf("koro", "dao", "করো", "করেন", "দাও") } ||
                (toks.isNotEmpty() && toks[0] == "cancel"))) {
            val domain = when {
                listOf("reminder", "রিমাইন্ডার", "alarm", "অ্যালার্ম")
                    .any { it in low } -> "reminder"
                listOf("order", "অর্ডার", "delivery")
                    .any { it in low } -> "order"
                else -> "task"
            }
            add(domain, 5, "<cancel-domain>")
        }
        // Conditional/negated main clause (Python
        // <flagged-self-future>): bare standard self-future under
        // a conditional/adjacent negation commits, flagged for
        // confirmation. Dialect -mu and impersonal jaibo excluded.
        val tokset = toks.toSet()
        val conditional = tokset.intersect(
            AgenticLexicon.CONDITIONALS.toSet()).isNotEmpty() ||
            tokset.intersect(COND_SUFFIX).isNotEmpty() ||
            tokset.intersect(setOf("tahole", "তাহলে", "paile", "পাইলে", "pele", "পেলে"))
                .isNotEmpty()
        val interrogative = "?" in low ||
            tokset.intersect(QUERY_INITIAL).isNotEmpty()
        val stdFuture = toks.indices.filter { i ->
            val t = toks[i]
            isSelfFuture(t) && t !in listOf("jaibo", "যাইবো") &&
                !t.endsWith("মু") && !t.endsWith("মুই") &&
                !(t.all { it.code < 128 } && listOf(
                    "jamu", "dimu", "kormu", "anmu", "thakmu",
                    "dekhamu", "koirum", "guchamu")
                    .any { t.endsWith(it) })
        }
        val negAfterFuture = stdFuture.any { i ->
            i + 1 < toks.size && toks[i + 1] in listOf("na", "না") }
        if (!interrogative && (scores["commitment"] ?: 0) == 2 &&
            stdFuture.isNotEmpty() && (conditional || negAfterFuture))
            add("commitment", 1, "<flagged-self-future>")
        // English self-future (Python <en-self-future>).
        if (!interrogative && (scores["commitment"] ?: 0) == 0 &&
            AgenticRegex.compile(
                """(?<!\w)i\s+(?:will|'ll|won't|wont)\s+\w""")
                .matcher(low).find())
            add("commitment", 3, "<en-self-future>")
        // Conditional imperative request (Python
        // <conditional-imperative>/<conditional-request>); reminder
        // frames keep their label, creation imperatives are tasks.
        if (conditional && !interrogative &&
            (scores["reminder"] ?: 0) == 0) {
            if (toks.any { it in AgenticLexicon.OTHER_IMPERATIVE }) {
                // Creation AND maintenance imperatives are tasks:
                // "laptop ta update diye dio" is device work, not
                // goods delivered (order).
                if (listOf("kori dio", "kore dio", "puron kore",
                        "puron kori", "likhe dao", "likhe dio",
                        "banaiya", "banao",
                        "লিখে দাও", "বানাইয়া", "summary",
                        "update diye", "update kore", "thik kore",
                        "check kore", "install kore", "clean kore",
                        "repair kore", "fix kore", "setup kore",
                        "tule dio", "tule dao", "namiye", "uthiye",
                        "তুলে দিও", "তুলে দাও", "নামিয়ে", "উঠিয়ে",
                        "আপডেট দিয়ে", "আপডেট করে", "ঠিক করে",
                        "চেক করে", "ইনস্টল করে", "ক্লিন করে")
                        .any { it in low })
                    add("task", 3, "<conditional-imperative>")
                else
                    add("order", 3, "<conditional-imperative>")
            } else {
                val m = AgenticRegex.compile(
                    """(?<!\w)you\s+(?:can|could)\s+(\w+)""")
                    .matcher(low)
                if (m.find() && m.group(1) in
                        AgenticLexicon.EN_IMPERATIVE) {
                    val label = if (m.group(1) in listOf(
                            "send", "bring", "buy", "submit"))
                        "order" else "task"
                    add(label, 3, "<conditional-request>")
                }
            }
        }
        // Task/order boundary (Python <errand-fetch>/<fetch-goods>/
        // <tradesperson-call>/<utility-booking>/<infinitive-dao>/
        // <self-order>): errand fetch, tradesperson call, utility
        // refill booking and infinitive+dao are tasks; measured-
        // goods fetch and self-placed orders stay order.
        val goodsQty = AgenticRegex.compile(
            """(?<!\w)(\d+(?:[.,]\d+)?|এক|দুই|তিন|চার|পাঁচ|আধা|ek|dui|tin)\s*(kg|g|gram|litre|liter|l|ml|dozen|কেজি|গ্রাম|লিটার|ডজন)(?!\w)""")
            .matcher(low).find()
        if (errand && !goodsQty)
            add("task", 5, "<errand-fetch>")
        else if (errand)
            add("order", 3, "<fetch-goods>")
        if ((tokset.intersect(setOf(
                "plumber", "electrician", "mistri", "mechanic",
                "প্লাম্বার", "ইলেকট্রিশিয়ান", "মিস্ত্রি", "মেকানিক"))
                .isNotEmpty() ||
             toks.any { it.startsWith("plumber") ||
                 it.startsWith("mistri") || it.startsWith("প্লাম্বার") ||
                 it.startsWith("মিস্ত্রি") }) &&
            tokset.intersect(setOf(
                "dako", "dakho", "dakte", "ডাকো", "ডাকতে", "ডাকেন"))
                .isNotEmpty())
            add("task", 5, "<tradesperson-call>")
        // Transport hire (Python <transport-hire>): hiring a
        // vehicle is an order; destination obligation otherwise
        // stacks task past the bare dako cue. Negated excluded.
        if (tokset.intersect(setOf(
                "rickshaw", "rikshaw", "cng", "uber", "pathao",
                "auto", "রিকশা", "সিএনজি", "উবার", "পাঠাও", "অটো"))
                .isNotEmpty() &&
            (tokset.intersect(setOf(
                "dako", "dakho", "dakte", "daken", "dakun",
                "ডাকো", "ডাকতে", "ডাকেন")).isNotEmpty() ||
             listOf("deke den", "deke dao", "ডেকে দেন", "ডেকে দাও")
                .any { it in low }) &&
            !AgenticRegex.compile(
                """(dako|dakho|ডাকো)\s+(na|না)(?!\w)""")
                .matcher(low).find())
            add("order", 8, "<transport-hire>")
        if (listOf("cylinder book", "gas book", "cylinder refill",
                "সিলিন্ডার বুক", "গ্যাস বুক").any { it in low })
            add("task", 5, "<utility-booking>")
        if (AgenticRegex.compile(
                """(?<!\w)(?!pathate\s)\w+te\s+dao(?!\w)""")
                .matcher(low).find() ||
            AgenticRegex.compile(
                """(?<![\w\u0980-\u09FF])(?!পাঠাতে\s)[^\s]+তে\s+দাও(?!\w)""")
                .matcher(low).find())
            add("task", 4, "<infinitive-dao>")
        if (!interrogative &&
            tokset.intersect(setOf("order", "অর্ডার")).isNotEmpty() &&
            toks.any { isSelfFuture(it) })
            add("order", 3, "<self-order>")
        // Explicit order imperative (Python
        // <explicit-order-imperative>).
        if (!interrogative && listOf(
                "order kore rakho", "order kore dao",
                "অর্ডার করে রাখো", "অর্ডার করে দাও",
                "অর্ডারটা করে রাখো").any { it in low })
            add("order", 5, "<explicit-order-imperative>")
        // Notify-me reminder dominance (Python <notify-me>).
        val notify = toks.any { it.startsWith("janai") ||
                it.startsWith("জানাই") || it.startsWith("janiye") ||
                it.startsWith("জানিয়ে") || it.startsWith("janash") ||
                it.startsWith("জানাস") ||
                it in listOf("janaben", "জানাবেন", "janio", "জানিও") } ||
            listOf("khobor dis", "khobor dio", "khobor diyen",
                "খবর দিস", "খবর দিও", "খবর দিয়েন", "call dis",
                "call dio", "call diyen", "text dis", "text dio",
                "message dio", "message diyen", "মেসেজ দিও",
                "মেসেজ দিয়েন", "ping dio", "ping dis",
                "let me know", "uthai dio", "uthai dis", "উঠাই দিও",
                "dak diyen", "ডাক দিয়েন", "koiya dis", "কইয়া দিস",
                "mone korais", "mone koraben", "মনে করাবেন",
                "ping me", "koio", "কইও", "koiyen", "কইয়েন",
                "text diyen", "mone korai dis", "মনে করাই দিস",
                "janai dis", "জানাই দিস", "janiye dis",
                "janiye diyo", "janiye deben", "জানিয়ে দিস",
                "জানিয়ে দিয়ো", "জানিয়ে দেবেন", "message dis",
                "মেসেজ দিস", "text me", "message me", "deke dis",
                "deke dio", "ডেকে দিস", "ডেকে দিও", "mone koraiyo",
                "মনে করাইয়ো", "ফোন দিস", "ফোন দিও", "ফোন দিয়ো",
                "phone dis", "phone dio")
                .any { it in low }
        if (notify && (scores["reminder"] ?: 0) >= 3) {
            add("reminder", 4, "<notify-me>")
            for (sub in listOf("task", "commitment", "order")) {
                if (sub == "commitment" &&
                    tokset.intersect(setOf("ami", "আমি", "আঁই"))
                        .isNotEmpty() &&
                    toks.any { isSelfFuture(it) }) {
                    val ami = toks.indexOfFirst {
                        it in listOf("ami", "আমি", "আঁই") }
                    val ntf = toks.indexOfFirst { it in listOf(
                        "message", "phone", "text", "call", "janiye",
                        "জানিয়ে", "মেসেজ", "ফোন", "knock", "নক") }
                    if (ntf < 0 || ami < ntf) continue
                }
                if ((scores[sub] ?: 0) != 0)
                    add(sub, -4, "<notify-subordinate>")
            }
        }
        // General task imperative (Python <task-imperative>).
        val imp = listOf("dio", "dis", "den", "dao", "diyen",
            "rakho", "rakhen", "jeyo", "jeo", "ashish", "asis",
            "asho", "dekho", "rekho", "nish", "ay", "দিও", "দিস",
            "দেন", "দাও", "দিয়েন", "রাখো", "রাখেন", "যেও", "আসিস",
            "আসো", "দেখো", "দিয়ো", "আয়", "রেখো", "নিস", "de",
            "এসো", "এনো", "বলো", "ডাকো", "জানাও")
        if (!QTY.matcher(low).find() &&
            (scores["reminder"] ?: 0) < 4 &&
            toks.any { it in imp } &&
            toks.any { it in listOf("kore", "করে", "diye", "দিয়ে",
                "kiye", "niye", "নিয়ে", "rekhe", "রেখে", "guchiye",
                "গুছিয়ে", "lagiye", "লাগিয়ে", "dhukiye", "ঢুকিয়ে",
                "khule", "খুলে", "dhuye", "ধুয়ে", "diya", "দিয়া",
                "lekhi", "লেখি", "miliye", "মিলিয়ে", "tule", "তুলে",
                "chete", "ছেঁটে", "sajiye", "সাজিয়ে", "likhe",
                "লিখে", "dekhe", "দেখে", "selai", "সেলাই",
                "banaiya", "baniye", "বানাইয়া", "বানিয়ে", "bosaiya",
                "বসাইয়া", "namiye", "নামিয়ে", "uthiye", "উঠিয়ে") } &&
            listOf("pathiye dao", "pathiye dio", "pathiye den",
                "পাঠিয়ে দাও", "পাঠিয়ে দিও", "পাঠিয়ে দিন",
                "delivery", "ডেলিভারি", "recharge", "রিচার্জ")
                .none { it in low } &&
            !(toks.size <= 6 && tokset.intersect(setOf("ওইটা",
                "ওটা", "oita", "ota", "এটা", "eta")).isNotEmpty()))
            add("task", 4, "<task-imperative>")
        // Can/could-you request (Python <can-you-request>).
        val canYou = AgenticRegex.compile(
            """(?<!\w)(?:can|could)\s+you\s+(?:please\s+|plz\s+)?(\w+)""")
            .matcher(low)
        if (canYou.find() &&
            canYou.group(1) in AgenticLexicon.EN_IMPERATIVE) {
            val label = if (canYou.group(1) in listOf("send",
                    "bring", "buy", "submit", "hire", "book",
                    "get")) "order" else "task"
            add(label, 6, "<can-you-request>")
            if ((scores["query"] ?: 0) != 0) {
                scores["query"] = (scores["query"] ?: 0) - 3
                evidence.getOrPut("query") { mutableListOf() }
                    .add("<can-you-not-query>")
            }
        }
        // Polite other-future request (Python <polite-request>):
        // "<conj> kore/diye ... deben/parben?" is a task for the
        // other person; goods dispatch/delivery stays order.
        val polite = tokset.intersect(setOf(
            "deben", "diben", "korben", "parben", "parbe", "parba",
            "anba", "anbi", "korba", "দেবেন", "দিবেন", "করবেন",
            "পারবেন", "পারবে", "পারবা", "আনবা", "আনবি"))
        val conj = tokset.intersect(setOf(
            "kore", "diye", "sajiye", "guchiye", "likhe", "dekhe",
            "dite", "pathiye", "করে", "দিয়ে", "সাজিয়ে", "গুছিয়ে",
            "লিখে", "দেখে", "দিতে", "পাঠিয়ে", "দিয়া", "diya"))
        if (polite.isNotEmpty() && conj.isNotEmpty() &&
            tokset.intersect(setOf("ami", "আমি")).isEmpty() &&
            tokset.intersect(setOf("kothay", "kobe", "koto",
                "kokhon", "কোথায়", "কবে", "কত", "কখন")).isEmpty()) {
            val goods = tokset.intersect(setOf("stock", "size",
                "medium", "large", "স্টকে", "সাইজ", "সাইজে"))
                .isNotEmpty() || listOf("cash on delivery",
                "ক্যাশ অন ডেলিভারি", "delivery charge")
                .any { it in low }
            val label = if ((goods && tokset.intersect(
                    setOf("pathiye", "পাঠিয়ে")).isNotEmpty()) ||
                tokset.intersect(setOf("delivery", "ডেলিভারি"))
                    .isNotEmpty()) "order" else "task"
            add(label, 7, "<polite-request>")
            if ((scores["commitment"] ?: 0) != 0)
                add("commitment", -3, "<polite-not-self>")
            if ((scores["query"] ?: 0) != 0)
                add("query", -4, "<polite-not-query>")
        }
        // Distribution send (Python <distribute-send>).
        if (tokset.intersect(setOf("sobaike", "সবাইকে", "everyone",
                "sobaire")).isNotEmpty() &&
            listOf("pathiye", "পাঠিয়ে", "mail", "মেইল", "ইমেইলে",
                "janiye", "জানিয়ে", "janao", "জানাও")
                .any { it in low }) {
            add("task", 6, "<distribute-send>")
            if ((scores["order"] ?: 0) != 0)
                add("order", -3, "<distribute-not-order>")
            if ((scores["reminder"] ?: 0) != 0)
                add("reminder", -5, "<distribute-not-me>")
        }
        // Tradesperson dispatch (Python <tradesperson-dispatch>).
        if (tokset.intersect(setOf("plumber", "electrician",
                "mistri", "mechanic", "প্লাম্বার", "ইলেকট্রিশিয়ান",
                "মিস্ত্রি", "মেকানিক")).isNotEmpty() &&
            toks.any { it.startsWith("patha") ||
                it.startsWith("পাঠা") }) {
            add("order", 8, "<tradesperson-dispatch>")
            if ((scores["task"] ?: 0) != 0)
                add("task", -8, "<dispatch-not-task>")
        }
        // Delivery obligation (Python <delivery-obligation>).
        if (listOf("delivery dite hobe", "ডেলিভারি দিতে হবে")
                .any { it in low }) {
            add("order", 6, "<delivery-obligation>")
            if ((scores["task"] ?: 0) != 0)
                add("task", -4, "<delivery-not-task>")
        }
        // Serve frame (Python <serve-order>).
        val serve = tokset.intersect(setOf("din", "den", "dao",
            "দিন", "দেন", "দাও"))
        val food = tokset.intersect(setOf("cha", "coffee",
            "biriyani", "biryani", "singara", "samosa", "pani",
            "cake", "burger", "pizza", "চা", "কফি", "বিরিয়ানি",
            "সিঙ্গারা", "পানি", "কেক", "বোরহানি", "borhani"))
        val docTable = tokset.intersect(setOf("report", "file",
            "data", "রিপোর্ট", "ফাইল", "sajiye", "সাজিয়ে", "format"))
        val plant = tokset.intersect(setOf("gach", "gachh", "plant",
            "plants", "গাছ", "গাছে", "গাছগুলোতে", "balcony",
            "বারান্দা", "বারান্দার"))
        if (serve.isNotEmpty() && (food.isNotEmpty() ||
                tokset.intersect(setOf("table", "টেবিলে", "টেবিল"))
                    .isNotEmpty()) && docTable.isEmpty() &&
                plant.isEmpty())
            add("order", 6, "<serve-order>")
        // Ticket purchase (Python <ticket-order>).
        if (tokset.intersect(setOf("ticket", "টিকিট")).isNotEmpty() &&
            tokset.intersect(setOf("kete", "book", "kinte", "কেটে",
                "বুক")).isNotEmpty())
            add("order", 6, "<ticket-order>")
        // Purchase intent + COD (Python <purchase-cod>).
        if (tokset.intersect(setOf("nibo", "nebo", "নিব", "নেব",
                "নিবো")).isNotEmpty() &&
            listOf("cash on delivery", "ক্যাশ অন ডেলিভারি",
                "delivery charge", "ডেলিভারি চার্জ")
                .any { it in low }) {
            add("order", 8, "<purchase-cod>")
            if ((scores["reminder"] ?: 0) != 0)
                add("reminder", -4, "<purchase-notify-sub>")
        }
        // Size specification + give imperative (Python
        // <size-order>).
        if (serve.isNotEmpty() && tokset.intersect(setOf("size",
                "medium", "large", "সাইজ")).isNotEmpty())
            add("order", 5, "<size-order>")
        // English negated imperative (Python <en-neg-imperative>).
        val negImp = AgenticRegex.compile(
            """(?<!\w)(?:don't|dont|do not)\s+(\w+)""").matcher(low)
        if (negImp.find() && negImp.group(1) in
                AgenticLexicon.EN_IMPERATIVE &&
            negImp.group(1) !in listOf("send", "bring", "buy"))
            add("task", 5, "<en-neg-imperative>")
        // Clause-initial English imperative with "?" is a request
        // (Python <en-imperative-request>).
        if (toks.isNotEmpty() &&
            toks[0] in AgenticLexicon.EN_IMPERATIVE && "?" in low &&
            (scores["query"] ?: 0) != 0)
            add("query", -3, "<en-imperative-request>")
        // Task-imperative chain cancels generic give cue (Python
        // <task-imp-not-order>).
        if ("<task-imperative>" in (evidence["task"]
                ?: emptyList()) && (scores["order"] ?: 0) != 0 &&
            (evidence["order"] ?: emptyList()).toSet()
                .subtract(setOf("diyen", "দিয়েন", "den", "দেন",
                    "dao", "দাও")).isEmpty())
            add("order", -3, "<task-imp-not-order>")
        // Concrete interrogative + obligation question (Python
        // <obligation-is-question>).
        if ("?" in low && tokset.intersect(setOf("kothay", "kobe",
                "kokhon", "koto", "কোথায়", "কবে", "কখন", "কত"))
                .isNotEmpty() && (scores["task"] ?: 0) != 0 &&
            (scores["query"] ?: 0) != 0) {
            add("task", -4, "<obligation-is-question>")
            add("query", 2, "<concrete-question>")
        }
        // Conditional emphatic self (Python <conditional-self>).
        if (conditional &&
            tokset.intersect(setOf("ami", "আমি")).isNotEmpty() &&
            toks.any { isSelfFuture(it) } && !interrogative)
            add("commitment", 3, "<conditional-self>")
        // Delivery-charge + send (Python <purchase-cod>).
        if ("delivery charge" in low && tokset.intersect(
                setOf("pathaben", "পাঠাবেন")).isNotEmpty()) {
            add("order", 8, "<purchase-cod>")
            if ((scores["reminder"] ?: 0) != 0)
                add("reminder", -4, "<purchase-notify-sub>")
        }
        // Emphatic self / self-progressive (Python
        // <emphatic-self>/<self-progressive>).
        if (tokset.intersect(setOf("nijei", "নিজেই", "আমিই",
                "amii")).isNotEmpty() &&
            toks.any { isSelfFuture(it) })
            add("commitment", 3, "<emphatic-self>")
        if (tokset.intersect(setOf("ami", "আমি")).isNotEmpty() &&
            tokset.intersect(setOf("aschi", "ashchi", "ashtesi",
                "ashtechi", "আসছি", "যাচ্ছি", "jacchi"))
                .isNotEmpty())
            add("commitment", 5, "<self-progressive>")
        // General construction frames (Python 22:00 block): order =
        // buy/bring/hire/book/vara dispatch; task = do-it and
        // info-send; tradesperson call=task, dispatch=order.
        val imp2 = tokset.intersect(setOf(
            "dao", "dio", "dis", "diyo", "den", "diyen", "rakho",
            "rakhen", "ano", "esho", "eno", "asho", "de", "দাও",
            "দিও", "দিস", "দিয়ো", "দেন", "দিয়েন", "রাখো", "রাখেন",
            "আনো", "এসো", "এনো", "আসো"))
        if (tokset.intersect(setOf(
                "taxi", "ট্যাক্সি", "cng", "সিএনজি", "rickshaw",
                "রিকশা", "microbus", "মাইক্রোবাস", "bus", "বাস",
                "car", "গাড়ি", "hotel", "হোটেল", "room", "রুম",
                "seat", "সিট", "launch", "লঞ্চ", "train", "ট্রেন"))
                .isNotEmpty() &&
            (tokset.intersect(setOf("book", "বুক", "vara", "ভাড়া",
                "reserve", "রিজার্ভ")).isNotEmpty() ||
             listOf("thik kore rakho", "thik kore dao",
                 "ঠিক করে রাখো", "ঠিক করে দাও", "book kore",
                 "বুক করে", "vara kore", "ভাড়া করে")
                 .any { it in low })) {
            add("order", 8, "<hire-book>")
            if ((scores["task"] ?: 0) != 0)
                add("task", -4, "<hire-book-not-task>")
        }
        if (tokset.intersect(setOf("kine", "কিনে", "kinna", "কিন্না"))
                .isNotEmpty() && imp2.isNotEmpty() &&
            toks.none { isSelfFuture(it) }) {
            add("order", 8, "<buy-bring>")
            if ((scores["task"] ?: 0) != 0)
                add("task", -5, "<buy-bring-not-errand>")
        }
        if (listOf("amar jonno", "আমার জন্য").any { it in low } &&
            listOf("niye esho", "niye asho", "niye ano", "niye eno",
                "নিয়ে এসো", "নিয়ে আসো", "নিয়ে আনো", "নিয়ে এনো")
                .any { it in low }) {
            add("order", 8, "<for-me-bring>")
            if ((scores["task"] ?: 0) != 0)
                add("task", -5, "<for-me-not-errand>")
        }
        if ("hire" in tokset && (toks.isNotEmpty() &&
                toks[0] in listOf("hire", "please") ||
                listOf("can you hire", "could you hire",
                    "please hire").any { it in low })) {
            add("order", 8, "<en-hire>")
            if ((scores["task"] ?: 0) != 0)
                add("task", -4, "<hire-not-task>")
            if ((scores["query"] ?: 0) != 0)
                add("query", -4, "<hire-not-query>")
        }
        if (AgenticRegex.compile("""(?<!\w)get me\b[^.!?]*\bfrom\b""")
                .matcher(low).find()) {
            add("order", 8, "<get-me-from>")
            if ((scores["query"] ?: 0) != 0)
                add("query", -4, "<get-me-not-query>")
        }
        val info = tokset.intersect(setOf(
            "notes", "note", "report", "file", "link", "details",
            "photo", "picture", "copy", "screenshot", "document",
            "info", "information", "chobi", "ছবি", "নোট", "রিপোর্ট",
            "ফাইল"))
        if (info.isNotEmpty() &&
            (listOf("send me", "email kore", "ইমেইল করে", "mail kore")
                .any { it in low } ||
             (tokset.intersect(setOf("chobi", "ছবি", "photo",
                 "screenshot", "scan")).isNotEmpty() &&
              listOf("pathiye dio", "pathiye dao", "pathiye dis",
                  "পাঠিয়ে দিও", "পাঠিয়ে দাও", "পাঠিয়ে দিস")
                  .any { it in low }))) {
            add("task", 8, "<info-send>")
            if ((scores["order"] ?: 0) != 0)
                add("order", -4, "<info-not-goods>")
        }
        if (tokset.intersect(setOf("scan", "print", "edit",
                "transfer", "স্ক্যান", "প্রিন্ট", "এডিট"))
                .isNotEmpty() &&
            tokset.intersect(setOf("kore", "করে", "ready", "রেডি"))
                .isNotEmpty() && imp2.isNotEmpty()) {
            add("task", 8, "<doc-task>")
            if ((scores["order"] ?: 0) != 0)
                add("order", -4, "<doc-not-order>")
        }
        if (tokset.intersect(setOf("off", "start", "stop", "chalu",
                "চালু")).isNotEmpty() &&
            tokset.intersect(setOf("kore", "diye", "করে", "দিয়ে"))
                .isNotEmpty() && imp2.isNotEmpty())
            add("task", 7, "<device-switch>")
        if (tokset.intersect(setOf("phone", "ফোন")).isNotEmpty() &&
            tokset.intersect(setOf("kore", "করে")).isNotEmpty() &&
            tokset.intersect(setOf("bol", "bolo", "bolis", "janao",
                "বল", "বলো", "জানাও")).isNotEmpty() &&
            tokset.intersect(setOf("amake", "আমাকে")).isEmpty()) {
            add("task", 7, "<phone-tell-other>")
            if ((scores["commitment"] ?: 0) != 0)
                add("commitment", -3, "<tell-content-sub>")
            if ((scores["reminder"] ?: 0) != 0)
                add("reminder", -3, "<tell-other-not-me>")
        }
        val trade = tokset.intersect(setOf(
            "plumber", "electrician", "mistri", "mechanic",
            "technician", "প্লাম্বার", "ইলেকট্রিশিয়ান", "মিস্ত্রি",
            "মেকানিক", "টেকনিশিয়ান")).isNotEmpty() ||
            toks.any { it.startsWith("plumber") ||
                it.startsWith("mistri") ||
                it.startsWith("technician") ||
                it.startsWith("প্লাম্বার") || it.startsWith("মিস্ত্রি") }
        if (trade && tokset.intersect(setOf("deke", "ডেকে"))
                .isNotEmpty() &&
            tokset.intersect(setOf("dekhiye", "দেখিয়ে", "nio",
                "নিও", "dekhao", "দেখাও")).isNotEmpty())
            add("task", 6, "<tradesperson-call>")
        if (tokset.intersect(setOf("lok", "লোক")).isNotEmpty() &&
            tokset.intersect(setOf("dako", "ডাকো", "daken", "ডাকেন"))
                .isNotEmpty() &&
            listOf("thik korar", "ঠিক করার", "thik korte",
                "ঠিক করতে").any { it in low })
            add("task", 6, "<tradesperson-call>")
        if (trade && listOf("aste bolo", "aste bolen", "আসতে বলো",
                "আসতে বলেন", "basay aste", "বাসায় আসতে")
                .any { it in low }) {
            add("order", 8, "<tradesperson-dispatch>")
            if ((scores["task"] ?: 0) != 0)
                add("task", -8, "<dispatch-not-task>")
        }
        if (trade && listOf("thik koriye nao", "ঠিক করিয়ে নাও",
                "thik koriye nin", "ঠিক করিয়ে নিন")
                .any { it in low }) {
            add("order", 8, "<tradesperson-dispatch>")
            if ((scores["task"] ?: 0) != 0)
                add("task", -8, "<dispatch-not-task>")
        }
        if (AgenticRegex.compile("""(?<!\w)book\s+(a|an|the|me)\s+\w+""")
                .matcher(low).find()) {
            add("order", 8, "<book-a>")
            if ((scores["task"] ?: 0) != 0)
                add("task", -4, "<book-not-task>")
        }
        if (tokset.intersect(setOf("theke", "থেকে", "from"))
                .isNotEmpty() &&
            tokset.intersect(setOf("ene", "এনে")).isNotEmpty() &&
            imp2.isNotEmpty()) {
            add("order", 7, "<fetch-from-source>")
            if ((scores["task"] ?: 0) != 0)
                add("task", -4, "<fetch-not-errand>")
        }
        if (tokset.intersect(setOf("bolo", "বলো", "bolen", "বলেন"))
                .isNotEmpty() &&
            tokset.intersect(setOf("wait", "opekkha", "অপেক্ষা"))
                .isNotEmpty())
            add("task", 6, "<tell-wait>")
        if (tokset.intersect(setOf("parba", "parbe", "parben",
                "পারবা", "পারবে", "পারবেন")).isNotEmpty() &&
            tokset.intersect(setOf("ami", "আমি")).isEmpty() &&
            tokset.intersect(CONCRETE_Q).isEmpty() &&
            tokset.intersect(setOf("bolte", "বলতে")).isEmpty() &&
            toks.any { (it.endsWith("te") && it.length >= 4 &&
                    it.all { c -> c.code < 128 }) ||
                (it.endsWith("তে") && it.length >= 3) }) {
            val dispatch = tokset.intersect(setOf("pathaite",
                "pathate", "পাঠাতে", "পাঠাইতে")).isNotEmpty() &&
                (QTY.matcher(low).find() ||
                 tokset.intersect(setOf("lagbo", "lagbe", "লাগবে",
                     "লাগবো")).isNotEmpty() || trade)
            add(if (dispatch) "order" else "task", 7,
                "<polite-infinitive>")
            if ((scores["query"] ?: 0) != 0)
                add("query", -4, "<polite-not-query>")
            if ((scores["commitment"] ?: 0) != 0)
                add("commitment", -3, "<polite-not-self>")
        }
        if (listOf("planning to", "no matter what", "no matter how",
                "charbo na", "ছাড়ব না").any { it in low }) {
            add("commitment", 7, "<planning-commitment>")
            if ((scores["query"] ?: 0) != 0)
                add("query", -3, "<planning-not-query>")
        }
        if (tokset.intersect(setOf("ami", "আমি", "আঁই", "mui",
                "মুই")).isNotEmpty() &&
            toks.any { isSelfFuture(it) } && !interrogative &&
            !(notify && toks.subList(0, toks.indexOfFirst {
                it in listOf("ami", "আমি", "আঁই", "mui", "মুই") })
                .any { it in listOf("message", "phone", "text",
                    "call", "janiye", "জানিয়ে", "মেসেজ", "ফোন",
                    "knock", "নক") }) &&
            listOf("te oibe", "te oibo", "তে অইবে", "তে অইবো")
                .none { it in low })
            add("commitment", 3, "<explicit-self-future>")
        if (tokset.intersect(setOf("guchiye", "sajiye", "গুছিয়ে",
                "সাজিয়ে")).isNotEmpty() &&
            toks.any { isSelfFuture(it) })
            add("commitment", 3, "<preparatory-self>")
        // Task/order rebalance (2026-12-18, Round5 diagnosis).
        val enFirst = if (toks.isNotEmpty() &&
                toks[0] in listOf("please", "plz") && toks.size > 1)
            toks[1] else toks.firstOrNull() ?: ""
        if (enFirst in listOf("buy", "recharge") || (enFirst == "get" &&
                (tokset.intersect(setOf("tailor", "electrician",
                    "plumber", "mistri", "mechanic", "technician",
                    "doctor")).isNotEmpty() || "from" in tokset ||
                 "me" in tokset))) {
            add("order", 8, "<en-procurement>")
            if ((scores["task"] ?: 0) != 0)
                add("task", -minOf(5, scores["task"]!!),
                    "<procurement-not-task>")
        }
        val houseObj = tokset.intersect(setOf("gach", "gachh",
            "plant", "plants", "kapor", "clothes", "janala",
            "window", "windows", "fridge", "almari", "cupboard",
            "desk", "file", "files", "folder", "folders", "photo",
            "photos", "chobi", "bag", "report", "table", "notes",
            "note", "ghor", "room", "basar", "bashar", "hisab",
            "khata", "khoroch", "homework", "গাছ", "গাছের", "কাপড়",
            "জানালা", "ফ্রিজ", "আলমারি", "ফাইল", "ছবি", "ছবিগুলো",
            "খাতায়", "হিসাব", "বারান্দার", "পাতাগুলো", "খাবারগুলো",
            "কাপড়গুলো"))
        val taskVerb = tokset.intersect(setOf("porishkar", "muche",
            "kete", "sajiye", "guchiye", "rakho", "রাখো", "পরিষ্কার",
            "মুছে", "কেটে", "সাজিয়ে", "গুছিয়ে", "ফেলো", "felo",
            "ber", "hisab", "হিসাব", "sort", "fold", "pack",
            "organise", "organize", "summarise", "summarize",
            "format", "tidy", "arrange"))
        val impAny = tokset.intersect(setOf("koro", "koren", "dao",
            "dio", "rakho", "rakhen", "felo", "করো", "করেন", "দাও",
            "দিও", "রাখো", "রাখেন", "ফেলো")).isNotEmpty() ||
            enFirst in listOf("sort", "fold", "pack", "organise",
                "organize", "summarise", "summarize", "format",
                "tidy", "arrange", "clean")
        if (houseObj.isNotEmpty() && taskVerb.isNotEmpty() && impAny &&
                !QTY.matcher(low).find() &&
                toks.none { isSelfFuture(it) } &&
                tokset.intersect(setOf("kine", "কিনে", "kinna",
                    "কিন্না")).isEmpty()) {
            add("task", 8, "<household-task>")
            if ((scores["order"] ?: 0) != 0)
                add("order", -minOf(5, scores["order"]!!),
                    "<household-not-order>")
        }
        val service = tokset.intersect(setOf("tailor", "dorji",
            "দর্জি", "দর্জির", "laundry", "লন্ড্রি", "technician",
            "টেকনিশিয়ান", "electrician", "ইলেকট্রিশিয়ান", "plumber",
            "প্লাম্বার", "mistri", "মিস্ত্রি", "mechanic", "মেকানিক"))
            .isNotEmpty() || toks.any { t ->
                listOf("dorji", "দর্জি", "mistri", "মিস্ত্রি", "plumber",
                    "প্লাম্বার", "electrician", "ইলেকট্রিশিয়ান",
                    "technician", "টেকনিশিয়ান").any { t.startsWith(it) } }
        val dispatch2 = tokset.intersect(setOf("book", "বুক",
            "korao", "করাও", "bolo", "বলো")).isNotEmpty() ||
            listOf("korte dao", "করতে দাও", "selai korte",
                "সেলাই করতে", "eshe", "এসে", "bodle dao", "বদলে দাও",
                "thik korao", "ঠিক করাও", "sarate bolo", "সারাতে বলো",
                "servicing", "সার্ভিসিং", "সার্ভিসিংয়ের")
                .any { it in low }
        if (service && dispatch2 && tokset.intersect(setOf(
                "dekhiye", "দেখিয়ে", "dekhao", "দেখাও")).isEmpty()) {
            add("order", 8, "<service-order>")
            if ((scores["task"] ?: 0) != 0)
                add("task", -minOf(8, scores["task"]!!),
                    "<service-not-task>")
        }
        // Round6 diagnosis frames.
        val tellMe = (tokset.intersect(setOf("bolis", "bolo",
            "bolen", "বলিস", "বোলো", "বলো", "বলেন")).isNotEmpty() &&
            (tokset.intersect(setOf("amake", "আমাকে")).isNotEmpty() ||
             tokset.intersect(setOf("kal", "rate", "ratre", "age",
                "কাল", "রাতে", "আগে")).isNotEmpty())) ||
            "tell me" in low
        val later = tokset.intersect(setOf("kal", "kalke", "rate",
            "ratre", "age", "soptaho", "soptahe", "porshu",
            "tomorrow", "tonight", "next", "before", "morning",
            "evening", "কাল", "রাতে", "আগে", "সপ্তাহে", "পরশু",
            "সকালে", "সন্ধ্যায়")).isNotEmpty() || listOf(
            "ghumanor age", "ঘুমানোর আগে", "next week",
            "porer soptaho", "পরের সপ্তাহে").any { it in low }
        if (tellMe && later && listOf("tell me if",
                "tell me whether").none { it in low } &&
            tokset.intersect(setOf("koto", "কত",
                "dam", "দাম")).isEmpty()) {
            add("reminder", 9, "<tell-me-later>")
            if ((scores["task"] ?: 0) != 0)
                add("task", -minOf(7, scores["task"]!!),
                    "<reminder-content-sub>")
        }
        val chore = tokset.intersect(setOf("jharu", "ঝাড়ু", "muche",
            "muchhe", "মুছে", "mele", "মেলে", "bandho", "বাঁধো",
            "porda", "পর্দা", "curtains", "curtain", "wipe", "sweep",
            "tie", "draw", "mop", "dust")).isNotEmpty() || listOf(
            "pani dio", "pani dao", "পানি দিও", "পানি দাও",
            "water the", "dhuye felo", "ধুয়ে ফেলো", "tene dio",
            "টেনে দিও", "alada kore", "আলাদা করে").any { it in low }
        if (chore && (scores["reminder"] ?: 0) < 4 &&
                (tokset.intersect(setOf("bandho", "বাঁধো", "felo",
                    "dio", "dao", "dis", "diyo", "please", "ফেলো",
                    "দিও", "দাও", "দিস", "দিয়ো")).isNotEmpty() ||
                 enFirst in listOf("wipe", "sweep", "tie", "draw",
                    "water", "mop", "dust", "hang")) &&
                !QTY.matcher(low).find() &&
                toks.none { isSelfFuture(it) }) {
            add("task", 9, "<chore-task>")
            if ((scores["order"] ?: 0) != 0)
                add("order", -minOf(6, scores["order"]!!),
                    "<chore-not-order>")
            if ((scores["reminder"] ?: 0) != 0)
                add("reminder", -minOf(6, scores["reminder"]!!),
                    "<chore-not-reminder>")
        }
        val repair = tokset.intersect(setOf("meramot", "মেরামত",
            "sarai", "সারাই", "repair", "fix", "thik", "ঠিক",
            "selai", "সেলাই", "stitch", "stitched", "washing",
            "dhute", "ধুতে")).isNotEmpty()
        val place = tokset.intersect(setOf("garage", "গ্যারেজ",
            "laundry", "লন্ড্রি", "tailor", "dorji", "দর্জি",
            "workshop", "ওয়ার্কশপ")).isNotEmpty() || toks.any { t ->
            listOf("garage", "গ্যারেজ", "laundry", "লন্ড্রি")
                .any { t.startsWith(it) } }
        val phoneTell = tokset.intersect(setOf("phone", "ফোন"))
            .isNotEmpty() && tokset.intersect(setOf("kore", "করে"))
            .isNotEmpty() && tokset.intersect(setOf("bolo",
            "bolis", "বলো", "বলিস")).isNotEmpty()
        if (!phoneTell && ((service && repair &&
                tokset.intersect(setOf("dako", "dakho", "ডাকো",
                    "send", "call", "dik", "দিক", "dao", "দাও",
                    "dio", "দিও")).isNotEmpty()) ||
                (place && tokset.intersect(setOf("ber", "বের"))
                    .isEmpty() && tokset.intersect(setOf("drop",
                    "take", "diye", "দিয়ে", "dao", "দাও", "eso",
                    "esho", "এসো", "asho", "আসো", "get"))
                    .isNotEmpty()))) {
            add("order", 9, "<service-dispatch2>")
            if ((scores["task"] ?: 0) != 0)
                add("task", -minOf(9, scores["task"]!!),
                    "<dispatch2-not-task>")
        }
        val person = tokset.intersect(setOf("bhai", "bon", "chele",
            "meye", "baba", "ma", "ভাই", "বোন", "ছেলে", "মেয়ে",
            "বাবা", "মা", "school", "স্কুল")).isNotEmpty()
        if (tokset.intersect(setOf("dokan", "dokane", "shop",
                "bazar", "দোকান", "দোকানে", "বাজার")).isNotEmpty() &&
            tokset.intersect(setOf("theke", "থেকে", "from"))
                .isNotEmpty() && tokset.intersect(setOf("niye",
                "নিয়ে", "bring", "ano", "আনো")).isNotEmpty() &&
            !person) {
            add("order", 9, "<shop-fetch>")
            if ((scores["task"] ?: 0) != 0)
                add("task", -minOf(8, scores["task"]!!),
                    "<shop-fetch-not-errand>")
        }
        if ("book" in tokset && tokset.intersect(setOf("ticket",
                "tickets", "seat", "seats", "table", "room",
                "hotel", "flight", "train", "bus", "cinema",
                "movie")).isNotEmpty()) {
            add("order", 9, "<book-noun>")
            if ((scores["task"] ?: 0) != 0)
                add("task", -minOf(6, scores["task"]!!),
                    "<book-not-task2>")
        }
        if (listOf("kajer lok", "কাজের লোক", "kajer meye",
                "কাজের মেয়ে").any { it in low } &&
            tokset.intersect(setOf("thik", "ঠিক", "hire", "dao",
                "দাও", "rakho", "রাখো", "dako", "ডাকো"))
                .isNotEmpty()) {
            add("order", 9, "<hire-help>")
            if ((scores["task"] ?: 0) != 0)
                add("task", -minOf(8, scores["task"]!!),
                    "<hire-help-not-task>")
        }
        if (tokset.intersect(setOf("scan", "print", "স্ক্যান",
                "প্রিন্ট")).isNotEmpty() && tokset.intersect(setOf(
                "pathao", "পাঠাও", "send", "pathiye", "পাঠিয়ে"))
                .isNotEmpty()) {
            add("task", 9, "<doc-send>")
            if ((scores["order"] ?: 0) != 0)
                add("order", -minOf(7, scores["order"]!!),
                    "<doc-send-not-order>")
        }
        if (tokset.intersect(setOf("kine", "কিনে", "kinna",
                "কিন্না")).isNotEmpty() && tokset.intersect(setOf(
                "eso", "এসো", "niye", "নিয়ে")).isNotEmpty() &&
            toks.none { isSelfFuture(it) }) {
            add("order", 8, "<buy-bring-eso>")
            if ((scores["task"] ?: 0) != 0)
                add("task", -minOf(6, scores["task"]!!),
                    "<buy-eso-not-errand>")
        }
        if (listOf("mone koriye dis", "mone koriye dio",
                "মনে করিয়ে দিস", "মনে করিয়ে দিও", "mone korai dis",
                "মনে করাই দিস").any { it in low }) {
            add("reminder", 6, "<reminder-frame-dis>")
            if ((scores["task"] ?: 0) != 0)
                add("task", -minOf(6, scores["task"]!!),
                    "<reminder-content-sub2>")
        }
        if (person && tokset.intersect(setOf("niye", "নিয়ে"))
                .isNotEmpty() && tokset.intersect(setOf("eso",
                "esho", "asho", "এসো", "আসো", "ano", "আনো"))
                .isNotEmpty()) {
            add("task", 8, "<person-fetch>")
            if ((scores["order"] ?: 0) != 0)
                add("order", -minOf(6, scores["order"]!!),
                    "<person-fetch-not-order>")
        }
        // Round7 diagnosis frames (Python heads.py).
        fun has(vararg w: String) =
            tokset.intersect(w.toSet()).isNotEmpty()
        fun sub(label: String, w: Int, ev: String) {
            if ((scores[label] ?: 0) != 0)
                add(label, -minOf(w, scores[label]!!), ev)
        }
        if (listOf("plan korechi", "plan koreci", "প্ল্যান করেছি",
                "পরিকল্পনা করেছি", "intend to", "aim to", "plan to")
                .any { it in low } && !interrogative)
            add("commitment", 12, "<stated-plan>")
        if (has("amake", "আমাকে") && has("bolo", "bolis",
                "bolen", "বলো", "বলিস", "বলেন") && (has("ager",
                "আগের", "age", "আগে", "rat", "রাত", "rate",
                "রাতে", "kal", "কাল", "tay", "টায়", "sokale",
                "সকালে", "bikale", "বিকালে") || listOf(
                "ager din", "আগের দিন").any { it in low })) {
            add("reminder", 10, "<tell-me-at>")
            sub("task", 7, "<reminder-content-sub3>")
        }
        val info2 = has("notes", "note", "report", "file",
            "link", "details", "photo", "picture", "copy",
            "screenshot", "document", "info", "chobi", "ছবি",
            "নোট", "রিপোর্ট", "ফাইল", "scan", "স্ক্যান", "chithi",
            "চিঠি", "চিঠিটা", "email", "ইমেইলে", "ইমেইল")
        val svcPerson = has("someone", "painter", "plumber",
            "electrician", "mistri", "mechanic", "technician",
            "tailor", "driver", "মিস্ত্রি", "প্লাম্বার", "ড্রাইভার")
        if ((enFirst in setOf("deliver", "send") && !info2) ||
            (enFirst == "send" && svcPerson) || listOf(
                "come and fix", "come and repair",
                "i want to replace", "i want to repair",
                "want to get it repaired").any { it in low }) {
            add("order", 10, "<en-dispatch>")
            sub("task", 8, "<dispatch-not-task3>")
            sub("query", 6, "<dispatch-not-query>")
        }
        val dispatchBn = (has("pouchay", "pouchiye", "pouche",
                "পৌঁছে", "পৌঁছায়", "pathiye", "পাঠিয়ে", "baniye",
                "বানিয়ে", "iron", "আয়রন", "delivery",
                "ডেলিভারি") && has("din", "দিন", "diben", "দেবেন",
                "dao", "দাও", "den", "দেন", "diyo", "দিয়ো", "dio",
                "দিও", "jaben", "যাবেন")) ||
            (has("eshe", "এসে", "bashay", "বাসায়", "basay") &&
             has("meramot", "মেরামত", "thik", "ঠিক", "repair",
                "fix") && has("jaben", "যাবেন", "diben", "দেবেন",
                "kore", "করে")) || listOf("bodle dite chai",
                "বদলে দিতে চাই", "bodlate chai", "বদলাতে চাই",
                "meramot korte chai", "মেরামত করতে চাই")
                .any { it in low }
        if (dispatchBn && !info2 && !person && !has("sobaike",
                "সবাইকে", "ami", "আমি") &&
                !toks.any { isSelfFuture(it) }) {
            add("order", 10, "<bn-dispatch>")
            sub("task", 9, "<dispatch-not-task4>")
            sub("commitment", 9, "<dispatch-not-self>")
        }
        if (has("table", "টেবিল", "টেবিলের", "rannaghor",
                "রান্নাঘর", "fridge", "ফ্রিজ", "almari", "আলমারি",
                "baranda", "বারান্দা", "chad", "ছাদ", "ghor", "ঘর",
                "ঘরের", "room", "kitchen", "shelf", "cupboard",
                "drawer", "balcony") && has("ene", "এনে", "ano",
                "আনো", "soriye", "সরিয়ে", "namiye", "নামিয়ে") &&
                !has("dokan", "দোকান", "bazar", "বাজার", "shop",
                "market", "pharmacy")) {
            add("task", 10, "<home-fetch>")
            sub("order", 9, "<home-fetch-not-order>")
        }
        val chore2 = has("bati", "বাতি", "বাতিটা", "light",
            "volume", "শব্দ", "শব্দটা", "curtain", "পর্দা", "plug",
            "juta", "জুতা", "জুতাটা", "uthan", "উঠান", "উঠানটা",
            "moyla", "ময়লা", "jharu", "ঝাড়ু") || enFirst in
            setOf("pull", "plug") || (enFirst in setOf("put",
            "take") && has("book", "paper", "file", "bag",
            "keys", "phone", "laptop", "chair", "box")) ||
            listOf(
            "nibhiye dao", "নিভিয়ে দাও", "chaliye dao",
            "চালিয়ে দাও", "komiye dao", "কমিয়ে দাও", "rekhe dao",
            "রেখে দাও", "diye esho", "দিয়ে এসো", "porishkar koro",
            "পরিষ্কার করো").any { it in low }
        if (chore2 && !QTY.matcher(low).find() && !has("tailor",
                "dorji", "দর্জি", "garage", "গ্যারেজ", "laundry",
                "লন্ড্রি", "sarai", "সারাই", "repair", "stitched",
                "selai", "সেলাই") &&
                !toks.any { isSelfFuture(it) } &&
                (scores["reminder"] ?: 0) < 9) {
            add("task", 10, "<home-chore>")
            sub("order", 8, "<chore-not-order2>")
        }
        val concQ = has("koytay", "কয়টায়", "koto", "কত",
            "kothay", "কোথায়", "kokhon", "কখন", "kobe", "কবে",
            "kotokhon", "কতক্ষণ", "konta", "কোনটা", "kivabe",
            "কীভাবে")
        val dispImp = has("pathao", "পাঠাও", "ano", "আনো",
            "deliver", "send") && has("dao", "দাও", "din", "দিন",
            "diben", "দেবেন")
        if (concQ && !dispImp && !has("dekho", "দেখো", "bolo",
                "বলো", "miliye", "মিলিয়ে", "check", "point",
                "pore", "পড়ে", "nibo", "নিব", "pathaben",
                "পাঠাবেন") && listOf("janiye dio", "জানিয়ে দিও",
                "mone koriye", "মনে করিয়ে").none { it in low }) {
            add("query", 10, "<factual-query>")
            sub("task", 8, "<query-not-act>")
            sub("order", 8, "<query-not-act>")
        }
        if (toks.isNotEmpty() && toks[0] in setOf("do", "does",
                "is", "are", "will", "can") && has("accept",
                "available", "closed", "open", "come", "play",
                "size", "payment", "bkash", "bank", "shop",
                "dress", "tomorrow", "medium", "large") &&
                !(toks[0] == "can" && toks.size > 1 &&
                  toks[1] == "you")) {
            add("query", 10, "<en-yesno-query>")
            sub("task", 8, "<query-not-task2>")
        }
        if (has("ki", "কি") && has("brishti", "বৃষ্টি", "hobe",
                "হবে", "ache", "আছে", "khola", "খোলা", "bondho",
                "বন্ধ", "jabe", "যাবে", "asbe", "আসবে") &&
                !has("dao", "দাও", "koro", "করো", "pathao",
                "পাঠাও") && !QTY.matcher(low).find())
            add("query", 9, "<bn-yesno-query>")
        return scores to evidence
    }

    internal data class Decision(
        val label: String?, val status: String, val source: String,
        val confidence: Double, val candidates: List<String>,
        val reason: String?)

    /** Python _decide, incl. explicit ood mass handling. */
    internal fun decide(scoresIn: Map<String, Int>,
                        probaIn: Map<String, Double>): Decision {
        val proba = LinkedHashMap(probaIn)
        val pOod = proba.remove("ood") ?: 0.0
        // Python sorted() is stable: ties keep insertion order.
        val ranked = scoresIn.entries.sortedByDescending { it.value }
            .filter { it.value > 0 }.map { it.key to it.value }
        val ruleLabel = ranked.firstOrNull()?.first
        val ruleTop = ranked.firstOrNull()?.second ?: 0
        val ruleSecond = if (ranked.size > 1) ranked[1].second else 0
        val modelRanked = proba.entries.sortedByDescending { it.value }
            .map { it.key to it.value }
        val modelLabel = modelRanked[0].first
        val modelTop = modelRanked[0].second
        val modelSecond = modelRanked[1].second
        val candidates = (ranked.map { it.first } +
            modelRanked.map { it.first }).distinct()
        if ((scoresIn[modelLabel] ?: 0) <= -5)
            return Decision(null, "ambiguous", "hybrid", 0.0,
                            candidates, "cancelled_action")
        val ruleStrong = ruleTop >= 3 && ruleTop - ruleSecond >= 2
        val modelStrong = modelTop >= 0.55 &&
            modelTop - modelSecond >= 0.20
        fun r3(x: Double) = pyRound(x, 3)
        if (pOod >= 0.55 && !ruleStrong)
            return Decision(null, "abstain", "hybrid", 0.0,
                            ranked.map { it.first }, "ood_mass")
        if (ruleLabel != null && ruleLabel == modelLabel &&
            (ruleTop >= 2 || modelStrong))
            return Decision(ruleLabel, "resolved", "hybrid",
                r3(minOf(0.99, 0.5 + 0.5 * modelTop)), candidates, null)
        if (ruleStrong)
            return Decision(ruleLabel, "resolved", "rule",
                r3(ruleTop.toDouble() / (ruleTop + ruleSecond + 2)),
                candidates, null)
        if (modelStrong && ruleTop < 4)
            return Decision(modelLabel, "resolved", "model",
                            r3(modelTop), candidates, null)
        if (ruleTop >= 2 || modelTop >= 0.40) {
            val cands = ((if (ruleLabel != null) listOf(ruleLabel)
                          else emptyList()) + listOf(modelLabel) +
                ranked.filter { it.second >= ruleTop - 1 }
                    .map { it.first }).distinct()
            return Decision(null, "ambiguous", "hybrid", 0.0, cands,
                if (ruleLabel != modelLabel) "rule_model_disagree"
                else "close_evidence")
        }
        return Decision(null, "abstain", "hybrid", 0.0, candidates,
                        "insufficient_evidence")
    }

    private fun direction(low: String, label: String?): AgenticDirection {
        val toks = AgenticRegex.tokens(low)
        val evidence = ArrayList<String>()
        var selfActor = toks.any { it in AgenticLexicon.SELF_SUBJECTS } ||
            toks.any { isSelfFuture(it) }
        val otherActor =
            toks.any { it in AgenticLexicon.OTHER_SUBJECTS } ||
            toks.any { it in AgenticLexicon.OTHER_IMPERATIVE }
        if (toks.any { isSelfFuture(it) }) evidence.add("self-future-verb")
        if (toks.any { it in AgenticLexicon.OTHER_IMPERATIVE })
            evidence.add("other-imperative-verb")
        if (AgenticLexicon.OBLIGATION.any { it in low }) {
            evidence.add("obligation")
            if (!otherActor) selfActor = true
        }
        var recipient: String? = null
        val m = RECIPIENT.matcher(low)
        if (m.find() && m.group(1) !in AgenticLexicon.STOPWORDS) {
            recipient = m.group(1); evidence.add("recipient-ke")
        }
        val give = AgenticLexicon.GIVE_VERBS.any { it in low }
        val receive = AgenticLexicon.RECEIVE_VERBS.any { it in low }
        val buy = AgenticLexicon.BUY_VERBS.any { it in low }
        val sell = AgenticLexicon.SELL_VERBS.any { it in low }
        val flow = when {
            sell -> "self_to_other"
            give && selfActor && !otherActor -> "self_to_other"
            give && otherActor -> "other_to_self"
            receive || buy || label == "order" -> "other_to_self"
            otherActor && AgenticLexicon.SELF_RECIPIENTS.any { it in low } ->
                "other_to_self"
            label == "commitment" || label == "task" -> "self"
            label == "reminder" -> "other_to_self"
            else -> "unknown"
        }
        if (give) evidence.add("give-verb")
        if (receive) evidence.add("receive-verb")
        if (buy) evidence.add("buy-verb")
        var actor = when {
            selfActor && !otherActor -> "self"
            otherActor && !selfActor -> "other"
            selfActor && otherActor -> "both"
            else -> "unknown"
        }
        if (label == "order" && actor == "unknown") actor = "other"
        if (label == "commitment" && actor == "unknown") actor = "self"
        return AgenticDirection(actor, recipient, flow, evidence)
    }

    // "12,500" thousands-grouped, "12,5" decimal comma (heads.py _num).
    private fun num(raw: String): Double =
        if (Regex("""\d{1,3}(,\d{3})+""").matches(raw))
            raw.replace(",", "").toDouble()
        else raw.replace(",", ".").toDouble()

    private fun slots(text: String, low: String,
                      referenceDate: String?): AgenticSlots {
        val am = AMOUNT.matcher(low)
        val amount = if (am.find()) num(am.group(1)) else null
        val qm = QTY.matcher(low)
        val qty = if (qm.find())
            AgenticQuantity(QTY_WORDS[qm.group(1)] ?: num(qm.group(1)), qm.group(2)) else null
        val temporal = AgenticTemporal.extractTemporal(text, referenceDate)
        var residual = low
        for (cues in AgenticLexicon.CUES.values)
            for ((phrase, _) in cues)
                if (phrase in residual)
                    residual = residual.replace(phrase, " ")
        residual = AMOUNT.matcher(
            QTY.matcher(residual).replaceAll(" ")).replaceAll(" ")
        val words = AgenticRegex.tokens(residual).filter {
            it !in AgenticLexicon.STOPWORDS &&
                !it.all { c -> c.isDigit() }
        }
        return AgenticSlots(amount, qty, temporal,
                            words.joinToString(" ").ifEmpty { null })
    }

    fun classifyClause(text: String?,
                       referenceDate: String? = null,
                       single: Boolean = true): AgenticResult {
        val low = agenticNormalise(text ?: "")
        val (scores, evidence) = ruleScores(low)
        if (AgenticRegex.tokens(low).size < 2 && scores.isEmpty()) {
            val proba = AgenticModel.predictProba(text ?: "")
            return AgenticResult(
                text, null, "abstain", "hybrid", 0.0, emptyList(),
                "insufficient_evidence", emptyList<String>(), proba,
                emptyMap(), direction(low, null),
                slots(text ?: "", low, referenceDate),
                "positive", false, listOf("insufficient_evidence"))
        }
        val proba = AgenticModel.predictProba(text ?: "")
        val d = decide(scores, proba)
        val tokset = AgenticRegex.tokens(low).toSet()
        val assurance = listOf("chinta koiro na", "chinta koro na",
            "চিন্তা করো না", "tension nio na", "টেনশন নিও না")
            .any { it in low }
        val softNa = AgenticRegex.compile(
            """(?<!\w)(dao|দাও)\s+(na|না)(?!\w)""")
            .matcher(low).find() &&
            (tokset - setOf("na", "না")).intersect(
                AgenticLexicon.NEGATIONS.toSet() - setOf("na", "না"))
                .isEmpty()
        val negated = (tokset.intersect(
            AgenticLexicon.NEGATIONS.toSet()).isNotEmpty() &&
            !assurance && !softNa) ||
            tokset.intersect(setOf("won't", "wont")).isNotEmpty() ||
            AgenticLexicon.NEGATIONS.any {
                (" " in it || "'" in it) && it in low }
        val conditional = tokset.intersect(
            AgenticLexicon.CONDITIONALS.toSet()).isNotEmpty() ||
            tokset.intersect(COND_SUFFIX).isNotEmpty()
        var dir = direction(low, d.label)
        val sl = slots(text ?: "", low, referenceDate)
        var label = d.label; var status = d.status
        var conf = d.confidence; var reason = d.reason
        var candidates = d.candidates; var source = d.source
        if (status != "resolved" && reason in listOf(
                "insufficient_evidence", "rule_model_disagree",
                "close_evidence")) {
            // Learned two-head fallback (AgenticFallback.kt): only
            // ever resolves a clause the hybrid left unresolved;
            // vague and safety guards below still run on its label.
            // Zero-evidence clauses use fallback's stricter tier
            // (Gemini 2026-12-18 19:01 two-tier gate, R1-R8 OOF).
            val fb = AgenticFallback.predict(
                text ?: "", scores.values.maxOrNull() ?: 0)
            if (fb != null) {
                label = fb.first; status = "resolved"
                source = "learned-fallback"
                conf = pyRound(fb.second, 3); reason = null
                candidates = (listOf(label!!) + candidates).distinct()
                dir = direction(low, label)
            }
        }
        val errandFetch = Regex(
            "niye (asho|aso|asis|esho|ashish|aishis|aisho)|" +
            "tule (ano|asho)|নিয়ে (আসো|আসিস|এসো|আয়)|" +
            "তুলে (আনো|আসো)|(?<![\\p{L}\\p{N}])(bring|fetch)" +
            "(?![\\p{L}\\p{N}])").containsMatchIn(low)
        if (single && status == "resolved" &&
            source != "learned-fallback" &&
            label in listOf("task", "order") &&
            (errandFetch || (scores.values.maxOrNull() ?: 0) <= 4)) {
            // TO adjudication weak cap<=4 thr0.9 + errand-fetch
            // bypass thr0.6 (2026-12-19 R1-R10 OOF, heads.py).
            val pt = AgenticFallback.ptask(text ?: "")
            val thr = if (errandFetch) 0.40 else 0.10
            if ((label == "task" && pt <= thr) ||
                (label == "order" && pt >= 1 - thr)) {
                label = if (label == "task") "order" else "task"
                candidates = (listOf(label!!) + candidates).distinct()
                dir = direction(low, label)
            }
        }
        if (status == "resolved" && label != "query" &&
            sl.quantity == null && sl.amount == null) {
            val actionToks = AgenticRegex.tokens(sl.actionText ?: "")
            if (actionToks.any { it in VAGUE } &&
                actionToks.all { it in VAGUE_OK }) {
                candidates = (listOf(label!!) + candidates).distinct()
                label = null; status = "ambiguous"; conf = 0.0
                reason = "vague_referent"
            }
        }
        if (status == "resolved") {
            val toks = AgenticRegex.tokens(low)
            val guard: String? = when {
                REMINDER_CANCEL.matcher(low).find() ->
                    "cancelled_action"
                label == "reminder" && toks.size <= 4 &&
                    tokset.intersect(setOf("oita", "ota", "eta",
                        "ওইটা", "ওটা", "এটা")).isNotEmpty() ->
                    "vague_referent"
                CANCEL.any { it in low } &&
                    ("korte hobe na" in low ||
                     "করতে হবে না" in low) &&
                    tokset.intersect(setOf("reminder", "রিমাইন্ডার",
                        "order", "অর্ডার", "alarm", "অ্যালার্ম"))
                        .isEmpty() -> "cancelled_action"
                "do it" in low && ("don't do" in low ||
                    "do not do" in low) -> "contradictory_action"
                ("kemon acho" in low || "কেমন আছো" in low) &&
                    tokset.intersect(setOf("hello", "hi", "হ্যালো"))
                        .isNotEmpty() -> "smalltalk"
                vagueQuery(low, tokset, label) -> "vague_query"
                label == "query" && "?" !in low &&
                    tokset.intersect(QUERY_INITIAL).isEmpty() &&
                    tokset.intersect(setOf("ache", "আছে", "ase"))
                        .isNotEmpty() && toks.size <= 4 ->
                    "vague_query"
                UNCERTAIN.any { it in low } && label != "query" &&
                    tokset.intersect(
                        AgenticLexicon.OTHER_IMPERATIVE.toSet())
                        .isEmpty() -> "uncertain_action"
                tokset.intersect(REPORTED).isNotEmpty() &&
                    label != "query" &&
                    tokset.intersect(
                        AgenticLexicon.OTHER_IMPERATIVE.toSet())
                        .isEmpty() -> "reported_action"
                label != "reminder" &&
                    tokset.intersect(THIRD_FUTURE).isNotEmpty() &&
                    tokset.intersect(
                        AgenticLexicon.OTHER_IMPERATIVE.toSet())
                        .isEmpty() &&
                    tokset.intersect(setOf("ami", "আমি", "i", "tumi",
                        "apni", "তুমি", "আপনি", "you")).isEmpty() &&
                    toks.none { isSelfFuture(it) } &&
                    "hobe" !in tokset && "হবে" !in tokset &&
                    listOf("pathano jabe", "dewa jabe", "পাঠানো যাবে",
                           "দেওয়া যাবে").none { it in low } &&
                    (label != "query" || ("naki" in tokset &&
                        toks.last() !in listOf("naki", "নাকি"))) ->
                    "third_person_action"
                toks.any { it.endsWith("silam") ||
                    it.endsWith("chilam") || it.endsWith("ছিলাম") } &&
                    label !in listOf("query", "reminder") &&
                    tokset.intersect(
                        AgenticLexicon.OTHER_IMPERATIVE.toSet())
                        .isEmpty() -> "past_action"
                completedGuard(low, toks, tokset, label) != null ->
                    completedGuard(low, toks, tokset, label)
                label in listOf("task", "order") &&
                    Regex("(?U)(?<!\\w)(dako|ডাকো|dao|দাও|pathao|পাঠাও|koro|করো|ano|আনো|dio|দিও|den|দেন)\\s+(na|না)(?!\\w)")
                        .containsMatchIn(low) &&
                    "mone koriye" !in low && "মনে করিয়ে" !in low ->
                    "cancelled_action"
                single && (((scores.values.maxOrNull() ?: 0) <= 4 &&
                    AgenticFallback.pin(text ?: "") < 0.10) ||
                    (label == "query" &&
                        (scores.values.maxOrNull() ?: 0) <= 6 &&
                        AgenticFallback.pin(text ?: "") < 0.35) ||
                    (label == "task" &&
                        (scores.values.maxOrNull() ?: 0) <= 6 &&
                        AgenticFallback.pin(text ?: "") < 0.25)) ->
                    "ood_weak_cue"
                single && AgenticFallback.disagrees(text ?: "", label) ->
                    // Per-label learned-disagree veto (Gemini
                    // 2026-12-20 00:05, heads.py mirror).
                    "learned_disagree"
                ("kemon acho" in low || "কেমন আছো" in low) &&
                    tokset.intersect(setOf("hello", "hi", "হ্যালো"))
                        .isNotEmpty() -> "smalltalk"
                else -> null
            }
            if (guard != null) {
                candidates = (listOf(label!!) + candidates).distinct()
                label = null; status = "ambiguous"; conf = 0.0
                reason = guard
            }
        }
        val needs = ArrayList<String>()
        if (status != "resolved" && reason != null) needs.add(reason)
        if (negated && label in listOf("commitment", "order", "task"))
            needs.add("negated_action")
        if (conditional) needs.add("conditional_action")
        if (CANCEL.any { it in low } &&
            !("<device-switch>" in (evidence[label] ?: emptyList()) &&
              tokset.intersect(setOf("cancel", "batil", "বাতিল"))
                  .isEmpty()))
            needs.add("cancel_action")
        for (e in sl.temporal)
            if (e.status in listOf("ambiguous", "unresolved") &&
                e.reason != null) needs.add(e.reason)
        if (label == "reminder" && sl.temporal.isEmpty())
            needs.add("reminder_time_missing")
        return AgenticResult(
            text, label, status, source, conf,
            candidates, reason,
            if (label != null) (evidence[label] ?: emptyList<String>())
            else evidence, proba, scores, dir, sl,
            if (negated) "negative" else "positive", conditional,
            needs.distinct())
    }

    fun analyzeAgentic(text: String?,
                       referenceDate: String? = null): AgenticAnalysis {
        val clauses = ArrayList<AgenticResult>()
        val parts = AgenticClauses.splitClauses(text)
        for (part in parts) {
            val result = classifyClause(part.text, referenceDate,
                                        parts.size == 1)
            val prev = clauses.lastOrNull()
            if (prev != null && prev.status == "resolved" &&
                result.status == "ambiguous" &&
                result.reason in listOf("rule_model_disagree",
                                        "close_evidence") &&
                (result.ruleScores[prev.label] ?: 0) > 0 &&
                part.relation in listOf("addition", "sequence")) {
                result.label = prev.label; result.status = "resolved"
                result.source = "hybrid+inherited"; result.reason = null
                result.needsConfirmation = result.needsConfirmation.filter {
                    it !in listOf("rule_model_disagree", "close_evidence") }
                if (result.direction.actor == "unknown") {
                    result.direction.actor = prev.direction.actor
                    result.direction.evidence.add("inherited-actor")
                }
            }
            result.span = part.span; result.connector = part.connector
            result.relation = part.relation
            clauses.add(result)
        }
        // Correction fragments ("na na, lal ta na, nil jama tai
        // order koro"): short na/না-final fragments with no rule
        // evidence state what NOT to pick and carry no action, so
        // they do not block resolution when every real clause
        // resolved positive. A negated main clause ("lagbe na")
        // is a cancellation and still asks.
        fun isCorrection(c: AgenticResult): Boolean {
            if (c.reason !in listOf("insufficient_evidence",
                                    "rule_model_disagree")) return false
            if (c.ruleScores.values.any { it > 0 }) return false
            val toks = AgenticRegex.tokens(
                agenticNormalise(c.text ?: ""))
            return toks.isNotEmpty() && toks.size <= 4 &&
                toks.last() in listOf("na", "না")
        }
        val real = clauses.filter { !isCorrection(it) }
        val corrected = real.size < clauses.size &&
            real.isNotEmpty() && real.all {
                it.status == "resolved" && it.polarity == "positive" &&
                it.label != "query" &&
                "cancel_action" !in it.needsConfirmation }
        // Context clauses ("appointment ache", "jhal kom dite
        // bolis", "fridge e nai"): background/spec/cause with no
        // or weak rule evidence carries no act, so it does not
        // block a clear main act (every resolved clause positive,
        // strong rule evidence, no cancellation). Guards: a
        // negated imperative is an instruction, a bare-negated
        // present statement is unresolved business (absence
        // "nai"/conditional are background), and beside a
        // resolved query the context must itself be
        // interrogative. Conditional context flags
        // conditional_action.
        val interrogative = setOf(
            "koi", "koytay", "koto", "kobe", "kothay", "ki",
            "kemon", "kokhon", "ke", "keno", "কই", "কয়টায়",
            "কত", "কবে", "কোথায়", "কি", "কী", "কেমন", "কখন",
            "কে", "কেন")
        val negatedImperative = AgenticRegex.compile(
            """\b(dio|dao|korio|koro|diben|diyen|den|pathaio|pathao)\s+(na|না)\b|দিও\s+না|দাও\s+না""")
        val resolved = clauses.filter { it.status == "resolved" }
        fun isContext(c: AgenticResult): Boolean {
            if (c.reason !in listOf("insufficient_evidence",
                                    "rule_model_disagree",
                                    "vague_query")) return false
            if ((c.ruleScores.values.maxOrNull() ?: 0) > 2) return false
            val text = agenticNormalise(c.text ?: "")
            val toks = AgenticRegex.tokens(text)
            if (toks.isEmpty() || toks.size > 8) return false
            if (toks.any { it in listOf("cancel", "batil", "বাতিল") })
                return false
            if (negatedImperative.matcher(text).find()) return false
            if (c.polarity == "negative" && !c.conditional &&
                toks.none { it in listOf("nai", "নাই", "hoyni", "হয়নি") })
                return false
            if (resolved.any { it.label == "query" } &&
                toks.none { it in interrogative } &&
                toks.any { it in listOf("dio", "dao", "koro",
                    "den", "diyen", "pathao", "ano", "rakho",
                    "দিও", "দাও", "করো", "দেন", "পাঠাও", "আনো",
                    "রাখো") }) return false
            return true
        }
        val context = clauses.filter { it.status != "resolved" }
        // Pure fallback ("na parle thak") after a conditional
        // imperative does not block a resolved conditional main
        // at score >= 3; a resolved negative correction with no
        // rule evidence beside a strong positive same-label
        // clause is not the act.
        fun isFallback(c: AgenticResult): Boolean {
            val toks = AgenticRegex.tokens(
                agenticNormalise(c.text ?: ""))
            return toks.size in 2..4 &&
                toks.subList(0, 2) in listOf(
                    listOf("na", "parle"), listOf("na", "hoile"),
                    listOf("na", "hole"), listOf("না", "পারলে"),
                    listOf("না", "হইলে"), listOf("না", "হলে")) &&
                c.ruleScores.values.none { it > 0 }
        }
        // Promise main (score 2) counts beside a correction:
        // the correction anchors that a choice was made.
        fun isResolvedCorrection(c: AgenticResult): Boolean =
            c.polarity == "negative" &&
            c.ruleScores.values.none { it > 0 } &&
            resolved.any { o -> o !== c && o.label == c.label &&
                o.polarity == "positive" &&
                (o.ruleScores[o.label] ?: 0) >= 2 }
        val main = resolved.filter { !isResolvedCorrection(it) }
        // Same correction, unresolved shape ("na, ami sokale
        // na"): na-framed, no rule evidence, beside a positive
        // main -- states what NOT to pick, carries no act.
        fun isCorrectionContext(c: AgenticResult): Boolean {
            val toks = AgenticRegex.tokens(
                agenticNormalise(c.text ?: ""))
            return c.polarity == "negative" &&
                c.ruleScores.values.none { it > 0 } &&
                !negatedImperative.matcher(
                    agenticNormalise(c.text ?: "")).find() &&
                toks.size in 1..6 &&
                (toks.first() in listOf("na", "না") ||
                    toks.last() in listOf("na", "না")) &&
                resolved.any { o -> o.polarity == "positive" &&
                    o.label != "query" &&
                    (o.ruleScores[o.label] ?: 0) >= 2 }
        }
        // Negated correction beside one clear positive main
        // (Python _is_negated_correction); vocative/ack fragment
        // (Python _is_vocative_ack) carries no act.
        fun isNegatedCorrection(c: AgenticResult): Boolean {
            val toks = AgenticRegex.tokens(
                agenticNormalise(c.text ?: ""))
            val labels = main.map { it.label }.toSet()
            if (labels == setOf("query")) {
                return c.polarity == "negative" &&
                    toks.size in 1..9 &&
                    listOf("sure na", "jani na", "জানি না",
                        "hoyto", "হয়তো").none {
                        it in agenticNormalise(c.text ?: "") } &&
                    main.all { (it.ruleScores["query"] ?: 0) >= 5 }
            }
            return c.polarity == "negative" && labels.size == 1 &&
                toks.isNotEmpty() &&
                (toks.first() in listOf("don't", "dont", "do",
                    "na", "না") ||
                 negatedImperative.matcher(
                    agenticNormalise(c.text ?: "")).find()) &&
                !(labels != setOf("reminder") && listOf("knock",
                    "remind", "mone kor", "নক", "মনে কর").any {
                    it in agenticNormalise(c.text ?: "") }) &&
                toks.size in 1..9 &&
                "cancel_action" !in c.needsConfirmation &&
                main.all { it.polarity == "positive" &&
                    (it.ruleScores[it.label] ?: 0) >= 3 }
        }
        fun isVocativeAck(c: AgenticResult): Boolean {
            val toks = AgenticRegex.tokens(
                agenticNormalise(c.text ?: ""))
            return toks.size in 1..3 && toks.all { it in listOf(
                "thik", "ache", "ঠিক", "আছে", "accha", "আচ্ছা",
                "ok", "bhaiya", "ভাইয়া", "apu", "আপু", "chacha",
                "চাচা", "sir", "স্যার", "mama", "মামা", "ma", "মা",
                "khalamma", "খালাম্মা", "na", "না") }
        }
        val hasCorrection = resolved.any { isResolvedCorrection(it) } ||
            context.any { isCorrectionContext(it) }
        val contextual = main.isNotEmpty() &&
            context.isNotEmpty() && main.all {
                it.polarity == "positive" &&
                "cancel_action" !in it.needsConfirmation &&
                (it.ruleScores[it.label] ?: 0) >=
                    (if (hasCorrection) 2
                     else if (it.label == "query" ||
                        context.all { x -> isFallback(x) }) 3
                     else 4) } &&
            context.all { isContext(it) || isFallback(it) ||
                isCorrectionContext(it) || isNegatedCorrection(it) ||
                isVocativeAck(it) }
        val needs = when {
            corrected -> real.flatMap { it.needsConfirmation }
            contextual -> resolved.flatMap { it.needsConfirmation } +
                (if (context.any { it.conditional })
                     listOf("conditional_action") else emptyList())
            else -> clauses.flatMap { it.needsConfirmation }
        }.distinct()
        // Bare negative correction alone names no act: ask.
        val bareNegative = clauses.isNotEmpty() && clauses.all {
            it.status == "resolved" && it.polarity == "negative" &&
                it.ruleScores.values.none { s -> s > 0 } }
        val status = when {
            clauses.isEmpty() ||
                clauses.all { it.status == "abstain" } -> "abstain"
            bareNegative -> "ambiguous"
            corrected || contextual ||
                clauses.all { it.status == "resolved" } -> "resolved"
            else -> "ambiguous"
        }
        return AgenticAnalysis(text, status, clauses,
                               clauses.map { it.label }, needs)
    }
}
