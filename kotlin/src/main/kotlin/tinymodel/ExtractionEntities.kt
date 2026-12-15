package tinymodel

import java.text.Normalizer

/**
 * Port of extraction/entities.py + lexicon/matcher.py.
 *
 * Brand lexicon data (lexicon/lexicon.json, 353,802 B) is NOT embedded:
 * the host injects entries via BrandLexicon (same pattern as labels.json
 * for ModelFormat). With no lexicon, brand extraction is exactly the
 * Python no-lexicon fallback (unseen surface, no category guess). With
 * entries injected, matching is the Python algorithm: NFC/lower/digit
 * normalise, longest token-boundary match, squashed fallback, ambiguous
 * entries abstain.
 */
data class Entity(
    val value: String?,
    /** known | ambiguous | unresolved | unseen | none */
    val status: String,
    val surface: String? = null,
    val candidates: List<String> = emptyList(),
    val reason: String? = null,
)

data class BrandEntity(
    val value: String?,
    val status: String,
    val category: String? = null,
    val candidates: List<String> = emptyList(),
    val surface: String? = null,
    val reason: String? = null,
)

data class LexiconEntry(
    val canonical: String,
    val variants: List<String>,
    val categoryProposed: String,
    val categoryCurrent: String = categoryProposed,
    val candidates: List<String> = emptyList(),
)

class BrandLexicon(entries: List<LexiconEntry>) {
    data class Match(val entry: LexiconEntry, val matchedVariant: String,
                     val how: String)

    private val byVariant = mutableMapOf<String, LexiconEntry>()
    private val bySquashed = mutableMapOf<String, LexiconEntry>()
    private val maxWords: Int

    init {
        val squashedCollide = mutableSetOf<String>()
        for (e in entries) {
            for (v in e.variants) {
                val nv = normalize(v)
                if (nv.isNotEmpty()) byVariant.putIfAbsent(nv, e)
                val sq = nv.replace(" ", "")
                val existing = bySquashed[sq]
                if (existing != null && existing !== e) {
                    squashedCollide.add(sq)
                } else {
                    bySquashed[sq] = e
                }
            }
        }
        squashedCollide.forEach { bySquashed.remove(it) }
        maxWords = byVariant.keys.maxOfOrNull { it.split(' ').size } ?: 0
    }

    fun match(text: String): Match? {
        val tokens = normalize(text).split(' ').filter { it.isNotEmpty() }
        var best: Triple<Pair<Int, Int>, LexiconEntry, String>? = null
        for (n in minOf(maxWords, tokens.size) downTo 1) {
            for (i in 0..tokens.size - n) {
                val cand = tokens.subList(i, i + n).joinToString(" ")
                val e = byVariant[cand]
                if (e != null) {
                    val key = n to cand.length
                    if (best == null ||
                        key.first > best!!.first.first ||
                        (key.first == best!!.first.first &&
                            key.second > best!!.first.second)
                    ) best = Triple(key, e, cand)
                }
            }
            if (best != null) break // longest word-count wins
        }
        if (best != null) return Match(best!!.second, best!!.third, "exact")
        // Squashed fallback: equality only, never substring.
        var bestSq: Triple<Int, LexiconEntry, String>? = null
        for (n in 1..minOf(maxWords, tokens.size)) {
            for (i in 0..tokens.size - n) {
                val sq = tokens.subList(i, i + n).joinToString("")
                if (sq.length < 4) continue
                val e = bySquashed[sq]
                if (e != null && (bestSq == null || sq.length > bestSq!!.first)) {
                    bestSq = Triple(sq.length, e, sq)
                }
            }
        }
        return bestSq?.let { Match(it.second, it.third, "squashed") }
    }

    companion object {
        fun normalize(text: String): String {
            var s = Normalizer.normalize(text, Normalizer.Form.NFC)
                .lowercase()
                .map { ExtractionNumbers.BN_DIGITS[it] ?: it }
                .joinToString("")
            s = s.replace("'", "").replace("’", "")
            s = Regex("""[-_/.,!?;:()\[\]{}|]+""").replace(s, " ")
            return Regex("""\s+""").replace(s, " ").trim()
        }
    }
}

internal object ExtractionEntities {
    private val FAMILY = mapOf(
        "mom" to "mom", "mother" to "mom", "ma" to "mom", "ammu" to "mom",
        "amma" to "mom", "মা" to "mom", "আম্মু" to "mom", "আম্মা" to "mom",
        "baba" to "baba", "father" to "baba", "dad" to "baba",
        "abbu" to "baba", "abba" to "baba", "বাবা" to "baba",
        "আব্বু" to "baba", "আব্বা" to "baba", "vai" to "vai",
        "bhai" to "vai", "brother" to "vai", "ভাই" to "vai",
        "bon" to "bon", "sister" to "bon", "বোন" to "bon",
        "wife" to "wife", "bou" to "wife", "বউ" to "wife", "স্ত্রী" to "wife",
    )
    private val NAMED = mapOf(
        "arif" to "Arif", "rahim" to "Rahim", "karim" to "Karim",
        "tanvir" to "Tanvir", "nusrat" to "Nusrat", "sakib" to "Sakib",
        "hasan" to "Hasan", "farhana" to "Farhana", "আরিফ" to "Arif",
        "রহিম" to "Rahim", "করিম" to "Karim", "তানভীর" to "Tanvir",
        "নুসরাত" to "Nusrat", "সাকিব" to "Sakib", "হাসান" to "Hasan",
        "ফারহানা" to "Farhana",
    )
    private val PERSON_DICT = FAMILY + NAMED + mapOf(
        "ammur" to "mom", "abbur" to "baba", "babar" to "baba",
        "mayer" to "mom", "vaiyer" to "vai", "bhaiyer" to "vai",
        "boner" to "bon", "bouer" to "wife", "আম্মুর" to "mom",
        "আব্বুর" to "baba", "বাবার" to "baba", "মায়ের" to "mom",
        "ভাইয়ের" to "vai",
    )
    private val GENERIC_PERSON = mapOf(
        "customer" to "customer_name", "kreta" to "customer_name",
        "ক্রেতা" to "customer_name", "supplier" to "supplier_name",
        "paikari" to "supplier_name", "পাইকারি" to "supplier_name",
    )
    private val ACCOUNT_DICT = mapOf(
        "bkash" to "bKash", "bikash" to "bKash", "বিকাশ" to "bKash",
        "nagad" to "Nagad", "nogod" to "Nagad", "rocket" to "Rocket",
        "roket" to "Rocket", "রকেট" to "Rocket", "bank" to "bank",
        "ব্যাংক" to "bank", "cash" to "cash", "ক্যাশ" to "cash",
    )
    private val STOP = setOf(
        "taka", "tk", "send", "sent", "pathao", "pathalam", "pathailam",
        "dilam", "diye", "theke", "jonno", "osudh", "oshudh", "medicine",
        "pharmacy", "bazar", "bajar", "chal", "sobji", "mach", "dudh",
        "dim", "alu", "ride", "bill", "dam", "khoroch", "kinlam", "gelo",
        "laglo", "babod", "er", "ke", "kache", "for", "to", "via", "in",
        "from", "paid", "pay", "bought", "gave", "spent", "received",
        "got", "refund", "ferot", "today", "ajke", "basay", "payment",
        "paracetamol", "insulin", "lunch", "dinner", "shirt", "baki",
        "salary", "beton", "customer", "supplier", "dokane", "dokan",
        "mot", "total", "discount", "kore", "proti", "per", "each",
        "rent", "vara", "bhara", "fee", "tuition", "নগদ", "বিকাশ",
        "রকেট", "ব্যাংক", "ক্যাশ", "ভাড়া", "বেতন",
    )
    private val BN_STOP = setOf(
        "ওষুধ", "বাজার", "চাল", "সবজি", "মাছ", "দুধ", "ডিম", "আলু",
        "ফার্মেসি", "টাকা", "বিকাশ", "নগদ", "রকেট", "ব্যাংক", "ক্যাশ",
        "পাঠাও", "রাইড", "ডাক্তার", "বিল", "দাম", "খরচ", "ব্যাং", "থে",
        "আজ", "কাল", "ক্রেতা", "বাকি",
    )
    private val BN_SUFFIXES = listOf("দেরকে", "কে", "এর", "র", "ে", "তে")

    private fun stem(token: String): String {
        for (suf in BN_SUFFIXES) {
            if (token.endsWith(suf) && token.length > suf.length) {
                return token.dropLast(suf.length)
            }
        }
        return token
    }

    private fun hasBn(s: String): Boolean = s.any { it.code in 0x0980..0x09FF }

    fun extractPerson(text: String, low: String): Entity {
        val toks = ExtractionNumbers.tokens(low)
        val raw = ExtractionNumbers.tokens(text)
        val words = toks.map { it.word }
        val found = mutableListOf<Triple<String?, String, String>>()
        for (i in words.indices) {
            val w = words[i]
            val stem = stem(w)
            // Attached Banglish suffix: Rahimke / ammuke / Rahim-ke.
            val flat = w.replace("-", "")
            var attached: Triple<String?, String, String>? = null
            for (suf in listOf("ke", "er")) {
                if (flat.endsWith(suf) && flat.length > suf.length + 2) {
                    val cand = flat.dropLast(suf.length)
                    if (cand in PERSON_DICT) {
                        attached = Triple(PERSON_DICT[cand], "known", raw[i].word)
                    } else if (suf == "ke" &&
                        raw[i].word.firstOrNull()?.isUpperCase() == true &&
                        cand !in STOP && ExtractionNumbers.isAlpha(cand)
                    ) {
                        attached = Triple(ExtractionNumbers.title(cand),
                            "unseen", raw[i].word)
                    }
                    break
                }
            }
            when {
                attached != null -> found.add(attached)
                w in PERSON_DICT || stem in PERSON_DICT -> found.add(
                    Triple(PERSON_DICT[w] ?: PERSON_DICT[stem], "known",
                        raw[i].word)
                )
                w in GENERIC_PERSON -> found.add(
                    Triple(null, "unresolved", raw[i].word))
                i + 1 < words.size && words[i + 1] in setOf("ke", "kache") &&
                    w !in STOP && ExtractionNumbers.isAlpha(w) &&
                    w.length >= 3 && !hasBn(w) -> found.add(
                    Triple(ExtractionNumbers.title(w), "unseen", raw[i].word))
                i > 0 && words[i - 1] in setOf("to", "for", "from") &&
                    w !in STOP && ExtractionNumbers.isAlpha(w) &&
                    w.length >= 3 && !hasBn(w) -> found.add(
                    Triple(ExtractionNumbers.title(w), "unseen", raw[i].word))
                hasBn(w) && w.endsWith("কে") && w.length > 2 &&
                    stem(w) !in BN_STOP && w !in setOf(
                        "থেকে", "আজকে", "কালকে", "ব্যাংকে", "বিকাশে",
                        "নগদে", "রকেটে", "ক্যাশে",
                    ) -> found.add(Triple(stem(w), "unseen", raw[i].word))
            }
        }
        val seen = mutableSetOf<Pair<String?, String>>()
        val uniq = found.filter { seen.add(it.first to it.third.lowercase()) }
        val named = uniq.filter { it.first != null }
        if (named.map { it.first }.toSet().size > 1) {
            return Entity(null, "ambiguous",
                candidates = named.map { it.first!! },
                reason = "multiple_persons")
        }
        if (named.isNotEmpty()) {
            return Entity(named[0].first, named[0].second,
                surface = named[0].third,
                reason = if (named[0].second == "unseen") "unseen_person"
                else null)
        }
        if (uniq.isNotEmpty()) {
            return Entity(null, "unresolved", surface = uniq[0].third,
                reason = GENERIC_PERSON[uniq[0].third.lowercase()]
                    ?: "person_name_missing")
        }
        return Entity(null, "none")
    }

    fun extractAccount(text: String, low: String): Entity {
        val words = ExtractionNumbers.tokens(low).map { it.word }
        val found = mutableListOf<String>()
        for (i in words.indices) {
            val w = words[i]
            val stem = stem(w)
            val flat = w.replace("-", "")
            val latinStem = listOf("te", "ke", "er", "e").firstOrNull { suf ->
                flat.endsWith(suf) && flat.dropLast(suf.length) in ACCOUNT_DICT
            }?.let { flat.dropLast(it.length) }
            when {
                latinStem != null -> found.add(ACCOUNT_DICT.getValue(latinStem))
                w in ACCOUNT_DICT || stem in ACCOUNT_DICT ->
                    found.add(ACCOUNT_DICT[w] ?: ACCOUNT_DICT.getValue(stem))
                stem == "নগদ" || w == "নগদ" -> {
                    // নগদে/দিয়ে/থেকে/একাউন্ট = Nagad rail; টাকা/হাতে = cash;
                    // bare নগদ = ambiguous.
                    val nxt = if (i + 1 < words.size) words[i + 1] else ""
                    when {
                        w == "নগদে" || nxt in setOf(
                            "দিয়ে", "থেকে", "একাউন্ট", "অ্যাকাউন্ট") ->
                            found.add("Nagad")
                        nxt in setOf("টাকা", "হাতে") -> found.add("cash")
                        else -> found.add("__ambiguous_nagad_cash__")
                    }
                }
            }
        }
        var uniq = found.distinct()
        if ("__ambiguous_nagad_cash__" in uniq) {
            val others = uniq.filter { it != "__ambiguous_nagad_cash__" }
            if (others.isEmpty()) {
                return Entity(null, "ambiguous", surface = "নগদ",
                    candidates = listOf("Nagad", "cash"),
                    reason = "nagad_cash_ambiguity")
            }
            uniq = others
        }
        if (uniq.size > 1) {
            return Entity(null, "ambiguous", candidates = uniq,
                reason = "multiple_accounts")
        }
        if (uniq.isNotEmpty()) return Entity(uniq[0], "known")
        return Entity(null, "none")
    }

    fun extractBrand(
        text: String, low: String, person: Entity, lexicon: BrandLexicon?,
    ): BrandEntity {
        if (lexicon != null) {
            val m = lexicon.match(text)
            if (m != null) {
                val e = m.entry
                if (e.categoryProposed == "ambiguous") {
                    return BrandEntity(e.canonical, "ambiguous", null,
                        e.candidates, m.matchedVariant, "ambiguous_brand")
                }
                return BrandEntity(e.canonical, "known", e.categoryProposed,
                    emptyList(), m.matchedVariant, null)
            }
        }
        // No lexicon hit: capitalised or amount-adjacent unknown word is an
        // unseen item candidate. Capture surface; never guess a category.
        val toks = ExtractionNumbers.tokens(text)
        val lowtoks = ExtractionNumbers.tokens(low)
        for (i in lowtoks.indices) {
            val w = lowtoks[i].word
            val flat = w.replace("-", "")
            val attachedKnown = listOf("ke", "er", "te", "e").any { suf ->
                flat.length > suf.length + 2 && flat.endsWith(suf) &&
                    flat.dropLast(suf.length) in
                    (PERSON_DICT.keys + ACCOUNT_DICT.keys)
            }
            if (w in STOP || w in PERSON_DICT || w in ACCOUNT_DICT ||
                attachedKnown || w in ExtractionNumbers.NUM_WORDS ||
                w in ExtractionNumbers.CURRENCY ||
                w in ExtractionNumbers.UNITS ||
                w in ExtractionDates.RELATIVE ||
                w in ExtractionDates.WEEKDAYS ||
                !ExtractionNumbers.isAlpha(w) || w.length < 3
            ) continue
            val nxt = if (i + 1 < lowtoks.size) lowtoks[i + 1].word else ""
            val capitalised = toks[i].word.firstOrNull()?.isUpperCase() == true
            val beforeNumber = nxt.firstOrNull()?.isDigit() == true ||
                nxt in ExtractionNumbers.NUM_WORDS
            if (capitalised || beforeNumber) {
                if (person.value != null && flat in setOf(
                        person.value.lowercase(),
                        person.value.lowercase() + "ke",
                        person.value.lowercase() + "er",
                    )
                ) continue
                return BrandEntity(toks[i].word, "unseen", null,
                    emptyList(), toks[i].word, "unseen_brand_or_item")
            }
        }
        return BrandEntity(null, "none")
    }
}
