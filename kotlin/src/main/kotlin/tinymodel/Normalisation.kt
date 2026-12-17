package tinymodel

import java.text.Normalizer

/**
 * Normalisation v2 port (normalisation.py). Additive API: TinyModel.predict
 * still uses Spelling.normalize / no normalisation exactly as before, so
 * transaction behaviour cannot regress from this port. The host opts in:
 * personal = FULL, store = SAFE (docs/NORMALISATION-CALIBRATION.md).
 *
 * Tiers: SAFE = unicode/digits/currency/amount-words only (store head was
 * trained with no normalisation). FULL = all steps. EXPLICIT = legacy
 * Kotlin behaviour (560-entry map only, delegates to Spelling.normalize).
 * Python accepts any tier string and treats unknown tiers as SAFE-like;
 * the enum makes that typo unrepresentable instead.
 *
 * v1 edit-distance-1 is deliberately NOT ported (paini->paint,
 * kinbo->kinlo, হাজার->বাজার harms). Protected words (negation, future,
 * modal, temporal, number) are never rewritten by abbrev/phonetic steps.
 */
enum class NormTier { FULL, SAFE, EXPLICIT }

data class NormResult(
    val text: String,
    val original: String,
    val tier: NormTier,
    val transforms: List<String> = emptyList(),
    val flags: Set<String> = emptySet(),
    val amounts: List<Amount> = emptyList(),
    val unknownRatio: Double = 0.0,
    val contentTokens: List<String> = emptyList(),
) {
    val amountPresent: Boolean
        get() = amounts.any { a ->
            a.flags.none { it in setOf("phone_like", "id_like", "quantity") }
        }
}

object Normalisation {
    private val tables = NormalisationTables
    private val explicit = Spelling.EXPLICIT

    // Digit scripts -> ASCII: Bangla, Devanagari, Arabic-Indic x2.
    // (Fullwidth is folded by NFKC before this runs.)
    private val digitMap: Map<Char, Char> = buildMap {
        for (base in listOf(0x09E6, 0x0966, 0x0660, 0x06F0)) {
            for (i in 0..9) put((base + i).toChar(), '0' + i)
        }
    }
    private val stripCodePoints = setOf(
        0x200B, 0x200C, 0x200D, 0xFEFF, 0x202A, 0x202B, 0x202C, 0x202D,
        0x202E, 0x2060, 0x0640,
    )
    private val cues = setOf(
        "bought", "buy", "spent", "spend", "paid", "pay", "kinlam",
        "khoroch", "laglo", "sold", "sell", "bikri", "received", "pelam",
        "elo", "income", "salary", "beton", "sent", "send", "pathalam",
        "gave", "transfer", "joma", "baki", "balance", "koto", "ferot",
        "return", "stock", "expense", "কিনলাম", "খরচ", "লাগলো", "বিক্রি",
        "পেলাম", "এলো", "বেতন", "পাঠালাম", "জমা", "বাকি", "কত",
        "ব্যালেন্স", "ফেরত", "শেষ", "দিলাম", "dilam", "dilo", "shodh", "শোধ",
    )
    private val accounts = setOf(
        "bkash", "nagad", "rocket", "bank", "cash", "বিকাশ", "নগদ",
        "রকেট", "ব্যাংক", "ক্যাশ",
    )

    private val known: Set<String> = tables.LATIN_VOCAB + tables.BN_VOCAB +
        explicit.keys + explicit.values + tables.ABBREV.keys +
        tables.ABBREV.values + tables.PROTECTED + tables.UNITS.keys +
        tables.MULTIPLIERS.keys + tables.BN_TO_BL.keys +
        tables.BN_TO_BL.values + tables.BL_TO_BN.keys +
        tables.CURRENCY_WORDS + setOf(
            "the", "a", "an", "for", "to", "from", "on", "in", "of", "and",
            "my", "me", "i", "is", "was", "today", "please", "account",
            "quantity", "piece", "gram", "litre", "invoice", "advance",
            "mobile", "phone", "electricity", "government", "university",
            "school", "department", "ammur", "ammu", "abbu", "baba", "ma",
            "vai", "bhai", "bon", "wife", "husband", "mom", "mother",
            "father", "brother", "sister", "friend", "landlord",
            "আম্মু", "আব্বু", "মা", "বাবা", "ভাই", "বোন", "স্ত্রী",
        )

    fun normalize(
        text: String, tier: NormTier = NormTier.FULL,
        typoMap: Map<String, String> = emptyMap(),
    ): String = analyse(text, tier, typoMap).text

    fun analyse(
        text: String, tier: NormTier = NormTier.FULL,
        typoMap: Map<String, String> = emptyMap(),
    ): NormResult {
        if (tier == NormTier.EXPLICIT) {
            val out = Spelling.normalize(text, typoMap)
            return diagnostics(
                NormResult(out, text, tier,
                    amounts = AmountParser.parseAmounts(out, text))
            )
        }
        val flags = mutableSetOf<String>()
        val transforms = mutableListOf<String>()
        var prefix = ""
        var body = text
        if (body.startsWith("[MODE=STORE] ")) {
            prefix = "[MODE=STORE] "
            body = body.substring(prefix.length)
        }
        body = unicodeClean(body, flags)
        body = currencyForms(body)
        body = Regex("""([.,!?;:])(?=[^\s\d])""").replace(body, "$1 ")
        var tokens = body.split(Regex("""\s+""")).filter { it.isNotEmpty() }
        tokens = AmountParser.amountPhrases(tokens, transforms)
        if (tier == NormTier.FULL) {
            val bnLetters = body.count { it.code in 0x0980..0x09FF }
            val latinLetters = body.count { it in 'A'..'Z' || it in 'a'..'z' }
            if (bnLetters > 0 && latinLetters > 0) flags.add("mixed_script")
            tokens = tokens.map { tok ->
                val (lead, core0, trail) = splitPunct(tok)
                if (core0.isEmpty()) return@map tok
                var core = core0
                if (latinLetters >= bnLetters && core in tables.BN_TO_BL) {
                    core = tables.BN_TO_BL.getValue(core)
                    transforms.add("$tok->script_fold")
                } else if (bnLetters > latinLetters &&
                    core.lowercase() in tables.BL_TO_BN
                ) {
                    core = tables.BL_TO_BN.getValue(core.lowercase())
                    transforms.add("$tok->script_fold")
                }
                val fixed = correctWord(core, typoMap)
                if (fixed != core) transforms.add("$core->$fixed")
                lead + fixed + trail
            }
        }
        val out = prefix + tokens.joinToString(" ")
        return diagnostics(
            NormResult(out, text, tier, transforms, flags,
                AmountParser.parseAmounts(out, text))
        )
    }

    private fun unicodeClean(text: String, flags: MutableSet<String>): String {
        var t = Normalizer.normalize(text, Normalizer.Form.NFKC)
        t = t.filter { it.code !in stripCodePoints }
        t = Normalizer.normalize(t, Normalizer.Form.NFC) // recompose য়/ড়/ো/ৌ
        val out = StringBuilder(t.length)
        var i = 0
        while (i < t.length) {
            val cp = t.codePointAt(i)
            if (cp >= 0x1F000 || cp in 0x2600..0x27BF || cp == 0xFE0F) {
                flags.add("emoji")
                out.append(' ')
            } else {
                out.appendCodePoint(cp)
            }
            i += Character.charCount(cp)
        }
        return out.toString().map { digitMap[it] ?: it }.joinToString("")
    }

    private fun currencyForms(t0: String): String {
        var t = Regex("""৳\s*(\d[\d,]*(?:\.\d+)?)""").replace(t0, "$1 taka")
        t = Regex("""(\d[\d,]*(?:\.\d+)?)\s*/[-=]""").replace(t, "$1 taka")
        t = Regex("""(\d[\d,]*(?:\.\d+)?)(taka|tk|bdt)\b""", RegexOption.IGNORE_CASE)
            .replace(t, "$1 $2")
        t = Regex("""(\d[\d,]*(?:\.\d+)?)(টাকা|টাকার|টাকায়)""").replace(t, "$1 $2")
        return t
    }

    internal fun latinFold(w0: String): String {
        var w = w0.lowercase()
        for ((a, b) in listOf(
            "ph" to "f", "sh" to "s", "ch" to "c", "kh" to "k", "gh" to "g",
            "bh" to "b", "th" to "t", "dh" to "d", "jh" to "j", "z" to "j",
            "v" to "b", "ee" to "i", "oo" to "u", "aa" to "a", "y" to "i",
        )) w = w.replace(a, b)
        return Regex("""(.)\1+""").replace(w, "$1")
    }

    private fun skeleton(w: String): String =
        latinFold(w).filter { it !in "aeiou" }

    internal fun bnFold(w0: String, stripMatra: Boolean = false): String {
        var w = w0
        for ((a, b) in listOf(
            "ী" to "ি", "ঈ" to "ই", "ূ" to "ু", "ঊ" to "উ", "ৈ" to "ে",
            "ঐ" to "এ", "ৌ" to "ো", "ঔ" to "ও", "ঁ" to "ং", "য়" to "য",
            "ড়" to "র", "ঢ়" to "র", "শ" to "স", "ষ" to "স", "ণ" to "ন",
            "ট" to "ত", "ড" to "দ", "্" to "",
        )) w = w.replace(a, b)
        w = w.replace("়", "")
        if (stripMatra) w = w.filter { it !in "ািুেো" }
        return w
    }

    private fun index(vocab: Set<String>, key: (String) -> String):
        Map<String, Set<String>> =
        vocab.groupBy(key).mapValues { it.value.toSet() }

    private fun vowelLen(w: String): String = Regex("""([aeiou])\1+""").replace(w.lowercase(), "$1") // hoolo->holo
    private val latinFoldIdx by lazy { index(tables.LATIN_VOCAB, ::latinFold) }
    private val latinSkelIdx by lazy { index(tables.LATIN_VOCAB, ::skeleton) }
    private val latinVlenIdx by lazy { index(tables.LATIN_VOCAB, ::vowelLen) }
    private val bnFoldIdx by lazy { index(tables.BN_VOCAB) { bnFold(it) } }
    private val bnFoldStripIdx by lazy {
        index(tables.BN_VOCAB) { bnFold(it, stripMatra = true) }
    }

    private fun unique(idx: Map<String, Set<String>>, key: String): String? =
        idx[key]?.singleOrNull()

    private val latinSuffixes = listOf("gulo", "der", "ke", "er", "te", "ta", "ti", "e")
    private val bnSuffixes = listOf("গুলো", "দের", "কে", "এর", "তে", "টা", "টি", "য়", "ে")

    private fun hasBn(s: String): Boolean = s.any { it.code in 0x0980..0x09FF }

    /** bajare->bazar e, Rahimke->Rahim ke, বাজারে->বাজার এ (unknown tokens). */
    private fun splitSuffix(core: String): String? {
        val low = core.lowercase()
        if (low in known || core in known) return null
        if (hasBn(core)) {
            for (suf in bnSuffixes) {
                if (core.endsWith(suf) && core.length > suf.length + 1) {
                    val stem = core.dropLast(suf.length)
                    if (stem in tables.BN_VOCAB || stem in tables.BN_TO_BL) {
                        return stem + " " + if (suf == "ে" || suf == "য়") "এ" else suf
                    }
                }
            }
            return null
        }
        for (suf in latinSuffixes) {
            if (low.endsWith(suf) && low.length > suf.length + 2) {
                val stem = core.dropLast(suf.length)
                if (stem.lowercase() in known ||
                    ((suf == "ke" || suf == "er") && stem.firstOrNull()?.isUpperCase() == true)
                ) {
                    val fixed = explicit[stem.lowercase()]
                        ?: tables.ABBREV[stem.lowercase()] ?: stem
                    return "$fixed $suf"
                }
            }
        }
        return null
    }

    private fun splitCompound(core: String): String? {
        val low = core.lowercase()
        if (low in known || low.length < 7 || !low.all { it.isLetter() }) return null
        val hits = (3 until low.length - 2).map { low.take(it) to low.drop(it) }
            .filter { it.first in tables.LATIN_VOCAB && it.second in tables.LATIN_VOCAB }
        return if (hits.size == 1) "${hits[0].first} ${hits[0].second}" else null
    }

    private fun correctWord(core: String, typoMap: Map<String, String>): String {
        val low = core.lowercase()
        if (low in tables.PROTECTED || core in tables.PROTECTED) return core
        tables.ABBREV[low]?.let { return it }
        explicit[low]?.let { return it }
        if (core.any { it.isDigit() } || core.length < 3) {
            // Bangla 2-codepoint words are real words: unique bn fold/strip
            // recovery only; Latin short tokens stay untouched.
            if (core.length == 2 && hasBn(core) && core !in tables.BN_VOCAB) {
                return unique(bnFoldIdx, bnFold(core))
                    ?: unique(bnFoldStripIdx, bnFold(core, stripMatra = true))
                    ?: core
            }
            return core
        }
        splitSuffix(core)?.let { return it }
        splitCompound(core)?.let { return it }
        typoMap[low]?.let { return it }
        typoMap[core]?.let { return it }
        if (hasBn(core)) {
            if (core in tables.BN_VOCAB) return core
            return unique(bnFoldIdx, bnFold(core))
                ?: unique(bnFoldStripIdx, bnFold(core, stripMatra = true))
                ?: core
        }
        if (low in tables.LATIN_VOCAB) return core
        unique(latinFoldIdx, latinFold(low))?.let { return it }
        unique(latinVlenIdx, vowelLen(low))?.let { if (it !in forbidFuzzy && low !in forbidFuzzy) return it }
        transposition(low)?.let { return it }
        val sk = skeleton(low) // vowel-drop: wllt->wallet; canonical no shorter (weather->water blocked)
        if (sk.length >= 2 && low.length >= 3 && low !in forbidFuzzy && !nearForbidden(low)) {
            val hit = unique(latinSkelIdx, sk)
            if (hit != null && hit !in forbidFuzzy && latinFold(hit).firstOrNull() == latinFold(low).firstOrNull() &&
                hit.length - low.length in 0..2) return hit
        }
        return guardedLongFuzzy(low) ?: core // no broad edit-distance
    }

    private val forbidFuzzy: Set<String> by lazy {
        tables.PROTECTED + tables.UNITS.keys + tables.MULTIPLIERS.keys +
            tables.NEGATION
    }

    private fun editDist(a: String, b: String, cap: Int): Int {
        if (kotlin.math.abs(a.length - b.length) > cap) return cap + 1
        var prev = IntArray(b.length + 1) { it }
        for (i in 1..a.length) {
            val cur = IntArray(b.length + 1)
            cur[0] = i
            for (j in 1..b.length) {
                cur[j] = minOf(
                    prev[j] + 1, cur[j - 1] + 1,
                    prev[j - 1] + if (a[i - 1] == b[j - 1]) 0 else 1,
                )
            }
            prev = cur
        }
        return prev[b.length]
    }

    private fun nearForbidden(low: String): Boolean = forbidFuzzy.any {
        kotlin.math.abs(it.length - low.length) <= 1 && editDist(low, it, 1) <= 1 }
    // Adjacent-swap typo -> unique canonical; forbidden words never neighbour/target.
    private fun transposition(low: String): String? {
        if (low.length < 4 || low in forbidFuzzy || nearForbidden(low)) return null
        val hits = mutableSetOf<String>()
        for (i in 0 until low.length - 1) {
            if (low[i] == low[i + 1]) continue
            val sw = low.substring(0, i) + low[i + 1] + low[i] + low.substring(i + 2)
            if (sw in tables.LATIN_VOCAB && sw !in forbidFuzzy) hits.add(sw)
            else explicit[sw]?.let { if (it !in forbidFuzzy) hits.add(it) }
        }
        return hits.singleOrNull()
    }
    // Narrow typo-heavy recovery: long tokens only, unique best, strict
    // margin, protected/negation/amount words forbidden both sides.
    private fun guardedLongFuzzy(low: String): String? {
        if (low.length < 8 || low in forbidFuzzy) return null
        if (forbidFuzzy.any {
                kotlin.math.abs(it.length - low.length) <= 1 &&
                    editDist(low, it, 1) <= 1
            }
        ) return null
        val sk = skeleton(low).take(3)
        val scored = tables.LATIN_VOCAB
            .filter {
                it !in forbidFuzzy && it.firstOrNull() == low.firstOrNull() &&
                    kotlin.math.abs(it.length - low.length) <= 2 &&
                    skeleton(it).take(3) == sk
            }
            .map { editDist(low, it, 2) to it }
            .filter { it.first <= 2 }
            .sortedWith(compareBy({ it.first }, { it.second }))
        if (scored.isEmpty()) return null
        if (scored.size > 1 && scored[1].first <= scored[0].first) return null
        return scored[0].second
    }

    private fun splitPunct(tok: String): Triple<String, String, String> {
        var start = 0
        var end = tok.length
        while (start < end && tok[start] in ".,!?;:") start++
        while (end > start && tok[end - 1] in ".,!?;:") end--
        return Triple(tok.substring(0, start), tok.substring(start, end),
            tok.substring(end))
    }

    private fun diagnostics(res: NormResult): NormResult {
        val flags = res.flags.toMutableSet()
        val body = res.text.replace("[MODE=STORE] ", "")
        val toks = body.split(Regex("""\s+"""))
            .map { it.trim('.', ',', '!', '?', ';', ':', '(', ')', '[', ']')
                .lowercase() }
            .filter { it.isNotEmpty() }
        val numberTok = Regex("""\d[\d,]*(?:\.\d+)?""")
        val content = toks.filter {
            !numberTok.matches(it) && it !in tables.CURRENCY_WORDS
        }
        val unknown = content.filter {
            it !in known && it.firstOrNull()?.isUpperCase() != true
        }
        val unknownRatio =
            if (content.isEmpty()) 0.0 else unknown.size.toDouble() / content.size
        val tokset = toks.toSet()
        if (toks.isEmpty()) flags.add("empty")
        if (tokset.any { it in tables.NEGATION }) flags.add("negation")
        if (tokset.any { it in tables.FUTURE }) flags.add("future")
        if (toks.size > 25) flags.add("long")
        if (Regex("""https?://|www\.""").containsMatchIn(res.original)) {
            flags.add("url")
        }
        val real = res.amounts.filter { a ->
            a.flags.none { it in setOf("phone_like", "id_like", "quantity") }
        }
        if (real.size > 1) flags.add("multi_amount")
        for (a in res.amounts) flags.addAll(a.flags)
        if (unknownRatio >= 0.6 && content.size >= 2) flags.add("unknown_high")
        if (tokset.any { it in cues }) flags.add("has_cue")
        if (tokset.any { it in accounts }) flags.add("account_cue")
        return res.copy(flags = flags, unknownRatio = unknownRatio,
            contentTokens = content)
    }
}
