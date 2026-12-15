package tinymodel

import java.math.BigDecimal

/**
 * Port of extraction/numbers.py: number-word tables and numeric helpers.
 * Values are BigDecimal internally (Python Decimal); exposed as Double,
 * integral values exact within Double range (Python int/float equivalent).
 */
internal object ExtractionNumbers {
    val BN_DIGITS: Map<Char, Char> =
        "০১২৩৪৫৬৭৮৯".mapIndexed { i, c -> c to ('0' + i) }.toMap()

    val ONES: Map<String, Int> = buildMap {
        val groups = listOf(
            "zero one two three four five six seven eight nine ten eleven " +
                "twelve thirteen fourteen fifteen sixteen seventeen " +
                "eighteen nineteen",
            "shunno ek dui tin char pach choy sat att noy dosh egaro baro " +
                "tero chouddo ponero sholo shotero atharo unish",
            "শূন্য এক দুই তিন চার পাঁচ ছয় সাত আট নয় দশ এগারো বারো তেরো " +
                "চৌদ্দ পনেরো ষোল সতেরো আঠারো উনিশ",
        )
        for (g in groups) g.split(' ').forEachIndexed { i, w -> put(w, i) }
        put("panch", 5); put("dash", 10) // spelling variants
        // Attached compounds: eksho=100, duihajar=2000, পাঁচশো=500.
        val stems = listOf(
            "ek" to 1, "dui" to 2, "tin" to 3, "char" to 4, "pach" to 5,
            "panch" to 5, "choy" to 6, "chhoy" to 6, "sat" to 7,
            "shat" to 7, "att" to 8, "aat" to 8, "noy" to 9, "dosh" to 10,
            "এক" to 1, "দুই" to 2, "তিন" to 3, "চার" to 4, "পাঁচ" to 5,
            "ছয়" to 6, "সাত" to 7, "আট" to 8, "নয়" to 9, "দশ" to 10,
        )
        val mults = listOf(
            "sho" to 100, "hajar" to 1000, "lakh" to 100000,
            "শো" to 100, "হাজার" to 1000, "লাখ" to 100000,
        )
        for ((stem, unit) in stems) for ((mw, mult) in mults) {
            // only same-script compounds are real spellings
            if (stem.all { it.code < 128 } == mw.all { it.code < 128 }) {
                put(stem + mw, unit * mult)
            }
        }
    }

    val TENS: Map<String, Int> = buildMap {
        val groups = listOf(
            "twenty thirty forty fifty sixty seventy eighty ninety",
            "bish trish challish ponchash shat shottor ashi nobboi",
            "বিশ ত্রিশ চল্লিশ পঞ্চাশ ষাট সত্তর আশি নব্বই",
        )
        for (g in groups) {
            g.split(' ').forEachIndexed { i, w -> put(w, 20 + i * 10) }
        }
    }

    val MULT: Map<String, Int> = mapOf(
        "hundred" to 100, "sho" to 100, "shoto" to 100, "শত" to 100,
        "শো" to 100, "thousand" to 1000, "hajar" to 1000, "hazar" to 1000,
        "হাজার" to 1000, "lakh" to 100000, "lac" to 100000, "লাখ" to 100000,
        "লক্ষ" to 100000, "crore" to 10000000, "koti" to 10000000,
        "কোটি" to 10000000, "million" to 1000000,
    )
    val FRACTIONS: Map<String, BigDecimal> = mapOf(
        "der" to BigDecimal("1.5"), "দেড়" to BigDecimal("1.5"),
        "arai" to BigDecimal("2.5"), "আড়াই" to BigDecimal("2.5"),
        "ordhek" to BigDecimal("0.5"), "অর্ধেক" to BigDecimal("0.5"),
        "half" to BigDecimal("0.5"),
    )
    val NUM_WORDS: Set<String> = ONES.keys + TENS.keys + MULT.keys +
        FRACTIONS.keys + setOf("sare", "সাড়ে", "paune", "পৌনে")
    val CURRENCY: Set<String> = setOf(
        "taka", "tk", "takay", "takar", "bdt", "টাকা", "টাকায়", "টাকার",
        "৳", "poisha", "পয়সা", // poisha anchors word numbers; value /100
    )
    val UNITS: Map<String, String> = mapOf(
        "ta" to "piece", "ti" to "piece", "টা" to "piece", "টি" to "piece",
        "pcs" to "piece", "pc" to "piece", "piece" to "piece",
        "pieces" to "piece", "kg" to "kg", "kilo" to "kg", "কেজি" to "kg",
        "gram" to "g", "gm" to "g", "গ্রাম" to "g", "litre" to "litre",
        "liter" to "litre", "লিটার" to "litre", "ml" to "ml",
        "dozen" to "dozen", "ডজন" to "dozen", "packet" to "packet",
        "প্যাকেট" to "packet", "bottle" to "bottle", "box" to "box",
        "set" to "set", "jora" to "pair", "জোড়া" to "pair",
        "hali" to "hali", "হালি" to "hali",
    )
    /** quantity conversion to a base unit where the factor is exact */
    val UNIT_FACTOR: Map<String, Pair<Int, String>> = mapOf(
        "dozen" to (12 to "piece"), "pair" to (2 to "piece"),
        "hali" to (4 to "piece"),
    )

    // (?U): Unicode \s/\w/\d like Python. Leading-decimal alternative:
    // ".5 kg" is 0.5, not 5.
    val TOKEN_RE = Regex(
        """(?U)\d(?:[\d,]*\d)?(?:\.\d+)?|\.\d+|[^\s,.;:!?()\[\]{}'"\/]+"""
    )
    val NUM_RE = Regex(
        """(?U)(?<![\w০-৯.])([-−])?(?:(৳)\s*)?""" +
            """(\d(?:[\d,]*\d)?(?:\.\d+)?|\.\d+)""" +
            """([a-zA-Z\u0980-\u09FF%]+)?"""
    )

    data class Tok(val word: String, val start: Int, val end: Int)

    fun tokens(text: String): List<Tok> =
        TOKEN_RE.findAll(text).map { Tok(it.value, it.range.first, it.range.last + 1) }
            .toList()

    /** '1,00,000' / '100,000' / '450.50' -> BigDecimal; null if malformed. */
    fun numValue(raw: String): BigDecimal? {
        if (raw.count { it == '.' } > 1) return null
        if (raw.count { it.isDigit() } > 18) return null // identifier-length
        val intpart = raw.split('.')[0]
        if (',' in intpart) {
            val groups = intpart.split(',')
            val western = groups.drop(1).all { it.length == 3 } &&
                groups[0].length in 1..3
            val indian = groups.last().length == 3 &&
                groups.subList(1, groups.size - 1).all { it.length == 2 } &&
                groups[0].length in 1..2
            if (!western && !indian) return null
        }
        return try {
            BigDecimal(raw.replace(",", ""))
        } catch (e: NumberFormatException) {
            null
        }
    }

    /** Decimal -> Double (Python int-when-integral else float). */
    fun out(d: BigDecimal): Double = d.toDouble()

    /** Python str.isalpha: L* categories only (Bangla vowel signs are
     * Mc/Mn and make isalpha() False -- pinned by differential test). */
    fun isAlpha(s: String): Boolean = s.isNotEmpty() && s.all { ch ->
        val type = Character.getType(ch)
        type == Character.UPPERCASE_LETTER.toInt() ||
            type == Character.LOWERCASE_LETTER.toInt() ||
            type == Character.TITLECASE_LETTER.toInt() ||
            type == Character.MODIFIER_LETTER.toInt() ||
            type == Character.OTHER_LETTER.toInt()
    }

    /** Python str.title() for already-lowercased tokens. */
    fun title(s: String): String =
        if (s.isEmpty()) s else s[0].uppercaseChar() + s.substring(1)
}
