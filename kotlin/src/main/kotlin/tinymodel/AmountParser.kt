package tinymodel

import java.util.Locale

/**
 * Port of amount_parser.py: amount-word phrases -> digit tokens
 * (pachsho / 5sho / duihajar / arai hajar / sare tin hajar / পাঁচশো /
 * five hundred / 5k -> digits), plus amount-candidate extraction that
 * flags phone/range/negative/quantity instead of guessing.
 *
 * A bare number word converts only with a multiplier or a following
 * currency word, so quantities ("tin ta shirt") are not turned into
 * money. Normalisation never invents an amount.
 */
data class Amount(
    val value: Double,
    val raw: String,
    /** digit | word | digit_unit | k_suffix (Python emits "digit"). */
    val kind: String,
    val flags: MutableList<String> = mutableListOf(),
)

object AmountParser {
    private val units = NormalisationTables.UNITS
    private val multipliers = NormalisationTables.MULTIPLIERS
    private val currencyWords = NormalisationTables.CURRENCY_WORDS

    // Python: ^(\d+(?:\.\d+)?|unit|...)(multiplier|...)$ with alternatives
    // sorted by length descending so the longest unit/multiplier wins.
    private val compoundRe = Regex(
        """^(\d+(?:\.\d+)?|""" +
            units.keys.sortedByDescending { it.length }
                .joinToString("|") { Regex.escape(it) } +
            """)(""" +
            multipliers.keys.sortedByDescending { it.length }
                .joinToString("|") { Regex.escape(it) } +
            """)$"""
    )
    private val kRe = Regex("""(\d+(?:\.\d+)?)k""")
    private val numberRe = Regex("""\d[\d,]*(?:\.\d+)?""")
    private val rangeRe = Regex("""\d\s*[-–]\s*\d""")
    private val slashRe = Regex("""\d\s*/[-=]""")
    private val negativeRe = Regex("""(?<![\w])-\s*\d""")
    private val phoneRe = Regex("""01[3-9]\d{8}""")
    private val quantityTailRe = Regex(
        """\s*(kg|g|gm|gram|km|litre|ltr|ta|ti|piece|pcs|dozen|packet|carton|bosta)\b"""
    )

    /** Python _fmt: int when integral, else %g (6 significant digits). */
    internal fun fmt(v: Double): String =
        if (v == v.toLong().toDouble() && v.isFinite()) v.toLong().toString()
        else String.format(Locale.US, "%g", v)

    private fun stripPunct(tok: String): String =
        tok.lowercase().trim('.', ',', '!', '?')

    /** Replace amount-word phrases with digit tokens. Returns new tokens. */
    fun amountPhrases(tokens: List<String>, transforms: MutableList<String>): List<String> {
        val out = mutableListOf<String>()
        var i = 0
        val n = tokens.size
        while (i < n) {
            val tok = tokens[i]
            val low = stripPunct(tok)
            // 5k / 1.5k (not 5kg)
            val km = kRe.matchEntire(low)
            if (km != null) {
                out.add(fmt(km.groupValues[1].toDouble() * 1000))
                transforms.add("$tok->amount")
                i++
                continue
            }
            // compound token pachsho / 5sho / পাঁচশো
            val cm = compoundRe.matchEntire(low)
            if (cm != null) {
                val base = if (cm.groupValues[1][0].isDigit())
                    cm.groupValues[1].toDouble() else units.getValue(cm.groupValues[1])
                var total = base * multipliers.getValue(cm.groupValues[2])
                var last = total
                var j = i + 1
                while (j < n) { // charsho ponchash taka = 450 (descending only)
                    val w = stripPunct(tokens[j])
                    val mm = compoundRe.matchEntire(w)
                    if (mm != null) {
                        val b = if (mm.groupValues[1][0].isDigit())
                            mm.groupValues[1].toDouble() else units.getValue(mm.groupValues[1])
                        val comp = b * multipliers.getValue(mm.groupValues[2])
                        if (comp >= last) break
                        total += comp; last = comp; j++
                    } else if (w in units && j + 1 < n &&
                        stripPunct(tokens[j + 1]) in multipliers.keys + currencyWords
                    ) {
                        val nxt = stripPunct(tokens[j + 1])
                        val comp = units.getValue(w) * (multipliers[nxt] ?: 1.0)
                        if (comp >= last) break
                        total += comp; last = comp
                        j += if (nxt in multipliers) 2 else 1
                        if (nxt in currencyWords) break
                    } else break
                }
                out.add(fmt(total))
                transforms.add(tokens.subList(i, j).joinToString(" ") + "->amount")
                i = j
                continue
            }
            // phrase: [sare|paune] (unit|fraction) multiplier [unit multiplier]*
            var j = i
            var total = 0.0
            var usedMult = false
            var ok = false
            var signHalf = 0.0
            if (low in NormalisationTables.HALF_PREFIX && j + 1 < n) {
                signHalf = 0.5; j++
            } else if (low in NormalisationTables.QUARTER_LESS && j + 1 < n) {
                signHalf = -0.25; j++
            }
            while (j < n) {
                val w = stripPunct(tokens[j])
                val nxt = if (j + 1 < n) stripPunct(tokens[j + 1]) else null
                when {
                    w in NormalisationTables.FRACTION_PREFIX && nxt != null &&
                        nxt in multipliers -> {
                        total += NormalisationTables.FRACTION_PREFIX.getValue(w) *
                            multipliers.getValue(nxt)
                        usedMult = true; ok = true; j += 2
                    }
                    w in units && nxt != null && nxt in multipliers -> {
                        total += (units.getValue(w) + signHalf) *
                            multipliers.getValue(nxt)
                        signHalf = 0.0; usedMult = true; ok = true; j += 2
                    }
                    ok && compoundRe.matchEntire(w) != null -> {
                        val mm = compoundRe.matchEntire(w)!!
                        val b = if (mm.groupValues[1][0].isDigit())
                            mm.groupValues[1].toDouble() else units.getValue(mm.groupValues[1])
                        val comp = b * multipliers.getValue(mm.groupValues[2])
                        if (comp >= total) break
                        total += comp; j++
                    }
                    w in units && ok && nxt != null && nxt in currencyWords -> {
                        total += units.getValue(w)
                        j++
                        break
                    }
                    else -> break
                }
            }
            if (ok && usedMult) {
                out.add(fmt(total))
                transforms.add(tokens.subList(i, j).joinToString(" ") + "->amount")
                i = j
                continue
            }
            // bare unit + currency: pach taka -> 5 taka
            if (low in units && i + 1 < n &&
                stripPunct(tokens[i + 1]) in currencyWords
            ) {
                out.add(fmt(units.getValue(low)))
                transforms.add("$tok->amount")
                i++
                continue
            }
            out.add(tok)
            i++
        }
        return out
    }

    /**
     * Amount candidates in normalised text. Flags, never guesses:
     * phone-like / range / negative numbers are flagged, not chosen.
     * Range/negative are detected on [original] (pre-normalisation).
     */
    fun parseAmounts(normalised: String, original: String = ""): List<Amount> {
        val amounts = mutableListOf<Amount>()
        val flags = mutableListOf<String>()
        val src = original.ifEmpty { normalised }
        if (rangeRe.containsMatchIn(src) && !slashRe.containsMatchIn(src)) {
            flags.add("range")
        }
        if (negativeRe.containsMatchIn(src)) flags.add("negative")
        for (m in numberRe.findAll(normalised)) {
            val raw = m.value
            val digits = raw.replace(",", "").replace(".", "")
            val aflags = mutableListOf<String>()
            when {
                phoneRe.matchEntire(digits) != null -> aflags.add("phone_like")
                digits.length >= 10 -> aflags.add("id_like")
                "." in raw && raw.split(".")[1].length == 3 && "," !in raw ->
                    aflags.add("decimal_or_thousands_ambiguous")
            }
            val tail = normalised.substring(
                m.range.last + 1, minOf(normalised.length, m.range.last + 13)
            ).lowercase()
            if (quantityTailRe.matchAt(tail, 0) != null) aflags.add("quantity")
            amounts.add(Amount(raw.replace(",", "").toDouble(), raw, "digit", aflags))
        }
        for (f in flags) for (a in amounts) if (f !in a.flags) a.flags.add(f)
        return amounts
    }
}
