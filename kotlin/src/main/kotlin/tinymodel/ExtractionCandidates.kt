package tinymodel

import java.math.BigDecimal

/** Numeric candidate classification for Extraction (extraction/__init__.py
 * _candidates + _word_number_value). Split out for the 400-line file cap. */
internal object ExtractionCandidates {
    private val DISCOUNT_CUES = setOf("discount", "char", "ছাড়", "ডিসকাউন্ট")
    private val TOTAL_CUES = setOf("mot", "total", "সর্বমোট", "মোট")
    private val PER_CUES = setOf("per", "proti", "each", "প্রতি")
    private val REFUND_CUES = setOf("refund", "ferot", "cashback",
        "ফেরত", "রিফান্ড", "ক্যাশব্যাক")

    fun inSpans(pos: Int, spans: List<IntRange>): Boolean =
        spans.any { pos in it }

    /** [dui, lakh, ponchash, hajar] -> 250000; null if not numeric. */
    fun wordNumberValue(words: List<String>): BigDecimal? {
        // pending: sare = +1/2 of following unit, paune = -1/4 of it.
        var total = BigDecimal.ZERO
        var current: BigDecimal? = null
        var pending = BigDecimal.ZERO
        for (w in words) {
            when {
                w == "sare" || w == "সাড়ে" -> pending = BigDecimal("0.5")
                w == "paune" || w == "পৌনে" -> pending = BigDecimal("-0.25")
                w in ExtractionNumbers.FRACTIONS ->
                    current = ExtractionNumbers.FRACTIONS[w]
                w in ExtractionNumbers.ONES -> {
                    var v = BigDecimal(ExtractionNumbers.ONES.getValue(w))
                    if (pending.signum() != 0 && v >= BigDecimal(100)) {
                        // attached sho/hajar/lakh compound
                        val unit = when {
                            v < BigDecimal(1000) -> 100
                            v < BigDecimal(100000) -> 1000
                            else -> 100000
                        }
                        v += pending * BigDecimal(unit)
                        pending = BigDecimal.ZERO
                    }
                    current = (current ?: BigDecimal.ZERO) + v
                }
                w in ExtractionNumbers.TENS -> current =
                    (current ?: BigDecimal.ZERO) +
                        BigDecimal(ExtractionNumbers.TENS.getValue(w))
                w in ExtractionNumbers.MULT -> {
                    var base = current ?: BigDecimal.ONE
                    base += pending
                    pending = BigDecimal.ZERO
                    val mult = ExtractionNumbers.MULT.getValue(w)
                    if (mult == 100) {
                        current = base * BigDecimal(100)
                    } else {
                        total += base * BigDecimal(mult)
                        current = null
                    }
                }
                else -> return null
            }
        }
        if (pending.signum() != 0 && current != null) current += pending
        return total + (current ?: BigDecimal.ZERO)
    }

    fun candidates(
        text: String, low: String, masked: List<IntRange>,
    ): List<NumberCandidate> {
        val toks = ExtractionNumbers.tokens(low)
        val tokStarts = toks.map { it.start }
        val words = toks.map { it.word }
        val out = mutableListOf<NumberCandidate>()

        fun classify(
            value0: BigDecimal, surface: String, span: IntRange, i: Int,
            basis0: String, sign0: String? = null, suffix: String = "",
        ): NumberCandidate {
            var value = value0
            var basis = basis0
            var sign = sign0
            val nxt = if (i + 1 < words.size) words[i + 1] else ""
            val prev = if (i > 0) words[i - 1] else ""
            val near = words.subList(maxOf(0, i - 3), i).toSet() +
                words.subList(i + 1, minOf(words.size, i + 4)).toSet()
            var kind = "amount"
            var role = "amount"
            var status = "resolved"
            var unit: String? = null
            var reason: String? = null
            val multWord = when {
                suffix in ExtractionNumbers.MULT -> suffix
                nxt in ExtractionNumbers.MULT -> nxt
                else -> ""
            }
            when {
                suffix in setOf("poisha", "পয়সা") ||
                    nxt in setOf("poisha", "পয়সা") -> {
                    // lone "50 poisha" is 0.5 taka, not 50
                    value = value.movePointLeft(2); basis = "poisha" // /100 exact
                }
                suffix == "%" || nxt in setOf("percent", "শতাংশ") -> {
                    kind = "percent"; role = "percent"
                }
                suffix in ExtractionNumbers.UNITS ||
                    nxt in ExtractionNumbers.UNITS -> {
                    unit = ExtractionNumbers.UNITS[suffix.ifEmpty { nxt }]
                    kind = "quantity"; role = "quantity"
                    val factor = ExtractionNumbers.UNIT_FACTOR[unit]
                    if (factor != null) {
                        value *= BigDecimal(factor.first); unit = factor.second
                    }
                }
                suffix == "k" -> { value *= BigDecimal(1000); basis = "k_suffix" }
                multWord.isNotEmpty() -> {
                    value *= BigDecimal(ExtractionNumbers.MULT.getValue(multWord))
                    basis = "multiplier_word"
                }
                suffix in ExtractionNumbers.CURRENCY ||
                    nxt in ExtractionNumbers.CURRENCY ||
                    prev in ExtractionNumbers.CURRENCY -> basis = "currency_marker"
                basis == "digit" && value.stripTrailingZeros().scale() <= 0 &&
                    value >= BigDecimal(1900) && value <= BigDecimal(2099) &&
                    surface.trim('-', '−').length == 4 -> {
                    kind = "unknown"; status = "ambiguous"
                    reason = "year_or_amount"
                }
                basis == "digit" &&
                    surface.count { it.isDigit() } >= 9 -> {
                    kind = "identifier"; status = "unresolved"
                    reason = "phone_or_account_number"
                }
            }
            if (kind == "amount") {
                if (near.any { it in DISCOUNT_CUES }) role = "discount"
                else if (near.any { it in REFUND_CUES }) role = "refund"
                if (prev in TOTAL_CUES || nxt in TOTAL_CUES) {
                    role = "total"
                } else if (prev in PER_CUES ||
                    (i >= 2 && words[i - 2] in PER_CUES) ||
                    nxt in setOf("kore", "করে") ||
                    (nxt in ExtractionNumbers.CURRENCY && i + 2 < words.size &&
                        words[i + 2] in setOf("kore", "করে", "each"))
                ) role = "unit_price"
            }
            if (sign == "negative" && kind == "amount") {
                status = "ambiguous"; reason = "explicit_negative"
            }
            if (span.first > 0 && text[span.first - 1] == '(' &&
                span.last + 1 < text.length && text[span.last + 1] == ')' &&
                kind == "amount"
            ) {
                sign = "parenthesised"; status = "ambiguous"
                reason = "parenthesised_amount"
            }
            return NumberCandidate(
                ExtractionNumbers.out(value), kind, role, status, basis,
                unit, sign ?: "positive", surface, span, reason, i,
            )
        }

        // digit forms (Bangla digits pre-translated 1:1, spans stay valid)
        for (m in ExtractionNumbers.NUM_RE.findAll(low)) {
            if (inSpans(m.range.first, masked)) continue
            val value = ExtractionNumbers.numValue(m.groupValues[3])
            val suffix = m.groupValues[4].lowercase()
            var tokI = tokStarts.count { it <= m.range.first } - 1
            tokI = minOf(tokI, toks.size - 1).coerceAtLeast(0)
            val surface = text.substring(m.range.first, m.range.last + 1)
            if (value == null || (suffix.isNotEmpty() &&
                    suffix !in ExtractionNumbers.UNITS &&
                    suffix !in ExtractionNumbers.CURRENCY &&
                    suffix !in ExtractionNumbers.MULT &&
                    suffix !in setOf("k", "%", "tay", "টায়", "টার", "am",
                        "pm", "poisha", "পয়সা"))
            ) {
                out.add(NumberCandidate(null, "unknown", "unknown",
                    "unresolved", "digit", null, "positive", surface,
                    m.range, "malformed_number", tokI))
                continue
            }
            val nxtTok = if (tokI + 1 < words.size) words[tokI + 1] else ""
            if (suffix in setOf("tay", "টায়", "টার", "am", "pm") ||
                nxtTok in setOf("tay", "টায়", "টার", "am", "pm")
            ) continue // clock time, not money or quantity
            val sign = if (m.groupValues[1].isNotEmpty()) "negative" else null
            val basis = if (m.groupValues[2].isNotEmpty()) {
                "currency_marker"
            } else "digit"
            val prevWord = if (tokI > 0) words[tokI - 1] else ""
            if (prevWord in ExtractionNumbers.FRACTIONAL_PREFIX) {
                // সাড়ে ৫০০ / sare 500: half of the digit's unit (TB-08).
                // Delta is in raw digit units; classify() then applies
                // any multiplier/k/poisha/unit scaling to the whole.
                val delta = ExtractionNumbers.fractionalPrefixDelta(
                    prevWord, value)
                var cand = classify(
                    if (delta != null) value + delta else value,
                    surface, m.range, tokI, basis, sign, suffix)
                if (delta == null && cand.status == "resolved") {
                    cand.status = "ambiguous"
                    cand.reason = "fractional_prefix_digit"
                }
                val span = toks[tokI - 1].start..m.range.last
                cand = cand.copy(
                    surface = text.substring(span.first, span.last + 1),
                    span = span)
                out.add(cand)
            } else {
                out.add(classify(value, surface, m.range, tokI, basis,
                    sign, suffix))
            }
        }
        // word-number sequences: only with multiplier/currency/unit anchor
        var i = 0
        while (i < toks.size) {
            if (words[i] !in ExtractionNumbers.NUM_WORDS ||
                inSpans(toks[i].start, masked)
            ) { i++; continue }
            var j = i
            while (j < toks.size && words[j] in ExtractionNumbers.NUM_WORDS) j++
            val seq = words.subList(i, j)
            val nxt = if (j < words.size) words[j] else ""
            val prev = if (i > 0) words[i - 1] else ""
            val anchored = seq.any {
                it in ExtractionNumbers.MULT &&
                    ExtractionNumbers.MULT.getValue(it) >= 1000
            } || nxt in ExtractionNumbers.CURRENCY ||
                nxt in ExtractionNumbers.UNITS ||
                prev in ExtractionNumbers.CURRENCY ||
                (seq.size >= 2 && seq.any { it in ExtractionNumbers.MULT })
            if (anchored && !(seq.size == 1 &&
                    seq[0] in ExtractionNumbers.MULT)
            ) {
                val value = wordNumberValue(seq)
                if (value != null) {
                    val span = toks[i].start until toks[j - 1].end
                    val cand = classify(value,
                        text.substring(span.first, span.last + 1), span,
                        j - 1, "number_words")
                    if (cand.basis == "number_words" &&
                        nxt !in ExtractionNumbers.CURRENCY &&
                        nxt !in ExtractionNumbers.UNITS
                    ) cand.basis = "multiplier_word"
                    out.add(cand)
                }
            }
            i = j
        }
        out.sortBy { it.span.first }
        // Ranges: "500-600 taka" asks, never picks. Date spans are masked,
        // so ISO dates do not fire; "500/-" has no second number.
        val rangeRe = Regex(
            """(?U)(?<!\d)(\d[\d,]*(?:\.\d+)?)\s*[-\u2013\u2014]\s*(\d[\d,]*(?:\.\d+)?)"""
        )
        for (m in rangeRe.findAll(low)) {
            if (inSpans(m.range.first, masked)) continue
            for (c in out) {
                // overlap, not containment: a সাড়ে ৫০০ candidate's span
                // starts at সাড়ে, before the range's first digit (TB-08)
                if (c.span.first <= m.range.last &&
                    m.range.first <= c.span.last &&
                    c.kind in setOf("amount", "quantity")
                ) {
                    c.status = "ambiguous"; c.reason = "amount_range"
                }
            }
        }
        // poisha: "450 taka 50 poisha" is one amount, not two.
        for (idx in 0 until out.size - 1) {
            val a = out[idx]
            val b = out[idx + 1]
            if (a.kind == "amount" && b.kind == "amount" &&
                b.basis == "poisha" && a.basis != "poisha" &&
                b.value != null && b.value!! < 1
            ) {
                a.value = ExtractionNumbers.out(
                    BigDecimal(a.value.toString()) +
                        BigDecimal(b.value.toString())
                )
                a.basis = "taka_poisha"
                b.kind = "poisha_part"; b.role = "poisha_part"
            }
        }
        // bare number beside a currency-marked amount: likely the quantity
        val marked = out.filter {
            it.kind == "amount" &&
                it.basis in setOf("currency_marker", "multiplier_word")
        }.map { it.tokIndex to it.value }
        if (marked.isNotEmpty()) {
            for (c in out) {
                if (c.kind == "amount" && c.basis == "digit" &&
                    c.status == "resolved" && marked.any { (t, v) ->
                        (c.tokIndex + 1 == t || c.tokIndex + 2 == t) &&
                            v != null && c.value != null && c.value!! < v
                    }
                ) {
                    c.kind = "quantity"; c.role = "quantity"; c.unit = "piece"
                    c.status = "ambiguous"; c.reason = "quantity_inferred"
                }
            }
        }
        return out
    }
}
