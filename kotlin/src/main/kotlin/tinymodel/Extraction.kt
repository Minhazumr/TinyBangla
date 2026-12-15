package tinymodel

import java.math.BigDecimal

/**
 * Port of extraction/__init__.py: deterministic slot extraction.
 * The classifier predicts intent/category; it never invents money.
 * Statuses resolved/ambiguous/unresolved/unseen/none make callers ask
 * instead of guessing. Spans are Kotlin inclusive ranges over UTF-16
 * indices (Python: [start, end) code-point spans; identical for BMP
 * Bangla/Latin text, end = span.last + 1).
 */
data class NumberCandidate(
    var value: Double?,
    var kind: String, // amount | quantity | percent | identifier | unknown | poisha_part
    var role: String,
    var status: String, // resolved | ambiguous | unresolved
    var basis: String,
    var unit: String? = null,
    var sign: String = "positive",
    val surface: String,
    val span: IntRange,
    var reason: String? = null,
    internal var tokIndex: Int = 0,
)

data class AmountSlot(
    var value: Double? = null,
    val currency: String = "BDT",
    var status: String = "none",
    var role: String? = null,
    var sign: String? = null,
    var direction: String? = null,
    var candidates: List<Double?> = emptyList(),
    var reason: String? = null,
    var derivedTotal: Double? = null,
)

data class QuantitySlot(
    val value: Double?, val unit: String?, val status: String,
    val surface: String?, val reason: String?,
    val candidates: List<Double?> = emptyList(),
)

data class ExtractionResult(
    val text: String,
    val mode: String?,
    val amount: AmountSlot,
    val amounts: List<NumberCandidate>,
    val quantity: QuantitySlot?,
    val quantities: List<NumberCandidate>,
    val numbers: List<NumberCandidate>,
    val date: DateEntry,
    val dates: List<DateEntry>,
    val person: Entity,
    val account: Entity,
    val brand: BrandEntity,
    val needsConfirmation: List<String>,
)

object Extraction {
    private val PHONE_RE = Regex("""(?U)(?:\+?880|0)1[3-9]\d{8}\b""")
    private val TIME_RE = Regex("""(?U)\b\d{1,2}:\d{2}\b""")
    private val REFUND_CUES = setOf("refund", "ferot", "cashback",
        "ফেরত", "রিফান্ড", "ক্যাশব্যাক")
    private val IN_CUES = setOf("pelam", "peyechi", "received", "got",
        "elo", "পেলাম", "পেয়েছি", "এলো")
    private val OUT_CUES = setOf("dilam", "diyechi", "gave", "paid",
        "দিলাম", "দিয়েছি")
            
    /**
     * Extract structured slots from one transaction utterance.
     * [referenceDate] is required to resolve relative dates (without it
     * they stay unresolved, offset still given). [mode] is accepted for
     * caller symmetry; rules are currently mode-independent.
     * [lexicon] injects brand entries; null = Python no-lexicon fallback.
     * Input is NFC-normalised first (TB-08); the returned text, spans
     * and surfaces all refer to that normalised form.
     */
    fun extract(
        text: String,
        referenceDate: SimpleDate? = null,
        mode: String? = null,
        lexicon: BrandLexicon? = null,
    ): ExtractionResult {
        require(mode in setOf(null, "personal", "store")) {
            "mode must be null/'personal'/'store', got $mode"
        }
        val srcText = ExtractionNumbers.nfc(text)
        val translated = srcText.map {
            ExtractionNumbers.BN_DIGITS[it] ?: it
        }.joinToString("")
        // Length-preserving lower: String.lowercase() can change length
        // (İ -> i̇), which shifted every span/surface after it in Python.
        val low = translated.map { it.lowercaseChar() }.joinToString("")
        val (dates, dateSpans) =
            ExtractionDates.extractDates(srcText, low, referenceDate)
        val masked = dateSpans.toMutableList()
        masked += PHONE_RE.findAll(low).map { it.range }
        masked += TIME_RE.findAll(low).map { it.range }
        val numbers = ExtractionCandidates.candidates(srcText, low, masked)
        val words = ExtractionNumbers.tokens(low).map { it.word }.toSet()

        val amounts = numbers.filter { it.kind == "amount" }
        val quantities = numbers.filter { it.kind == "quantity" }
        val quantity: QuantitySlot? = when {
            quantities.size == 1 -> quantities[0].let {
                QuantitySlot(it.value, it.unit, it.status, it.surface,
                    it.reason)
            }
            quantities.size > 1 -> QuantitySlot(null, null, "ambiguous",
                null, "multiple_quantities",
                quantities.map { it.value })
            else -> null
        }

        val amount = AmountSlot()
        val unitPrices = amounts.filter { it.role == "unit_price" }
        val totals = amounts.filter { it.role == "total" }
        if (unitPrices.isNotEmpty() && quantity?.value != null) {
            amount.derivedTotal = ExtractionNumbers.out(
                BigDecimal(unitPrices[0].value.toString()) *
                    BigDecimal(quantity.value.toString())
            )
        }
        when {
            amounts.size == 1 && unitPrices.isEmpty() -> {
                val c = amounts[0]
                amount.value = c.value; amount.status = c.status
                amount.role = c.role; amount.sign = c.sign
                amount.reason = c.reason
            }
            totals.size == 1 && amounts.all {
                it.role in setOf("total", "unit_price", "discount")
            } -> {
                val c = totals[0]
                amount.value = c.value; amount.status = "resolved"
                amount.role = "total"; amount.sign = c.sign
                if (amount.derivedTotal != null &&
                    amount.derivedTotal != c.value
                ) {
                    amount.status = "ambiguous"
                    amount.reason = "unit_total_mismatch"
                    amount.candidates = listOf(c.value, amount.derivedTotal)
                }
            }
            amounts.isNotEmpty() -> {
                amount.status = "ambiguous"
                amount.reason = "multiple_amounts"
                amount.candidates = amounts.map { it.value }
                amount.sign = amounts[0].sign
                if (unitPrices.isNotEmpty() && amounts.size == 1) {
                    amount.reason = "unit_price_only"
                    amount.role = "unit_price"
                }
            }
        }

        // refund / negative direction: never auto-record a signed entry
        if (words.any { it in REFUND_CUES } && amounts.isNotEmpty()) {
            when {
                words.any { it in IN_CUES } &&
                    words.none { it in OUT_CUES } -> amount.direction = "in"
                words.any { it in OUT_CUES } &&
                    words.none { it in IN_CUES } -> amount.direction = "out"
                else -> {
                    amount.direction = "unknown"
                    if (amount.status == "resolved") amount.status = "ambiguous"
                    amount.reason = amount.reason ?: "refund_direction"
                }
            }
            if (amount.sign == "negative") {
                amount.status = "ambiguous"
                amount.reason = "negative_refund"
            }
        }

        val person = ExtractionEntities.extractPerson(srcText, low)
        val account = ExtractionEntities.extractAccount(srcText, low)
        val brand = ExtractionEntities.extractBrand(srcText, low, person, lexicon)
        val dateOut = when {
            dates.size == 1 -> dates[0]
            dates.isNotEmpty() -> DateEntry(null, "ambiguous", "multiple",
                null, null, null, dates.map { it.iso },
                "multiple_dates")
            else -> DateEntry(null, "none", null, null, null, null)
        }

        val needs = mutableListOf<String>()
        needs += numbers.mapNotNull { it.reason }
            .filter { it in setOf("malformed_number", "amount_range") }
        val slots = listOf(
            "amount" to (amount.status to amount.reason),
            "quantity" to ((quantity?.status ?: "") to quantity?.reason),
            "date" to (dateOut.status to dateOut.reason),
            "person" to (person.status to person.reason),
            "account" to (account.status to account.reason),
            "brand" to (brand.status to brand.reason),
        )
        for ((label, slot) in slots) {
            if (slot.first in setOf("ambiguous", "unresolved", "unseen")) {
                needs.add(slot.second ?: "${label}_${slot.first}")
            }
        }
        return ExtractionResult(
            srcText, mode, amount, amounts, quantity, quantities, numbers,
            dateOut, dates, person, account, brand, needs.distinct(),
        )
    }
}
