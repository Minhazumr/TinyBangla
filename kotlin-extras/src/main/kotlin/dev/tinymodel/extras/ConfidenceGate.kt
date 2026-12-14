package dev.tinymodel.extras

import java.text.Normalizer

/**
 * Confidence + ambiguity gate. Missing-information checks run BEFORE
 * confidence: a confident guess on a form that lacks direction/purpose
 * is still a guess (dev slice A4 `baki 80 taka` scored ~0.97 for `due`,
 * yet due-created vs due-repaid are opposite ledger directions — the
 * gate asks instead of flipping the books). Bare person+amount and
 * bare item+amount likewise ask. Thresholds are defaults, not calibrated
 * claims; tune per mode after real calibration. Mirrors tests/reference/gate.py.
 */
enum class GateDecision { AUTO_RECORD, CONFIRM, ASK }

data class GateThresholds(
    val auto: Double = ConfidenceGate.AUTO_THRESHOLD,
    val confirm: Double = ConfidenceGate.CONFIRM_THRESHOLD,
    val autoMargin: Double = ConfidenceGate.AUTO_MARGIN,
) {
    init {
        require(confirm in 0.0..1.0 && auto in confirm..1.0 &&
            autoMargin in 0.0..1.0) { "invalid gate thresholds" }
    }
}

data class GateInput(
    val text: String,
    val mode: Mode = Mode.PERSONAL,
    val intent: String? = null,
    val categoryId: String? = null,      // canonical cat.* or null
    val confidence: Double = 0.0,
    val margin: Double? = null,          // top1 - top2, if known
    val amountPresent: Boolean = false,
    val person: String? = null,
    val item: String? = null,
)

data class GateResult(
    val decision: GateDecision,
    val reasons: List<String>,
    val questionKey: String? = null,     // e.g. "baki_direction"
    val options: List<String> = emptyList(),
)

object ConfidenceGate {
    const val AUTO_THRESHOLD = 0.90     // >= : may auto-record if unambiguous
    const val CONFIRM_THRESHOLD = 0.55  // >= : confirm card; below: ask
    const val AUTO_MARGIN = 0.20        // top1-top2 margin needed to auto-record

    private val CURRENCY = setOf("taka", "tk", "bdt", "টাকা", "টাকার", "৳",
        "rs", "rupees")
    private val CUES = setOf(
        "bought", "buy", "spent", "spend", "paid", "pay", "kinlam",
        "kinlen", "kina", "kena", "khoroch", "khorochholo", "laglo",
        "কিনলাম", "কেনা", "খরচ", "লাগলো", "দিলাম", "দিলেন",
        "sold", "sell", "bikri", "bikroy", "received", "receive", "pelam",
        "pelo", "elo", "income", "salary", "beton", "বিক্রি", "পেলাম",
        "এলো", "বেতন",
        "sent", "send", "pathalam", "pathao", "pathiye", "gave", "give",
        "transfer", "পাঠালাম", "পাঠাও", "পাঠিয়ে",
        "joma", "porishodh", "cleared", "repaid", "settled", "dilo",
        "জমা", "পরিশোধ", "দিলো", "শোধ",
        "balance", "koto", "কত", "ব্যালেন্স",
        "ferot", "return", "returned", "stock", "shesh", "শেষ", "ফেরত")
    private val BAKI = setOf("baki", "বাকি", "বাকী", "due", "credit",
        "udhar", "ধার", "উধার")
    private val BAKI_DIRECTION = setOf("joma", "porishodh", "cleared",
        "repaid", "settled", "dilo", "dilam", "paid", "received", "pelam",
        "জমা", "পরিশোধ", "দিলো", "দিলাম", "শোধ", "নিলো", "nilo", "nilam",
        "নিলাম", "rekhe", "রেখে")
    private val KIN = setOf("baba", "abbu", "ammu", "ma", "mom", "mother",
        "father", "vai", "bhai", "bon", "sister", "brother", "wife",
        "husband", "বাবা", "আব্বু", "আম্মু", "মা", "ভাই", "বোন")
    private val ACCOUNTS = setOf("bkash", "nagad", "rocket", "bank",
        "cash", "বিকাশ", "নগদ", "রকেট", "ব্যাংক", "ক্যাশ")
    private val QUERY_INTENTS = setOf("query", "balance_query",
        "spending_query")
    private val BN_DIGITS = "০১২৩৪৫৬৭৮৯"

    private fun contentTokens(text: String): List<String> {
        var t = Normalizer.normalize(text, Normalizer.Form.NFKC).lowercase()
        for (d in BN_DIGITS.indices) t = t.replace(BN_DIGITS[d], '0' + d)
        val sb = StringBuilder()
        var i = 0
        while (i < t.length) {
            val cp = t.codePointAt(i)
            val type = Character.getType(cp)
            val keep = type in intArrayOf(
                Character.UPPERCASE_LETTER.toInt(),
                Character.LOWERCASE_LETTER.toInt(),
                Character.TITLECASE_LETTER.toInt(),
                Character.MODIFIER_LETTER.toInt(),
                Character.OTHER_LETTER.toInt(),
                Character.NON_SPACING_MARK.toInt(),
                Character.COMBINING_SPACING_MARK.toInt(),
                Character.ENCLOSING_MARK.toInt(),
                Character.DECIMAL_DIGIT_NUMBER.toInt(),
                Character.LETTER_NUMBER.toInt(),
                Character.OTHER_NUMBER.toInt())
            if (keep) sb.appendCodePoint(cp) else sb.append(' ')
            i += Character.charCount(cp)
        }
        return sb.toString().split(Regex("\\s+")).filter {
            it.isNotEmpty() && it !in CURRENCY &&
                !Regex("[0-9][0-9,]*").matches(it)
        }
    }

    fun evaluate(input: GateInput,
            thresholds: GateThresholds = GateThresholds()): GateResult {
        val toks = contentTokens(input.text)
        val tokset = toks.toSet()
        val bare = input.amountPresent && tokset.intersect(CUES).isEmpty() &&
            toks.size <= 3

        // 1. Ambiguity / missing information — overrides any confidence.
        if (tokset.intersect(BAKI).isNotEmpty() &&
            tokset.intersect(BAKI_DIRECTION).isEmpty())
            return GateResult(GateDecision.ASK, listOf("baki_no_direction"),
                "baki_direction", listOf("due_created", "due_repaid"))
        if (bare && toks.isEmpty())
            return GateResult(GateDecision.ASK, listOf("amount_only"),
                "amount_direction", listOf("expense", "income", "transfer"))
        if (bare && ACCOUNTS.containsAll(tokset))
            return GateResult(GateDecision.ASK,
                listOf("account_amount_only"), "amount_direction",
                listOf("balance_query", "money_in", "money_out"))
        val personBare = bare && (input.person != null ||
            tokset.intersect(KIN).isNotEmpty() ||
            (toks.size == 1 && input.item == null &&
                input.categoryId == null))
        if (personBare)
            return GateResult(GateDecision.ASK,
                listOf("bare_person_amount"), "person_direction",
                listOf("sent_to", "received_from", "paid_for"))
        if (bare && (input.item != null || input.categoryId != null ||
                toks.isNotEmpty()))
            return GateResult(GateDecision.ASK,
                listOf("bare_item_amount"), "item_direction",
                if (input.mode == Mode.STORE)
                    listOf("sold", "bought", "returned", "stock_out")
                else listOf("bought", "sold_or_received"))
        if (input.amountPresent && tokset.isNotEmpty() &&
            setOf("paid", "pay", "dilam", "দিলাম").containsAll(tokset))
            return GateResult(GateDecision.ASK, listOf("purpose_missing"),
                "purpose")
        if (input.intent != null && input.intent !in QUERY_INTENTS &&
            !input.amountPresent)
            return GateResult(GateDecision.ASK, listOf("amount_missing"),
                "amount")
        if (input.categoryId != null &&
            !Regex("cat\\.[a-z][a-z0-9_]*").matches(input.categoryId))
            return GateResult(GateDecision.ASK,
                listOf("non_canonical_category"), "category_proposal")

        // 2. Confidence / margin thresholds (fail closed on bad values).
        val conf = input.confidence
        if (conf.isNaN() || conf !in 0.0..1.0)
            return GateResult(GateDecision.ASK,
                listOf("invalid_confidence"), "manual_entry")
        if (conf < thresholds.confirm)
            return GateResult(GateDecision.ASK, listOf("low_confidence"),
                "manual_entry")
        if (conf < thresholds.auto)
            return GateResult(GateDecision.CONFIRM,
                listOf("below_auto_threshold"))
        if (input.margin != null && input.margin < thresholds.autoMargin)
            return GateResult(GateDecision.CONFIRM, listOf("low_margin"))
        return GateResult(GateDecision.AUTO_RECORD,
            listOf("confident_and_unambiguous"))
    }
}
