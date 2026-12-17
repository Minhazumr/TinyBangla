package tinymodel

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min

/**
 * Port of calibration.py: calibration metrics + abstention state machine.
 *
 * Confidence definition (the one TinyModel emits): softmax(joint / T)[best]
 * over compatible pairs. Thresholds fitted on any other score do not
 * transfer. Defaults are the legacy gate values, not calibrated claims;
 * refit on consented real data before shipping any threshold claim.
 *
 * Invalid inputs throw IllegalArgumentException (Python ValueError):
 * NaN/out-of-range confidence must never fall through to "understood".
 */
object Calibration {
    val STATES = listOf("understood", "partial", "ambiguous", "unknown", "clarify")

    private fun checkProb(value: Double, name: String): Double {
        require(value.isFinite() && value in 0.0..1.0) {
            "$name must be finite and in [0, 1], got $value"
        }
        return value
    }

    private fun pairs(
        conf: List<Double>, correct: List<Int>, allowEmpty: Boolean = false,
    ): List<Pair<Double, Int>> {
        require(conf.size == correct.size) {
            "conf/correct length mismatch: ${conf.size} != ${correct.size}"
        }
        require(allowEmpty || conf.isNotEmpty()) { "conf/correct must be non-empty" }
        return conf.zip(correct).map { (c, y) ->
            require(y == 0 || y == 1) { "correct must be 0/1, got $y" }
            checkProb(c, "confidence") to y
        }
    }

    private fun checkBins(bins: Int): Int {
        require(bins >= 1) { "bins must be a positive int, got $bins" }
        return bins
    }

    /** Expected calibration error. Empty input -> NaN (as Python). */
    fun ece(
        conf: List<Double>, correct: List<Int>, bins: Int = 10,
        equalMass: Boolean = false,
    ): Double {
        checkBins(bins)
        val sorted = pairs(conf, correct, allowEmpty = true)
            .sortedWith(compareBy({ it.first }, { it.second }))
        val n = sorted.size
        if (n == 0) return Double.NaN
        val groups: List<List<Pair<Double, Int>>> = if (equalMass) {
            (0 until bins).map { b -> sorted.subList(b * n / bins, (b + 1) * n / bins) }
        } else {
            val g = List(bins) { mutableListOf<Pair<Double, Int>>() }
            for (p in sorted) g[min(bins - 1, (p.first * bins).toInt())].add(p)
            g
        }
        return groups.filter { it.isNotEmpty() }.sumOf { g ->
            g.size.toDouble() / n * abs(
                g.sumOf { it.second }.toDouble() / g.size -
                    g.sumOf { it.first } / g.size
            )
        }
    }

    data class ReliabilityRow(
        val binLo: Double, val binHi: Double, val n: Int,
        val meanConf: Double?, val accuracy: Double?,
    )

    fun reliability(
        conf: List<Double>, correct: List<Int>, bins: Int = 10,
    ): List<ReliabilityRow> {
        checkBins(bins)
        val groups = List(bins) { mutableListOf<Pair<Double, Int>>() }
        for (p in pairs(conf, correct, allowEmpty = true)) {
            groups[min(bins - 1, (p.first * bins).toInt())].add(p)
        }
        return groups.mapIndexed { b, g ->
            ReliabilityRow(
                b.toDouble() / bins, (b + 1).toDouble() / bins, g.size,
                if (g.isEmpty()) null else g.sumOf { it.first } / g.size,
                if (g.isEmpty()) null
                else g.sumOf { it.second }.toDouble() / g.size,
            )
        }
    }

    fun brier(conf: List<Double>, correct: List<Int>): Double {
        val ps = pairs(conf, correct)
        return ps.sumOf { (c, y) -> (c - y) * (c - y) } / ps.size
    }

    fun nll(conf: List<Double>, correct: List<Int>, eps: Double = 1e-12): Double {
        val ps = pairs(conf, correct)
        return -ps.sumOf { (c, y) ->
            y * ln(max(c, eps)) + (1 - y) * ln(max(1 - c, eps))
        } / ps.size
    }

    data class PrecisionCoverage(
        val threshold: Double, val coverage: Double, val precision: Double?,
    )

    /** For each threshold: coverage/precision on conf >= thr. */
    fun precisionCoverage(
        conf: List<Double>, correct: List<Int>, thresholds: List<Double>,
    ): List<PrecisionCoverage> {
        val ps = pairs(conf, correct)
        return thresholds.map { thr ->
            checkProb(thr, "threshold")
            val sel = ps.filter { it.first >= thr }.map { it.second }
            PrecisionCoverage(
                thr, sel.size.toDouble() / ps.size,
                if (sel.isEmpty()) null else sel.sum().toDouble() / sel.size,
            )
        }
    }

    /** Max coverage (by confidence ranking) with precision >= target. */
    fun coverageAtPrecision(
        conf: List<Double>, correct: List<Int>, target: Double,
    ): Double {
        checkProb(target, "target")
        val order = pairs(conf, correct, allowEmpty = true)
            .sortedWith(compareByDescending<Pair<Double, Int>> { it.first }
                .thenByDescending { it.second })
        var hits = 0
        var best = 0.0
        order.forEachIndexed { idx, (_, y) ->
            hits += y
            val i = idx + 1
            if (hits.toDouble() / i >= target) best = i.toDouble() / order.size
        }
        return best
    }

    data class ThresholdResult(
        val threshold: Double?, val coverage: Double, val precision: Double?,
    )

    /** Smallest grid threshold reaching target precision; fit on dev only. */
    fun thresholdForPrecision(
        conf: List<Double>, correct: List<Int>, target: Double,
        grid: List<Double>? = null,
    ): ThresholdResult {
        checkProb(target, "target")
        val ps = pairs(conf, correct, allowEmpty = true)
        val g = grid ?: (40..200).map { it / 200.0 } // 0.20..1.00
        for (thr in g) {
            checkProb(thr, "threshold")
            val sel = ps.filter { it.first >= thr }.map { it.second }
            if (sel.isNotEmpty() && sel.sum().toDouble() / sel.size >= target) {
                return ThresholdResult(
                    thr, sel.size.toDouble() / ps.size,
                    sel.sum().toDouble() / sel.size,
                )
            }
        }
        return ThresholdResult(null, 0.0, null)
    }

    /** Confidence of the best joint score under softmax(joint/T). */
    fun softmaxConf(jointRow: List<Double>, temperature: Double): Double {
        require(temperature.isFinite() && temperature > 0) {
            "temperature must be finite and > 0, got $temperature"
        }
        require(jointRow.isNotEmpty() &&
            jointRow.none { it.isNaN() || it == Double.POSITIVE_INFINITY } &&
            jointRow.any { it != Double.NEGATIVE_INFINITY }
        ) { "joint_row must contain at least one finite score and no NaN/+inf" }
        val best = jointRow.max()
        val denom = jointRow.filter { it > -1e8 }
            .sumOf { exp((it - best) / temperature) }
        return 1.0 / denom
    }

    data class FitResult(
        val bestTemperature: Double, val bestNll: Double,
        val scored: List<Pair<Double, Double>>, // (nll, temperature)
    )

    /** Grid-fit T minimising NLL of top-1 correctness. Fit on dev. */
    fun fitTemperature(
        jointRows: List<List<Double>>, correct: List<Int>,
        grid: List<Double>? = null,
    ): FitResult {
        require(jointRows.size == correct.size && jointRows.isNotEmpty()) {
            "joint_rows/correct must be non-empty and equal length, " +
                "got ${jointRows.size}/${correct.size}"
        }
        for (y in correct) require(y == 0 || y == 1) {
            "correct must be 0/1, got $y"
        }
        val g = grid ?: listOf(
            0.05, 0.08, 0.1, 0.12, 0.15, 0.18, 0.22, 0.26, 0.3, 0.35,
            0.4, 0.5, 0.65, 0.8, 1.0, 1.3, 1.7, 2.2,
        )
        require(g.isNotEmpty()) { "temperature grid must be non-empty" }
        val scored = g.map { t ->
            nll(jointRows.map { softmaxConf(it, t) }, correct) to t
        }
        val best = scored.minWith(compareBy({ it.first }, { it.second }))
        return FitResult(best.second, best.first, scored)
    }

    // --- abstention state machine -------------------------------------------
    // Priority: unknown > ambiguous > partial > clarify > understood.
    data class StateInput(
        val confidence: Double,
        val margin: Double? = null,
        /** auto_record | confirm | ask (ConfidenceGate decisions). */
        val gateDecision: String? = null,
        val gateQuestion: String? = null,
        /** Flags from Normalisation.analyse. */
        val flags: Set<String> = emptySet(),
        val amountPresent: Boolean = false,
        val unknownRatio: Double = 0.0,
        val lexiconAmbiguous: Boolean = false,
        val intent: String? = null,
    )

    data class StateResult(
        val state: String, // one of STATES
        val reasons: List<String> = emptyList(),
        val questionKey: String? = null,
    )

    data class Thresholds(
        val auto: Double = 0.85, // refit 2026-12-17, see calibration.py
        val confirm: Double = 0.55,
        val autoMargin: Double = 0.20,
        val unknownBelow: Double = 0.35,
        val tieMargin: Double = 0.05,
    )

    private val directionQuestions = setOf(
        "baki_direction", "person_direction", "item_direction",
        "amount_direction",
    )
    private val slotQuestions = setOf("amount", "purpose", "category_proposal")

    fun classifyState(
        inp: StateInput, thr: Thresholds = Thresholds(),
    ): StateResult {
        checkProb(inp.confidence, "confidence")
        checkProb(inp.unknownRatio, "unknown_ratio")
        require(inp.margin == null ||
            (inp.margin.isFinite() && inp.margin in -1.0..1.0)
        ) { "margin must be finite and in [-1, 1], got ${inp.margin}" }
        require(inp.gateDecision in setOf(null, "auto_record", "confirm", "ask")) {
            "unknown gate_decision ${inp.gateDecision}"
        }
        checkProb(thr.auto, "thresholds.auto")
        checkProb(thr.confirm, "thresholds.confirm")
        checkProb(thr.unknownBelow, "thresholds.unknown_below")
        require(thr.unknownBelow <= thr.confirm && thr.confirm <= thr.auto) {
            "thresholds must satisfy unknown_below <= confirm <= auto"
        }
        require(0.0 <= thr.tieMargin && thr.tieMargin <= thr.autoMargin &&
            thr.autoMargin <= 1.0
        ) { "thresholds must satisfy 0 <= tie_margin <= auto_margin <= 1" }
        val f = inp.flags
        // 1. unknown: nothing usable to interpret
        if ("empty" in f || ("emoji" in f && !inp.amountPresent &&
                inp.unknownRatio >= 0.6)
        ) return StateResult("unknown", listOf("empty_or_emoji"), "manual_entry")
        if ("url" in f) return StateResult("unknown", listOf("url"), "manual_entry")
        if ("unknown_high" in f && !(inp.amountPresent && "has_cue" in f)) {
            // OOD overrides confidence: forced-choice classifier is
            // confident on greetings/questions too (measured 0.95-1.0).
            // With amount+cue it may be a real transaction with novel
            // words: not unknown, but TB-10 guard below bars "understood".
            return StateResult("unknown", listOf("unknown_high"), "manual_entry")
        }
        if (!inp.amountPresent && "has_cue" !in f && "account_cue" !in f &&
            inp.unknownRatio >= 0.30
        ) return StateResult("unknown", listOf("no_amount_no_cue"), "manual_entry")
        if (inp.confidence < thr.unknownBelow &&
            inp.gateDecision != "auto_record"
        ) return StateResult(
            "unknown", listOf("very_low_confidence"), "manual_entry")
        // 2. ambiguous: opposite/competing readings -- confidence cannot fix
        if (inp.gateQuestion in directionQuestions) {
            return StateResult("ambiguous", listOf(inp.gateQuestion!!),
                inp.gateQuestion)
        }
        if ("negation" in f) {
            return StateResult("ambiguous", listOf("negation"), "did_it_happen")
        }
        if ("future" in f) {
            return StateResult("ambiguous", listOf("future_or_planned"),
                "did_it_happen")
        }
        if ("range" in f || "negative" in f) {
            return StateResult("ambiguous",
                listOf("amount_range_or_negative"), "amount")
        }
        if ("multi_amount" in f) {
            return StateResult("ambiguous", listOf("multi_amount"),
                "which_amount_or_split")
        }
        if (inp.lexiconAmbiguous) {
            return StateResult("ambiguous", listOf("lexicon_ambiguous"),
                "category")
        }
        if (inp.margin != null && inp.margin < thr.tieMargin &&
            inp.confidence < thr.auto
        ) return StateResult("ambiguous", listOf("near_tie"),
            "choose_interpretation")
        // 3. partial: one reading, missing slot
        if (inp.gateQuestion in slotQuestions) {
            return StateResult("partial", listOf(inp.gateQuestion!!),
                inp.gateQuestion)
        }
        if (inp.intent !in setOf(null, "query", "balance_query",
                "spending_query") && !inp.amountPresent
        ) return StateResult("partial", listOf("amount_missing"), "amount")
        // 4. clarify: confirm-card band
        if (inp.gateDecision == "confirm" || inp.confidence < thr.auto ||
            (inp.margin != null && inp.margin < thr.autoMargin)
        ) return StateResult("clarify", listOf("below_auto_threshold"))
        if (inp.gateDecision == "ask") {
            return StateResult("clarify", listOf("gate_ask"), inp.gateQuestion)
        }
        // 5. TB-10 OOD guard: "understood" (auto-record) needs positive
        // transaction/domain evidence, not merely high confidence and
        // no bad flags. url already returned unknown above;
        // unknown_high with amount+cue (novel-word transaction) is
        // demoted to a confirm card instead of auto-recording. Domain
        // evidence is deliberately wider than has_cue/account_cue:
        // those cue lists miss ~42% of real test rows (item+amount
        // forms like "bazar 500 taka", "fuchka 150", transfers like
        // "ma 5000"), so amount + majority-known vocabulary counts, as
        // does a low-unknown domain query ("monthly spending total").
        // "what is the capital of France" (no amount/cue,
        // unknownRatio 0.33) fails every branch. Callers must pass
        // flags/unknownRatio from Normalisation.analyse; bare defaults
        // with no amount/cue now fail closed instead of auto-recording.
        if ("unknown_high" in f) {
            return StateResult("clarify", listOf("unknown_high"))
        }
        val domainCue = "has_cue" in f || "account_cue" in f ||
            (inp.amountPresent && inp.unknownRatio < 0.50) ||
            (inp.intent in setOf("query", "balance_query",
                "spending_query") && inp.unknownRatio < 0.30)
        if (!domainCue) {
            if (inp.amountPresent) {
                return StateResult("clarify", listOf("no_domain_cue"))
            }
            return StateResult("unknown", listOf("no_domain_cue"),
                "manual_entry")
        }
        // 6. understood
        return StateResult("understood", listOf("confident_and_unambiguous"))
    }
}
