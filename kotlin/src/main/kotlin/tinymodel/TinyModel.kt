package tinymodel

import kotlin.math.exp
import kotlin.math.ln

/**
 * Joint intent+category decoding, matching train_v3/train_v4 evaluate():
 *
 *   joint[i][c] = alpha * logSoftmax(intentScores)[i]
 *               + logSoftmax(categoryScores)[c]        (compat pairs only)
 *   confidence  = softmax(joint / temperature)[best]
 *
 * Incompatible pairs are excluded (training uses -1e9). Alpha/temperature
 * come from the .bin (personal v5: 0.8 / 0.35; store v3: 2.6 / 0.3).
 * Confidence is the temperature-scaled joint probability -- a ranking /
 * gating signal, not a guaranteed calibrated probability on real text.
 */
data class Prediction(
    val intent: String,
    val category: String,
    val intentIndex: Int,
    val categoryIndex: Int,
    /** Temperature-scaled joint softmax probability of the best pair. */
    val confidence: Float,
    /** confidence minus runner-up pair probability. */
    val margin: Float,
    val runnerUpIntent: String?,
    val runnerUpCategory: String?,
    /** Text after store-prefix / spelling normalization, before features. */
    val normalizedText: String,
    /** Personal-lexicon tokens that fired (empty without personal learning). */
    val lexiconHits: List<String> = emptyList()
)

class TinyModel(
    val weights: ModelWeights,
    /** Personal-learning overlay; null = base model only. */
    val personal: PersonalLearning? = null
) {
    fun predict(text: String): Prediction {
        var t = text
        if (weights.prependStorePrefix && !t.startsWith("[MODE=STORE]")) {
            t = "[MODE=STORE] $t"
        }
        if (weights.applySpellingNormalize) t = Spelling.normalize(t)
        val x = Features.extract(t, weights.dim)
        val intentScores = weights.intentHead.scores(x, personal?.intentDelta())
        val catScores = weights.categoryHead.scores(x, personal?.categoryDelta())
        val intentLog = logSoftmax(intentScores)
        val catLog = logSoftmax(catScores)
        val lexicon = personal?.lexiconBoosts(t) ?: emptyMap()
        return decode(intentLog, catLog, t, lexicon)
    }

    private fun decode(
        intentLog: FloatArray,
        catLog: FloatArray,
        normalizedText: String,
        lexicon: Map<Pair<Int, Int>, Pair<Float, List<String>>>
    ): Prediction {
        val nI = weights.intents.size
        val nC = weights.categories.size
        // joint[i*nC+c], -inf for incompatible pairs
        val joint = FloatArray(nI * nC) { Float.NEGATIVE_INFINITY }
        for (i in 0 until nI) {
            for (c in 0 until nC) {
                if (!weights.compat[i][c]) continue
                var v = weights.alpha * intentLog[i] + catLog[c]
                lexicon[i to c]?.let { v += it.first }
                joint[i * nC + c] = v
            }
        }
        var best = -1
        var bestVal = Float.NEGATIVE_INFINITY
        for (k in joint.indices) {
            if (joint[k] > bestVal) { bestVal = joint[k]; best = k }
        }
        check(best >= 0) { "no compatible intent/category pair" }
        // softmax(joint / temperature) over compatible pairs
        val temp = weights.temperature
        var denom = 0.0
        val probs = FloatArray(joint.size)
        for (k in joint.indices) {
            if (joint[k] == Float.NEGATIVE_INFINITY) continue
            val p = exp(((joint[k] - bestVal) / temp).toDouble())
            probs[k] = p.toFloat()
            denom += p
        }
        var runner = -1
        var runnerProb = 0f
        for (k in joint.indices) {
            if (k == best) continue
            val p = (probs[k] / denom).toFloat()
            if (p > runnerProb) { runnerProb = p; runner = k }
        }
        val confidence = (1.0 / denom).toFloat()
        val bi = best / nC
        val bc = best % nC
        return Prediction(
            intent = weights.intents[bi],
            category = weights.categories[bc],
            intentIndex = bi,
            categoryIndex = bc,
            confidence = confidence,
            margin = confidence - runnerProb,
            runnerUpIntent = if (runner >= 0) weights.intents[runner / nC] else null,
            runnerUpCategory = if (runner >= 0) weights.categories[runner % nC] else null,
            normalizedText = normalizedText,
            lexiconHits = lexicon[bi to bc]?.second ?: emptyList()
        )
    }

    companion object {
        fun logSoftmax(scores: FloatArray): FloatArray {
            var max = Float.NEGATIVE_INFINITY
            for (s in scores) if (s > max) max = s
            var sum = 0.0
            for (s in scores) sum += exp((s - max).toDouble())
            val logDenom = max + ln(sum).toFloat()
            return FloatArray(scores.size) { scores[it] - logDenom }
        }
    }
}
