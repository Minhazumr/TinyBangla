package tinymodel

import java.util.zip.CRC32
import kotlin.math.exp
import kotlin.math.sqrt

/**
 * Kotlin parity port of agentic_heads/fallback.py (2026-12-18).
 * Strictly fallback-only: AgenticHeads invokes this ONLY when the
 * rule+model hybrid leaves a clause unresolved for
 * insufficient_evidence / rule_model_disagree / close_evidence.
 * It never vetoes rule agreement, a resolved label, or any
 * deterministic safety guard (guards run after it). Head A is a
 * 5-class intent head trained in-domain only; Head B is a binary
 * in/ood gate. Features match training exactly: amounts masked
 * to '#', whitespace tokens, word uni/bigrams + char 3-5 grams of
 * the padded string, CRC32 into DIM=8192, L2-normalised.
 * Operating point tau=0.35, margin=0.05, tb=0.65 (held-out proxy:
 * 20 rescues / 1 rescue-FA / 0 OOD-FA). See docs/LEARNED-FALLBACK.md.
 */
internal object AgenticFallback {
    const val TAU = 0.35
    const val MARGIN = 0.05
    const val TB = 0.65
    private val MASK = Regex("""\d+(?:[.,]\d+)?""")
    private val TOKEN = Regex("""[^\s]+""")

    fun features(text: String): Map<Int, Double> {
        val low = MASK.replace(agenticNormalise(text), "#")
        val toks = TOKEN.findAll(low).map { it.value }.toList()
        val grams = ArrayList<String>()
        grams.addAll(toks)
        for (i in 0 until toks.size - 1) grams.add(toks[i] + " " + toks[i + 1])
        val padded = " " + low.trim() + " "
        for (n in intArrayOf(3, 4, 5)) {
            var i = 0
            while (i + n <= padded.length) {
                grams.add(padded.substring(i, i + n)); i++
            }
        }
        val feats = HashMap<Int, Double>()
        val crc = CRC32()
        for (g in grams) {
            if (g.isBlank()) continue
            crc.reset(); crc.update(g.encodeToByteArray())
            val h = (crc.value % AgenticFallbackWeights.DIM).toInt()
            feats[h] = (feats[h] ?: 0.0) + 1.0
        }
        var norm = sqrt(feats.values.sumOf { it * it })
        if (norm == 0.0) norm = 1.0
        return feats.mapValues { it.value / norm }
    }

    private val rows: List<DoubleArray> by lazy {
        val raw = AgenticModel.decodeB85(AgenticFallbackWeights.WEIGHTS_B85)
        val dim = AgenticFallbackWeights.DIM
        (0 until 7).map { r ->
            val scale = AgenticFallbackWeights.SCALES[r]
            DoubleArray(dim) { i ->
                val b = raw[r * dim + i].toInt() and 0xff
                ((if (b > 127) b - 256 else b) * scale)
            }
        }
    }

    private fun proba(feats: Map<Int, Double>, rowIdx: IntRange,
                      labels: List<String>): Map<String, Double> {
        val logits = rowIdx.map { r ->
            AgenticFallbackWeights.BIASES[r] +
                feats.entries.sumOf { (h, v) -> rows[r][h] * v }
        }
        val top = logits.max()
        val exps = logits.map { exp(it - top) }
        val total = exps.sum()
        val out = LinkedHashMap<String, Double>()
        labels.forEachIndexed { i, label -> out[label] = exps[i] / total }
        return out
    }

    /** Triple(label, pTop, pIn) if the gate passes, else null. */
    fun predict(text: String): Triple<String, Double, Double>? {
        val feats = features(text)
        val pa = proba(feats, 0..4, AgenticFallbackWeights.LABELS_A)
        val ranked = pa.entries.sortedByDescending { it.value }
        val top = ranked[0]; val second = ranked[1]
        if (top.value < TAU || top.value - second.value < MARGIN) return null
        val pin = proba(feats, 5..6, AgenticFallbackWeights.LABELS_B)["in"]!!
        if (pin < TB) return null
        return Triple(top.key, top.value, pin)
    }

    /** Head B p(in-domain) alone, for the weak-cue veto. */
    fun pin(text: String): Double =
        proba(features(text), 5..6, AgenticFallbackWeights.LABELS_B)["in"]!!
}
