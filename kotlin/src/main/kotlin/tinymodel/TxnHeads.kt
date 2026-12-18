package tinymodel

import java.util.zip.CRC32
import kotlin.math.exp
import kotlin.math.sqrt

/**
 * Kotlin parity port of txn_heads.py (Adam dual8k, 2026-12-18 21:00,
 * Gemini pick (i)): personal intent(4)+category(17) and store
 * intent(7)+category(15) linear heads replacing personal_v5/store_v3
 * .tmdl2 in the shipped size budget. DIM=8192 hashed word uni/bigram
 * + char 3-5 grams, dual-view Bangla->Latin transliteration grams
 * (AgenticFallback.translit), amounts masked, joint compat decoding.
 * TinyModel API unchanged; this is the new txn head surface.
 * See docs/HARD-TARGET.md 21:00 gap.
 */
internal object TxnHeads {
    private val MASK = Regex("""(?U)\d+(?:[.,]\d+)?""")
    private val TOKEN = Regex("""[\p{L}\p{N}]+""")

    private fun grams(low: String): List<String> {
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
        return grams
    }

    fun features(text: String): Map<Int, Double> {
        val low = MASK.replace(agenticNormalise(text), "#")
        val grams = ArrayList(grams(low))
        val tlow = MASK.replace(AgenticFallback.translit(low), "#")
        if (tlow != low) grams.addAll(grams(tlow))
        val feats = HashMap<Int, Double>()
        val crc = CRC32()
        for (g in grams) {
            if (g.isBlank()) continue
            crc.reset(); crc.update(g.encodeToByteArray())
            val h = (crc.value % TxnWeights.DIM).toInt()
            feats[h] = (feats[h] ?: 0.0) + 1.0
        }
        var norm = sqrt(feats.values.sumOf { it * it })
        if (norm == 0.0) norm = 1.0
        return feats.mapValues { it.value / norm }
    }

    private val rows: List<DoubleArray> by lazy {
        val raw = AgenticModel.decodeB85(TxnWeights.WEIGHTS_B85)
        val n = TxnWeights.PERSONAL_INTENTS.size +
            TxnWeights.PERSONAL_CATS.size +
            TxnWeights.STORE_INTENTS.size + TxnWeights.STORE_CATS.size
        (0 until n).map { r ->
            val scale = TxnWeights.SCALES[r]
            DoubleArray(TxnWeights.DIM) { i ->
                val b = raw[r * TxnWeights.DIM + i].toInt() and 0xff
                ((if (b > 127) b - 256 else b) * scale)
            }
        }
    }

    private fun proba(feats: Map<Int, Double>, start: Int,
                      labels: List<String>): List<Double> {
        val logits = labels.indices.map { i ->
            TxnWeights.BIASES[start + i] +
                feats.entries.sumOf { (h, v) -> rows[start + i][h] * v }
        }
        val top = logits.max()
        val exps = logits.map { exp(it - top) }
        val total = exps.sum()
        return exps.map { it / total }
    }

    private fun predict(text: String, intents: List<String>,
                        cats: List<String>,
                        compat: Map<String, List<String>>,
                        intentStart: Int): Triple<String, String, Double> {
        val feats = features(text)
        val pi = proba(feats, intentStart, intents)
        val pc = proba(feats, intentStart + intents.size, cats)
        var best: Triple<String, String, Double>? = null
        for ((i, intent) in intents.withIndex()) {
            for (cat in compat[intent]!!) {
                val score = pi[i] * pc[cats.indexOf(cat)]
                if (best == null || score > best.third) {
                    best = Triple(intent, cat, score)
                }
            }
        }
        return best!!
    }

    fun predictPersonal(text: String): Triple<String, String, Double> =
        predict(text, TxnWeights.PERSONAL_INTENTS, TxnWeights.PERSONAL_CATS,
                TxnWeights.PERSONAL_COMPAT, 0)

    fun predictStore(text: String): Triple<String, String, Double> =
        predict(text, TxnWeights.STORE_INTENTS, TxnWeights.STORE_CATS,
                TxnWeights.STORE_COMPAT,
                TxnWeights.PERSONAL_INTENTS.size +
                    TxnWeights.PERSONAL_CATS.size)
}
