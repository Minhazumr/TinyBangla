package tinymodel

import java.util.zip.CRC32
import kotlin.math.exp
import kotlin.math.sqrt

/**
 * Kotlin parity port of agentic_heads/model.py + shared_heads
 * normalise (2026-12-16). Additive/opt-in: TinyModel.predict is
 * untouched, transaction behaviour cannot regress through this.
 * Hashed char 3-5 grams + word uni/bigrams, amounts masked,
 * CRC32 into 1024 dims, L2-normalised, int8 per-row weights
 * (embedded in AgenticLexicon, generated verbatim from Python).
 */
internal fun agenticNormalise(text: String): String {
    // Bangla digits -> ASCII (1:1, spans stay valid), then lowercase.
    val sb = StringBuilder(text.length)
    for (c in text) sb.append(if (c in '০'..'৯') '0' + (c - '০') else c)
    return sb.toString().lowercase()
}

internal object AgenticModel {
    const val DIM = 1024
    private val MASK = Regex("""\d+(?:[.,]\d+)?""")
    private val TOKEN = Regex("""[^\s,.;।!?]+""")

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
            val h = (crc.value % DIM).toInt()
            feats[h] = (feats[h] ?: 0.0) + 1.0
        }
        var norm = sqrt(feats.values.sumOf { it * it })
        if (norm == 0.0) norm = 1.0
        return feats.mapValues { it.value / norm }
    }

    private val rows: List<DoubleArray> by lazy {
        val raw = decodeB85(AgenticLexicon.WEIGHTS_B85)
        AgenticLexicon.LABELS.indices.map { r ->
            val scale = AgenticLexicon.SCALES[r]
            DoubleArray(DIM) { i ->
                val b = raw[r * DIM + i].toInt() and 0xff
                ((if (b > 127) b - 256 else b) * scale)
            }
        }
    }

    /** {label: probability}, rounded to 4dp exactly as Python. */
    fun predictProba(text: String): Map<String, Double> {
        val feats = features(text)
        val logits = rows.mapIndexed { r, row ->
            AgenticLexicon.BIASES[r] +
                feats.entries.sumOf { (h, v) -> row[h] * v }
        }
        val top = logits.max()
        val exps = logits.map { exp(it - top) }
        val total = exps.sum()
        val out = LinkedHashMap<String, Double>()
        AgenticLexicon.LABELS.forEachIndexed { i, label ->
            out[label] = pyRound(exps[i] / total, 4)
        }
        return out
    }

    /** Python base64.b85decode (alphabet order as in CPython). */
    internal fun decodeB85(s: String): ByteArray {
        val alphabet =
            "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ" +
            "abcdefghijklmnopqrstuvwxyz!#\$%&()*+-;<=>?@^_`{|}~"
        val rev = IntArray(128) { -1 }
        alphabet.forEachIndexed { i, c -> rev[c.code] = i }
        val out = ArrayList<Byte>()
        var i = 0
        while (i < s.length) {
            val chunk = s.substring(i, minOf(i + 5, s.length))
            var acc = 0L
            for (c in chunk) acc = acc * 85 + rev[c.code]
            // Pad a short final chunk with 'u' (84) like CPython.
            repeat(5 - chunk.length) { acc = acc * 85 + 84 }
            val bytes = ByteArray(4) { j ->
                ((acc shr (24 - 8 * j)) and 0xff).toByte()
            }
            val take = if (chunk.length == 5) 4 else chunk.length - 1
            for (j in 0 until take) out.add(bytes[j])
            i += 5
        }
        return ByteArray(out.size) { out[it] }
    }
}
