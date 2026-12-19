package tinymodel

import java.util.zip.CRC32
import kotlin.math.exp
import kotlin.math.sqrt

/**
 * Kotlin parity port of agentic_heads/fallback.py (Adam dual16k,
 * 2026-12-18 17:00). Strictly fallback-only: AgenticHeads invokes
 * this ONLY when the rule+model hybrid leaves a clause unresolved
 * for insufficient_evidence / rule_model_disagree / close_evidence.
 * It never vetoes rule agreement, a resolved label, or any
 * deterministic safety guard (guards run after it). Head A is a
 * 5-class intent head trained in-domain only; Head B is a binary
 * in/ood gate; the TO head disambiguates task vs order when they
 * are Head A's top-2. Features match training exactly: amounts
 * masked to '#', unicode word uni/bigrams + char 3-5 grams of the
 * padded string, PLUS the same grams of a deterministic
 * Bangla->Latin transliteration (dual view), CRC32 into DIM=16384,
 * L2-normalised. Operating point tau=0.55, margin=0.10, tb=0.50.
 * See docs/LEARNED-FALLBACK.md.
 */
internal object AgenticFallback {
    const val TAU = 0.55
    const val MARGIN = 0.10
    const val TB = 0.70 // 2026-12-19 R1-R10 OOF FA1.44% OOD97.5%
    // Zero rule-evidence tier (Gemini 2026-12-18 19:01 two-tier
    // gate, R1-R8 LORO OOF sweep).
    const val TAU_ZERO = 0.55
    const val MARGIN_ZERO = 0.15
    const val TB_ZERO = 0.65
    private val MASK = Regex("""(?U)\d+(?:[.,]\d+)?""")
    // Python re [^\W_]+ = alphanumeric only (Bangla vowel signs
    // are Mc marks, NOT word chars); Java (?U)\w includes marks,
    // which changed tokens/pin. \p{L}\p{N} matches Python.
    private val TOKEN = Regex("""[\p{L}\p{N}]+""")

    private val CONS = mapOf(
        'ক' to "k", 'খ' to "kh", 'গ' to "g", 'ঘ' to "gh", 'ঙ' to "ng",
        'চ' to "ch", 'ছ' to "chh", 'জ' to "j", 'ঝ' to "jh", 'ঞ' to "n",
        'ট' to "t", 'ঠ' to "th", 'ড' to "d", 'ঢ' to "dh", 'ণ' to "n",
        'ত' to "t", 'থ' to "th", 'দ' to "d", 'ধ' to "dh", 'ন' to "n",
        'প' to "p", 'ফ' to "f", 'ব' to "b", 'ভ' to "bh", 'ম' to "m",
        'য' to "j", 'র' to "r", 'ল' to "l", 'শ' to "sh", 'ষ' to "sh",
        'স' to "s", 'হ' to "h", 'ৎ' to "t")
    // Note: ড়/ঢ়/য় are 2-codepoint sequences; Python training
    // translit matches single chars only, so base consonant +
    // nukta pass through here too (parity, not linguistics).
    private val VOW = mapOf(
        'অ' to "o", 'আ' to "a", 'ই' to "i", 'ঈ' to "i", 'উ' to "u",
        'ঊ' to "u", 'ঋ' to "ri", 'এ' to "e", 'ঐ' to "oi", 'ও' to "o",
        'ঔ' to "ou")
    private val SIGN = mapOf(
        'া' to "a", 'ি' to "i", 'ী' to "i", 'ু' to "u", 'ূ' to "u",
        'ৃ' to "ri", 'ে' to "e", 'ৈ' to "oi", 'ো' to "o", 'ৌ' to "ou",
        'ং' to "ng", 'ঃ' to "h", 'ঁ' to "")

    fun translit(s: String): String {
        val out = StringBuilder()
        var i = 0
        while (i < s.length) {
            val c = s[i]
            val cons = CONS[c]
            when {
                cons != null -> {
                    when {
                        i + 1 < s.length && s[i + 1] == '্' -> {
                            out.append(cons); i += 2
                        }
                        i + 1 < s.length && SIGN.containsKey(s[i + 1]) -> {
                            out.append(cons).append(SIGN[s[i + 1]]); i += 2
                        }
                        else -> { out.append(cons).append('o'); i += 1 }
                    }
                }
                VOW.containsKey(c) -> { out.append(VOW[c]); i += 1 }
                SIGN.containsKey(c) -> { out.append(SIGN[c]); i += 1 }
                else -> { out.append(c); i += 1 }
            }
        }
        var r = out.toString()
        r = r.replace("bh", "v").replace("chh", "ch").replace("sh", "s")
        r = Regex("""o(?=[bcdfghjklmnpqrstvwxyz](${'$'}| ))""").replace(r, "")
        return r
    }

    private val STRUCT_RE = listOf(
        Regex("(?U)\\?"),
        Regex("(?U)\\d"),
        Regex("(?U)taka|tk\\b|টাকা"),
        Regex("(?U)kal|ajke|agami|bikel|sokal|rat|dupur|কাল|আজ|আগামী|বিকেল|সকাল|রাত|দুপুর|tomorrow|today|tonight"),
        Regex("(?U)\\bna\\b|\\bno\\b|not|না|নয়|don't|never"),
        Regex("(?U)\\bami\\b|\\bamar\\b|আমি|আমার|\\bi\\b|my "),
        Regex("(?U)\\btumi\\b|\\btui\\b|\\bapni\\b|তুমি|তুই|আপনি|you"),
        Regex("(?U)please|plz|দয়া|ektu|একটু"),
        Regex("(?U)\\bdao\\b|\\bdio\\b|\\bden\\b|দাও|দিও|দেন|give|send|pathao|pathan|পাঠাও|পাঠান"),
        Regex("(?U)\\bkoro\\b|\\bkoren\\b|\\bkor\\b|করো|করেন|কর|do it|make"),
        Regex("(?U)\\bano\\b|\\banen\\b|আনো|আনেন|bring|fetch|kine|কিনে|keno|কেনো|buy"),
        Regex("(?U)\\bdako\\b|\\bdaken\\b|ডাকো|ডাকেন|call|book|order"),
        Regex("(?U)\\b\\w+bo\\b|\\b\\w+বো\\b|korbo|anbo|jabo|dibo|করব|আনব|যাব|দিব|will "),
        Regex("(?U)mone|মনে|remind|bhule|ভুলে|alarm"),
        Regex("(?U)kobe|kothay|koto|ki\\b|keno|কবে|কোথায়|কত|কী|কেন|when|where|how|what"),
        Regex("(?U)plumber|mistri|electrician|মিস্ত্রি|mechanic|technician|repair|thik kore|ঠিক"),
        Regex("(?U)dokan|bajar|দোকান|বাজার|shop|market|delivery|courier"),
        Regex("(?U)payment|pay|bill|বিল|খরচ|khoroch|dam\\b|দাম|price"),
        Regex("(?U)[\\u0980-\\u09FF]"),
        Regex("(?U)[a-z]"),
        Regex("(?U)!"),
        Regex("(?U)urgent|joldi|তাড়াতাড়ি|taratar|ekhoni|এখনই|now"),
        Regex("(?U)ma\\b|baba|bhai|bon|মা|বাবা|ভাই|বোন|wife|husband"),
        Regex("(?U)file|document|kagoj|কাগজ|report|email|mail|chithi|চিঠি"),
    )

    private fun structFeats(low: String, toks: List<String>): List<Double> {
        val v = STRUCT_RE.map { if (it.containsMatchIn(low)) 1.0 else 0.0 }
            .toMutableList()
        v.add(minOf(toks.size, 20) / 20.0)
        v.add(if (toks.size <= 3) 1.0 else 0.0)
        v.add(if (toks.size >= 10) 1.0 else 0.0)
        v.add(low.count { it in '\u0980'..'\u09ff' }.toDouble() /
              maxOf(1, low.length))
        return v // 28 dims
    }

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
        val tlow = MASK.replace(translit(low), "#")
        if (tlow != low) grams.addAll(grams(tlow))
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
        val out = HashMap<Int, Double>()
        for ((h, v) in feats) out[h] = v / norm
        val toks = TOKEN.findAll(low).map { it.value }.toList()
        structFeats(low, toks).forEachIndexed { j, v ->
            if (v != 0.0) out[AgenticFallbackWeights.DIM + j] =
                v * AgenticFallbackWeights.STRUCT_W
        }
        return out
    }

    private val rows: List<DoubleArray> by lazy {
        val raw = AgenticModel.decodeB85(AgenticFallbackWeights.WEIGHTS_B85)
        val dim = AgenticFallbackWeights.DIM +
            AgenticFallbackWeights.STRUCT_DIMS
        (0 until 9).map { r ->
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
    fun predict(text: String, ruleMax: Int = 1): Triple<String, Double, Double>? {
        val feats = features(text)
        val pa = proba(feats, 0..4, AgenticFallbackWeights.LABELS_A)
        val ranked = pa.entries.sortedByDescending { it.value }
        val top = ranked[0]; val second = ranked[1]
        val tau = if (ruleMax == 0) TAU_ZERO else TAU
        val margin = if (ruleMax == 0) MARGIN_ZERO else MARGIN
        val tb = if (ruleMax == 0) TB_ZERO else TB
        if (top.value < tau || top.value - second.value < margin) return null
        val pin = proba(feats, 5..6, AgenticFallbackWeights.LABELS_B)["in"]!!
        if (pin < tb) return null
        var label = top.key
        if (setOf(top.key, second.key) == setOf("task", "order")) {
            val ptask = proba(feats, 7..8,
                              AgenticFallbackWeights.LABELS_TO)["task"]!!
            label = if (ptask >= 0.5) "task" else "order"
        }
        return Triple(label, top.value, pin)
    }

    /** TO head p(task), weak task/order adjudication. */
    fun ptask(text: String): Double =
        proba(features(text), 7..8, AgenticFallbackWeights.LABELS_TO)["task"]!!

    /** Head B p(in-domain) alone, for the weak-cue veto. */
    fun pin(text: String): Double =
        proba(features(text), 5..6, AgenticFallbackWeights.LABELS_B)["in"]!!

    // Per-final-label disagree veto (Gemini 2026-12-20 00:05;
    // clean R1-R11 LORO nested ok2280 FA51 OOD96.8%, fallback.py).
    val DISAGREE_THR = mapOf("query" to 0.50, "order" to 0.55,
        "task" to 0.60, "reminder" to 0.60, "commitment" to 0.70)

    /** Head A (top label, pTop) alone, for the disagree veto. */
    fun atop(text: String): Pair<String, Double> {
        val pa = proba(features(text), 0..4,
                       AgenticFallbackWeights.LABELS_A)
        val top = pa.entries.maxByOrNull { it.value }!!
        return top.key to top.value
    }

    /** True when Head A top != label at/above label's threshold. */
    fun disagrees(text: String, label: String?): Boolean {
        val thr = DISAGREE_THR[label] ?: return false
        val (top, p1) = atop(text)
        return top != label && p1 >= thr
    }
}
