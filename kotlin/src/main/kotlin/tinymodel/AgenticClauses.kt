package tinymodel

import java.util.regex.Pattern

/** Unicode-aware regex helpers: Python \w/\b are Unicode, Java's
 *  are ASCII unless UNICODE_CHARACTER_CLASS -- Bangla letters must
 *  count as word chars or whole-phrase cue matching diverges. */
internal object AgenticRegex {
    fun compile(pattern: String): Pattern {
        // Python \w = alphanumeric + underscore; combining marks
        // (Bangla vowel signs) are NOT word chars. Java's Unicode
        // \w includes Mn/Mc, which diverges (e.g. cue আসব must
        // match inside আসবে, clock টায় must not end on a boundary).
        val word = "[\\p{L}\\p{N}_]"
        val translated = pattern
            .replace("\\b", "(?:(?<!$word)(?=$word)|(?<=$word)(?!$word))")
            .replace("\\w", word)
            .replace("\\d", "[\\p{Nd}]")
        return Pattern.compile(translated,
                               Pattern.UNICODE_CHARACTER_CLASS)
    }
    // Lookbehind also excludes the Bangla block (Python parity):
    // vowel signs are not \w, so কত would fire inside ডাকতে.
    fun wholePhrase(phrase: String): Pattern =
        compile("(?<![\\w\\u0980-\\u09FF])" + Pattern.quote(phrase) +
                "(?!\\w)")
    val TOKEN: Pattern = compile("""[^\s,.;।!?]+""")
    fun tokens(text: String): List<String> {
        val m = TOKEN.matcher(text); val out = ArrayList<String>()
        while (m.find()) out.add(m.group())
        return out
    }
}

data class AgenticClause(
    val text: String, val span: IntRange,
    val connector: String?, val relation: String,
)

/**
 * Parity port of agentic_heads/clauses.py: deterministic compound
 * splitter. Conjunction/comma splits only when both sides look
 * clausal, so noun coordination ("chal ar dal kinbo") stays one.
 * Spans are UTF-16 indices (Python: code points; identical BMP).
 */
object AgenticClauses {
    private val CONNECTORS = linkedMapOf(
        "ar" to "addition", "ebong" to "addition", "and" to "addition",
        "আর" to "addition", "এবং" to "addition",
        "tarpor" to "sequence", "erpor" to "sequence",
        "then" to "sequence", "afterwards" to "sequence",
        "তারপর" to "sequence", "এরপর" to "sequence",
        "kintu" to "contrast", "but" to "contrast", "কিন্তু" to "contrast",
        "othoba" to "alternative", "or" to "alternative",
        "অথবা" to "alternative", "na hole" to "alternative",
        "nahole" to "alternative",
    )
    private val VERBISH = AgenticRegex.compile(
        "(bo|be|ben|chi|cho|che|lam|len|te hobe|koro|dao|pathao|ano|" +
        "dio|din|korun|lagbe|chai|hobe|ache|na|nai|nei|নাই|করব|দিব|পাঠাব|আসব|যাব|" +
        "করো|দাও|পাঠাও|দিও|লাগবে|চাই|হবে|আছে|করতে|দিতে|যেতে)$")
    private val EN_VERBS = setOf(
        "will", "must", "need", "call", "send", "buy", "pay", "remind",
        "bring", "finish", "submit", "check", "book", "order", "deliver")
    private val CLAUSE_CUES = listOf(
        "mone koriye", "remind", "order", "korte hobe", "pathate hobe",
        "jete hobe", "kotha dilam", "promise", "koto", "kobe",
        "jante chai", "মনে করিয়ে", "অর্ডার", "করতে হবে", "কথা দিলাম",
        "জানতে চাই")

    private fun clausal(fragment: String): Boolean {
        val low = agenticNormalise(fragment)
        val toks = AgenticRegex.tokens(low)
        if (toks.size < 2) return false
        if (CLAUSE_CUES.any { it in low }) return true
        if (toks.any { it in EN_VERBS }) return true
        if ("?" in fragment) return true
        return toks.any { VERBISH.matcher(it).find() }
    }

    private data class Part(val seg: String, val start: Int)

    private fun sentenceParts(text: String): List<Part> {
        val parts = ArrayList<Part>(); var start = 0
        val m = AgenticRegex.compile("""[.;।!?\n]+""").matcher(text)
        while (m.find()) {
            val seg = text.substring(start, m.end())
            if (seg.trim(' ', '.', ';', '।', '!', '?', '\n').isNotEmpty())
                parts.add(Part(seg, start))
            start = m.end()
        }
        val seg = text.substring(start)
        if (seg.isNotBlank()) parts.add(Part(seg, start))
        return parts
    }

    private data class Frag(
        val text: String, val base: Int,
        val connector: String?, val relation: String)

    private fun splitConjunctions(seg: String, base: Int): List<Frag> {
        val low = agenticNormalise(seg)
        data class Cand(val s: Int, val e: Int, val conn: String,
                        val rel: String)
        val cands = ArrayList<Cand>()
        for ((conn, rel) in CONNECTORS) {
            val m = AgenticRegex.wholePhrase(conn).matcher(low)
            while (m.find()) if (m.start() > 0)
                cands.add(Cand(m.start(), m.end(), conn, rel))
        }
        var idx = seg.indexOf(',')
        while (idx >= 0) {
            if (idx > 0) cands.add(Cand(idx, idx + 1, ",", "sequence"))
            idx = seg.indexOf(',', idx + 1)
        }
        cands.sortBy { it.s }
        val clauses = ArrayList<Frag>()
        var pos = 0; var pendingConn: String? = null
        var pendingRel = "start"
        for (c in cands) {
            if (c.s < pos) continue
            val left = seg.substring(pos, c.s)
            val right = seg.substring(c.e)
            if (!(clausal(left) && clausal(right))) continue
            clauses.add(Frag(left, base + pos, pendingConn, pendingRel))
            pos = c.e; pendingConn = c.conn; pendingRel = c.rel
        }
        clauses.add(Frag(seg.substring(pos), base + pos,
                         pendingConn, pendingRel))
        return clauses
    }

    fun splitClauses(text: String?): List<AgenticClause> {
        val t = text ?: ""
        val out = ArrayList<AgenticClause>()
        for (part in sentenceParts(t)) {
            for (frag in splitConjunctions(part.seg, part.start)) {
                val stripped = frag.text.trim(' ', '\t', ',')
                if (stripped.isEmpty()) continue
                val lead = frag.text.length -
                    frag.text.trimStart(' ', '\t', ',').length
                val start = frag.base + lead
                out.add(AgenticClause(
                    stripped, start until start + stripped.length,
                    frag.connector,
                    if (out.isEmpty()) "start" else frag.relation))
            }
        }
        return out
    }
}
