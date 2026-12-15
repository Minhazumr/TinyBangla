package tinymodel

/**
 * Port of extraction/dates.py. Civil-date math is hand-rolled (no
 * java.time, which needs Android API 26) so the core keeps its
 * unconstrained min-SDK property. Weekday: Monday=0 like Python.
 */
data class SimpleDate(val year: Int, val month: Int, val day: Int) {
    init {
        require(isValid(year, month, day)) { "invalid date $year-$month-$day" }
    }

    fun iso(): String = "%04d-%02d-%02d".format(year, month, day)

    fun plusDays(days: Int): SimpleDate = fromEpochDay(epochDay() + days)

    /** Monday=0 .. Sunday=6 (Python date.weekday). 1970-01-01 = Thursday. */
    fun weekday(): Int = Math.floorMod(epochDay() + 3, 7)

    // Howard Hinnant days-from-civil / civil-from-days.
    private fun epochDay(): Int {
        val y = if (month <= 2) year - 1 else year
        val era = Math.floorDiv(y, 400)
        val yoe = y - era * 400
        val mp = Math.floorMod(month + 9, 12)
        val doy = (153 * mp + 2) / 5 + day - 1
        val doe = yoe * 365 + yoe / 4 - yoe / 100 + doy
        return era * 146097 + doe - 719468
    }

    companion object {
        fun isValid(year: Int, month: Int, day: Int): Boolean {
            if (month !in 1..12 || day < 1) return false
            val leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)
            val dim = listOf(31, if (leap) 29 else 28, 31, 30, 31, 30, 31,
                31, 30, 31, 30, 31)[month - 1]
            return day <= dim
        }

        fun ofOrNull(year: Int, month: Int, day: Int): SimpleDate? =
            if (isValid(year, month, day)) SimpleDate(year, month, day) else null

        /** ISO yyyy-mm-dd (Python date.fromisoformat for that form). */
        fun parseIso(s: String): SimpleDate {
            val m = Regex("""(\d{4})-(\d{2})-(\d{2})""").matchEntire(s)
                ?: throw IllegalArgumentException("not an ISO date: $s")
            return SimpleDate(
                m.groupValues[1].toInt(), m.groupValues[2].toInt(),
                m.groupValues[3].toInt(),
            )
        }

        private fun fromEpochDay(z0: Int): SimpleDate {
            val z = z0 + 719468
            val era = Math.floorDiv(z, 146097)
            val doe = z - era * 146097
            val yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365
            val y = yoe + era * 400
            val doy = doe - (365 * yoe + yoe / 4 - yoe / 100)
            val mp = (5 * doy + 2) / 153
            val d = doy - (153 * mp + 2) / 5 + 1
            val m = if (mp < 10) mp + 3 else mp - 9
            return SimpleDate(if (m <= 2) y + 1 else y, m, d)
        }
    }
}

data class DateEntry(
    val iso: String?,
    val status: String, // resolved | ambiguous | unresolved | none
    val kind: String?,
    val surface: String?,
    val span: IntRange?,
    val offsetDays: Int?,
    val candidates: List<String?> = emptyList(),
    val reason: String? = null,
)

internal object ExtractionDates {
    val MONTHS: Map<String, Int> = buildMap {
        val groups = listOf(
            "january jan জানুয়ারি", "february feb ফেব্রুয়ারি",
            "march mar মার্চ", "april apr এপ্রিল", "may মে", "june jun জুন",
            "july jul জুলাই", "august aug আগস্ট",
            "september sep sept সেপ্টেম্বর", "october oct অক্টোবর",
            "november nov নভেম্বর", "december dec ডিসেম্বর",
        )
        groups.forEachIndexed { i, g ->
            g.split(' ').forEach { put(it, i + 1) }
        }
    }
    val WEEKDAYS: Map<String, Int> = buildMap {
        val groups = listOf(
            "monday shombar sombar সোমবার", "tuesday mongolbar মঙ্গলবার",
            "wednesday budhbar বুধবার", "thursday brihoshpotibar বৃহস্পতিবার",
            "friday shukrobar sukrobar শুক্রবার",
            "saturday shonibar sonibar শনিবার", "sunday robibar রবিবার",
        )
        groups.forEachIndexed { i, g ->
            g.split(' ').forEach { put(it, i) }
        }
    }
    val RELATIVE: Map<String, Int> = mapOf(
        "aj" to 0, "ajke" to 0, "ajker" to 0, "today" to 0, "আজ" to 0,
        "আজকে" to 0, "আজকের" to 0, "gotokal" to -1, "yesterday" to -1,
        "গতকাল" to -1, "agamikal" to 1, "tomorrow" to 1, "আগামীকাল" to 1,
    )

    private fun entry(
        surface: String, span: IntRange, ref: SimpleDate?,
        offset: Int? = null, iso0: String? = null,
        status0: String = "resolved", kind: String = "relative",
        candidates: List<String?> = emptyList(), reason0: String? = null,
    ): DateEntry {
        var iso = iso0
        var status = status0
        var reason = reason0
        if (iso == null && offset != null && ref != null &&
            kind != "relative_approx"
        ) iso = ref.plusDays(offset).iso()
        if (iso == null && status == "resolved") {
            status = "unresolved"
            reason = reason ?: "reference_date_missing"
        }
        return DateEntry(iso, status, kind, surface, span, offset,
            candidates, reason)
    }

    /** Returns dates sorted by span start, plus their spans (for masking). */
    fun extractDates(
        text: String, low: String, ref: SimpleDate?,
    ): Pair<List<DateEntry>, List<IntRange>> {
        val dates = mutableListOf<DateEntry>()
        fun add(e: DateEntry) { dates.add(e) }
        fun covered(pos: Int): Boolean =
            dates.any { it.span != null && pos in it.span }
        fun spanOf(m: MatchResult): IntRange = m.range.first..m.range.last

        // ISO yyyy-mm-dd
        for (m in Regex("""(?U)\b(\d{4})-(\d{1,2})-(\d{1,2})\b""").findAll(low)) {
            val d = SimpleDate.ofOrNull(
                m.groupValues[1].toInt(), m.groupValues[2].toInt(),
                m.groupValues[3].toInt(),
            )
            if (d != null) {
                add(entry(m.value, spanOf(m), ref, iso0 = d.iso(),
                    kind = "absolute"))
            } else {
                add(entry(m.value, spanOf(m), ref, status0 = "unresolved",
                    kind = "absolute", reason0 = "invalid_date"))
            }
        }
        // dd/mm/yyyy (BD convention); both <=12 is format-ambiguous
        for (m in Regex("""(?U)\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b""")
            .findAll(low)) {
            if (covered(m.range.first)) continue
            val d = m.groupValues[1].toInt()
            val mo = m.groupValues[2].toInt()
            val y = m.groupValues[3].toInt()
            val date = SimpleDate.ofOrNull(y, mo, d)
            if (date == null) {
                add(entry(m.value, spanOf(m), ref, status0 = "unresolved",
                    kind = "absolute", reason0 = "invalid_date"))
                continue
            }
            if (d <= 12 && mo <= 12 && d != mo) {
                val alt = SimpleDate(y, d, mo).iso()
                add(entry(m.value, spanOf(m), ref, status0 = "ambiguous",
                    kind = "absolute", candidates = listOf(date.iso(), alt),
                    reason0 = "day_month_order"))
            } else {
                add(entry(m.value, spanOf(m), ref, iso0 = date.iso(),
                    kind = "absolute"))
            }
        }
        // 12 Dec 2026 / Dec 12, 2026 / ১২ ডিসেম্বর ২০২৬ (digits pre-translated)
        val mon = MONTHS.keys.sortedByDescending { it.length }
            .joinToString("|") { Regex.escape(it) }
        for (pat in listOf(
            Regex("""(?U)\b(\d{1,2})\s+($mon)\s+(\d{4})\b"""),
            Regex("""(?U)\b($mon)\s+(\d{1,2}),?\s+(\d{4})\b"""),
        )) {
            for (m in pat.findAll(low)) {
                if (covered(m.range.first)) continue
                val g = m.groupValues
                val (d, mn, y) = if (g[1][0].isDigit()) {
                    Triple(g[1].toInt(), MONTHS.getValue(g[2]), g[3].toInt())
                } else {
                    Triple(g[2].toInt(), MONTHS.getValue(g[1]), g[3].toInt())
                }
                val date = SimpleDate.ofOrNull(y, mn, d)
                if (date != null) {
                    add(entry(m.value, spanOf(m), ref, iso0 = date.iso(),
                        kind = "absolute"))
                } else {
                    add(entry(m.value, spanOf(m), ref, status0 = "unresolved",
                        kind = "absolute", reason0 = "invalid_date"))
                }
            }
        }
        // dd/mm with no year: never assume the year
        for (m in Regex("""(?U)\b(\d{1,2})/(\d{1,2})\b""").findAll(low)) {
            if (covered(m.range.first)) continue
            add(entry(m.value, spanOf(m), ref, status0 = "unresolved",
                kind = "absolute", reason0 = "year_missing"))
        }
        val toks = ExtractionNumbers.tokens(low)
        val words = toks.map { it.word }
        var i = 0
        while (i < toks.size) {
            val (w, s, e) = toks[i]
            val nxt = if (i + 1 < words.size) words[i + 1] else ""
            if (covered(s)) { i++; continue }
            // N din age/pore, N days ago/later (digit or number word)
            val n: Int? = when {
                w.all { it.isDigit() } && w.length <= 6 -> w.toInt()
                w in ExtractionNumbers.ONES -> ExtractionNumbers.ONES[w]
                w in ExtractionNumbers.TENS -> ExtractionNumbers.TENS[w]
                else -> null
            }
            if (n != null && nxt in setOf("din", "day", "days", "দিন")) {
                val after = if (i + 2 < words.size) words[i + 2] else ""
                val end = if (i + 2 < toks.size) toks[i + 2].end else e
                if (after in setOf("age", "aage", "ago", "আগে")) {
                    add(entry(low.substring(s, end), s until end, ref,
                        offset = -n))
                    i += 3; continue
                }
                if (after in setOf("pore", "por", "later", "পরে")) {
                    add(entry(low.substring(s, end), s until end, ref,
                        offset = n))
                    i += 3; continue
                }
            }
            // week/month relatives are approximate, not exact dates
            if (w in setOf("goto", "agami", "last", "next", "গত", "আগামী") &&
                nxt in setOf("soptahe", "soptaho", "week", "সপ্তাহে",
                    "সপ্তাহ", "mase", "mashe", "month", "মাসে", "মাস")
            ) {
                val sign = if (w in setOf("goto", "last", "গত")) -1 else 1
                val days = if (nxt in setOf("soptahe", "soptaho", "week",
                        "সপ্তাহে", "সপ্তাহ")) 7 else 30
                val end = toks[i + 1].end
                add(entry(low.substring(s, end), s until end, ref,
                    offset = sign * days, status0 = "unresolved",
                    kind = "relative_approx", reason0 = "approximate_period"))
                i += 2; continue
            }
            // porshu / পরশু and bare kal / কাল are direction-ambiguous alone.
            // (Python's conditional expression here is convoluted; net effect:
            // bare porshu -> ambiguous, goto/agami porshu -> resolved below.)
            val prev = if (i > 0) words[i - 1] else null
            if (w in setOf("porshu", "পরশু") &&
                prev !in setOf("goto", "agami", "গত", "আগামী")
            ) {
                val cands = if (ref != null) {
                    listOf(ref.plusDays(-2).iso(), ref.plusDays(2).iso())
                } else emptyList()
                add(entry(w, s until e, ref, status0 = "ambiguous",
                    candidates = cands, reason0 = "porshu_direction"))
                i++; continue
            }
            if (prev in setOf("goto", "agami", "গত", "আগামী") &&
                w in setOf("porshu", "পরশু")
            ) {
                val sign = if (prev in setOf("goto", "গত")) -1 else 1
                val start = toks[i - 1].start
                add(entry(low.substring(start, e), start until e, ref,
                    offset = 2 * sign))
                i++; continue
            }
            if (w in setOf("kal", "কাল")) {
                val cands = if (ref != null) {
                    listOf(ref.plusDays(-1).iso(), ref.plusDays(1).iso())
                } else emptyList()
                add(entry(w, s until e, ref, status0 = "ambiguous",
                    candidates = cands, reason0 = "kal_direction"))
                i++; continue
            }
            if (w in RELATIVE) {
                add(entry(w, s until e, ref, offset = RELATIVE[w]))
                i++; continue
            }
            if (w in WEEKDAYS) {
                if (prev in setOf("agami", "next", "আগামী") && ref != null) {
                    val delta = Math.floorMod(
                        WEEKDAYS.getValue(w) - ref.weekday(), 7
                    ).let { if (it == 0) 7 else it }
                    val start = toks[i - 1].start
                    add(entry(low.substring(start, e), start until e, ref,
                        offset = delta))
                } else if (prev in setOf("goto", "last", "গত") && ref != null) {
                    val delta = -Math.floorMod(
                        ref.weekday() - WEEKDAYS.getValue(w), 7
                    ).let { if (it == 0) 7 else it }
                    val start = toks[i - 1].start
                    add(entry(low.substring(start, e), start until e, ref,
                        offset = delta))
                } else {
                    add(entry(w, s until e, ref, status0 = "ambiguous",
                        reason0 = "weekday_direction"))
                }
                i++; continue
            }
            i++
        }
        val sorted = dates.sortedBy { it.span?.first ?: 0 }
        return sorted to sorted.mapNotNull { it.span }
    }
}
