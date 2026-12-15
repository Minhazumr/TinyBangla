package tinymodel
/**
 * Parity port of shared_heads/temporal.py (2026-12-16): relative
 * dates/deadlines Bangla/Banglish/EN, deterministic. Ambiguous
 * direction/period stays ambiguous/unresolved, never guessed.
 * referenceDate is ISO yyyy-MM-dd supplied by the app; without it
 * offsets are kept and no ISO date is invented. Civil-date math is
 * hand-rolled (no java.time, matching Extraction.kt).
 */
data class TemporalEntry(
    var kind: String, var iso: String?, var time: String?,
    var datetime: String?, val offsetDays: Int?, var status: String,
    val surface: String, val span: IntRange,
    val candidates: List<String>, val reason: String?,
    var relation: String?,
)
object AgenticTemporal {
    private val RELATIVE = mapOf(
        "aj" to 0, "ajke" to 0, "ajker" to 0, "today" to 0, "আজ" to 0,
        "আজকে" to 0, "আজকের" to 0, "gotokal" to -1, "yesterday" to -1,
        "গতকাল" to -1, "agamikal" to 1, "tomorrow" to 1, "আগামীকাল" to 1)
    private val WEEKDAYS: Map<String, Int> = buildMap {
        listOf("monday shombar সোমবার", "tuesday mongolbar মঙ্গলবার",
            "wednesday budhbar বুধবার", "thursday brihoshpotibar বৃহস্পতিবার",
            "friday shukrobar শুক্রবার", "saturday shonibar শনিবার",
            "sunday robibar রবিবার").forEachIndexed { i, names ->
            for (n in names.split(" ")) {
                put(n, i)
                if (n.any { it.code > 127 }) put(n + "ের", i)
            }
        }
    }
    private val MONTHS: Map<String, Int> = buildMap {
        listOf("january jan জানুয়ারি", "february feb ফেব্রুয়ারি",
            "march mar মার্চ", "april apr এপ্রিল", "may মে", "june jun জুন",
            "july jul জুলাই", "august aug আগস্ট",
            "september sep সেপ্টেম্বর", "october oct অক্টোবর",
            "november nov নভেম্বর", "december dec ডিসেম্বর")
            .forEachIndexed { i, names ->
                for (n in names.split(" ")) put(n, i + 1)
            }
    }
    private val DAY_PARTS = mapOf(
        "sokal" to "morning", "সকাল" to "morning", "dupur" to "noon",
        "দুপুর" to "noon", "bikal" to "afternoon", "বিকাল" to "afternoon",
        "sondha" to "evening", "সন্ধ্যা" to "evening", "rat" to "night",
        "রাত" to "night")
    private val DEADLINE_AFTER = listOf(
        "er moddhe", "moddhe", "এর মধ্যে", "মধ্যে", "er age", "এর আগে",
        "deadline")
    private val DEADLINE_BEFORE = listOf("by", "before", "deadline")
    private val NUMBER_WORDS = mapOf(
        "ek" to 1, "dui" to 2, "tin" to 3, "char" to 4, "pach" to 5,
        "choy" to 6, "shat" to 7, "one" to 1, "two" to 2, "three" to 3,
        "four" to 4, "five" to 5, "six" to 6, "seven" to 7, "এক" to 1,
        "দুই" to 2, "তিন" to 3, "চার" to 4, "পাঁচ" to 5, "ছয়" to 6,
        "সাত" to 7)
    private val TOKEN = AgenticRegex.compile("""[^\s,;:!?।()']+""")
    private val TIME = AgenticRegex.compile("""\b(\d{1,2}):(\d{2})\s*(am|pm)?\b""")
    private val CLOCK = AgenticRegex.compile(
        """\b(\d{1,2})\s*(tay|টায়|tar|টার|am|pm)\b""")
    // days-from-civil (Howard Hinnant), epoch 1970-01-01 = Thursday.
    private fun daysFromCivil(y0: Int, m: Int, d: Int): Long {
        val y = if (m <= 2) y0 - 1 else y0
        val era = Math.floorDiv(y, 400)
        val yoe = y - era * 400
        val mp = (m + 9) % 12
        val doy = (153 * mp + 2) / 5 + d - 1
        val doe = yoe * 365 + yoe / 4 - yoe / 100 + doy
        return era * 146097L + doe - 719468L
    }
    private fun civilFromDays(z0: Long): Triple<Int, Int, Int> {
        val z = z0 + 719468L
        val era = Math.floorDiv(z, 146097L)
        val doe = z - era * 146097L
        val yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365
        val y = yoe + era * 400
        val doy = doe - (365 * yoe + yoe / 4 - yoe / 100)
        val mp = (5 * doy + 2) / 153
        val d = doy - (153 * mp + 2) / 5 + 1
        val m = if (mp < 10) mp + 3 else mp - 9
        return Triple((if (m <= 2) y + 1 else y).toInt(),
                      m.toInt(), d.toInt())
    }
    private fun isoOf(days: Long): String {
        val (y, m, d) = civilFromDays(days)
        return "%04d-%02d-%02d".format(y, m, d)
    }
    private fun parseIso(s: String): Long? {
        val p = s.split("-"); if (p.size != 3) return null
        val y = p[0].toIntOrNull() ?: return null
        val m = p[1].toIntOrNull() ?: return null
        val d = p[2].toIntOrNull() ?: return null
        if (!validDate(y, m, d)) return null
        return daysFromCivil(y, m, d)
    }
    private fun validDate(y: Int, m: Int, d: Int): Boolean {
        if (m !in 1..12 || d < 1) return false
        val leap = y % 4 == 0 && (y % 100 != 0 || y % 400 == 0)
        val dim = intArrayOf(31, if (leap) 29 else 28, 31, 30, 31, 30,
                             31, 31, 30, 31, 30, 31)[m - 1]
        return d <= dim
    }
    private fun weekday(days: Long): Int = // Monday=0
        Math.floorMod(days + 3, 7L).toInt()
    private fun entry(
        surface: String, span: IntRange, ref: Long?,
        offset: Int? = null, isoIn: String? = null,
        statusIn: String = "resolved", kind: String = "date",
        candidates: List<String> = emptyList(), reasonIn: String? = null,
        relation: String? = null,
    ): TemporalEntry {
        var iso = isoIn; var status = statusIn; var reason = reasonIn
        if (iso == null && offset != null && ref != null &&
            status == "resolved") iso = isoOf(ref + offset)
        if (iso == null && status == "resolved" && kind != "time") {
            status = "unresolved"
            if (reason == null) reason = "reference_date_missing"
        }
        return TemporalEntry(kind, iso, null, null, offset, status,
                             surface, span, candidates, reason, relation)
    }
    private data class Tok(val w: String, val s: Int, val e: Int)
    fun extractTemporal(text: String?,
                        referenceDate: String?): List<TemporalEntry> {
        val ref = referenceDate?.let { parseIso(it) }
        val low = agenticNormalise(text ?: "")
        val toks = ArrayList<Tok>()
        val tm = TOKEN.matcher(low)
        while (tm.find()) toks.add(Tok(tm.group(), tm.start(), tm.end()))
        val words = toks.map { it.w }
        val entries = ArrayList<TemporalEntry>()
        val taken = ArrayList<IntRange>()
        fun add(e: TemporalEntry) { entries.add(e); taken.add(e.span) }
        fun overlaps(s: Int, e: Int) =
            taken.any { s < it.last + 1 && it.first < e }
        val isoRe = AgenticRegex.compile("""\b(\d{4})-(\d{1,2})-(\d{1,2})\b""")
        val im = isoRe.matcher(low)
        while (im.find()) {
            val y = im.group(1).toInt(); val mo = im.group(2).toInt()
            val d = im.group(3).toInt()
            if (validDate(y, mo, d))
                add(entry(im.group(), im.start() until im.end(), ref,
                          isoIn = isoOf(daysFromCivil(y, mo, d))))
            else add(entry(im.group(), im.start() until im.end(), ref,
                           statusIn = "unresolved", reasonIn = "invalid_date"))
        }
        val mon = MONTHS.keys.sortedByDescending { it.length }
            .joinToString("|") { java.util.regex.Pattern.quote(it) }
        val monRe = AgenticRegex.compile(
            """\b(\d{1,2})\s+($mon)\s+(\d{4})\b""")
        val mm = monRe.matcher(low)
        while (mm.find()) {
            if (overlaps(mm.start(), mm.end())) continue
            val y = mm.group(3).toInt(); val mo = MONTHS[mm.group(2)]!!
            val d = mm.group(1).toInt()
            if (validDate(y, mo, d))
                add(entry(mm.group(), mm.start() until mm.end(), ref,
                          isoIn = isoOf(daysFromCivil(y, mo, d))))
            else add(entry(mm.group(), mm.start() until mm.end(), ref,
                           statusIn = "unresolved", reasonIn = "invalid_date"))
        }
        var i = 0
        while (i < toks.size) {
            val (w, s, e) = toks[i]
            val nxt = if (i + 1 < words.size) words[i + 1] else ""
            val prev = if (i > 0) words[i - 1] else ""
            if (overlaps(s, e)) { i++; continue }
            val n = if (w.all { it.isDigit() } && w.isNotEmpty())
                w.toIntOrNull() else NUMBER_WORDS[w]
            val unitDays = mapOf("din" to 1, "দিন" to 1, "day" to 1,
                "days" to 1, "soptaho" to 7, "সপ্তাহ" to 7, "week" to 7,
                "weeks" to 7, "mash" to 30, "মাস" to 30, "month" to 30,
                "months" to 30)
            if (n != null && nxt in unitDays) {
                val after = if (i + 2 < words.size) words[i + 2] else ""
                val spanEnd = if (after.isNotEmpty()) toks[i + 2].e
                              else toks[i + 1].e
                val approx = unitDays[nxt] == 30
                val surf = low.substring(s, spanEnd)
                when {
                    after in listOf("age", "aage", "আগে", "ago") -> {
                        add(entry(surf, s until spanEnd, ref,
                            offset = -n * unitDays[nxt]!!,
                            statusIn = if (approx) "unresolved" else "resolved",
                            kind = if (approx) "approx_period" else "date",
                            reasonIn = if (approx) "approximate_period" else null))
                        i += 3; continue
                    }
                    after in listOf("pore", "por", "পরে", "later") -> {
                        add(entry(surf, s until spanEnd, ref,
                            offset = n * unitDays[nxt]!!,
                            statusIn = if (approx) "unresolved" else "resolved",
                            kind = if (approx) "approx_period" else "date",
                            reasonIn = if (approx) "approximate_period" else null))
                        i += 3; continue
                    }
                    after in listOf("moddhe", "মধ্যে") ||
                        nxt + "er" == after -> {
                        add(entry(surf, s until spanEnd, ref,
                            offset = n * unitDays[nxt]!!, kind = "deadline",
                            relation = "by"))
                        i += 3; continue
                    }
                }
            }
            if (n != null && nxt in listOf("diner", "দিনের") &&
                (if (i + 2 < words.size) words[i + 2] else "") in
                    listOf("moddhe", "মধ্যে")) {
                val spanEnd = toks[i + 2].e
                add(entry(low.substring(s, spanEnd), s until spanEnd, ref,
                          offset = n, kind = "deadline", relation = "by"))
                i += 3; continue
            }
            if (w in listOf("ei", "agami", "goto", "this", "next", "last",
                            "এই", "আগামী", "গত") && nxt in listOf(
                    "soptahe", "soptaho", "week", "সপ্তাহে", "সপ্তাহ",
                    "mase", "mashe", "month", "মাসে", "মাস")) {
                val sign = if (w in listOf("goto", "last", "গত")) -1
                    else if (w in listOf("ei", "this", "এই")) 0 else 1
                val days = if (nxt in listOf("soptahe", "soptaho", "week",
                        "সপ্তাহে", "সপ্তাহ")) 7 else 30
                val spanEnd = toks[i + 1].e
                add(entry(low.substring(s, spanEnd), s until spanEnd, ref,
                          offset = sign * days, statusIn = "unresolved",
                          kind = "approx_period",
                          reasonIn = "approximate_period"))
                i += 2; continue
            }
            if (w in listOf("porshu", "পরশু", "kal", "কাল")) {
                if (prev in listOf("agami", "goto", "আগামী", "গত") &&
                    w in listOf("porshu", "পরশু")) {
                    val sign = if (prev in listOf("agami", "আগামী")) 1 else -1
                    val ss = toks[i - 1].s
                    add(entry(low.substring(ss, e), ss until e, ref,
                              offset = 2 * sign))
                } else {
                    val deltas = if (w in listOf("porshu", "পরশু"))
                        listOf(-2, 2) else listOf(-1, 1)
                    val cands = if (ref != null)
                        deltas.map { isoOf(ref + it) } else emptyList()
                    add(entry(w, s until e, ref, statusIn = "ambiguous",
                              candidates = cands,
                              reasonIn = "direction_ambiguous"))
                }
                i++; continue
            }
            if (w in RELATIVE) {
                add(entry(w, s until e, ref, offset = RELATIVE[w])); i++
                continue
            }
            if (w in WEEKDAYS) {
                val wd = WEEKDAYS[w]!!
                when {
                    prev in listOf("agami", "next", "আগামী") && ref != null -> {
                        var delta = Math.floorMod(wd - weekday(ref), 7)
                        if (delta == 0) delta = 7
                        val ss = toks[i - 1].s
                        add(entry(low.substring(ss, e), ss until e, ref,
                                  offset = delta))
                    }
                    prev in listOf("goto", "last", "গত") && ref != null -> {
                        var delta = Math.floorMod(weekday(ref) - wd, 7)
                        if (delta == 0) delta = 7
                        val ss = toks[i - 1].s
                        add(entry(low.substring(ss, e), ss until e, ref,
                                  offset = -delta))
                    }
                    prev in listOf("agami", "next", "আগামী", "goto",
                                   "last", "গত") ->
                        add(entry(w, s until e, ref,
                                  statusIn = "unresolved",
                                  reasonIn = "reference_date_missing"))
                    else -> {
                        val cands = if (ref != null) {
                            val fwd = Math.floorMod(wd - weekday(ref), 7)
                            val ds = if (fwd == 0)
                                sortedSetOf(fwd - 7, fwd, fwd + 7) - 0
                            else sortedSetOf(fwd - 7, fwd)
                            ds.map { isoOf(ref + it) }
                        } else emptyList()
                        add(entry(w, s until e, ref,
                                  statusIn = "ambiguous", candidates = cands,
                                  reasonIn = "weekday_direction"))
                    }
                }
                i++; continue
            }
            i++
        }
        applyDeadlineCues(low, entries)
        entries.addAll(extractTimes(low, toks))
        combine(entries)
        entries.sortBy { it.span.first }
        if (entries.isEmpty() && AgenticRegex.compile(
                """(?<!\w)(deadline|shesh tarikh|শেষ তারিখ)(?!\w)""")
                .matcher(low).find()) {
            entries.add(entry("deadline", 0 until 0, ref, kind = "deadline",
                              statusIn = "unresolved",
                              reasonIn = "deadline_date_missing"))
        }
        return entries
    }
    private fun applyDeadlineCues(low: String,
                                  entries: List<TemporalEntry>) {
        for (en in entries) {
            if (en.kind != "date") continue
            val s = en.span.first; val e = en.span.last + 1
            val after = low.substring(e, minOf(e + 16, low.length)).trim()
            val before = low.substring(maxOf(0, s - 16), s).trim()
            if (DEADLINE_AFTER.any { after.startsWith(it) } ||
                DEADLINE_BEFORE.any { before.endsWith(it) }) {
                en.relation = if (after.startsWith("er age") ||
                    after.startsWith("এর আগে") ||
                    before.endsWith("before")) "before" else "by"
                en.kind = "deadline"
            }
        }
    }
    private fun timeEntry(surface: String, span: IntRange,
                          time: String?, status: String,
                          reason: String? = null,
                          candidates: List<String> = emptyList()):
            TemporalEntry {
        val e = entry(surface, span, null, statusIn = status, kind = "time",
                      reasonIn = reason, candidates = candidates)
        e.time = time; return e
    }
    private fun extractTimes(low: String, toks: List<Tok>):
            List<TemporalEntry> {
        val out = ArrayList<TemporalEntry>()
        val spans = ArrayList<IntRange>()
        val tm = TIME.matcher(low)
        while (tm.find()) {
            var hour = tm.group(1).toInt(); val minute = tm.group(2).toInt()
            if (hour > 23 || minute > 59) {
                out.add(timeEntry(tm.group(), tm.start() until tm.end(),
                                  null, "unresolved", "invalid_time"))
                continue
            }
            if (tm.group(3) == "pm" && hour < 12) hour += 12
            if (tm.group(3) == "am" && hour == 12) hour = 0
            out.add(timeEntry(tm.group(), tm.start() until tm.end(),
                              "%02d:%02d".format(hour, minute), "resolved"))
            spans.add(tm.start() until tm.end())
        }
        val cm = CLOCK.matcher(low)
        while (cm.find()) {
            if (spans.any { it.first < cm.end() && cm.start() < it.last + 1 })
                continue
            val hour = cm.group(1).toInt(); val suffix = cm.group(2)
            if (hour > 12) {
                out.add(timeEntry(cm.group(), cm.start() until cm.end(),
                                  null, "unresolved", "invalid_time"))
                continue
            }
            if (suffix == "am" || suffix == "pm") {
                val h = hour % 12 + if (suffix == "pm") 12 else 0
                out.add(timeEntry(cm.group(), cm.start() until cm.end(),
                                  "%02d:00".format(h), "resolved"))
                continue
            }
            var part: String? = null
            for (t in toks) {
                if (t.e <= cm.start() && cm.start() - t.e <= 12 &&
                    t.w in DAY_PARTS) part = DAY_PARTS[t.w]
            }
            if (part == null) {
                val cands = listOf("%02d:00".format(hour % 12),
                                   "%02d:00".format(hour % 12 + 12))
                out.add(timeEntry(cm.group(), cm.start() until cm.end(),
                                  null, "ambiguous", "daypart_missing",
                                  cands))
            } else {
                var h = hour % 12 + if (part in listOf(
                        "afternoon", "evening", "night", "noon")) 12 else 0
                if (part == "noon" && hour == 12) h = 12
                out.add(timeEntry(cm.group(), cm.start() until cm.end(),
                                  "%02d:00".format(h), "resolved"))
            }
        }
        return out
    }
    private fun combine(entries: List<TemporalEntry>) {
        val dates = entries.filter {
            (it.kind == "date" || it.kind == "deadline") && it.iso != null }
        val times = entries.filter { it.kind == "time" && it.time != null }
        if (dates.size == 1 && times.size == 1) {
            dates[0].time = times[0].time
            dates[0].datetime = "${dates[0].iso}T${times[0].time}"
        }
    }
}
