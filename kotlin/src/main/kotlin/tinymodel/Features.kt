package tinymodel

import kotlin.math.sqrt

/** Sparse hashed feature vector: ids sorted ascending, values L2-normalized. */
class SparseVector(val ids: IntArray, val values: FloatArray) {
    val size: Int get() = ids.size
}

/**
 * Feature hashing, matching the function the exported weights were trained
 * with. That is features_v3 in train_v3.py (it overrides train.py's
 * `features`; train_v4/train_v5 reuse it). Base train.py features are a
 * subset: char 2-6 grams, word uni/bi-grams, amount mask, MD5 hash, L2
 * norm. features_v3 additionally emits, per word of length >= 4,
 * suf3=/suf4=/pre3=, a shape=bn or shape=lat marker, and first=/last=
 * markers. Omitting those would silently change every score, so they are
 * included here. Exact steps (Python semantics):
 *
 *   s = " " + collapse-whitespace(lowercase(trim(text))) + " "
 *   s = replace regex [0-9০-৯,]+ with "#"        (amount masking)
 *   char n-grams n=2..6 over s (code points, like Python str slicing)
 *   words = s.split()  (whitespace); word unigrams + adjacent bigrams
 *   per word: len>=4 -> suf3/suf4/pre3; any code point in U+0980..U+09FF
 *             -> "shape=bn", else if word.isalpha() -> "shape=lat"
 *   "first="+words[0], "last="+words[-1] if any word
 *   id = int(md5(feature.encode('utf-8')).hexdigest()[:8], 16) % dim
 *   value = count per id, vector L2-normalized
 *
 * Known cross-language edges: Python str.lower()/isalpha()/\s are Unicode
 * based; Kotlin lowercase() (locale-invariant) and Char.isLetter() are
 * close but not identical for exotic code points, and whitespace collapse
 * here uses Char.isWhitespace(). Training/inference text is
 * English/Bangla/Banglish, where these agree. Empty/blank text yields the
 * two-space string, char grams of spaces, and no words -- same as Python.
 */
object Features {
    fun extract(text: String, dim: Int): SparseVector {
        require(dim > 0) { "dim must be positive" }
        val collapsed = collapseWhitespace(text.lowercase().trim())
        val masked = maskAmounts(" $collapsed ")
        val counts = HashMap<Int, Float>()
        fun add(feature: String) {
            val id = (Md5.first8HexValue(feature.encodeToByteArray()) % dim).toInt()
            counts[id] = (counts[id] ?: 0f) + 1f
        }
        // Char n-grams over code points (Python slices code points, not
        // UTF-16 units; differs only for astral characters such as emoji).
        val cps = codePoints(masked)
        for (n in 2..6) {
            if (cps.size < n) continue
            for (i in 0..cps.size - n) {
                add(stringOf(cps, i, n))
            }
        }
        val words = masked.split(' ').filter { it.isNotEmpty() }
        for (w in words) add(w)
        for (i in 0 until words.size - 1) add(words[i] + " " + words[i + 1])
        for (w in words) {
            val wcps = codePoints(w)
            if (wcps.size >= 4) {
                add("suf3=" + stringOf(wcps, wcps.size - 3, 3))
                add("suf4=" + stringOf(wcps, wcps.size - 4, 4))
                add("pre3=" + stringOf(wcps, 0, 3))
            }
            if (wcps.any { it in 0x0980..0x09FF }) {
                add("shape=bn")
            } else if (w.all { it.isLetter() }) {
                // Python w.isalpha(): non-empty and all letters. Words here
                // are non-empty by construction.
                add("shape=lat")
            }
        }
        if (words.isNotEmpty()) {
            add("first=" + words.first())
            add("last=" + words.last())
        }
        val ids = counts.keys.sorted().toIntArray()
        val values = FloatArray(ids.size) { counts.getValue(ids[it]) }
        var norm = 0.0
        for (v in values) norm += v.toDouble() * v.toDouble()
        norm = sqrt(norm)
        // Python divides by the norm unconditionally; norm is 0 only if
        // there are no features, which cannot happen (padded spaces give
        // char grams). Guard anyway to avoid NaN scores on hostile input.
        if (norm > 0.0) {
            for (i in values.indices) values[i] = (values[i] / norm).toFloat()
        }
        return SparseVector(ids, values)
    }

    /** Python re.sub(r'\s+', ' ', s) equivalent for the input domain. */
    private fun collapseWhitespace(s: String): String {
        val out = StringBuilder(s.length)
        var inWs = false
        for (ch in s) {
            if (ch.isWhitespace()) {
                if (!inWs) out.append(' ')
                inWs = true
            } else {
                out.append(ch)
                inWs = false
            }
        }
        return out.toString()
    }

    /** Python re.sub(r'[0-9০-৯,]+', '#', s): ASCII + Bangla digits, commas. */
    private fun maskAmounts(s: String): String {
        val out = StringBuilder(s.length)
        var inRun = false
        for (ch in s) {
            val maskable = ch in '0'..'9' || ch in '০'..'৯' || ch == ','
            if (maskable) {
                if (!inRun) out.append('#')
                inRun = true
            } else {
                out.append(ch)
                inRun = false
            }
        }
        return out.toString()
    }

    private fun codePoints(s: String): IntArray {
        val out = ArrayList<Int>(s.length)
        var i = 0
        while (i < s.length) {
            val hi = s[i]
            if (hi.isHighSurrogate() && i + 1 < s.length && s[i + 1].isLowSurrogate()) {
                out.add(0x10000 + ((hi.code - 0xD800) shl 10) + (s[i + 1].code - 0xDC00))
                i += 2
            } else {
                out.add(hi.code)
                i++
            }
        }
        return out.toIntArray()
    }

    private fun stringOf(cps: IntArray, start: Int, length: Int): String {
        val sb = StringBuilder(length)
        for (i in start until start + length) {
            val cp = cps[i]
            if (cp < 0x10000) {
                sb.append(cp.toChar())
            } else {
                val v = cp - 0x10000
                sb.append((0xD800 + (v shr 10)).toChar())
                sb.append((0xDC00 + (v and 0x3FF)).toChar())
            }
        }
        return sb.toString()
    }
}
