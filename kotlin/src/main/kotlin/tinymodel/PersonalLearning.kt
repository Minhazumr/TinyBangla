package tinymodel

import kotlin.math.ln
import kotlin.math.min

/**
 * On-device personal learning. Rules, by construction:
 *  - Updates happen ONLY from [ExplicitCorrection]s the user confirmed
 *    (userConfirmed must be true). There is no API to learn from a
 *    prediction, an accepted suggestion, or any implicit signal.
 *  - Base weights are never mutated. Learning is a sparse delta overlay
 *    per head plus a personal lexicon, both bounded in size, both fully
 *    removable via [reset].
 *  - State is bound to one weights build (mode + dim + CRC32). Importing
 *    state exported against different weights throws instead of silently
 *    applying deltas to the wrong features/labels.
 *
 * Update rule per correction: one SGD step on softmax cross-entropy over
 * the delta overlay only (gradient = p - y on each head), L2 decay toward
 * zero on touched entries, per-entry clipping. Lexicon: content tokens of
 * the corrected text gain a count for the corrected (intent, category);
 * at predict time a present token adds a capped log-count boost to that
 * pair's joint score. This is a small local adaptation, not retraining;
 * its effect size is config, and it is unmeasured on real user data.
 *
 * Threading: mutators are synchronized; predict() reading the overlay
 * concurrently with learn() is not guaranteed consistent -- serialize
 * access in the host (e.g. single-threaded executor) if that matters.
 */
data class ExplicitCorrection(
    val text: String,
    val intent: String,
    val category: String,
    /** Must be true: the user explicitly confirmed this label. */
    val userConfirmed: Boolean
)

data class PersonalLearningConfig(
    val learningRate: Float = 0.5f,
    val l2Decay: Float = 0.001f,
    val deltaClip: Float = 2.0f,
    val lexiconWeight: Float = 0.35f,
    val maxLexiconBoost: Float = 1.2f,
    val maxDeltaFeaturesPerHead: Int = 20_000,
    val maxLexiconTokens: Int = 5_000
)

/** Persistence seam: host stores opaque bytes (file/DataStore/etc.). */
interface PersonalStateStore {
    fun load(): ByteArray?
    fun save(state: ByteArray)
    fun clear()
}

class InMemoryPersonalStateStore : PersonalStateStore {
    private var state: ByteArray? = null
    override fun load(): ByteArray? = state?.copyOf()
    override fun save(state: ByteArray) { this.state = state.copyOf() }
    override fun clear() { state = null }
}

class PersonalLearning(
    private val weights: ModelWeights,
    private val config: PersonalLearningConfig = PersonalLearningConfig()
) {
    private val intentDelta = HashMap<Int, FloatArray>()
    private val categoryDelta = HashMap<Int, FloatArray>()
    // token -> ((intentIdx, categoryIdx) -> count)
    private val lexicon = HashMap<String, HashMap<Pair<Int, Int>, Int>>()

    /** Monotonic mutation counter; increments on learn/addLexicon/reset. */
    var stateVersion: Long = 0L
        private set
    var correctionCount: Int = 0
        private set

    val fingerprint: String =
        "${weights.mode.name.lowercase()}:dim=${weights.dim}:crc=${weights.crc32}"

    fun intentDelta(): Map<Int, FloatArray> = intentDelta
    fun categoryDelta(): Map<Int, FloatArray> = categoryDelta
    fun lexiconSize(): Int = lexicon.size
    fun deltaFeatureCount(): Int = intentDelta.size + categoryDelta.size

    @Synchronized
    fun learn(correction: ExplicitCorrection) {
        require(correction.userConfirmed) {
            "refusing to learn: correction was not explicitly confirmed by the user" }
        val ii = weights.intents.indexOf(correction.intent)
        val ci = weights.categories.indexOf(correction.category)
        require(ii >= 0) { "unknown intent '${correction.intent}'" }
        require(ci >= 0) { "unknown category '${correction.category}'" }
        require(weights.compat[ii][ci]) {
            "incompatible pair ${correction.intent}/${correction.category}" }
        val t = preprocess(correction.text)
        val x = Features.extract(t, weights.dim)
        updateHead(weights.intentHead, intentDelta, x, ii)
        updateHead(weights.categoryHead, categoryDelta, x, ci)
        for (token in contentTokens(t)) {
            val byPair = lexicon.getOrPut(token) { HashMap() }
            val key = ii to ci
            byPair[key] = (byPair[key] ?: 0) + 1
        }
        prune()
        correctionCount++
        stateVersion++
    }

    /** Explicit user-taught token, e.g. a shop name meaning one category. */
    @Synchronized
    fun addLexiconEntry(token: String, intent: String, category: String,
                        userConfirmed: Boolean) {
        require(userConfirmed) { "refusing lexicon entry without user confirmation" }
        val ii = weights.intents.indexOf(intent)
        val ci = weights.categories.indexOf(category)
        require(ii >= 0 && ci >= 0 && weights.compat[ii][ci]) {
            "unknown or incompatible pair $intent/$category" }
        val key = token.lowercase().trim()
        require(key.isNotEmpty()) { "empty lexicon token" }
        val byPair = lexicon.getOrPut(key) { HashMap() }
        val pair = ii to ci
        byPair[pair] = (byPair[pair] ?: 0) + 1
        prune()
        stateVersion++
    }

    /** Joint-score boosts for lexicon tokens present in [preprocessedText]. */
    fun lexiconBoosts(
        preprocessedText: String
    ): Map<Pair<Int, Int>, Pair<Float, List<String>>> {
        if (lexicon.isEmpty()) return emptyMap()
        val out = HashMap<Pair<Int, Int>, Pair<Float, MutableList<String>>>()
        for (token in contentTokens(preprocessedText).distinct()) {
            val byPair = lexicon[token] ?: continue
            for ((pair, count) in byPair) {
                if (!weights.compat[pair.first][pair.second]) continue
                val boost = min(config.maxLexiconBoost,
                    config.lexiconWeight * ln(1.0 + count).toFloat())
                val prev = out[pair]
                out[pair] = if (prev == null) {
                    boost to mutableListOf(token)
                } else {
                    min(config.maxLexiconBoost, prev.first + boost) to
                        prev.second.apply { add(token) }
                }
            }
        }
        return out
    }

    @Synchronized
    fun reset() {
        intentDelta.clear()
        categoryDelta.clear()
        lexicon.clear()
        correctionCount = 0
        stateVersion++
    }

    fun persistTo(store: PersonalStateStore) = store.save(exportState())

    /** Returns false when the store holds no state. */
    @Synchronized
    fun restoreFrom(store: PersonalStateStore): Boolean {
        val bytes = store.load() ?: return false
        importState(bytes)
        return true
    }

    // ---- serialization: TPS1, little-endian, CRC32 trailer ----
    // magic "TPS1", version u16=1, mode u8, reserved u8, dim u32,
    // weightsCrc u32, stateVersion u64, correctionCount u32,
    // nIntents u16, nCategories u16,
    // intentDelta: count u32, per entry fid u32 + f32[nIntents]
    // categoryDelta: count u32, per entry fid u32 + f32[nCategories]
    // lexicon: count u32, per entry tokenLen u16 + utf8 + intent u16 +
    //          category u16 + count u32
    // crc32 u32 over all preceding bytes
    @Synchronized
    fun exportState(): ByteArray {
        val w = Writer()
        w.bytes(byteArrayOf('T'.code.toByte(), 'P'.code.toByte(),
            'S'.code.toByte(), '1'.code.toByte()))
        w.u16(1); w.u8(weights.mode.code); w.u8(0)
        w.u32(weights.dim.toLong()); w.u32(weights.crc32)
        w.u64(stateVersion); w.u32(correctionCount.toLong())
        w.u16(weights.intents.size); w.u16(weights.categories.size)
        writeDelta(w, intentDelta, weights.intents.size)
        writeDelta(w, categoryDelta, weights.categories.size)
        var entries = 0
        for ((_, byPair) in lexicon) entries += byPair.size
        w.u32(entries.toLong())
        for ((token, byPair) in lexicon.toSortedMap()) {
            val tb = token.encodeToByteArray()
            for ((pair, count) in byPair) {
                w.u16(tb.size); w.bytes(tb)
                w.u16(pair.first); w.u16(pair.second); w.u32(count.toLong())
            }
        }
        val body = w.toByteArray()
        val crc = ModelFormat.crc32(body)
        return body + byteArrayOf(
            (crc and 0xff).toByte(), ((crc ushr 8) and 0xff).toByte(),
            ((crc ushr 16) and 0xff).toByte(), ((crc ushr 24) and 0xff).toByte())
    }

    @Synchronized
    fun importState(bytes: ByteArray) {
        require(bytes.size >= 4) { "personal state too small" }
        val stored = (bytes[bytes.size - 4].toLong() and 0xff) or
            ((bytes[bytes.size - 3].toLong() and 0xff) shl 8) or
            ((bytes[bytes.size - 2].toLong() and 0xff) shl 16) or
            ((bytes[bytes.size - 1].toLong() and 0xff) shl 24)
        require(ModelFormat.crc32(bytes, bytes.size - 4) == stored) {
            "personal state CRC32 mismatch" }
        val r = Reader(bytes, bytes.size - 4)
        val magic = r.bytes(4)
        require(magic.contentEquals(byteArrayOf('T'.code.toByte(), 'P'.code.toByte(),
            'S'.code.toByte(), '1'.code.toByte()))) { "bad personal-state magic" }
        require(r.u16() == 1) { "unsupported personal-state version" }
        val mode = ModelMode.fromCode(r.u8()); r.u8()
        val dim = r.u32().toInt()
        val crc = r.u32()
        require(mode == weights.mode && dim == weights.dim && crc == weights.crc32) {
            "personal state was exported for different weights " +
                "($mode dim=$dim crc=$crc) than current ($fingerprint)" }
        val version = r.u64()
        val corrections = r.u32().toInt()
        require(r.u16() == weights.intents.size && r.u16() == weights.categories.size) {
            "personal state label counts do not match weights" }
        val newIntent = readDelta(r, weights.intents.size)
        val newCat = readDelta(r, weights.categories.size)
        val newLexicon = HashMap<String, HashMap<Pair<Int, Int>, Int>>()
        val nLex = r.u32().toInt()
        repeat(nLex) {
            val token = r.bytes(r.u16()).decodeToString()
            val pair = r.u16() to r.u16()
            val count = r.u32().toInt()
            require(pair.first in weights.intents.indices &&
                pair.second in weights.categories.indices) { "lexicon pair out of range" }
            newLexicon.getOrPut(token) { HashMap() }[pair] = count
        }
        require(r.exhausted()) { "trailing bytes in personal state" }
        intentDelta.clear(); intentDelta.putAll(newIntent)
        categoryDelta.clear(); categoryDelta.putAll(newCat)
        lexicon.clear(); lexicon.putAll(newLexicon)
        stateVersion = version
        correctionCount = corrections
    }

    private fun preprocess(text: String): String {
        var t = text
        if (weights.prependStorePrefix && !t.startsWith("[MODE=STORE]")) {
            t = "[MODE=STORE] $t"
        }
        if (weights.applySpellingNormalize) t = Spelling.normalize(t)
        return t
    }

    private fun updateHead(head: Head, delta: HashMap<Int, FloatArray>,
                           x: SparseVector, target: Int) {
        val scores = head.scores(x, delta)
        val logP = TinyModel.logSoftmax(scores)
        val grad = FloatArray(scores.size) { kotlin.math.exp(logP[it].toDouble()).toFloat() }
        grad[target] -= 1f
        val decay = 1f - config.learningRate * config.l2Decay
        for (k in x.ids.indices) {
            val d = delta.getOrPut(x.ids[k]) { FloatArray(scores.size) }
            val v = x.values[k]
            for (c in d.indices) {
                d[c] = (d[c] * decay - config.learningRate * grad[c] * v)
                    .coerceIn(-config.deltaClip, config.deltaClip)
            }
        }
    }

    private fun prune() {
        pruneDelta(intentDelta); pruneDelta(categoryDelta)
        if (lexicon.size > config.maxLexiconTokens) {
            val sorted = lexicon.entries.sortedWith(
                compareBy({ it.value.values.sum() }, { it.key }))
            var excess = lexicon.size - config.maxLexiconTokens
            for (e in sorted) {
                if (excess-- <= 0) break
                lexicon.remove(e.key)
            }
        }
    }

    private fun pruneDelta(delta: HashMap<Int, FloatArray>) {
        if (delta.size <= config.maxDeltaFeaturesPerHead) return
        val sorted = delta.entries.sortedWith(compareBy(
            { e -> e.value.fold(0f) { acc, v -> maxOf(acc, kotlin.math.abs(v)) } },
            { it.key }))
        var excess = delta.size - config.maxDeltaFeaturesPerHead
        for (e in sorted) {
            if (excess-- <= 0) break
            delta.remove(e.key)
        }
    }

    private fun writeDelta(w: Writer, delta: Map<Int, FloatArray>, width: Int) {
        w.u32(delta.size.toLong())
        for ((fid, values) in delta.toSortedMap()) {
            require(values.size == width)
            w.u32(fid.toLong())
            for (v in values) w.f32(v)
        }
    }

    private fun readDelta(r: Reader, width: Int): HashMap<Int, FloatArray> {
        val out = HashMap<Int, FloatArray>()
        repeat(r.u32().toInt()) {
            val fid = r.u32().toInt()
            require(fid in 0 until weights.dim) { "delta feature id out of range" }
            out[fid] = FloatArray(width) { r.f32() }
        }
        return out
    }

    companion object {
        // Function words / units that carry no category signal for lexicon.
        private val STOP = setOf(
            "the", "for", "and", "with", "from", "today", "taka", "tk",
            "khoroch", "dilam", "pelam", "ajke", "mode", "store",
            "টাকা", "খরচ", "আজ", "আজকে", "দিলাম", "পেলাম", "এর", "কে", "এ"
        )

        /** Lowercased letter/digit tokens, length >= 3, no pure amounts. */
        fun contentTokens(text: String): List<String> {
            val out = ArrayList<String>()
            val cur = StringBuilder()
            fun flush() {
                if (cur.isNotEmpty()) {
                    val tok = cur.toString()
                    if (tok.length >= 3 && tok !in STOP &&
                        tok.any { it.isLetter() }) out.add(tok)
                    cur.setLength(0)
                }
            }
            for (ch in text.lowercase()) {
                if (ch.isLetterOrDigit()) cur.append(ch) else flush()
            }
            flush()
            return out
        }
    }

    private class Writer {
        private val buf = ArrayList<Byte>()
        fun bytes(b: ByteArray) { for (x in b) buf.add(x) }
        fun u8(v: Int) { buf.add((v and 0xff).toByte()) }
        fun u16(v: Int) { u8(v); u8(v ushr 8) }
        fun u32(v: Long) { for (i in 0 until 4) u8((v ushr (8 * i)).toInt()) }
        fun u64(v: Long) { for (i in 0 until 8) u8((v ushr (8 * i)).toInt()) }
        fun f32(v: Float) = u32(v.toRawBits().toLong() and 0xFFFFFFFFL)
        fun toByteArray(): ByteArray = ByteArray(buf.size) { buf[it] }
    }

    private class Reader(private val bytes: ByteArray, private val limit: Int) {
        private var pos = 0
        fun exhausted(): Boolean = pos == limit
        fun bytes(n: Int): ByteArray {
            require(n >= 0 && pos + n <= limit) { "unexpected end of personal state" }
            val out = bytes.copyOfRange(pos, pos + n)
            pos += n
            return out
        }
        fun u8(): Int {
            require(pos < limit) { "unexpected end of personal state" }
            return bytes[pos++].toInt() and 0xff
        }
        fun u16(): Int = u8() or (u8() shl 8)
        fun u32(): Long = u8().toLong() or (u8().toLong() shl 8) or
            (u8().toLong() shl 16) or (u8().toLong() shl 24)
        fun u64(): Long {
            var v = 0L
            for (i in 0 until 8) v = v or (u8().toLong() shl (8 * i))
            return v
        }
        fun f32(): Float = Float.fromBits(u32().toInt())
    }
}
