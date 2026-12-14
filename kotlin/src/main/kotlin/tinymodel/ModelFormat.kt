package tinymodel

/**
 * TMDL v1 binary weights, written by tools/export_weights.py.
 * Layout (little-endian) is specified in that file and README.md.
 * The host supplies the bytes (Android: assets; JVM: file) and the label
 * lists from assets/model/labels.json -- the core has no I/O or JSON dep.
 */
enum class ModelMode(val code: Int) {
    PERSONAL(0),
    STORE(1);

    companion object {
        fun fromCode(code: Int): ModelMode =
            values().firstOrNull { it.code == code }
                ?: throw IllegalArgumentException("unknown mode code $code")
    }
}

class Head(
    val labels: List<String>,
    val scale: FloatArray,   // per class
    val bias: FloatArray,    // per class
    val q: ByteArray,        // int8 weights, row-major [class][dim]
    val dim: Int
) {
    /** Dequantized score per class: bias + sum_j Q[c][j]*scale[c]*x[j]. */
    fun scores(x: SparseVector, delta: Map<Int, FloatArray>? = null): FloatArray {
        val out = FloatArray(labels.size)
        for (c in labels.indices) {
            var acc = bias[c].toDouble()
            val base = c * dim
            val sc = scale[c].toDouble()
            for (k in x.ids.indices) {
                acc += q[base + x.ids[k]].toDouble() * sc * x.values[k].toDouble()
            }
            out[c] = acc.toFloat()
        }
        if (delta != null) {
            for (k in x.ids.indices) {
                val d = delta[x.ids[k]] ?: continue
                val v = x.values[k]
                for (c in labels.indices) out[c] += d[c] * v
            }
        }
        return out
    }
}

class ModelWeights(
    val mode: ModelMode,
    val dim: Int,
    val alpha: Float,
    val temperature: Float,
    val applySpellingNormalize: Boolean,
    val prependStorePrefix: Boolean,
    /** compat[intentIdx][categoryIdx] */
    val compat: Array<BooleanArray>,
    val intentHead: Head,
    val categoryHead: Head,
    /** CRC32 stored in the file; identifies the exact weights build. */
    val crc32: Long
) {
    val intents: List<String> get() = intentHead.labels
    val categories: List<String> get() = categoryHead.labels
}

object ModelFormat {
    const val FLAG_SPELLING = 1
    const val FLAG_STORE_PREFIX = 2
    private const val HEADER_SIZE = 28 // struct <4sHBBIHHffI

    fun parse(bytes: ByteArray, intents: List<String>, categories: List<String>): ModelWeights {
        require(bytes.size >= HEADER_SIZE + 4) { "model file too small: ${bytes.size}" }
        val r = Reader(bytes)
        val magic = r.bytes(4)
        require(magic.contentEquals(byteArrayOf('T'.code.toByte(), 'M'.code.toByte(),
            'D'.code.toByte(), 'L'.code.toByte()))) { "bad magic, not a TMDL file" }
        val version = r.u16()
        require(version == 1) { "unsupported TMDL version $version" }
        val mode = ModelMode.fromCode(r.u8())
        r.u8() // reserved
        val dim = r.u32().toInt()
        val nIntents = r.u16()
        val nCats = r.u16()
        val alpha = r.f32()
        val temperature = r.f32()
        val flags = r.u32().toInt()
        require(dim > 0) { "dim must be positive" }
        require(nIntents == intents.size) {
            "intent label count ${intents.size} != file $nIntents" }
        require(nCats == categories.size) {
            "category label count ${categories.size} != file $nCats" }
        require(alpha > 0f && temperature > 0f) { "alpha/temperature must be positive" }

        val rowBytes = (nCats + 7) / 8
        val compat = Array(nIntents) { BooleanArray(nCats) }
        for (i in 0 until nIntents) {
            for (b in 0 until rowBytes) {
                val byte = r.u8()
                for (bit in 0 until 8) {
                    val c = b * 8 + bit
                    if (c < nCats && (byte shr bit) and 1 == 1) compat[i][c] = true
                }
            }
        }
        val intentScale = FloatArray(nIntents) { r.f32() }
        val intentBias = FloatArray(nIntents) { r.f32() }
        val catScale = FloatArray(nCats) { r.f32() }
        val catBias = FloatArray(nCats) { r.f32() }
        val intentQ = r.bytes(nIntents * dim)
        val catQ = r.bytes(nCats * dim)
        val storedCrc = r.u32()
        require(r.exhausted()) { "trailing bytes after TMDL payload" }
        val actualCrc = crc32(bytes, bytes.size - 4)
        require(actualCrc == storedCrc) {
            "CRC32 mismatch: stored=$storedCrc computed=$actualCrc (corrupt/truncated file)" }
        return ModelWeights(
            mode = mode, dim = dim, alpha = alpha, temperature = temperature,
            applySpellingNormalize = flags and FLAG_SPELLING != 0,
            prependStorePrefix = flags and FLAG_STORE_PREFIX != 0,
            compat = compat,
            intentHead = Head(intents, intentScale, intentBias, intentQ, dim),
            categoryHead = Head(categories, catScale, catBias, catQ, dim),
            crc32 = storedCrc
        )
    }

    /** Standard CRC-32 (IEEE, as zlib.crc32), pure Kotlin. */
    fun crc32(bytes: ByteArray, length: Int = bytes.size): Long {
        var crc = 0xFFFFFFFFL
        for (i in 0 until length) {
            crc = crc xor (bytes[i].toLong() and 0xff)
            repeat(8) {
                crc = if (crc and 1L != 0L) (crc ushr 1) xor 0xEDB88320L else crc ushr 1
            }
        }
        return crc xor 0xFFFFFFFFL
    }

    private class Reader(private val bytes: ByteArray) {
        private var pos = 0
        fun exhausted(): Boolean = pos == bytes.size
        fun bytes(n: Int): ByteArray {
            require(pos + n <= bytes.size) { "unexpected end of model file" }
            val out = bytes.copyOfRange(pos, pos + n)
            pos += n
            return out
        }
        fun u8(): Int {
            require(pos < bytes.size) { "unexpected end of model file" }
            return bytes[pos++].toInt() and 0xff
        }
        fun u16(): Int = u8() or (u8() shl 8)
        fun u32(): Long =
            u8().toLong() or (u8().toLong() shl 8) or
                (u8().toLong() shl 16) or (u8().toLong() shl 24)
        fun f32(): Float = Float.fromBits(u32().toInt())
    }
}
