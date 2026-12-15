package tinymodel

import java.util.zip.CRC32
import java.util.zip.DataFormatException
import java.util.zip.Inflater

/**
 * TMDL binary weights. V1 is written by tools/export_weights.py; v2 is a
 * lossless sparse/compressed transcoding of a v1 file (tools/tmdl_v2.py,
 * docs/TMDL-V2.md) and decodes to the identical dense weights. Shipped
 * assets are still v1; the v2 reader is additive and changes no default.
 * Layouts (little-endian) are specified in those files and README.md.
 * The host supplies the bytes (Android: assets; JVM: file) and the label
 * lists from assets/model/labels.json -- the core has no I/O or JSON dep.
 * `java.util.zip` (Inflater/CRC32, v2 path only) is platform API on both
 * the JVM and Android (API 1+), not a new dependency.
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
    /**
     * CRC32 of the v1 body; identifies the exact weights build. For a v2
     * file this is the recorded original-v1 CRC, so the fingerprint (and
     * any personal-learning state bound to it) is identical whichever
     * encoding the same weights were loaded from.
     */
    val crc32: Long
) {
    val intents: List<String> get() = intentHead.labels
    val categories: List<String> get() = categoryHead.labels
}

object ModelFormat {
    const val FLAG_SPELLING = 1
    const val FLAG_STORE_PREFIX = 2
    private const val HEADER_SIZE = 28 // struct <4sHBBIHHffI
    private const val V2_SECTION_SIZE = 24 // struct <B3sIIIII
    // Zip-bomb guard, as tools/tmdl_v2.py: refuse absurd claimed models
    // before inflating or allocating anything. Shipped files are ~2.7 MB.
    private const val MAX_ORIG_LEN = 64L * 1024 * 1024

    fun parse(bytes: ByteArray, intents: List<String>, categories: List<String>): ModelWeights {
        require(bytes.size >= HEADER_SIZE + 4) { "model file too small: ${bytes.size}" }
        val r = Reader(bytes)
        val magic = r.bytes(4)
        require(magic.contentEquals(byteArrayOf('T'.code.toByte(), 'M'.code.toByte(),
            'D'.code.toByte(), 'L'.code.toByte()))) { "bad magic, not a TMDL file" }
        val version = r.u16()
        require(version == 1 || version == 2) { "unsupported TMDL version $version" }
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
        val intentQ: ByteArray
        val catQ: ByteArray
        val storedCrc: Long
        if (version == 1) {
            intentQ = r.bytes(nIntents * dim)
            catQ = r.bytes(nCats * dim)
            storedCrc = r.u32()
            require(r.exhausted()) { "trailing bytes after TMDL payload" }
            val actualCrc = crc32(bytes, bytes.size - 4)
            require(actualCrc == storedCrc) {
                "CRC32 mismatch: stored=$storedCrc computed=$actualCrc (corrupt/truncated file)" }
        } else {
            val decoded = decodeV2(bytes, r, dim, nIntents, nCats)
            intentQ = decoded.first
            catQ = decoded.second
            storedCrc = decoded.third
        }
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

    /**
     * Decode the v2 weight section (reader is positioned just after the
     * compat/scales/biases, which are verbatim v1) to dense intent/category
     * Q arrays plus the original v1 CRC. Mirrors tools/tmdl_v2.py
     * decode_v2 validation exactly: structure, caps and both CRCs are
     * checked before anything is inflated, inflated lengths are exact and
     * bounded, bitmap padding bits must be zero, popcount must equal nnz,
     * and the reconstructed v1 body must reproduce orig_len/orig_crc32.
     *
     * Cold load: decode-to-dense, so steady-state RAM is the v1 arrays;
     * transient extra is the inflated bitmap+values (sparse-deflate only;
     * raw/sparse-raw read in place). The v1 body is never materialised --
     * its CRC is computed over header/meta/Q pieces. Parse once, off the
     * main thread, as with v1 (see ANDROID_ADAPTER.md).
     */
    private fun decodeV2(
        bytes: ByteArray, r: Reader, dim: Int, nIntents: Int, nCats: Int
    ): Triple<ByteArray, ByteArray, Long> {
        val metaEnd = r.position
        require(bytes.size >= metaEnd + V2_SECTION_SIZE + 4) {
            "v2 file too small for section header" }
        val encoding = r.u8()
        val reserved = r.bytes(3)
        require(reserved.all { it == 0.toByte() }) {
            "v2 section reserved bytes must be zero" }
        val nnz = r.u32()
        val s1Len = r.u32()
        val s2Len = r.u32()
        val origLen = r.u32()
        val origCrc = r.u32()
        require(encoding in 0..2) { "unknown v2 encoding $encoding" }
        val rows = nIntents + nCats
        val weightsLen = rows.toLong() * dim
        require(origLen <= MAX_ORIG_LEN) {
            "v2 orig_len $origLen over sanity cap $MAX_ORIG_LEN" }
        require(origLen == metaEnd + weightsLen + 4) {
            "v2 orig_len $origLen != expected ${metaEnd + weightsLen + 4} for header dims" }
        require(nnz <= weightsLen) { "v2 nnz $nnz exceeds weight count $weightsLen" }
        val streamStart = r.position
        require(bytes.size.toLong() == streamStart + s1Len + s2Len + 4) {
            "v2 length does not match section stream lengths (truncated or trailing bytes)" }
        // Stream lengths now fit Int: they sum to less than the file size.
        val s1Off = streamStart
        val s2Off = streamStart + s1Len.toInt()
        val trailerCrc = u32At(bytes, bytes.size - 4)
        val fileCrc = CRC32().apply { update(bytes, 0, bytes.size - 4) }.value
        require(fileCrc == trailerCrc) {
            "v2 CRC32 mismatch: stored=$trailerCrc computed=$fileCrc (corrupt/truncated file)" }

        val intentQ: ByteArray
        val catQ: ByteArray
        when (encoding) {
            0 -> { // raw: stream1 = intent_Q then cat_Q, stream2 empty
                require(s2Len == 0L && s1Len == weightsLen) {
                    "v2 raw encoding stream lengths wrong" }
                var nonZero = 0L
                for (i in s1Off until s1Off + s1Len.toInt()) {
                    if (bytes[i] != 0.toByte()) nonZero++
                }
                require(nonZero == nnz) { "v2 nnz does not match raw weights" }
                intentQ = bytes.copyOfRange(s1Off, s1Off + nIntents * dim)
                catQ = bytes.copyOfRange(s1Off + nIntents * dim, s2Off)
            }
            else -> { // sparse: feature-major bitmap + non-zero values
                val bitmapLen = dim.toLong() * ((rows + 7) / 8)
                val bitmap: ByteArray
                val bitmapOff: Int
                val values: ByteArray
                val valuesOff: Int
                if (encoding == 1) { // sparse-raw, read in place
                    require(s1Len == bitmapLen) {
                        "v2 bitmap length $s1Len != $bitmapLen" }
                    require(s2Len == nnz) { "v2 values length $s2Len != nnz $nnz" }
                    bitmap = bytes; bitmapOff = s1Off
                    values = bytes; valuesOff = s2Off
                } else { // sparse-deflate: zlib-wrapped streams
                    bitmap = inflateExact(bytes, s1Off, s1Len.toInt(),
                        bitmapLen.toInt(), "bitmap"); bitmapOff = 0
                    values = inflateExact(bytes, s2Off, s2Len.toInt(),
                        nnz.toInt(), "values"); valuesOff = 0
                }
                val scattered = scatterSparse(bitmap, bitmapOff, values,
                    valuesOff, dim, nIntents, rows, nnz)
                intentQ = scattered.first
                catQ = scattered.second
            }
        }

        // Reconstructed v1 body CRC, without materialising the v1 file:
        // header with version reset to 1, verbatim meta, dense Q arrays.
        val header = bytes.copyOfRange(0, HEADER_SIZE)
        header[4] = 1; header[5] = 0
        val rebuiltCrc = CRC32().apply {
            update(header)
            update(bytes, HEADER_SIZE, metaEnd - HEADER_SIZE)
            update(intentQ)
            update(catQ)
        }.value
        require(rebuiltCrc == origCrc) {
            "rebuilt v1 does not reproduce orig_crc32: stored=$origCrc computed=$rebuiltCrc" }
        return Triple(intentQ, catQ, origCrc)
    }

    /** Scatter feature-major bitmap+values into dense per-head Q arrays. */
    private fun scatterSparse(
        bitmap: ByteArray, bitmapOff: Int, values: ByteArray, valuesOff: Int,
        dim: Int, nIntents: Int, rows: Int, nnz: Long
    ): Pair<ByteArray, ByteArray> {
        val intentQ = ByteArray(nIntents * dim)
        val catQ = ByteArray((rows - nIntents) * dim)
        val rowBytes = (rows + 7) / 8
        val padMask = if (rows % 8 == 0) 0 else 0xFF shl (rows % 8)
        var vi = 0
        for (j in 0 until dim) {
            val base = bitmapOff + j * rowBytes
            if (padMask != 0) {
                require(bitmap[base + rowBytes - 1].toInt() and padMask == 0) {
                    "non-zero padding bit in v2 bitmap" }
            }
            for (b in 0 until rowBytes) {
                var bits = bitmap[base + b].toInt() and 0xff
                while (bits != 0) {
                    val row = b * 8 + bits.countTrailingZeroBits()
                    require(vi.toLong() < nnz) {
                        "v2 bitmap popcount exceeds nnz $nnz" }
                    val v = values[valuesOff + vi++]
                    if (row < nIntents) intentQ[row * dim + j] = v
                    else catQ[(row - nIntents) * dim + j] = v
                    bits = bits and (bits - 1)
                }
            }
        }
        require(vi.toLong() == nnz) { "v2 bitmap popcount $vi != nnz $nnz" }
        return intentQ to catQ
    }

    /**
     * Inflate one zlib stream to exactly [expectedLen] bytes. Bounded by
     * construction: output buffer is expectedLen+1 (the extra byte detects
     * overlong streams), truncation/dictionary/trailing garbage reject.
     */
    private fun inflateExact(
        bytes: ByteArray, off: Int, len: Int, expectedLen: Int, what: String
    ): ByteArray {
        val inflater = Inflater() // zlib wrapper, as Python zlib.compress
        try {
            inflater.setInput(bytes, off, len)
            val out = ByteArray(expectedLen + 1)
            var total = 0
            while (true) {
                val n = try {
                    inflater.inflate(out, total, out.size - total)
                } catch (e: DataFormatException) {
                    throw IllegalArgumentException(
                        "v2 $what stream corrupt: ${e.message}", e)
                }
                total += n
                if (inflater.finished()) break
                require(n > 0) {
                    "v2 $what stream truncated or needs a dictionary" }
                if (total == out.size) break // overlong; rejected below
            }
            require(total == expectedLen && inflater.finished()) {
                "v2 $what stream does not inflate to exactly $expectedLen B" }
            require(inflater.remaining == 0) {
                "trailing bytes after v2 $what zlib stream" }
            return out.copyOf(expectedLen)
        } finally {
            inflater.end() // native resource; do not leak per parse
        }
    }

    private fun u32At(bytes: ByteArray, off: Int): Long =
        (bytes[off].toLong() and 0xff) or
            ((bytes[off + 1].toLong() and 0xff) shl 8) or
            ((bytes[off + 2].toLong() and 0xff) shl 16) or
            ((bytes[off + 3].toLong() and 0xff) shl 24)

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
        val position: Int get() = pos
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
