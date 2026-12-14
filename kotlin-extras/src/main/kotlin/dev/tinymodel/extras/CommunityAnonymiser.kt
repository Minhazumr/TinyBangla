package dev.tinymodel.extras

import java.text.Normalizer
import java.util.UUID

/**
 * Community correction anonymiser + local queue stub.
 * Opt-in + accepted current community terms only; exact payload preview
 * before queueing; names/amounts/accounts/dates/IDs stripped on-device.
 * Payload carries no user/device ID, no timestamp, and no hash of the
 * original text (a hash of a short financial phrase is dictionary-
 * attackable). [CommunityQueue.flush] performs NO network access — it
 * is a stub that retains the queue. Mirrors tests/reference/anonymiser.py.
 */
object CommunityTerms {
    const val SCHEMA_VERSION = 1
    const val TERMS_VERSION = "2026-12-14.1"
    const val DISCLOSURE_EN =
        "Help improve the community model (optional). If you accept the " +
        "community terms, corrections you make may be queued as an anonymised " +
        "pattern only: names, amounts, accounts, dates and IDs are removed on " +
        "this device before anything is queued, and you can preview the exact " +
        "payload. Nothing is sent by this build. You can withdraw and delete " +
        "queued items at any time in Settings; patterns already used to train " +
        "a shared model cannot be perfectly unlearned. Declining keeps manual " +
        "entry and bring-your-own-key options fully available."
    const val DISCLOSURE_BN =
        "কমিউনিটি মডেল উন্নত করতে সাহায্য করুন (ঐচ্ছিক)। কমিউনিটি শর্ত মেনে নিলে " +
        "আপনার সংশোধন শুধু নাম-পরিচয়হীন প্যাটার্ন হিসেবে সারিতে রাখা হতে পারে: " +
        "নাম, পরিমাণ, অ্যাকাউন্ট, তারিখ ও আইডি এই ডিভাইসেই মুছে ফেলা হয়, এবং " +
        "ঠিক কী যাবে তা আপনি আগেই দেখতে পারবেন। এই বিল্ড কিছুই পাঠায় না। " +
        "Settings থেকে যেকোনো সময় প্রত্যাহার ও সারির আইটেম মুছে ফেলতে পারবেন; " +
        "ইতিমধ্যে শেয়ার করা মডেল প্রশিক্ষণে ব্যবহৃত প্যাটার্ন পুরোপুরি ফেরত " +
        "নেওয়া যায় না। না বললেও ম্যানুয়াল এন্ট্রি পুরোপুরি চালু থাকবে।"
}

data class Correction(
    val text: String,
    val mode: Mode,
    val correctedIntent: String,
    val correctedCategoryId: String,     // canonical cat.* only
    val predictedIntent: String? = null,
    val predictedCategoryId: String? = null,
    val person: String? = null,
    val account: String? = null,
    val knownNames: List<String> = emptyList(),
)

data class CommunityConsent(
    var donationOptIn: Boolean = false,
    var communityTermsAccepted: Boolean = false,
    var termsVersion: String? = null,
    var previewAcknowledged: Boolean = false,
    var adultConfirmed: Boolean = false,  // donation disabled for children
)

data class AnonymisedPayload(
    val schemaVersion: Int, val mode: String, val pattern: String,
    val predictedIntent: String?, val predictedCategoryId: String?,
    val correctedIntent: String, val correctedCategoryId: String,
    val correctionKind: String,           // intent | category | both
    val termsVersion: String,
) {
    /** Exact JSON the user previews; this is all that would ever leave. */
    fun toJson(): String {
        fun q(v: String?): String = if (v == null) "null" else "\"" +
            v.replace("\\", "\\\\").replace("\"", "\\\"")
                .replace("\n", "\\n") + "\""
        return "{\"schema_version\":$schemaVersion,\"mode\":${q(mode)}," +
            "\"pattern\":${q(pattern)}," +
            "\"predicted_intent\":${q(predictedIntent)}," +
            "\"predicted_category_id\":${q(predictedCategoryId)}," +
            "\"corrected_intent\":${q(correctedIntent)}," +
            "\"corrected_category_id\":${q(correctedCategoryId)}," +
            "\"correction_kind\":${q(correctionKind)}," +
            "\"terms_version\":${q(termsVersion)}}"
    }
}

data class PayloadPreview(
    val payload: AnonymisedPayload,
    val strippedFields: List<String>,
    val disclosureEn: String = CommunityTerms.DISCLOSURE_EN,
    val disclosureBn: String = CommunityTerms.DISCLOSURE_BN,
    val network: String = "none_stub",
)

object CommunityAnonymiser {
    private const val MONTHS = "jan|feb|mar|apr|may|jun|jul|aug|sep|oct|" +
        "nov|dec|january|february|march|april|june|july|august|september|" +
        "october|november|december|জানুয়ারি|ফেব্রুয়ারি|মার্চ|এপ্রিল|মে|জুন|" +
        "জুলাই|আগস্ট|সেপ্টেম্বর|অক্টোবর|নভেম্বর|ডিসেম্বর"
    private const val RAILS =
        "bkash|bikash|nagad|rocket|upay|bank|cash|বিকাশ|নগদ|রকেট|ব্যাংক|ক্যাশ"
    // Ordered: most specific first so IDs/dates are not eaten as amounts.
    // Note: no trailing \b after Bangla words — vowel signs are marks,
    // not word characters, so \b would never match after e.g. টাকা.
    private val SUBS: List<Triple<String, Regex, String>> = listOf(
        Triple("email", Regex("[\\w.+-]+@[\\w-]+\\.[\\w.]+"), "<ID>"),
        Triple("url", Regex("https?://\\S+|www\\.\\S+"), "<ID>"),
        Triple("date", Regex("\\b\\d{4}[-/]\\d{1,2}[-/]\\d{1,2}\\b"), "<DATE>"),
        Triple("date", Regex("\\b\\d{1,2}[-/.]\\d{1,2}[-/.]\\d{2,4}\\b"), "<DATE>"),
        Triple("date", Regex("\\b\\d{1,2}\\s+(?:$MONTHS)(?:\\s+\\d{4})?\\b",
            RegexOption.IGNORE_CASE), "<DATE>"),
        Triple("date", Regex("\\b(?:$MONTHS)\\s+\\d{1,2}(?:,?\\s+\\d{4})?\\b",
            RegexOption.IGNORE_CASE), "<DATE>"),
        Triple("phone", Regex("(?:\\+?880|0)1[3-9]\\d{8}\\b"), "<ID>"),
        Triple("id", Regex("\\b\\d{10,17}\\b"), "<ID>"),  // NID / account no.
        Triple("id", Regex("\\b[A-Za-z]{2,}\\d{4,}\\b"), "<ID>"),  // txn ref
        Triple("amount", Regex("[৳$]\\s*\\d[\\d,]*(?:\\.\\d+)?"), "<AMOUNT>"),
        Triple("amount", Regex("\\b\\d[\\d,]*(?:\\.\\d+)?\\s*" +
            "(?:taka|tk|bdt|টাকা|টাকার)", RegexOption.IGNORE_CASE), "<AMOUNT>"),
        Triple("amount", Regex("\\b\\d[\\d,]*(?:\\.\\d+)?\\b"), "<AMOUNT>"),
        Triple("amount", Regex("\\b(?:one|two|three|four|five|six|seven|" +
            "eight|nine|ten|hundred|thousand|lakh|hajar|eksho|duisho|tinsho|" +
            "charsho|pachsho|পাঁচশো|একশো|দুইশো|হাজার|লাখ)" +
            "(?:\\s+(?:hundred|thousand|lakh|hajar|শো|হাজার|লাখ))*" +
            "\\s*(?:taka|tk|টাকা)", RegexOption.IGNORE_CASE), "<AMOUNT>"),
        Triple("account", Regex("\\b(?:$RAILS)(?:ে|তে|র|এর|কে)?(?=\\W|$)",
            RegexOption.IGNORE_CASE), "<ACCOUNT>"),
    )
    private val BN_DIGITS = "০১২৩৪৫৬৭৮৯"

    private fun stripLiteral(text: String, value: String?,
            placeholder: String): String {
        if (value.isNullOrEmpty()) return text
        var out = text
        for (part in listOf(value) + value.split(" ")) {
            if (part.length < 2) continue
            out = Regex("(?<![\\w@])" + Regex.escape(part) +
                "(?:ের|কে|রে|র|এর|ে|'s)?(?=\\W|$)", RegexOption.IGNORE_CASE)
                .replace(out, placeholder)
        }
        return out
    }

    /** Throws IllegalArgumentException (fail closed) if anything
     *  identifier-like survives stripping or nothing reusable remains. */
    fun anonymise(c: Correction): PayloadPreview {
        require(Regex("cat\\.[a-z][a-z0-9_]*").matches(c.correctedCategoryId)) {
            "corrected category must be a canonical cat.* id" }
        var text = Normalizer.normalize(c.text, Normalizer.Form.NFKC)
        for (d in BN_DIGITS.indices) text = text.replace(BN_DIGITS[d], '0' + d)
        val stripped = mutableSetOf<String>()
        for ((value, ph, name) in listOf(
                Triple(c.person, "<PERSON>", "person"),
                Triple(c.account, "<ACCOUNT>", "account"))) {
            val new = stripLiteral(text, value, ph)
            if (new != text) stripped.add(name)
            text = new
        }
        for (name in c.knownNames) {
            val new = stripLiteral(text, name, "<PERSON>")
            if (new != text) stripped.add("person")
            text = new
        }
        for ((field, regex, ph) in SUBS) {
            val new = regex.replace(text, ph)
            if (new != text) stripped.add(field)
            text = new
        }
        // Unknown capitalised words mid-sentence are treated as names.
        val capped = Regex("(?<=[a-z,;:]\\s)[A-Z][a-z]{2,}\\b")
            .replace(text, "<PERSON>")
        if (capped != text) stripped.add("person")
        val pattern = capped.replace(Regex("\\s+"), " ").trim()
            .trim('.', ',', ':', ';', '!', '?', ' ')
        require(!Regex("\\d|@|https?").containsMatchIn(pattern)) {
            "residual identifier in anonymised pattern" }
        require(pattern.split(" ").any { !it.startsWith("<") }) {
            "pattern has no reusable words after stripping" }
        val intentChanged = c.predictedIntent != null &&
            c.predictedIntent != c.correctedIntent
        val categoryChanged = c.predictedCategoryId != null &&
            c.predictedCategoryId != c.correctedCategoryId
        val payload = AnonymisedPayload(
            schemaVersion = CommunityTerms.SCHEMA_VERSION,
            mode = c.mode.wire, pattern = pattern,
            predictedIntent = c.predictedIntent,
            predictedCategoryId = c.predictedCategoryId,
            correctedIntent = c.correctedIntent,
            correctedCategoryId = c.correctedCategoryId,
            correctionKind = when {
                intentChanged && categoryChanged -> "both"
                intentChanged -> "intent"
                else -> "category"
            },
            termsVersion = CommunityTerms.TERMS_VERSION)
        return PayloadPreview(payload, stripped.sorted())
    }
}

/** Local queue stub. [flush] never touches the network. */
class CommunityQueue(val consent: CommunityConsent) {
    private val items = mutableMapOf<String, AnonymisedPayload>()
    val size: Int get() = items.size

    /** Exact payload + disclosure, shown before any queueing. */
    fun preview(c: Correction): PayloadPreview =
        CommunityAnonymiser.anonymise(c)

    /** Returns a local-only handle (never part of the payload). */
    fun enqueue(c: Correction): String {
        check(consent.donationOptIn) { "donation opt-in is off" }
        check(consent.communityTermsAccepted &&
            consent.termsVersion == CommunityTerms.TERMS_VERSION) {
            "current community terms not accepted" }
        check(consent.previewAcknowledged) {
            "payload preview not acknowledged" }
        check(consent.adultConfirmed) { "donation is adult-only" }
        val id = UUID.randomUUID().toString().replace("-", "")
        items[id] = CommunityAnonymiser.anonymise(c).payload
        return id
    }

    data class FlushResult(val sent: Int, val queued: Int,
        val network: String = "none_stub")

    /** Stub: sends nothing, retains everything. */
    fun flush(): FlushResult = FlushResult(sent = 0, queued = items.size)

    fun delete(itemId: String): Boolean = items.remove(itemId) != null

    /** Withdrawal: clears the queue and turns opt-in/terms off. */
    fun withdrawAll(): Int {
        val n = items.size
        items.clear()
        consent.donationOptIn = false
        consent.communityTermsAccepted = false
        return n
    }
}
