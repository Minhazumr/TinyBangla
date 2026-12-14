package dev.tinymodel.extras

import java.security.MessageDigest
import java.text.Normalizer
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Canonical taxonomy consultant. Source of truth: taxonomy/taxonomy.json
 * (pass its contents to [TaxonomyConsultant.fromJson]; no JSON library or
 * network dependency). Owner rule: the model must not create a new
 * category without checking similar existing ones — soft drink / drink /
 * beverage are ONE canonical category (cat.beverage). The model emits a
 * canonical ID only, never a free-text label. New categories exist only
 * as proposals; creation/merging requires explicit user confirmation.
 * Merged IDs stay as tombstones and keep resolving to their target.
 * Mirrors taxonomy/taxonomy.py; see tests/ for the Python reference tests.
 */
enum class Mode(val wire: String) { PERSONAL("personal"), STORE("store") }

enum class ProposalStatus { EXISTING, NEEDS_MERGE_DECISION,
    AWAITING_CONFIRMATION, CREATED, MERGED, REJECTED }

enum class ProposalDecision { CREATE, MERGE, REJECT }

open class TaxonomyException(message: String) : Exception(message)
class UnknownCategory(message: String) : TaxonomyException(message)
class ConfirmationRequired(message: String) : TaxonomyException(message)
class BlockedNearDuplicate(message: String) : TaxonomyException(message)

data class Category(
    val id: String,
    var name: String,
    val appliesTo: MutableSet<Mode>,
    val aliases: MutableList<String>,
    val legacyLabels: MutableMap<Mode, String> = mutableMapOf(),
    var status: String = "active",          // active | merged (tombstone)
    var mergedInto: String? = null,
)

data class Candidate(val canonicalId: String, val matchedAlias: String,
    val score: Double, val editRatio: Double, val ngramCosine: Double,
    val method: String)  // exact_alias|edit_distance|ngram_cosine|token_containment

data class Proposal(val proposalId: String, val label: String,
    val mode: Mode?, var status: ProposalStatus,
    val candidates: List<Candidate> = emptyList(),
    var canonicalId: String? = null)

class TaxonomyConsultant(categories: List<Category>) {
    // Deep copy: confirm()/merge mutate the consultant, not the caller's data.
    private val cats: MutableList<Category> = categories.map {
        it.copy(appliesTo = it.appliesTo.toMutableSet(),
            aliases = it.aliases.toMutableList(),
            legacyLabels = it.legacyLabels.toMutableMap())
    }.toMutableList()
    private val byId: MutableMap<String, Category> =
        cats.associateBy { it.id }.toMutableMap()
    private var aliasIndex: Map<String, String> = emptyMap()
    private var legacyIndex: Map<Pair<Mode, String>, String> = emptyMap()

    init {
        val problems = validate()
        require(problems.isEmpty()) { "invalid taxonomy: " + problems.joinToString("; ") }
        rebuildIndex()
    }

    val categories: List<Category> get() = cats.toList()

    companion object {
        const val BLOCK_THRESHOLD = 0.82  // >= : near-duplicate, merge first
        const val WARN_THRESHOLD = 0.62   // >= : shown as a candidate
        private val GENERIC_TOKENS = setOf("expense", "cost", "khoroch",
            "খরচ", "spending", "charge", "charges", "fee", "fees", "payment",
            "payments", "item", "items", "goods", "product", "products",
            "service", "services", "shop", "store", "related", "category",
            "kina", "kena", "কেনা")

        /** Parse taxonomy/taxonomy.json content (stdlib-only mini parser). */
        fun fromJson(json: String): TaxonomyConsultant {
            val root = MiniJson.parse(json) as? Map<*, *>
                ?: throw TaxonomyException("taxonomy JSON root must be an object")
            val list = root["categories"] as? List<*>
                ?: throw TaxonomyException("taxonomy JSON has no categories")
            return TaxonomyConsultant(list.map { raw ->
                val c = raw as Map<*, *>
                Category(
                    id = c["id"] as String,
                    name = (c["name"] as? String) ?: "",
                    appliesTo = ((c["applies_to"] as? List<*>) ?: emptyList<Any>())
                        .map { Mode.valueOf((it as String).uppercase()) }
                        .toMutableSet(),
                    aliases = ((c["aliases"] as? List<*>) ?: emptyList<Any>())
                        .map { it as String }.toMutableList(),
                    legacyLabels = ((c["legacy_labels"] as? Map<*, *>)
                        ?: emptyMap<Any, Any>()).entries.associate {
                            Mode.valueOf((it.key as String).uppercase()) to
                                (it.value as String) }.toMutableMap(),
                    status = (c["status"] as? String) ?: "active",
                    mergedInto = c["merged_into"] as? String,
                )
            })
        }

        /** NFKC + lowercase; punctuation -> space. Keeps Unicode marks so
         *  Bangla vowel signs survive (বিল "bill" != বালু "sand"). */
        fun normalize(text: String): String {
            val nfkc = Normalizer.normalize(text, Normalizer.Form.NFKC)
                .lowercase().replace("\u200C", "").replace("\u200D", "")
            val sb = StringBuilder()
            var i = 0
            while (i < nfkc.length) {
                val cp = nfkc.codePointAt(i)
                val type = Character.getType(cp)
                val keep = type == Character.UPPERCASE_LETTER.toInt() ||
                    type == Character.LOWERCASE_LETTER.toInt() ||
                    type == Character.TITLECASE_LETTER.toInt() ||
                    type == Character.MODIFIER_LETTER.toInt() ||
                    type == Character.OTHER_LETTER.toInt() ||
                    type == Character.NON_SPACING_MARK.toInt() ||
                    type == Character.COMBINING_SPACING_MARK.toInt() ||
                    type == Character.ENCLOSING_MARK.toInt() ||
                    type == Character.DECIMAL_DIGIT_NUMBER.toInt() ||
                    type == Character.LETTER_NUMBER.toInt() ||
                    type == Character.OTHER_NUMBER.toInt()
                if (keep) sb.appendCodePoint(cp) else sb.append(' ')
                i += Character.charCount(cp)
            }
            return sb.toString().replace(Regex("\\s+"), " ").trim()
        }

        /** Damerau (optimal string alignment): transposition costs 1. */
        fun levenshtein(a: String, b: String): Int {
            if (a == b) return 0
            val rows = mutableListOf((0..b.length).toMutableList())
            for (i in 1..a.length) {
                val cur = mutableListOf(i)
                for (j in 1..b.length) {
                    var best = min(min(rows.last()[j] + 1, cur[j - 1] + 1),
                        rows.last()[j - 1] + if (a[i - 1] == b[j - 1]) 0 else 1)
                    if (i > 1 && j > 1 && a[i - 1] == b[j - 2] &&
                        a[i - 2] == b[j - 1])
                        best = min(best, rows[rows.size - 2][j - 2] + 1)
                    cur.add(best)
                }
                rows.add(cur)
            }
            return rows.last().last()
        }

        fun editRatio(a: String, b: String): Double =
            if (a.isEmpty() && b.isEmpty()) 1.0
            else 1.0 - levenshtein(a, b).toDouble() / max(a.length, b.length)

        fun ngramCosine(a: String, b: String): Double {
            fun grams(t: String): Map<String, Int> {
                val padded = "  $t "
                val out = mutableMapOf<String, Int>()
                for (n in listOf(2, 3)) for (i in 0..padded.length - n) {
                    val g = padded.substring(i, i + n)
                    out[g] = (out[g] ?: 0) + 1
                }
                return out
            }
            val va = grams(a); val vb = grams(b)
            val dot = va.keys.intersect(vb.keys)
                .sumOf { (va[it] ?: 0) * (vb[it] ?: 0) }.toDouble()
            val denom = sqrt(va.values.sumOf { it * it }.toDouble() *
                vb.values.sumOf { it * it }.toDouble())
            return if (denom == 0.0) 0.0 else dot / denom
        }
    }

    private fun stripGeneric(norm: String): String {
        val toks = norm.split(" ").filter { it !in GENERIC_TOKENS }
        return if (toks.isEmpty()) norm else toks.joinToString(" ")
    }

    private fun target(catId: String): String {
        var id = catId; val seen = mutableSetOf<String>()
        while (byId[id]?.status == "merged") {
            if (!seen.add(id)) throw TaxonomyException("merge cycle at $id")
            id = byId[id]?.mergedInto
                ?: throw TaxonomyException("$id merged_into missing")
        }
        return id
    }

    private fun rebuildIndex() {
        val alias = mutableMapOf<String, String>()
        val legacy = mutableMapOf<Pair<Mode, String>, String>()
        for (cat in cats) {
            val tgt = target(cat.id)
            val names = listOf(cat.id.removePrefix("cat."), cat.name) + cat.aliases
            for (name in names) alias.putIfAbsent(normalize(name), tgt)
            for ((mode, label) in cat.legacyLabels)
                legacy[mode to normalize(label)] = tgt
        }
        aliasIndex = alias; legacyIndex = legacy
    }

    fun validate(): List<String> {
        val problems = mutableListOf<String>()
        val seenAlias = mutableMapOf<String, String>()
        if (byId.size != cats.size) problems.add("duplicate category id")
        for (cat in cats) {
            if (!Regex("cat\\.[a-z][a-z0-9_]*").matches(cat.id))
                problems.add("bad id ${cat.id}")
            if (cat.status == "merged" && cat.mergedInto !in byId)
                problems.add("${cat.id} merged_into missing")
            for (alias in cat.aliases) {
                val owner = seenAlias.putIfAbsent(normalize(alias), cat.id)
                if (owner != null && owner != cat.id)
                    problems.add("alias '$alias' claimed by $owner and ${cat.id}")
            }
        }
        return problems
    }

    /** Exact canonical ID / legacy label / alias -> canonical ID or null. */
    fun resolve(label: String, mode: Mode? = null): String? {
        val raw = label.trim()
        if (raw in byId) return target(raw)
        val norm = normalize(raw)
        val asId = "cat." + norm.replace(" ", "_")
        if (asId in byId) return target(asId)
        if (mode != null) legacyIndex[mode to norm]?.let { return it }
        aliasIndex[norm]?.let { return it }
        val stripped = stripGeneric(norm)
        return if (stripped != norm) aliasIndex[stripped] else null
    }

    /** The only thing a model may emit: a canonical ID. Never invents. */
    fun modelOutput(label: String, mode: Mode? = null): String =
        resolve(label, mode) ?: throw UnknownCategory(
            "'$label' has no canonical ID; run propose() and ask the user " +
                "instead of creating a category")

    fun legacyLabel(canonicalId: String, mode: Mode): String? =
        byId[target(canonicalId)]?.legacyLabels?.get(mode)

    /** Similarity check: exact alias, then edit distance + n-gram cosine
     *  (+ token containment), filtered to categories applying to [mode]. */
    fun similar(label: String, mode: Mode? = null, limit: Int = 5):
            List<Candidate> {
        val norm = stripGeneric(normalize(label))
        val best = mutableMapOf<String, Candidate>()
        for (cat in cats) {
            if (cat.status == "merged") continue
            if (mode != null && mode !in cat.appliesTo) continue
            for (alias in listOf(cat.id.removePrefix("cat.")) + cat.aliases) {
                val other = normalize(alias)
                val er = editRatio(norm, other)
                val cos = ngramCosine(norm, other)
                var score = max(er, cos)
                var method = if (er >= cos) "edit_distance" else "ngram_cosine"
                val toks = norm.split(" ").toSet()
                val otoks = other.split(" ").toSet()
                if (norm != other && (toks.containsAll(otoks) ||
                        otoks.containsAll(toks)) && 0.88 > score) {
                    score = 0.88; method = "token_containment"
                }
                if (score >= WARN_THRESHOLD &&
                    score > (best[cat.id]?.score ?: -1.0)) {
                    fun r4(x: Double) = Math.round(x * 10000) / 10000.0
                    best[cat.id] = Candidate(cat.id, alias, r4(score),
                        r4(er), r4(cos), method)
                }
            }
        }
        return best.values.sortedByDescending { it.score }.take(limit)
    }

    /** Similarity-check a would-be new category. Creates nothing. */
    fun propose(label: String, mode: Mode? = null): Proposal {
        val digest = MessageDigest.getInstance("SHA-1")
            .digest("${mode?.wire}:${normalize(label)}".toByteArray())
            .joinToString("") { "%02x".format(it) }
        val pid = "prop." + digest.take(12)
        resolve(label, mode)?.let { existing ->
            return Proposal(pid, label, mode, ProposalStatus.EXISTING,
                listOf(Candidate(existing, label, 1.0, 1.0, 1.0,
                    "exact_alias")), existing)
        }
        val candidates = similar(label, mode)
        val status = if (candidates.firstOrNull()?.let {
                it.score >= BLOCK_THRESHOLD } == true)
            ProposalStatus.NEEDS_MERGE_DECISION
            else ProposalStatus.AWAITING_CONFIRMATION
        return Proposal(pid, label, mode, status, candidates)
    }

    /** User-confirmation gate. The only path that creates or merges. */
    fun confirm(proposal: Proposal, userConfirmed: Boolean,
            decision: ProposalDecision = ProposalDecision.CREATE,
            mergeInto: String? = null,
            distinctOverride: Boolean = false): Proposal {
        if (proposal.status in setOf(ProposalStatus.CREATED,
                ProposalStatus.MERGED, ProposalStatus.REJECTED))
            throw TaxonomyException("proposal already ${proposal.status}")
        if (proposal.status == ProposalStatus.EXISTING)
            throw BlockedNearDuplicate("'${proposal.label}' already is " +
                "${proposal.canonicalId}; use that canonical ID")
        if (!userConfirmed) throw ConfirmationRequired(
            "new/merged category requires explicit user confirmation; " +
                "proposal ${proposal.proposalId} stays ${proposal.status}")
        when (decision) {
            ProposalDecision.REJECT -> {
                proposal.status = ProposalStatus.REJECTED; return proposal
            }
            ProposalDecision.MERGE -> {
                val raw = mergeInto ?: proposal.candidates.firstOrNull()
                    ?.canonicalId
                if (raw == null || raw !in byId)
                    throw TaxonomyException("merge target must be an existing ID")
                val tgt = target(raw)
                val aliases = byId.getValue(tgt).aliases
                if (aliases.none { normalize(it) == normalize(proposal.label) })
                    aliases.add(proposal.label)
                rebuildIndex()
                proposal.status = ProposalStatus.MERGED
                proposal.canonicalId = tgt; return proposal
            }
            ProposalDecision.CREATE -> Unit
        }
        if (proposal.status == ProposalStatus.NEEDS_MERGE_DECISION &&
            !distinctOverride) {
            val top = proposal.candidates.first()
            throw BlockedNearDuplicate("'${proposal.label}' is a " +
                "near-duplicate of ${top.canonicalId} (alias " +
                "'${top.matchedAlias}', score ${top.score}); merge into it, " +
                "or re-confirm with distinctOverride=true after showing " +
                "the user the candidate")
        }
        val slug = normalize(proposal.label)
            .replace(Regex("[^a-z0-9]+"), "_").trim('_')
        if (slug.isEmpty() || !slug.first().isLetter())
            throw TaxonomyException("canonical slug needs an ASCII name; " +
                "ask the user for one (label '${proposal.label}')")
        val newId = "cat.$slug"
        if (newId in byId) throw BlockedNearDuplicate("$newId already exists")
        val created = Category(newId, proposal.label,
            if (proposal.mode != null) mutableSetOf(proposal.mode)
            else mutableSetOf(Mode.PERSONAL, Mode.STORE),
            mutableListOf(proposal.label))
        cats.add(created); byId[newId] = created; rebuildIndex()
        proposal.status = ProposalStatus.CREATED
        proposal.canonicalId = newId; return proposal
    }

    /** Merge a duplicate category into the canonical one (tombstone kept;
     *  old ID and aliases keep resolving to the target). */
    fun mergeCategories(sourceId: String, targetId: String,
            userConfirmed: Boolean): String {
        if (!userConfirmed)
            throw ConfirmationRequired("merge requires user confirmation")
        if (sourceId !in byId || targetId !in byId || sourceId == targetId)
            throw TaxonomyException("merge needs two distinct existing IDs")
        val tgt = target(targetId)
        val source = byId.getValue(sourceId)
        val targetCat = byId.getValue(tgt)
        val known = targetCat.aliases.map { normalize(it) }.toSet()
        for (alias in source.aliases)
            if (normalize(alias) !in known) targetCat.aliases.add(alias)
        source.status = "merged"; source.mergedInto = tgt
        source.aliases.clear(); rebuildIndex()
        return tgt
    }
}
