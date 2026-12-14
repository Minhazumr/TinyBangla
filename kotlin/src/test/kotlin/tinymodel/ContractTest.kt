package tinymodel

import java.io.File
import kotlin.math.abs
import kotlin.system.exitProcess

/**
 * Contract tests, plain main() runner (no JUnit dependency).
 * Usage: ContractTestKt [assets/model dir]   (default kotlin/assets/model)
 * Expected predictions/confidences are goldens from tools/parity_test.py
 * (bin vs npz), i.e. regression values, not accuracy claims.
 */
private var failures = 0

private fun check(cond: Boolean, msg: String) {
    println((if (cond) "PASS " else "FAIL ") + msg)
    if (!cond) failures++
}

private fun checkThrows(msg: String, block: () -> Unit) {
    val threw = try { block(); false } catch (e: Exception) { true }
    check(threw, msg)
}

private fun hex(bytes: ByteArray): String =
    bytes.joinToString("") { "%02x".format(it.toInt() and 0xff) }

fun main(args: Array<String>) {
    val assets = File(args.getOrElse(0) { "kotlin/assets/model" })

    // MD5 RFC 1321 vectors
    check(hex(Md5.digest("".encodeToByteArray())) ==
        "d41d8cd98f00b204e9800998ecf8427e", "md5 empty")
    check(hex(Md5.digest("abc".encodeToByteArray())) ==
        "900150983cd24fb0d6963f7d28e17f72", "md5 abc")
    check(hex(Md5.digest("The quick brown fox jumps over the lazy dog"
        .encodeToByteArray())) == "9e107d9d372bb6826bd81d3542a419d6", "md5 fox")

    // Feature golden vector (python features_v3, see parity_test.py)
    val goldenIds = intArrayOf(2321, 2711, 4211, 7239, 9852, 10991, 11267,
        15465, 16293, 21358, 22444, 23067, 25045, 27288, 29263, 29663, 31301,
        35554, 36662, 37388, 39401, 40053, 42103, 44007, 45731, 49927, 49999,
        51188, 51775, 55479, 57930, 60448, 65225, 66190, 67657, 68786, 69733,
        70190, 71830, 72817, 73140, 74802, 76688, 79588, 79643, 81253, 81353,
        83109, 83562, 84479, 85531, 86370, 86780, 88150, 89735, 90020, 90871,
        91070, 93582, 94114, 95024, 95619, 95862, 97989, 100554, 104906)
    val fv = Features.extract("bazar 500 taka", 106496)
    check(fv.ids.contentEquals(goldenIds), "feature ids golden 'bazar 500 taka'")
    var normSq = 0.0
    for (v in fv.values) normSq += v.toDouble() * v
    check(abs(normSq - 1.0) < 1e-5, "feature vector L2 norm = 1")
    // Amount masking: different amounts (incl. Bangla digits/commas) hash alike
    check(Features.extract("bazar 500 taka", 106496).ids
        .contentEquals(Features.extract("bazar ১,৫০০ taka", 106496).ids),
        "amount mask: 500 == ১,৫০০ feature ids")

    // Spelling: explicit map only
    check(Spelling.normalize("bajar e khoroc 500 tk") == "bazar e khoroch 500 taka",
        "spelling explicit map")
    check(Spelling.normalize("[MODE=STORE] bkri 250 tk.") ==
        "[MODE=STORE] bikri 250 taka.", "spelling keeps prefix/punctuation")
    check(Spelling.normalize("xyzzy 500") == "xyzzy 500",
        "spelling leaves unknown words untouched (no phonetic correction)")

    // Load exported weights
    val personalIntents = listOf("expense", "income", "transfer", "query")
    val personalCats = listOf("groceries", "dining", "transport", "bills",
        "rent", "health", "education", "shopping", "entertainment", "salary",
        "business_income", "remittance", "gift", "refund", "transfer",
        "balance_query", "spending_query")
    val storeIntents = listOf("sell", "purchase", "stock_out", "due",
        "payment_received", "store_expense", "return")
    val storeCats = listOf("grocery_goods", "clothing", "electronics",
        "medicine", "stationery", "hardware", "cosmetics", "general_goods",
        "shop_rent", "staff_salary", "transport_cost", "utility_bill",
        "other_store", "due_account", "payment_account")
    val personalBytes = File(assets, "personal_v5.bin").readBytes()
    val storeBytes = File(assets, "store_v3.bin").readBytes()
    val personalW = ModelFormat.parse(personalBytes, personalIntents, personalCats)
    val storeW = ModelFormat.parse(storeBytes, storeIntents, storeCats)
    check(personalW.dim == 106496 && personalW.alpha == 0.8f &&
        personalW.temperature == 0.35f && personalW.applySpellingNormalize &&
        !personalW.prependStorePrefix, "personal_v5 header")
    check(storeW.dim == 122880 && storeW.alpha == 2.6f &&
        storeW.temperature == 0.3f && !storeW.applySpellingNormalize &&
        storeW.prependStorePrefix, "store_v3 header")
    // Compat spot checks
    check(personalW.compat[0][0] && !personalW.compat[1][0] &&
        personalW.compat[3][15] && !personalW.compat[0][14],
        "personal compat matrix")
    check(storeW.compat[0][0] && storeW.compat[6][0] && !storeW.compat[3][0] &&
        storeW.compat[3][13] && storeW.compat[4][14] && storeW.compat[5][8] &&
        !storeW.compat[0][8], "store compat matrix")
    // Corruption is rejected, not silently scored
    val corrupt = personalBytes.copyOf()
    corrupt[corrupt.size - 10] = (corrupt[corrupt.size - 10] + 1).toByte()
    checkThrows("corrupt .bin rejected by CRC") {
        ModelFormat.parse(corrupt, personalIntents, personalCats)
    }
    checkThrows("wrong label count rejected") {
        ModelFormat.parse(personalBytes, personalIntents, personalCats.drop(1))
    }

    // Predictions (parity goldens)
    val personal = TinyModel(personalW)
    fun expect(model: TinyModel, text: String, intent: String, cat: String,
               conf: Float) {
        val p = model.predict(text)
        check(p.intent == intent && p.category == cat &&
            abs(p.confidence - conf) < 0.002f && p.confidence in 0f..1f &&
            p.margin >= 0f,
            "predict '$text' -> ${p.intent}/${p.category} conf=${p.confidence}")
    }
    expect(personal, "spent 500 on groceries", "expense", "groceries", 0.991717f)
    expect(personal, "bajar e khoroc 500 tk", "expense", "groceries", 0.996856f)
    expect(personal, "বাজার ৫০০ টাকা খরচ", "expense", "groceries", 0.999687f)
    expect(personal, "salary 30000 received", "income", "salary", 0.999982f)
    expect(personal, "Rahim ke 1,500 taka pathalam", "transfer", "transfer", 1.0f)
    expect(personal, "amar bkash balance koto", "query", "balance_query", 1.0f)
    val store = TinyModel(storeW)
    expect(store, "Karim er baki 2500 taka", "due", "due_account", 1.0f)
    expect(store, "dokan vara 8000 taka", "store_expense", "shop_rent", 0.999944f)
    check(store.predict("bikri chal 5000 taka").normalizedText ==
        "[MODE=STORE] bikri chal 5000 taka", "store prefix prepended once")
    check(store.predict("[MODE=STORE] bikri chal 5000 taka").normalizedText ==
        "[MODE=STORE] bikri chal 5000 taka", "store prefix not duplicated")

    // Personal learning: explicit corrections only
    val learning = PersonalLearning(personalW)
    val withPersonal = TinyModel(personalW, learning)
    checkThrows("unconfirmed correction refused") {
        learning.learn(ExplicitCorrection("zzshop 300 taka", "expense",
            "groceries", userConfirmed = false))
    }
    checkThrows("incompatible correction refused") {
        learning.learn(ExplicitCorrection("zzshop 300 taka", "income",
            "groceries", userConfirmed = true))
    }
    val before = withPersonal.predict("zzshop 300 taka")
    repeat(5) {
        learning.learn(ExplicitCorrection("zzshop 300 taka", "expense",
            "groceries", userConfirmed = true))
    }
    val after = withPersonal.predict("zzshop 300 taka")
    check(learning.correctionCount == 5 && learning.stateVersion == 5L,
        "correction count / state version")
    check(after.intent == "expense" && after.category == "groceries" &&
        after.confidence >= before.confidence,
        "explicit corrections move prediction to taught label " +
            "(${before.intent}/${before.category} -> ${after.intent}/${after.category})")
    check("zzshop" in after.lexiconHits, "personal lexicon hit reported")

    // Export / import round-trip + fingerprint guard + reset
    val state = learning.exportState()
    val restored = PersonalLearning(personalW)
    restored.importState(state)
    val rp = TinyModel(personalW, restored).predict("zzshop 300 taka")
    check(rp.intent == after.intent && rp.category == after.category &&
        abs(rp.confidence - after.confidence) < 1e-6f &&
        restored.stateVersion == learning.stateVersion,
        "state export/import round-trip reproduces prediction")
    val store2 = InMemoryPersonalStateStore()
    learning.persistTo(store2)
    val restored2 = PersonalLearning(personalW)
    check(restored2.restoreFrom(store2) && restored2.correctionCount == 5,
        "PersonalStateStore persist/restore")
    check(!PersonalLearning(personalW).restoreFrom(InMemoryPersonalStateStore()),
        "empty store restore = false")
    checkThrows("state for other weights rejected") {
        PersonalLearning(storeW).importState(state)
    }
    val corruptState = state.copyOf()
    corruptState[20] = (corruptState[20] + 1).toByte()
    checkThrows("corrupt state rejected by CRC") {
        PersonalLearning(personalW).importState(corruptState)
    }
    learning.reset()
    val resetPred = withPersonal.predict("zzshop 300 taka")
    check(learning.correctionCount == 0 && learning.lexiconSize() == 0 &&
        learning.deltaFeatureCount() == 0 &&
        resetPred.intent == before.intent &&
        resetPred.category == before.category,
        "reset restores base-model prediction")

    println("FAILURES: $failures")
    if (failures > 0) exitProcess(1)
}
