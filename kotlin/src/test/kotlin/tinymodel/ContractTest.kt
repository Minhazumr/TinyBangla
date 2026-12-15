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


    // --- Normalisation v2 parity (goldens: normalisation.py analyse) ---
    fun norm(text: String, tier: NormTier, want: String) =
        check(Normalisation.normalize(text, tier) == want,
            "norm $tier '$text' -> '${Normalisation.normalize(text, tier)}'")
    // FULL tier
    norm("bajar e khoroc 500 tk", NormTier.FULL, "bazar e khoroch 500 taka"); norm("bajare pachsho taka khoroch", NormTier.FULL, "bazar e 500 taka khoroch")
    norm("bazar 5sho taka", NormTier.FULL, "bazar 500 taka"); norm("পাঁচশো টাকা বাজার", NormTier.FULL, "500 টাকা বাজার")
    norm("duihajar taka beton", NormTier.FULL, "2000 taka beton"); norm("arai hajar taka vara", NormTier.FULL, "2500 taka vara")
    norm("sare tin hajar taka", NormTier.FULL, "3500 taka"); norm("সাড়ে তিন হাজার টাকা", NormTier.FULL, "3500 টাকা")
    norm("charsho ponchash taka", NormTier.FULL, "450 taka"); norm("dedh hajar taka", NormTier.FULL, "1500 taka")
    norm("tin hajar pachsho taka", NormTier.FULL, "3500 taka"); norm("pach taka cha", NormTier.FULL, "5 taka cha")
    norm("five hundred taka bazar", NormTier.FULL, "500 taka bazar"); norm("bikri 1.5k taka", NormTier.FULL, "bikri 1500 taka")
    norm("500taka bazar", NormTier.FULL, "500 taka bazar"); norm("৳500 bazar", NormTier.FULL, "500 taka bazar")
    norm("bazar 500/-", NormTier.FULL, "bazar 500 taka"); norm("５００ taka bazar", NormTier.FULL, "500 taka bazar")
    norm("৫00 taka bazar", NormTier.FULL, "500 taka bazar"); norm("৫০০টাকা বাজার", NormTier.FULL, "500 টাকা বাজার")
    norm("bkashe 500 pathalam", NormTier.FULL, "bkash e 500 pathalam"); norm("Rahimke 500 dilam", NormTier.FULL, "Rahim ke 500 dilam")
    norm("rickshawvara 80", NormTier.FULL, "rickshaw vara 80"); norm("আমার বিকাশে কত টাকা আছে", NormTier.FULL, "আমার বিকাশ এ কত টাকা আছে")
    norm("bal kto ase bksh e", NormTier.FULL, "balance koto ache bkash e"); norm("cust baki 1200 taka", NormTier.FULL, "customer baki 1200 taka")
    // Protected words / no edit-distance-1 harms
    norm("taka paini", NormTier.FULL, "taka paini"); norm("kalke bazar kinbo 500 taka", NormTier.FULL, "kalke bazar kinbo 500 taka")
    norm("new shirt kinlam 800", NormTier.FULL, "new shirt kinlam 800"); norm("ajke weather kemon", NormTier.FULL, "ajke weather kemon")
    norm("tin ta shirt kinlam", NormTier.FULL, "tin ta shirt kinlam")
    // SAFE tier: unicode/amount only, words untouched (store)
    norm("bajar pachsho tk", NormTier.SAFE, "bajar 500 tk"); norm("[MODE=STORE] shirt bikri 5k", NormTier.SAFE, "[MODE=STORE] shirt bikri 5000")
    norm("bkashe 500 pathalam", NormTier.SAFE, "bkashe 500 pathalam")
    // EXPLICIT tier = legacy Spelling behaviour
    norm("bajare pachsho taka", NormTier.EXPLICIT, "bajare pachsho taka"); norm("bal kto ase bksh e", NormTier.EXPLICIT, "balance koto ache bksh e")
    // Diagnostics / flags / amounts
    check("negation" in Normalisation.analyse("taka paini").flags, "norm flag negation")
    check("future" in Normalisation.analyse("kalke bazar kinbo 500").flags, "norm flag future")
    check("range" in Normalisation.analyse("bazar 500-600 taka").flags, "norm flag range")
    check("phone_like" in Normalisation.analyse(
        "phone 01712345678 recharge 100 taka").flags, "norm flag phone_like")
    check("multi_amount" in Normalisation.analyse("bazar 500, rickshaw 80").flags,
        "norm flag multi_amount")
    check("unknown_high" in Normalisation.analyse("hello kemon acho").flags,
        "norm flag unknown_high")
    check("url" in Normalisation.analyse("https://example.com/offer 500").flags,
        "norm flag url")
    check(Normalisation.analyse("").flags == setOf("empty"), "norm empty")
    check(Normalisation.analyse("bazar pachsho taka").amountPresent &&
        !Normalisation.analyse("tin ta shirt kinlam").amountPresent,
        "norm amountPresent quantity is not money")
    check(Normalisation.analyse("5kg chal kinlam 500 taka").amounts
        .map { it.value } == listOf(5.0, 500.0), "norm amounts quantity flagged")

    // --- Extraction parity (goldens: extraction.extract, ref 2026-12-14 Mon) ---
    val ref = SimpleDate(2026, 12, 14)
    check(ref.weekday() == 0 && ref.plusDays(18).iso() == "2027-01-01" &&
        SimpleDate.parseIso("2024-02-29").plusDays(1).iso() == "2024-03-01",
        "SimpleDate weekday/leap/rollover")
    fun amt(text: String, value: Double?, status: String = "resolved") {
        val a = Extraction.extract(text, ref).amount
        check(a.value == value && a.status == status,
            "extract amount '$text' -> ${a.value}/${a.status}")
    }
    amt("বাজারে ৫০০ টাকা খরচ", 500.0); amt("১2৩ টাকা", 123.0); amt("500taka bazar", 500.0); amt("৳500 bazar", 500.0)
    amt("1,00,000 taka", 100000.0); amt("100,000 taka", 100000.0); amt("500.50 taka", 500.5); amt("500.50", 500.5); amt("450 taka 50 poisha", 450.5)
    amt("2 lakh taka", 200000.0); amt("2.5 lakh taka", 250000.0); amt("১.৫ কোটি টাকা", 15000000.0); amt("5k taka salary", 5000.0)
    amt("dui lakh ponchash hajar taka", 250000.0); amt("der lakh taka", 150000.0); amt("arai hajar taka", 2500.0); amt("sare tin hajar taka", 3500.0)
    amt("eksho taka", 100.0); amt("shat taka bazar", 60.0); amt("পাঁচ হাজার টাকা", 5000.0); amt("five hundred taka", 500.0)
    amt("rickshaw 80", 80.0); amt("duihajar taka", 2000.0); amt("পাঁচশো টাকা", 500.0); amt("sare charsho taka", 450.0)
    amt("paune tinsho taka", 275.0); amt("paune tin hajar taka", 2750.0); amt("sare tin taka", 3.5); amt("50 poisha", 0.5)
    amt("ponchash poisha", 0.5); amt("500/- bazar", 500.0); amt("-500 taka", 500.0, "ambiguous"); amt("(500) taka", 500.0, "ambiguous")
    amt("refund 500 taka", 500.0, "ambiguous"); amt("bazar 500, osudh 300 taka", null, "ambiguous")
    amt("500-600 taka", null, "ambiguous"); amt("1,0,000 taka", null, "none"); amt("2026", null, "none")
    amt("01712345678 e 500 taka pathao", 500.0); amt("5 tay bazar 500 taka", 500.0)
    amt("10% discount diye 450 taka dilam", 450.0); amt("proti ta 500 taka, 10 ta nilam", null, "ambiguous")
    amt("mot 5000 taka proti ta 500 taka 10 ta shirt", 5000.0); amt("mot 4500 taka proti ta 500 taka 10 ta shirt", 4500.0, "ambiguous")
    check(Extraction.extract("500 taka ferot pelam", ref).amount.direction == "in",
        "extract refund direction in")
    check(Extraction.extract("500-600 taka", ref).needsConfirmation ==
        listOf("amount_range", "multiple_amounts"), "extract range needs_confirmation")
    check(Extraction.extract("1,0,000 taka", ref).needsConfirmation ==
        listOf("malformed_number"), "extract malformed needs_confirmation")
    check(Extraction.extract("İ 500 taka bazar", ref).numbers[0].surface == "500",
        "extract length-changing lowercase keeps spans")
    check(Extraction.extract("9".repeat(10000) + " taka", ref)
        .needsConfirmation.contains("malformed_number"),
        "extract huge digit run does not crash")
    fun qty(text: String, value: Double, unit: String, status: String = "resolved") {
        val q = Extraction.extract(text, ref).quantity
        check(q?.value == value && q.unit == unit && q.status == status,
            "extract qty '$text' -> ${q?.value} ${q?.unit}/${q?.status}")
    }
    qty("Dokane 10 ta shirt bikri 5000 taka", 10.0, "piece"); qty("2 kg chal 160 taka", 2.0, "kg"); qty("500 gram mach 300 taka", 500.0, "g")
    qty("tin ta shirt 900 taka", 3.0, "piece"); qty("3 dozen dim 360 taka", 36.0, "piece"); qty("ordhek kg chal 80 taka", 0.5, "kg")
    qty("10 shirt 5000 taka", 10.0, "piece", "ambiguous"); qty(".5 kg chal 40 taka", 0.5, "kg")
    fun dat(text: String, iso: String?, status: String = "resolved") {
        val d = Extraction.extract(text, ref).date
        check(d.iso == iso && d.status == status,
            "extract date '$text' -> ${d.iso}/${d.status}")
    }
    dat("ajke bazar 500 taka", "2026-12-14"); dat("gotokal bazar 500", "2026-12-13"); dat("agamikal bazar 500", "2026-12-15"); dat("3 din age osudh 450", "2026-12-11")
    dat("tin din age bazar 500", "2026-12-11"); dat("2 din pore rent 15000", "2026-12-16"); dat("porshu bazar 500", null, "ambiguous"); dat("goto porshu bazar 500", "2026-12-12")
    dat("kal bazar 500", null, "ambiguous"); dat("agami shukrobar rent 15000", "2026-12-18")
    dat("goto shukrobar rent 15000", "2026-12-11"); dat("shukrobar rent 15000", null, "ambiguous")
    dat("2026-12-12 bazar 500", "2026-12-12"); dat("25/12/2026 bazar 500", "2026-12-25"); dat("12 December 2026 bazar 500", "2026-12-12")
    dat("05/06/2026 bazar 500", null, "ambiguous"); dat("31/02/2026 bazar 500", null, "unresolved")
    dat("12/12 bazar 500", null, "unresolved"); dat("goto soptahe bazar 500", null, "unresolved")
    dat("ajke gotokal bazar 500", null, "ambiguous"); dat("agami sombar rent 500", "2026-12-21"); dat("goto sonibar rent 500", "2026-12-12")
    check(Extraction.extract("porshu bazar 500", ref).date.candidates ==
        listOf("2026-12-12", "2026-12-16"), "extract porshu candidates")
    check(Extraction.extract("gotokal bazar 500", null).date.let {
        it.iso == null && it.status == "unresolved" && it.offsetDays == -1 },
        "extract relative without reference unresolved")
    fun ent(text: String, person: String?, pStatus: String,
            account: String?, aStatus: String) {
        val r = Extraction.extract(text, ref)
        check(r.person.value == person && r.person.status == pStatus &&
            r.account.value == account && r.account.status == aStatus,
            "extract entities '$text' -> ${r.person.value}/${r.person.status} " +
                "${r.account.value}/${r.account.status}")
    }
    ent("Arif ke bkash e 200 pathailam", "Arif", "known", "bKash", "known"); ent("আম্মুর ওষুধ ৪৫০ টাকা", "mom", "known", null, "none")
    ent("imran ke 300 pathao", "Imran", "unseen", null, "none"); ent("ইমরানকে ৭৫০ টাকা পাঠালাম", "ইমরান", "unseen", null, "none")
    ent("customer baki 1200 taka", null, "unresolved", null, "none"); ent("Arif ar Rahim ke 500 dilam", null, "ambiguous", null, "none")
    ent("bkash ar nagad e 500 dilam", null, "none", null, "ambiguous"); ent("নগদ ৫০০ টাকা দিলাম", null, "none", null, "ambiguous")
    ent("নগদে ৫০০ টাকা পাঠালাম", null, "none", "Nagad", "known"); ent("নগদ টাকা ৫০০ হাতে দিলাম", null, "none", "cash", "known")
    ent("Rahimke 500 dilam", "Rahim", "known", null, "none"); ent("Imranke 300 pathao", "Imran", "unseen", null, "none")
    ent("bkashe 500 pathalam", null, "none", "bKash", "known"); ent("bkash-e 500 pathalam", null, "none", "bKash", "known")
    ent("banke 500 joma", null, "none", "bank", "known"); ent("bazar 500 taka", null, "none", null, "none")
    // Brand: no lexicon injected = unseen surface only, no category guess.
    check(Extraction.extract("নগদে 500 pathalam", ref).needsConfirmation.isEmpty(),
        "brand Bangla attached account is not unseen item")
    check(Extraction.extract("Frooto 60 taka", ref).brand.let {
        it.status == "unseen" && it.category == null }, "brand unseen no-lexicon")
    // Brand: injected lexicon entries match like lexicon/matcher.py.
    val lex = BrandLexicon(listOf(
        LexiconEntry("Coca-Cola", listOf("coca cola", "cocacola"), "soft_drink"),
        LexiconEntry("Pran", listOf("pran"), "ambiguous",
            candidates = listOf("groceries", "soft_drink", "dining")),
    ))
    check(Extraction.extract("coca cola 60 taka", ref, lexicon = lex).brand.let {
        it.status == "known" && it.category == "soft_drink" }, "brand known via lexicon")
    check(Extraction.extract("cocacola 60 taka", ref, lexicon = lex).brand.status ==
        "known", "brand squashed match via lexicon")
    check(Extraction.extract("Pran 60 taka", ref, lexicon = lex).brand.let {
        it.status == "ambiguous" && it.category == null &&
            it.candidates.isNotEmpty() }, "brand ambiguous via lexicon")
    checkThrows("extract bogus mode rejected") {
        Extraction.extract("bazar 500", ref, mode = "bogus") }

    // --- Calibration parity (goldens: calibration.py) ---
    check(abs(Calibration.ece(listOf(1.0, 0.0), listOf(1, 0))) < 1e-9, "cal ece perfect")
    check(abs(Calibration.ece(List(10) { 0.99 }, List(10) { 0 }) - 0.99) < 1e-9,
        "cal ece bad")
    check(Calibration.ece(emptyList(), emptyList()).isNaN(), "cal ece empty NaN")
    check(abs(Calibration.brier(listOf(0.9, 0.1), listOf(1, 0)) - 0.01) < 1e-9,
        "cal brier")
    check(abs(Calibration.nll(listOf(0.9), listOf(1)) - 0.10536051565782628) < 1e-9,
        "cal nll")
    check(Calibration.coverageAtPrecision(
        listOf(0.99, 0.98, 0.6, 0.55), listOf(1, 1, 0, 1), 0.99) == 0.5,
        "cal coverage_at_precision")
    check(Calibration.thresholdForPrecision(
        listOf(0.99, 0.98, 0.6, 0.55), listOf(1, 1, 0, 1), 0.99).let {
        it.threshold == 0.605 && it.coverage == 0.5 && it.precision == 1.0 },
        "cal threshold_for_precision")
    check(abs(Calibration.softmaxConf(listOf(0.0, -1.0), 0.35) -
        0.9456867338673594) < 1e-9, "cal softmax_conf")
    check(Calibration.fitTemperature(
        List(100) { listOf(0.0, -1.0) }, List(90) { 1 } + List(10) { 0 })
        .bestTemperature == 0.5, "cal fit_temperature")
    check(Calibration.reliability(listOf(0.95, 0.05), listOf(1, 0), bins = 2)
        .map { it.n } == listOf(1, 1), "cal reliability bins")
    fun state(want: String, inp: Calibration.StateInput) =
        check(Calibration.classifyState(inp).state == want,
            "cal state -> ${Calibration.classifyState(inp).state} want $want")
    val base = Calibration.StateInput(confidence = 0.99, margin = 0.9,
        amountPresent = true)
    state("understood", base.copy(gateDecision = "auto_record"))
    state("ambiguous", base.copy(gateDecision = "ask",
        gateQuestion = "baki_direction"))
    state("ambiguous", base.copy(flags = setOf("negation")))
    state("ambiguous", base.copy(flags = setOf("future")))
    state("ambiguous", base.copy(flags = setOf("multi_amount")))
    state("ambiguous", base.copy(margin = 0.01, confidence = 0.8))
    state("partial", base.copy(gateDecision = "ask", gateQuestion = "amount",
        amountPresent = false))
    state("partial", base.copy(intent = "expense", amountPresent = false))
    state("unknown", base.copy(confidence = 0.1, gateDecision = "ask"))
    state("unknown", base.copy(flags = setOf("empty")))
    state("clarify", base.copy(confidence = 0.7, gateDecision = "confirm"))
    state("clarify", base.copy(margin = 0.1, gateDecision = "confirm"))
    // OOD overrides confidence (forced-choice model confident on greetings)
    for (text in listOf("hello kemon acho", "what is the capital of France",
            "https://example.com/offer 500")) {
        val a = Normalisation.analyse(text)
        state("unknown", Calibration.StateInput(confidence = 0.99, margin = 0.9,
            gateDecision = "auto_record", flags = a.flags,
            amountPresent = a.amountPresent, unknownRatio = a.unknownRatio,
            intent = "query"))
    }
    checkThrows("cal NaN confidence rejected") {
        Calibration.classifyState(base.copy(confidence = Double.NaN)) }
    checkThrows("cal typo gate_decision rejected") {
        Calibration.classifyState(base.copy(gateDecision = "auto-recrd")) }
    checkThrows("cal inverted thresholds rejected") {
        Calibration.classifyState(base,
            Calibration.Thresholds(auto = 0.5, confirm = 0.9)) }
    checkThrows("cal ece negative conf rejected") {
        Calibration.ece(listOf(-0.5), listOf(0)) }
    checkThrows("cal softmax T=0 rejected") {
        Calibration.softmaxConf(listOf(0.0, -1.0), 0.0) }

    println("FAILURES: $failures")
    if (failures > 0) exitProcess(1)
}
