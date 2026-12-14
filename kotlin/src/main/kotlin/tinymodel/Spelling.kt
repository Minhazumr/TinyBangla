package tinymodel

/**
 * Simplified spelling normalization: EXPLICIT variant map only.
 *
 * This is deliberately NOT a port of spelling/normalize.py. The full Python
 * normalizer additionally does phonetic-fold, consonant-skeleton and
 * edit-distance-1 correction against a training vocabulary, plus
 * mixed-script folding. None of that is implemented here, so misspellings
 * outside this map reach the model uncorrected. Personal v5 was trained
 * with the full normalizer; store v3 with none (see README.md). The map
 * below is exactly spelling/normalize.py's EXPLICIT dict: BANGLISH_VARIANTS
 * inverted with setdefault semantics (first canonical wins), then its
 * explicit extras applied with update semantics. 168 entries.
 * tools/parity_test.py re-derives the map and asserts this table matches.
 *
 * Token handling mirrors normalize.py: "[MODE=STORE] " prefix preserved,
 * split on single spaces, leading/trailing .,!? kept around the corrected
 * core, lookup on the lowercased core, canonical form substituted as-is.
 */
object Spelling {
    val EXPLICIT: Map<String, String> = mapOf(
        "aajke" to "ajke", "aay" to "ay", "achee" to "ache", "adai" to "aday",
        "adayy" to "aday", "ai" to "ay", "ajk" to "ajke", "alo" to "elo",
        "amaar" to "amar", "amr" to "amar", "ase" to "ache", "baaki" to "baki",
        "babd" to "babod", "babot" to "babod", "bajar" to "bazar", "bajr" to "bazar",
        "bakita" to "bakite", "bakitte" to "bakite", "baky" to "baki", "bal" to "balance",
        "balans" to "balance", "balence" to "balance", "basta" to "bosta", "batan" to "beton",
        "bazaar" to "bazar", "betonn" to "beton", "bhara" to "vara", "biddutt" to "biddut",
        "bidut" to "biddut", "bikree" to "bikri", "bikry" to "bikri", "bkri" to "bikri",
        "boii" to "boi", "bostaa" to "bosta", "boy" to "boi", "cal" to "chal",
        "cartonn" to "carton", "chaal" to "chal", "chinii" to "chini", "cini" to "chini",
        "cust" to "customer", "customar" to "customer", "dare" to "dhare", "dekhaoo" to "dekhao",
        "dhaare" to "dhare", "dhekhao" to "dekhao", "dilm" to "dilam", "dilum" to "dilam",
        "dokaan" to "dokan", "doknar" to "dokaner", "dozenn" to "dozen", "dozon" to "dozen",
        "dud" to "dudh", "dudhh" to "dudh", "dukan" to "dokan", "dukaner" to "dokaner",
        "eloo" to "elo", "exp" to "expense", "expence" to "expense", "expnse" to "expense",
        "ferott" to "ferot", "ferut" to "ferot", "galo" to "gelo", "geloo" to "gelo",
        "ghorii" to "ghori", "gori" to "ghori", "hisabb" to "hisab", "hisabe" to "hisebe",
        "hishab" to "hisab", "hishabe" to "hisebe", "hlo" to "holo", "hollo" to "holo",
        "jama" to "joma", "jnno" to "jonno", "jomaa" to "joma", "jono" to "jonno",
        "jutaa" to "juta", "juuta" to "juta", "kachee" to "kache", "kalam" to "kolom",
        "karton" to "carton", "kase" to "kache", "kata" to "khata", "khataa" to "khata",
        "khati" to "khoti", "khoroc" to "khoroch", "khorochh" to "khoroch", "khoros" to "khoroch",
        "khotii" to "khoti", "kinchi" to "kinechi", "kine" to "kinte", "kineci" to "kinechi",
        "kinlm" to "kinlam", "kinlum" to "kinlam", "kintte" to "kinte", "kolomm" to "kolom",
        "kotoo" to "koto", "kratta" to "kreta", "kretaa" to "kreta", "kroi" to "kroy",
        "kroyy" to "kroy", "kto" to "koto", "lagl" to "laglo", "lagloo" to "laglo",
        "maach" to "mach", "maal" to "mal", "mall" to "mal", "mangso" to "mangsho",
        "mangsso" to "mangsho", "mas" to "mach", "masher" to "maser", "mashik" to "masik",
        "mashr" to "maser", "masikk" to "masik", "mead" to "meyad", "meyadd" to "meyad",
        "nasta" to "nosto", "natun" to "notun", "nostoo" to "nosto", "notunn" to "notun",
        "oshud" to "oshudh", "osudh" to "oshudh", "packett" to "packet", "paikarr" to "paikar",
        "pailam" to "pelam", "paket" to "packet", "paonaa" to "paona", "patalam" to "pathalam",
        "patano" to "pathano", "pathailam" to "pathalam", "pathalm" to "pathalam", "pathanoo" to "pathano",
        "pawna" to "paona", "paykar" to "paikar", "paymant" to "payment", "paymnt" to "payment",
        "peaj" to "peyaj", "pelm" to "pelam", "peyazz" to "peyaj", "porishod" to "porishodh",
        "porisod" to "porishodh", "posak" to "poshak", "poshakk" to "poshak", "receivd" to "received",
        "recieved" to "received", "seshh" to "sesh", "shesh" to "sesh", "shobji" to "sobji",
        "shod" to "shodh", "shoptahe" to "soptahe", "sobzi" to "sobji", "sodh" to "shodh",
        "soptaahe" to "soptahe", "sorborahokarii" to "sorborahokari", "sorboraokari" to "sorborahokari", "stockk" to "stock",
        "stok" to "stock", "supp" to "supplier", "suppler" to "supplier", "takaa" to "taka",
        "takai" to "takay", "teke" to "theke", "theki" to "theke", "thke" to "theke",
        "tk" to "taka", "tka" to "taka", "tkay" to "takay", "varaa" to "vara",
    )

    fun normalize(text: String): String {
        var prefix = ""
        var body = text
        if (body.startsWith("[MODE=STORE] ")) {
            prefix = "[MODE=STORE] "
            body = body.substring(prefix.length)
        }
        val out = StringBuilder()
        val tokens = body.split(" ")
        for ((index, tok) in tokens.withIndex()) {
            if (index > 0) out.append(' ')
            var start = 0
            var end = tok.length
            while (start < end && tok[start] in ".,!?") start++
            while (end > start && tok[end - 1] in ".,!?") end--
            val core = tok.substring(start, end)
            if (core.isEmpty()) {
                out.append(tok)
            } else {
                out.append(tok.substring(0, start))
                out.append(EXPLICIT[core.lowercase()] ?: core)
                out.append(tok.substring(end))
            }
        }
        return prefix + out.toString()
    }
}
