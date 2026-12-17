package tinymodel

/**
 * Data tables for normalisation v2, generated verbatim from
 * normalisation_tables.py (train-side vocabulary only). Do not hand-edit:
 * tests/test_kotlin_parity_v2.py parses this file and asserts every table
 * equals the Python original, so drift fails the Python suite.
 * EXPLICIT is not duplicated here; it is Spelling.EXPLICIT (560 entries).
 */
object NormalisationTables {
    val LATIN_VOCAB: Set<String> = (
        "abroad ache aday against agent aj ajke alu amar amount amt ata atar ay baba babod back bag baki " +
        "bakir bakite bal balance baltir bandage bank bariwala basa bazar bebshar beton bey biddut bidesh " +
        "bikri bikroy bill birthday biryani bkash blood boat boi bondhu bonus books bosta bottle bought " +
        "box breakfast broom brother bucket bulb bulber bundle burger bus business buy buyer came carton " +
        "cash cashback cement cementer cha chair chal chaler charged charger check chikitsa chini chinir " +
        "cinemar client cng coffee collected company concert cosmetics cost counter course cover cream " +
        "creamer credit credited customer daler dam damaged dater dekhao dental deposit deposited dhaka " +
        "dhar dhare dhuklo did dilam dilo dim dimer dinner distributor dite diye doctor dokan dokane " +
        "dokaner dozen dress dudh due dupurer e earned earphone egg eggs ei eid ekjon electricity elo er " +
        "exam expense expired fan fare father fee fele ferot file fish flat flour for freelance friend " +
        "from fuchka fuel gallon game gas gave geche gelam gelo ghori gift given goods got groceries " +
        "handed hasan hisab hisebe holo hospital house how hoye hoyeche in income internet inventory is " +
        "jalani jharur joma jonmodiner jonno juta kache kagojer karim ke kena kg khabar khata khatar " +
        "khoroch khorocher khoti khotigrosto kinechi kinlam kinlo kinte kolom kolomer kore korlam korlo " +
        "kormocharir koto kreta kroy laglo landlord lentil local loss lot lunch ma mach mal mangsho mase " +
        "maser masik me meat medicine metro meyad milk mobile mojuri money month monthly mot mother movie " +
        "much my nagad nail nasta nei netflix nilam nilo no nosto notebook notun nouka of office oil on " +
        "onion onno order ordered oshudh other out outflow pack packet paid paikar paikari paint panir " +
        "pant panter pants paona paoya paper paracetamol pathalam pathano pathao pathiyeche pathiyechi " +
        "pay payment payout pelam pelo pen pereker perfume petrol peyaj peyechi pharmacy phone picnic " +
        "pipe piper plastic poche poribohon porikkha porikkhar porishodh poshak potato price procured " +
        "project purchase purchased rahim rater received recharge refund remittance rent repaid " +
        "restaurant restocked retail return returned rice rickshaw rim rocket roilo rokto ronger room " +
        "sabaner sack salami salary sale sales saree school sell selling sent sesh settled shampoo sharir " +
        "shirt shirter shodh shoes shop show snacks soap sobji sold soptahe sorborahokari soybean spend " +
        "spending spent spoiled spotify staff stationery sthanio stock store strip sugar summary supplier " +
        "supply syrup taka takay tea tel teler test theke this ticket tk to today took total towaler " +
        "towel train transferred transport tray tshirt tuition uber unit upohar upoharer vai vara " +
        "vegetables via visit vitamin wages wasted watch water week what wholesale wholesaler wifi te hate likhlam diary wallet janao takar jog dike por ese chilo dao ekhon uthlo rakhlam nishchit sondhay sokale oboshishto deoya saptahik beriye beriyeche komlo pouchalo poriman halka hostantor egiye peyeche somponno koreche masjure bohirgomon note countere pockete dhakka utsho byayer jogfol sonchoye barlo porlo berolo pocket bhari kach neyar kollane utso"
    ).split(' ').toSet()
    val BN_VOCAB: Set<String> = (
        "অন্য অফিস অর্ডার আছে আজ আজকে আটা আটার আদায় আমার আয় আলু ইন্টারনেট ইয়ারফোন ঈদ উপহার উপহারের " +
        "উবার এ এই একজন একাউন্ট এজেন্ট এর এলো ওয়াইফাই ওষুধ কত কনসার্ট কফি কভার করল করলাম করিম করে " +
        "কর্মচারীর কলম কলমের কসমেটিকস কাগজের কাছে কার্টন কিনতে কিনল কিনলাম কিনেছি কে কেজি কোম্পানির কোর্স " +
        "ক্যাশব্যাক ক্রয় ক্রিমের ক্রেতা ক্লায়েন্ট ক্ষতি ক্ষতিগ্রস্ত খরচ খরচের খাতা খাতার খাবার গেছে গেম " +
        "গেল গ্যালন গ্যাস ঘড়ি চা চার্জারের চাল চালের চিকিৎসা চিনি চিনির চেক চেয়ার জন্মদিনের জন্য জমা " +
        "জুতা জ্বালানি ঝাড়ুর টাকা টাকায় টি টিউশন টিকিট ট্রে ট্রেনের ডজন ডাক্তার ডালের ডিম ডিমের " +
        "ডিস্ট্রিবিউটর ঢাকার ঢুকল তেল তেলের তোয়ালের থেকে দাঁতের দাম দিতে দিয়ে দিল দিলাম দুধ দুপুরের " +
        "দেখাও দোকান দোকানে দোকানের ধার ধারে নগদ নতুন নষ্ট নাস্তা নিল নিলাম নেই নেটফ্লিক্স নৌকা পচে " +
        "পরিবহন পরিশোধ পরীক্ষা পরীক্ষার পাইকার পাইকারি পাইপের পাওনা পাওয়া পাঠাও পাঠানো পাঠালাম পাঠিয়েছি " +
        "পাঠিয়েছে পানির পারফিউম পিকনিক পেঁয়াজ পেট্রোল পেমেন্ট পেয়েছি পেরেকের পেল পেলাম পোশাক প্যাক " +
        "প্যাকেট প্যান্ট প্যান্টের প্যারাসিটামলের প্রজেক্ট প্লাস্টিক ফাইল ফার্মেসি ফি ফুচকা ফেরত ফেলে ফোন " +
        "ফ্যান ফ্রিল্যান্স ফ্ল্যাট বই বন্ধু বস্তা বাকি বাকিতে বাকির বাক্স বাজার বাড়িওয়ালা বান্ডিল বাবদ " +
        "বাবা বার্গার বালতির বাল্বের বাস বাসা বিকাশ বিক্রয় বিক্রি বিদেশ বিদ্যুৎ বিরিয়ানি বিল বেতন বোতল " +
        "বোনাস ব্যবসার ব্যয় ব্যাংক ব্যাগ ব্যান্ডেজ ব্যালেন্স ভাই ভাড়া ভিটামিনের মজুরি মা মাংস মাছ মাল " +
        "মাসিক মাসে মাসের মেট্রো মেয়াদ মোট মোবাইল রকেট রক্ত রঙের রহিম রাতের রিকশা রিচার্জ রিফান্ড রিম " +
        "রুম রেমিট্যান্স রেস্টুরেন্ট লট লাগলো শাড়ির শার্ট শার্টের শেষ শোধ শ্যাম্পুর সপ্তাহে সবজি সয়াবিন " +
        "সরবরাহকারী সরবরাহকারীকে সাবানের সালামি সিএনজি সিনেমার সিমেন্টের সিরাপের স্কুল স্টক স্টকে স্টোর " +
        "স্থানীয় স্ন্যাকস স্পটিফাই হয়ে হয়েছে হলো হাসপাতাল হাসান হিসাব হিসেবে হাতে লিখলাম ডায়েরিতে মানিব্যাগ জানাও টাকার যোগ দিকে পর এসে ছিল দাও এখন উঠল রাখলাম নিশ্চিত সন্ধ্যায় সকালে অবশিষ্ট দেওয়া সাপ্তাহিক বেরিয়ে বেরিয়েছে কমল পৌঁছাল পরিমাণ হালকা হস্তান্তর এগিয়ে পেয়েছে সম্পন্ন করেছে মাসজুড়ে বহির্গমন নোট কাউন্টারে পকেটে ধাক্কা উৎস ব্যয়ের যোগফল সঞ্চয়ে বাড়ল পড়ল বেরোল ভারী কাছ একাউন্টে পড়ে নেওয়ার কল্যাণে"
    ).split(' ').toSet()
    val BN_TO_BL: Map<String, String> = mapOf(
        "আছে" to "ache", "আজ" to "aj", "আজকে" to "ajke", "আটা" to "ata",
        "আদায়" to "aday", "আমার" to "amar", "আয়" to "ay", "আলু" to "alu",
        "এ" to "e", "এর" to "er", "এলো" to "elo", "ওষুধ" to "oshudh",
        "কত" to "koto", "করল" to "korlo", "কলম" to "kolom", "কাছে" to "kache",
        "কার্টন" to "carton", "কিনতে" to "kinte", "কিনলাম" to "kinlam", "কে" to "ke",
        "কেজি" to "kg", "ক্রয়" to "kroy", "ক্রেতা" to "kreta", "খরচ" to "khoroch",
        "খরচের" to "khorocher", "খাতা" to "khata", "গেল" to "gelo", "ঘড়ি" to "ghori",
        "চা" to "cha", "চাল" to "chal", "চিনি" to "chini", "জন্য" to "jonno",
        "জমা" to "joma", "জুতা" to "juta", "টাকা" to "taka", "টাকায়" to "takay",
        "ডজন" to "dozen", "ডিম" to "dim", "তেল" to "tel", "থেকে" to "theke",
        "দিল" to "dilo", "দিলাম" to "dilam", "দুধ" to "dudh", "দোকান" to "dokan",
        "দোকানের" to "dokaner", "ধার" to "dhar", "ধারে" to "dhare", "নগদ" to "nagad",
        "নতুন" to "notun", "নষ্ট" to "nosto", "নাস্তা" to "nasta", "নিল" to "nilo",
        "নিলাম" to "nilam", "পরিশোধ" to "porishodh", "পাইকার" to "paikar", "পাওনা" to "paona",
        "পাঠানো" to "pathano", "পাঠালাম" to "pathalam", "পেঁয়াজ" to "peyaj", "পেলাম" to "pelam",
        "পোশাক" to "poshak", "ফেরত" to "ferot", "বই" to "boi", "বস্তা" to "bosta",
        "বাকি" to "baki", "বাকিতে" to "bakite", "বাকির" to "bakir", "বাজার" to "bazar",
        "বাবদ" to "babod", "বিকাশ" to "bkash", "বিক্রি" to "bikri", "বিদ্যুৎ" to "biddut",
        "বিল" to "bill", "বেতন" to "beton", "ব্যাংক" to "bank", "ব্যাগ" to "bag",
        "ব্যালেন্স" to "balance", "ভাড়া" to "vara", "মাংস" to "mangsho", "মাছ" to "mach",
        "মাল" to "mal", "মাসিক" to "masik", "মাসে" to "mase", "মাসের" to "maser",
        "রকেট" to "rocket", "রিকশা" to "rickshaw", "লাগলো" to "laglo", "শার্ট" to "shirt",
        "শেষ" to "sesh", "শোধ" to "shodh", "সবজি" to "sobji", "স্টক" to "stock",
        "হলো" to "holo", "হিসাব" to "hisab", "হিসেবে" to "hisebe",
    )
    val BL_TO_BN: Map<String, String> = mapOf(
        "ache" to "আছে", "aday" to "আদায়", "aj" to "আজ", "ajke" to "আজকে",
        "alu" to "আলু", "amar" to "আমার", "ata" to "আটা", "ay" to "আয়",
        "babod" to "বাবদ", "bag" to "ব্যাগ", "baki" to "বাকি", "bakir" to "বাকির",
        "bakite" to "বাকিতে", "balance" to "ব্যালেন্স", "bank" to "ব্যাংক", "bazar" to "বাজার",
        "beton" to "বেতন", "biddut" to "বিদ্যুৎ", "bikri" to "বিক্রি", "bill" to "বিল",
        "bkash" to "বিকাশ", "boi" to "বই", "bosta" to "বস্তা", "carton" to "কার্টন",
        "cha" to "চা", "chal" to "চাল", "chini" to "চিনি", "dhar" to "ধার",
        "dhare" to "ধারে", "dilam" to "দিলাম", "dilo" to "দিল", "dim" to "ডিম",
        "doctor" to "ডাক্তার", "dokan" to "দোকান", "dokaner" to "দোকানের", "dozen" to "ডজন",
        "dudh" to "দুধ", "e" to "এ", "elo" to "এলো", "er" to "এর",
        "ferot" to "ফেরত", "gelo" to "গেল", "ghori" to "ঘড়ি", "hisab" to "হিসাব",
        "hisebe" to "হিসেবে", "holo" to "হলো", "hospital" to "হাসপাতাল", "joma" to "জমা",
        "jonno" to "জন্য", "juta" to "জুতা", "kache" to "কাছে", "ke" to "কে",
        "kg" to "কেজি", "khata" to "খাতা", "khoroch" to "খরচ", "khorocher" to "খরচের",
        "kinlam" to "কিনলাম", "kinte" to "কিনতে", "kolom" to "কলম", "korlo" to "করল",
        "koto" to "কত", "kreta" to "ক্রেতা", "kroy" to "ক্রয়", "laglo" to "লাগলো",
        "mach" to "মাছ", "mal" to "মাল", "mangsho" to "মাংস", "mase" to "মাসে",
        "maser" to "মাসের", "masik" to "মাসিক", "nagad" to "নগদ", "nasta" to "নাস্তা",
        "nilam" to "নিলাম", "nilo" to "নিল", "nosto" to "নষ্ট", "notun" to "নতুন",
        "oshudh" to "ওষুধ", "paikar" to "পাইকার", "paona" to "পাওনা", "pathalam" to "পাঠালাম",
        "pathano" to "পাঠানো", "pelam" to "পেলাম", "peyaj" to "পেঁয়াজ", "porishodh" to "পরিশোধ",
        "poshak" to "পোশাক", "rickshaw" to "রিকশা", "rocket" to "রকেট", "sesh" to "শেষ",
        "shirt" to "শার্ট", "shodh" to "শোধ", "sobji" to "সবজি", "stock" to "স্টক",
        "taka" to "টাকা", "takay" to "টাকায়", "tel" to "তেল", "theke" to "থেকে",
        "vara" to "ভাড়া",
    )
    val ABBREV: Map<String, String> = mapOf(
        "acc" to "account", "acct" to "account", "acnt" to "account", "adv" to "advance",
        "amt" to "amount", "bal" to "balance", "bazaar" to "bazar", "bdt" to "taka",
        "bikash" to "bkash", "bksh" to "bkash", "chaa" to "cha", "cust" to "customer",
        "dept" to "department", "doc" to "doctor", "dz" to "dozen", "elec" to "electricity",
        "exp" to "expense", "gms" to "gram", "govt" to "government", "hosp" to "hospital",
        "inv" to "invoice", "kgs" to "kg", "khorochh" to "khoroch", "ltr" to "litre",
        "ltrs" to "litre", "mbl" to "mobile", "meds" to "medicine", "ngd" to "nagad",
        "paymnt" to "payment", "pc" to "piece", "pcs" to "piece", "phn" to "phone",
        "pkt" to "packet", "pymt" to "payment", "qty" to "quantity", "rckt" to "rocket",
        "rcvd" to "received", "rs" to "taka", "sch" to "school", "supp" to "supplier",
        "tk" to "taka", "tks" to "taka", "trnsfr" to "transfer", "univ" to "university",
        "mt" to "mot", "pr" to "por", "jg" to "jog", "taak" to "taka", "tkaa" to "taka",
        "tak" to "taka", "tska" to "taka", "atka" to "taka", "taks" to "taka", "takk" to "taka",
    )
    val PROTECTED: Set<String> = setOf(
        "agamikal", "ajke", "arai", "dedh", "denai", "deyni",
        "dibo", "didn't", "didnt", "dilona", "dite", "ekhon",
        "gotokal", "haven't", "havent", "hobe", "hobena", "hoynai",
        "hoyni", "kalke", "kinbo", "kinini", "kinte", "lagbe",
        "lagbena", "na", "naa", "nai", "nei", "never",
        "no", "not", "painai", "paini", "pathabo", "paune",
        "porshu", "sare", "tomorrow", "will", "yesterday", "আগামীকাল",
        "আজকে", "আড়াই", "এখন", "কালকে", "কিনবো", "কিনিনি",
        "গতকাল", "দিবো", "দেইনি", "দেড়", "না", "নেই",
        "পরশু", "পাইনি", "পাঠাবো", "পৌনে", "লাগবে", "সাড়ে",
        "হবে", "হবেনা", "হয়নি",
    )
    val NEGATION: Set<String> = setOf(
        "deyni", "didn't", "didnt", "dilona", "haven't", "havent",
        "hobena", "hoynai", "hoyni", "kinini", "lagbena", "na",
        "naa", "nai", "nei", "never", "not", "painai",
        "paini", "কিনিনি", "দেইনি", "না", "নেই", "পাইনি",
        "হবেনা", "হয়নি",
    )
    val FUTURE: Set<String> = setOf(
        "agamikal", "dibo", "hobe", "kinbo", "lagbe", "pathabo",
        "tomorrow", "will", "আগামীকাল", "কিনবো", "দিবো", "পাঠাবো",
        "লাগবে", "হবে",
    )
    val UNITS: Map<String, Double> = mapOf(
        "aat" to 8.0, "ashi" to 80.0, "at" to 8.0, "atharo" to 18.0,
        "baro" to 12.0, "bish" to 20.0, "challish" to 40.0, "char" to 4.0,
        "chhoy" to 6.0, "choi" to 6.0, "chouddo" to 14.0, "dosh" to 10.0,
        "dui" to 2.0, "egaro" to 11.0, "eight" to 8.0, "eighty" to 80.0,
        "ek" to 1.0, "eleven" to 11.0, "fifteen" to 15.0, "fifty" to 50.0,
        "five" to 5.0, "forty" to 40.0, "four" to 4.0, "nine" to 9.0,
        "ninety" to 90.0, "nobboi" to 90.0, "noy" to 9.0, "one" to 1.0,
        "pach" to 5.0, "panch" to 5.0, "ponchash" to 50.0, "ponero" to 15.0,
        "saat" to 7.0, "seven" to 7.0, "seventy" to 70.0, "shait" to 60.0,
        "shat" to 7.0, "sholo" to 16.0, "six" to 6.0, "sixty" to 60.0,
        "sotero" to 17.0, "sottor" to 70.0, "ten" to 10.0, "tero" to 13.0,
        "thirty" to 30.0, "three" to 3.0, "tin" to 3.0, "trish" to 30.0,
        "twelve" to 12.0, "twenty" to 20.0, "two" to 2.0, "unish" to 19.0,
        "আট" to 8.0, "আঠারো" to 18.0, "আশি" to 80.0, "উনিশ" to 19.0,
        "এক" to 1.0, "এগারো" to 11.0, "চল্লিশ" to 40.0, "চার" to 4.0,
        "চৌদ্দ" to 14.0, "ছয়" to 6.0, "তিন" to 3.0, "তেরো" to 13.0,
        "ত্রিশ" to 30.0, "দশ" to 10.0, "দুই" to 2.0, "নব্বই" to 90.0,
        "নয়" to 9.0, "পঞ্চাশ" to 50.0, "পনেরো" to 15.0, "পাঁচ" to 5.0,
        "বারো" to 12.0, "বিশ" to 20.0, "ষাট" to 60.0, "ষোল" to 16.0,
        "সতেরো" to 17.0, "সত্তর" to 70.0, "সাত" to 7.0,
    )
    val MULTIPLIERS: Map<String, Double> = mapOf(
        "crore" to 10000000.0, "hajar" to 1000.0, "hazar" to 1000.0, "hundred" to 100.0,
        "koti" to 10000000.0, "lac" to 100000.0, "lakh" to 100000.0, "million" to 1000000.0,
        "shata" to 100.0, "sho" to 100.0, "shoto" to 100.0, "thousand" to 1000.0,
        "কোটি" to 10000000.0, "লাখ" to 100000.0, "শত" to 100.0, "শো" to 100.0,
        "হাজার" to 1000.0,
    )
    val FRACTION_PREFIX: Map<String, Double> = mapOf(
        "arai" to 2.5, "dedh" to 1.5, "আড়াই" to 2.5, "দেড়" to 1.5,
    )
    val HALF_PREFIX: Set<String> = setOf(
        "sare", "সাড়ে",
    )
    val QUARTER_LESS: Set<String> = setOf(
        "paune", "পৌনে",
    )
    val CURRENCY_WORDS: Set<String> = setOf(
        "bdt", "taka", "tk", "tks", "টাকা", "টাকায়",
        "টাকার",
    )
}
