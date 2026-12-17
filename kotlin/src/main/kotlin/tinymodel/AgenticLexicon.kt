package tinymodel

// GENERATED verbatim from agentic_heads/lexicon.py + weights.py
// (2026-12-16 Kotlin parity port). Do not hand-edit cues/weights;
// regenerate from Python so parity cannot drift silently.
internal object AgenticLexicon {
    val LABELS = listOf("reminder", "task", "commitment", "order", "query")
    val CUES: Map<String, List<Pair<String, Int>>> = mapOf(
        "reminder" to listOf("mone koriye" to 5, "mone koriye dio" to 5, "mone koriye dao" to 5, "mone korie" to 5, "remind me" to 5, "remind koro" to 5, "reminder dao" to 5, "reminder set" to 5, "alarm dao" to 4, "alarm set" to 4, "bhule jeyo na" to 4, "bhule jeo na" to 4, "vule jeyo na" to 4, "bhule jaben na" to 4, "mone rakhio" to 4, "mone rekho" to 4, "janiye dio" to 3, "janiye dao" to 3, "মনে করিয়ে" to 5, "মনে করিয়ে দিও" to 5, "রিমাইন্ডার" to 5, "ভুলে যেও না" to 4, "ভুলে যাবেন না" to 4, "মনে রেখো" to 4, "জানিয়ে দিও" to 3, "অ্যালার্ম" to 4, "don't forget" to 4, "do not forget" to 4, "remind" to 4, "reminder" to 4, "wake me" to 4, "ghum theke jagiye" to 4, "nudge me" to 5, "buzz me" to 5, "make sure i remember" to 5, "kheyal rekho" to 4, "খেয়াল রেখো" to 4, "নাড়া দিও" to 4, "mathay rekho" to 5, "মাথায় রেখো" to 5, "nara dio" to 4, "give me a heads up" to 5, "heads up" to 2, "মনে করাইয়া" to 5, "মনে করাইও" to 5, "মনে করাই দিও" to 5, "মনে করাস" to 5, "মনে করাইয়া দিও" to 5, "জানাইও" to 4, "খেয়াল করাই" to 4, "নক দিও" to 5, "নক দিয়ো" to 5, "knock dio" to 5, "nok dio" to 5, "knock diyo" to 5, "nok diyo" to 5, "ভুলিস না" to 4, "মনে রাখিস" to 4, "mone koraiya" to 5, "mone koraio" to 5, "mone koray" to 5, "janaiyo" to 4, "alarm dio" to 4, "ping me" to 5, "don't let me forget" to 5, "do not let me forget" to 5, "bhule gele mone" to 4, "mone rakhis" to 4, "bolis" to 2, "বলিস" to 2, "মনে করাও" to 5, "কইও আমারে" to 4, "mone korio" to 5, "koio amake" to 4, "mone koraiya dio" to 5, "mone korai" to 5, "mone koraba" to 5, "মনে করাবা" to 5, "mono khorai" to 5, "mono korai" to 5, "mon ot rakhai" to 5, "মনো খরাই" to 5, "মনত রাখাই" to 5, "মনোত রাখাই" to 5, "janais" to 4, "janaiyen" to 4, "janaben" to 4, "janio" to 4, "janaiya dis" to 5, "janaiya dio" to 5, "janaiya diyen" to 5, "জানাইস" to 4, "জানাইয়েন" to 4, "জানাবেন" to 4, "জানিও" to 4, "জানাইয়া দিস" to 5, "জানাইয়া দিও" to 5, "khobor dis" to 5, "khobor dio" to 5, "khobor diyen" to 5, "খবর দিস" to 5, "খবর দিও" to 5, "খবর দিয়েন" to 5, "call dis" to 4, "call dio" to 4, "call diyen" to 4, "text dis" to 4, "text dio" to 4, "message dio" to 4, "message diyen" to 4, "মেসেজ দিও" to 4, "মেসেজ দিয়েন" to 4, "ping dio" to 5, "ping dis" to 5, "let me know" to 5, "uthai dio" to 5, "uthai dis" to 5, "উঠাই দিও" to 5, "dak diyen" to 4, "ডাক দিয়েন" to 4, "koiya dis" to 4, "কইয়া দিস" to 4, "mone koraben" to 5, "মনে করাবেন" to 5, "mone korais" to 5, "phone kore janais" to 5),
        "task" to listOf("korte hobe" to 4, "pathate hobe" to 4, "jete hobe" to 4, "korte hbe" to 4, "lagbe korte" to 3, "kaj ta" to 2, "kaaj ta" to 2, "todo" to 4, "to-do" to 4, "task" to 3, "করতে হবে" to 4, "পাঠাতে হবে" to 4, "যেতে হবে" to 4, "কাজটা" to 2, "need to" to 3, "have to" to 3, "must" to 3, "kore felo" to 3, "kore felte" to 3, "shesh korte" to 3, "complete koro" to 3, "complete korte" to 3, "joma dite" to 3, "joma dao" to 3, "জমা দিতে" to 3, "শেষ করতে" to 3, "check korte" to 2, "dekhte hobe" to 3, "likhte hobe" to 3, "porte hobe" to 3, "kinte hobe" to 3, "ante hobe" to 3, "dite hobe" to 3, "hobe" to 1, "kaj baki roilo" to 5, "কাজ বাকি রইল" to 5, "baki kaj" to 5, "বাকি কাজ" to 5, "pending work" to 5, "jot down" to 5, "likhe nao" to 5, "লিখে নাও" to 5, "thing on the plate" to 4, "on my plate" to 4, "on your plate" to 4, "baki kajer" to 5, "বাকি কাজের" to 5, "keep track" to 4, "বানাইয়া দাও" to 4, "বানাও" to 3, "সাজাইয়া দাও" to 4, "গুছাইয়া" to 3, "তুলনা করে দাও" to 4, "লিখে দাও" to 3, "করা বাকি" to 4, "হয় নাই" to 2, "summarize" to 4, "translate" to 4, "banao" to 3, "banaiya dao" to 4, "sajaiya dao" to 4, "guchaiya" to 3, "likhe dao" to 3, "kora baki" to 4, "hoy nai" to 2, "summary dao" to 4, "kore dao" to 4, "করে দাও" to 4, "pore dekho" to 3, "point kore bolo" to 3, "baniye felo" to 4, "upload dao" to 3, "jaite oibo" to 4, "jaite oibe" to 4, "যাইতে অইবো" to 4, "dite oibe" to 4, "দিতে অইবে" to 4, "kam ache" to 3, "কাম আছে" to 3, "ajker kaj" to 5, "আজকের কাজ" to 5, "ajker kam" to 4, "diye asho" to 4, "diye ashish" to 4, "diye asis" to 4, "দিয়ে আসো" to 4, "দিয়ে আসিস" to 4, "rekhe dao" to 4, "রেখে দাও" to 4, "rekhe jao" to 4, "রেখে যাও" to 4, "bondho kore" to 3, "বন্ধ করে" to 3, "thik kore" to 3, "ঠিক করে" to 3, "guchiye rakho" to 4, "guchiye rakhen" to 4, "গুছিয়ে রাখো" to 4, "lagiye dio" to 4, "লাগিয়ে দিও" to 4, "dhukiye dio" to 4, "ঢুকিয়ে দিও" to 4, "joma diye" to 4, "জমা দিয়ে" to 4, "ferot diye" to 3, "ফেরত দিয়ে" to 3, "niye jao" to 3, "নিয়ে যাও" to 3, "pouchhe dio" to 4, "পৌঁছে দিও" to 4, "help me" to 4, "forward" to 3),
        "commitment" to listOf("kotha dilam" to 5, "promise" to 5, "promis" to 4, "কথা দিলাম" to 5, "প্রমিজ" to 5, "ami dibo" to 4, "ami pathabo" to 4, "ami korbo" to 4, "ami asbo" to 4, "ami jabo" to 3, "ami kinbo" to 3, "ami anbo" to 3, "ami diye dibo" to 4, "diye dibo" to 4, "pathiye dibo" to 4, "kore dibo" to 4, "ferot dibo" to 4, "ফেরত দিব" to 4, "আমি দিব" to 4, "আমি পাঠাব" to 4, "আমি করব" to 4, "আমি আসব" to 4, "দিয়ে দিব" to 4, "পাঠিয়ে দিব" to 4, "i will" to 4, "i'll" to 4, "i promise" to 5, "will send" to 3, "will pay" to 3, "will come" to 3, "dibo" to 3, "pathabo" to 3, "korbo" to 2, "asbo" to 2, "দিব" to 3, "পাঠাব" to 3, "করব" to 2, "আসব" to 2, "nischoi dibo" to 4, "obossoi dibo" to 4, "অবশ্যই দিব" to 4, "i am on it" to 5, "i'm on it" to 5, "im on it" to 5, "rest assured" to 5, "consider it done" to 5, "bhorosa rakho" to 5, "bhorosa rakhen" to 5, "ভরসা রাখো" to 5, "ভরসা রাখেন" to 5, "ami lege gechi" to 4, "আমি লেগে গেছি" to 4, "peye jaba" to 4, "peye jaben" to 4, "পেয়ে যাবেন" to 4, "peye jabe" to 3, "dhore nao" to 3, "ধরে নাও" to 3, "you will have it" to 5, "you'll have it" to 5, "পেয়ে যাবে" to 3, "যাবো" to 3, "করবো" to 3, "দিবো" to 3, "পাঠাবো" to 3, "আসবো" to 3, "থাকবো" to 3, "হবো" to 2, "দিমু" to 4, "যামু" to 4, "করমু" to 4, "থাকমু" to 4, "যামুই" to 5, "দেখামুই" to 5, "দেখামু" to 4, "dimu" to 4, "jamu" to 4, "kormu" to 4, "anmu" to 4, "thakmu" to 4, "koirum" to 4, "কইরুম" to 4, "ঠিকই যাবো" to 5, "দেখে নিও" to 3, "debo" to 3, "nebo" to 3, "দেব" to 3, "নেব" to 3, "kore debo" to 4, "diye debo" to 4, "pathiye debo" to 4, "ferot debo" to 4, "কথা দিচ্ছি" to 5, "kotha dicchi" to 5, "kotha dichhi" to 5, "chinta koiro na" to 4, "chinta koro na" to 4, "চিন্তা করো না" to 4, "চিন্তা করবেন না" to 4, "tension nio na" to 4, "tension niben na" to 4, "টেনশন নিও না" to 4, "hota dilam" to 5, "হতা দিলাম" to 5, "diyum" to 4, "দিয়ুম" to 4),
        "order" to listOf("order dao" to 5, "order koro" to 5, "order korte" to 4, "order" to 4, "অর্ডার" to 5, "delivery dao" to 4, "deliver koro" to 4, "home delivery" to 4, "pathiye dao" to 3, "pathao" to 2, "পাঠাও" to 2, "পাঠিয়ে দাও" to 3, "lagbe" to 2, "লাগবে" to 2, "chai" to 1, "চাই" to 1, "dao" to 1, "দাও" to 1, "din" to 1, "ano" to 2, "আনো" to 2, "dokane order" to 5, "book koro" to 3, "booking dao" to 3, "reserve koro" to 3, "table book" to 3, "ship" to 3, "reserve" to 3, "রিজার্ভ রাখো" to 4, "রিজার্ভ" to 3, "হোম ডেলিভারি" to 4, "can i get" to 4, "sent over" to 3, "পাঠাইয়া দেন" to 5, "পাঠাই দেন" to 5, "পাঠাইয়া" to 3, "আনাইয়া দাও" to 5, "আনাইয়া" to 3, "রিচার্জ করে দাও" to 5, "পাঠানোর ব্যবস্থা" to 4, "লাগবো" to 2, "book me" to 5, "parcel koren" to 5, "pathaiya den" to 5, "pathai den" to 5, "anaiya dao" to 5, "recharge kore dao" to 5, "dako" to 3, "rakhen" to 2, "রাখেন" to 2, "lagbo" to 2, "পাঠান" to 3, "দিয়েন" to 3, "pathan" to 3, "diyen" to 3, "ডেলিভারি দিতে" to 4, "delivery dite" to 4, "পাঠিয়ে দিন" to 5, "pathiye din" to 5, "dakho" to 3, "kinna anis" to 5, "কিন্না আনিস" to 5, "kinna ano" to 4, "banaiya deo" to 4, "বানাইয়া দেও" to 4, "deo" to 2, "দেও" to 2, "book kore" to 4, "বুক করে" to 4, "book a" to 4, "vara korte" to 4, "ভাড়া নিতে" to 4, "ভাড়া করে" to 4, "recharge kore den" to 5, "রিচার্জ করে দেন" to 5, "cash on delivery" to 4, "ক্যাশ অন ডেলিভারি" to 4, "want to buy" to 4, "pathaben" to 3, "পাঠাবেন" to 3, "diye jan" to 3, "দিয়ে যান" to 3, "diya jao" to 4, "দিয়া যাও" to 4, "delivery dite hobe" to 4, "ডেলিভারি দিতে হবে" to 4),
        "query" to listOf("koto" to 3, "kobe" to 3, "kothay" to 3, "keno" to 3, "kivabe" to 3, "konta" to 3, "kokhon" to 3, "kemon" to 3, "jante chai" to 4, "jan te chai" to 4, "bolte parben" to 3, "bolte parbe" to 3, "কত" to 3, "কবে" to 3, "কোথায়" to 3, "কেন" to 3, "কীভাবে" to 3, "কোনটা" to 3, "কখন" to 3, "কেমন" to 3, "জানতে চাই" to 4, "how much" to 4, "how many" to 4, "when" to 3, "where" to 3, "why" to 3, "how" to 3, "what" to 3, "which" to 3, "who" to 3, "ki" to 2, "কি" to 2, "naki" to 2, "নাকি" to 2, "ki hobe" to 2, "ki ache" to 2, "ache ki" to 2, "hobe ki" to 2, "parbe ki" to 2, "parben ki" to 2, "আছে কি" to 2, "tell me if" to 5, "tell me whether" to 5, "kina janao" to 5, "কিনা জানাও" to 5, "kina" to 2, "কিনা" to 2, "দেখাও" to 3, "দেখতে চাই" to 4, "dekhte chai" to 4, "কী কী" to 3)
    )
    val SELF_FUTURE = listOf("dibo", "pathabo", "korbo", "asbo", "jabo", "kinbo", "anbo", "dekhbo", "likhbo", "porbo", "khelbo", "thakbo", "debo", "nebo", "দিব", "পাঠাব", "করব", "আসব", "যাব", "কিনব", "আনব", "দেব", "নেব")
    val OTHER_IMPERATIVE = listOf("dao", "koro", "pathao", "ano", "dekhao", "kholo", "dio", "dis", "den", "দিও", "bondho", "rakho", "banao", "likho", "poro", "দাও", "করো", "পাঠাও", "আনো", "দেখাও", "খোলো", "দেন", "পাঠাইয়া", "আনাইয়া", "koren", "dako", "rakhen", "jeyo", "jeo", "যেও")
    val OBLIGATION = listOf("korte hobe", "pathate hobe", "jete hobe", "dite hobe", "kinte hobe", "ante hobe", "dekhte hobe", "likhte hobe", "করতে হবে", "পাঠাতে হবে", "যেতে হবে", "দিতে হবে")
    val GIVE_VERBS = listOf("dibo", "pathabo", "diye dibo", "pathiye dibo", "ferot dibo", "debo", "diye debo", "pathiye debo", "ferot debo", "dao", "pathao", "din", "দিব", "পাঠাব", "দাও", "পাঠাও", "দেব", "give", "send", "pay", "deliver")
    val RECEIVE_VERBS = listOf("pabo", "paben", "asbe", "ashbe", "peyechi", "peye", "পাব", "আসবে", "পেয়েছি", "receive", "get", "arrive")
    val BUY_VERBS = listOf("kinbo", "kinte", "kine", "anbo", "আনব", "কিনব", "কিনতে", "buy", "order")
    val SELL_VERBS = listOf("bikri", "বিক্রি", "sell")
    val SELF_SUBJECTS = listOf("ami", "আমি", "i", "we")
    val OTHER_SUBJECTS = listOf("tumi", "apni", "তুমি", "আপনি", "you")
    val SELF_RECIPIENTS = listOf("amake", "amar jonno", "আমাকে", "me", "for me")
    val NEGATIONS = listOf("na", "nai", "nei", "not", "never", "don't", "না", "নাই", "নেই", "parbo na", "hobe na", "dibo na", "korbo na")
    val CONDITIONALS = listOf("jodi", "if", "যদি", "hole", "হলে", "whenever")
    val STOPWORDS = setOf("a", "ache", "amar", "ami", "an", "and", "apnar", "apni", "ar", "ase", "at", "chilo", "doya", "e", "ebong", "ekjon", "ekta", "er", "for", "gula", "gulo", "hbe", "hobe", "in", "ke", "kore", "o", "of", "on", "please", "r", "ta", "te", "the", "ti", "to", "tomar", "tumi", "আপনার", "আপনি", "আমার", "আমি", "আর", "এ", "একটা", "এবং", "এর", "কে", "গুলো", "টা", "টি", "তুমি", "তে", "তোমার")
    val EN_IMPERATIVE = setOf("arrange", "bring", "buy", "call", "check", "clean", "close", "compare", "confirm", "delete", "draft", "drop", "finish", "fix", "forward", "help", "iron", "keep", "lock", "make", "meet", "move", "open", "organize", "photocopy", "plan", "prepare", "print", "read", "remove", "review", "scan", "send", "sign", "store", "submit", "summarize", "translate", "update", "upload", "visit", "wash", "write")
    val SCALES = doubleArrayOf(0.013435654005690243, 0.025967567495545105, 0.021350370380037904, 0.012941350538426731, 0.010717840393761655)
    val BIASES = doubleArrayOf(-0.390161, -0.432189, -0.251406, 0.8481, 0.225657)
    val WEIGHTS_B85: String =
        "^!EDl^7-i?@%-Bg@&WSp!SNxt`Xm22_X+*{^!gIR`5Qj^CipM(_cHkf|I+sT^7j1d{q*%M@BH!y2Nfs%{rU6w2=(_f3(*1j{S*cN" +
        "4I3Qs3i|!}|MM8{{qOb^;P2!77XJet5*!L9;Ta<U{P^\$v>;eDcG6VMYE%5XH2LBBf_wxoU1ODdv|N9R8`vfNJ01eO\$;0E^q2Ko8q" +
        "!}0tF=my~c{`)B){SYuR{s80s{vQAN4iESl?ceG02PE+u0r3C<82SqjAq*KD2K4<a;`svq7dQU+@%sJ?`}h4K{r?jK_#74{4Fm-w" +
        "_2&BrECv4S{`&m#{r><3?-Tt9{Qm#-AnyS5^XS<5{q*<p@e4N_8utVK)cXuK<o*Bx1oip>{`T_r{`LF^Gu#gO{QM{J{{\$2F@&63x" +
        "{PGkQ=@Sjt{U-0g4lo=c1%LSu_zdR|0{i|5{2A}}B>?aG?&t2t@C5hy@FepI_V)Mq^#SGm1ODge{1EQ=-R}4T`2zOu3HJ;v75@GH" +
        "{P`UE{UGTY6Bg?i`0N=I3kB)<`pDKQ`1|<y=@0_;{{Gwj0_hOv1N`_1B@7kw3iAOS{{RK+<|`ol2mku|7ykk\${u})f`!f0eEB)yL" +
        "|MV0W3i01U0VE#(7vT5?`wbob0txj79{Kn7ztH^p5cdQN_W1Sx7YOUr1snJL6%PL{_45c302>%9>M\$xD2>|y8L;5NT>JI<^ApQge" +
        "2<!b5`~(Ry_URN1-1_7P5c>P}@&Y;B`UDgw{yh2w02Kc700lnx-}&nH^#J)A`2HXH4*eVW>iz!;{`~{~7wGK!>;C%r-vt%h>j(b*" +
        "X5jJ!1^Wg46aD)8@%TXe3IhEF><|3y=K}}+>;VA(@c#n&^wbRa_yH03{S5FQ3ij~<67u--{~ZGF0`v9z{{\$l&;rB7_GGze{8RRnp" +
        "9YzQM@Nh2t`2_R_6B__45fAu28sYo{`3?U3{{RL&?m+zj`~vm_{|x>O*#!08>GlQw{uTED0{aU7^#JeK_XtP<?Dhrr`RNTj0u2xe" +
        "_;?Ha`ST3?0RH?&^FSos0Q2<!{qp@8_agrk@b&-b0UAjL?fvxl@&Ft10QJ}h`TzV7G3(_U_w5b(CiwXOJ@)hh>+whe<^SUN3G?+G" +
        "7yjZP?*9Go?E?7t{qgby`1BtB2@&}<3i1r?2l@N`_xJk~^9A+r(g^|K_WAn+{{{5-`3m\$R>n#1x`}_a;OxOMQ1pNRZ>-_)*{Tluy" +
        "01)s<068K97yaQJ0s0IqBn<NK5EB9W_y+q11ncf11rh%H{R9B}{qqG51^qPt0x13f`33&>07Cfw`|j@s`V9Q~`Udv-3k(1P1ONsK" +
        "@d*0z{`&#|{s8~}1qT6t{Q&j%^8NY)|M~3!_CX2-3<3TU|N8?1`T+j?0{{pV0RI5_5&-=4{Rsd30{#O200sd2{0;&A{|@{4|NIF4" +
        "?fC-x|M(93_WJ(^^ZWV\$0|Wa7_W%G7`~3Ox`||(+_5S|<{Qmy<5dR4N{{Hd*|Nit2{t-(8{rwC90tWr@KK%a*3jg!~{s8_21pEl}" +
        "`v3_7{`&v`_yhy`_XYO(`uGL@008~~@B#h(`w0E@2KoN^M*Q{w{`mj;6#oDG{r~^>{{aI32>\$r`0sjy5{PF+-_y7L_|NZ#}0|x*B" +
        "^9KI|0RsCB2KxX4`vn&L|2g~s1pxE``uzd`?EL}u1^@p21q1#6|NHz7`TYj{{15{B`vCm>0{rd&4*>u30sQ{^3=aYB2K4&v0sZ>|" +
        "{`MdC000v6{|Ep90Q(LC|NaU70t)>2{{IC00RH_02>ts2{rxll{r~?4|NZy-_V)b*`~VUA0R#d33IF;6{{Hh62J!X+`uRcz0tEs9" +
        "^Zo|>_&r1p1N`|1`vU\$90RjH}|NjF5{Qms;`u_zG1p5F10R{X5_xbq;0R1Qe^8fz&3IqiN{`~&{1N`;>01N;90QUj;{`&j?00{j7" +
        "0si~{|M2+&_znI4^g#ju0Qmv{1Nj93`vUm#`1}3+0R8~{1O@%`{{H&=`Udz3{sII3_5J}E1pxp4|M~s|0R{p71pNO503rVZ^Z+FS" +
        "Ap`~a`u_m({{IR4|Ml?!0Qvv?0Q>+80{sCJ{{a2~{r~p*0Q~#?2>}HE3;+H2^!WAo`Tq+1@c;z?0{;U2_yq\$9{R9F2^8Nk*`~dm@" +
        "|M(dFKl%Ii{Qm;{^#K6?2K)*A{r>{|{r~^^{{;IB`V#*BJ^uR\$|M(CO{rmX-008|4GXMG?^zQ)u3Hk~C`1tw&`SJJx{QnmL`1%I{" +
        "1N;Z}{Py|){ty5E6aN1I`St++2KyQ90r>X+^Zfhk7X||R0QUU?{|WyM{0=N6`vLg<3-\$UH1`j~@{Qv&_3-A8>{ssX4|NH~|`uX\$m" +
        "0QnC9{`dg;{rL9{_5Aw>{Qmd;_5u3{`Tzm?{`>O*2>|{3`1l+H0|x&M{ss*I_Wk+%0rdC)1q=ZF{QUz13I6r@0Q&*-`T!T}`~3U^" +
        "`vCs{2>\$)||N8s{{{{#82mJpd{sR&R1pxT_1`PWD1pOBM{Pg|y_xt=j3jF~40ssO72LS*C2>t*02Lk-~00H{|0Qm0!05tvi{{H~{" +
        "`~m&>_Wb|(1Ox!~|N9C6{{jCC`~Cp^`uh6;`~Um^0P_I=0{#H`0sI33|M>R)2>ks50sZ^?`2z3&_yFqp1NjGk{`vm){Q>{|`~d&a" +
        "`~vt2?FQ@t0{1%q7U%W;_xuC=2>1B@76TRi2k;I72NVhV3-|f;0uuuI{QLwT01^rK`33?F|NH+90s#dS?EVZ80TllD^Y;DwCh__J" +
        "0ss935d;7b^8@?t^%wT}4*~uC2lM&z|Nrs(2m<T%`~B+z`RwEk4Ep;21pf;f<^u=%1^pfY{{sL20XgvX8vqUl2>Jm3_4@w>C==lW" +
        "`t|wx0Q&;~4F3)O`1Stp`}zL*>;UQk2J{2=`TYP85Bmf41N{I282t42`TPv{{6GN%?*RV!0Q(;J1@Zs>3i\$s71O5*J@&y3u`t>Rb" +
        "{@VNo`Tzd=`2zg_{`~^`{{#R&1_ccR0r&v|0}lW8_6rFJ{|@-}{{i~`@&6\$a0}J{K74ii<{_+YY59t2\${OJ4+1^);20u=uQ0r&R+" +
        "^8pk62=xk67XtteBKQ6I{{R#K{0-O!00aE+|M&C{9`FkO{sHy|0|)T>^#%O?1pOHO{~j0k_7dg+|NZp>6ae=6{@mye|M~U)2?YcI" +
        "{{lGr{u>4B2>tvc_6_^^`TYC+^#Jr45cl@|{sHy|?*9Py`vU_5{q+R@1^WB|0Rj8<2NVGQ{rmj?0q^_<`~CR>0rmj=@Bse*PUZvg" +
        "{}1;A3Hc5H_5J=*_4oP(0{#E{{{Z~&0|NH={PFGy`wIaM@c;)27WxDH_xk?\$1P1^A{`LbC`SAe<Cj#XK>iYZ?68`}r3;zW8|L-mW" +
        "0Qvv<0Qm6~1o;{F4gd}g`vXb^_4)k#^!@@0`UV&E_8B4gDgXKr?*8@a90mXV+x-Ll{rd&}{rw01@&oMy`}zI+;0_4(C;\$8c_WJ<-" +
        "{Q3s_4J8Kq`~L\$80RsX53j6U2+zA)~|ML3&5cnPm0TKE0>JtF<{^kPu_A3\$p_VWP%7VZWF`T+F``1kwy1^)l?_44-s0R{v8|NZ{`" +
        "_U!=!0{j0t02lfG_5Aq>`TO|!1pEd6|NZ{`4*coz5&r)K_!9N?0RrFh`4IU5{pkG+{sIUG1poi^2LbOv0Q3d`{VD\$p`vv\$1`1\$t>" +
        "`1k_;EdTic000U1{v7cC{s0X52=?;{{`UC%{}%}V_7e8`3hw#>BKQ{t{QLO@_x%|B3i|=>8~*nb2KoH~_z?jA1^og0{{8zK|Nj3F" +
        "{{#i>00{c^?+pz!{rUm^00;UJ`S<)LB?A2A4gCN8>j?V-1p)vF6A}dd{`Cz5|Na#60QCC-1P}-I0Q>_C`vUv;5bgl;{{a0M|MvI(" +
        "3jF~4{1*WF`1%F<_y+y~{Q?aD1pff`2lDv{3M}#f`2PAM^8qXN_wZEo9sdgYfAa665BUJ!4EP861^V*575DHS7zhmq4Di\$b4B6@a" +
        "@D~E||0^BK0{-;f^4#p&`S1og-zNwH2nYQT2lx5r=fU9``Rx7s1OECj0w(*;dM(@f@7D\$XAqfBH3J>`K`~w654*3J=-uD|`_2BLg" +
        "==T5P{4NgZ>I5<P{0B=QBm@%%7X{(mB@O%l`TqS6\$Q}LZ>FyW*2LkHU`n1>&<pJ^c{r3L*CG`mN>i%)`4I?V}{_y?*{Qv9%_viol" +
        "`WOfE()1\$#?)3s8`TGOz_YeI90SD~<-tz<a{2kvL8{h)\$;r#^!1^Mb0_ZkBJ4)+P@`T_Fz^dkQa2@Bx?2kjH<5%%!#^ZWt?a`^J@" +
        "3jYGg^#l9p1tAmj{qFh|>gVhk@AC8>{{b@e5dYd1`waf??(X;P4DuB_>Gk&c3DM;1|MT|!{^A4j1L__I>jCTl2^0&-^85e+;q&&?" +
        "_YnCB6!ZoB76B(F3=anZ{~ZMW5dHug`S>5~^ZpG21Ongf`rQ`w6zA3V2p!Y-4F?<&DIVU#1oklk>hS;c{{6`m1LEO9`T-c%0rBwq" +
        "04NUY7WNJ94)zE9@cP>O6#xSK{OtMY{p|<>*6kkv|NHd|^!@<f2;24o=nN6}{1W{E{}S&A5cUEA)Z+Ui@(2*{{VV|g1^Ox4C<PM(" +
        "===Za_z3k90`U#<4d?>h^zjAl@%rJ^<_`Y&^\$-I9`wIm10~Ywq4e96b2M7E4-wOZM_W\$S%{r}_k1MbfD|MLY50q^17CmiSf_yGFe" +
        "1pks12_5<d2m}uB`u*u3)&dGX?gjhzQ2zen?C1ac?i2j>_y6t;9}E2rH~#qh>mA|?&G6wB@c{btEe-(%4i4=3{~PiF0|M?41@`aT" +
        "_w+XT\$p-T81QYB1=_L02|Lytu@b}a1{N?@\$@CUs2@a*mY>F3`38{_!\$6!HG(;{W^i^IRDJ4cq?+@BahlJNWzl`1{(-|M4C8Qt~KE" +
        "0Qe6j?GFq90{s8w0^{8d{ruer_7U>_{rtuB4Cdkg0OS7y^#b\$%`w{}v7U3l3|2pjh4cG<j?C&q*Q5GZo>gwJ6>jEh62>;?X3-4j~" +
        "`vdau+eGW-2`1_Y?dtFZ^7ttZ2sz#T<@WUo^!X9t?fV?t{tf^i{R8jd^%N%l9Q5!8=I;CJ`v(c?{Q~^@=n4hV?eFp*T>IDg`ugMo" +
        "`}y(sB{%lW_39GX)fWRF;XU>O^8Enh;`RL^{Qmjk1M=|X0P-dJ?yU>(1OV{d;`Rp}`y>A_1or&b045Ca^78}y{Nw)|Bn}+-4gKf;" +
        "0@(5Z|Mvnf{pStp`}0cg7y2FaE&dAr5BTW*^a3IY(;w^c0Qdp)2>k#S1poZV{pRrI{QK?v{P+6\$-~1>38211Q`TFw+_5%7b^Dwvn" +
        "|M&Rg-0vCh?fC%;{r~mn5Bc#A74iZ60s8sU0Pghx?DIAE`W@N%^Y{Md@cH%t0s\$oN`vL#`5(@_7^)5R55fJ<j4Eg#K^8)c7{r}?h" +
        "=K}xj_v+*P>-zox_5S<<F7y5d7Z&XR0RZg={ow%P_y7g|{QU(H>-_xo`1<QC0@C980x<yq_Xzm*{t@jW`Vj*5+aDSK@\$~)%`WgZA" +
        "`vnF3{{8#^@%Rk;0pjN20qFz<B>)2;{vr1G`|kh!5cU291OWp0^X~#C9vRU40_O!D0sr#)3ljVO;vM|*5B>qp^7;H1{s05`5DozQ" +
        "_z&;rC;9da|NrM9`2*eq0r&du?f38g>KXXz>IwSw{Nv{Z00Q\$Q{_g?({u\$%`2m\$jD_5}X;`uhR%_WCL?1OfQ}1^Mv)=>Gcx{qj2a" +
        "2`%{f1OE5*_5A7e_Wle2{Sx)_{_F1c^6})~{q833+xY(p@7Czm04eqTGV=WW0|5sA01W^4{ty52_3roq`1Shv`vDC41^M*-5e@15" +
        "4+Q@8`sexg6Z!c9?l2nv0{Q>*^aCjA{}%ZF{U`<W6Xy8<{~9v%`SlYK2=@Z}{q^<!_w(cd|NQ~v^Y;e;{{IB^5c?Dt{P6VnBk=*>" +
        "6Zic0^%URT1L*%4`V9a6@\$&!u{QdjT3<d=A^!x<!@c#lP2?Nvo`v2|u0|yQP0u%rk04VhG?)(P\${{Z;y7XRV&`S<z~6#wG%`Tg<)" +
        "NBrjB@c{z-4*~Lj_6`9T^a}|45d{MO=>!7&^#<+*8vOJ7|Mw><@Bsl95A^^5{RZ+Q{?PLr761P8{_iyI`T6(w-Tn6w|MUC#00Q#<" +
        "0q^ng?DPru=>Pxu^V8Z67Vj7W72Eay{vq}8^AY^?{`&#(59\$d3{_6h&>ka\$b^!Eq<{2BoD0_O(*10MJC@e%Xz67>1}|NZ<5`UwQ)" +
        "`TgYg8|*Oj`}*DV1@a{O_UHfhApP+D0Qvp__T}mA0`&I({Q~~+HTCb^-3;{oGY;Pc@B#P>6\$0<^{rLO>{{IFU^6(Mn{_z{<?dk6S" +
        "@A(7+`Va5@@c{<<6)FMn_!aIS2MGQ!_5Sxg4-)kA1pM#*_zM*F03P}B{`>v-83Fn9F82QO;o>RN3<5O(|NQv-^WrJs^X>i;2>bu`" +
        ">)90k@Bjea1@!*s|ML3-|NRZ*0QKDg@yinw{S*G@3Hcfk>+J;h{{0dW{|f@``uhR<9`geD_!!#&1^?;-{~GuJ{0sp1^z#4*`{MEv"
}
