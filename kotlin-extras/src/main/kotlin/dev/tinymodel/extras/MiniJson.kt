package dev.tinymodel.extras

/** Minimal JSON reader for taxonomy.json (objects/arrays/strings/numbers/
 *  booleans/null). Not a general-purpose JSON library. */
internal object MiniJson {
    fun parse(text: String): Any? {
        val p = Parser(text); val v = p.value(); p.ws()
        require(p.i == text.length) { "trailing characters in JSON" }
        return v
    }
    private class Parser(val s: String) {
        var i = 0
        fun ws() { while (i < s.length && s[i].isWhitespace()) i++ }
        fun value(): Any? {
            ws(); if (i >= s.length) error("unexpected end of JSON")
            return when (s[i]) {
                '{' -> obj(); '[' -> arr(); '"' -> str()
                't' -> lit("true", true); 'f' -> lit("false", false)
                'n' -> lit("null", null); else -> num()
            }
        }
        fun lit(word: String, v: Any?): Any? {
            require(s.startsWith(word, i)) { "bad literal at $i" }
            i += word.length; return v
        }
        fun obj(): Map<String, Any?> {
            i++; val out = mutableMapOf<String, Any?>(); ws()
            if (i < s.length && s[i] == '}') { i++; return out }
            while (true) {
                ws(); val k = str(); ws()
                require(i < s.length && s[i] == ':') { "expected ':' at $i" }
                i++; out[k] = value(); ws()
                if (i < s.length && s[i] == '}') { i++; return out }
                require(i < s.length && s[i] == ',') { "expected ',' at $i" }
                i++
            }
        }
        fun arr(): List<Any?> {
            i++; val out = mutableListOf<Any?>(); ws()
            if (i < s.length && s[i] == ']') { i++; return out }
            while (true) {
                out.add(value()); ws()
                if (i < s.length && s[i] == ']') { i++; return out }
                require(i < s.length && s[i] == ',') { "expected ',' at $i" }
                i++
            }
        }
        fun str(): String {
            require(i < s.length && s[i] == '"') { "expected string at $i" }
            i++; val sb = StringBuilder()
            while (i < s.length && s[i] != '"') {
                if (s[i] == '\\' && i + 1 < s.length) {
                    i++
                    when (s[i]) {
                        'n' -> sb.append('\n'); 't' -> sb.append('\t')
                        'r' -> sb.append('\r'); 'b' -> sb.append('\b')
                        'f' -> sb.append('\u000C')
                        'u' -> { sb.append(s.substring(i + 1, i + 5)
                            .toInt(16).toChar()); i += 4 }
                        else -> sb.append(s[i])
                    }
                    i++
                } else sb.append(s[i++])
            }
            require(i < s.length) { "unterminated string" }
            i++; return sb.toString()
        }
        fun num(): Double {
            val start = i
            while (i < s.length && s[i] in "-+0123456789.eE") i++
            return s.substring(start, i).toDouble()
        }
    }
}
