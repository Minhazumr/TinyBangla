package tinymodel

import kotlin.system.exitProcess

/** Differential parity vs Python agentic_heads (AgenticGoldens). */
private fun pyStr(v: Any?): String = when (v) {
    null -> "None"
    is Boolean -> if (v) "True" else "False"
    is Double -> {
        // Python str(float): 500.0, 0.99, 0.0
        var s = v.toString()
        if (!s.contains('.') && !s.contains('E')) s += ".0"
        s
    }
    else -> v.toString()
}

private fun clauseString(c: AgenticResult): String {
    val temp = c.slots.temporal.joinToString(";") { e ->
        listOf(e.kind, pyStr(e.iso), pyStr(e.time),
               pyStr(e.offsetDays), e.status, pyStr(e.reason),
               e.candidates.joinToString(",")).joinToString("|")
    }
    return listOf(
        pyStr(c.label), c.status, c.source, pyStr(c.confidence),
        c.candidates.joinToString(","), pyStr(c.reason),
        c.ruleScores.entries.joinToString(",") { "${it.key}:${it.value}" },
        c.modelProba.entries.joinToString(",") {
            "${it.key}:${pyStr(it.value)}" },
        c.direction.actor, pyStr(c.direction.recipient), c.direction.flow,
        pyStr(c.slots.amount),
        c.slots.quantity?.let { "${pyStr(it.value)}:${it.unit}" } ?: "None",
        pyStr(c.slots.actionText), temp, c.polarity,
        pyStr(c.conditional), c.needsConfirmation.joinToString(","),
        pyStr(c.connector), pyStr(c.relation),
    ).joinToString("|")
}

fun main() {
    var pass = 0; var fail = 0
    for ((text, status, expected) in AgenticGoldens.CASES) {
        val r = AgenticHeads.analyzeAgentic(text, "2026-12-14")
        val got = r.clauses.joinToString("~") { clauseString(it) }
        if (r.status == status && got == expected) pass++
        else {
            fail++
            println("FAIL $text")
            println("  exp $status $expected")
            println("  got ${r.status} $got")
        }
    }
    // _decide ood-mass branch (candidate weights, not shipped)
    val d = AgenticHeads.decide(
        mapOf("order" to 2),
        mapOf("reminder" to 0.01, "task" to 0.01,
              "commitment" to 0.01, "order" to 0.01,
              "query" to 0.01, "ood" to 0.95))
    if (d.status == "abstain" && d.reason == "ood_mass") pass++
    else { fail++; println("FAIL decide ood: $d") }
    // Adam dual8k txn heads parity (intent; Python test_txn_heads)
    val txnCases = listOf(
        Triple("bajar theke 500 takar mach kinlam", "expense", true),
        Triple("salary 30000 taka account e dhuklo", "income", true),
        Triple("bkash theke bank e 5000 pathalam", "transfer", true),
        Triple("amar balance koto ache", "query", true),
        Triple("customer 200 takar chal kinlo", "sell", false),
        Triple("supplier theke 5000 takar mal kinlam", "purchase", false),
        Triple("rahim 1000 taka baki rekheche", "due", false),
        Triple("baki taka shodh kore dilo", "payment_received", false))
    for ((text, intent, personal) in txnCases) {
        val r = if (personal) TxnHeads.predictPersonal(text)
                else TxnHeads.predictStore(text)
        if (r.first == intent) pass++
        else { fail++; println("FAIL txn $text exp $intent got $r") }
    }
    println("AGENTIC PARITY $pass PASS, FAILURES: $fail")
    if (fail > 0) exitProcess(1)
}
