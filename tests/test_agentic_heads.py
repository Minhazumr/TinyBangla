"""Tests for the agentic heads (docs/AGENTIC-HEADS.md).

Authored cases + the synthetic eval probe; neither is a real-world
accuracy claim. Reference date fixed: 2026-12-14 is a Monday.
"""
import os
import unittest
from datetime import date

from agentic_heads import analyze_agentic, classify_clause, split_clauses
from agentic_heads import model
from agentic_heads.eval_probe import (COMPOUND_CASES, DIRECTION_CASES,
                                      SINGLE_CASES, run_eval)

REF = date(2026, 12, 14)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class SingleHeadTest(unittest.TestCase):
    def test_each_label(self):
        cases = {
            "reminder": "agamikal sokale mone koriye dio",
            "task": "report ta pathate hobe",
            "commitment": "ami kalke taka diye dibo",
            "order": "2kg chal pathao bashay",
            "query": "ei boi tar dam koto?",
        }
        for label, text in cases.items():
            got = classify_clause(text, REF)
            self.assertEqual((got["label"], got["status"]),
                             (label, "resolved"), text)

    def test_bangla_script(self):
        self.assertEqual(
            classify_clause("আমি কালকে টাকা দিব", REF)["label"],
            "commitment")
        self.assertEqual(
            classify_clause("তিন কেজি চাল পাঠাও", REF)["label"], "order")
        self.assertEqual(
            classify_clause("কবে আসবে তুমি", REF)["label"], "query")

    def test_self_subject_future_and_bring_source(self):
        # Speaker acts (commitment), not a seller order, despite the
        # goods verb; bring-imperative + source is an order clause.
        got = classify_clause("ami bajar theke mach kine anbo", REF)
        self.assertEqual((got["label"], got["status"]),
                         ("commitment", "resolved"))
        got = analyze_agentic(
            "bazar theke mach ano ebong ranna korte hobe", REF)
        self.assertEqual(got["labels"], ["order", "task"])

    def test_interrogative_gets_no_self_subject_boost(self):
        # ami + -bo inside a question asks, not promises: the +1
        # self-subject boost must not fire (Banglish and Bangla).
        from agentic_heads.heads import _rule_scores
        for text in ("hisab ta kobe pabo ami", "ami ki jabo?",
                     "আমি কি যাব?", "আমি কবে টাকা পাব"):
            _scores, evidence = _rule_scores(text)
            self.assertNotIn("<self-subject+future>",
                             evidence.get("commitment", []), text)
        # 2026-12-20 learned-disagree veto: Head A reads these
        # self-future questions as commitment >= query thr 0.50,
        # so they ask instead of resolving query (never commit).
        for text in ("hisab ta kobe pabo ami", "ami ki jabo?"):
            got = classify_clause(text, REF)
            self.assertEqual((got["label"], got["status"], got["reason"]),
                             (None, "ambiguous", "learned_disagree"), text)

    def test_kokhon_kemon_naki_are_queries_not_commitments(self):
        # kokhon/kemon/naki (+ Bangla mirrors) ask, not promise:
        # no self-subject boost, and never a resolved commitment.
        from agentic_heads.heads import _rule_scores
        for text in ("ami kokhon jabo", "ami kemon kore jabo",
                     "ami jabo naki", "আমি কখন যাব", "আমি যাব নাকি",
                     "আমি কেমন করে যাব"):
            _scores, evidence = _rule_scores(text)
            self.assertNotIn("<self-subject+future>",
                             evidence.get("commitment", []), text)
            got = classify_clause(text, REF)
            self.assertNotEqual(
                (got["label"], got["status"]),
                ("commitment", "resolved"), text)
        # 2026-12-20 learned-disagree veto asks the self-future
        # forms (Head A commitment); other-person stays query.
        for text in ("ami kokhon jabo", "আমি কখন যাব"):
            got = classify_clause(text, REF)
            self.assertEqual((got["label"], got["status"], got["reason"]),
                             (None, "ambiguous", "learned_disagree"), text)
        got = classify_clause("kokhon asbe tumi", REF)
        self.assertEqual((got["label"], got["status"]),
                         ("query", "resolved"))

    def test_reminder_nudge_cues(self):
        # Defining reminder phrasings the lexicon missed, in all
        # three scripts; "kheyal rekho" = bear in mind.
        for text in ("nudge me tomorrow at 7 pm to call the doctor",
                     "buzz me on sunday at noon",
                     "make sure i remember to submit the form tonight",
                     "ektu kheyal rekho agamikal sokale phone kora",
                     "একটু খেয়াল রেখো আগামীকাল সকালে ফোন করা",
                     "শুক্রবার সকাল ৯টায় একটু নাড়া দিও"):
            got = classify_clause(text, REF)
            self.assertEqual((got["label"], got["status"]),
                             ("reminder", "resolved"), text)

    def test_commitment_assurance_cues(self):
        # Assurance idioms in all three scripts: speaker takes it on.
        for text in ("i am on it, report by friday",
                     "rest assured, renew the client by friday",
                     "consider it done by monday",
                     "bhorosa rakho, shukrobar er moddhe peye jaba",
                     "ভরসা রাখেন, আগামীকাল পেয়ে যাবেন",
                     "ami lege gechi, report agamikal sesh",
                     "আমি লেগে গেছি, রিপোর্ট আগামীকাল শেষ"):
            got = classify_clause(text, REF)
            self.assertEqual((got["label"], got["status"]),
                             ("commitment", "resolved"), text)

    def test_task_capture_and_order_cues(self):
        # Task-capture idioms and goods-request verbs the lexicon
        # missed, in all three scripts.
        for text in ("kaj baki roilo: report dekhano agami soptaho",
                     "কাজ বাকি রইল: ফোন পাঠানো রবিবার বিকালে",
                     "pending work: submit the ticket by saturday",
                     "jot down fix the passport for next week",
                     "likhe nao, file check kora ajke sondhay",
                     "লিখে নাও, আগামীকাল ফর্ম জমা দেওয়া"):
            got = classify_clause(text, REF)
            self.assertEqual((got["label"], got["status"]),
                             ("task", "resolved"), text)
        for text in ("ship 10 fresh fish to the savar pharmacy",
                     "reserve 2 fresh yoghurt for tonight at 7 pm",
                     "আগামীকালের জন্য ৩টা দেশি আলু রিজার্ভ রাখো",
                     "হোম ডেলিভারি দাও ১ ডজন তাজা কলা",
                     "can i get 5 fresh milk sent over on monday?"):
            got = classify_clause(text, REF)
            self.assertEqual((got["label"], got["status"]),
                             ("order", "resolved"), text)

    def test_polite_passive_delivery_and_watch_notes(self):
        # Quantity-gated polite passive delivery is an order;
        # non-quantity and money-only forms stay query.
        got = classify_clause("৫ কেজি চাল পাঠানো যাবে কি?", REF)
        self.assertEqual((got["label"], got["status"]),
                         ("order", "resolved"))
        self.assertIn("<qty+passive-delivery>", got["evidence"])
        # 2026-12-20 learned-disagree veto: Head A reads these
        # Latin/mixed passive-delivery forms as query >= order
        # thr 0.55, so they ask (rule evidence still order).
        for text in ("5 kg chal pathano jabe ki?",
                     "2 litre dudh dewa jabe ki?",
                     "৩টা ডিম দেওয়া যাবে কি?"):
            got = classify_clause(text, REF)
            self.assertEqual((got["label"], got["status"], got["reason"]),
                             (None, "ambiguous", "learned_disagree"), text)
            self.assertIn("<qty+passive-delivery>",
                          got["evidence"]["order"], text)
        for text in ("eta ki pathano jabe?",
                     "500 taka pathano jabe ki?"):
            got = classify_clause(text, REF)
            self.assertEqual((got["label"], got["status"]),
                             ("query", "resolved"), text)
            self.assertNotIn("<qty+passive-delivery>",
                             got["evidence"], text)
        got = classify_clause("im on it, report by friday", REF)
        self.assertEqual((got["label"], got["status"]),
                         ("commitment", "resolved"))
        # Hypothetical equation cancels dhore nao; assurance keeps it.
        got = classify_clause("dhore nao x = 5", REF)
        self.assertNotEqual(got["label"], "commitment")
        self.assertIn("<dhore-nao-hypothetical>",
                      got["evidence"]["commitment"])
        got = classify_clause("dhore nao kalke peye jaba", REF)
        self.assertEqual((got["label"], got["status"]),
                         ("commitment", "resolved"))

    def test_frame_and_idiom_cues(self):
        # Reminder frame + inform-obligation is a reminder; the
        # same frame + do-obligation is a task being noted.
        for text, label in (
                ("mathay rekho agamikal janate hobe", "reminder"),
                ("মাথায় রেখো আগামীকাল জানাতে হবে", "reminder"),
                ("give me a heads up tonight about the list",
                 "reminder"),
                ("file ta mathay rekho agamikal korte hobe", "task"),
                ("baki kajer moddhe file check kora", "task"),
                ("one more thing on the plate: call the bank",
                 "task"),
                ("consider the report done by friday",
                 "commitment"),
                ("by friday you will have it", "commitment"),
                ("tell me if the office is open tomorrow", "query"),
                ("office khola thakbe kina janao", "query"),
                ("১ ডজন ডিম বাসায় পাঠানো যাবে কি?", "order")):
            got = classify_clause(text, REF)
            self.assertEqual((got["label"], got["status"]),
                             (label, "resolved"), text)
        # Bare "consider" without "done" is not an assurance.
        got = classify_clause("consider the report carefully", REF)
        self.assertNotEqual(got["label"], "commitment")

    def test_precision_watch_items(self):
        # Gemini 2026-12-16 flags: bare "heads up" FYI notices,
        # passive consider-done, kina-as-buying, literal plate
        # must not resolve; request/assurance forms still do.
        for text in ("just a quick heads up, the meeting moved",
                     "heads up: the server is down",
                     "boi kina baki ache",
                     "বই কিনা বাকি আছে"):
            got = classify_clause(text, REF)
            self.assertNotEqual(got["status"], "resolved", text)
        # Zero-tier fallback (Gemini 2026-12-18 19:01) now resolves
        # zero-evidence imperatives: "put the rice on the plate" is
        # a plain task imperative (p=.86/pin=.93), +27 ok / 0 FA on
        # R1-R8 OOF. Flagged to Gemini in tracker for revert call.
        self.assertEqual(classify_clause(
            "put the rice on the plate", REF)["label"], "task")
        for text in ("we should consider what can be done",
                     "consider what has been done so far"):
            got = classify_clause(text, REF)
            self.assertNotEqual(got["label"], "commitment", text)
        for text, label in (
                ("give me a heads up before you leave", "reminder"),
                ("consider the report done by friday",
                 "commitment"),
                ("office khola thakbe kina janao", "query"),
                ("a lot on my plate this week", "task")):
            got = classify_clause(text, REF)
            self.assertEqual((got["label"], got["status"]),
                             (label, "resolved"), text)

    def test_bring_send_source_bangla_script_mirror(self):
        # আনো/পাঠাও + থেকে mirrors ano/pathao + theke; without a
        # source the narrow +1 must not fire.
        for text in ("বাজার থেকে মাছ আনো", "বাজার থেকে মাছ পাঠাও",
                     "bazar theke mach ano", "bazar theke mach pathao"):
            got = classify_clause(text, REF)
            self.assertEqual((got["label"], got["status"]),
                             ("order", "resolved"), text)
            self.assertIn("<bring+source>", got["evidence"], text)
        got = classify_clause("mach ano", REF)
        self.assertNotIn("<bring+source>", got["evidence"])

    def test_explicit_ood_mass_abstains(self):
        from agentic_heads.heads import _decide
        proba = {"reminder": 0.05, "task": 0.05, "commitment": 0.05,
                 "order": 0.20, "query": 0.05, "ood": 0.60}
        label, status, _src, _conf, cands, reason = \
            _decide({"order": 2}, proba)
        self.assertEqual((label, status, reason),
                         (None, "abstain", "ood_mass"))
        # p_ood sits outside the five labels: never a candidate.
        self.assertNotIn("ood", cands)
        # Boundary: 0.55 abstains, just below does not (unrenorm).
        self.assertEqual(_decide({"order": 2},
                                 dict(proba, ood=0.55))[1], "abstain")
        self.assertNotEqual(_decide({"order": 2},
                                    dict(proba, ood=0.54))[5], "ood_mass")
        # Strong rules still win over OOD mass.
        label, status = _decide({"order": 5}, proba)[:2]
        self.assertEqual((label, status), ("order", "resolved"))

    def test_abstain_on_no_evidence(self):
        for text in ("chal", "", "hmm"):
            got = classify_clause(text, REF)
            self.assertEqual(got["status"], "abstain", text)
            self.assertIsNone(got["label"])

    def test_negation_and_conditional_flagged_not_hidden(self):
        got = classify_clause("ami taka dibo na", REF)
        self.assertEqual(got["label"], "commitment")
        self.assertEqual(got["polarity"], "negative")
        self.assertIn("negated_action", got["needs_confirmation"])
        got = classify_clause("jodi taka pai diye dibo", REF)
        self.assertTrue(got["conditional"])
        self.assertIn("conditional_action", got["needs_confirmation"])

    def test_slots_deterministic(self):
        got = classify_clause("ami Arif ke 500 taka dibo agamikal", REF)
        self.assertEqual(got["slots"]["amount"], 500.0)
        self.assertEqual(got["direction"]["recipient"], "arif")
        self.assertEqual(got["slots"]["temporal"][0]["iso"], "2026-12-15")
        got = classify_clause("3 kg dal lagbe", REF)
        self.assertEqual(got["slots"]["quantity"],
                         {"value": 3.0, "unit": "kg"})

    def test_no_reference_date_no_invented_iso(self):
        got = classify_clause("agamikal mone koriye dio", None)
        entry = got["slots"]["temporal"][0]
        self.assertIsNone(entry["iso"])
        self.assertEqual(entry["status"], "unresolved")

    def test_ood_hard_guards_ask_not_resolve(self):
        # Uncertain/reported/third-person/past/greeting: nobody
        # committed, so ask (OOD-hard eval 2026-12-16 18:00).
        for text, reason in (
                ("hoyto ami kal jabo", "uncertain_action"),
                ("maybe i will send it tomorrow", "uncertain_action"),
                ("se amake mone koriye dite bollo", "reported_action"),
                ("rahim kalke taka dibe", "third_person_action"),
                ("kalke ami bajar gesilam", "past_action"),
                ("hello kemon acho", "smalltalk")):
            got = classify_clause(text, REF)
            self.assertEqual(got["status"], "ambiguous", text)
            self.assertEqual(got["reason"], reason, text)
        # Conditional suffix + cancel keep label with flags.
        got = classify_clause("taka thakle ami kinbo", REF)
        self.assertTrue(got["conditional"])
        self.assertIn("conditional_action", got["needs_confirmation"])
        # 2026-12-20 learned-disagree veto asks (Head A task >=
        # reminder thr 0.60); cancel flag still carried.
        got = classify_clause("reminder ta cancel kore dao", REF)
        self.assertEqual((got["label"], got["status"], got["reason"]),
                         (None, "ambiguous", "learned_disagree"))
        self.assertIn("cancel_action", got["needs_confirmation"])
        got = classify_clause("অর্ডারটা বাতিল করো", REF)
        self.assertEqual(got["label"], "order")
        self.assertIn("cancel_action", got["needs_confirmation"])
        # Passive-delivery query/order are not third-person actions.
        self.assertEqual(classify_clause(
            "eta ki pathano jabe?", REF)["label"], "query")

    def test_conditional_negated_main_clause_resolves_flagged(self):
        # Bare self-future under conditional/negation and
        # conditional imperative requests resolve with confirmation
        # flags (OOD-hard 112->120/120, 2026-12-16 19:00); dialect
        # -mu / impersonal jaibo and questions do not.
        for text, label, flag in (
                ("টাকা থাকলে কিনব", "commitment", "conditional_action"),
                ("meeting e jabo na", "commitment", "negated_action"),
                ("i won't send it", "commitment", "negated_action"),
                ("jodi paro tahole pathiye dio", "order",
                 "conditional_action"),
                ("if you can call the doctor", "task",
                 "conditional_action")):
            got = classify_clause(text, REF)
            self.assertEqual((got["label"], got["status"]),
                             (label, "resolved"), text)
            self.assertIn(flag, got["needs_confirmation"], text)
        # 2026-12-20 learned-disagree veto asks (Head A task >=
        # order thr 0.55); conditional flag still carried.
        got = classify_clause("if you can send the file", REF)
        self.assertEqual((got["label"], got["status"], got["reason"]),
                         (None, "ambiguous", "learned_disagree"))
        self.assertIn("conditional_action", got["needs_confirmation"])
        self.assertEqual(classify_clause(
            "jodi brishti hoy ki korbo?", REF)["label"], "query")
        self.assertEqual(classify_clause(
            "somoy hole mone koriye dio", REF)["label"], "reminder")
        self.assertNotEqual(classify_clause(
            "গ্যাসের চুলাটা পরিষ্কার না করলে রান্না বসানো যাইবো না",
            REF)["label"], "commitment")

    def test_reminder_without_time_asks(self):
        got = classify_clause("osudh khete mone koriye dio", REF)
        self.assertIn("reminder_time_missing", got["needs_confirmation"])


class DirectionTest(unittest.TestCase):
    def test_flow_both_ways(self):
        got = classify_clause("ami Rahim ke taka pathabo", REF)
        self.assertEqual((got["direction"]["actor"],
                          got["direction"]["flow"]),
                         ("self", "self_to_other"))
        got = classify_clause("2kg chal pathao", REF)
        self.assertEqual((got["direction"]["actor"],
                          got["direction"]["flow"]),
                         ("other", "other_to_self"))

    def test_possessive_is_not_actor(self):
        got = classify_clause("ami tomar taka ferot dibo", REF)
        self.assertEqual(got["direction"]["actor"], "self")


class CompoundTest(unittest.TestCase):
    def test_split_and_labels(self):
        got = analyze_agentic(
            "ami kalke Arif ke 500 taka dibo ar 2kg chal pathao", REF)
        self.assertEqual(got["labels"], ["commitment", "order"])
        self.assertEqual(got["clauses"][1]["relation"], "addition")
        self.assertEqual(got["status"], "resolved")

    def test_noun_coordination_not_split(self):
        self.assertEqual(len(split_clauses("chal ar dal kinbo")), 1)
        self.assertEqual(len(split_clauses("ma ar baba asbe")), 1)

    def test_contrast_and_alternative_relations(self):
        parts = split_clauses("ami asbo kintu deri hobe")
        self.assertEqual(parts[1]["relation"], "contrast")
        parts = split_clauses("tumi asbe othoba ami jabo")
        self.assertEqual(parts[1]["relation"], "alternative")

    def test_sentence_and_comma_boundaries(self):
        got = analyze_agentic("ekta pizza order dao, dam koto?", REF)
        self.assertEqual(got["labels"], ["order", "query"])

    def test_inheritance_needs_positive_evidence(self):
        got = analyze_agentic(
            "taka pathiye dibo ebong phone kore janabo", REF)
        self.assertEqual(got["labels"], ["commitment", "commitment"])
        # Adam dual16k fallback (2026-12-18) resolves clause 2
        # directly; inheritance remains the fallback path.
        self.assertIn(got["clauses"][1]["source"],
                      ("hybrid+inherited", "learned-fallback"))

    def test_spans_index_original(self):
        text = "ami dibo ar tumi mone koriye dio"
        for part in split_clauses(text):
            self.assertEqual(text[part["span"][0]:part["span"][1]],
                             part["text"])


class PseudoBlindGeneralisationTest(unittest.TestCase):
    """Forms found by 2026-12-16 pseudo-blind eval (agent-authored,
    frozen before eval; docs/PSEUDO-BLIND-EVAL.md). General
    morphology, not the frozen sentences themselves."""

    def label(self, text):
        return analyze_agentic(text, REF)["labels"]

    def test_dialect_reminder_stems(self):
        self.assertEqual(self.label("bikale mone koraiya dio"), ["reminder"])
        self.assertEqual(self.label("সন্ধ্যায় মনে করাইও"), ["reminder"])
        self.assertEqual(self.label("ping me before the deadline"),
                         ["reminder"])

    def test_dialect_self_future_commitment(self):
        self.assertEqual(self.label("ami sondhay jamu"), ["commitment"])
        self.assertEqual(self.label("টাকাটা কাল দিমু"), ["commitment"])
        self.assertEqual(self.label("আমি কাল যাবো"), ["commitment"])

    def test_creation_imperative_is_task_not_order(self):
        self.assertEqual(self.label("panchta slide banaiya dao"), ["task"])
        self.assertEqual(self.label("summarize the report please"), ["task"])

    def test_word_numeral_quantity_order(self):
        got = analyze_agentic("dui kg chal pathaiya den", REF)
        self.assertEqual(got["labels"], ["order"])
        self.assertEqual(got["clauses"][0]["slots"]["quantity"],
                         {"value": 2.0, "unit": "kg"})

    def test_qty_word_numeral_not_inside_word(self):
        # TB-13: "tin"+"g" inside "meeting" must not parse as qty 3g.
        got = analyze_agentic("what time is the meeting tomorrow", REF)
        self.assertEqual(got["labels"], ["query"])
        self.assertIsNone(got["clauses"][0]["slots"]["quantity"])

    def test_vague_referent_asks(self):
        # Gemini OOD critique 2026-12-16: no concrete object -> ask.
        for text in ("ওই জিনিসটা লাগবে", "oi jinishta lagbe",
                     "eta lagbe", "ওটা পাঠাও", "send it please"):
            got = analyze_agentic(text, REF)
            self.assertEqual(got["status"], "ambiguous", text)
            self.assertEqual(got["clauses"][0]["reason"],
                             "vague_referent", text)
        # "oi jinishta 2 ta lagbe" asks since 2026-12-19 retrain
        # (pin 0.0997 < 0.10 weak-cue veto; vague referent, qty
        # does not disambiguate -- ask beats false accept).
        for text in ("chal lagbe", "report ta pathao",
                     "eta ki pathano jabe?"):
            self.assertEqual(analyze_agentic(text, REF)["status"],
                             "resolved", text)

    def test_completed_and_not_yet_actions_ask(self):
        # Already-done / explicitly-not-done statements must not
        # resolve as future commitment/order (2026-12-16 20:00).
        for text, reason in (
                ("ami taka diye diyechi", "completed_action"),
                ("ami taka diye dilam", "completed_action"),
                ("order ta diye diyechi", "completed_action"),
                ("done, sent it", "completed_action"),
                ("pathano hoyni", "not_yet_done"),
                ("পাঠানো হয়নি", "not_yet_done")):
            got = analyze_agentic(text, REF)
            self.assertEqual(got["status"], "ambiguous", text)
            self.assertEqual(got["clauses"][0]["reason"], reason, text)
        for text, label in (
                ("tumi ki pathiye diyecho?", "query"),
                ("ami kal taka diye dibo", "commitment"),
                ("consider it done", "commitment"),
                ("not done yet, i will send tomorrow", "commitment"),
                ("pathiye dao", "order")):
            got = analyze_agentic(text, REF)
            self.assertEqual(got["status"], "resolved", text)
            self.assertIn(label, got["labels"], text)
        # Thousands-grouped / decimal-comma amounts must not crash.
        got = analyze_agentic("ami 12,500 taka dibo", REF)
        self.assertEqual(got["clauses"][0]["slots"]["amount"], 12500.0)

    def test_cancelled_reminder_asks(self):
        got = analyze_agentic("remind korio na, plan cancel", REF)
        self.assertNotEqual(got["status"], "resolved")

    def test_negated_reminder_forms_ask(self):
        # A negated reminder request cancels a reminder; resolving
        # it would create the cancelled one. Negated content,
        # "don't let me forget" and date corrections stay positive.
        for text in ("never remind me about this", "don't remind me",
                     "do not remind me", "stop reminding me",
                     "amake mone korio na", "mone koriye dio na",
                     "মনে করিয়ে দিও না", "কখনো মনে করিও না",
                     "মনে করিয়ে দিয়েন না", "mone koriye diyen na",
                     "mone koriye diben na please"):
            got = analyze_agentic(text, REF)
            self.assertNotEqual(got["status"], "resolved", text)
        for text in ("remind me not to call him",
                     "don't let me forget the meeting",
                     "kalke mone koriye dio", "mone koriye diyen kalke",
                     "Remind me tomorrow na, porshu dupure report ta "
                     "pathate mone koriye dio"):
            got = analyze_agentic(text, REF)
            self.assertEqual(got["status"], "resolved", text)
            self.assertIn("reminder", got["labels"], text)

    def test_task_order_boundary(self):
        # Errand fetch / tradesperson call / utility booking /
        # infinitive-dao / polite imperative are tasks; measured-
        # goods fetch, hospitality booking, transport hire and
        # self-placed orders stay order. কত must not fire inside
        # ডাকতে (Bangla vowel-sign boundary).
        for text in ("library theke boi gula niye asis",
                     "dry clean theke shirt gula tule ano",
                     "প্লাম্বার ডাকতে হবে",
                     "kapor gula shukate dao",
                     "ছাদে কাপড় শুকাতে দাও",
                     "please print the nid copy"):
            got = analyze_agentic(text, REF)
            self.assertEqual(got["labels"], ["task"], text)
        # 2026-12-20 learned-disagree veto asks (Head A order >=
        # task thr 0.60); never resolves order.
        for text in ("plumber dako, kol leak korche",
                     "gas cylinder book koro"):
            got = analyze_agentic(text, REF)
            self.assertEqual(got["status"], "ambiguous", text)
            self.assertEqual(got["clauses"][0]["reason"],
                             "learned_disagree", text)
        for text in ("bazar theke dui kg chal niye asho",
                     "table book koro duijoner jonno",
                     "rickshaw dako",
                     "discount thakle shoes ta order korbo",
                     "please send two shirts to my address"):
            got = analyze_agentic(text, REF)
            self.assertEqual(got["labels"], ["order"], text)

    def test_standard_future_commitment(self):
        # Standard literary দেব/দেবো/debo (+নেব/nebo) beside dialect
        # দিব/dibo; কথা দিচ্ছি promise; don't-worry assurance.
        # Third-person দেবে/debe and questions must not commit.
        for text in ("কাজটা করে দেবো", "kore debo", "diye debo",
                     "পাঠিয়ে দেবো আজকেই", "বইটা নিয়ে নেবো",
                     "আমি কথা দিচ্ছি", "kotha dicchi",
                     "ami kalke taka debo, tension nio na"):
            got = analyze_agentic(text, REF)
            self.assertEqual(got["status"], "resolved", text)
            self.assertIn("commitment", got["labels"], text)
        for text in ("সে কালকে টাকা দেবে", "se kalke taka debe"):
            got = analyze_agentic(text, REF)
            self.assertNotEqual(got["status"], "resolved", text)
        # 2026-12-20 learned-disagree veto asks (Head A
        # commitment >= query thr 0.50); never commits.
        got = analyze_agentic("ami ki debo?", REF)
        self.assertEqual(got["status"], "ambiguous")
        self.assertEqual(got["clauses"][0]["reason"],
                         "learned_disagree")

    def test_vague_opinion_query_asks(self):
        # Opinion/vague questions name no answerable fact; a
        # concrete interrogative in the clause stays query.
        for text in ("kalke brishti hobe mone hoy?",
                     "oi jinish ta ki hoise, ami to bujlam na kichu",
                     "tumi ki bolte chaisila?",
                     "eta ki ekhon korbo naki pore",
                     "সে বলছিল ওইটা হয়ে যাবে, কিন্তু কবে সেটা বলল না"):
            got = analyze_agentic(text, REF)
            self.assertNotEqual(got["status"], "resolved", text)
        for text in ("chal er dam koto mone hoy?",
                     "kalke koytay meeting hobe?"):
            got = analyze_agentic(text, REF)
            self.assertEqual(got["labels"], ["query"], text)

    def test_correction_fragment_does_not_block(self):
        # "na na, lal ta na, nil jama tai order koro": the na-final
        # fragments state what not to pick, no action of their own.
        for text, label in (
                ("na na, lal ta na, nil jama tai order koro medium size",
                 "order"),
                ("na, kalke na, porshu sokale report ta pathiye dibo",
                 "commitment"),
                ("na, ajke na, kalke sokale mone koriye dio",
                 "reminder")):
            got = analyze_agentic(text, REF)
            self.assertEqual(got["status"], "resolved", text)
            self.assertIn(label, got["labels"], text)
        # No resolved main clause, or a negated main clause
        # (cancellation), still asks.
        for text in ("lal ta na, nil tao na", "na na, thak, lagbe na",
                     "shudhu na bollei hobe na, kaj ta korte hobe"):
            got = analyze_agentic(text, REF)
            self.assertNotEqual(got["status"], "resolved", text)

    def test_context_clause_does_not_block(self):
        # Background/spec/cause clauses carry no act of their own.
        for text, label in (
                ("আগামী সোমবার ডাক্তারের অ্যাপয়েন্টমেন্ট আছে, "
                 "আগের রাতে মনে করিয়ে দিও", "reminder"),
                ("আজ রাতের জন্য দুইজনের বিরিয়ানি অর্ডার কর, "
                 "ঝাল কম দিতে বলিস", "order"),
                ("exam er routine ta koi paoa jabe, kew jano?",
                 "query"),
                ("বাজার থেকে ধনেপাতা আর কাঁচা মরিচ আনতে হবে, "
                 "ফ্রিজে নাই", "task")):
            got = analyze_agentic(text, REF)
            self.assertEqual(got["status"], "resolved", text)
            self.assertIn(label, got["labels"], text)
        # Conditional context resolves but flags confirmation.
        got = analyze_agentic(
            "jodi brishti na hoy, shondha 6tay chade kapor tulte "
            "mone koriye dio", REF)
        self.assertEqual(got["status"], "resolved")
        self.assertIn("conditional_action",
                      got["needs_confirmation"])
        # Vague imperative + confirmation question, negated
        # imperative and bare-negated present statement still ask.
        for text in ("oita pathai dio, bujhso to konta?",
                     "ekhon ar phone dio na, meeting e achi, "
                     "pore kotha hobe",
                     "moter pump ta check koirum bikel e, "
                     "pani uthtese na thikmoto"):
            got = analyze_agentic(text, REF)
            self.assertNotEqual(got["status"], "resolved", text)


    def test_dialect_weak_cues(self):
        # Impersonal lagbo obligation, knock reminder, kore-dao
        # edit, when-obligation question, dialect -mu commitment.
        for text, label in (
                ("fan ta thik koran lagbo, gorom lagtese", "task"),
                ("15 tarikhe bill, ager din ekta knock dio to",
                 "reminder"),
                ("chobita crop kore dao", "task"),
                ("kobe amar loan er next kisti dite hobe?",
                 "query"),
                ("kalke dokan ta khulmu sokale", "commitment"),
                ("2 kg chal lagbo", "order"),
                ("recharge kore dao 100 taka", "order")):
            got = analyze_agentic(text, REF)
            self.assertEqual(got["status"], "resolved", text)
            self.assertIn(label, got["labels"], text)
        for text in ("knock dio na, ami nijei mone rakhbo",
                     "eta kore dao na please"):
            got = analyze_agentic(text, REF)
            self.assertNotEqual(got["status"], "resolved", text)

    def test_regional_dialect_forms(self):
        # Sylheti mono khorai / Chattogram mon ot rakhai reminder,
        # Noakhali/Barishal -te oibo/oibe obligation, Chattogram
        # hota dilam + -yum promise, kinna anis / amare deo order.
        for text, label in (
                ("kalke sokale amare mono korai dio, "
                 "office jaite oibo", "reminder"),
                ("raite amare mon ot rakhai dio, "
                 "oshudh khaite oibo", "reminder"),
                ("kal hokale hat o jaite oibo, kam ache onek",
                 "task"),
                ("mui kalke sokale bazar e jamu, "
                 "chaul kinte oibe", "task"),
                ("ai kailya tor e hota dilam, taka diyum",
                 "commitment"),
                ("mor laigya hat theke ekta gamcha kinna anis",
                 "order"),
                ("amare ek cup cha banaiya deo, chini kom dio",
                 "order")):
            got = analyze_agentic(text, REF)
            self.assertEqual(got["status"], "resolved", text)
            self.assertIn(label, got["labels"], text)
        for text in ("mono khorai dio na",
                     "hota dilam na to, vul bujhso"):
            got = analyze_agentic(text, REF)
            self.assertNotEqual(got["status"], "resolved", text)

    def test_reminder_frame_and_kore_rakho_chain(self):
        # Reminder frame + obligation content stays reminder;
        # kore/likhe ... rakho imperative chain and ajker-kaj
        # task lists resolve task; qty goods stay order.
        for text, label in (
                ("5:30 tay mone koraio namaz er por ber hote hobe",
                 "reminder"),
                ("kalke sokale mone korio, office e jete hobe",
                 "reminder"),
                ("file ta ekhoni print kore amar table e rakho",
                 "task"),
                ("presentation slide gula final kore drive e "
                 "upload kore rakhis", "task"),
                ("hisab ta likhe rakho khata te", "task"),
                ("report likha, mail pathano, tin tai ajker kaj",
                 "task"),
                ("2kg chal kine rakho dokane", "order"),
                ("ami kalke report ta print kore rakbo",
                 "commitment")):
            got = analyze_agentic(text, REF)
            self.assertEqual(got["status"], "resolved", text)
            self.assertIn(label, got["labels"], text)
        got = analyze_agentic("mone korio na, meeting cancel", REF)
        self.assertNotEqual(got["status"], "resolved")

    def test_transport_hire_fallback_correction(self):
        # Transport hire is an order even with a destination
        # obligation; tradesperson call stays task; negated call
        # asks. A fallback clause does not block a conditional
        # imperative, and a correction beside a strong commitment
        # plus background resolves.
        for text, label in (
                ("tarari cng dako, hospital jete hobe", "order"),
                ("uber dako, airport jabo", "order"),
                ("রিকশা ডাকো, স্টেশনে যাবো", "order"),
                ("jodi somoy pao, report ta check kore dio, "
                 "na parle thak", "task"),
                ("somoy pele laptop ta update diye dio, "
                 "na hoile thak", "task"),
                ("na, ami 4tay na, 5tay asbo bole dilam, "
                 "rastay jam thakbe", "commitment")):
            got = analyze_agentic(text, REF)
            self.assertEqual(got["status"], "resolved", text)
            self.assertIn(label, got["labels"], text)
        # 2026-12-20 learned-disagree veto asks (Head A order >=
        # task thr 0.60); tradesperson call never resolves order.
        got = analyze_agentic("plumber dako, pipe leak kortese", REF)
        self.assertEqual(got["status"], "ambiguous")
        self.assertEqual(got["clauses"][0]["reason"],
                         "learned_disagree")
        for text in ("rickshaw dako na, hete jabo", "na parle thak"):
            got = analyze_agentic(text, REF)
            self.assertNotEqual(got["status"], "resolved", text)

    def test_maintenance_conditional_and_correction_background(self):
        # Maintenance conditional imperative is device work
        # (task), not goods delivered (order); delivery stays
        # order. Correction beside a promise main plus
        # background resolves; bare correction alone asks.
        for text, label in (
                ("jodi somoy pao, amar phone ta update diye dio, "
                 "na parle thak", "task"),
                ("সময় পেলে ল্যাপটপটা আপডেট দিয়ে দিও, "
                 "না পারলে থাক", "task"),
                ("jodi paro, file ta pathiye dio, na parle nai",
                 "order"),
                ("na, ami sokale na, bikele asbo bole dilam, "
                 "rastay jam thakbe", "commitment"),
                ("na, ami 5tay na, 6tay pouchabo bole dilam, "
                 "traffic thakbe", "commitment")):
            got = analyze_agentic(text, REF)
            self.assertEqual(got["status"], "resolved", text)
            self.assertIn(label, got["labels"], text)
        for text in ("na, ami 5tay na",
                     "na, ami bikele asbo na bole dilam, "
                     "rastay jam thakbe"):
            got = analyze_agentic(text, REF)
            self.assertNotEqual(got["status"], "resolved", text)

    def test_fresh3_notify_task_imperative_greeting(self):
        # Fresh pseudo-blind round 3 classes: notify-me reminder
        # dominates subordinate self-future/obligation; general
        # task imperative morphology; can-you request is task;
        # greetings/vague questions ask instead of query.
        for text, label in (
                ("bus late korle amare janais, ami rickshaw nibo",
                 "reminder"),
                ("fan ta khule porishkar kore dis", "task"),
                ("shirt ta dhuye istri kore rakho", "task"),
                ("Can you drop my sister at the coaching centre?",
                 "task"),
                ("recharge kore dao 100 taka", "order")):
            got = analyze_agentic(text, REF)
            self.assertEqual(got["status"], "resolved", text)
            self.assertIn(label, got["labels"], text)
        for text in ("kemon acho?", "oi jinish ta lagbe naki?",
                     "kalke oita kore dio to"):
            got = analyze_agentic(text, REF)
            self.assertNotEqual(got["status"], "resolved", text)

    def test_generalisation_polite_notify_order_context(self):
        # 17:00 generalisation classes (fresh variants, not the
        # burned fresh3 strings): polite other-future request,
        # notify dominance, dispatch/serve/ticket order, query
        # beside statement background, negated correction.
        for text, label in (
                ("tumi ki report ta sajiye dite parba?", "task"),
                ("bus pouchale amake janaiyen, office e jete hobe",
                 "reminder"),
                ("kalke ekjon electrician pathaben, fan nosto",
                 "order"),
                ("amader table e duita cha ar ekta singara din",
                 "order"),
                ("online e ekta bus ticket kete dao", "order"),
                ("amar parcel ta ki pouchaise? tracking e kichu "
                 "bujhtesi na", "query"),
                ("don't send the blue one, send the black shirt, "
                 "cash on delivery", "order"),
                ("Don't throw the old files away, keep them in "
                 "the shelf", "task")):
            got = analyze_agentic(text, REF)
            self.assertEqual(got["status"], "resolved", text)
            self.assertIn(label, got["labels"], text)
        for text in ("hi, ki khobor?", "oita pore janaiyo",
                     "plan ta batil, kichu korte hobe na"):
            got = analyze_agentic(text, REF)
            self.assertNotEqual(got["status"], "resolved", text)

    def test_explicit_order_imperative(self):
        # 18:00: order noun + do/keep imperative is an order, not a
        # generic task; asking about an order stays a query.
        got = analyze_agentic(
            "আগামীকালের জন্য ফুলের তোড়াটা অর্ডার করে রাখো", REF)
        self.assertEqual(got["status"], "resolved")
        self.assertIn("order", got["labels"])
        got = analyze_agentic("amar order ta ki pouchaise?", REF)
        self.assertIn("query", got["labels"])


class ModelTest(unittest.TestCase):
    def test_proba_distribution(self):
        proba = model.predict_proba("ami kalke taka dibo")
        self.assertEqual(set(proba), set(model.LABELS))
        self.assertAlmostEqual(sum(proba.values()), 1.0, places=2)

    def test_weights_int8_size(self):
        from agentic_heads import weights
        self.assertEqual(len(weights.LABELS) * weights.DIM, 5120)


class ProbeAndIsolationTest(unittest.TestCase):
    def test_synthetic_probe_regression_floor(self):
        # Construction probe only (see eval_probe docstring); the floor
        # guards regressions, it is not an accuracy claim.
        report = run_eval()
        for head in ("single", "compound", "direction"):
            self.assertGreaterEqual(report[head]["accuracy"], 0.90, head)

    def test_probe_templates_disjoint_from_runtime_and_train(self):
        source = ""
        for name in os.listdir(os.path.join(ROOT, "agentic_heads")):
            if name.endswith(".py") and name != "eval_probe.py":
                with open(os.path.join(ROOT, "agentic_heads", name),
                          encoding="utf-8") as fh:
                    source += fh.read().lower()
        texts = [t for t, _ in SINGLE_CASES] + \
            [t for t, _ in COMPOUND_CASES] + \
            [t for t, _, _ in DIRECTION_CASES]
        for text in texts:
            self.assertNotIn(text.lower(), source, text)

    def test_no_transaction_weights_touched(self):
        for name in os.listdir(os.path.join(ROOT, "agentic_heads")):
            if name.endswith(".py") and name != "eval_probe.py":
                with open(os.path.join(ROOT, "agentic_heads", name),
                          encoding="utf-8") as fh:
                    src = fh.read()
                for banned in ("npz", "model_int8", "labels.json",
                               "personal_model", "store_model"):
                    self.assertNotIn(banned, src, f"{name}:{banned}")


if __name__ == "__main__":
    unittest.main()
