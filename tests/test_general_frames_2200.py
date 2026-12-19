"""General construction frames (2026-12-17 22:00 loop).

Fresh variant phrasings invented for this test -- no eval-set
strings. Classes: notify-me reminder dominance, buy/hire/book
order dispatch, can-you/info-send/device task, OOD guards,
own-account transfer and income frames, store due/payment/
expense/category frames. Tradesperson boundary: call = task,
dispatch = order, print = task.
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lexicon"))

from agentic_heads import analyze_agentic
from matcher import hybrid_prediction
from store_direction.frames import store_frame_prediction


class AgenticGeneralFramesTest(unittest.TestCase):
    def label(self, text):
        got = analyze_agentic(text)
        self.assertEqual(got["status"], "resolved", (text, got))
        return got["labels"]

    def test_notify_me_reminder(self):
        self.assertIn("reminder", self.label(
            "Class shesh hole amake ekta message dis, ami niche thakbo."))
        self.assertIn("reminder", self.label(
            "মিটিংয়ের তারিখ বদলালে আমাকে জানিয়ে দেবেন।"))
        self.assertIn("reminder", self.label(
            "Sondhyay mone koraiyo, oshudh khete hobe."))
        self.assertIn("reminder", self.label(
            "Text me when the bus leaves the depot."))

    def test_order_dispatch(self):
        self.assertIn("order", self.label(
            "Bikale airport jawar jonno ekta car vara kore rakho."))
        self.assertIn("order", self.label(
            "আমার জন্য বাজার থেকে দুইটা কলম কিনে এনো।"))
        self.assertIn("order", self.label(
            "Hire a cleaner for Friday afternoon."))
        self.assertIn("order", self.label(
            "Could you book a table for four tonight?"))
        self.assertIn("order", self.label(
            "Can you get me a charger from the market?"))
        self.assertIn("order", self.label(
            "Mistri ke basay aste bolo, tap ta sarate hobe."))

    def test_task_frames(self):
        self.assertIn("task", self.label(
            "Could you feed the cat while I am out?"))
        self.assertIn("task", self.label(
            "Please send me the invoice copy tonight."))
        self.assertIn("task", self.label(
            "Ei chobita scan kore email kore dis."))
        self.assertIn("task", self.label(
            "Fan ta off kore dao, thanda lagche."))
        # 2026-12-20 learned-disagree veto asks (Head A
        # commitment >= task thr 0.60); never resolves wrong.
        got = analyze_agentic(
            "Apu ke phone kore bolo, ami deri kore firbo.")
        self.assertEqual(got["status"], "ambiguous")
        self.assertEqual(got["clauses"][0]["reason"],
                         "learned_disagree")
        # 2026-12-20 learned-disagree veto asks (Head A order
        # >= task thr 0.60), same as plumber-dako cases.
        got = analyze_agentic(
            "Plumber dako, rannaghorer pipe diye pani porche.")
        self.assertEqual(got["status"], "ambiguous")
        self.assertEqual(got["clauses"][0]["reason"],
                         "learned_disagree")
        self.assertIn("task", self.label(
            "Report ta print kore desk e rekhe dio."))

    def test_commitment_query(self):
        self.assertIn("commitment", self.label(
            "Ami nijei kalke kagojgula joma diye ashbo."))
        self.assertIn("query", self.label(
            "Ei rasta diye station jete kotokhon lagbe?"))

    def test_ood_guards_ask(self):
        for text in ("batil kore dao",
                     "lal naki shobuj, jekono ekta holei hobe",
                     "hi, onekdin por dekha",
                     "thakuk, ar lagbe na egula",
                     "manush keno emon kore, ke jane"):
            got = analyze_agentic(text)
            self.assertNotEqual(got["status"], "resolved", (text, got))


class PersonalFramesTest(unittest.TestCase):
    def frame(self, text):
        return hybrid_prediction(None, text, "query",
                                 "balance_query", 0.5)[:2]

    def test_frames(self):
        self.assertEqual(self.frame("ব্যাংক থেকে নগদে ক্যাশ ইন করলাম ৪০০০"),
                         ("transfer", "transfer"))
        self.assertEqual(self.frame("cash deposit korlam nijer bkash e 8k"),
                         ("transfer", "transfer"))
        self.assertEqual(self.frame("salary esheche 32000 taka"),
                         ("income", "salary"))
        self.assertEqual(self.frame("extra charge er refund ashlo 250 tk"),
                         ("income", "refund"))
        self.assertEqual(self.frame("course fee ferot dilo 2500 taka"),
                         ("income", "refund"))
        self.assertEqual(self.frame("ma upohar hisebe 3000 taka diyechen"),
                         ("income", "gift"))
        self.assertEqual(self.frame(
            "supershop theke chal dal dim kinlam, bill 900"),
            ("expense", "groceries"))
        self.assertEqual(self.frame(
            "cinema ticket e 600 taka gelo bondhuder sathe"),
            ("expense", "entertainment"))
        self.assertEqual(self.frame(
            "What did I spend on transport yesterday?"),
            ("query", "spending_query"))


class StoreFramesTest(unittest.TestCase):
    def frame(self, text):
        got = store_frame_prediction(text, "sell", "general_goods")
        self.assertIsNotNone(got, text)
        return got[:2]

    def test_frames(self):
        self.assertEqual(self.frame(
            "Rahim er kache 800 taka baki roilo, ajkeo dilo na"),
            ("due", "due_account"))
        self.assertEqual(self.frame(
            "kreta nagad e 2100 taka pathalen dam babod"),
            ("payment_received", "payment_account"))
        self.assertEqual(self.frame(
            "van fare dilam 900 taka mal anar jonno"),
            ("store_expense", "transport_cost"))
        self.assertEqual(self.frame(
            "dokane vara advance hisebe 25000 dilam"),
            ("store_expense", "shop_rent"))
        self.assertEqual(self.frame("headphone bikri korlam 1200 takay"),
                         ("sell", "electronics"))
        self.assertEqual(self.frame("insulin sesh, stock nai dokane"),
                         ("stock_out", "medicine"))
        self.assertEqual(self.frame("umbrellas are sold out today"),
                         ("stock_out", "general_goods"))
        self.assertEqual(self.frame(
            "purchased antibiotics from distributor 9000 taka"),
            ("purchase", "medicine"))


if __name__ == "__main__":
    unittest.main()


class Round6PrepFramesTest(unittest.TestCase):
    """2026-12-18 (d)+(b)+(a): fresh invented variants only."""

    def label(self, text):
        a = analyze_agentic(text)
        return a["status"], a["labels"]

    def test_en_procurement_is_order(self):
        self.assertEqual(self.label("Buy notebooks from the stationery shop."),
                         ("resolved", ["order"]))
        self.assertEqual(self.label("Get a plumber to fix the tap."),
                         ("resolved", ["order"]))

    def test_household_task(self):
        self.assertEqual(
            self.label("Please sort the desk papers by month."),
            ("resolved", ["task"]))
        self.assertEqual(
            self.label("dorja janala muche porishkar koro"),
            ("resolved", ["task"]))

    def test_service_order(self):
        self.assertEqual(
            self.label("dorjir kache shirt selai korte dao"),
            ("resolved", ["order"]))

    def test_ood_rhetorical_hearsay_ask(self):
        for text in ("keno emon hoy bujhi na",
                     "shunlam tara naki onno shohore jabe",
                     "who knows what will happen"):
            self.assertNotEqual(self.label(text)[0], "resolved", text)
