"""Store construction frames (2026-12-17 18:00 loop).

Newly worded variants of the general classes in
store_direction/frames.py; no eval-set strings."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from store_direction.frames import store_frame_prediction  # noqa: E402


class StoreFramesTest(unittest.TestCase):
    def check(self, text, intent, cat, model=("sell", "grocery_goods")):
        frame = store_frame_prediction(text, *model)
        self.assertIsNotNone(frame, text)
        self.assertEqual(frame[:2], (intent, cat), text)

    def test_payment_vs_due(self):
        self.check("rahim ager baki 900 taka shodh korlo",
                   "payment_received", "payment_account",
                   ("due", "due_account"))
        self.check("karim 600 dilo, aro 400 baki roilo",
                   "payment_received", "payment_account",
                   ("due", "due_account"))
        self.check("selim er due 700 taka, kal dibe bolse",
                   "due", "due_account", ("purchase", "grocery_goods"))
        self.check("hasan er kache 1200 taka pawna ache",
                   "due", "due_account", ("purchase", "grocery_goods"))
        self.check("baki 500 taka ekhono shodh hoyni",
                   "due", "due_account",
                   ("payment_received", "payment_account"))
        self.check("counter e aj joma porlo 5200 taka",
                   "payment_received", "payment_account",
                   ("purchase", "grocery_goods"))

    def test_store_expense(self):
        self.check("mal anar pickup vara 900 taka",
                   "store_expense", "transport_cost",
                   ("purchase", "electronics"))
        self.check("dokane internet bill dilam 700 taka",
                   "store_expense", "utility_bill",
                   ("purchase", "clothing"))
        self.check("helper er soptaher mojuri 1800 taka",
                   "store_expense", "staff_salary",
                   ("purchase", "grocery_goods"))
        self.check("dokaner polythine bag kinlam 300 takay",
                   "store_expense", "other_store",
                   ("purchase", "medicine"))

    def test_direction_and_category(self):
        self.check("paracetamol tablet ekdom sesh, stock nai",
                   "stock_out", "medicine", ("stock_out", "grocery_goods"))
        self.check("wholesale theke 20 ta shirt kinlam 6000 takay",
                   "purchase", "clothing", ("sell", "grocery_goods"))
        self.check("customer ekta charger nilo 550 takay",
                   "sell", "electronics", ("sell", "grocery_goods"))
        self.check("bhanga haturi ta ferot nilam, bodle dibo",
                   "return", "hardware", ("return", "grocery_goods"))
        self.check("khatay note: chal bikri 500 taka",
                   "sell", "grocery_goods", ("sell", "stationery"))


if __name__ == "__main__":
    unittest.main()
