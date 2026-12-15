"""Store MLP candidate guards (2026-12-15 run, docs/STORE-MLP-HELDOUT.md).

The candidate FAILED its ship gates vs v7 (dev 72.75 / held-out 78.07 /
unseen 68.75 vs v7 re-evaluated 83.37 / 86.99 / 69.44); these tests pin
that recorded outcome, the candidate format/size, calibration sanity,
and that shipped/v7 weights are untouched. They do not assert the MLP
is shippable. Floors sit ~1-2pt below measured so a silent change to
the candidate file or preprocessing is caught.
"""
import hashlib, json, os, unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAND = os.path.join(ROOT, "experiments", "outputs",
                    "store_mlp_candidate_int8.npz")
RESULTS = os.path.join(ROOT, "store_direction", "results_mlp.json")
CALIB = os.path.join(ROOT, "store_direction",
                     "results_mlp_calibration.json")
V7_SHA256 = "f7f1703d614df9a70431e6cb4f263aa8058324942dbdffb8eabe202c4982aa89"


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


@unittest.skipUnless(os.path.exists(CAND), "MLP candidate not built")
class StoreMlpCandidateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = np.load(CAND)
        with open(RESULTS) as f:
            cls.results = json.load(f)
        with open(CALIB) as f:
            cls.calib = json.load(f)

    def test_format_and_size(self):
        d = self.d
        self.assertEqual(int(d["dim"]), 8192)
        self.assertEqual(int(d["hidden"]), 64)
        self.assertEqual(d["emb_Q"].shape, (8192, 64))
        self.assertEqual(d["emb_Q"].dtype, np.int8)
        self.assertEqual(d["W1_Q"].shape, (64, 64))
        self.assertEqual(d["intent_Q"].shape, (7, 64))
        self.assertEqual(d["cat_Q"].shape, (15, 64))
        self.assertEqual([str(x) for x in d["intents"]],
                         ["sell", "purchase", "stock_out", "due",
                          "payment_received", "store_expense", "return"])
        self.assertEqual(len(d["categories"]), 15)
        raw = sum(d[k].size for k in
                  ("emb_Q", "W1_Q", "intent_Q", "cat_Q"))
        self.assertEqual(raw, 529792)
        self.assertEqual(os.path.getsize(CAND), 548230)
        self.assertLess(os.path.getsize(CAND), 600_000)

    def test_recorded_gates_failed_not_shipped(self):
        gates = self.results["gates_vs_v7"]
        self.assertFalse(gates["ship_candidate"])
        self.assertFalse(gates["heldout_beats_v7"])
        self.assertFalse(gates["unseen_beats_v7"])
        self.assertGreater(gates["dev_regression_pt"], 10.0)
        best = self.results["mlp_int8_by_alpha"]["1.5"]
        v7 = self.results["baselines_reevaluated"]["v7"]
        # measured floors (dev .7275 held .7807 unseen .6875 ret 1.0)
        self.assertGreaterEqual(best["dev"]["combined_acc"], 0.71)
        self.assertGreaterEqual(best["heldout"]["combined_acc"], 0.76)
        self.assertGreaterEqual(best["unseen"]["combined_acc"], 0.66)
        self.assertEqual(best["retention"]["combined_acc"], 1.0)
        for s in ("dev", "heldout", "unseen"):
            self.assertLess(best[s]["combined_acc"],
                            v7[s]["combined_acc"])

    def test_calibration_recorded_and_overconfident(self):
        mlp = self.calib["models"]["mlp_candidate"]
        v7 = self.calib["models"]["v7_linear"]
        # dev-fitted temperature hit the grid edge: severe overconfidence
        self.assertEqual(mlp["dev_fitted_temperature"], 2.2)
        for s in ("dev", "heldout", "unseen"):
            self.assertGreater(
                mlp["sets"][s]["legacy_T0.35"]["ece10"],
                v7["sets"][s]["legacy_T0.35"]["ece10"])
            self.assertGreater(
                mlp["sets"][s]["legacy_T0.35"]["mean_conf_wrong"], 0.85)
        amb = mlp["ambiguous_forced_choice"]
        self.assertGreater(amb["mean_conf_T0.35"], 0.9)
        self.assertGreater(amb["frac_conf_ge_0.9"], 0.8)

    def test_shipped_weights_untouched(self):
        self.assertEqual(
            sha(os.path.join(ROOT, "store_model_v7_int8.npz")), V7_SHA256)
        self.assertEqual(self.calib["candidate_sha256"], sha(CAND))

    def test_forward_smoke(self):
        from experiments.eval_store_mlp_calibration import mlp_logp
        rows = [{"text": "[MODE=STORE] Rahim ke chal dilam, "
                         "500 taka baki roilo"},
                {"text": "[MODE=STORE] sold rice 25kg bag 500 taka"},
                {"text": ""}]
        li, lc = mlp_logp(self.d, rows)
        self.assertEqual(li.shape, (3, 7))
        self.assertEqual(lc.shape, (3, 15))
        self.assertTrue(np.all(np.isfinite(li)))
        self.assertTrue(np.allclose(np.exp(li).sum(1), 1.0, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
