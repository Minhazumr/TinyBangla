"""TMDL v2: lossless round-trip of shipped + synthetic v1 files.

The transaction gate is "no accuracy change": v2 must decode to the exact v1
bytes (sha256 vs CHECKSUMS.sha256), which makes every downstream score
identical by construction. Score parity on deterministic sparse vectors
is asserted explicitly as well. Kotlin-side decode parity (weights,
scores, predictions, corruption rejection) is in
kotlin/src/test/kotlin/tinymodel/TmdlV2ContractTest.kt, fed by fixtures
this encoder generates in kotlin/run_tests.sh.
"""
import hashlib
import os
import random
import struct
import sys
import unittest
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import tmdl_v2  # noqa: E402
from tmdl_v2 import TmdlError, decode_v2, encode_v1, inspect_v2  # noqa: E402

HEADER = struct.Struct("<4sHBBIHHffI")
SHIPPED = ["kotlin/assets/model/personal_v5.bin",
           "kotlin/assets/model/store_v3.bin"]
WEIGHTS_PRESENT = all(os.path.exists(os.path.join(ROOT, r)) for r in SHIPPED)
SKIP_REASON = "release weights absent; run ./fetch_weights.sh"


def make_v1(dim=13, ni=2, nc=3, weights=None, reserved=0, mode=0,
            alpha=0.8, temp=0.35, flags=1):
    rows = ni + nc
    if weights is None:
        weights = bytes(rows * dim)
    assert len(weights) == rows * dim
    compat = bytes(ni * ((nc + 7) // 8))
    meta = b"".join(struct.pack("<f", 0.01 * (i + 1))
                    for i in range(2 * ni + 2 * nc))
    body = HEADER.pack(b"TMDL", 1, mode, reserved, dim, ni, nc,
                       alpha, temp, flags) + compat + meta + weights
    return body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)


def fix_crc(blob):
    return blob[:-4] + struct.pack("<I", zlib.crc32(blob[:-4]) & 0xFFFFFFFF)


@unittest.skipUnless(WEIGHTS_PRESENT, SKIP_REASON)
class TestShippedRoundTrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = []
        for rel in SHIPPED:
            with open(os.path.join(ROOT, rel), "rb") as f:
                blob = f.read()
            cls.cases.append((rel, blob, encode_v1(blob)))

    def test_byte_identical_and_checksum(self):
        sums = {}
        with open(os.path.join(ROOT, "CHECKSUMS.sha256")) as fh:
            lines = fh.readlines()
        for line in lines:
            digest, path = line.split()
            sums[path] = digest
        for rel, blob, v2 in self.cases:
            back = decode_v2(v2)
            self.assertEqual(back, blob, rel)
            self.assertEqual(hashlib.sha256(back).hexdigest(), sums[rel], rel)

    def test_sparse_deflate_chosen_and_much_smaller(self):
        for rel, blob, v2 in self.cases:
            meta = inspect_v2(v2)
            self.assertEqual(meta["encoding"], "sparse-deflate", rel)
            self.assertLess(len(v2), len(blob) // 4, rel)  # >4x smaller
            # (beating whole-file deflate is asserted via measure() in
            # test_measure_projection; zlib9 on 2.7 MB is slow)
            self.assertEqual(meta["orig_len"], len(blob), rel)

    def test_score_parity_on_sparse_vectors(self):
        # Same weights => same scores; assert it numerically, exactly.
        rng = random.Random(20261215)
        for rel, blob, v2 in self.cases:
            back = decode_v2(v2)
            a, b = tmdl_v2.parse_v1(blob), tmdl_v2.parse_v1(back)
            self.assertEqual(a["weights"], b["weights"], rel)
            dim, rows = a["dim"], a["rows"]
            for _ in range(50):
                ids = rng.sample(range(dim), 200)
                vals = [rng.uniform(-1, 1) for _ in ids]
                for info in (a, b):
                    scores = []
                    for r in range(rows):
                        w = info["weights"][r * dim:(r + 1) * dim]
                        scores.append(sum(
                            (w[j] - 256 if w[j] >= 128 else w[j]) * v
                            for j, v in zip(ids, vals)))
                    if info is a:
                        want = scores
                    else:
                        self.assertEqual(scores, want, rel)


class TestSyntheticRoundTrip(unittest.TestCase):
    def roundtrip(self, blob, encoding="auto"):
        v2 = encode_v1(blob, encoding)
        self.assertEqual(decode_v2(v2), blob)
        return v2

    def test_all_zero(self):
        self.roundtrip(make_v1())

    def test_all_nonzero_dense(self):
        rng = random.Random(3)  # incompressible dense weights
        blob = make_v1(dim=4096,
                       weights=bytes(rng.randrange(1, 256)
                                     for _ in range(5 * 4096)))
        v2 = self.roundtrip(blob)
        # dense weights: encoder must not pick a sparse expansion
        self.assertEqual(inspect_v2(v2)["encoding"], "raw")
        self.assertLessEqual(len(v2), len(blob) + 28)

    def test_corners_and_padding_rows(self):
        # rows=5 -> 1 bitmap byte/feature, 3 padding bits; dim not /8
        w = bytearray(5 * 13)
        w[0] = 0xFF            # row0, feature0, value -1
        w[4 * 13 + 12] = 0x80  # last row, last feature, value -128
        w[2 * 13 + 6] = 127
        for enc in ("auto", "raw", "sparse-raw", "sparse-deflate"):
            self.roundtrip(make_v1(weights=bytes(w)), enc)

    def test_header_bytes_preserved_verbatim(self):
        # reserved byte, flags and float bit patterns survive transcoding
        blob = make_v1(reserved=0xAB, flags=0xDEADBEEF, alpha=1.5, temp=2.5)
        v2 = self.roundtrip(blob, "sparse-raw")
        self.assertEqual(v2[7], 0xAB)                 # reserved
        self.assertEqual(struct.unpack_from("<H", v2, 4)[0], 2)
        self.assertEqual(v2[8:28], blob[8:28])        # dim..flags verbatim

    def test_random_sparse_and_dense(self):
        rng = random.Random(7)
        for density in (0.0, 0.05, 0.5, 1.0):
            w = bytes(rng.randrange(1, 256) if rng.random() < density else 0
                      for _ in range(9 * 257))
            self.roundtrip(make_v1(dim=257, ni=4, nc=5, weights=w))

    @unittest.skipUnless(WEIGHTS_PRESENT, SKIP_REASON)
    def test_measure_projection(self):
        r = tmdl_v2.measure()  # includes whole-file zlib9 baselines
        self.assertTrue(all(m["roundtrip_byte_identical"]
                            for m in r["models"]))
        for m in r["models"]:  # beats simply deflating the v1 file
            self.assertLess(m["v2_bytes"], m["whole_file_zlib9_bytes"])
        # lexicon v0.2 (353,802 B) + typo table (72,035 B) merged 2026-12-15;
        # v1-form total exceeds 5 MB, shipped v2 form does not.
        self.assertEqual(r["complete_assets_v1_bytes"], 5_400_333)
        self.assertEqual(r["complete_assets_v2_projected_bytes"], 1_096_846)
        self.assertGreater(r["headroom_v2_projected_bytes"], 3_900_000)


class TestCorruptionRejected(unittest.TestCase):
    def setUp(self):
        w = bytearray(5 * 13)
        w[0], w[30], w[64] = 1, 0xFF, 42
        self.blob = make_v1(weights=bytes(w))
        self.v2 = encode_v1(self.blob, "sparse-deflate")

    def test_v1_not_accepted_as_v2_and_vice_versa(self):
        with self.assertRaises(TmdlError):
            decode_v2(self.blob)
        with self.assertRaises(TmdlError):
            encode_v1(self.v2)

    def test_truncated_trailing_and_bitflip(self):
        for bad in (self.v2[:-1], self.v2 + b"\0",
                    self.v2[:40] + bytes([self.v2[40] ^ 1]) + self.v2[41:]):
            with self.assertRaises(TmdlError):
                decode_v2(bad)

    def test_crafted_padding_bit_rejected(self):
        # sparse-raw, set a padding bit (row 7 of 5), fix final CRC:
        # only the padding validation can catch this.
        v2 = bytearray(encode_v1(self.blob, "sparse-raw"))
        meta_end = tmdl_v2.parse_v1(self.blob)["meta_end"]
        v2[meta_end + tmdl_v2.SECTION.size] |= 0x80
        with self.assertRaises(TmdlError):
            decode_v2(fix_crc(bytes(v2)))

    def test_crafted_nnz_and_orig_crc_rejected(self):
        meta_end = tmdl_v2.parse_v1(self.blob)["meta_end"]
        for offset, delta in ((meta_end + 4, 1),      # nnz + 1
                              (meta_end + 20, 1)):    # orig_crc32 + 1
            v2 = bytearray(self.v2)
            val = struct.unpack_from("<I", v2, offset)[0]
            struct.pack_into("<I", v2, offset, val + delta)
            with self.assertRaises(TmdlError):
                decode_v2(fix_crc(bytes(v2)))

    def test_crafted_unknown_encoding_and_reserved(self):
        meta_end = tmdl_v2.parse_v1(self.blob)["meta_end"]
        for offset, val in ((meta_end, 9), (meta_end + 1, 1)):
            v2 = bytearray(self.v2)
            v2[offset] = val
            with self.assertRaises(TmdlError):
                decode_v2(fix_crc(bytes(v2)))

    def test_corrupt_v1_rejected_by_encoder(self):
        bad = self.blob[:50] + bytes([self.blob[50] ^ 1]) + self.blob[51:]
        with self.assertRaises(TmdlError):
            encode_v1(bad)  # CRC mismatch
        with self.assertRaises(TmdlError):
            encode_v1(self.blob[:-5])  # truncated


if __name__ == "__main__":
    unittest.main()
