#!/usr/bin/env python3
"""Parity: exported .bin (parsed per TMDL v1) vs original int8 .npz.

Both sides use the SAME preprocessing the Kotlin core implements:
simplified explicit-map spelling (personal only) + features_v3 hashing.
This proves the binary export + documented inference math reproduce the
npz weights exactly; it does not prove Kotlin compiles/runs (no kotlinc
on this VM) and does not measure accuracy. As an extra check, feature ids
are compared against train_v3.features_v3 imported from the training code,
and the Spelling.kt table is compared against the map derived here from
spelling/noise.py. Agreement with the FULL spelling.normalize pipeline
(personal) is printed for information, not asserted: the simplified map
is a documented subset.
"""
import hashlib, json, math, os, re, struct, sys, zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KOTLIN = os.path.dirname(HERE)
ROOT = os.path.dirname(KOTLIN)
ASSETS = os.path.join(KOTLIN, "assets", "model")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "spelling"))

HEADER = struct.Struct("<4sHBBIHHffI")
FAIL = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAIL.append(msg)


# ---- simplified spelling map, derived exactly as spelling/normalize.py ----
from noise import BANGLISH_VARIANTS  # noqa: E402
EXPLICIT = {}
for _canon, _variants in BANGLISH_VARIANTS.items():
    for _v in _variants:
        EXPLICIT.setdefault(_v, _canon)
EXPLICIT.update({"tk": "taka", "bal": "balance", "exp": "expense",
                 "cust": "customer", "supp": "supplier", "paymnt": "payment",
                 "bkri": "bikri", "khoroc": "khoroch", "kto": "koto",
                 "pathalm": "pathalam", "balence": "balance", "bajar": "bazar"})


def spell_normalize(text):
    prefix, body = "", text
    if body.startswith("[MODE=STORE] "):
        prefix, body = "[MODE=STORE] ", body[len("[MODE=STORE] "):]
    out = []
    for tok in body.split(" "):
        m = re.match(r"^([.,!?]*)(.*?)([.,!?]*)$", tok)
        lead, core, trail = m.group(1), m.group(2), m.group(3)
        out.append(lead + EXPLICIT.get(core.lower(), core) + trail if core else tok)
    return prefix + " ".join(out)


# ---- features_v3 reimplementation (train_v3.py) ----
def features(text, dim):
    s = " " + re.sub(r"\s+", " ", text.lower().strip()) + " "
    s = re.sub(r"[0-9০-৯,]+", "#", s)
    feats = []
    for n in (2, 3, 4, 5, 6):
        for i in range(len(s) - n + 1):
            feats.append(s[i:i + n])
    words = s.split()
    feats += words + [words[i] + " " + words[i + 1] for i in range(len(words) - 1)]
    for w in words:
        if len(w) >= 4:
            feats += ["suf3=" + w[-3:], "suf4=" + w[-4:], "pre3=" + w[:3]]
        if any("\u0980" <= ch <= "\u09ff" for ch in w):
            feats.append("shape=bn")
        elif w.isalpha():
            feats.append("shape=lat")
    if words:
        feats += ["first=" + words[0], "last=" + words[-1]]
    idx = {}
    for f in feats:
        h = int(hashlib.md5(f.encode()).hexdigest()[:8], 16) % dim
        idx[h] = idx.get(h, 0) + 1.0
    ids = np.array(sorted(idx), dtype=np.int64)
    vals = np.array([idx[i] for i in ids], dtype=np.float64)
    return ids, vals / np.linalg.norm(vals)


def parse_bin(path):
    blob = open(path, "rb").read()
    magic, ver, mode, _r, dim, ni, nc, alpha, temp, flags = HEADER.unpack_from(blob)
    assert magic == b"TMDL" and ver == 1
    off = HEADER.size
    row = (nc + 7) // 8
    compat = np.zeros((ni, nc), bool)
    for i in range(ni):
        for b in range(row):
            byte = blob[off + i * row + b]
            for bit in range(8):
                if b * 8 + bit < nc and (byte >> bit) & 1:
                    compat[i, b * 8 + bit] = True
    off += ni * row
    def f32(n):
        nonlocal off
        a = np.frombuffer(blob, "<f4", n, off).astype(np.float64)
        off += 4 * n
        return a
    iscale, ibias, cscale, cbias = f32(ni), f32(ni), f32(nc), f32(nc)
    iq = np.frombuffer(blob, np.int8, ni * dim, off).reshape(ni, dim); off += ni * dim
    cq = np.frombuffer(blob, np.int8, nc * dim, off).reshape(nc, dim); off += nc * dim
    crc = struct.unpack_from("<I", blob, off)[0]; off += 4
    assert off == len(blob), (off, len(blob))
    assert zlib.crc32(blob[:-4]) & 0xFFFFFFFF == crc
    return dict(mode=mode, dim=dim, alpha=alpha, temp=temp, flags=flags,
                compat=compat, iscale=iscale, ibias=ibias, cscale=cscale,
                cbias=cbias, iq=iq, cq=cq, crc=crc, blob=blob)


def predict(model, intents, cats, text):
    """model: dict with iq/iscale/ibias/cq/cscale/cbias/compat/alpha/temp/flags"""
    t = text
    if model["flags"] & 2 and not t.startswith("[MODE=STORE]"):
        t = "[MODE=STORE] " + t
    if model["flags"] & 1:
        t = spell_normalize(t)
    ids, vals = features(t, model["dim"])
    def logscores(q, scale, bias):
        sc = (q[:, ids].astype(np.float64) * scale[:, None]) @ vals + bias
        sc = sc - sc.max()
        return sc - math.log(np.exp(sc).sum())
    joint = (model["alpha"] * logscores(model["iq"], model["iscale"], model["ibias"])[:, None]
             + logscores(model["cq"], model["cscale"], model["cbias"])[None, :])
    joint = np.where(model["compat"], joint, -1e18)
    flat = int(np.argmax(joint))
    z = np.where(model["compat"], joint / model["temp"], -1e18)
    p = np.exp(z - z.max()); p /= p.sum()
    return (intents[flat // len(cats)], cats[flat % len(cats)],
            float(p.max()), t, ids, vals)


def npz_model(path, bin_model):
    d = np.load(path)
    return dict(dim=int(d["dim"]), alpha=bin_model["alpha"], temp=bin_model["temp"],
                flags=bin_model["flags"], compat=bin_model["compat"],
                iq=d["intent_Q"], iscale=d["intent_scale"].reshape(-1).astype(np.float64),
                ibias=d["intent_b"].astype(np.float64),
                cq=d["cat_Q"], cscale=d["cat_scale"].reshape(-1).astype(np.float64),
                cbias=d["cat_b"].astype(np.float64),
                intents=[str(x) for x in d["intents"]],
                cats=[str(x) for x in d["categories"]])


PERSONAL_SAMPLES = [
    "spent 500 on groceries", "bazar 500 taka", "বাজার ৫০০ টাকা খরচ",
    "bajar e khoroc 500 tk", "salary 30000 received", "বেতন ৩০০০০ টাকা পেলাম",
    "Rahim ke 1,500 taka pathalam", "amar bkash balance koto",
    "osudh kinlam 450 taka", "rickshaw vara 80 taka", "biddut bill 1200 taka",
    "ei mase khoroch koto",
]
STORE_SAMPLES = [
    "bikri chal 5000 taka", "[MODE=STORE] bikri chal 5000 taka",
    "Karim er baki 2500 taka", "baki aday holo 2500 taka",
    "supplier theke mal kinlam 20000 taka", "dokan vara 8000 taka",
    "customer mal ferot dilo 700 taka", "stock sesh chal", "বিক্রি চাল ৫০০০ টাকা",
]


def run_model(name, npz_name, samples):
    labels = json.load(open(os.path.join(ASSETS, "labels.json")))
    meta = labels["models"][name]
    bm = parse_bin(os.path.join(ASSETS, meta["file"]))
    nm = npz_model(os.path.join(ROOT, npz_name), bm)
    check(meta["intents"] == nm["intents"] and meta["categories"] == nm["cats"],
          f"{name}: labels.json matches npz labels")
    check(meta["sha256"] == hashlib.sha256(bm["blob"]).hexdigest()
          and meta["bytes"] == len(bm["blob"]) and meta["crc32"] == bm["crc"],
          f"{name}: labels.json sha256/bytes/crc match .bin")
    check(np.array_equal(bm["iq"], nm["iq"]) and np.array_equal(bm["cq"], nm["cq"]),
          f"{name}: int8 weights byte-identical npz -> bin")
    for s in samples:
        bp = predict(bm, nm["intents"], nm["cats"], s)
        npp = predict(nm, nm["intents"], nm["cats"], s)
        ok = bp[:2] == npp[:2] and abs(bp[2] - npp[2]) < 1e-9
        check(ok, f"{name}: {s!r} -> {bp[0]}/{bp[1]} conf={bp[2]:.6f} "
                  f"(normalized {bp[3]!r})")
    return bm, nm


def main():
    # Spelling.kt table == derived EXPLICIT map
    kt = open(os.path.join(KOTLIN, "src/main/kotlin/tinymodel/Spelling.kt"),
              encoding="utf-8").read()
    table = dict(re.findall(r'"([^"]+)" to "([^"]+)"', kt))
    check(table == EXPLICIT,
          f"Spelling.kt map == derived EXPLICIT ({len(EXPLICIT)} entries)")

    # feature reimplementation == training code's features_v3
    try:
        import train_v3
        ok = True
        for s in PERSONAL_SAMPLES + STORE_SAMPLES:
            a_ids, a_vals = features(s, 106496)
            b_ids, b_vals = train_v3.features_v3(s, 106496)
            ok &= list(a_ids) == list(b_ids) and np.allclose(a_vals, b_vals, atol=1e-6)
        check(ok, "features() ids/values == train_v3.features_v3 on all samples")
    except Exception as e:  # disclosed, not hidden
        check(False, f"could not import train_v3.features_v3: {e!r}")

    # golden vector also embedded in ContractTest.kt
    ids, _ = features("bazar 500 taka", 106496)
    check(len(ids) == 66 and ids[0] == 2321 and ids[-1] == 104906,
          "golden feature vector 'bazar 500 taka' dim=106496 (66 ids)")

    bm, nm = run_model("personal_v5", "personal_model_v5_int8.npz", PERSONAL_SAMPLES)
    run_model("store_v3", "store_model_v3_int8.npz", STORE_SAMPLES)

    # informational: simplified vs full spelling.normalize on personal samples
    try:
        from normalize import normalize as full_normalize
        agree = 0
        for s in PERSONAL_SAMPLES:
            simple = predict(bm, nm["intents"], nm["cats"], s)[:2]
            t = full_normalize(s)
            ids, vals = features(t, bm["dim"])
            def ls(q, scale, bias):
                sc = (q[:, ids].astype(np.float64) * scale[:, None]) @ vals + bias
                sc -= sc.max()
                return sc - math.log(np.exp(sc).sum())
            joint = np.where(bm["compat"],
                             bm["alpha"] * ls(bm["iq"], bm["iscale"], bm["ibias"])[:, None]
                             + ls(bm["cq"], bm["cscale"], bm["cbias"])[None, :], -1e18)
            flat = int(np.argmax(joint))
            full = (nm["intents"][flat // len(nm["cats"])],
                    nm["cats"][flat % len(nm["cats"])])
            agree += simple == full
        print(f"INFO simplified-vs-full-normalize prediction agreement on "
              f"{len(PERSONAL_SAMPLES)} personal samples: {agree}/{len(PERSONAL_SAMPLES)} "
              f"(not asserted; simplified map is a subset)")
    except Exception as e:
        print(f"INFO full-normalize comparison unavailable: {e!r}")

    print("FAILURES:", len(FAIL))
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
