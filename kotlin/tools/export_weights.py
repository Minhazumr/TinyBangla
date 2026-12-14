#!/usr/bin/env python3
"""Export int8 .npz heads to the Kotlin core's binary format (TMDL v1).

Sources (defaults, relative to tiny-model/):
  personal: personal_model_v5_int8.npz   (alpha in npz; temperature is NOT in
            the npz -- train_v5.py hard-codes temp=0.35 in evaluate() calls,
            so 0.35 is exported with that provenance recorded)
  store:    store_model_v3_int8.npz      (alpha + temperature in npz)

TMDL v1 layout (all little-endian):
  header  struct <4sHBBIHHffI
          magic b"TMDL", version u16=1, mode u8 (0=personal,1=store),
          reserved u8=0, dim u32, n_intents u16, n_categories u16,
          alpha f32, temperature f32, flags u32
          flags bit0: apply simplified spelling normalize before features
                bit1: prepend "[MODE=STORE] " if absent (store training
                      texts carry this prefix; see train_store.gen_store)
  compat  n_intents * ceil(n_categories/8) bytes; bit c of row i (LSB first
          within each byte) = 1 iff (intent i, category c) is allowed.
  intent_scale f32[n_intents], intent_bias f32[n_intents]
  cat_scale    f32[n_categories], cat_bias f32[n_categories]
  intent_Q int8[n_intents][dim] row-major
  cat_Q    int8[n_categories][dim] row-major
  crc32   u32, zlib.crc32 of every preceding byte

Dequantization (matches training eval): W[class][j] = Q[class][j]*scale[class].
Labels are NOT in the .bin; they go to assets/model/labels.json and are passed
to the Kotlin loader by the host app (core has no JSON dependency).
"""
import argparse, hashlib, json, os, struct, sys, zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))          # tiny-model/
OUT = os.path.join(os.path.dirname(HERE), "assets", "model")

HEADER = struct.Struct("<4sHBBIHHffI")
FLAG_SPELLING = 1
FLAG_STORE_PREFIX = 2

# Compatibility rules, copied from the training scripts that produced the
# exported weights. Personal: train_v5.py pcompat (same as train.py/train_v3).
# Store v3: train_v3.py scompat (product categories allow sell/purchase/
# stock_out/return only -- due/payment were relabelled to due_account /
# payment_account categories; store_expense categories allow intent 5 only).
PERSONAL_EXP = ["groceries", "dining", "transport", "bills", "rent", "health",
                "education", "shopping", "entertainment"]
PERSONAL_INC = ["salary", "business_income", "remittance", "gift", "refund"]
STORE_PRODUCTS = ["grocery_goods", "clothing", "electronics", "medicine",
                  "stationery", "hardware", "cosmetics", "general_goods"]
STORE_EXPENSE = ["shop_rent", "staff_salary", "transport_cost",
                 "utility_bill", "other_store"]


def compat_personal(intents, cats):
    allowed = {}
    for c in cats:
        if c in PERSONAL_EXP:
            ii = [0]
        elif c in PERSONAL_INC:
            ii = [1]
        elif c == "transfer":
            ii = [2]
        elif c in ("balance_query", "spending_query"):
            ii = [3]
        else:
            raise ValueError(f"personal category with no compat rule: {c}")
        allowed[c] = ii
    return allowed


def compat_store(intents, cats):
    allowed = {}
    for c in cats:
        if c in STORE_PRODUCTS:
            ii = [0, 1, 2, 6]          # sell, purchase, stock_out, return
        elif c in STORE_EXPENSE:
            ii = [5]                   # store_expense
        elif c == "due_account":
            ii = [3]                   # due
        elif c == "payment_account":
            ii = [4]                   # payment_received
        else:
            raise ValueError(f"store category with no compat rule: {c}")
        allowed[c] = ii
    return allowed


def export(name, npz_path, mode, flags, compat_fn, alpha_override,
           temp_override, temp_default, temp_source):
    d = np.load(npz_path)
    intents = [str(x) for x in d["intents"]]
    cats = [str(x) for x in d["categories"]]
    dim = int(d["dim"])
    iq, cq = d["intent_Q"], d["cat_Q"]
    iscale = d["intent_scale"].astype("<f4").reshape(-1)
    cscale = d["cat_scale"].astype("<f4").reshape(-1)
    ibias = d["intent_b"].astype("<f4").reshape(-1)
    cbias = d["cat_b"].astype("<f4").reshape(-1)
    assert iq.dtype == np.int8 and cq.dtype == np.int8, "weights must be int8"
    assert iq.shape == (len(intents), dim), iq.shape
    assert cq.shape == (len(cats), dim), cq.shape
    assert len(iscale) == len(ibias) == len(intents)
    assert len(cscale) == len(cbias) == len(cats)
    assert np.all(np.isfinite(iscale)) and np.all(iscale > 0)
    assert np.all(np.isfinite(cscale)) and np.all(cscale > 0)

    alpha = float(alpha_override if alpha_override is not None else d["alpha"])
    if temp_override is not None:
        temp, tsrc = float(temp_override), "cli override"
    elif "temperature" in d.files:
        temp, tsrc = float(d["temperature"]), "npz temperature"
    else:
        temp, tsrc = float(temp_default), temp_source
    assert alpha > 0 and temp > 0

    allowed = compat_fn(intents, cats)          # category -> [intent idx]
    row_bytes = (len(cats) + 7) // 8
    compat = bytearray(len(intents) * row_bytes)
    compat_by_intent = {i: [] for i in intents}
    for ci, c in enumerate(cats):
        for ii in allowed[c]:
            compat[ii * row_bytes + ci // 8] |= 1 << (ci % 8)
            compat_by_intent[intents[ii]].append(c)

    body = b"".join([
        HEADER.pack(b"TMDL", 1, mode, 0, dim, len(intents), len(cats),
                    alpha, temp, flags),
        bytes(compat),
        iscale.tobytes(), ibias.tobytes(), cscale.tobytes(), cbias.tobytes(),
        iq.tobytes(order="C"), cq.tobytes(order="C"),
    ])
    blob = body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)
    fname = f"{name}.bin"
    with open(os.path.join(OUT, fname), "wb") as f:
        f.write(blob)
    meta = {
        "file": fname,
        "source_npz": os.path.basename(npz_path),
        "mode": name,
        "dim": dim,
        "alpha": alpha,
        "alpha_source": "cli override" if alpha_override is not None else "npz alpha",
        "temperature": temp,
        "temperature_source": tsrc,
        "apply_spelling_normalize": bool(flags & FLAG_SPELLING),
        "prepend_store_prefix": bool(flags & FLAG_STORE_PREFIX),
        "intents": intents,
        "categories": cats,
        "compat_intent_to_categories": compat_by_intent,
        "bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "crc32": zlib.crc32(body) & 0xFFFFFFFF,
    }
    print(f"{fname}: dim={dim} intents={len(intents)} cats={len(cats)} "
          f"alpha={alpha} temp={temp} ({tsrc}) bytes={len(blob)} "
          f"sha256={meta['sha256'][:16]}...")
    return meta


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--personal-npz", default=os.path.join(ROOT, "personal_model_v5_int8.npz"))
    ap.add_argument("--store-npz", default=os.path.join(ROOT, "store_model_v3_int8.npz"))
    ap.add_argument("--personal-alpha", type=float, default=None)
    ap.add_argument("--personal-temp", type=float, default=None)
    ap.add_argument("--store-alpha", type=float, default=None)
    ap.add_argument("--store-temp", type=float, default=None)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    OUT = args.out
    os.makedirs(OUT, exist_ok=True)

    # Personal v5 was trained/evaluated WITH spelling.normalize (train_v4
    # build_X/logscores, reused by train_v5); store v3 was trained/evaluated
    # WITHOUT any spelling normalization (train_v3 evaluate). Flags encode
    # that difference instead of silently changing store inference.
    models = {
        "personal_v5": export(
            "personal_v5", args.personal_npz, mode=0, flags=FLAG_SPELLING,
            compat_fn=compat_personal, alpha_override=args.personal_alpha,
            temp_override=args.personal_temp, temp_default=0.35,
            temp_source="train_v5.py hard-coded temp=0.35 (absent from npz)"),
        "store_v3": export(
            "store_v3", args.store_npz, mode=1, flags=FLAG_STORE_PREFIX,
            compat_fn=compat_store, alpha_override=args.store_alpha,
            temp_override=args.store_temp, temp_default=None, temp_source=None),
    }
    labels = {
        "format": "TMDL",
        "format_version": 1,
        "feature_spec": "features_v3 (train_v3.py, overrides train.py features): "
                        "lowercase, whitespace-collapse, amount mask "
                        "[0-9\\u09e6-\\u09ef,]+ -> '#', char 2-6 grams over "
                        "space-padded text, word uni/bi-grams, suf3/suf4/pre3 "
                        "for words len>=4, shape=bn/shape=lat, first=/last=, "
                        "md5(feature utf8) first 8 hex % dim, counts, L2 norm",
        "models": models,
    }
    with open(os.path.join(OUT, "labels.json"), "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False, indent=1)
    print("labels.json written to", OUT)


if __name__ == "__main__":
    main()
