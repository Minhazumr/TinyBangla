#!/usr/bin/env python3
"""Train the agentic-heads logistic regression on synthetic templates.

Data is generated templates x slot fillers (Bangla/Banglish/English),
authored for this head; no real user utterances. Template families
marked dev=True are held out of training entirely and used only for
the printed dev accuracy, so the number measures unseen phrasings of
known constructions -- not real-world accuracy. The shipped weights
are trained on the train families only (dev is never folded back in).

Run: python3 -m agentic_heads.train   (rewrites weights.py)
Needs numpy (requirements.txt); runtime inference is stdlib only.
"""
import base64
import itertools
import os
import random

import numpy as np

from .lexicon import LABELS
from .model import DIM, features

# (label, dev_only, templates) -- {item} {person} {when} {amount} {place}
FAMILIES = [
    ("reminder", False, [
        "{when} {thing} mone koriye dio", "amake {when} mone koriye dao",
        "remind me {when} about {thing}", "{thing} bhule jeyo na {when}",
        "alarm dao {when}", "{when} janiye dio {thing}",
        "মনে করিয়ে দিও {thing}", "{when} mone rekho {thing}",
        "don't forget {thing} {when}", "reminder set koro {when}",
    ]),
    ("reminder", True, [
        "{when} ekbar mone koriye dis {thing}", "please remind me {thing}",
        "ভুলে যেও না {thing}", "{thing} ta mone koriye dite hobe {when}",
    ]),
    ("task", False, [
        "{thing} korte hobe {when}", "{place} jete hobe {when}",
        "{thing} pathate hobe {person} ke", "need to finish {thing}",
        "{thing} joma dite hobe", "কাজটা করতে হবে {when}",
        "{thing} check korte hobe", "have to go to {place} {when}",
        "{thing} likhte hobe {when}", "{item} kinte hobe {when}",
    ]),
    ("task", True, [
        "{when} {thing} shesh korte hobe", "must complete {thing}",
        "{place} theke {item} ante hobe", "পাঠাতে হবে {thing}",
    ]),
    ("commitment", False, [
        "ami {when} {person} ke {amount} taka dibo",
        "ami {thing} kore dibo {when}", "kotha dilam {thing} korbo",
        "i will send {thing} {when}", "ami {place} asbo {when}",
        "আমি {when} টাকা দিব", "{person} ke taka ferot dibo {when}",
        "promise {when} pathiye dibo", "ami {item} kine anbo {when}",
        "i'll pay {amount} taka {when}",
    ]),
    ("commitment", True, [
        "nischoi {when} diye dibo {person} ke",
        "আমি {thing} পাঠাব {when}", "will come {when} promise",
        "ami nije {thing} kore dibo",
    ]),
    ("order", False, [
        "{qty} {item} pathao", "ekta {item} order dao",
        "{item} lagbe {qty}", "order koro {item} {when}",
        "{qty} {item} delivery dao", "অর্ডার দাও {item}",
        "{place} theke {item} ano", "book koro ekta table {when}",
        "please send {qty} {item}", "{item} chai {qty}",
    ]),
    ("order", True, [
        "home delivery dao {item}", "{qty} kore {item} pathiye dao",
        "reserve koro {thing} {when}", "আনো {qty} {item}",
    ]),
    ("query", False, [
        "{item} er dam koto?", "{person} kobe asbe?", "kothay pabo {item}",
        "how much is {item}?", "when will {thing} happen?",
        "{thing} ki ache", "জানতে চাই {thing}", "kivabe jabo {place}",
        "what is the price of {item}", "{item} ache ki",
    ]),
    ("query", True, [
        "keno {thing} holo na", "which {item} is available",
        "কত টাকা লাগবে {item}", "bolte parben {thing} kobe",
    ]),
]
SLOTS = {
    "item": ["chal", "dal", "mach", "shirt", "pizza", "osudh", "boi",
             "চাল", "ডাল", "মাছ", "rice", "oil", "sugar", "phone"],
    "person": ["Arif", "Rahim", "ma", "baba", "Karim", "Sakib", "apu"],
    "when": ["agamikal", "ajke", "bikal 5tay", "sokal 9tay", "tomorrow",
             "আগামীকাল", "shukrobar", "3 din pore", "rat 8tay"],
    "amount": ["200", "500", "1000", "450", "2000"],
    "place": ["bank", "bazar", "office", "dokane", "বাজারে", "school"],
    "thing": ["report ta", "meeting ta", "bill ta", "file ta", "kaj ta",
              "delivery ta", "exam ta", "form ta", "রিপোর্টটা"],
    "qty": ["2kg", "1kg", "500g", "3 ta", "2 litre", "5 ta", "1 dozen"],
}
PER_TEMPLATE = 60


def generate(dev):
    rng = random.Random(20261215 + int(dev))
    rows = []
    for label, is_dev, templates in FAMILIES:
        if is_dev != dev:
            continue
        for tpl in templates:
            keys = [k for k in SLOTS if "{" + k + "}" in tpl]
            combos = list(itertools.product(*(SLOTS[k] for k in keys)))
            rng.shuffle(combos)
            for combo in combos[:PER_TEMPLATE]:
                rows.append((tpl.format(**dict(zip(keys, combo))), label))
    rng.shuffle(rows)
    return rows


def _matrix(rows):
    X = np.zeros((len(rows), DIM), dtype=np.float32)
    y = np.array([LABELS.index(label) for _, label in rows])
    for i, (text, _) in enumerate(rows):
        for h, v in features(text).items():
            X[i, h] = v
    return X, y


def train(rows, epochs=600, lr=0.8, l2=1e-4):
    X, y = _matrix(rows)
    W = np.zeros((len(LABELS), DIM), dtype=np.float64)
    b = np.zeros(len(LABELS))
    Y = np.eye(len(LABELS))[y]
    for _ in range(epochs):
        logits = X @ W.T + b
        logits -= logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / len(rows)
        W -= lr * (G.T @ X + l2 * W)
        b -= lr * G.sum(axis=0)
    return W, b


def accuracy(W, b, rows):
    X, y = _matrix(rows)
    pred = (X @ W.T + b).argmax(axis=1)
    return float((pred == y).mean())


def main():
    train_rows, dev_rows = generate(dev=False), generate(dev=True)
    W, b = train(train_rows)
    print(f"train rows {len(train_rows)} acc {accuracy(W, b, train_rows):.4f}")
    print(f"dev rows (held-out template families) {len(dev_rows)} "
          f"acc {accuracy(W, b, dev_rows):.4f}")
    scales, blob = [], bytearray()
    for row in W:
        scale = float(np.abs(row).max() / 127) or 1.0
        scales.append(scale)
        blob += np.clip(np.round(row / scale), -127, 127) \
            .astype(np.int8).tobytes()
    # Verify the int8 round-trip keeps dev accuracy (what ships).
    Wq = np.frombuffer(bytes(blob), dtype=np.int8) \
        .reshape(len(LABELS), DIM).astype(np.float64) \
        * np.array(scales)[:, None]
    print(f"dev acc after int8 quantisation {accuracy(Wq, b, dev_rows):.4f}")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "weights.py")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write('"""Int8 weights for the agentic head, written by '
                 'train.py.\nSynthetic-template training only; see '
                 'docs/AGENTIC-HEADS.md."""\n')
        fh.write(f"LABELS = {LABELS!r}\nDIM = {DIM}\n")
        fh.write(f"SCALES = {scales!r}\nBIASES = "
                 f"{[round(float(x), 6) for x in b]!r}\n")
        fh.write("WEIGHTS_B85 = (\n")
        encoded = base64.b85encode(bytes(blob)).decode()
        for i in range(0, len(encoded), 72):
            fh.write(f"    {encoded[i:i + 72]!r}\n")
        fh.write(")\n")
    print(f"wrote {out} ({os.path.getsize(out)} bytes, "
          f"raw int8 {len(blob)} bytes)")


if __name__ == "__main__":
    main()
