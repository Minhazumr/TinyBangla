#!/usr/bin/env python3
"""Independent reload check: rebuild slim model from model_int8.npz only,
evaluate on the unchanged held-out test P.gen(600, P.TEST_T, 777)."""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from experiments import train as P
from experiments import train_exp as E

z = np.load(os.path.join(HERE, "model_int8.npz"))
model = E.TinyEncoder(dw=32, filters=((1, 48), (2, 64), (3, 64)), hidden=192)
for k in list(model.p):
    if k + "_Q" in z:
        model.p[k] = (z[k + "_Q"].astype(np.float32) * z[k + "_scale"])
    else:
        model.p[k] = z[k].astype(np.float32)

pte = P.gen(600, P.TEST_T, 777)
feats = E.featurize(pte, model.hc, model.hw, 16)
res, conf = E.evaluate(model, pte, feats)
print("test rows", len(pte), "errors", len(conf))
print("intent %.4f category %.4f combined %.4f"
      % (res["intent_acc"], res["category_acc"], res["combined_acc"]))
for lang, v in res["per_lang"].items():
    print(lang, "combined %.4f" % v["combined"])
for c in conf[:5]:
    print("ERR", c["text"], "| true", c["intent"], c["category"],
          "| pred", c["pred_intent"], c["pred_category"])

# confidence ranking: joint softmax over allowed combos (as in v2)
li, lc = model.predict_logits(feats[0], feats[1], feats[2])
def logsm(x):
    zz = x - x.max(1, keepdims=True)
    return zz - np.log(np.exp(zz).sum(1, keepdims=True))
joint = logsm(li)[:, :, None] + logsm(lc)[:, None, :] + E.COMPAT[None]
flat_j = joint.reshape(len(pte), -1)
mx = flat_j.max(1, keepdims=True)
pr = np.exp(flat_j - mx); pr /= pr.sum(1, keepdims=True)
conf_score = pr.max(1)
flat = np.argmax(flat_j, axis=1)
yi, yc = E.labels_of(pte)
correct = (flat // len(P.CATS) == yi) & (flat % len(P.CATS) == yc)
order = np.argsort(-conf_score)
cum = np.cumsum(correct[order]) / np.arange(1, len(pte) + 1)
for target in (0.99, 0.98, 0.95):
    ok = np.where(cum >= target)[0]
    print("coverage_at_precision %.2f: %.4f"
          % (target, (ok.max() + 1) / len(pte) if len(ok) else 0.0))
