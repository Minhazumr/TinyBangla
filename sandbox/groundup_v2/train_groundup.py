#!/usr/bin/env python3
"""TinyBangla ground-up v2: shared trunk + pluggable heads (numpy).

Trunk: hashed char 3-6gram emb-bag 32768x48 + word emb 8192x32 CNN k1/2/3
filters 64/64/64 -> concat 240 -> hidden 256.
Heads (linear, pluggable): personal_intent4 personal_cat17 store_intent7
store_cat13 agentic6 | NEW language3 domain_router3 money_direction3
amount_present2 channel5.
Multi-task masked CE. See PREREG.md (frozen before training).
"""
import gzip, json, os, re, sys, time, zlib
import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))

P_INTENT = ['expense', 'income', 'transfer', 'query']
P_CAT = ['balance_query', 'bills', 'business_income', 'dining', 'education',
         'entertainment', 'gift', 'groceries', 'health', 'refund',
         'remittance', 'rent', 'salary', 'shopping', 'spending_query',
         'transfer', 'transport']
S_INTENT = ['due', 'purchase', 'payment_received', 'sell', 'return',
            'store_expense', 'stock_out']
S_CAT = ['clothing', 'cosmetics', 'electronics', 'general_goods',
         'grocery_goods', 'hardware', 'medicine', 'other_store', 'shop_rent',
         'staff_salary', 'stationery', 'transport_cost', 'utility_bill']
AGENTIC = ['reminder', 'task', 'commitment', 'order', 'query', 'ood']
LANG = ['en', 'bn', 'bl']
DOMAIN = ['personal', 'store', 'agentic']
DIRECTION = ['in', 'out', 'neutral']
CHANNEL = ['bkash', 'nagad', 'rocket', 'bank', 'none']
HEADS = {'personal_intent': 4, 'personal_cat': 17, 'store_intent': 7,
         'store_cat': 13, 'agentic': 6, 'language': 3, 'domain_router': 3,
         'money_direction': 3, 'amount_present': 2, 'channel': 5}
DIR_MAP = {'income': 0, 'payment_received': 0, 'sell': 0,
           'expense': 1, 'purchase': 1, 'store_expense': 1, 'due': 1,
           'transfer': 2, 'query': 2, 'return': 2, 'stock_out': 2}
CHAN_RE = [('bkash', re.compile(r'bkash|বিকাশ', re.I)),
           ('nagad', re.compile(r'nagad|নগদ', re.I)),
           ('rocket', re.compile(r'rocket|রকেট', re.I)),
           ('bank', re.compile(r'bank|ব্যাংক', re.I))]
DIGIT = re.compile(r'[0-9০-৯]')


def channel_of(text):
    for name, rx in CHAN_RE:
        if rx.search(text):
            return CHANNEL.index(name)
    return CHANNEL.index('none')


def load_gz(name):
    with gzip.open(os.path.join(ROOT, name), 'rt') as f:
        return [json.loads(l) for l in f]


def build_rows():
    from agentic_head.data import generate
    ag = generate()
    splits = {}
    for split, pfile, sfile in [('train', 'train.jsonl.gz', 'store_train.jsonl.gz'),
                                ('test', 'test.jsonl.gz', 'store_test.jsonl.gz')]:
        rows = []
        for r in load_gz(pfile):
            rows.append(dict(text=r['text'], lang=r['lang'], domain=0,
                             personal_intent=P_INTENT.index(r['intent']),
                             personal_cat=P_CAT.index(r['category']),
                             money_direction=DIR_MAP[r['intent']]))
        for r in load_gz(sfile):
            t = r['text'].replace('[MODE=STORE] ', '')
            rows.append(dict(text=t, lang=r['lang'], domain=1,
                             store_intent=S_INTENT.index(r['intent']),
                             store_cat=S_CAT.index(r['category']),
                             money_direction=DIR_MAP[r['intent']]))
        for r in ag[split]:
            rows.append(dict(text=r['text'], lang=r['lang'], domain=2,
                             agentic=AGENTIC.index(r['label'])))
        for r in rows:
            r['language'] = LANG.index(r['lang'])
            r['domain_router'] = r['domain']
            r['amount_present'] = 1 if DIGIT.search(r['text']) else 0
            r['channel'] = channel_of(r['text'])
        splits[split] = rows
    splits['dev_agentic'] = ag['dev']
    return splits


def normalize(text):
    s = ' ' + re.sub(r'\s+', ' ', text.lower().strip()) + ' '
    return re.sub(r'[0-9০-৯,]+', '#', s)


HC, DC, HW, DW, HIDDEN, LMAX = 32768, 48, 8192, 32, 256, 20
FILTERS = ((1, 64), (2, 64), (3, 64))


def featurize(rows):
    indptr, indices, data = [0], [], []
    word_ids = np.zeros((len(rows), LMAX), dtype=np.int32)
    lengths = np.zeros(len(rows), dtype=np.int32)
    for i, r in enumerate(rows):
        s = normalize(r['text'])
        counts, total = {}, 0
        for n in (3, 4, 5, 6):
            for j in range(len(s) - n + 1):
                h = zlib.crc32(s[j:j + n].encode()) % HC
                counts[h] = counts.get(h, 0) + 1
                total += 1
        scale = 1.0 / np.sqrt(max(total, 1))
        for h in sorted(counts):
            indices.append(h); data.append(counts[h] * scale)
        indptr.append(len(indices))
        words = s.split()[:LMAX]
        lengths[i] = max(len(words), 1)
        for j, w in enumerate(words):
            word_ids[i, j] = 1 + zlib.crc32(w.encode()) % (HW - 1)
    Xc = sparse.csr_matrix((np.array(data, np.float32),
                            np.array(indices, np.int32),
                            np.array(indptr, np.int64)), shape=(len(rows), HC))
    return Xc, word_ids, lengths


class Model:
    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        p = {}
        p['Ec'] = (rng.standard_normal((HC, DC)) * 0.10).astype(np.float32)
        p['Ew'] = (rng.standard_normal((HW, DW)) * 0.10).astype(np.float32)
        p['Ew'][0] = 0
        for k, f in FILTERS:
            p[f'Wconv{k}'] = (rng.standard_normal((k * DW, f)) *
                              np.sqrt(2.0 / (k * DW))).astype(np.float32)
            p[f'bconv{k}'] = np.zeros(f, np.float32)
        fan = DC + sum(f for _, f in FILTERS)
        p['W1'] = (rng.standard_normal((fan, HIDDEN)) * np.sqrt(2.0 / fan)).astype(np.float32)
        p['b1'] = np.zeros(HIDDEN, np.float32)
        for h, c in HEADS.items():
            p[f'W_{h}'] = (rng.standard_normal((HIDDEN, c)) * 0.05).astype(np.float32)
            p[f'b_{h}'] = np.zeros(c, np.float32)
        self.p = p
        self.m = {k: np.zeros_like(v) for k, v in p.items()}
        self.v = {k: np.zeros_like(v) for k, v in p.items()}
        self.t = 0

    def param_count(self):
        return int(sum(v.size for v in self.p.values()))

    def trunk(self, Xc, word_ids, lengths, train=False, rng=None, dropout=0.15):
        p = self.p
        B, L = word_ids.shape
        charbag = np.asarray(Xc @ p['Ec'])
        seq = p['Ew'][word_ids]
        pools, cache_cnn = [], []
        for k, f in FILTERS:
            T = L - k + 1
            win = np.concatenate([seq[:, i:i + T] for i in range(k)], axis=2)
            pre = (win.reshape(B * T, -1) @ p[f'Wconv{k}'] + p[f'bconv{k}']).reshape(B, T, f)
            act = np.maximum(pre, 0)
            valid = np.arange(T)[None, :] < lengths[:, None]
            masked = np.where(valid[:, :, None], act, -1e9)
            argmax = np.argmax(masked, axis=1)
            pool = np.take_along_axis(masked, argmax[:, None, :], axis=1)[:, 0]
            pools.append(pool)
            cache_cnn.append((k, win, pre, valid, argmax))
        concat = np.concatenate([charbag] + pools, axis=1)
        h_pre = concat @ p['W1'] + p['b1']
        h = np.maximum(h_pre, 0)
        drop = None
        if train and dropout > 0:
            drop = (rng.random(h.shape) >= dropout).astype(np.float32) / (1 - dropout)
            h = h * drop
        return h, dict(Xc=Xc, word_ids=word_ids, seq=seq, cnn=cache_cnn,
                       concat=concat, h_pre=h_pre, h=h, drop=drop)

    def loss_grads(self, feats, targets, rng, wd=1e-4, ls=0.02):
        Xc, word_ids, lengths = feats
        h, c = self.trunk(Xc, word_ids, lengths, train=True, rng=rng)
        p, grads, loss = self.p, {}, 0.0
        dh = np.zeros_like(h)
        for head, cnum in HEADS.items():
            y = targets[head]
            mask = y >= 0
            if mask.sum() == 0:
                grads[f'W_{head}'] = np.zeros_like(p[f'W_{head}'])
                grads[f'b_{head}'] = np.zeros_like(p[f'b_{head}'])
                continue
            logits = h[mask] @ p[f'W_{head}'] + p[f'b_{head}']
            z = logits - logits.max(1, keepdims=True)
            prob = np.exp(z); prob /= prob.sum(1, keepdims=True)
            tgt = np.full_like(prob, ls / cnum)
            tgt[np.arange(mask.sum()), y[mask]] += 1 - ls
            loss += float(-np.sum(tgt * np.log(prob + 1e-12)) / mask.sum())
            dl = (prob - tgt) / mask.sum()
            grads[f'W_{head}'] = h[mask].T @ dl + wd * p[f'W_{head}']
            grads[f'b_{head}'] = dl.sum(0)
            dh[mask] += dl @ p[f'W_{head}'].T
        dense = ['W1'] + [f'Wconv{k}' for k, _ in FILTERS]
        loss += 0.5 * wd * float(sum(np.sum(p[k] ** 2) for k in dense))
        if c['drop'] is not None:
            dh = dh * c['drop']
        dh = dh * (c['h_pre'] > 0)
        grads['W1'] = c['concat'].T @ dh + wd * p['W1']
        grads['b1'] = dh.sum(0)
        dconcat = dh @ p['W1'].T
        grads['Ec'] = np.asarray(c['Xc'].T @ dconcat[:, :DC])
        dseq = np.zeros_like(c['seq'])
        off = DC
        for (k, win, pre, valid, argmax), (_, f) in zip(c['cnn'], FILTERS):
            dpool = dconcat[:, off:off + f]; off += f
            B, T, _ = pre.shape
            dact = np.zeros_like(pre)
            flat = ((np.arange(B)[:, None] * T + argmax) * f +
                    np.arange(f)[None, :]).ravel()
            np.add.at(dact.ravel(), flat, dpool.ravel())
            dpre = dact * (pre > 0) * valid[:, :, None]
            grads[f'Wconv{k}'] = (win.reshape(B * T, -1).T @ dpre.reshape(B * T, f)
                                  + wd * p[f'Wconv{k}'])
            grads[f'bconv{k}'] = dpre.sum(axis=(0, 1))
            dwin = (dpre.reshape(B * T, f) @ p[f'Wconv{k}'].T).reshape(B, T, -1)
            for i in range(k):
                dseq[:, i:i + T] += dwin[:, :, i * DW:(i + 1) * DW]
        grads['Ew'] = np.zeros_like(p['Ew'])
        np.add.at(grads['Ew'], c['word_ids'].ravel(), dseq.reshape(-1, DW))
        grads['Ew'][0] = 0
        return loss, grads

    def adam(self, grads, lr):
        self.t += 1
        for k, g in grads.items():
            g = np.asarray(g, dtype=self.p[k].dtype)
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            mh = self.m[k] / (1 - 0.9 ** self.t)
            vh = self.v[k] / (1 - 0.999 ** self.t)
            self.p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
        self.p['Ew'][0] = 0

    def predict(self, feats, bs=1024):
        Xc, word_ids, lengths = feats
        outs = {h: [] for h in HEADS}
        for i in range(0, len(lengths), bs):
            h, _ = self.trunk(Xc[i:i + bs], word_ids[i:i + bs], lengths[i:i + bs])
            for head in HEADS:
                outs[head].append(h @ self.p[f'W_{head}'] + self.p[f'b_{head}'])
        return {h: np.concatenate(v) for h, v in outs.items()}


def targets_of(rows):
    return {h: np.array([r.get(h, -1) for r in rows], dtype=np.int64)
            for h in HEADS}


def evaluate(model, rows, feats):
    logits = model.predict(feats)
    tgt = targets_of(rows)
    res = {}
    for head in HEADS:
        y, mask = tgt[head], tgt[head] >= 0
        if mask.sum() == 0:
            continue
        pred = logits[head][mask].argmax(1)
        res[head] = {'acc': float((pred == y[mask]).mean()),
                     'n': int(mask.sum())}
    # combined personal / store
    for dom, hi, hc in [(0, 'personal_intent', 'personal_cat'),
                        (1, 'store_intent', 'store_cat')]:
        mask = np.array([r['domain'] == dom for r in rows])
        pi = logits[hi][mask].argmax(1); pc = logits[hc][mask].argmax(1)
        yi, yc = tgt[hi][mask], tgt[hc][mask]
        name = 'personal_combined' if dom == 0 else 'store_combined'
        res[name] = {'acc': float(((pi == yi) & (pc == yc)).mean()),
                     'n': int(mask.sum())}
        for lang in LANG:
            lm = np.array([r['lang'] == lang for r in rows])[mask]
            res[f'{name}_{lang}'] = {
                'acc': float(((pi[lm] == yi[lm]) & (pc[lm] == yc[lm])).mean()),
                'n': int(lm.sum())}
    # agentic OOD / FA
    mask = tgt['agentic'] >= 0
    y = tgt['agentic'][mask]; pred = logits['agentic'][mask].argmax(1)
    ood = AGENTIC.index('ood')
    res['ood_ask'] = {'acc': float((pred[y == ood] == ood).mean()),
                      'n': int((y == ood).sum())}
    res['fa_ood'] = {'acc': float((pred[y == ood] != ood).mean()),
                     'n': int((y == ood).sum())}
    res['cross_fa'] = {'acc': float((pred[y != ood] == ood).mean()),
                       'n': int((y != ood).sum())}
    for lang in LANG:
        lm = np.array([r['lang'] == lang for r in rows])[mask]
        res[f'agentic_{lang}'] = {'acc': float((pred[lm] == y[lm]).mean()),
                                  'n': int(lm.sum())}
    return res


def quantize(model):
    payload, total, deq = {}, 0, {}
    for k, W in model.p.items():
        if W.ndim == 2:
            scale = np.abs(W).max(axis=1, keepdims=True) / 127.0
            scale[scale == 0] = 1.0
            Q = np.round(W / scale).astype(np.int8)
            payload[k + '_Q'] = Q
            payload[k + '_scale'] = scale.astype(np.float32)
            total += Q.nbytes + scale.astype(np.float32).nbytes
            deq[k] = (Q.astype(np.float32) * scale).astype(np.float32)
        else:
            payload[k] = W.astype(np.float32)
            total += W.astype(np.float32).nbytes
            deq[k] = W.copy()
    return deq, int(total), payload


def main():
    epochs, bs, lr = 6, 512, 3e-3
    splits = build_rows()
    train_rows, test_rows = splits['train'], splits['test']
    # oversample agentic x4 (pre-registered)
    ag_rows = [r for r in train_rows if r['domain'] == 2]
    train_rows = train_rows + ag_rows * 3
    print('train', len(train_rows), 'test', len(test_rows), flush=True)
    model = Model(seed=0)
    print('params', model.param_count(), flush=True)
    t0 = time.time()
    tr_f = featurize(train_rows); te_f = featurize(test_rows)
    print('featurize_sec', round(time.time() - t0, 1), flush=True)
    tgt = targets_of(train_rows)
    rng = np.random.default_rng(1)
    total_steps = int(np.ceil(len(train_rows) / bs)) * epochs
    step, hist = 0, []
    for ep in range(epochs):
        t0 = time.time()
        perm = rng.permutation(len(train_rows))
        tot, nb = 0.0, 0
        for i in range(0, len(train_rows), bs):
            idx = perm[i:i + bs]
            lr_now = lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / total_steps)))
            feats = (tr_f[0][idx], tr_f[1][idx], tr_f[2][idx])
            loss, grads = model.loss_grads(
                feats, {h: tgt[h][idx] for h in HEADS}, rng)
            model.adam(grads, lr_now)
            tot += loss; nb += 1; step += 1
        line = {'epoch': ep + 1, 'loss': round(tot / nb, 4),
                'sec': round(time.time() - t0, 1)}
        hist.append(line); print(json.dumps(line), flush=True)
    res_f = evaluate(model, test_rows, te_f)
    deq, nbytes, payload = quantize(model)
    float_p = model.p; model.p = deq
    res_q = evaluate(model, test_rows, te_f)
    model.p = float_p
    # inference timing (VM, not phone)
    t0 = time.time(); model.predict(te_f); infer = time.time() - t0
    out = {'arch': 'char3-6 emb-bag32768x48 + word8192x32 CNN64/64/64 '
                   '-> hidden256, 10 pluggable heads, numpy Adam',
           'params': model.param_count(), 'int8_bytes': nbytes,
           'train_rows': len(train_rows), 'test_rows': len(test_rows),
           'epochs': epochs, 'history': hist,
           'infer_ms_per_row_vm': round(infer / len(test_rows) * 1000, 3),
           'float_test': res_f, 'int8_test': res_q}
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(HERE, 'results.json'), 'w'), indent=1)
    np.savez_compressed(os.path.join(HERE, 'model_int8.npz'), **payload)
    print('npz_bytes', os.path.getsize(os.path.join(HERE, 'model_int8.npz')))


if __name__ == '__main__':
    main()
