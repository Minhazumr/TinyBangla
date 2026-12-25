#!/usr/bin/env python3
"""Ground-up v2.1: mode FiLM + per-group adapters (see PREREG amendment)."""
import json, os, time
import numpy as np
from train_groundup import (HEADS, Model, build_rows, featurize, targets_of,
                            evaluate, quantize, HERE, HIDDEN)

GROUPS = {'personal': ['personal_intent', 'personal_cat'],
          'store': ['store_intent', 'store_cat'],
          'agentic': ['agentic'],
          'new': ['language', 'domain_router', 'money_direction',
                  'amount_present', 'channel']}
HEAD_GROUP = {h: g for g, hs in GROUPS.items() for h in hs}
HEAD_W = {'agentic': 2.0, 'store_intent': 1.5, 'store_cat': 1.5}
AD = 128


class Model21(Model):
    def __init__(self, seed=0):
        super().__init__(seed)
        rng = np.random.default_rng(seed + 7)
        # replace linear heads (256->c) with adapter heads (128->c)
        for h, c in HEADS.items():
            self.p[f'W_{h}'] = (rng.standard_normal((AD, c)) * 0.05).astype(np.float32)
        for g in GROUPS:
            self.p[f'Wa_{g}'] = (rng.standard_normal((HIDDEN, AD)) *
                                 np.sqrt(2.0 / HIDDEN)).astype(np.float32)
            self.p[f'ba_{g}'] = np.zeros(AD, np.float32)
        self.p['film_scale'] = np.zeros((3, HIDDEN), np.float32)
        self.p['film_shift'] = np.zeros((3, HIDDEN), np.float32)
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}

    def head_inputs(self, h, domains, train=False, rng=None):
        """Return {group: adapter_out}, cache for backprop."""
        outs, cache = {}, {}
        for g in GROUPS:
            if g == 'new':
                hg = h
            else:
                hg = h * (1 + self.p['film_scale'][domains]) + self.p['film_shift'][domains]
            pre = hg @ self.p[f'Wa_{g}'] + self.p[f'ba_{g}']
            act = np.maximum(pre, 0)
            drop = None
            if train:
                drop = (rng.random(act.shape) >= 0.10).astype(np.float32) / 0.90
                act = act * drop
            outs[g] = act
            cache[g] = (hg, pre, drop)
        return outs, cache

    def loss_grads(self, feats, targets, domains, rng, wd=1e-4, ls=0.02):
        Xc, word_ids, lengths = feats
        h, c = self.trunk(Xc, word_ids, lengths, train=True, rng=rng)
        outs, acache = self.head_inputs(h, domains, train=True, rng=rng)
        p, grads, loss = self.p, {}, 0.0
        douts = {g: np.zeros_like(outs[g]) for g in GROUPS}
        for head, cnum in HEADS.items():
            y, mask = targets[head], targets[head] >= 0
            g = HEAD_GROUP[head]
            if mask.sum() == 0:
                grads[f'W_{head}'] = np.zeros_like(p[f'W_{head}'])
                grads[f'b_{head}'] = np.zeros_like(p[f'b_{head}'])
                continue
            a = outs[g][mask]
            logits = a @ p[f'W_{head}'] + p[f'b_{head}']
            z = logits - logits.max(1, keepdims=True)
            prob = np.exp(z); prob /= prob.sum(1, keepdims=True)
            tgt = np.full_like(prob, ls / cnum)
            tgt[np.arange(mask.sum()), y[mask]] += 1 - ls
            w = HEAD_W.get(head, 1.0)
            loss += w * float(-np.sum(tgt * np.log(prob + 1e-12)) / mask.sum())
            dl = w * (prob - tgt) / mask.sum()
            grads[f'W_{head}'] = a.T @ dl + wd * p[f'W_{head}']
            grads[f'b_{head}'] = dl.sum(0)
            douts[g][mask] += dl @ p[f'W_{head}'].T
        dh = np.zeros_like(h)
        grads['film_scale'] = np.zeros_like(p['film_scale'])
        grads['film_shift'] = np.zeros_like(p['film_shift'])
        for g in GROUPS:
            hg, pre, drop = acache[g]
            da = douts[g]
            if drop is not None:
                da = da * drop
            dpre = da * (pre > 0)
            grads[f'Wa_{g}'] = hg.T @ dpre + wd * p[f'Wa_{g}']
            grads[f'ba_{g}'] = dpre.sum(0)
            dhg = dpre @ p[f'Wa_{g}'].T
            if g == 'new':
                dh += dhg
            else:
                np.add.at(grads['film_scale'], domains, dhg * h)
                np.add.at(grads['film_shift'], domains, dhg)
                dh += dhg * (1 + p['film_scale'][domains])
        # trunk backprop (same as Model.loss_grads tail)
        from train_groundup import DC, DW, FILTERS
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
            dpre2 = dact * (pre > 0) * valid[:, :, None]
            grads[f'Wconv{k}'] = (win.reshape(B * T, -1).T @ dpre2.reshape(B * T, f)
                                  + wd * p[f'Wconv{k}'])
            grads[f'bconv{k}'] = dpre2.sum(axis=(0, 1))
            dwin = (dpre2.reshape(B * T, f) @ p[f'Wconv{k}'].T).reshape(B, T, -1)
            for i in range(k):
                dseq[:, i:i + T] += dwin[:, :, i * DW:(i + 1) * DW]
        grads['Ew'] = np.zeros_like(p['Ew'])
        np.add.at(grads['Ew'], c['word_ids'].ravel(), dseq.reshape(-1, DW))
        grads['Ew'][0] = 0
        return loss, grads

    def predict_domains(self, feats, domains, bs=1024):
        Xc, word_ids, lengths = feats
        outs = {h: [] for h in HEADS}
        for i in range(0, len(lengths), bs):
            h, _ = self.trunk(Xc[i:i + bs], word_ids[i:i + bs], lengths[i:i + bs])
            aouts, _ = self.head_inputs(h, domains[i:i + bs])
            for head in HEADS:
                outs[head].append(aouts[HEAD_GROUP[head]] @ self.p[f'W_{head}']
                                  + self.p[f'b_{head}'])
        return {h: np.concatenate(v) for h, v in outs.items()}


def evaluate21(model, rows, feats):
    # monkeypatch predict to domain-aware for evaluate()
    domains = np.array([r['domain'] for r in rows])
    orig = model.predict
    model.predict = lambda f, bs=1024: model.predict_domains(f, domains, bs)
    try:
        return evaluate(model, rows, feats)
    finally:
        model.predict = orig


def main():
    epochs, bs, lr = 6, 512, 3e-3
    splits = build_rows()
    train_rows, test_rows = splits['train'], splits['test']
    ag = [r for r in train_rows if r['domain'] == 2]
    train_rows = train_rows + ag * 3
    print('train', len(train_rows), 'test', len(test_rows), flush=True)
    model = Model21(seed=0)
    print('params', model.param_count(), flush=True)
    tr_f = featurize(train_rows); te_f = featurize(test_rows)
    tgt = targets_of(train_rows)
    domains = np.array([r['domain'] for r in train_rows])
    rng = np.random.default_rng(1)
    total = int(np.ceil(len(train_rows) / bs)) * epochs
    step, hist = 0, []
    for ep in range(epochs):
        t0 = time.time()
        perm = rng.permutation(len(train_rows))
        tot, nb = 0.0, 0
        for i in range(0, len(train_rows), bs):
            idx = perm[i:i + bs]
            lr_now = lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / total)))
            feats = (tr_f[0][idx], tr_f[1][idx], tr_f[2][idx])
            loss, grads = model.loss_grads(
                feats, {h: tgt[h][idx] for h in HEADS}, domains[idx], rng)
            model.adam(grads, lr_now)
            tot += loss; nb += 1; step += 1
        line = {'epoch': ep + 1, 'loss': round(tot / nb, 4),
                'sec': round(time.time() - t0, 1)}
        hist.append(line); print(json.dumps(line), flush=True)
    res_f = evaluate21(model, test_rows, te_f)
    deq, nbytes, payload = quantize(model)
    fp = model.p; model.p = deq
    res_q = evaluate21(model, test_rows, te_f)
    model.p = fp
    out = {'arch': 'v2.1 FiLM+adapters128, head weights agentic2/store1.5',
           'params': model.param_count(), 'int8_bytes': nbytes,
           'epochs': epochs, 'history': hist,
           'float_test': res_f, 'int8_test': res_q}
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(HERE, 'results_v21.json'), 'w'), indent=1)
    np.savez_compressed(os.path.join(HERE, 'model_v21_int8.npz'), **payload)
    print('npz_bytes', os.path.getsize(os.path.join(HERE, 'model_v21_int8.npz')))


if __name__ == '__main__':
    main()
