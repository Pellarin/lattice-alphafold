# Label noise: how the MSA network resists wrong structures in its training database.
# A fraction f of the known proteins (train and validation) gets a wrong structure: a conformation drawn uniformly
# from the 30,073 lattice conformations, fixed for the whole training (a database error). The corrupted sets are nested:
# the proteins corrupted at 10% are also corrupted at 25%, 50%, ... with the same wrong structure.
# The network is trained with the production recipe (af_model.train, MSA depth 1-16, fold-balanced, 6,000 steps, seed 0);
# the checkpoint is chosen on the validation set with the same noise. Every class is then scored against the true structures.
# Usage: python label_noise.py train 0.25      (trains work/model_noise25.pt)
#        python label_noise.py score 0.25      (writes work/noise/score_noise25.json; f = 0 scores work/model_msa.pt)
import os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import af_model as A

OUT = os.path.join(A.W, 'noise'); os.makedirs(OUT, exist_ok=True)
K = len(A.confs)
KNOWN = A.SPL['train'] + A.SPL['val']
_r = np.random.default_rng(12345)
ORDER = _r.permutation(len(KNOWN))                  # corruption order: the first f of it are corrupted
WRONG = _r.integers(0, K, len(KNOWN))               # the wrong conformation of each known protein, if corrupted

def noisy_sets(f):
    bad = set(ORDER[:round(f * len(KNOWN))].tolist()); tr, va, rec = [], [], {}
    for k, p in enumerate(KNOWN):
        q = p
        if k in bad:
            c = int(WRONG[k]); q = dict(p); q['coords'] = A.confs[c].copy(); q['fold'] = c; rec[p['seq']] = c
        (tr if p['split'] == 'train' else va).append(q)
    return tr, va, rec

tag = lambda f: 'msa' if f == 0 else f'noise{round(100 * f)}'

def train(f):
    tr, va, rec = noisy_sets(f)
    clean_val = A.SPL['val']; A.SPL['val'] = va        # af_model.train picks its checkpoint on SPL['val']
    try:
        A.train(tag(f), S=16, depth_aug=True, examples=tr)
    finally:
        A.SPL['val'] = clean_val

def score(f):
    tr, va, rec = noisy_sets(f)
    model = A.LatticeFold(); model.load_state_dict(torch.load(f'{A.W}/model_{tag(f)}.pt')); model.eval()
    out = {'f': f, 'n_corrupted': len(rec)}
    groups = {'train_clean': [p for p in A.SPL['train'] if p['seq'] not in rec],
              'train_corrupted': [p for p in A.SPL['train'] if p['seq'] in rec],
              'val': A.SPL['val'], 'homology': A.SPL['homology'], 'unknown': A.SPL['unknown']}
    for g, ps in groups.items():
        if not ps: continue
        m, res = A.evaluate(model, ps, 16)          # scored against the true structures
        out[g] = dict(n=len(ps), exact=m['exact'], rmsd=m['rmsd'], lddt=m['lddt'], plddt=m['plddt'])
        if g == 'train_corrupted':
            wrong = [dict(p, coords=A.confs[rec[p['seq']]].copy(), fold=rec[p['seq']]) for p in ps]
            m2, res2 = A.evaluate(model, wrong, 16)  # the same predictions, scored against the wrong label it was given
            true_hit = np.array([r['exact'] for r in res]); label_hit = np.array([r['exact'] for r in res2])
            out[g].update(memorised=float(label_hit.mean()), true_fold=float(true_hit.mean()),
                          neither=float((~true_hit & ~label_hit).mean()))
    # share of training steps spent on corrupted proteins under fold-balanced sampling (each label fold equally likely)
    from collections import Counter
    c = Counter(p['fold'] for p in tr); w = np.array([1.0 / c[p['fold']] for p in tr]); w /= w.sum()
    out['sampled_share_corrupted'] = float(sum(wi for wi, p in zip(w, tr) if p['seq'] in rec))
    json.dump(out, open(f'{OUT}/score_{tag(f)}.json', 'w'), indent=1)
    print(json.dumps(out), flush=True)


# ---- per-protein confidence (pLDDT, pTM, mean PAE) and what the prediction actually is ----
C_PAE = torch.cat([torch.tensor([0.125]), A.PAE_BINS[:-1] + 0.125, torch.tensor([4.0])])   # PAE class values, as in engine.js

@torch.no_grad()
def conf(f):
    tr, va, rec = noisy_sets(f)
    model = A.LatticeFold(); model.load_state_dict(torch.load(f'{A.W}/model_{tag(f)}.pt')); model.eval()
    train_folds = {p['fold'] for p in tr}          # the folds the network was shown as labels (wrong ones included)
    groups = {'train_clean': [p for p in A.SPL['train'] if p['seq'] not in rec],
              'train_corrupted': [p for p in A.SPL['train'] if p['seq'] in rec],
              'val': A.SPL['val'], 'homology': A.SPL['homology'], 'unknown': A.SPL['unknown']}
    out = {'f': f}
    for g, ps in groups.items():
        if not ps: continue
        rows = []
        for i in range(0, len(ps), 32):
            b = ps[i:i + 32]; tg, ms, rm, xn = A.batch(b, 16, train=False); o = model(tg, ms, rm, n_rec=3)
            pl = (o['plddt'].softmax(-1) * (torch.arange(10) + 0.5) / 10).sum(-1).mean(-1)
            pa = o['pae'].softmax(-1)
            ptm = ((pa / (1 + C_PAE ** 2)).sum(-1).mean(2)).max(1).values
            pae = (pa * C_PAE).sum(-1).mean((1, 2))
            ld = A.lddt(o['x'], xn).mean(-1)
            for q, p in enumerate(b):
                x = o['x'][q].numpy(); c, _ = A.snap(x)
                rows.append(dict(plddt=float(pl[q]), ptm=float(ptm[q]), pae=float(pae[q]), lddt=float(ld[q]),
                                 exact=bool(c == p['fold']), pred=int(c), in_train_folds=bool(c in train_folds),
                                 as_label=bool(c == rec.get(p['seq'], -1))))
        out[g] = rows
        auc = lambda s, ok: float((s[ok][:, None] > s[~ok][None]).mean() + 0.5 * (s[ok][:, None] == s[~ok][None]).mean()) if 0 < ok.sum() < len(ok) else float('nan')
        ok = np.array([r['exact'] for r in rows]); P_ = np.array([r['plddt'] for r in rows]); T_ = np.array([r['ptm'] for r in rows])
        print(f"f={f} {g:16s} n={len(rows):4d} exact {ok.mean():.3f} pLDDT {P_.mean():.3f} pTM {T_.mean():.3f} "
              f"lDDT(true) {np.mean([r['lddt'] for r in rows]):.3f} AUC(pLDDT) {auc(P_, ok):.2f} AUC(pTM) {auc(T_, ok):.2f} "
              f"predicted fold seen in training {np.mean([r['in_train_folds'] for r in rows]):.2f}", flush=True)
    json.dump(out, open(f'{OUT}/conf_{tag(f)}.json', 'w'))

if __name__ == '__main__':
    {'train': train, 'score': score, 'conf': conf}[sys.argv[1]](float(sys.argv[2]))
