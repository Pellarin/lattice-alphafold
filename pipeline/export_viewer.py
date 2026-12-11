# Step 2 data: evaluate both trained networks on the unknown group (sequence only, never trained on) and export their
# internals (viewer.json). Uses the same two networks as the playground: msa and single.
import json, numpy as np, torch, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import af_model as A
from af_model import L, SPL, batch, snap, rmsd, confs

def load(tag):
    m = A.LatticeFold(); m.load_state_dict(torch.load(A.W + f'/model_{tag}.pt')); m.eval(); return m
mA, mB = load('msa'), load('single')
test = SPL['unknown']  # the proteins whose structures are not known
sumA, resA = A.evaluate(mA, test, 16); sumB, resB = A.evaluate(mB, test, 1)
homA, _ = A.evaluate(mA, SPL['homology'], 16); homB, _ = A.evaluate(mB, SPL['homology'], 1)
# effect of recycling (MSA model)
rec = {r: A.evaluate(mA, test, 16, n_rec=r)[0] for r in [0, 1, 2, 3]}
# effect of MSA depth at inference (MSA model)
depth = {S: A.evaluate(mA, test, S)[0] for S in [1, 2, 4, 8, 16, 32]}
# homology baseline: fold of the training protein with the closest sequence (Hamming)
trs = np.array([p['msa_tok'][0] for p in SPL['train']]); hom = []
for p in test:
    d = (trs != p['msa_tok'][0]).sum(1); j = int(np.argmin(d)); c = SPL['train'][j]['fold']
    hom.append({'exact': c == p['fold'], 'rmsd': rmsd(confs[c], np.array(p['coords'], np.float32))})
homS = {k: float(np.mean([h[k] for h in hom])) for k in ['exact', 'rmsd']}
print('unknown group, MSA model', {k: round(v, 3) for k, v in sumA.items()})
print('unknown group, single-seq', {k: round(v, 3) for k, v in sumB.items()})
print('homology baseline', {k: round(v, 3) for k, v in homS.items()})
print('recycles', {r: round(v['exact'], 3) for r, v in rec.items()}, 'depth', {S: round(v['exact'], 3) for S, v in depth.items()})

def kab(x, ref):  # rotate+translate x onto ref (no reflection)
    a = x - x.mean(0); b = ref - ref.mean(0); A_ = (a * b).sum(); B_ = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(); th = np.arctan2(B_, A_)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); return (a @ R.T + ref.mean(0))
def pca3(X):  # rows -> 3 components scaled to 0..1
    X = X - X.mean(0); U, S_, Vt = np.linalg.svd(X, full_matrices=False); Y = X @ Vt[:3].T
    lo, hi = Y.min(0), Y.max(0); return ((Y - lo) / np.maximum(hi - lo, 1e-9)).round(3).tolist()
def cov_map(msa):
    X = np.array([[c == 'B' for c in s] for s in msa], float)
    if len(X) < 3: return np.zeros((L, L)).tolist()
    f = np.abs(np.cov(X.T)); np.fill_diagonal(f, 0); f = f - f.mean(0)[:, None] * f.mean(0)[None, :] / max(f.mean(), 1e-9); f = np.clip(f, 0, None)
    return (f / max(f.max(), 1e-9)).round(3).tolist()
r3 = lambda a: np.round(np.asarray(a, float), 3).tolist()

# pick viewer examples: correct and failed, varied MSA depth
idx = list(range(len(test))); rngx = np.random.default_rng(3); rngx.shuffle(idx)
good = [i for i in idx if resA[i]['exact']][:20]; bad = [i for i in idx if not resA[i]['exact']][:12]
ex = []; pae_all, ae_all = [], []
with torch.no_grad():
    for i in sorted(good + bad):
        p = test[i]; tg, ms, rm, xn = batch([p], 16, train=False); out = mA(tg, ms, rm, n_rec=3, keep=True); xnat = xn[0].numpy()
        recs = []
        for r in out['recs']:
            z = r['z'][0].numpy(); recs.append({'traj': [r3(kab(t[0].numpy(), xnat)) for t in r['traj']], 'x': r3(kab(r['traj'][-1][0].numpy(), xnat)),
                     'zrgb': pca3(z.reshape(L * L, -1)), 'srgb': pca3(r['s'][0].numpy()), 'm0rgb': pca3(r['m'][0, 0].numpy()),
                     'row': r3(r['row'][0].mean((0, 1)).numpy()), 'ipa': r3(r['ipa'][0].mean(-1).numpy())})
        pc = out['dist'][0].softmax(-1); bins = torch.cat([torch.tensor([1.0]), (A.BINS[:-1] + A.BINS[1:]) / 2, torch.tensor([10.0])])
        c, _ = snap(out['x'][0].numpy()); oB = mB(*batch([p], 1, train=False)[:3], n_rec=3); cB, _ = snap(oB['x'][0].numpy())
        pl = (out['plddt'][0].softmax(-1) * (torch.arange(10) + 0.5) / 10).sum(-1).numpy()
        cen = torch.cat([torch.tensor([0.125]), A.PAE_BINS[:-1] + 0.125, torch.tensor([4.0])]); R_, t_ = out['traj'][-1]
        pae = (out['pae'][0].softmax(-1) * cen).sum(-1).numpy(); ae = A.aligned_error(R_, t_, xn)[0].numpy()
        pae_all.append(pae.ravel()); ae_all.append(ae.ravel())
        ex.append({'seq': p['seq'], 'depth': len(p['msa']), 'msa': p['msa'][:16], 'native': p['coords'], 'gap': p['gap'], 'recs': recs,
                   'pcontact': r3(pc[..., 0].numpy()), 'edist': r3((pc * bins).sum(-1).numpy()), 'cov': cov_map(p['msa'][:64]),
                   'plddt': r3(pl), 'pae': r3(pae), 'ae': r3(ae), 'lddt': r3(A.lddt(out['x'][:1], xn[:1])[0].numpy()), 'snap': confs[c].astype(int).tolist(), 'exact': bool(c == p['fold']),
                   'rmsd': round(resA[i]['rmsd'], 3), 'single': {'x': r3(kab(oB['x'][0].numpy(), xnat)), 'snap': confs[cB].astype(int).tolist(), 'exact': bool(cB == p['fold']), 'rmsd': round(resB[i]['rmsd'], 3)}})
hist = {k: json.load(open(A.W + f'/hist_{k}.json')) for k in ['msa', 'single']}
# calibration of the PAE head over all unknown proteins
pe, te = [], []
with torch.no_grad():
    for i in range(0, len(test), 32):
        b = test[i:i + 32]; tg, ms, rm, xn = batch(b, 16, train=False); o = mA(tg, ms, rm, n_rec=3); R_, t_ = o['traj'][-1]
        cen = torch.cat([torch.tensor([0.125]), A.PAE_BINS[:-1] + 0.125, torch.tensor([4.0])])
        pe += (o['pae'].softmax(-1) * cen).sum(-1).ravel().tolist(); te += A.aligned_error(R_, t_, xn).ravel().tolist()
sumA['pae'] = float(np.mean(pe)); sumA['ae'] = float(np.mean(te)); sumA['pae_corr'] = float(np.corrcoef(pe, te)[0, 1])
print('PAE mean', round(sumA['pae'], 3), 'true aligned error', round(sumA['ae'], 3), 'corr', round(sumA['pae_corr'], 3))
outj = {'summary': {'msa': sumA, 'single': sumB, 'homology': homS, 'homology_group': {'msa': homA, 'single': homB}, 'recycles': rec, 'depth': depth,
                    'n': {k: len(v) for k, v in SPL.items()}, 'folds': {k: len({p['fold'] for p in v}) for k, v in SPL.items()}},
        'per_protein': {'msa': [{k: (bool(v) if k == 'exact' else round(v, 3)) for k, v in r.items()} for r in resA], 'single': [{'exact': bool(r['exact']), 'rmsd': round(r['rmsd'], 3)} for r in resB],
                        'depth': [len(p['msa']) for p in test], 'gap': [p['gap'] for p in test]},
        'hist': hist, 'examples': ex}
json.dump(outj, open(A.W + '/viewer.json', 'w'))
print('examples', len(ex), 'json kB', os.path.getsize(A.W + '/viewer.json') // 1024)
