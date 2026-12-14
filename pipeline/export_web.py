# Export trained weights for the browser (float32 blob + manifest), metrics on the unknown group with pLDDT/PAE calibration,
# and PyTorch reference outputs used to check the JavaScript forward pass.
import json, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import af_model as A
from af_model import L, SPL, batch, snap, rmsd, confs
out = os.path.join(A.W, 'web'); os.makedirs(out, exist_ok=True)
summary = {}
for tag, fname in [('msa', 'msa_pae'), ('single', 'single_pae')]:
    m = A.LatticeFold(); m.load_state_dict(torch.load(A.W + f'/model_{tag}.pt')); m.eval()
    sd = m.state_dict(); man = {}; parts = []; off = 0
    for k, v in sd.items():
        a = v.detach().numpy().astype(np.float32).ravel(); man[k] = [off, list(v.shape)]; parts.append(a); off += a.size
    np.concatenate(parts).tofile(out + f'/{fname}.bin'); json.dump(man, open(out + f'/{fname}.json', 'w'))
    S = 16 if fname == 'msa_pae' else 1
    s, res = A.evaluate(m, SPL['unknown'], S); summary[fname] = s; s['tag'] = tag
    h, _ = A.evaluate(m, SPL['homology'], S); s['homology'] = h
    # calibration: predicted pLDDT and PAE against the true values, test set
    pl, tl, pe, te = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(SPL['unknown']), 32):
            b = SPL['unknown'][i:i + 32]; tg, ms, rm, xn = batch(b, S, train=False); o = m(tg, ms, rm, n_rec=3)
            pl += ((o['plddt'].softmax(-1) * (torch.arange(10) + 0.5) / 10).sum(-1)).ravel().tolist(); tl += A.lddt(o['x'], xn).ravel().tolist()
            cen = torch.cat([torch.tensor([0.125]), A.PAE_BINS[:-1] + 0.125, torch.tensor([4.0])]); R, t = o['traj'][-1]
            pe += (o['pae'].softmax(-1) * cen).sum(-1).ravel().tolist(); te += A.aligned_error(R, t, xn).ravel().tolist()
    summary[fname]['plddt_corr'] = float(np.corrcoef(pl, tl)[0, 1]); summary[fname]['pae_corr'] = float(np.corrcoef(pe, te)[0, 1])
    print(tag, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in summary[fname].items()}, 'weights', off, flush=True)
    if fname == 'msa_pae':  # reference outputs for the JS check
        refs = []
        with torch.no_grad():
            for p in SPL['unknown'][:4]:
                tg, ms, rm, xn = batch([p], 16, train=False); o = m(tg, ms, rm, n_rec=3, keep=True)
                refs.append({'tgt': tg[0].tolist(), 'msa': ms[0].tolist(), 'traj': [[t[0].tolist() for t in r['traj']] for r in o['recs']],
                             'plddt': ((o['plddt'][0].softmax(-1) * (torch.arange(10) + 0.5) / 10).sum(-1)).tolist(),
                             'pae0': o['pae'][0].softmax(-1)[0].tolist(), 'pc': o['dist'][0].softmax(-1)[..., 0].tolist()})
        json.dump(refs, open(out + '/refs.json', 'w'))
json.dump(summary, open(out + '/summary.json', 'w'))
# sequence database with the training split of each sequence (0 non-folding protein, 1 train, 2 val, 3 homology, 4 unknown)
db = json.load(open(A.W + '/db_N12.json')); code = {'train': 1, 'val': 2, 'homology': 3, 'unknown': 4}
spl = {p['seq']: code[p['split']] for p in A.P}
for mi, d in enumerate(db['seqs']):
    sq = ''.join('B' if (mi >> i) & 1 else 'A' for i in range(L)); d['sp'] = spl.get(sq, 0)
json.dump(db, open(out + '/db.json', 'w'))
print('db written', sum(d['sp'] > 0 for d in db['seqs']), 'proteins of', len(db['seqs']))
# calibration of the exported MSA network at different MSA depths (unknown group)
mm = A.LatticeFold(); mm.load_state_dict(torch.load(A.W + '/model_msa.pt')); mm.eval(); cal = []
with torch.no_grad():
    for S in [16, 8, 4, 2, 1]:
        ex, pl, tl = [], [], []
        for i in range(0, len(SPL['unknown']), 64):
            b = SPL['unknown'][i:i + 64]; tg, ms, rm, xn = batch(b, S, train=False); o = mm(tg, ms, rm, n_rec=3)
            pl += ((o['plddt'].softmax(-1) * (torch.arange(10) + 0.5) / 10).sum(-1).mean(-1)).tolist(); tl += A.lddt(o['x'], xn).mean(-1).tolist()
            ex += [snap(o['x'][q].numpy())[0] == p['fold'] for q, p in enumerate(b)]
        cal.append({'depth': S, 'exact': float(np.mean(ex)), 'plddt': float(np.mean(pl)), 'lddt': float(np.mean(tl))})
summary['calibration'] = cal; json.dump(summary, open(out + '/summary.json', 'w'))
print('calibration', [(c['depth'], round(c['exact'], 2), round(c['plddt'], 2), round(c['lddt'], 2)) for c in cal])
