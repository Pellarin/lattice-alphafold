# Numbers for the Dataset page (only folding proteins have a structure): which experimental temperature the gap rule (gap >= 0.3) amounts to, and how
# confident the trained network is on sequences that do not fold. Needs work/all_sequences.json (melting.js),
# work/landscape_T0.3.json (landscape.js at T = 0.3), docs/db.json and work/model_msa.pt.
import json, os, numpy as np, torch, af_model as A
here = os.path.dirname(os.path.abspath(__file__)); torch.set_grad_enabled(False)
ALL = json.load(open(os.path.join(A.W, 'all_sequences.json'))); tm = np.array([r['tm'] for r in ALL]); prot = np.array([r['gap'] >= 0.3 for r in ALL])
Ts = np.linspace(0.05, 1.0, 951); agree = [((tm >= T) == prot).mean() for T in Ts]; k = int(np.argmax(agree))
print(f'temperature that best reproduces the gap rule: {Ts[k]:.2f} (agreement {agree[k]:.2f})')
k2 = int(np.argmin([abs((tm >= T).sum() - prot.sum()) for T in Ts])); print(f'temperature at which as many sequences are folded as there are proteins: {Ts[k2]:.2f}')
for T in (0.2, 0.3, 0.46):
    f = tm >= T; print(f'T = {T}: folded {f.sum()}, of which proteins {(f & prot).sum()}; proteins unfolded {(~f & prot).sum()}')
db = json.load(open(os.path.join(here, '..', 'docs', 'db.json')))['seqs']; L = A.L
seqs = [''.join('B' if (m >> i) & 1 else 'A' for i in range(L)) for m in range(2 ** L)]
land = {r['seq']: r for r in json.load(open(os.path.join(A.W, 'landscape_T0.3.json')))}
m = A.LatticeFold(); m.load_state_dict(torch.load(A.W + '/model_msa.pt')); m.eval()
tok = lambda s: [0 if ch == 'A' else 1 for ch in s]
items = [dict(seq=seqs[k], msa_tok=np.array([tok(s) for s in ([seqs[k]] + [seqs[j] for j in db[k]['msa']])[:64]], np.int64),
              coords=A.confs[db[k]['f']].astype(np.float32), fold=db[k]['f'], sp=db[k]['sp']) for k in range(2 ** L)]
out = []
for i in range(0, len(items), 64):
    b = items[i:i + 64]; tg, ms, rm, xn = A.batch(b, 16, train=False); o = m(tg, ms, rm, n_rec=3)
    pl = (o['plddt'].softmax(-1) * (torch.arange(10) + 0.5) / 10).sum(-1).mean(-1)
    for q, it in enumerate(b): out.append((it['sp'] > 0, float(pl[q]), A.snap(o['x'][q].numpy())[0] == it['fold'], land[it['seq']]))
P = np.array([o[0] for o in out]); pl = np.array([o[1] for o in out]); g = np.array([o[2] for o in out])
dis = np.array([(not o[0]) and o[3]['neff'] > 100 and o[3]['rmsd'] > 1.0 for o in out])
print(f'median pLDDT: proteins {np.median(pl[P]):.3f}, no stable fold {np.median(pl[~P]):.3f}; disordered ({dis.sum()}): min {pl[dis].min():.2f}')
print(f'AUC of pLDDT, protein against no stable fold: {(pl[P][:, None] > pl[~P][None]).mean():.2f}')
print(f'predicts the lowest-energy conformation: proteins {g[P].mean():.2f}, no stable fold {g[~P].mean():.2f}')
