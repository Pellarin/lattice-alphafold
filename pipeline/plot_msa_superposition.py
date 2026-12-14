# The ground-state fold of every sequence in the query's MSA, superposed on the query's fold (best rotation and translation,
# no reflection). Needs work/all_sequences.json (melting.js) and the training data. Writes docs/msa_superposition.png.
import json, os, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
here = os.path.dirname(os.path.abspath(__file__)); W = os.environ.get('AFDIR', os.path.join(here, 'work'))
Q = sys.argv[1] if len(sys.argv) > 1 else 'BBAABABABBAA'; GAP = 0.3
ALL = {r['seq']: r for r in json.load(open(os.path.join(W, 'all_sequences.json')))}
prot = next(p for p in json.load(open(os.path.join(W, 'data_N12_d2.json')))['proteins'] if p['seq'] == Q)
msa, marg = prot['msa'], prot['msa_margin']

def superpose(a, b):                                 # rotate and translate a onto b; returns moved a and the RMSD
    a = np.asarray(a, float); b = np.asarray(b, float); ca, cb = a.mean(0), b.mean(0); A0, B0 = a - ca, b - cb
    A = (A0 * B0).sum(); B = (A0[:, 0] * B0[:, 1] - A0[:, 1] * B0[:, 0]).sum(); t = np.arctan2(B, A)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]); moved = A0 @ R.T + cb
    return moved, float(np.sqrt(((moved - b) ** 2).sum(1).mean()))

xq = np.asarray(ALL[Q]['xy'], float)
plt.rcParams.update({'font.size': 8})
n = len(msa); cols = 6; rows = -(-n // cols)
fig, axs = plt.subplots(rows, cols, figsize=(7.4, 1.42 * rows + 0.5))
for k, ax in enumerate(axs.flat):
    ax.set_aspect('equal'); ax.axis('off')
    if k >= n: continue
    s = msa[k]; r = ALL[s]; mv, rm = superpose(r['xy'], xq)
    ax.plot(xq[:, 0], xq[:, 1], '-', color='#c9ccd6', lw=4.5, solid_capstyle='round', zorder=1)
    col = '#D98A00' if k == 0 else ('#9aa0b0' if r['gap'] < GAP else '#1240e0')
    ax.plot(mv[:, 0], mv[:, 1], '-', color=col, lw=1.4, zorder=2)
    ax.scatter(mv[:, 0], mv[:, 1], s=10, color=['#3b3f6b' if c == 'B' else 'white' for c in s], edgecolors=col, lw=0.8, zorder=3)
    ax.scatter(mv[0, 0], mv[0, 1], s=55, facecolors='none', edgecolors=col, lw=1.1, zorder=3)
    lab = 'query' if k == 0 else f'μ {marg[k]:.2f} · RMSD {rm:.2f}'
    ax.set_title(f'{s}\n{lab}\n' + ('non-folding' if r['gap'] < GAP else f"Tm {r['tm']:.2f}"), fontsize=6.5, color=col if k else '#14141a', pad=2)
    allp = np.vstack([xq, mv]); c = allp.mean(0); h = max(np.ptp(allp, 0)) / 2 + 0.8
    ax.set_xlim(c[0] - h, c[0] + h); ax.set_ylim(c[1] - h, c[1] + h)
fig.suptitle(f'MSA of {Q}: each sequence\'s own ground-state fold, superposed on the query fold (thick grey line)\n'
             'blue: folding protein · grey: non-folding protein · ring: residue 1 · filled bead: B · μ: margin', fontsize=8, x=0.01, ha='left', y=0.998)
fig.subplots_adjust(left=0.01, right=0.99, top=0.87, bottom=0.01, wspace=0.08, hspace=0.55)
fig.savefig(os.path.join(here, '..', 'docs', 'msa_superposition.png'), dpi=200)
print('RMSD', [round(superpose(ALL[s]['xy'], xq)[1], 2) for s in msa])
