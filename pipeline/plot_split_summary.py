# Correctly folded proteins in each group of the 40/30/30 universe -> ../docs/split_summary.png
# Prediction with the MSA network (msa_pae_aug), 16 MSA rows, 3 recycles. A prediction is correct when its closest
# lattice conformation (rotation and translation, no reflection) is the native fold.
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch
import af_model as A

m = A.LatticeFold(); m.load_state_dict(torch.load(os.path.join(A.W, 'model_msa.pt'))); m.eval()
rows = []
for name, sp in [('Known: training', 'train'), ('Known: validation', 'val'), ('Homology group', 'homology'), ('Unknown group', 'unknown')]:
    _, r = A.evaluate(m, A.SPL[sp], 16, n_rec=3)
    ok = int(np.sum([x['exact'] for x in r]))
    rows.append((name, len(r), ok, len({p['fold'] for p in A.SPL[sp]})))
    print(name, len(r), 'proteins,', ok, 'correct')
rows.append(('Not known (60%)', rows[2][1] + rows[3][1], rows[2][2] + rows[3][2], len({p['fold'] for p in A.SPL['homology'] + A.SPL['unknown']})))

plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight'})
fig, ax = plt.subplots(figsize=(7.2, 2.4))
y = list(range(len(rows)))[::-1]
c_ok, c_all = '#1D9E75', '#DCDDD8'
for yi, (name, n, ok, nf) in zip(y, rows):
    ax.barh(yi, n, color=c_all, height=0.62)
    ax.barh(yi, ok, color=c_ok, height=0.62)
    ax.text(n + 25, yi, f'{ok:,} of {n:,} correct ({100 * ok / n:.0f}%)', va='center', fontsize=8)
ax.set_yticks(y, [f'{name}\n{nf} folds' for name, n, ok, nf in rows])
ax.set_xlim(0, 1400); ax.set_xlabel('Proteins'); ax.tick_params(axis='y', length=0)
acc = {name: ok / n for name, n, ok, nf in rows}
ax.set_title(f"Trained on {rows[0][1]} known structures, the network folds {100 * acc['Not known (60%)']:.0f}% of the proteins whose structure is not known",
             loc='left')
ax.legend(handles=[Patch(color=c_ok, label='correctly folded'), Patch(color=c_all, label='wrong fold')],
          loc='center right', bbox_to_anchor=(1.0, 0.62), fontsize=8, frameon=False)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'docs', 'split_summary.png')
fig.savefig(out); print('saved', out)
