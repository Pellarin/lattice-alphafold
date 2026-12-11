# Correctly folded proteins in the training, validation and test sets -> ../docs/split_summary.png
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

m = A.LatticeFold(); m.load_state_dict(torch.load(os.path.join(A.W, 'model_msa_pae_aug.pt'))); m.eval()
rows = []
for name, sp in [('Training', 'train'), ('Validation', 'val'), ('Test', 'test')]:
    _, r = A.evaluate(m, A.SPL[sp], 16, n_rec=3)
    ok = int(np.sum([x['exact'] for x in r]))
    rows.append((name, len(r), ok, len({p['fold'] for p in A.SPL[sp]})))
    print(name, len(r), 'proteins,', ok, 'correct')
rows.append(('All proteins', sum(r[1] for r in rows), sum(r[2] for r in rows), len({p['fold'] for p in A.P})))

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
ax.set_xlim(0, 2150); ax.set_xlabel('Proteins'); ax.tick_params(axis='y', length=0)
acc = {name: ok / n for name, n, ok, nf in rows}
ax.set_title(f"The network folds {100 * acc['Training']:.0f}% of training proteins and {100 * acc['Test']:.0f}% of test proteins, "
             'whose folds it never saw', loc='left')
ax.legend(handles=[Patch(color=c_ok, label='correctly folded'), Patch(color=c_all, label='wrong fold')],
          loc='center right', bbox_to_anchor=(1.0, 0.62), fontsize=8, frameon=False)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'docs', 'split_summary.png')
fig.savefig(out); print('saved', out)
