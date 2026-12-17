# pTM under label noise, and why confidence rises again when the network memorises.
# Reads work/noise/conf_*.json (label_noise.py conf) and writes ptm_noise.png in the current folder.
import os, sys, json, glob
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

W = os.environ.get('AFDIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'work'))
S = sorted((json.load(open(f)) for f in glob.glob(f'{W}/noise/conf_*.json')), key=lambda d: d['f'])
x = [100 * d['f'] for d in S]
m = lambda d, g, k: float(np.mean([r[k] for r in d[g]])) if g in d else np.nan
GR = [('train_clean', 'training, right label', '#08519c'), ('train_corrupted', 'training, wrong label', '#c0392b'),
      ('val', 'validation', '#6baed6'), ('homology', 'homology', '#e6a23c'), ('unknown', 'unknown', '#2ca25f')]
# lDDT of the corrupted training proteins against the structure they were given (computed with label_noise, pasted here)
LAB = {10: 0.802, 25: 0.781, 50: 0.763, 75: 0.865, 90: 0.861}

plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 7.5,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 400, 'savefig.dpi': 400, 'savefig.bbox': 'tight', 'pdf.fonttype': 42})
fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.2))

for g, lab, c in GR:
    xs = [100 * d['f'] for d in S if g in d]; ys = [m(d, g, 'ptm') for d in S if g in d]
    axs[0].plot(xs, ys, 'o-', ms=3, color=c, label=lab)
axs[0].set_ylabel('pTM'); axs[0].set_title('pTM dips, then recovers', pad=14)
axs[0].legend(loc='lower left', frameon=False)

axs[1].plot(x, [m(d, 'unknown', 'ptm') for d in S], 'o-', ms=3, color='#6a51a3', label='pTM (claimed)')
axs[1].plot(x, [m(d, 'unknown', 'plddt') for d in S], 'o-', ms=3, color='#2171b5', label='pLDDT (claimed)')
axs[1].plot(x, [m(d, 'unknown', 'lddt') for d in S], 'o-', ms=3, color='k', label='true lDDT (real)')
axs[1].fill_between(x, [m(d, 'unknown', 'lddt') for d in S], [m(d, 'unknown', 'plddt') for d in S],
                    where=[m(d, 'unknown', 'plddt') > m(d, 'unknown', 'lddt') for d in S], color='#c0392b', alpha=0.15)
axs[1].text(62, 0.80, 'overconfident', fontsize=7.5, color='#c0392b')
axs[1].set_ylabel('score'); axs[1].set_title('Unknown: claim vs reality', pad=14)
axs[1].legend(loc='lower left', frameon=False)

xl = sorted(LAB); axs[2].plot(xl, [LAB[k] for k in xl], 'o-', ms=3, color='#c0392b', label='lDDT vs the label it was given')
axs[2].plot([100 * d['f'] for d in S if 'train_corrupted' in d], [m(d, 'train_corrupted', 'lddt') for d in S if 'train_corrupted' in d],
            'o-', ms=3, color='k', label='lDDT vs the true structure')
axs[2].plot([100 * d['f'] for d in S if 'train_corrupted' in d], [m(d, 'train_corrupted', 'plddt') for d in S if 'train_corrupted' in d],
            'o--', ms=3, color='#2171b5', label='pLDDT (claimed)')
axs[2].set_ylabel('score'); axs[2].set_title('Right about wrong labels', pad=14)
axs[2].legend(loc='lower left', frameon=False)

for ax, l in zip(axs, 'abc'):
    ax.set_xlabel('Wrong structures in the database (%)'); ax.margins(0.04)
    ax.text(-0.25, 1.12, l, transform=ax.transAxes, fontweight='bold', fontsize=10)
fig.tight_layout(w_pad=2.0)
# Methods:
# 1. One MSA network per noise level f (0 to 90% of the 791 known structures replaced by a random lattice conformation),
#    production recipe, 6,000 steps; the same networks as label_noise.png.
# 2. pTM = max over reference residues i of the mean over j of sum_k p_ijk / (1 + c_k^2) from the predicted-aligned-error head,
#    the same formula as the interactive pages; pLDDT is the mean of the per-residue confidence head.
# 3. true lDDT compares the prediction with the protein's true structure; in c the same predictions are also compared
#    with the wrong structure each corrupted protein was given during training.
fig.savefig('ptm_noise.png')
print('saved ptm_noise.png')
print(f"{'noise%':>7}" + ''.join(f"{g[1]:>24s}" for g in GR))
for d in S: print(f"{100 * d['f']:>7.0f}" + ''.join(f"{m(d, g[0], 'ptm'):>24.3f}" for g in GR))
