# Figure: how accuracy resists wrong training structures, and whether the network memorises them.
# Reads work/noise/score_*.json (written by label_noise.py score) and writes label_noise.png in the current folder.
import os, sys, json, glob
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

W = os.environ.get('AFDIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'work'))
S = sorted((json.load(open(f)) for f in glob.glob(f'{W}/noise/score_*.json')), key=lambda d: d['f'])
x = [100 * d['f'] for d in S]
GROUPS = [('train_clean', 'training, right label', '#08519c'), ('train_corrupted', 'training, wrong label', '#c0392b'),
          ('val', 'validation', '#6baed6'), ('homology', 'homology', '#e6a23c'), ('unknown', 'unknown', '#2ca25f')]

plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 400, 'savefig.dpi': 400, 'savefig.bbox': 'tight', 'pdf.fonttype': 42})
fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.0))

for k, lab, c in GROUPS:
    xs = [100 * d['f'] for d in S if k in d]; ys = [d[k]['exact'] for d in S if k in d]
    axs[0].plot(xs, ys, 'o-', ms=3, color=c, label=lab)
axs[0].set_xlabel('Wrong structures in the database (%)'); axs[0].set_ylabel('Right fold predicted')
axs[0].set_ylim(0, 1.05); axs[0].legend(loc='lower left', frameon=False)
axs[0].set_title('Accuracy collapses near 50%', pad=14)

for key, lab, c in (('true_fold', 'true fold', '#08519c'), ('memorised', 'the wrong structure it was given', '#c0392b'),
                    ('neither', 'neither', '0.6')):
    xs = [100 * d['f'] for d in S if 'train_corrupted' in d and key in d['train_corrupted']]
    ys = [d['train_corrupted'][key] for d in S if 'train_corrupted' in d and key in d['train_corrupted']]
    axs[1].plot(xs, ys, 'o-', ms=3, color=c, label=lab)
axs[1].set_xlabel('Wrong structures in the database (%)'); axs[1].set_ylabel('Share of corrupted proteins')
axs[1].set_ylim(-0.03, 1.12); axs[1].legend(loc='center left', frameon=False)
axs[1].set_title('Memorisation only past 50%', pad=14)

for k, lab, c in (('train_clean', 'training, right label', '#08519c'), ('train_corrupted', 'training, wrong label', '#c0392b'),
                  ('unknown', 'unknown', '#2ca25f')):
    xs = [100 * d['f'] for d in S if k in d]; ys = [d[k]['plddt'] for d in S if k in d]
    axs[2].plot(xs, ys, 'o-', ms=3, color=c, label=lab)
axs[2].set_xlabel('Wrong structures in the database (%)'); axs[2].set_ylabel('mean pLDDT')
axs[2].legend(loc='upper right', frameon=False); axs[2].set_title('Confidence stays high', pad=14)
axs[2].set_ylim(0.73, 1.00)

for ax, l in zip(axs, 'abc'):
    ax.margins(0.04); ax.text(-0.22, 1.10, l, transform=ax.transAxes, fontweight='bold', fontsize=10)
fig.tight_layout()
# Methods:
# 1. Lattice universe of 4,096 proteins; 1,978 fold. The known set (791) is split into 711 training and 80 validation proteins.
# 2. A fraction f of the known proteins is given a wrong structure: a conformation drawn uniformly from the 30,073 lattice
#    conformations, fixed for the whole training. The corrupted sets are nested across f.
# 3. One MSA network per f, production recipe: 6,000 steps, MSA depth 1-16, fold-balanced sampling, seed 0; the kept
#    checkpoint is the best on the validation set, which carries the same noise.
# 4. Every group is scored against the true structures (exact lattice conformation after rotation and translation).
#    b also scores the corrupted training proteins against the wrong structure each was given (memorisation).
fig.savefig('label_noise.png')
print('saved label_noise.png')
rows = [('noise %',) + tuple(g[1] for g in GROUPS) + ('memorised', 'sampled share corrupted')]
for d in S:
    rows.append((f"{100 * d['f']:.0f}",) + tuple(f"{d[k]['exact']:.3f}" if k in d else '-' for k, _, _ in GROUPS)
                + (f"{d['train_corrupted']['memorised']:.3f}" if 'train_corrupted' in d and 'memorised' in d['train_corrupted'] else '-',
                   f"{d.get('sampled_share_corrupted', float('nan')):.3f}"))
print('\n'.join('  '.join(f'{c:>24s}' for c in r) for r in rows))
