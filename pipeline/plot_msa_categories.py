# Figure for the MSA page: the running example's alignment, and where every other sequence of the universe stands
# (homologue in the MSA, protein that is not a homologue, sequence with no stable fold) by melting temperature and by the RMSD
# of its own ground state to the query's fold. Needs work/all_sequences.json (melting.js) and the training data.
import json, os, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
here = os.path.dirname(os.path.abspath(__file__)); W = os.environ.get('AFDIR', os.path.join(here, 'work'))
Q = 'BBAABABABBAA'; GAP = 0.3
ALL = {r['seq']: r for r in json.load(open(os.path.join(W, 'all_sequences.json')))}
prot = next(p for p in json.load(open(os.path.join(W, 'data_N12_d2.json')))['proteins'] if p['seq'] == Q)
msa, marg = prot['msa'], prot['msa_margin']

def rmsd(a, b):                                     # best rotation and translation, no reflection (2D closed form)
    a = np.asarray(a, float); b = np.asarray(b, float); a = a - a.mean(0); b = b - b.mean(0)
    A = (a * b).sum(); B = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()
    return float(np.sqrt(max(0.0, ((a ** 2).sum() + (b ** 2).sum() - 2 * np.hypot(A, B)) / len(a))))

xq = ALL[Q]['xy']; inmsa = set(msa)
for r in ALL.values():
    r['rmsd'] = rmsd(r['xy'], xq)
    r['cat'] = 'query' if r['seq'] == Q else 'homologue' if r['seq'] in inmsa else 'protein' if r['gap'] >= GAP else 'nofold'
cats = {'homologue': ('homologues in the MSA', '#1240e0'), 'protein': ('other folding proteins (not homologues)', '#1D9E75'),
        'nofold': ('non-folding proteins (gap < 0.3)', '#b0b4c0')}
for c, (lab, _) in cats.items():
    rr = [r for r in ALL.values() if r['cat'] == c]
    print(f"{lab}: {len(rr)}, same fold {sum(r['rmsd'] < 1e-6 for r in rr)}, median RMSD {np.median([r['rmsd'] for r in rr]):.2f}, "
          f"median T_m {np.median([r['tm'] for r in rr]):.2f}, proteins {sum(r['gap'] >= GAP for r in rr)}")
print('query T_m', ALL[Q]['tm'], 'msa rows', len(msa))

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig = plt.figure(figsize=(7.4, 5.0))
a = fig.add_axes([0.0, 0.02, 0.52, 0.88]); b = fig.add_axes([0.62, 0.34, 0.36, 0.56])
# (a) the alignment, one row per sequence, with what each row is
n = len(msa); colA, colB = '#e9edf5', '#3b3f6b'
for k, s in enumerate(msa):
    for i, ch in enumerate(s):
        same = ch == Q[i]
        a.add_patch(plt.Rectangle((i, n - 1 - k), 0.94, 0.9, color=colB if ch == 'B' else colA, alpha=1 if (same or k == 0) else 1))
        a.text(i + 0.47, n - 1 - k + 0.45, ch, ha='center', va='center', fontsize=6.5, color='white' if ch == 'B' else '#3b3f6b',
               fontweight='bold' if (k > 0 and not same) else 'normal')
        if k > 0 and not same: a.add_patch(plt.Rectangle((i, n - 1 - k), 0.94, 0.9, fill=False, ec='#E24B4A', lw=1.1))
    r = ALL[s]; fold_txt = 'non-folding' if r['gap'] < GAP else f"Tm {r['tm']:.2f}"
    a.text(13.9, n - 1 - k + 0.45, f"{marg[k]:.2f}", va='center', ha='right', fontsize=7)
    a.text(16.6, n - 1 - k + 0.45, f"{r['rmsd']:.2f}", va='center', ha='right', fontsize=7)
    a.text(17.4, n - 1 - k + 0.45, fold_txt, va='center', fontsize=7, color='#8a8fa0' if r['gap'] < GAP else '#14141a')
for x_, t_, h_ in [(13.9, 'margin', 'right'), (16.6, 'RMSD', 'right'), (17.4, 'stability', 'left')]: a.text(x_, n + 0.2, t_, fontsize=7, fontweight='bold', ha=h_)
a.text(-0.3, n - 1 + 0.45, 'query', ha='right', va='center', fontsize=7, fontweight='bold')
a.set_xlim(-2.9, 21.5); a.set_ylim(-0.3, n + 1.2); a.axis('off')
a.set_title(f'MSA of {Q} ({n} rows)\nletters that differ from the query boxed in red', loc='left', fontsize=9, x=0.03)
# (b) every sequence of the universe
for c in ['nofold', 'protein', 'homologue']:
    rr = [r for r in ALL.values() if r['cat'] == c]; lab, col = cats[c]
    b.scatter([r['rmsd'] for r in rr], [r['tm'] for r in rr], s=9 if c == 'homologue' else 4, color=col,
              alpha=0.9 if c == 'homologue' else 0.35, lw=0, label=f'{lab}: {len(rr)}', zorder=3 if c == 'homologue' else 1)
b.scatter([0], [ALL[Q]['tm']], marker='*', s=90, color='#D98A00', edgecolors='k', lw=0.5, zorder=4, label=f'query (Tm {ALL[Q]["tm"]:.2f})')
b.set_xlabel('RMSD of its ground state to the query fold'); b.set_ylabel('melting temperature $T_m$')
b.set_title('All 4,096 proteins of the universe,\nby stability and by fold', loc='left', fontsize=9); b.set_xlim(-0.08, None); b.set_ylim(0, None)
lg = b.legend(fontsize=7, frameon=False, loc='upper left', bbox_to_anchor=(-0.25, -0.2), markerscale=1.0, handletextpad=0.3, ncol=1)
for h in lg.legend_handles[:3]: h.set_sizes([16]); h.set_alpha(0.9)
fig.savefig(os.path.join(here, '..', 'docs', 'msa_categories.png'), dpi=200)
