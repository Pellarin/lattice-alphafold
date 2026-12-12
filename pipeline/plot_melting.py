# Histogram of the melting temperatures of all proteins of the universe (from melting.js), for the Hidden physics page.
import json, os, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
here = os.path.dirname(os.path.abspath(__file__))
W = os.environ.get('AFDIR', os.path.join(here, 'work'))
R = json.load(open(os.path.join(W, 'melting.json'))); tm = np.array([r['tm'] for r in R])
EX = 'BBAABABABBAA'; tex = next(r['tm'] for r in R if r['seq'] == EX)
q1, med, q3 = np.percentile(tm, [25, 50, 75])
print('proteins', len(tm), 'min', tm.min(), 'q1', round(q1, 3), 'median', round(med, 3), 'q3', round(q3, 3), 'max', tm.max(), 'example', tex,
      'share above 1', round(float((tm > 1).mean()), 3))

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(figsize=(6.4, 2.9))
bins = np.arange(0, tm.max() + 0.04, 0.04)
ax.hist(tm, bins=bins, color='#1D9E75', edgecolor='white', linewidth=0.5)
ax.set_ylim(0, ax.get_ylim()[1] * 1.08); top = ax.get_ylim()[1]
ax.axvspan(q1, q3, color='#9aa0b0', alpha=0.25, lw=0, zorder=0)
ax.axvline(med, color='#14141a', lw=1.2, ls='--')
ax.axvline(tex, color='#1240e0', lw=1.8)
ax.annotate(f'median {med:.2f}; quartiles {q1:.2f}–{q3:.2f} (grey band)', xy=(med, top * 0.93), xytext=(0.78, top * 0.86),
            fontsize=8, va='center', arrowprops=dict(arrowstyle='-', color='#14141a', lw=0.8))
ax.annotate(f'running example {EX}: {tex:.2f}', xy=(tex, top * 0.62), xytext=(0.78, top * 0.62),
            fontsize=8, va='center', color='#1240e0', arrowprops=dict(arrowstyle='-', color='#1240e0', lw=0.8))
ax.set_xlabel('melting temperature $T_m$ (energy units, $k_B = 1$)'); ax.set_ylabel('proteins')
ax.set_title(f'All {len(tm):,} proteins of the universe: where half the population is in the native fold', loc='left', fontsize=9)
ax.set_xlim(0, bins[-1])
fig.tight_layout(); fig.savefig(os.path.join(here, '..', 'docs', 'melting.png'), dpi=200)
