# Figures for the Exact folding page (from melting.js): the running example's density of states and p_nat(T),
# and the histogram of the melting temperatures of all proteins of the universe.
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
ax.set_xlabel('melting temperature $T_m$ (energy units, $k_B = 1$)'); ax.set_ylabel('folding proteins')
ax.set_title(f'All {len(tm):,} folding proteins of the universe: where half the population is in the native fold', loc='left', fontsize=9)
ax.set_xlim(0, bins[-1])
fig.tight_layout(); fig.savefig(os.path.join(here, '..', 'docs', 'melting.png'), dpi=200)

# ---- the running example: density of states and native population against temperature (Exact folding page)
S = json.load(open(os.path.join(W, 'example_spectrum.json'))); en = np.array(S['en']); e0 = S['e']; dE = en - e0
second = np.sort(dE)[1]
def pnat(T): return 1.0 / np.exp(-dE[:, None] / np.atleast_1d(T)[None]).sum(0)
lo, hi = 0.005, 10.0
for _ in range(60):
    mid = np.sqrt(lo * hi); lo, hi = (mid, hi) if pnat(mid)[0] >= 0.5 else (lo, mid)
Tm = np.sqrt(lo * hi)
print('example', S['seq'], 'conformations', len(en), 'E native', round(e0, 3), 'gap', round(second, 3), 'exact T_m', round(Tm, 4),
      'conformations within 1 of native', int((dE <= 1).sum()) - 1, 'within 2', int((dE <= 2).sum()) - 1)
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.38, width_ratios=[1.2, 1]))
eb = np.arange(np.floor(en.min() * 4) / 4, en.max() + 0.25, 0.25)
a.hist(en, bins=eb, color='#9aa0b0', edgecolor='white', linewidth=0.4)
a.set_yscale('log'); a.set_ylim(0.7, 6000); a.set_xlim(e0 - 2.2, 18)
a.axvline(e0, color='#1240e0', lw=1.8); a.axvline(e0 + second, color='#D98A00', lw=1.4, ls='--')
yt = a.get_ylim()[1]
a.text(e0 - 0.3, 12, f'native fold {e0:.2f}', rotation=90, ha='right', va='bottom', color='#1240e0', fontsize=8)
a.text(e0 + second + 0.2, 12, f'second best: gap {second:.2f}', rotation=90, ha='left', va='bottom', color='#D98A00', fontsize=8)
a.set_xlabel('energy E(X | s)'); a.set_ylabel('conformations (log scale)')
a.set_title(f'Density of states of {S["seq"]} ({len(en):,} conformations)', loc='left', fontsize=9)
T = np.linspace(0.02, 1.5, 300); P = pnat(T)
b.plot(T, P, color='#1D9E75', lw=1.8)
b.axhline(0.5, color='#9aa0b0', lw=0.8, ls=':'); b.axvline(Tm, color='#14141a', lw=1.0, ls='--')
b.annotate(f'$T_m$ = {Tm:.2f}', xy=(Tm, 0.5), xytext=(Tm + 0.18, 0.72), fontsize=8, arrowprops=dict(arrowstyle='-', lw=0.8))
b.set_xlabel('temperature T'); b.set_ylabel('$p_{nat}(T)$'); b.set_ylim(0, 1.03); b.set_xlim(0, 1.5)
b.set_title('Population of the native fold', loc='left', fontsize=9)
fig.subplots_adjust(left=0.08, right=0.98, bottom=0.17, top=0.88)
fig.savefig(os.path.join(here, '..', 'docs', 'exact_folding.png'), dpi=200)
