# The sequences that do not fold: every sequence placed by its ground-state energy and by how many conformations it populates at
# T = 0.3 (from landscape.js), with three examples drawn: a disordered sequence, a two-state switch and one fold with a floppy end.
# Writes docs/nonfolding.png. Needs <work>/landscape_T0.3.json (node landscape.js /tmp/x 0.3, then copy /tmp/x/landscape.json there) and node for spectrum.js.
import json, os, subprocess, tempfile, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
here = os.path.dirname(os.path.abspath(__file__)); W = os.environ.get('AFDIR', os.path.join(here, 'work')); T = 0.3
R = json.load(open(os.path.join(W, 'landscape_T0.3.json')))
EX = [('ABBBABBBAABA', 'disordered', '#E24B4A', (-14, -22)), ('ABBBAAAABBAB', 'two-state switch', '#D98A00', (-20, 48)),
      ('BBAAABAABAAB', 'one fold, floppy end', '#1240e0', (-10, 34))]
def spec(seq, extra=()):
    f = tempfile.NamedTemporaryFile(suffix='.json', delete=False).name
    subprocess.run(['node', os.path.join(here, 'spectrum.js'), seq, f] + [str(c) for c in extra], check=True); d = json.load(open(f)); os.unlink(f); return d
def fit(a, b):
    a = np.array(a, float); b = np.array(b, float); A0, B0 = a - a.mean(0), b - b.mean(0)
    t = np.arctan2((A0[:, 0] * B0[:, 1] - A0[:, 1] * B0[:, 0]).sum(), (A0 * B0).sum()); Rm = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return A0 @ Rm.T + b.mean(0)
ens = {}
for s, *_ in EX:
    d = spec(s); en = np.array(d['en']); p = np.exp(-(en - d['e']) / T); p /= p.sum(); top = np.argsort(-p)[:30]
    d2 = spec(s, top); ens[s] = [(np.array(d2['xy'][str(k)], float), p[k]) for k in top]
    r = next(r for r in R if r['seq'] == s)
    print(f"{s}: gap {d['gap']:.3f}, E_min {d['e']:.2f}, effective conformations {r['neff']}, mean RMSD to ground {r['rmsd']}, top populations {np.round(np.sort(p)[::-1][:4], 3)}")
plt.rcParams.update({'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False})
fig = plt.figure(figsize=(7.4, 5.8)); gs = fig.add_gridspec(2, 3, height_ratios=[1.2, 1], hspace=0.55, wspace=0.28)
ax = fig.add_subplot(gs[0, :]); P = [r for r in R if r['gap'] >= 0.3]; Nf = [r for r in R if r['gap'] < 0.3]
ax.scatter([r['emin'] for r in Nf], [r['neff'] for r in Nf], s=4, lw=0, alpha=0.45, color='#9aa0b0', label=f'non-folding proteins, gap < 0.3 ({len(Nf):,})')
ax.scatter([r['emin'] for r in P], [r['neff'] for r in P], s=4, lw=0, alpha=0.45, color='#1D9E75', label=f'folding proteins ({len(P):,})')
for s, lab, c, off in EX:
    r = next(r for r in R if r['seq'] == s); ax.scatter(r['emin'], r['neff'], s=60, facecolors='none', edgecolors=c, lw=1.6, zorder=3)
    ax.annotate(f'{s}, {lab}', xy=(r['emin'], r['neff']), xytext=off, textcoords='offset points', fontsize=7.5, color=c, ha='right',
                arrowprops=dict(arrowstyle='-', color=c, lw=0.6))
ax.set_yscale('log'); ax.set_ylim(0.8, 1500); ax.set_xlabel('ground-state energy $E_{min}$'); ax.set_ylabel('effective number of\nconformations at T = 0.3')
ax.legend(fontsize=7.5, frameon=False, loc='upper left', markerscale=3)
ax.set_title('All 4,096 proteins: depth of the ground state against how many conformations are populated', loc='left', fontsize=8.5)
for k, (s, lab, c, _) in enumerate(EX):
    a = fig.add_subplot(gs[1, k]); confs = ens[s]; g = confs[0][0]; c0 = g.mean(0)
    if lab == 'two-state switch':
        for j, (X, w) in enumerate(confs[:2]):
            Y = X - X.mean(0) + c0 + np.array([j * 4.6 - 2.3, 0]); a.plot(Y[:, 0], Y[:, 1], '-', color=c, lw=2.4)
            a.scatter(*Y[0], s=40, facecolors='none', edgecolors='k', lw=0.8, zorder=3)
            a.text(Y[:, 0].mean(), Y[:, 1].min() - 1.0, f'population {w:.2f}', ha='center', fontsize=7, color=c)
        h = 4.6; sub = 'the two states'
    else:
        for X, w in confs[::-1]:
            Y = fit(X, g); a.plot(Y[:, 0], Y[:, 1], '-', color=c, lw=0.4 + 3.0 * w / confs[0][1], alpha=min(1, 0.15 + 0.85 * w / confs[0][1]))
        a.scatter(*g[0], s=40, facecolors='none', edgecolors='k', lw=0.8, zorder=3); h = 3.4
        pp = sorted([w for _, w in confs], reverse=True); sub = f'30 most populated\n(top two {pp[0]:.2f}, {pp[1]:.2f})'
    a.set_aspect('equal'); a.axis('off'); a.set_xlim(c0[0] - h, c0[0] + h); a.set_ylim(c0[1] - h, c0[1] + h)
    a.set_title(f'{s}: {lab}\n{sub}', fontsize=7.5, loc='left', color=c)
fig.text(0.01, 0.005, 'Bottom: conformations at T = 0.3, line thickness ∝ population; ring: residue 1.', fontsize=7, color='#5b6070')
fig.savefig(os.path.join(here, '..', 'docs', 'nonfolding.png'), dpi=200)
