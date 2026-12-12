# Figure for the Prediction box page: single and pair representations of the example after each pass (3 recycles).
# Writes docs/recycling.png and prints the numbers quoted on the page.
import os, sys, numpy as np, torch, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import af_model as A

SEQ = sys.argv[1] if len(sys.argv) > 1 else 'ABBABAAABABB'   # unknown group; right fold only after the third recycle
p = next(q for q in A.P if q['seq'] == SEQ)
m = A.LatticeFold(); m.load_state_dict(torch.load(A.W + '/model_msa.pt')); m.eval()
with torch.no_grad():
    tg, ms, rm, xn = A.batch([p], 16, train=False); recs = m(tg, ms, rm, n_rec=3, keep=True)['recs']
    SS = np.stack([m.single(r['m'][:, 0])[0].numpy() for r in recs])                       # single representation, L x 48
    Z = np.stack([r['z'][0].numpy() for r in recs])                                         # pair representation, L x L x 32
    PC = np.stack([m.dist(0.5 * (r['z'] + r['z'].transpose(1, 2)))[0].softmax(-1)[..., 0].numpy() for r in recs])
X = [r['traj'][-1][0].numpy() for r in recs]; xnat = xn[0].numpy(); L = A.L
rel = lambda a: np.array([np.linalg.norm(a[k] - a[k - 1]) / np.linalg.norm(a[k]) for k in range(1, len(a))])
Zf = Z.reshape(4, -1, Z.shape[-1]); flat = Zf.reshape(-1, Z.shape[-1]); mu = flat.mean(0)
U, sv, Vt = np.linalg.svd(flat - mu, full_matrices=False); pc = ((Zf - mu) @ Vt[0]).reshape(4, L, L); var1 = sv[0] ** 2 / (sv ** 2).sum()
dn = np.abs(xnat[:, None] - xnat[None]).sum(-1); nat = [(i, j) for i in range(L) for j in range(i + 2, L) if dn[i, j] == 1]
rmsds = [A.rmsd(x, xnat) for x in X]; exact = [A.snap(x)[0] == p['fold'] for x in X]
print('single change %', np.round(100 * rel(SS), 1), 'pair change %', np.round(100 * rel(Z), 1), 'PC1 variance', round(var1, 3))
print(SEQ, p['split'], 'msa rows', len(p['msa']), 'rmsd', np.round(rmsds, 3), 'exact', exact)
print('native contacts min P', [round(float(min(PC[k][i, j] for i, j in nat)), 3) for k in range(4)],
      'max non-native P', [round(float(max(PC[k][i, j] for i in range(L) for j in range(i + 2, L) if dn[i, j] != 1)), 3) for k in range(4)])

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
PCm = np.ma.masked_array(PC, mask=np.broadcast_to(np.abs(np.arange(L)[:, None] - np.arange(L)[None]) < 2, PC.shape))
gcm = plt.get_cmap('Greens').copy(); gcm.set_bad('#d9d9d9')
vs, vz = np.abs(SS).max(), np.abs(pc).max()
heads = [f'{SEQ}, unknown group. Single representation s (12 residues × 48 channels)' if p['split'] == 'unknown' else f'{SEQ}. Single representation s (12 residues × 48 channels)', f'Pair representation z, first principal component ({100 * var1:.0f}% of its variance)',
         'Pair read out as contacts: distogram P(d < 1.25), native contacts outlined, chain neighbours grey']
data = [(SS, 'RdBu_r', TwoSlopeNorm(0, -vs, vs), 'value'), (pc, 'PuOr_r', TwoSlopeNorm(0, -vz, vz), 'PC 1'), (PCm, gcm, None, 'P(contact)')]
fig = plt.figure(figsize=(7.2, 8.6)); sf = fig.subfigures(4, 1, height_ratios=[1.0, 1.15, 1.15, 1.1], hspace=0.02)
for row in range(3):
    f = sf[row]; f.suptitle(heads[row], x=0.06, y=0.99, ha='left', va='top', fontsize=9, fontweight='bold')
    bot, top = (0.2, 0.78) if row == 0 else (0.12, 0.86)
    axs = f.subplots(1, 4, gridspec_kw=dict(wspace=0.12, left=0.08, right=0.89, bottom=bot, top=top)); arr, cm, nm, lab = data[row]
    for r, a in enumerate(axs):
        im = a.imshow(arr[r], cmap=cm, aspect='auto' if row == 0 else 'equal', interpolation='nearest', **(dict(norm=nm) if nm else dict(vmin=0, vmax=1)))
        if row == 0: a.set_title(f'pass {r + 1}' + (', no recycling' if r == 0 else ''), fontsize=8); a.set_xticks([0, 47]); a.set_xticklabels(['1', '48'])
        else: a.set_xticks([0, L - 1]); a.set_xticklabels(['1', str(L)])
        a.set_yticks([0, L - 1]); a.set_yticklabels(['1', str(L)] if r == 0 else [])
        if row == 2:
            for i, j in nat:
                for u, v in [(i, j), (j, i)]: a.add_patch(plt.Rectangle((v - 0.5, u - 0.5), 1, 1, fill=False, ec='#D98A00', lw=1.4))
    axs[0].set_ylabel('residue' if row == 0 else 'residue i'); axs[0].set_xlabel('channel' if row == 0 else 'residue j')
    cb = f.colorbar(im, cax=f.add_axes([0.91, bot, 0.015, top - bot])); cb.set_label(lab); cb.ax.tick_params(labelsize=7)
d, e = sf[3].subplots(1, 2, gridspec_kw=dict(wspace=0.45, left=0.08, right=0.96, bottom=0.22, top=0.84)); k = np.arange(2, 5)
ys, yz = 100 * rel(SS), 100 * rel(Z)
d.plot(k, ys, 'o-', color='#1240e0'); d.plot(k, yz, 's-', color='#8a4fbf')
d.text(2.1, yz[0] + 1.2, 'pair z', color='#8a4fbf', va='bottom', fontsize=8); d.text(3.0, ys[1] - 2.5, 'single s', color='#1240e0', ha='center', va='top', fontsize=8)
d.set_xlim(1.8, 4.2); d.set_xticks(k); d.set_xticklabels(['1→2', '2→3', '3→4']); d.set_xlabel('between passes'); d.set_ylabel('change (%)')
d.set_ylim(0, max(32, yz.max() * 1.15)); d.set_title('How much each representation still changes', fontsize=8)
e.plot(np.arange(1, 5), rmsds, '-', color='#9aa0b0', zorder=1)
for k_, (r_, x_) in enumerate(zip(rmsds, exact)):
    e.scatter(k_ + 1, r_, s=42, zorder=2, color='#1D9E75' if x_ else 'white', edgecolors='#1D9E75' if x_ else '#E24B4A', linewidths=1.6)
e.text(0.97, 0.95, '● right fold   ○ wrong fold', transform=e.transAxes, ha='right', va='top', fontsize=7, color='#5b6070')
e.set_xticks(np.arange(1, 5)); e.set_xlabel('pass'); e.set_xlim(0.8, 4.2)
e.set_ylabel('RMSD to native'); e.set_ylim(0, max(rmsds) * 1.35); e.set_title(f'Predicted structure of {SEQ} after each pass', fontsize=8)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'docs', 'recycling.png'), dpi=200)
