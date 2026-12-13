# Why predictions fail, for the Hidden truth page. Regenerates four figures in docs/ and prints every number quoted there.
#   failure_near_miss.png   AAAABABABAAB: right contacts, residue 12 misplaced (second-lowest conformation)
#   failure_complete.png    ABABBAABBABB: right contacts, wrong shape
#   failure_pieces.png      ABABBAABBABB: prediction superposed on the native as 1-3 rigid pieces (Bayesian, sigma integrated out)
#   failure_mirror.png      ABABBAABBABB: residues 3-12 are the exact mirror image of the native
# Needs work/model_msa.pt, work/model_single.pt, work/melting.json (melting.js) and node for spectrum.js.
import json, math, os, subprocess, itertools, tempfile, numpy as np, torch, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import af_model as A
here = os.path.dirname(os.path.abspath(__file__)); DOCS = os.path.join(here, '..', 'docs')
torch.set_grad_enabled(False)
NEAR, FAIL = 'AAAABABABAAB', 'ABABBAABBABB'
m = A.LatticeFold(); m.load_state_dict(torch.load(A.W + '/model_msa.pt')); m.eval()
m1 = A.LatticeFold(); m1.load_state_dict(torch.load(A.W + '/model_single.pt')); m1.eval()
C = torch.cat([torch.tensor([0.125]), A.PAE_BINS[:-1] + 0.125, torch.tensor([4.0])])     # PAE class values, as in engine.js
TM = {r['seq']: r['tm'] for r in json.load(open(os.path.join(A.W, 'melting.json')))}
byseq = {p['seq']: p for p in A.P}
KEY = {tuple(map(tuple, A.confs[i].astype(int))): i for i in range(len(A.confs))}

def refl(X): X = np.array(X, float); X[:, 1] *= -1; return X
def superpose(a, b, sel=slice(None), reflect=False):          # a moved onto b, fitted on sel; rotation + translation
    a = refl(a) if reflect else np.array(a, float); b = np.asarray(b, float)
    ca, cb = a[sel].mean(0), b[sel].mean(0); A0, B0 = a[sel] - ca, b[sel] - cb
    t = math.atan2((A0[:, 0] * B0[:, 1] - A0[:, 1] * B0[:, 0]).sum(), (A0 * B0).sum())
    R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]); return (a - ca) @ R.T + cb
def rmsd(a, b, sel=slice(None), reflect=False):
    mv = superpose(a, b, sel, reflect); return float(np.sqrt(((mv[sel] - np.asarray(b, float)[sel]) ** 2).sum(1).mean()))
def contacts(X): X = np.asarray(X); return {(i + 1, j + 1) for i in range(12) for j in range(i + 2, 12) if np.abs(X[i] - X[j]).sum() == 1}
def turns(X):
    X = np.asarray(X, float); s = ''
    for i in range(1, 11):
        a, b = X[i] - X[i - 1], X[i + 1] - X[i]; cz = a[0] * b[1] - a[1] * b[0]; s += 'S' if cz == 0 else ('L' if cz > 0 else 'R')
    return s
def confidence(o, q=0):
    pl = (o['plddt'][q].softmax(-1) * (torch.arange(10) + 0.5) / 10).sum(-1); pa = o['pae'][q].softmax(-1)
    return float(pl.mean()), float(((pa / (1 + C ** 2)).sum(-1).mean(1)).max()), float((pa * C).sum(-1).mean())
def predict(model, p, depth=16, rows=None):
    q = dict(p)
    if rows is not None: q['msa'] = [p['msa'][i] for i in rows]
    tg, ms, rm, xn = A.batch([q], depth, train=False); o = model(tg, ms, rm, n_rec=3, keep=True)
    x = o['x'][0].numpy(); return x, A.snap(x)[0], o
def spectrum(seq, extra):
    f = tempfile.NamedTemporaryFile(suffix='.json', delete=False).name
    subprocess.run(['node', os.path.join(here, 'spectrum.js'), seq, f] + [str(c) for c in extra], check=True)
    d = json.load(open(f)); os.unlink(f); return d

# ---------------------------------------------------------------- the unknown group: right against wrong
rows = []
for i in range(0, len(A.SPL['unknown']), 32):
    b = A.SPL['unknown'][i:i + 32]; tg, ms, rm, xn = A.batch(b, 16, train=False); o = m(tg, ms, rm, n_rec=3)
    kf = None
    for q, p in enumerate(b):
        c = A.snap(o['x'][q].numpy())[0]; rows.append(dict(seq=p['seq'], ok=c == p['fold'], snap=c, fold=p['fold'], conf=confidence(o, q),
                                                         tm=TM[p['seq']], rows=len(p['msa'])))
trainfolds = {p['fold'] for p in A.SPL['train']}
ok = np.array([r['ok'] for r in rows]); print(f"unknown group: {ok.sum()} right, {(~ok).sum()} wrong")
med = lambda key, sel: float(np.median([key(r) for r, s in zip(rows, sel) if s]))
print('median T_m right/wrong', round(med(lambda r: r['tm'], ok), 2), round(med(lambda r: r['tm'], ~ok), 2),
      '| MSA rows', med(lambda r: r['rows'], ok), med(lambda r: r['rows'], ~ok),
      '| gap', round(med(lambda r: byseq[r['seq']]['gap'] if 'gap' in byseq[r['seq']] else 0, ok), 2),
      '| fold in training', round(float(np.mean([r['fold'] in trainfolds for r, s in zip(rows, ok) if s])), 2), round(float(np.mean([r['fold'] in trainfolds for r, s in zip(rows, ~ok) if s])), 2))
tms = np.array([r['tm'] for r in rows]); qs = np.percentile(tms, [25, 50, 75]); bins = np.digitize(tms, qs)
print('right-fold rate by T_m quartile', [round(float(ok[bins == k].mean()), 2) for k in range(4)])
def auc(s, ok): s1, s0 = s[ok], s[~ok]; return float((s1[:, None] > s0[None]).mean() + 0.5 * (s1[:, None] == s0[None]).mean())
cf = np.array([r['conf'] for r in rows])
for k, name, sgn in [(0, 'pLDDT', 1), (1, 'pTM', 1), (2, 'mean PAE', -1)]:
    print(f'{name}: median right {np.median(cf[ok, k]):.3f}, wrong {np.median(cf[~ok, k]):.3f}, AUC {auc(sgn * cf[:, k], ok):.2f}')
def longest(a, b, reflect):
    best = 0
    for lo in range(12):
        for hi in range(lo + best + 1, 13):
            if hi - lo >= 3 and rmsd(a[lo:hi], b[lo:hi], reflect=reflect) < 1e-4: best = hi - lo
    return best
cat = dict(whole=0, partial=0, same=0, other=0)
for r in rows:
    if r['ok']: continue
    a, b = A.confs[r['snap']].astype(float), A.confs[r['fold']].astype(float); lm, ls = longest(a, b, True), longest(a, b, False)
    cat['whole' if lm == 12 else 'partial' if lm >= 8 and lm > ls else 'same' if ls >= 8 else 'other'] += 1
print('failures: whole mirror, partial mirror (>= 8 residues), same handedness over >= 8 residues, other:', cat)

# ---------------------------------------------------------------- one figure per failure: structures, lowest conformations, populations
def failure_figure(seq, out, title_extra, show_contacts):
    p = byseq[seq]; x, c, o = predict(m, p); sp = spectrum(seq, [c]); en = np.array(sp['en']); dE = en - sp['e']; dp = dE[c]
    xn, xs = np.array(sp['xy'][str(sp['native'])], float), np.array(sp['xy'][str(c)], float); tm = TM[seq]
    order = np.argsort(dE); rank = int(np.where(order == c)[0][0]) + 1
    T = np.linspace(0.02, 1.6, 400); Z = np.exp(-dE[:, None] / T[None]).sum(0); pn, pp = 1 / Z, np.exp(-dp / T) / Z
    pl, ptm, pae = confidence(o)
    print(f"{seq}: T_m {tm:.2f} (above {100 * np.mean(np.array(list(TM.values())) < tm):.0f}% of proteins), gap {sp['gap']:.2f}, MSA rows {len(p['msa'])}; "
          f"predicted conformation {rank}th lowest, {dp:.2f} above native, max population {pp.max():.4f}; RMSD {rmsd(xs, xn):.2f}, "
          f"reflected {rmsd(xs, xn, reflect=True):.2f}; contacts native {sorted(contacts(xn))} predicted {sorted(contacts(xs))}; "
          f"pLDDT {pl:.3f} pTM {ptm:.3f} PAE {pae:.3f}; passes {[int(A.snap(r['traj'][-1][0].numpy())[0]) for r in o['recs']]}; "
          f"proteins with the predicted fold {[q['seq'] + ' (' + q['split'] + ')' for q in A.P if q['fold'] == c]}")
    plt.rcParams.update({'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, (a, b, cax) = plt.subplots(1, 3, figsize=(7.4, 2.9), gridspec_kw=dict(width_ratios=[0.9, 1, 1], wspace=0.42))
    xs2 = superpose(xs, xn); xr = superpose(x, xn)
    a.plot(xn[:, 0], xn[:, 1], '-', color='#c9ccd6', lw=6, solid_capstyle='round', label='native fold')
    a.plot(xs2[:, 0], xs2[:, 1], '-', color='#E24B4A', lw=1.6, label='predicted (snapped)')
    a.scatter(xs2[:, 0], xs2[:, 1], s=14, color=['#3b3f6b' if ch == 'B' else 'white' for ch in seq], edgecolors='#E24B4A', lw=0.9, zorder=3)
    a.plot(xr[:, 0], xr[:, 1], ':', color='#1240e0', lw=1.0, label='network output')
    a.scatter(*xn[0], s=60, facecolors='none', edgecolors='#7a7f90', lw=0.9, zorder=4); a.scatter(*xs2[0], s=60, facecolors='none', edgecolors='#E24B4A', lw=0.9, zorder=4)
    if show_contacts:
        for i, j in sorted(contacts(xn)): a.plot([xn[i - 1][0], xn[j - 1][0]], [xn[i - 1][1], xn[j - 1][1]], color='#1D9E75', lw=0.8, ls='--')
    allp = np.vstack([xn, xs2]); c0 = allp.mean(0); h = np.ptp(allp, 0).max() / 2 + 0.7; a.set_xlim(c0[0] - h, c0[0] + h); a.set_ylim(c0[1] - h, c0[1] + h)
    a.set_aspect('equal'); a.axis('off'); a.legend(fontsize=6.5, frameon=False, loc='upper left', bbox_to_anchor=(-0.1, -0.02))
    a.set_title(f'{seq}: {title_extra}', loc='left', fontsize=8)
    low = np.sort(dE)[:40]; b.vlines(low, 0, 1, color='#9aa0b0', lw=1); b.vlines([0], 0, 1, color='#1240e0', lw=2.2); b.vlines([dp], 0, 1, color='#E24B4A', lw=2.2)
    b.text(0.05, 1.04, 'native', color='#1240e0', fontsize=7.5); b.text(dp + 0.05, 1.04, f'predicted\n(rank {rank})', color='#E24B4A', fontsize=7.5, va='bottom')
    b.set_yticks([]); b.spines['left'].set_visible(False); b.set_xlabel('E − E$_{native}$'); b.set_ylim(0, 1.45); b.set_xlim(-0.2, low.max() + 0.2)
    b.set_title('The 40 lowest conformations', loc='left', fontsize=8.5)
    sc = 1 if pp.max() > 0.05 else 20
    cax.plot(T, pn, color='#1240e0', lw=1.8, label='native'); cax.plot(T, pp * sc, color='#E24B4A', lw=1.8, label='predicted fold' + (f' × {sc}' if sc > 1 else ''))
    cax.axhline(0.5, color='#9aa0b0', lw=0.7, ls=':'); cax.axvline(tm, color='k', lw=0.8, ls='--'); cax.text(tm + 0.04, 0.62, f'$T_m$ = {tm:.2f}', fontsize=7.5)
    cax.set_xlabel('temperature T'); cax.set_ylabel('population'); cax.set_ylim(0, 1.02); cax.legend(fontsize=7, frameon=False, loc='upper right')
    cax.set_title('Boltzmann populations', loc='left', fontsize=8.5)
    fig.subplots_adjust(left=0.03, right=0.98, bottom=0.22, top=0.8); fig.savefig(os.path.join(DOCS, out), dpi=200); plt.close(fig)
    return xn, xs, x, p, c

failure_figure(NEAR, 'failure_near_miss.png', 'only residue 12\nis misplaced', False)
xn, xs, xraw, p, c = failure_figure(FAIL, 'failure_complete.png', 'same contacts (green),\nother shape; rings: residue 1', True)

# ---------------------------------------------------------------- ABABBAABBABB: rigid pieces (Bayesian superposition)
M, SIG0 = 12, 0.1
def nlp(S): S = S + 2 * M * SIG0 ** 2; return M * math.log(S) - math.lgamma(M) + M * math.log(math.pi) + math.log(2)
def pieces(X, ref):
    res = {}
    for K in (1, 2, 3):
        best, logs = None, []
        for cuts in itertools.combinations(range(4, 9), K - 1):
            bd = (0,) + cuts + (12,)
            if any(bd[k + 1] - bd[k] < 4 for k in range(K)): continue
            mv = np.zeros((12, 2)); S = 0.0
            for k in range(K):
                sel = slice(bd[k], bd[k + 1]); mv[sel] = superpose(X[sel], ref[sel]); S += float(((mv[sel] - ref[sel]) ** 2).sum())
            logs.append(-nlp(S))
            if best is None or S < best[1]: best = (bd, S, mv)
        lse = max(logs) + math.log(sum(math.exp(v - max(logs)) for v in logs))
        res[K] = dict(bounds=best[0], S=best[1], moved=best[2], logev=lse - math.log(len(logs)) - 1.5 * K * math.log(2 * M))
    return res
res = pieces(xs, xn); Kb = max(res, key=lambda k: res[k]['logev'])
for K in res:
    bd, mv = res[K]['bounds'], res[K]['moved']
    print(f"pieces K={K}: {bd}, RMSD {math.sqrt(res[K]['S'] / 12):.2f}, log evidence {res[K]['logev']:.1f}, per piece "
          f"{[round(float(np.sqrt(((mv[bd[k]:bd[k + 1]] - xn[bd[k]:bd[k + 1]]) ** 2).sum(1).mean())), 2) for k in range(K)]}")
SEGC = ['#1240e0', '#D98A00', '#0f8a7a']; plt.rcParams.update({'font.size': 8.5})
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7))
for ax, K in zip(axs, (1, 2, 3)):
    bd, mv = res[K]['bounds'], res[K]['moved']; ax.plot(xn[:, 0], xn[:, 1], '-', color='#c9ccd6', lw=6, solid_capstyle='round')
    for q in range(K):
        seg = mv[bd[q]:bd[q + 1]]; ax.plot(seg[:, 0], seg[:, 1], '-', color=SEGC[q], lw=1.6)
        ax.scatter(seg[:, 0], seg[:, 1], s=14, color=['#3b3f6b' if ch == 'B' else 'white' for ch in FAIL[bd[q]:bd[q + 1]]], edgecolors=SEGC[q], lw=0.9, zorder=3)
    ax.scatter(*mv[0], s=60, facecolors='none', edgecolors=SEGC[0], lw=1)
    ax.set_title(f"K = {K}{' (chosen)' if K == Kb else ''}: residues " + ', '.join(f'{bd[q] + 1}–{bd[q + 1]}' for q in range(K)) +
                 f"\nRMSD {math.sqrt(res[K]['S'] / 12):.2f}, log evidence {res[K]['logev']:.1f}", fontsize=7.5, loc='left')
    ax.set_aspect('equal'); ax.axis('off'); c0 = xn.mean(0); ax.set_xlim(c0[0] - 3.3, c0[0] + 3.3); ax.set_ylim(c0[1] - 3.3, c0[1] + 3.3)
fig.suptitle(f'{FAIL}: predicted fold superposed on the native (grey) as 1, 2 or 3 rigid pieces', x=0.01, ha='left', fontsize=8.5)
fig.subplots_adjust(left=0.01, right=0.99, top=0.78, bottom=0.02, wspace=0.1); fig.savefig(os.path.join(DOCS, 'failure_pieces.png'), dpi=200); plt.close(fig)

# ---------------------------------------------------------------- ABABBAABBABB: the mirror image
print('turns at residues 2-11: native', turns(xn), 'predicted', turns(xs))
for sel, lab in [(slice(0, 12), '1-12'), (slice(2, 12), '3-12'), (slice(4, 12), '5-12')]:
    print(f'residues {lab}: RMSD rotation only {rmsd(xs, xn, sel):.2f}, with reflection {rmsd(xs, xn, sel, True):.2f}')
fig, axs = plt.subplots(1, 2, figsize=(6.0, 3.0))
for ax, (X, t) in zip(axs, [(superpose(xs, xn), 'Rotation only, whole chain: RMSD %.2f' % rmsd(xs, xn)),
                            (superpose(xs, xn, slice(2, 12), True), 'Reflected, fitted on residues 3–12: RMSD %.2f' % rmsd(xs, xn, slice(2, 12), True))]):
    ax.plot(xn[:, 0], xn[:, 1], '-', color='#c9ccd6', lw=6, solid_capstyle='round')
    ax.plot(X[:, 0], X[:, 1], '-', color='#E24B4A', lw=1.6); ax.scatter(X[:, 0], X[:, 1], s=14, color=['#3b3f6b' if ch == 'B' else 'white' for ch in FAIL], edgecolors='#E24B4A', lw=0.9, zorder=3)
    ax.scatter(*X[0], s=60, facecolors='none', edgecolors='#E24B4A', lw=1); ax.scatter(*xn[0], s=60, facecolors='none', edgecolors='#7a7f90', lw=1)
    ax.set_title(t, fontsize=8, loc='left'); ax.set_aspect('equal'); ax.axis('off')
    allp = np.vstack([xn, X]); c0 = allp.mean(0); h = np.ptp(allp, 0).max() / 2 + 0.6; ax.set_xlim(c0[0] - h, c0[0] + h); ax.set_ylim(c0[1] - h, c0[1] + h)
fig.suptitle(f'{FAIL}: native (grey) and predicted fold (red); rings: residue 1', x=0.01, ha='left', fontsize=8.5)
fig.subplots_adjust(left=0.01, right=0.99, top=0.8, bottom=0.02, wspace=0.08); fig.savefig(os.path.join(DOCS, 'failure_mirror.png'), dpi=200); plt.close(fig)

# ---------------------------------------------------------------- ABABBAABBABB: what the prediction depends on
nat = A.confs[p['fold']].astype(float)
print('by MSA depth (RMSD to native, to its mirror):', {d: tuple(round(v, 2) for v in (rmsd(predict(m, p, d)[0], nat), rmsd(predict(m, p, d)[0], nat, reflect=True))) for d in (1, 2, 4, 8, 16)})
loo = {tuple(round(v, 2) for v in (rmsd(predict(m, p, rows=[i for i in range(len(p['msa'])) if i != k])[0], nat),
                                   rmsd(predict(m, p, rows=[i for i in range(len(p['msa'])) if i != k])[0], nat, reflect=True))) for k in range(1, len(p['msa']))}
print('leaving out each MSA row in turn gives (RMSD, mirror RMSD):', loo)
xs1 = predict(m1, p, 1)[0]; print(f'single-sequence network: RMSD {rmsd(xs1, nat):.2f}, to the mirror {rmsd(xs1, nat, reflect=True):.2f}')
ALL = {r['seq']: r for r in json.load(open(os.path.join(A.W, 'all_sequences.json')))}
hm = [(s, round(rmsd(np.array(ALL[s]['xy'], float), nat), 2), round(rmsd(np.array(ALL[s]['xy'], float), nat, reflect=True), 2)) for s in p['msa'][1:]]
print('homologues closer to the mirror than to the native:', sum(r < d for _, d, r in hm), 'of', len(hm), '| closest homologue', p['msa'][1], hm[0][1:], 'margin', p['msa_margin'][1])
sp = spectrum(FAIL, []); en = np.array(sp['en']); mir = KEY[tuple(map(tuple, refl(A.confs[p['fold']]).astype(int)))]
print(f"mirror of the native: {en[mir] - sp['e']:.2f} above it, rank {int((en < en[mir]).sum()) + 1}")
ham = lambda a, b: sum(x != y for x, y in zip(a, b))
near = [q for q in A.SPL['train'] if ham(q['seq'], FAIL) <= 2]
print('training proteins within 2 letters:', len(near), '| closer to the native handedness:',
      sum(rmsd(A.confs[q['fold']].astype(float), nat) < rmsd(A.confs[q['fold']].astype(float), nat, reflect=True) for q in near))
def has(seg, X): return any(rmsd(X[lo:lo + 10], seg) < 1e-4 for lo in range(3))
print('training folds containing residues 3-12 of the native:', sum(has(nat[2:12], A.confs[q['fold']].astype(float)) for q in A.SPL['train']),
      '| its mirror:', sum(has(refl(nat)[2:12], A.confs[q['fold']].astype(float)) for q in A.SPL['train']))
r0 = next(r for r in rows if r['seq'] == FAIL)['conf']
print(f"{FAIL}: pLDDT {r0[0]:.3f} (percentile {100 * np.mean(cf[:, 0] < r0[0]):.0f}), pTM {r0[1]:.3f} (percentile {100 * np.mean(cf[:, 1] < r0[1]):.0f}), PAE {r0[2]:.3f}")
