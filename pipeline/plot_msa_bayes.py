# Bayesian superposition of each homologue's ground-state fold onto the query fold, as in the Bayesian structural alignment page:
# the pairs are residue i of the homologue with residue i of the query (same length, no gaps); each rigid state has a rotation and
# a translation (3 parameters); the noise sigma is integrated out with a Jeffreys prior, giving the marginal likelihood
#     -log p(D | g, a) = M ln S - ln Gamma(M) + M ln(pi) + ln 2,   S = sum of squared deviations, M = 12 pairs.
# A homologue may move as K = 1, 2 or 3 rigid pieces (contiguous segments of at least 4 residues). The split points are summed
# over with a uniform prior, and each state costs the BIC penalty (3/2) ln(2M), so K is chosen by the approximate evidence.
# Lattice coordinates are exact, so S can be 0: a floor of sigma0 = 0.1 lattice units is added as S + 2 M sigma0^2.
import json, os, sys, math, itertools, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
here = os.path.dirname(os.path.abspath(__file__)); W = os.environ.get('AFDIR', os.path.join(here, 'work'))
Q = sys.argv[1] if len(sys.argv) > 1 else 'BBAABABABBAA'; GAP, SIG0, MINSEG, KMAX = 0.3, 0.1, 4, 3
ALL = {r['seq']: r for r in json.load(open(os.path.join(W, 'all_sequences.json')))}
prot = next(p for p in json.load(open(os.path.join(W, 'data_N12_d2.json')))['proteins'] if p['seq'] == Q)
msa, marg = prot['msa'], prot['msa_margin']
xq = np.asarray(ALL[Q]['xy'], float); L = len(xq); M = L

def kabsch(a, b):                                    # rigid fit of a onto b (rotation + translation, no reflection)
    ca, cb = a.mean(0), b.mean(0); A0, B0 = a - ca, b - cb
    t = math.atan2((A0[:, 0] * B0[:, 1] - A0[:, 1] * B0[:, 0]).sum(), (A0 * B0).sum())
    R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]); mv = A0 @ R.T + cb
    return mv, float(((mv - b) ** 2).sum())
def nlp(S):                                          # -log marginal likelihood with sigma integrated out
    S = S + 2 * M * SIG0 ** 2
    return M * math.log(S) - math.lgamma(M) + M * math.log(math.pi) + math.log(2)
def splits(K):                                       # contiguous segmentations into K pieces of >= MINSEG residues
    for cuts in itertools.combinations(range(MINSEG, L - MINSEG + 1), K - 1):
        b = (0,) + cuts + (L,)
        if all(b[k + 1] - b[k] >= MINSEG for k in range(K)): yield b
def fit(x):
    res = {}
    for K in range(1, KMAX + 1):
        best, logs = None, []
        for b in splits(K):
            mv = np.zeros_like(x); S = 0.0
            for k in range(K):
                m_, s_ = kabsch(x[b[k]:b[k + 1]], xq[b[k]:b[k + 1]]); mv[b[k]:b[k + 1]] = m_; S += s_
            logs.append(-nlp(S))
            if best is None or S < best[1]: best = (b, S, mv)
        lse = max(logs) + math.log(sum(math.exp(v - max(logs)) for v in logs))
        res[K] = dict(bounds=best[0], S=best[1], moved=best[2], logev=lse - math.log(len(logs)) - 1.5 * K * math.log(2 * M), nsplit=len(logs))
    Kb = max(res, key=lambda k: res[k]['logev'])
    return Kb, res

rows = []
for k, s in enumerate(msa):
    x = np.asarray(ALL[s]['xy'], float); Kb, res = fit(x)
    r1 = math.sqrt(res[1]['S'] / L); rb = math.sqrt(res[Kb]['S'] / L)
    rows.append((s, marg[k], ALL[s]['gap'], ALL[s]['tm'], Kb, res, r1, rb))
    print(f"{s} margin {marg[k]:.2f}  K={Kb}  bounds {res[Kb]['bounds']}  RMSD K=1 {r1:.2f} -> best {rb:.2f}  "
          f"log evidence " + ' '.join(f"K{K}:{res[K]['logev']:.1f}" for K in res))
print('K chosen:', {K: sum(r[4] == K for r in rows[1:]) for K in (1, 2, 3)})

plt.rcParams.update({'font.size': 8})
n = len(rows); cols = 6; nr = -(-n // cols); SEGC = ['#1240e0', '#D98A00', '#0f8a7a']
fig, axs = plt.subplots(nr, cols, figsize=(7.4, 1.5 * nr + 0.55))
for k, ax in enumerate(axs.flat):
    ax.set_aspect('equal'); ax.axis('off')
    if k >= n: continue
    s, mu, gap, tm, Kb, res, r1, rb = rows[k]; mv = res[Kb]['moved']; b = res[Kb]['bounds']
    ax.plot(xq[:, 0], xq[:, 1], '-', color='#c9ccd6', lw=4.5, solid_capstyle='round', zorder=1)
    for q in range(Kb):
        seg = mv[b[q]:b[q + 1]]; c = SEGC[q]
        ax.plot(seg[:, 0], seg[:, 1], '-', color=c, lw=1.4, zorder=2)
        ax.scatter(seg[:, 0], seg[:, 1], s=10, color=['#3b3f6b' if ch == 'B' else 'white' for ch in s[b[q]:b[q + 1]]], edgecolors=c, lw=0.8, zorder=3)
    ax.scatter(mv[0, 0], mv[0, 1], s=55, facecolors='none', edgecolors=SEGC[0], lw=1.1, zorder=3)
    lab = 'query' if k == 0 else (f'K = {Kb}: RMSD {r1:.2f} → {rb:.2f}' if Kb > 1 else f'K = 1: RMSD {r1:.2f}')
    stab = 'no stable fold' if gap < GAP else f'Tm {tm:.2f}'
    ax.set_title(f'{s}\n{lab}\n' + (stab if k == 0 else f'μ {mu:.2f} · {stab}'), fontsize=6.5, pad=2,
                 color='#14141a' if k == 0 else ('#9aa0b0' if gap < GAP else '#14141a'))
    allp = np.vstack([xq, mv]); c0 = allp.mean(0); h = max(np.ptp(allp, 0)) / 2 + 0.8
    ax.set_xlim(c0[0] - h, c0[0] + h); ax.set_ylim(c0[1] - h, c0[1] + h)
fig.suptitle(f'MSA of {Q}: each homologue superposed on the query fold (thick grey) as K rigid pieces, K chosen by the marginal\n'
             'likelihood (σ integrated out) with a BIC penalty; pieces in blue, orange, teal · ring: residue 1 · filled bead: B · μ: margin',
             fontsize=7.5, x=0.01, ha='left', y=0.998)
fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.01, wspace=0.08, hspace=0.6)
fig.savefig(os.path.join(here, '..', 'docs', 'msa_bayes.png'), dpi=200)
