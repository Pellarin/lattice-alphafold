# Redraws the data-dependent pictures inside docs/workflow.svg from the trained MSA network, for the example
# sequence BBAABABABBAA: the pair representation as a contact map, the structure-module layers, the training-loss
# curves, the split of the 4,096 sequences, accuracy against MSA depth, the prediction with pLDDT and PAE, and the
# comparison with the native fold. The boxes' frames, titles and the network-independent pictures are kept.
# Run after train.py and export_web.py:  node workflow_universe.js work; python make_workflow.py   (then python make_overview.py)
import os, sys, re, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
import af_model as A

SEQ = 'BBAABABABBAA'
here = os.path.dirname(os.path.abspath(__file__)); docs = os.path.join(here, '..', 'docs')
COL = {'B': '#EF9F27', 'A': '#378ADD'}
f = lambda v: f'{v:.1f}'

def kab(a, b):  # rotate a onto b (proper rotation only), return rotated-centred a and RMSD
    a0 = a - a.mean(0); b0 = b - b.mean(0); An = (a0 * b0).sum(); Bn = (a0[:, 0] * b0[:, 1] - a0[:, 1] * b0[:, 0]).sum(); th = np.arctan2(Bn, An)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); r = a0 @ R.T; return r, float(np.sqrt(((r - b0) ** 2).sum(1).mean()))

def chain(p, cx, cy, s, colors, r, bw=1.6):
    P = [(cx + q[0] * s, cy - q[1] * s) for q in p]
    o = f'<polyline points="{" ".join(f(a) + "," + f(b) for a, b in P)}" fill="none" stroke="#878787" stroke-width="{bw}" stroke-linejoin="round"/>'
    o += '<g stroke="#ffffff" stroke-width="0.5">' + ''.join(f'<circle cx="{f(a)}" cy="{f(b)}" r="{r}" fill="{c}"/>' for (a, b), c in zip(P, colors)) + '</g>'
    return o + f'<circle cx="{f(P[0][0])}" cy="{f(P[0][1])}" r="{r + 2}" fill="none" stroke="#444444" stroke-width="0.7"/>'

def small(x, y, text, anchor='middle', size=8.5, fill=None):
    st = f'font-size:{size}px' + (f';fill:{fill}' if fill else '')
    return f'<text class="ts" x="{f(x)}" y="{f(y)}" text-anchor="{anchor}" dominant-baseline="central" style="{st}">{text}</text>'

# ---- run the network on the example ----
m = A.LatticeFold(); m.load_state_dict(torch.load(os.path.join(A.W, 'model_msa.pt'))); m.eval()
p = next(q for q in A.P if q['seq'] == SEQ)
with torch.no_grad():
    tg, ms, rm, xn = A.batch([p], 16, train=False); o = m(tg, ms, rm, n_rec=3, keep=True)
xn = xn[0].numpy(); pc = o['dist'][0].softmax(-1)[..., 0].numpy()
pl = ((o['plddt'][0].softmax(-1) * (torch.arange(10) + 0.5) / 10).sum(-1)).numpy()
cen = torch.cat([torch.tensor([0.125]), A.PAE_BINS[:-1] + 0.125, torch.tensor([4.0])])
pae = (o['pae'][0].softmax(-1) * cen).sum(-1).numpy(); x = o['x'][0].numpy()
exact = A.snap(x)[0] == p['fold']
group = {'train': 'known structure', 'val': 'known, held out', 'homology': 'homology group', 'unknown': 'unknown group'}[p['split']]
hist = json.load(open(os.path.join(A.W, 'hist_msa.json'))); summ = json.load(open(os.path.join(docs, 'summary.json')))
db = json.load(open(os.path.join(docs, 'db.json'))); sp = np.bincount([d['sp'] for d in db['seqs']], minlength=5)
out = {}

# contact map: predicted contact probability above the diagonal, native contacts below
dn = np.abs(xn[:, None] - xn[None]).sum(-1); s = ''
for i in range(12):
    for j in range(12):
        X, Y = 225 + j * 7, 408 + i * 7
        if j > i and pc[i, j] > 0.03: s += f'<rect x="{X}" y="{Y}" width="7" height="7" fill="#1D9E75" fill-opacity="{pc[i, j]:.2f}"/>'
        if j < i and dn[i, j] < 1.01: s += f'<rect x="{X}" y="{Y}" width="7" height="7" fill="#5F5E5A"/>'
out['cmap'] = s + '<rect x="225" y="408" width="84" height="84" fill="none" stroke="#878787" stroke-width="0.5"/><line x1="225" y1="408" x2="309" y2="492" stroke="#878787" stroke-width="0.5"/>'

# structure module: the four layers of the first recycle, superposed on the native fold
s = ''
for k, (cx, cy) in enumerate([(393, 432), (452, 432), (393, 484), (452, 484)]):
    r, e = kab(o['recs'][0]['traj'][k][0].numpy(), xn); s += chain(r, cx, cy, 6.5, [COL[c] for c in SEQ], 2.4, 1.3)
    s += small(cx, cy + 24, f'layer {k + 1} · {e:.2f}')
out['struct'] = f'<g class="c-teal">{s}</g>'

# training losses on a log scale
steps = hist['step']; T = max(steps)
X = lambda t: 530 + t / T * 105; Y = lambda v: 412 + (np.log(4) - np.log(max(v, 0.1))) / (np.log(4) - np.log(0.1)) * 76
s = '<line x1="530" y1="488" x2="635" y2="488" stroke="#878787" stroke-width="0.5"/><line x1="530" y1="412" x2="530" y2="488" stroke="#878787" stroke-width="0.5"/>'
for key, c in [('dist', '#7F77DD'), ('fape', '#1D9E75')]:
    s += f'<polyline points="{" ".join(f(X(t)) + "," + f(Y(v)) for t, v in zip(steps, hist[key]))}" fill="none" stroke="{c}" stroke-width="1.5"/>'
s += f'<text class="ts" x="560" y="{f(Y(1.3) - 4)}" style="font-size:8.5px;fill:#7F77DD">distogram</text>'
s += small(530, 499, '0', 'start') + small(582, 502, 'FAPE', fill='#1D9E75') + small(635, 499, f'{T // 1000}k steps', 'end')
out['loss'] = f'<g class="c-teal">{s}</g>'

# the example's group and how the 4,096 sequences divide
s = '<text x="112" y="668" text-anchor="middle" dominant-baseline="central" class="mono" style="font-size:11px;font-weight:600">' + \
    ''.join(f'<tspan fill="{COL[c]}">{c}</tspan>' for c in SEQ) + '</text>'
s += f'<rect x="62" y="680" width="100" height="17" rx="8.5" fill="#1D9E75" fill-opacity="0.15" stroke="#1D9E75" stroke-width="0.5"/><text x="112" y="688.5" text-anchor="middle" dominant-baseline="central" style="font-size:9.5px;fill:#0F6E56">{group}</text>'
cols = ['#B4B2A9', '#1D9E75', '#7F77DD', '#378ADD', '#D85A30']; acc = 0
for n, c in zip(sp, cols): s += f'<rect x="{f(55 + acc / 4096 * 115)}" y="708" width="{f(n / 4096 * 115)}" height="10" fill="{c}"/>'; acc += n
s += small(55, 730, f'{sp[0]:,} no stable fold', 'start')
s += small(55, 743, f'{sp[1] + sp[2]} known ({sp[2]} held out)', 'start', fill='#1D9E75')
s += f'<text class="ts" x="55" y="756" dominant-baseline="central" style="font-size:8.5px"><tspan style="fill:#378ADD">{sp[3]} homology</tspan> · <tspan style="fill:#D85A30">{sp[4]} unknown</tspan></text>'
out['yourseq'] = f'<g class="c-coral">{s}</g>'

# accuracy against MSA depth, unknown group
cal = sorted(summ['calibration'], key=lambda c: c['depth']); X = lambda d: 220 + np.log2(d) / 4 * 100; Y = lambda v: 742 - v * 78
s = '<line x1="220" y1="742" x2="320" y2="742" stroke="#878787" stroke-width="0.5"/><line x1="220" y1="664" x2="220" y2="742" stroke="#878787" stroke-width="0.5"/>'
for key, c in [('lddt', '#7F77DD'), ('exact', '#D85A30')]:
    s += f'<polyline points="{" ".join(f(X(q["depth"])) + "," + f(Y(q[key])) for q in cal)}" fill="none" stroke="{c}" stroke-width="1.5"/>'
    s += ''.join(f'<circle cx="{f(X(q["depth"]))}" cy="{f(Y(q[key]))}" r="2" fill="{c}"/>' for q in cal)
s += ''.join(small(X(d), 752, str(d)) for d in [1, 2, 4, 8, 16])
s += small(300, Y(cal[-1]['lddt']) - 7, 'lDDT', 'end', fill='#7F77DD') + small(318, Y(cal[-1]['exact']) + 12, 'exact fold', 'end', fill='#D85A30')
s += small(270, 764, 'MSA rows (unknown group)')
out['dbmsa'] = f'<g class="c-coral">{s}</g>'

# prediction coloured by pLDDT, and the PAE matrix
pcol = lambda v: '#0053D6' if v > 0.9 else '#65CBF3' if v > 0.7 else '#FFDB13' if v > 0.5 else '#FF7D45'
r, e = kab(x, xn); s = chain(r, 393, 700, 8, [pcol(v) for v in pl], 3)
def paecol(v):  # same scale as the playground: dark green at 0.1 lattice units or less, white at 1 or more
    t = min(1, max(0, (v - 0.1) / 0.9)) ** 0.8; return f'rgb({round(t * 255)},{round(55 + t * 200)},{round(18 + t * 237)})'
s += '<g>' + ''.join(f'<rect x="{430 + j * 4.5:.1f}" y="{676 + i * 4.5:.1f}" width="4.5" height="4.5" fill="{paecol(pae[i, j])}"/>' for i in range(12) for j in range(12)) + '</g>'
s += '<rect x="430" y="676" width="54" height="54" fill="none" stroke="#878787" stroke-width="0.5"/>'
s += f'<g class="c-coral">{small(393, 742, f"pLDDT {pl.mean() * 100:.0f}")}{small(457, 742, "PAE")}{small(422, 757, "16-row MSA, 3 recycles")}</g>'
out['pred'] = s

# comparison with the hidden native fold
xc = xn - xn.mean(0)
s = f'<polyline points="{" ".join(f(577 + q[0] * 12) + "," + f(700 - q[1] * 12) for q in xc)}" fill="none" stroke="#B4B2A9" stroke-width="7" stroke-linejoin="round" stroke-linecap="round"/>'
s += chain(r, 577, 700, 12, [COL[c] for c in SEQ], 3, 1.4)
s += f'<g class="c-coral">{small(577, 742, f"RMSD {e:.2f} · {chr(10003) if exact else chr(10007)} {"exact fold" if exact else "wrong fold"}", size=9)}{small(577, 757, "native in grey")}</g>'
out['truth'] = s


# ---- network-independent pictures, from the hidden physics (node workflow_universe.js work) ----
U = json.load(open(os.path.join(A.W, 'workflow_universe.json'))); ex = U['example']
def fold_at(coords, cx, cy, step):
    c = np.array(coords, float); mid = (c.min(0) + c.max(0)) / 2
    return [(cx + step * (q[0] - mid[0]), cy - step * (q[1] - mid[1])) for q in c]
P = fold_at(ex['coords'], 278, 134, 20); s = '<g stroke-width="2" stroke-dasharray="3 2">'
for i, j, ee in ex["contacts"]:
    s += f'<line x1="{f(P[i][0])}" y1="{f(P[i][1])}" x2="{f(P[j][0])}" y2="{f(P[j][1])}" stroke="{"#1D9E75" if ee < 0 else "#E24B4A"}"/>'
s += '</g>' + f'<polyline points="{" ".join(f(a) + "," + f(b) for a, b in P)}" fill="none" stroke="#878787" stroke-width="2.5" stroke-linejoin="round"/>'
s += '<g stroke="#ffffff" stroke-width="1">' + ''.join(f'<circle cx="{f(a)}" cy="{f(b)}" r="6" fill="{COL[ch]}"/>' for (a, b), ch in zip(P, SEQ)) + '</g>'
s += f'<circle cx="{f(P[0][0])}" cy="{f(P[0][1])}" r="9" fill="none" stroke="#444444" stroke-width="1"/>'
rows = [('native energy', ex['energy'], 'th'), ('contacts', ex['contacts_term'], 'ts'), ('bending', ex['bending'], 'ts'), ('burial', ex['burial'], 'ts'), ('gap', ex['gap'], 'th')]
s += '<g class="c-purple">' + ''.join(f'<text class="ts" x="219" y="{y}" dominant-baseline="central">{lab}</text><text class="{cl}" x="337" y="{y}" text-anchor="end" dominant-baseline="central">' + f'{v:.2f}'.replace('-', '−') + '</text>'
                                     for (lab, v, cl), y in zip(rows, [186, 203, 219, 235, 251])) + '</g>'
out['physics'] = s
sp_ = ex['spectrum']; cnt = sp_['counts']; mx = np.log10(max(cnt) + 1); n = len(cnt); s = '<g fill="#878787" fill-opacity=".75">'
for k, c in enumerate(cnt):
    if c: h = 88 * np.log10(c + 1) / mx; s += f'<rect x="{393 + k * 100 / n:.1f}" y="{200 - h:.1f}" width="3.4" height="{h:.1f}"/>'
s += '</g><line x1="393" y1="200" x2="493" y2="200" stroke="#878787" stroke-width="0.5"/><line x1="393" y1="106" x2="393" y2="200" stroke="#378ADD" stroke-width="2"/>'
xs = 393 + ex['gap'] / (sp_['hi'] - sp_['lo']) * 100
s += f'<line x1="{xs:.1f}" y1="116" x2="{xs:.1f}" y2="200" stroke="#EF9F27" stroke-width="1.5" stroke-dasharray="3 2"/>'
s += '<g class="c-purple">' + small(393, 214, f"{sp_['lo']:.1f}".replace('-', '−'), 'start', 12) + small(493, 214, f"{sp_['hi']:.1f}", 'end', 12)
s += small(442, 234, '30,073 conformers', size=12) + small(442, 250, 'native in blue', size=12) + '</g>'
out['spectrum'] = s
s = ''; lines = ''; beads = ''; rings = ''; labels = ''
for (cx, cy), d in zip([(555, 128), (612, 128), (555, 200), (612, 200)], U['dataset']):
    Q = fold_at(d['coords'], cx, cy, 9)
    lines += ''.join(f'<line x1="{f(Q[i][0])}" y1="{f(Q[i][1])}" x2="{f(Q[j][0])}" y2="{f(Q[j][1])}"/>' for i, j in d['contacts'])
    s += f'<polyline points="{" ".join(f(a) + "," + f(b) for a, b in Q)}"/>'
    beads += ''.join(f'<circle cx="{f(a)}" cy="{f(b)}" r="3.2" fill="{COL[ch]}"/>' for (a, b), ch in zip(Q, d['seq']))
    rings += f'<circle cx="{f(Q[0][0])}" cy="{f(Q[0][1])}" r="5"/>'
    labels += small(cx, cy + 32, d['seq'], size=7.5).replace('class="ts"', 'class="ts mono"') + small(cx, cy + 44, f"gap {d['gap']:.2f}", size=9)
out['dataset'] = (f'<g stroke="#1D9E75" stroke-width="1" stroke-dasharray="2 1.5">{lines}</g><g fill="none" stroke="#878787" stroke-width="2" stroke-linejoin="round">{s}</g>'
                  f'<g stroke="#ffffff" stroke-width="0.6">{beads}</g><g fill="none" stroke="#444444" stroke-width="0.8">{rings}</g><g class="c-purple">{labels}</g>')
s = '<g class="c-teal">' + ''.join(small(66, 414 + 12.5 * k, str(k + 1), 'end', 10) for k in range(len(ex['msa']))) + '</g>'
s += '<g class="mono" style="font-size:10.5px;font-weight:600;letter-spacing:.02em" dominant-baseline="central">'
for k, row in enumerate(ex['msa']):
    s += f'<text x="73" y="{414 + 12.5 * k}">' + ''.join(f'<tspan fill="{COL[ch]}">{ch}</tspan>' for ch in row) + '</text>'
out['msa'] = s + '</g>'
# ---- splice into workflow.svg ----
svg = open(os.path.join(docs, 'workflow.svg')).read()
def node_end(title):
    i = svg.index(f'>{title}</text>'); return svg.index('</g>', i) + 4
REG = [('physics', node_end('Hidden physics'), '<g class="node c-purple"><rect x="381" y="56"'),
       ('spectrum', node_end('Exact folding'), '<g class="node c-purple"><rect x="522" y="56"'),
       ('dataset', node_end('Dataset'), '<line x1="176" y1="160"'),
       ('msa', node_end('MSA'), '<g class="node c-teal"><rect x="200" y="358"'),
       ('cmap', node_end('Evoformer ×4'), '<g class="c-teal"><text class="ts" x="267" y="505"'),
       ('struct', node_end('Structure'), '<g class="node c-teal"><rect x="510" y="358"'),
       ('loss', node_end('Losses'), '<line x1="181" y1="438"'),
       ('yourseq', node_end('Your sequence'), '<g class="node c-coral"><rect x="200" y="610"'),
       ('dbmsa', node_end('Database MSA'), '<g class="node c-coral"><rect x="355" y="610"'),
       ('pred', node_end('Prediction'), '<g class="node c-coral"><rect x="510" y="610"'),
       ('truth', node_end('Hidden truth'), '<line x1="181" y1="690"')]
for key, start, end_marker in sorted(REG, key=lambda r: -r[1]):   # back to front, so earlier offsets stay valid
    end = svg.index(end_marker, start); svg = svg[:start] + '\n' + out[key] + '\n' + svg[end:]
svg = re.sub(r'>[\d,]+ proteins</text>', f'>{len(A.P):,} proteins</text>', svg, count=1)
open(os.path.join(docs, 'workflow.svg'), 'w').write(svg)
info = dict(group=group, exact=bool(exact), rmsd=round(e, 2), plddt=round(float(pl.mean()) * 100),
            layers=[round(kab(o['recs'][0]['traj'][k][0].numpy(), xn)[1], 2) for k in range(4)], split=sp.tolist())
json.dump(info, open(os.path.join(A.W, 'workflow_example.json'), 'w')); print('workflow.svg updated', info)
