# Mini-AlphaFold for 2D lattice proteins (two-letter alphabet).
# MSA representation m, pair representation z, Evoformer (row attention with pair bias, column attention,
# outer product mean, triangle multiplicative updates, transitions), single representation s,
# 2D structure module with invariant point attention on residue frames, FAPE + distogram + pLDDT losses, recycling.
import json, math, time, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
torch.set_num_threads(2)
W = os.environ.get('AFDIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'work'))
dat = json.load(open(W + '/data_N12_d2.json')); P = dat['proteins']; L = dat['N']
confs = np.fromfile(W + '/confs_N12.bin', dtype=np.int8).reshape(-1, L, 2).astype(np.float32)
tok = lambda s: [0 if c == 'A' else 1 for c in s]
for p in P: p['msa_tok'] = np.array([tok(s) for s in p['msa'][:64]], np.int64)
# ---- the 40/30/30 universe, built from sequences only ----
# known (40%): a random sample of proteins whose structures we have; 10% of them, by fold, are held out for validation.
# homology (30%): the remaining proteins whose sequence search (their MSA) finds a known protein, closest hits first;
#   their homology model is the structure of the closest known hit (p['hom_from']), right or wrong.
# unknown (30%): the rest, sequence only. True structures of the 60% are used only to score predictions.
def _split(seed=0):
    r = np.random.default_rng(seed); n = len(P); order = r.permutation(n)
    known = sorted(order[:round(0.4 * n)].tolist()); kset = set(known); kseq = {P[i]['seq']: i for i in known}
    ham = lambda a, b: sum(x != y for x, y in zip(a, b)); cand = []
    for i in range(n):
        if i in kset: continue
        hits = [kseq[s] for s in P[i]['msa'][1:] if s in kseq]
        if hits:
            best = min(hits, key=lambda k: ham(P[i]['seq'], P[k]['seq'])); cand.append((ham(P[i]['seq'], P[best]['seq']), -len(hits), i, best))
    cand.sort(); hom = {i: b for _, _, i, b in cand[:round(0.3 * n)]}
    kf = sorted({P[i]['fold'] for i in known}); r.shuffle(kf); vf = set(); nv = 0
    for f in kf:
        if nv >= 0.1 * len(known): break
        vf.add(f); nv += sum(P[i]['fold'] == f for i in known)
    for i, p in enumerate(P):
        p['split'] = ('val' if p['fold'] in vf else 'train') if i in kset else 'homology' if i in hom else 'unknown'
        if i in hom: p['hom_from'] = hom[i]
_split()
SPL = {k: [p for p in P if p['split'] == k] for k in ['train', 'val', 'homology', 'unknown']}
BINS = torch.linspace(1.25, 9.25, 17)
PAE_BINS = torch.linspace(0.25, 3.75, 15)   # 16 bins of aligned error, last one open (>= 3.75)
rng = np.random.default_rng(0)

def native_frames(x):
    nxt = torch.cat([x[:, 1:], x[:, -1:] + (x[:, -1:] - x[:, -2:-1])], 1); prv = torch.cat([x[:, :1] - (x[:, 1:2] - x[:, :1]), x[:, :-1]], 1)
    e1 = Fn.normalize(nxt - prv, dim=-1); e2 = torch.stack([-e1[..., 1], e1[..., 0]], -1); return torch.stack([e1, e2], -1), x
def batch(ps, S, train=True):
    B = len(ps); tgt = torch.tensor(np.stack([p['msa_tok'][0] for p in ps])); msa = torch.full((B, S, L), 2, dtype=torch.long); rm = torch.zeros(B, S)
    for b, p in enumerate(ps):
        M = p['msa_tok']; others = np.arange(1, len(M))
        if train: rng.shuffle(others)
        rows = np.concatenate([[0], others[:S - 1]]).astype(int); msa[b, :len(rows)] = torch.tensor(M[rows]); rm[b, :len(rows)] = 1
    x = torch.tensor(np.stack([p['coords'] for p in ps]), dtype=torch.float32); return tgt, msa, rm, x

class RowAttn(nn.Module):
    def __init__(s, cm, cz, H=4, c=8):
        super().__init__(); s.H, s.c = H, c; s.ln = nn.LayerNorm(cm); s.lz = nn.LayerNorm(cz); s.qkvg = nn.Linear(cm, 4 * H * c); s.b = nn.Linear(cz, H, bias=False); s.o = nn.Linear(H * c, cm)
    def forward(s, m, z, rm):
        B, S, L_, _ = m.shape; q, k, v, g = s.qkvg(s.ln(m)).view(B, S, L_, 4, s.H, s.c).unbind(3)
        lg = torch.einsum('bsihc,bsjhc->bshij', q, k) / math.sqrt(s.c) + s.b(s.lz(z)).permute(0, 3, 1, 2)[:, None]
        a = lg.softmax(-1); s.last = a.detach()
        o = torch.sigmoid(g) * torch.einsum('bshij,bsjhc->bsihc', a, v); return s.o(o.reshape(B, S, L_, -1)) * rm[..., None, None]
class ColAttn(nn.Module):
    def __init__(s, cm, H=4, c=8):
        super().__init__(); s.H, s.c = H, c; s.ln = nn.LayerNorm(cm); s.qkvg = nn.Linear(cm, 4 * H * c); s.o = nn.Linear(H * c, cm)
    def forward(s, m, rm):
        B, S, L_, _ = m.shape; q, k, v, g = s.qkvg(s.ln(m)).view(B, S, L_, 4, s.H, s.c).unbind(3)
        lg = torch.einsum('bsihc,btihc->bihst', q, k) / math.sqrt(s.c) + (rm[:, None, None, None, :] - 1) * 1e9
        o = torch.sigmoid(g) * torch.einsum('bihst,btihc->bsihc', lg.softmax(-1), v); return s.o(o.reshape(B, S, L_, -1)) * rm[..., None, None]
class Trans(nn.Module):
    def __init__(s, c, n=4): super().__init__(); s.net = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, n * c), nn.ReLU(), nn.Linear(n * c, c))
    def forward(s, x): return s.net(x)
class OPM(nn.Module):
    def __init__(s, cm, cz, c=8): super().__init__(); s.ln = nn.LayerNorm(cm); s.a = nn.Linear(cm, c); s.b = nn.Linear(cm, c); s.o = nn.Linear(c * c, cz)
    def forward(s, m, rm):
        x = s.ln(m); a = s.a(x) * rm[..., None, None]; b = s.b(x) * rm[..., None, None]
        o = torch.einsum('bsic,bsjd->bijcd', a, b) / rm.sum(1)[:, None, None, None, None]; return s.o(o.flatten(-2))
class TriMul(nn.Module):
    def __init__(s, cz, out=True, c=32):
        super().__init__(); s.out = out; s.ln = nn.LayerNorm(cz); s.p = nn.Linear(cz, 4 * c); s.g = nn.Linear(cz, cz); s.lo = nn.LayerNorm(c); s.o = nn.Linear(c, cz)
    def forward(s, z):
        x = s.ln(z); ap, ag, bp, bg = s.p(x).chunk(4, -1); a = torch.sigmoid(ag) * ap; b = torch.sigmoid(bg) * bp
        t = torch.einsum('bikc,bjkc->bijc', a, b) if s.out else torch.einsum('bkic,bkjc->bijc', a, b)
        return torch.sigmoid(s.g(x)) * s.o(s.lo(t))
class Evoformer(nn.Module):
    def __init__(s, cm, cz):
        super().__init__(); s.row = RowAttn(cm, cz); s.col = ColAttn(cm); s.tm = Trans(cm); s.opm = OPM(cm, cz); s.tout = TriMul(cz, True); s.tin = TriMul(cz, False); s.tz = Trans(cz)
    def forward(s, m, z, rm):
        m = m + s.row(m, z, rm); m = m + s.col(m, rm); m = m + s.tm(m)
        z = z + s.opm(m, rm); z = z + s.tout(z); z = z + s.tin(z); z = z + s.tz(z); return m, z
def rot2(th): c, sn = torch.cos(th), torch.sin(th); return torch.stack([torch.stack([c, -sn], -1), torch.stack([sn, c], -1)], -2)
class IPA2D(nn.Module):
    def __init__(s, cs, cz, H=4, c=16, Pq=4, Pv=4):
        super().__init__(); s.H, s.c, s.Pq, s.Pv = H, c, Pq, Pv; s.qkv = nn.Linear(cs, 3 * H * c); s.qkp = nn.Linear(cs, 2 * H * Pq * 2); s.vp = nn.Linear(cs, H * Pv * 2)
        s.bz = nn.Linear(cz, H); s.gamma = nn.Parameter(torch.zeros(H)); s.o = nn.Linear(H * (c + cz + Pv * 3), cs)
    def forward(s, x, z, R, t):
        B, L_, _ = x.shape; H = s.H; q, k, v = s.qkv(x).view(B, L_, 3, H, s.c).unbind(2)
        qp, kp = s.qkp(x).view(B, L_, 2, H, s.Pq, 2).unbind(2); vp = s.vp(x).view(B, L_, H, s.Pv, 2)
        G = lambda p: torch.einsum('blxy,blhpy->blhpx', R, p) + t[:, :, None, None]
        qg, kg, vg = G(qp), G(kp), G(vp)
        d2 = ((qg[:, :, None] - kg[:, None]) ** 2).sum((-1, -2))
        wC = math.sqrt(2 / (9 * s.Pq)); lg = math.sqrt(1 / 3) * ((q[:, :, None] * k[:, None]).sum(-1) / math.sqrt(s.c) + s.bz(z) - Fn.softplus(s.gamma) * wC / 2 * d2)
        a = lg.softmax(2); s.last = a.detach()
        o = torch.einsum('bijh,bjhc->bihc', a, v); oz = torch.einsum('bijh,bijc->bihc', a, z); og = torch.einsum('bijh,bjhpx->bihpx', a, vg)
        ol = torch.einsum('blyx,blhpy->blhpx', R, og - t[:, :, None, None])
        return s.o(torch.cat([o.flatten(2), oz.flatten(2), ol.flatten(2), ol.norm(dim=-1).flatten(2)], -1))
class StructureModule(nn.Module):
    def __init__(s, cs, cz, n=4):
        super().__init__(); s.n = n; s.ls = nn.LayerNorm(cs); s.lz = nn.LayerNorm(cz); s.inp = nn.Linear(cs, cs); s.ipa = IPA2D(cs, cz); s.l1 = nn.LayerNorm(cs); s.tr = Trans(cs, 2); s.l2 = nn.LayerNorm(cs); s.bb = nn.Linear(cs, 3)
        nn.init.zeros_(s.bb.weight); nn.init.zeros_(s.bb.bias)
    def forward(s, x, z):
        B, L_, _ = x.shape; x = s.inp(s.ls(x)); z = s.lz(z); R = torch.eye(2).expand(B, L_, 2, 2); t = torch.zeros(B, L_, 2); traj = []
        for _ in range(s.n):
            x = s.l1(x + s.ipa(x, z, R, t)); x = s.l2(x + s.tr(x)); u = s.bb(x)
            t = t + torch.einsum('blxy,bly->blx', R, u[..., 1:]); R = R @ rot2(u[..., 0]); traj.append((R, t)); R = R.detach()
        return x, traj
class LatticeFold(nn.Module):
    def __init__(s, cm=32, cz=32, cs=48, nblocks=4):
        super().__init__(); s.mm = nn.Embedding(3, cm); s.mt = nn.Embedding(2, cm); s.zi = nn.Embedding(2, cz); s.zj = nn.Embedding(2, cz); s.rp = nn.Embedding(2 * L - 1, cz)
        s.rm = nn.LayerNorm(cm); s.rz = nn.LayerNorm(cz); s.rd = nn.Embedding(len(BINS) + 1, cz)
        s.blocks = nn.ModuleList([Evoformer(cm, cz) for _ in range(nblocks)]); s.single = nn.Linear(cm, cs); s.sm = StructureModule(cs, cz)
        s.dist = nn.Linear(cz, len(BINS) + 1); s.pae = nn.Linear(cz, len(PAE_BINS) + 1); s.plddt = nn.Sequential(nn.LayerNorm(cs), nn.Linear(cs, cs), nn.ReLU(), nn.Linear(cs, 10))
    def forward(s, tgt, msa, rm, n_rec=0, keep=False):
        B, S, _ = msa.shape; ar = torch.arange(L); rel = (ar[:, None] - ar[None, :] + L - 1)
        pm0 = pz = px = None; recs = []
        for r in range(n_rec + 1):
            grad = torch.is_grad_enabled() and r == n_rec
            with torch.set_grad_enabled(grad):
                m = s.mm(msa) + s.mt(tgt)[:, None]; z = s.zi(tgt)[:, :, None] + s.zj(tgt)[:, None] + s.rp(rel)[None]
                if pm0 is not None:
                    m = torch.cat([m[:, :1] + s.rm(pm0)[:, None], m[:, 1:]], 1); z = z + s.rz(pz)
                    z = z + s.rd(torch.bucketize(torch.cdist(px, px), BINS))
                for blk in s.blocks: m, z = blk(m, z, rm)
                x, traj = s.sm(s.single(m[:, 0]), z)
            pm0, pz, px = m[:, 0].detach(), z.detach(), traj[-1][1].detach()
            if keep: recs.append({'m': m.detach(), 'z': z.detach(), 's': x.detach(), 'traj': [tt.detach() for _, tt in traj], 'ipa': s.sm.ipa.last, 'row': s.blocks[-1].row.last})
        zl = s.dist(0.5 * (z + z.transpose(1, 2)))
        # confidence heads read detached representations: they learn to judge the structure without changing it
        return {'traj': traj, 'x': traj[-1][1], 'dist': zl, 'pae': s.pae(z.detach()), 'plddt': s.plddt(x.detach()), 'recs': recs}

def fape(traj, xn, clamp=4.0):
    Rn, tn = native_frames(xn); loss = 0
    for R, t in traj:
        xp = torch.einsum('bixy,bijx->bijy', R, t[:, None] - t[:, :, None]); xt = torch.einsum('bixy,bijx->bijy', Rn, tn[:, None] - tn[:, :, None])
        loss = loss + ((xp - xt).pow(2).sum(-1) + 1e-6).sqrt().clamp(max=clamp).mean() / clamp
    return loss / len(traj)
def aligned_error(R, t, xn):  # |frame-i view of x_j, predicted vs native|, shape (B, L, L)
    Rn, tn = native_frames(xn)
    xp = torch.einsum('bixy,bijx->bijy', R, t[:, None] - t[:, :, None]); xt = torch.einsum('bixy,bijx->bijy', Rn, tn[:, None] - tn[:, :, None])
    return (xp - xt).norm(dim=-1)
def lddt(xp, xn):
    dn = torch.cdist(xn, xn); dp = torch.cdist(xp, xp); msk = (dn < 3.01) & (~torch.eye(L, dtype=bool))
    sc = sum(((dp - dn).abs() < th).float() for th in [0.25, 0.5, 1, 2]) / 4
    return (sc * msk).sum(-1) / msk.sum(-1).clamp(min=1)
def losses(out, xn):
    lf = fape(out['traj'], xn); final = fape(out['traj'][-1:], xn)
    db = torch.bucketize(torch.cdist(xn, xn), BINS); ld = Fn.cross_entropy(out['dist'].permute(0, 3, 1, 2), db)
    tl = (lddt(out['x'].detach(), xn) * 9.999).long(); lp = Fn.cross_entropy(out['plddt'].permute(0, 2, 1), tl)
    R, t = out['traj'][-1]; pe = torch.bucketize(aligned_error(R.detach(), t.detach(), xn), PAE_BINS); lpa = Fn.cross_entropy(out['pae'].permute(0, 3, 1, 2), pe)
    return 0.5 * lf + 0.5 * final + 0.3 * ld + 0.2 * lp + 0.2 * lpa, {'fape': final.item(), 'dist': ld.item(), 'plddt': lp.item(), 'pae': lpa.item()}

# ---- evaluation ----
CC = confs - confs.mean(1, keepdims=True); CN = (CC ** 2).sum((1, 2))
def snap(x):  # closest lattice conformation after rotation + translation (no reflection)
    p = x - x.mean(0); A = (CC[:, :, 0] * p[:, 0] + CC[:, :, 1] * p[:, 1]).sum(1); Bv = (CC[:, :, 0] * p[:, 1] - CC[:, :, 1] * p[:, 0]).sum(1)
    r2 = (CN + (p ** 2).sum() - 2 * np.sqrt(A ** 2 + Bv ** 2)) / L; c = int(np.argmin(r2)); return c, float(np.sqrt(max(r2[c], 0)))
def rmsd(a, b):
    a = a - a.mean(0); b = b - b.mean(0); A = (a * b).sum(); Bv = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()
    return float(np.sqrt(max(((a ** 2).sum() + (b ** 2).sum() - 2 * np.hypot(A, Bv)) / L, 0)))
def contact_prec(dl, xn):  # top-L/2 long-range (|i-j|>=3) contacts from distogram P(d<1.25)
    pc = dl.softmax(-1)[..., 0].numpy(); dn = np.abs(xn[:, None] - xn[None]).sum(-1); out = []
    iu = [(i, j) for i in range(L) for j in range(i + 3, L)]; k = L // 2
    top = sorted(iu, key=lambda t: -pc[t])[:k]; return np.mean([dn[t] == 1 for t in top])
@torch.no_grad()
def evaluate(model, ps, S, n_rec=3):
    model.eval(); res = []
    for i in range(0, len(ps), 32):
        b = ps[i:i + 32]; tg, ms, rm, xn = batch(b, S, train=False); out = model(tg, ms, rm, n_rec=n_rec)
        for q, p in enumerate(b):
            x = out['x'][q].numpy(); c, _ = snap(x); xnq = xn[q].numpy()
            res.append({'exact': c == p['fold'], 'rmsd': rmsd(x, xnq), 'rmsd_snap': rmsd(confs[c], xnq), 'prec': contact_prec(out['dist'][q], xnq),
                        'lddt': float(lddt(out['x'][q:q + 1], xn[q:q + 1]).mean()), 'plddt': float((out['plddt'][q].softmax(-1) * (torch.arange(10) + 0.5) / 10).sum(-1).mean())})
    model.train(); keys = res[0].keys(); return {k: float(np.mean([r[k] for r in res])) for k in keys}, res

def train(tag, S, steps=6000, B=16, lr=2e-3, wd=1e-2, seed=0, log_every=50, val_every=250, depth_aug=False, balanced=True, examples=None):
    # fold-balanced sampling (each fold equally likely, then a member), random MSA depth per batch (depth_aug),
    # one-cycle learning rate, and the checkpoint with the best validation exact-fold rate (ties: lDDT) is kept
    torch.manual_seed(seed); global rng; rng = np.random.default_rng(seed)
    model = LatticeFold(); opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    tr = examples if examples is not None else SPL['train']
    w = None
    if balanced:
        from collections import Counter
        c = Counter(p['fold'] for p in tr); w = np.array([1.0 / c[p['fold']] for p in tr]); w /= w.sum()
    hist = {'step': [], 'loss': [], 'fape': [], 'dist': [], 'val': []}; t0 = time.time(); acc = []; best, best_sd = (-1, -1), None
    for st in range(1, steps + 1):
        idx = rng.choice(len(tr), B, replace=False, p=w); Sb = int(rng.integers(1, S + 1)) if depth_aug else S
        tg, ms, rm, xn = batch([tr[i] for i in idx], Sb)
        out = model(tg, ms, rm, n_rec=int(rng.integers(0, 3))); l, parts = losses(out, xn)
        opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); acc.append([l.item(), parts['fape'], parts['dist']])
        if st % log_every == 0:
            a = np.mean(acc, 0); acc = []; hist['step'].append(st); hist['loss'].append(a[0]); hist['fape'].append(a[1]); hist['dist'].append(a[2])
        if st % val_every == 0 or st == steps:
            v, _ = evaluate(model, SPL['val'], S); v['step'] = st; hist['val'].append(v)
            if (v['exact'], v['lddt']) > best:
                import copy; best = (v['exact'], v['lddt']); best_sd = copy.deepcopy(model.state_dict()); hist['kept_step'] = st
            print(f'[{tag}] step {st} {time.time() - t0:.0f}s loss {hist["loss"][-1]:.3f} | val exact {v["exact"]:.3f} rmsd {v["rmsd"]:.2f} lddt {v["lddt"]:.3f} prec {v["prec"]:.3f}', flush=True)
    model.load_state_dict(best_sd); model.eval()
    torch.save(model.state_dict(), W + f'/model_{tag}.pt'); json.dump(hist, open(W + f'/hist_{tag}.json', 'w'))
    print(f'[{tag}] kept step {hist["kept_step"]}', flush=True)
    return model, hist
