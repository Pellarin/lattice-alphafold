# Strategy comparison in the 40/30/30 universe: known structures (40%), homology models (30%), unknown (30%).
# Only sequences, MSAs and the known structures are used to build training data; true structures of the 60% only score.
# Runs: base_s0, base_s1 (known only), bal_s0 (fold-balanced), hom_s0 (+ homology models), distil_s0, distil_s1
# (+ self-distillation), opt_s0 (best recipe with optimised training). About 7.5 min per 3,000-step run on 2 CPUs.
# Usage: python strategies.py split | python strategies.py run <name> | python strategies.py refs | python strategies.py plot
import os, sys, json, time, copy, collections
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import af_model as A

OUT = os.path.join(A.W, 'strategies'); os.makedirs(OUT, exist_ok=True)
P = A.P; L = A.L
idx_of = {p['seq']: i for i, p in enumerate(P)}
ham = lambda a, b: sum(x != y for x, y in zip(a, b))

def make_split(seed=0):
    r = np.random.default_rng(seed); n = len(P); order = r.permutation(n)
    known = sorted(order[:round(0.4 * n)].tolist()); kset = set(known); kseq = {P[i]['seq']: i for i in known}
    cand = []
    for i in range(n):
        if i in kset: continue
        hits = [kseq[s] for s in P[i]['msa'][1:] if s in kseq]           # known proteins found by the sequence search
        if hits:
            best = min(hits, key=lambda k: ham(P[i]['seq'], P[k]['seq']))
            cand.append((ham(P[i]['seq'], P[best]['seq']), -len(hits), i, best))
    cand.sort(); n_h = round(0.3 * n)
    hom = {i: b for _, _, i, b in cand[:n_h]}
    unknown = sorted(set(range(n)) - kset - set(hom))
    # validation inside the known set, by fold (known folds only)
    kf = sorted({P[i]['fold'] for i in known}); r.shuffle(kf); vf = set(); nv = 0
    for f in kf:
        if nv >= 0.1 * len(known): break
        vf.add(f); nv += sum(P[i]['fold'] == f for i in known)
    val = [i for i in known if P[i]['fold'] in vf]; tr = [i for i in known if P[i]['fold'] not in vf]
    sp = dict(train=tr, val=val, homology={str(k): v for k, v in hom.items()}, unknown=unknown,
              n_with_hits=len(cand))
    json.dump(sp, open(f'{OUT}/split.json', 'w'))
    hm = np.mean([P[i]['fold'] == P[b]['fold'] for i, b in hom.items()])
    print(f'known {len(known)} (train {len(tr)}, val {len(val)}), homology {len(hom)} (of {len(cand)} with a known hit), unknown {len(unknown)}')
    print(f'homology models with the right fold (scored with the truth): {hm:.3f}')
    print('unknown proteins whose true fold is among known folds:', np.mean([P[i]['fold'] in {P[k]["fold"] for k in known} for i in unknown]).round(3))
    return sp

def load_split(): return json.load(open(f'{OUT}/split.json'))

def as_label(i, coords, fold):  # a training example with a given structure (not necessarily the truth)
    q = dict(P[i]); q['coords'] = np.asarray(coords, np.float32); q['fold'] = int(fold); return q

def train(tag, ex, steps=3000, B=16, lr=1e-3, seed=0, balanced=False, S=16, wd=1e-4, val=None):
    # keeps the checkpoint with the best validation exact-fold rate (ties: lDDT), checked every 250 steps
    torch.manual_seed(seed); A.rng = np.random.default_rng(seed); rng = A.rng
    model = A.LatticeFold(); opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best, best_sd, hist = (-1, -1), None, []
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    if balanced:
        c = collections.Counter(q['fold'] for q in ex); w = np.array([1.0 / c[q['fold']] for q in ex]); w /= w.sum()
    else: w = None
    t0 = time.time()
    for st in range(1, steps + 1):
        idx = rng.choice(len(ex), B, replace=False, p=w); Sb = int(rng.integers(1, S + 1))
        tg, ms, rm, xn = A.batch([ex[i] for i in idx], Sb)
        out = model(tg, ms, rm, n_rec=int(rng.integers(0, 3))); l, _ = A.losses(out, xn)
        opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if val is not None and (st % 250 == 0 or st == steps):
            v, _ = A.evaluate(model, val, S); hist.append((st, v['exact'], v['lddt']))
            if (v['exact'], v['lddt']) > best: best = (v['exact'], v['lddt']); best_sd = copy.deepcopy(model.state_dict()); best_st = st
            print(f'[{tag}] step {st} {time.time() - t0:.0f}s loss {l.item():.3f} val exact {v["exact"]:.3f} lddt {v["lddt"]:.3f}', flush=True)
    if best_sd is not None: model.load_state_dict(best_sd); print(f'[{tag}] kept step {best_st}', flush=True)
    model.eval(); torch.save(model.state_dict(), f'{OUT}/model_{tag}.pt')
    json.dump(dict(val_curve=hist, kept_step=best_st if best_sd is not None else steps), open(f'{OUT}/hist_{tag}.json', 'w'))
    return model

@torch.no_grad()
def predict(model, ids, S=16):
    model.eval(); res = {}
    for k in range(0, len(ids), 32):
        b = [P[i] for i in ids[k:k + 32]]; tg, ms, rm, xn = A.batch(b, S, train=False); o = model(tg, ms, rm, n_rec=3)
        pl = (o['plddt'].softmax(-1) * (torch.arange(10) + 0.5) / 10).sum(-1).mean(-1)
        for q, i in enumerate(ids[k:k + 32]):
            c, _ = A.snap(o['x'][q].numpy()); res[i] = dict(fold=int(c), plddt=float(pl[q]))
    return res

def score(model, sp):
    out = {}
    for g, ids in [('val', sp['val']), ('homology', [int(i) for i in sp['homology']]), ('unknown', sp['unknown'])]:
        s, _ = A.evaluate(model, [P[i] for i in ids], 16); out[g] = dict(exact=s['exact'], lddt=s['lddt'], n=len(ids))
    nh, nu = out['homology']['n'], out['unknown']['n']
    out['all60'] = dict(exact=(out['homology']['exact'] * nh + out['unknown']['exact'] * nu) / (nh + nu))
    return out

def known_examples(sp, which='train'): return [P[i] for i in sp[which]]

def run(name):
    sp = load_split(); f = f'{OUT}/res_{name}.json'
    if os.path.exists(f): print('done already', name); return
    base = known_examples(sp); V = known_examples(sp, 'val')
    if name in ('base_s0', 'base_s1'): m = train(name, base, seed=int(name[-1]), val=V)
    elif name == 'bal_s0': m = train(name, base, seed=0, balanced=True, val=V)
    elif name == 'hom_s0':
        hm = [as_label(int(i), P[b]['coords'], P[b]['fold']) for i, b in sp['homology'].items()]
        m = train(name, base + hm, seed=0, val=V)
    elif name.startswith('opt'):
        # training optimisation on the best data recipe so far (by validation): twice the steps, higher peak learning
        # rate and stronger weight decay, keeping the best validation checkpoint
        cands = [n for n in ['base_s0', 'base_s1', 'bal_s0', 'hom_s0', 'distil_s0', 'distil_s1'] if os.path.exists(f'{OUT}/res_{n}.json')]
        rs = {n: json.load(open(f'{OUT}/res_{n}.json')) for n in cands}; recipe = max(rs, key=lambda n: rs[n]['val']['exact'])
        ex = base; bal = recipe.startswith(('bal', 'distil')); keep = []
        if recipe.startswith('hom'): ex = base + [as_label(int(i), P[b]['coords'], P[b]['fold']) for i, b in sp['homology'].items()]
        if recipe.startswith('distil'):
            d = rs[recipe]['distil']; tm = A.LatticeFold(); tm.load_state_dict(torch.load(f'{OUT}/model_{d["teacher"]}.pt')); tm.eval()
            rest = [int(i) for i in sp['homology']] + sp['unknown']; pr = predict(tm, rest); keep = [i for i in rest if pr[i]['plddt'] >= d['threshold']]
            ex = base + [as_label(i, A.confs[pr[i]['fold']], pr[i]['fold']) for i in keep]
        info = dict(recipe=recipe, steps=6000, lr=2e-3, wd=1e-2); print('optimised training', info, flush=True)
        m = train(name, ex, steps=6000, lr=2e-3, wd=1e-2, seed=int(name[-1]), balanced=bal, val=V)
    elif name.startswith('distil'):
        rs = {n: json.load(open(f'{OUT}/res_{n}.json')) for n in ['base_s0', 'base_s1', 'bal_s0', 'hom_s0']}
        teacher = max(rs, key=lambda n: rs[n]['val']['exact'])
        tm = A.LatticeFold(); tm.load_state_dict(torch.load(f'{OUT}/model_{teacher}.pt')); tm.eval()
        # pLDDT threshold from the teacher on validation: lowest threshold where predictions above it are >= 85% exact
        pv = predict(tm, sp['val']); vals = sorted(pv.items(), key=lambda kv: -kv[1]['plddt']); thr = 1.0; ok = 0
        for k, (i, r) in enumerate(vals, 1):
            ok += r['fold'] == P[i]['fold']
            if k >= 10 and ok / k >= 0.85: thr = r['plddt']
        rest = [int(i) for i in sp['homology']] + sp['unknown']; pr = predict(tm, rest)
        keep = [i for i in rest if pr[i]['plddt'] >= thr]
        pseudo = [as_label(i, A.confs[pr[i]['fold']], pr[i]['fold']) for i in keep]
        info = dict(teacher=teacher, threshold=thr, kept=len(keep), of=len(rest),
                    kept_right=float(np.mean([pr[i]['fold'] == P[i]['fold'] for i in keep])) if keep else None)
        print('distillation', info, flush=True)
        m = train(name, base + pseudo, seed=int(name[-1]), balanced=True, val=V)
    res = score(m, sp); res['n_train'] = {'base_s0': len(base), 'base_s1': len(base), 'bal_s0': len(base),
                                          'hom_s0': len(base) + len(sp['homology'])}.get(name, len(base) + len(keep) if name.startswith('distil') else None)
    if name.startswith('distil'): res['distil'] = info
    if name.startswith('opt'): res['opt'] = info; res['n_train'] = len(ex)
    json.dump(res, open(f, 'w')); print(name, json.dumps(res), flush=True)

def plot():
    import csv, matplotlib
    matplotlib.use('Agg'); import matplotlib.pyplot as plt
    runs = ['base_s0', 'base_s1', 'bal_s0', 'hom_s0', 'distil_s0', 'distil_s1', 'opt_s0']
    R = {n: json.load(open(f'{OUT}/res_{n}.json')) for n in runs}; ref = json.load(open(f'{OUT}/res_refs.json'))
    names = {'base': 'Known only', 'bal': 'Fold-balanced', 'hom': '+ homology models', 'distil': '+ self-distillation', 'opt': 'Fold-balanced,\noptimised training'}
    docs = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'docs')
    with open(os.path.join(docs, 'strategies.csv'), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['strategy', 'seed', 'training_proteins', 'validation_right', 'homology_right', 'unknown_right', 'all60_right', 'homology_lddt', 'unknown_lddt'])
        for n, r in R.items():
            w.writerow([names[n.split('_')[0]].replace('\n', ' '), n[-1], r['n_train'], round(r['val']['exact'], 3), round(r['homology']['exact'], 3),
                        round(r['unknown']['exact'], 3), round(r['all60']['exact'], 3), round(r['homology']['lddt'], 3), round(r['unknown']['lddt'], 3)])
        w.writerow(['Copying the closest known homolog', '', '', '', round(ref['homology_models']['exact'], 3), '', '', '', ''])
    plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                         'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight'})
    order = ['base', 'bal', 'hom', 'distil', 'opt']; c_h, c_u = '#378ADD', '#D85A30'
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for k, key in enumerate(order):
        for n, r in R.items():
            if n.split('_')[0] != key: continue
            ax.plot(k - 0.12, 100 * r['homology']['exact'], 'o', color=c_h, ms=6, alpha=0.9)
            ax.plot(k + 0.12, 100 * r['unknown']['exact'], 's', color=c_u, ms=6, alpha=0.9)
    hm = 100 * ref['homology_models']['exact']
    ax.axhline(hm, color=c_h, ls=':', lw=1); ax.text(4.45, hm + 1, 'copying the closest known homolog', color=c_h, fontsize=8, ha='right', va='bottom')
    ax.set_xticks(range(len(order)), [names[k] for k in order]); ax.set_xlim(-0.5, 4.5); ax.set_ylim(min(30, 5 * int(hm // 5)), 95); ax.set_ylabel('Right fold (%)')
    ax.plot([], [], 'o', color=c_h, label=f"homology group ({R['opt_s0']['homology']['n']} proteins)"); ax.plot([], [], 's', color=c_u, label=f"unknown group ({R['opt_s0']['unknown']['n']} proteins)")
    ax.legend(loc='upper left', fontsize=8, frameon=False)
    ax.set_title(f"With {R['opt_s0']['n_train']} known structures, fold-balanced and longer training beats every data strategy", loc='left')
    fig.savefig(os.path.join(docs, 'strategies.png')); print('saved strategies.png and strategies.csv')

def score_refs():
    sp = load_split(); out = {}
    hom = [(int(i), b) for i, b in sp['homology'].items()]
    out['homology_models'] = dict(exact=float(np.mean([P[i]['fold'] == P[b]['fold'] for i, b in hom])))
    json.dump(out, open(f'{OUT}/res_refs.json', 'w')); print(json.dumps(out))

if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'split': make_split()
    elif cmd == 'run': run(sys.argv[2])
    elif cmd == 'refs': score_refs()
    elif cmd == 'plot': plot()
