// Data for the network-independent pictures of the workflow diagram (docs/workflow.svg), from the hidden physics:
// the example's native fold, its energy terms and spectrum, its MSA, and four example folds of the dataset.
// Usage: node workflow_universe.js work BBAABABABBAA   -> work/workflow_universe.json
const fs = require('fs'); const out = process.argv[2] || 'work', SEQ = process.argv[3] || 'BBAABABABBAA';
const F = {seed: 1, sc: 1.5, sb: 0.8, su: 0.4}, D = {}; let FF = null, ENUM = {}; const DX = [1, 0, -1, 0], DY = [0, 1, 0, -1];
eval(fs.readFileSync(__dirname + '/core.js', 'utf8')); makeFF();
const contacts = (E, c) => { const o = []; for (let q = E.cOff[c]; q < E.cOff[c + 1]; q++) o.push([E.cI[q], E.cJ[q]]); return o };
const data = JSON.parse(fs.readFileSync(out + '/data_N12_d2.json')), toS = q => Array.from(q).map(c => c === 'B' ? 1 : 0);
const f = fold(toS(SEQ)), E = f.E, {c3} = ctx(toS(SEQ)), t = terms(E, toS(SEQ), f.c);
let hi = -Infinity; for (const v of f.en) hi = Math.max(hi, v);
const nb = 24, bw = (hi - f.e) / nb, counts = new Array(nb).fill(0); for (const v of f.en) counts[Math.min(nb - 1, Math.floor((v - f.e) / bw))]++;
const prot = data.proteins.find(p => p.seq === SEQ);
const example = {seq: SEQ, protein: !!prot, coords: coords(E, f.c), energy: f.e, gap: f.gap, contacts_term: t.ec, bending: t.eb, burial: t.eu,
  contacts: contacts(E, f.c).map(([i, j]) => [i, j, FF.eps[c3[i] * 27 + c3[j]]]), spectrum: {lo: f.e, hi, counts}, msa: prot ? prot.msa.slice(0, 8) : []};
// four dataset examples: well-separated folds shared by several sequences, distinct from each other and from the example
const byFold = new Map(); data.proteins.forEach(p => { if (!byFold.has(p.fold)) byFold.set(p.fold, []); byFold.get(p.fold).push(p) });
const cand = [...byFold.entries()].filter(([c, ps]) => ps.length >= 2 && c !== f.c).map(([c, ps]) => ps.sort((a, b) => b.gap - a.gap)[0])
  .sort((a, b) => b.gap - a.gap);
const pick = [cand[3], cand[10], cand[25], cand[50]].map(p => ({seq: p.seq, gap: p.gap, coords: p.coords, members: byFold.get(p.fold).length,
  contacts: contacts(E, p.fold).map(([i, j]) => [i, j])}));
fs.writeFileSync(out + '/workflow_universe.json', JSON.stringify({example, dataset: pick}));
console.log('example', SEQ, 'protein:', !!prot, 'E', f.e.toFixed(2), 'gap', f.gap.toFixed(2), 'terms', t.ec.toFixed(2), t.eb.toFixed(2), t.eu.toFixed(2), '| dataset', pick.map(p => p.seq + ' ' + p.gap.toFixed(2)).join(', '));
