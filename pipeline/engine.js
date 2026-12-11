// Forward pass of the lattice mini-AlphaFold in plain JavaScript (mirrors af_model.py, batch of one, no MSA padding).
function makeNet(buf, man) {
  const L = 12, H = 4, CA = 8, IH = 4, IC = 16, PQ = 4, PV = 4;
  const BINS = [], PAE_BINS = [];
  for (let k = 0; k < 17; k++) BINS.push(1.25 + 0.5 * k);
  for (let k = 0; k < 15; k++) PAE_BINS.push(0.25 + 0.25 * k);
  const P = n => { const e = man[n]; if (!e) throw new Error('missing weight ' + n); const sz = e[1].reduce((a, b) => a * b, 1); return { d: buf.subarray(e[0], e[0] + sz), sh: e[1] } };
  const has = n => !!man[n];
  const lin = (x, R, nm) => {
    const w = P(nm + '.weight'), b = has(nm + '.bias') ? P(nm + '.bias').d : null, O = w.sh[0], I = w.sh[1], y = new Float32Array(R * O), W = w.d;
    for (let r = 0; r < R; r++) { const xo = r * I; for (let o = 0; o < O; o++) { let s = b ? b[o] : 0; const wo = o * I; for (let k = 0; k < I; k++) s += x[xo + k] * W[wo + k]; y[r * O + o] = s } }
    return y
  };
  const ln = (x, R, nm) => {
    const w = P(nm + '.weight').d, b = P(nm + '.bias').d, D = w.length, y = new Float32Array(R * D);
    for (let r = 0; r < R; r++) { let m = 0, v = 0; for (let k = 0; k < D; k++) m += x[r * D + k]; m /= D; for (let k = 0; k < D; k++) { const d = x[r * D + k] - m; v += d * d } v /= D; const iv = 1 / Math.sqrt(v + 1e-5);
      for (let k = 0; k < D; k++) y[r * D + k] = (x[r * D + k] - m) * iv * w[k] + b[k] }
    return y
  };
  const sig = v => 1 / (1 + Math.exp(-v));
  const addIn = (a, b) => { for (let k = 0; k < a.length; k++) a[k] += b[k]; return a };
  const trans = (x, R, nm) => { const h = lin(ln(x, R, nm + '.net.0'), R, nm + '.net.1'); for (let k = 0; k < h.length; k++) if (h[k] < 0) h[k] = 0; return lin(h, R, nm + '.net.3') };
  const softmaxIn = (a, o, n, st = 1) => { let m = -Infinity; for (let k = 0; k < n; k++) m = Math.max(m, a[o + k * st]); let s = 0; for (let k = 0; k < n; k++) { const e = Math.exp(a[o + k * st] - m); a[o + k * st] = e; s += e } for (let k = 0; k < n; k++) a[o + k * st] /= s };
  const cm = P('mm.weight').sh[1], cz = P('zi.weight').sh[1], cs = P('single.weight').sh[0];

  function rowAttn(m, z, S, nm, keep) {
    const x = ln(m, S * L, nm + '.ln'), qkvg = lin(x, S * L, nm + '.qkvg'), zb = lin(ln(z, L * L, nm + '.lz'), L * L, nm + '.b'), HC = H * CA, out = new Float32Array(S * L * HC), lg = new Float32Array(L), att = keep ? new Float32Array(L * L) : null;
    const g = (s, i, a, h, c) => qkvg[(s * L + i) * 4 * HC + a * HC + h * CA + c];
    for (let s = 0; s < S; s++) for (let h = 0; h < H; h++) for (let i = 0; i < L; i++) {
      for (let j = 0; j < L; j++) { let d = 0; for (let c = 0; c < CA; c++) d += g(s, i, 0, h, c) * g(s, j, 1, h, c); lg[j] = d / Math.sqrt(CA) + zb[(i * L + j) * H + h] }
      softmaxIn(lg, 0, L); if (att) for (let j = 0; j < L; j++) att[i * L + j] += lg[j] / (S * H);
      for (let c = 0; c < CA; c++) { let v = 0; for (let j = 0; j < L; j++) v += lg[j] * g(s, j, 2, h, c); out[(s * L + i) * HC + h * CA + c] = sig(g(s, i, 3, h, c)) * v }
    }
    return { y: lin(out, S * L, nm + '.o'), att }
  }
  function colAttn(m, S, nm) {
    const x = ln(m, S * L, nm + '.ln'), qkvg = lin(x, S * L, nm + '.qkvg'), HC = H * CA, out = new Float32Array(S * L * HC), lg = new Float32Array(S);
    const g = (s, i, a, h, c) => qkvg[(s * L + i) * 4 * HC + a * HC + h * CA + c];
    for (let i = 0; i < L; i++) for (let h = 0; h < H; h++) for (let s = 0; s < S; s++) {
      for (let t = 0; t < S; t++) { let d = 0; for (let c = 0; c < CA; c++) d += g(s, i, 0, h, c) * g(t, i, 1, h, c); lg[t] = d / Math.sqrt(CA) }
      softmaxIn(lg, 0, S);
      for (let c = 0; c < CA; c++) { let v = 0; for (let t = 0; t < S; t++) v += lg[t] * g(t, i, 2, h, c); out[(s * L + i) * HC + h * CA + c] = sig(g(s, i, 3, h, c)) * v }
    }
    return lin(out, S * L, nm + '.o')
  }
  function opm(m, S, nm) {
    const x = ln(m, S * L, nm + '.ln'), a = lin(x, S * L, nm + '.a'), b = lin(x, S * L, nm + '.b'), c8 = a.length / (S * L), o = new Float32Array(L * L * c8 * c8);
    for (let i = 0; i < L; i++) for (let j = 0; j < L; j++) for (let c = 0; c < c8; c++) for (let d = 0; d < c8; d++) { let v = 0; for (let s = 0; s < S; s++) v += a[(s * L + i) * c8 + c] * b[(s * L + j) * c8 + d]; o[((i * L + j) * c8 + c) * c8 + d] = v / S }
    return lin(o, L * L, nm + '.o')
  }
  function triMul(z, nm, out) {
    const x = ln(z, L * L, nm + '.ln'), p = lin(x, L * L, nm + '.p'), C = p.length / (L * L * 4), a = new Float32Array(L * L * C), b = new Float32Array(L * L * C);
    for (let r = 0; r < L * L; r++) for (let c = 0; c < C; c++) { const o = r * 4 * C; a[r * C + c] = sig(p[o + C + c]) * p[o + c]; b[r * C + c] = sig(p[o + 3 * C + c]) * p[o + 2 * C + c] }
    const t = new Float32Array(L * L * C);
    for (let i = 0; i < L; i++) for (let j = 0; j < L; j++) for (let c = 0; c < C; c++) { let v = 0; for (let k = 0; k < L; k++) v += out ? a[(i * L + k) * C + c] * b[(j * L + k) * C + c] : a[(k * L + i) * C + c] * b[(k * L + j) * C + c]; t[(i * L + j) * C + c] = v }
    const o = lin(ln(t, L * L, nm + '.lo'), L * L, nm + '.o'), g = lin(x, L * L, nm + '.g');
    for (let k = 0; k < o.length; k++) o[k] *= sig(g[k]);
    return o
  }
  function ipa(x, zz, R, t, keep) {
    const nm = 'sm.ipa', qkv = lin(x, L, nm + '.qkv'), qkp = lin(x, L, nm + '.qkp'), vp = lin(x, L, nm + '.vp'), bz = lin(zz, L * L, nm + '.bz'), gam = P(nm + '.gamma').d;
    const HC = IH * IC, glob = (i, px, py) => [R[i][0] * px + R[i][1] * py + t[i][0], R[i][2] * px + R[i][3] * py + t[i][1]];
    const qg = [], kg = [], vg = [];
    for (let i = 0; i < L; i++) { qg.push([]); kg.push([]); vg.push([]);
      for (let h = 0; h < IH; h++) { for (let p = 0; p < PQ; p++) { const oq = i * 2 * IH * PQ * 2 + h * PQ * 2 + p * 2, ok = oq + IH * PQ * 2; qg[i].push(glob(i, qkp[oq], qkp[oq + 1])); kg[i].push(glob(i, qkp[ok], qkp[ok + 1])) }
        for (let p = 0; p < PV; p++) { const ov = i * IH * PV * 2 + h * PV * 2 + p * 2; vg[i].push(glob(i, vp[ov], vp[ov + 1])) } } }
    const wC = Math.sqrt(2 / (9 * PQ)), sp = v => Math.log1p(Math.exp(v)), outD = IH * (IC + cz + PV * 3), out = new Float32Array(L * outD), lg = new Float32Array(L), att = keep ? new Float32Array(L * L) : null;
    for (let i = 0; i < L; i++) for (let h = 0; h < IH; h++) {
      for (let j = 0; j < L; j++) { let d = 0; for (let c = 0; c < IC; c++) d += qkv[i * 3 * HC + h * IC + c] * qkv[j * 3 * HC + HC + h * IC + c]; let d2 = 0;
        for (let p = 0; p < PQ; p++) { const a = qg[i][h * PQ + p], b = kg[j][h * PQ + p]; d2 += (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 }
        lg[j] = Math.sqrt(1 / 3) * (d / Math.sqrt(IC) + bz[(i * L + j) * IH + h] - sp(gam[h]) * wC / 2 * d2) }
      softmaxIn(lg, 0, L); if (att) for (let j = 0; j < L; j++) att[i * L + j] += lg[j] / IH;
      const o0 = i * outD;
      for (let c = 0; c < IC; c++) { let v = 0; for (let j = 0; j < L; j++) v += lg[j] * qkv[j * 3 * HC + 2 * HC + h * IC + c]; out[o0 + h * IC + c] = v }
      for (let c = 0; c < cz; c++) { let v = 0; for (let j = 0; j < L; j++) v += lg[j] * zz[(i * L + j) * cz + c]; out[o0 + IH * IC + h * cz + c] = v }
      for (let p = 0; p < PV; p++) { let gx = 0, gy = 0; for (let j = 0; j < L; j++) { gx += lg[j] * vg[j][h * PV + p][0]; gy += lg[j] * vg[j][h * PV + p][1] }
        const dx = gx - t[i][0], dy = gy - t[i][1], lx = R[i][0] * dx + R[i][2] * dy, ly = R[i][1] * dx + R[i][3] * dy, base = o0 + IH * IC + IH * cz;
        out[base + h * PV * 2 + p * 2] = lx; out[base + h * PV * 2 + p * 2 + 1] = ly; out[base + IH * PV * 2 + h * PV + p] = Math.hypot(lx, ly) }
    }
    return { y: lin(out, L, nm + '.o'), att }
  }
  function structure(s, z, keep) {
    let x = lin(ln(s, L, 'sm.ls'), L, 'sm.inp'); const zz = ln(z, L * L, 'sm.lz');
    let R = Array.from({ length: L }, () => [1, 0, 0, 1]), t = Array.from({ length: L }, () => [0, 0]); const traj = []; let att = null;
    for (let l = 0; l < 4; l++) {
      const ip = ipa(x, zz, R, t, keep && l === 3); if (ip.att) att = ip.att;
      x = ln(addIn(x, ip.y), L, 'sm.l1'); x = ln(addIn(x, trans(x, L, 'sm.tr')), L, 'sm.l2'); const u = lin(x, L, 'sm.bb');
      const nR = [], nt = [];
      for (let i = 0; i < L; i++) { const r = R[i], du = [u[i * 3 + 1], u[i * 3 + 2]], th = u[i * 3], c = Math.cos(th), sn = Math.sin(th);
        nt.push([t[i][0] + r[0] * du[0] + r[1] * du[1], t[i][1] + r[2] * du[0] + r[3] * du[1]]);
        nR.push([r[0] * c + r[1] * sn, -r[0] * sn + r[1] * c, r[2] * c + r[3] * sn, -r[2] * sn + r[3] * c]) }
      R = nR; t = nt; traj.push({ x: t.map(p => p.slice()), R: R.map(r => r.slice()) })
    }
    return { x, traj, att }
  }
  // tgt: Int array (L); msa: array of S arrays (L) with tokens 0=A 1=B; returns per-recycle internals and final heads
  function run(tgt, msa, nRec = 3, onRecycle) {
    const S = msa.length, recs = []; let pm0 = null, pz = null, px = null, z = null, sm = null;
    const mm = P('mm.weight').d, mt = P('mt.weight').d, zi = P('zi.weight').d, zj = P('zj.weight').d, rp = P('rp.weight').d, rd = P('rd.weight').d;
    for (let r = 0; r <= nRec; r++) {
      let m = new Float32Array(S * L * cm); z = new Float32Array(L * L * cz);
      for (let s = 0; s < S; s++) for (let i = 0; i < L; i++) for (let c = 0; c < cm; c++) m[(s * L + i) * cm + c] = mm[msa[s][i] * cm + c] + mt[tgt[i] * cm + c];
      for (let i = 0; i < L; i++) for (let j = 0; j < L; j++) for (let c = 0; c < cz; c++) z[(i * L + j) * cz + c] = zi[tgt[i] * cz + c] + zj[tgt[j] * cz + c] + rp[(i - j + L - 1) * cz + c];
      if (pm0) {
        const a = ln(pm0, L, 'rm'); for (let k = 0; k < L * cm; k++) m[k] += a[k];
        const b = ln(pz, L * L, 'rz'); for (let k = 0; k < b.length; k++) z[k] += b[k];
        for (let i = 0; i < L; i++) for (let j = 0; j < L; j++) { const d = Math.hypot(px[i][0] - px[j][0], px[i][1] - px[j][1]); let bi = 0; while (bi < BINS.length && BINS[bi] < d) bi++; for (let c = 0; c < cz; c++) z[(i * L + j) * cz + c] += rd[bi * cz + c] }
      }
      let rowAtt = null; const nb = Object.keys(man).filter(k => /^blocks\.\d+\.row\.o\.weight$/.test(k)).length;
      for (let bk = 0; bk < nb; bk++) { const nm = 'blocks.' + bk;
        const ra = rowAttn(m, z, S, nm + '.row', bk === nb - 1); addIn(m, ra.y); if (ra.att) rowAtt = ra.att;
        addIn(m, colAttn(m, S, nm + '.col')); addIn(m, trans(m, S * L, nm + '.tm'));
        addIn(z, opm(m, S, nm + '.opm')); addIn(z, triMul(z, nm + '.tout', true)); addIn(z, triMul(z, nm + '.tin', false)); addIn(z, trans(z, L * L, nm + '.tz')) }
      const m0 = m.slice(0, L * cm); sm = structure(lin(m0, L, 'single'), z, true);
      pm0 = m0; pz = z.slice(); px = sm.traj[3].x;
      const rec = { traj: sm.traj.map(q => q.x), m0, z: z.slice(), s: sm.x, rowAtt, ipaAtt: sm.att }; recs.push(rec); if (onRecycle) onRecycle(r, rec);
    }
    // heads on the last recycle
    const zs = new Float32Array(L * L * cz); for (let i = 0; i < L; i++) for (let j = 0; j < L; j++) for (let c = 0; c < cz; c++) zs[(i * L + j) * cz + c] = 0.5 * (z[(i * L + j) * cz + c] + z[(j * L + i) * cz + c]);
    const dist = lin(zs, L * L, 'dist'), nd = dist.length / (L * L); for (let r = 0; r < L * L; r++) softmaxIn(dist, r * nd, nd);
    const pae = lin(z, L * L, 'pae'), np = pae.length / (L * L); for (let r = 0; r < L * L; r++) softmaxIn(pae, r * np, np);
    const h = lin(ln(sm.x, L, 'plddt.0'), L, 'plddt.1'); for (let k = 0; k < h.length; k++) if (h[k] < 0) h[k] = 0; const pl = lin(h, L, 'plddt.3'), nl = pl.length / L; for (let i = 0; i < L; i++) softmaxIn(pl, i * nl, nl);
    const plddt = Array.from({ length: L }, (_, i) => { let v = 0; for (let k = 0; k < nl; k++) v += pl[i * nl + k] * (k + 0.5) / nl; return v });
    const paeC = [0.125]; for (let k = 1; k < np - 1; k++) paeC.push(PAE_BINS[k - 1] + 0.125); paeC.push(4.0);
    const paeE = Array.from({ length: L }, (_, i) => Array.from({ length: L }, (_, j) => { let v = 0; for (let k = 0; k < np; k++) v += pae[(i * L + j) * np + k] * paeC[k]; return v }));
    const pcontact = Array.from({ length: L }, (_, i) => Array.from({ length: L }, (_, j) => dist[(i * L + j) * nd]));
    let ptm = 0; for (let i = 0; i < L; i++) { let v = 0; for (let j = 0; j < L; j++) for (let k = 0; k < np; k++) v += pae[(i * L + j) * np + k] / (1 + paeC[k] ** 2); ptm = Math.max(ptm, v / L) }
    return { recs, x: recs[recs.length - 1].traj[3], plddt, pae: paeE, pcontact, ptm }
  }
  return { run, L }
}
if (typeof module !== 'undefined') module.exports = { makeNet };
