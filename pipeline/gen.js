// Dataset for the lattice AlphaFold: native folds of all 2^N sequences and fold-compatible MSAs.
// Uses the exact hidden force field of the "Lattice Protein Universe" page (core.js copied from it).
const fs=require('fs');const out=process.argv[2],N=+process.argv[3]||12,DELTA=+process.argv[4]||0.5,GAP=0.3;
const F={seed:1,sc:1.5,sb:0.8,su:0.4},D={};let FF=null,ENUM={};const DX=[1,0,-1,0],DY=[0,1,0,-1];
eval(fs.readFileSync(__dirname+'/core.js','utf8'));const str=s=>s.map(v=>v?'B':'A').join('');
makeFF();const E=enumerate(N),NS=2**N;
const seqs=[],emin=new Float64Array(NS),nat=new Int32Array(NS),gap=new Float64Array(NS);
for(let m=0;m<NS;m++){const s=Array.from({length:N},(_,i)=>(m>>i)&1),f=fold(s);seqs.push(s);emin[m]=f.e;nat[m]=f.c;gap[m]=f.gap}
const prot=[];for(let m=0;m<NS;m++)if(gap[m]>=GAP)prot.push(m);
const folds=[...new Set(prot.map(m=>nat[m]))];const fidx=new Map(folds.map((c,i)=>[c,i]));
// energy of every sequence in every native fold
const EX=new Float64Array(NS*folds.length);
for(let m=0;m<NS;m++){const en=energies(E,seqs[m]);folds.forEach((c,k)=>EX[m*folds.length+k]=en[c])}
const recs=prot.map(m=>{const k=fidx.get(nat[m]),cand=[];for(let s=0;s<NS;s++){const d=EX[s*folds.length+k]-emin[s];if(s!==m&&d<=DELTA)cand.push([d,s])}
  cand.sort((a,b)=>a[0]-b[0]);return{q:m,seq:str(seqs[m]),fold:nat[m],gap:+gap[m].toFixed(4),energy:+emin[m].toFixed(4),coords:coords(E,nat[m]),
    msa:[str(seqs[m]),...cand.map(c=>str(seqs[c[1]]))],msa_margin:[0,...cand.map(c=>+c[0].toFixed(3))]}});
// every conformation, for snapping predictions to the lattice
const allc=new Int8Array(E.nc*N*2);for(let c=0;c<E.nc;c++)coords(E,c).forEach((p,i)=>{allc[(c*N+i)*2]=p[0];allc[(c*N+i)*2+1]=p[1]});
fs.writeFileSync(out+'/confs_N'+N+'.bin',Buffer.from(allc.buffer));
fs.writeFileSync(out+'/data_N'+N+'_d'+DELTA+'.json',JSON.stringify({N,delta:DELTA,gap_min:GAP,ff:F,n_seq:NS,n_conf:E.nc,proteins:recs}));
console.log('N',N,'proteins',recs.length,'folds',folds.length,'confs',E.nc);
