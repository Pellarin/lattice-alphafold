// Sequence "database" for the inference page: for each of the 2^12 sequences, its ground-state fold, gap,
// and an MSA built by the training rule (sequences whose ground state is within DELTA of being this fold), 32 closest rows.
const fs=require('fs');const out=process.argv[2],N=12,DELTA=2.0;
const F={seed:1,sc:1.5,sb:0.8,su:0.4},D={};let FF=null,ENUM={};const DX=[1,0,-1,0],DY=[0,1,0,-1];
eval(fs.readFileSync(__dirname+'/core.js','utf8'));
makeFF();const E=enumerate(N),NS=2**N,seqs=[],emin=new Float64Array(NS),nat=new Int32Array(NS),gap=new Float64Array(NS);
for(let m=0;m<NS;m++){const s=Array.from({length:N},(_,i)=>(m>>i)&1),f=fold(s);seqs.push(s);emin[m]=f.e;nat[m]=f.c;gap[m]=f.gap}
const folds=[...new Set(nat)],fidx=new Map(folds.map((c,i)=>[c,i])),NF=folds.length,EX=new Float32Array(NS*NF);
for(let m=0;m<NS;m++){const en=energies(E,seqs[m]);for(let k=0;k<NF;k++)EX[m*NF+k]=en[folds[k]]}
const code=s=>s.reduce((a,v,i)=>a|(v<<i),0);
const db=[];for(let m=0;m<NS;m++){const k=fidx.get(nat[m]),cand=[];for(let s=0;s<NS;s++){if(s===m)continue;const d=EX[s*NF+k]-emin[s];if(d<=DELTA)cand.push([d,s])}
  cand.sort((a,b)=>a[0]-b[0]);db.push({f:nat[m],g:+gap[m].toFixed(3),e:+emin[m].toFixed(3),n:cand.length,msa:cand.slice(0,32).map(c=>c[1])})}
fs.writeFileSync(out+'/db_N12.json',JSON.stringify({N,delta:DELTA,note:'index m encodes the sequence: residue i is B if bit i of m is set, else A',seqs:db}));
console.log('ground folds',NF,'median family size',db.map(d=>d.n).sort((a,b)=>a-b)[NS>>1]);
