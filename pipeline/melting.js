// Melting temperature of every protein of the universe (the same calculation as docs/universe.html):
// T_m is where the Boltzmann population of the native fold falls to one half. Writes <out>/melting.json.
const fs=require('fs');const out=process.argv[2],N=12,GAP=0.3;
const F={seed:1,sc:1.5,sb:0.8,su:0.4},D={};let FF=null,ENUM={};const DX=[1,0,-1,0],DY=[0,1,0,-1];
eval(fs.readFileSync(__dirname+'/core.js','utf8'));const str=s=>s.map(v=>v?'B':'A').join('');
// non-native energies binned 0.02 wide, each bin at its mean energy; bisection on a geometric grid
function tmelt(f){const w=0.02,nb=2048,n=new Float64Array(nb),sm=new Float64Array(nb);
  for(let c=0;c<f.en.length;c++){if(c===f.c)continue;const d=f.en[c]-f.e,k=Math.min(nb-1,Math.floor(d/w));n[k]++;sm[k]+=d}
  const ks=[],ms=[];for(let k=0;k<nb;k++)if(n[k]){ks.push(n[k]);ms.push(sm[k]/n[k])}
  const p=T=>{let z=1;for(let q=0;q<ks.length;q++)z+=ks[q]*Math.exp(-ms[q]/T);return 1/z};
  let lo=0.005,hi=10;if(p(lo)<0.5)return 0;if(p(hi)>=0.5)return hi;
  for(let it=0;it<40;it++){const m=Math.sqrt(lo*hi);if(p(m)>=0.5)lo=m;else hi=m}return Math.sqrt(lo*hi)}
makeFF();const recs=[],all=[];
for(let m=0;m<2**N;m++){const s=Array.from({length:N},(_,i)=>(m>>i)&1),f=fold(s),tm=+tmelt(f).toFixed(4);
  if(f.gap>=GAP)recs.push({seq:str(s),gap:+f.gap.toFixed(4),tm});
  all.push({seq:str(s),gap:+f.gap.toFixed(4),e:+f.e.toFixed(4),tm,xy:coords(f.E,f.c)})}   // every sequence, folding or not
fs.writeFileSync(out+'/all_sequences.json',JSON.stringify(all));
fs.writeFileSync(out+'/melting.json',JSON.stringify(recs));
// the running example's full energy spectrum, for the density of states and p_nat(T) on the Exact folding page
{const EX='BBAABABABBAA',f=fold([...EX].map(c=>c==='B'?1:0));
 fs.writeFileSync(out+'/example_spectrum.json',JSON.stringify({seq:EX,native:f.c,e:f.e,gap:f.gap,en:Array.from(f.en,v=>+v.toFixed(5))}))}
const t=recs.map(r=>r.tm).sort((a,b)=>a-b);console.log('proteins',recs.length,'T_m min',t[0],'median',t[t.length>>1],'max',t[t.length-1]);
