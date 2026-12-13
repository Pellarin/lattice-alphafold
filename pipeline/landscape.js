// The conformational ensemble of every sequence at one temperature: how many conformations it spreads over and how different they are.
// node landscape.js OUT_DIR [T]   ->  OUT_DIR/landscape.json, one record per sequence:
//   gap, emin; neff = exp(Boltzmann entropy), the effective number of conformations at T;
//   pg = population of the ground state; rmsd = Boltzmann-mean RMSD to the ground state (rotation + translation, no reflection);
//   nc = Boltzmann-mean number of contacts; second = RMSD of the second-lowest conformation to the ground state; nlow = conformations within 0.3.
const fs=require('fs');const out=process.argv[2],T=+(process.argv[3]||0.46),N=12;
const F={seed:1,sc:1.5,sb:0.8,su:0.4},D={};let FF=null,ENUM={};const DX=[1,0,-1,0],DY=[0,1,0,-1];
eval(fs.readFileSync(__dirname+'/core.js','utf8'));makeFF();
const E=enumerate(N),K=E.T.length/(N-2),X=new Float64Array(K*N*2),SQ=new Float64Array(K),NC=new Int32Array(K);
for(let c=0;c<K;c++){const p=coords(E,c);let mx=0,my=0;p.forEach(q=>{mx+=q[0];my+=q[1]});mx/=N;my/=N;let s=0;
  p.forEach((q,i)=>{const x=q[0]-mx,y=q[1]-my;X[(c*N+i)*2]=x;X[(c*N+i)*2+1]=y;s+=x*x+y*y});SQ[c]=s;NC[c]=E.cOff[c+1]-E.cOff[c]}
function rmsd(a,b){let A=0,B=0;for(let i=0;i<N;i++){const ax=X[(a*N+i)*2],ay=X[(a*N+i)*2+1],bx=X[(b*N+i)*2],by=X[(b*N+i)*2+1];A+=ax*bx+ay*by;B+=ax*by-ay*bx}
  return Math.sqrt(Math.max(0,(SQ[a]+SQ[b]-2*Math.hypot(A,B))/N))}
const recs=[];
for(let m=0;m<2**N;m++){const s=Array.from({length:N},(_,i)=>(m>>i)&1),f=fold(s),en=f.en;
  let z=0;for(let c=0;c<K;c++)z+=Math.exp(-(en[c]-f.e)/T);
  let S=0,r=0,nc=0,second=-1,e2=Infinity,nlow=0;
  for(let c=0;c<K;c++){const d=en[c]-f.e,p=Math.exp(-d/T)/z;if(d<0.3)nlow++;if(c!==f.c&&en[c]<e2){e2=en[c];second=c}
    if(p<1e-7)continue;S-=p*Math.log(p);r+=p*rmsd(c,f.c);nc+=p*NC[c]}
  recs.push({seq:s.map(v=>v?'B':'A').join(''),gap:+f.gap.toFixed(4),emin:+f.e.toFixed(4),neff:+Math.exp(S).toFixed(2),pg:+(1/z).toFixed(4),
    rmsd:+r.toFixed(3),nc:+nc.toFixed(2),ncg:NC[f.c],second:+rmsd(second,f.c).toFixed(3),nlow,c:f.c,c2:second})}
fs.writeFileSync(out+'/landscape.json',JSON.stringify(recs));console.log('sequences',recs.length,'T',T);
