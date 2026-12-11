function mulberry(a){return()=>{a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296}}
function gauss(r){let u=0;while(u===0)u=r();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*r())}

// ---------- every self-avoiding walk with the first bond along +x ----------
function enumerate(N){if(ENUM[N])return ENUM[N];
  const turns=[],cOff=[0],cI=[],cJ=[],dirs=new Int8Array(N),occ=new Map(),xs=new Int16Array(N),ys=new Int16Array(N),key=(x,y)=>(x+64)*256+(y+64);
  occ.set(key(0,0),0);xs[1]=1;occ.set(key(1,0),1);dirs[0]=0;
  const rec=k=>{if(k===N-1){const t=new Uint8Array(N-2);for(let i=1;i<N-1;i++){const d=(dirs[i]-dirs[i-1]+4)%4;t[i-1]=d===0?0:d===1?1:2}turns.push(t);
      for(let i=0;i<N;i++)for(let q=0;q<4;q++){const j=occ.get(key(xs[i]+DX[q],ys[i]+DY[q]));if(j!==undefined&&j>i+1){cI.push(i);cJ.push(j)}}cOff.push(cI.length);return}
    for(let d=0;d<4;d++){if((d+2)%4===dirs[k-1])continue;const x=xs[k]+DX[d],y=ys[k]+DY[d],kk=key(x,y);if(occ.has(kk))continue;xs[k+1]=x;ys[k+1]=y;dirs[k]=d;occ.set(kk,k+1);rec(k+1);occ.delete(kk)}};
  if(N>2)rec(1);else{turns.push(new Uint8Array(0));cOff.push(0)}
  const nc=turns.length,T=new Uint8Array(nc*(N-2));turns.forEach((t,c)=>T.set(t,c*(N-2)));
  return ENUM[N]={N,nc,T,cOff:Int32Array.from(cOff),cI:Uint8Array.from(cI),cJ:Uint8Array.from(cJ)}}
function coords(E,c){const N=E.N,p=[[0,0],[1,0]];let d=0;for(let i=0;i<N-2;i++){const t=E.T[c*(N-2)+i];d=(d+(t===1?1:t===2?3:0))%4;const l=p[p.length-1];p.push([l[0]+DX[d],l[1]+DY[d]])}return p.slice(0,N)}
const contacts=(E,c)=>{const o=[];for(let q=E.cOff[c];q<E.cOff[c+1];q++)o.push([E.cI[q],E.cJ[q]]);return o};

// ---------- the hidden force field ----------
function makeFF(){const r=mulberry(F.seed*9973+17),v=Array.from({length:27},()=>[gauss(r),gauss(r)]);
  const eps=new Float64Array(27*27);for(let a=0;a<27;a++)for(let b=a;b<27;b++){const e=-F.sc*(v[a][0]*v[b][0]+0.5*v[a][1]*v[b][1])+0.3*F.sc*gauss(r);eps[a*27+b]=e;eps[b*27+a]=e}
  const tau=new Float64Array(243*3);for(let c=0;c<243;c++)for(let t=0;t<3;t++)tau[c*3+t]=F.sb*gauss(r);
  const kap=new Float64Array(27*4);for(let c=0;c<27;c++){const b=gauss(r);for(let n=0;n<4;n++)kap[c*4+n]=F.su*(b*n+0.5*gauss(r)*(n>=2?1:0))}
  FF={eps,tau,kap}}
const sym=v=>v===0?'A':v===1?'B':'·';
function ctx(seq){const N=seq.length,g=i=>i<0||i>=N?2:seq[i],c3=new Uint8Array(N),c5=new Uint8Array(N);
  for(let i=0;i<N;i++){c3[i]=g(i-1)*9+g(i)*3+g(i+1);c5[i]=g(i-2)*81+g(i-1)*27+g(i)*9+g(i+1)*3+g(i+2)}return{c3,c5}}
function energies(E,seq){const N=E.N,{c3,c5}=ctx(seq),out=new Float64Array(E.nc),nc=new Uint8Array(N);
  const tt=new Float64Array(Math.max(0,(N-2)*3));for(let i=1;i<N-1;i++)for(let t=0;t<3;t++)tt[(i-1)*3+t]=FF.tau[c5[i]*3+t];
  const ep=new Float64Array(N*N);for(let i=0;i<N;i++)for(let j=0;j<N;j++)ep[i*N+j]=FF.eps[c3[i]*27+c3[j]];
  const kp=new Float64Array(N*4);for(let i=0;i<N;i++)for(let n=0;n<4;n++)kp[i*4+n]=FF.kap[c3[i]*4+n];
  for(let c=0;c<E.nc;c++){let e=0;const o=c*(N-2);for(let i=0;i<N-2;i++)e+=tt[i*3+E.T[o+i]];nc.fill(0);
    for(let q=E.cOff[c];q<E.cOff[c+1];q++){const i=E.cI[q],j=E.cJ[q];e+=ep[i*N+j];nc[i]++;nc[j]++}
    for(let i=0;i<N;i++)e+=kp[i*4+nc[i]];out[c]=e}
  return out}
function terms(E,seq,c){const N=E.N,{c3,c5}=ctx(seq);let ec=0,eb=0,eu=0;const nc=new Uint8Array(N);
  for(let i=1;i<N-1;i++)eb+=FF.tau[c5[i]*3+E.T[c*(N-2)+i-1]];
  for(let q=E.cOff[c];q<E.cOff[c+1];q++){const i=E.cI[q],j=E.cJ[q];ec+=FF.eps[c3[i]*27+c3[j]];nc[i]++;nc[j]++}
  for(let i=0;i<N;i++)eu+=FF.kap[c3[i]*4+nc[i]];return{ec,eb,eu}}
function fold(seq){const E=enumerate(seq.length),en=energies(E,seq);let b=0,b2=Infinity;
  for(let c=1;c<E.nc;c++){if(en[c]<en[b]){b2=en[b];b=c}else if(en[c]<b2)b2=en[c]}
  return{E,en,c:b,e:en[b],gap:b2-en[b]}}
function pnat(f,T){let z=0;for(let c=0;c<f.en.length;c++)z+=Math.exp(-(f.en[c]-f.e)/T);return 1/z}
const parse=s=>Array.from(s.toUpperCase()).filter(ch=>ch==='A'||ch==='B').map(ch=>ch==='A'?0:1);
const str=seq=>seq.map(v=>v?'B':'A').join('');

