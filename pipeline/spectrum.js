// Energy of every conformation for one sequence, with the coordinates of chosen conformations.
// node spectrum.js SEQUENCE OUT.json [conformation index ...]   (the native fold is always included)
const fs=require('fs');const N=12;const F={seed:1,sc:1.5,sb:0.8,su:0.4},D={};let FF=null,ENUM={};const DX=[1,0,-1,0],DY=[0,1,0,-1];
eval(fs.readFileSync(__dirname+'/core.js','utf8'));makeFF();
const [seq,out,...extra]=process.argv.slice(2);const s=fold([...seq].map(c=>c==='B'?1:0));
const xy={};for(const c of [s.c,...extra.map(Number)])xy[c]=coords(s.E,c);
fs.writeFileSync(out,JSON.stringify({seq,native:s.c,e:s.e,gap:s.gap,en:Array.from(s.en,v=>+v.toFixed(5)),xy}));
