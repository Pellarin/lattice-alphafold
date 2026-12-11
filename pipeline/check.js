// Compare the JS forward pass with PyTorch reference outputs.
const fs=require('fs'),{makeNet}=require('./engine.js');const dir=process.argv[2];
const man=JSON.parse(fs.readFileSync(dir+'/msa_pae.json')),buf=new Float32Array(fs.readFileSync(dir+'/msa_pae.bin').buffer.slice(0));
const net=makeNet(buf,man),refs=JSON.parse(fs.readFileSync(dir+'/refs.json'));let worst={x:0,pl:0,pae:0,pc:0};
for(const r of refs){const msa=r.msa.filter(row=>row.some(v=>v!==2)),t0=Date.now(),o=net.run(r.tgt,msa,3),ms=Date.now()-t0;
  let dx=0;o.recs.forEach((rec,ri)=>rec.traj.forEach((x,li)=>x.forEach((p,i)=>{dx=Math.max(dx,Math.abs(p[0]-r.traj[ri][li][i][0]),Math.abs(p[1]-r.traj[ri][li][i][1]))})));
  const dpl=Math.max(...o.plddt.map((v,i)=>Math.abs(v-r.plddt[i]))),dpc=Math.max(...o.pcontact.flat().map((v,k)=>Math.abs(v-r.pc.flat()[k])));
  worst.x=Math.max(worst.x,dx);worst.pl=Math.max(worst.pl,dpl);worst.pc=Math.max(worst.pc,dpc);console.log('rows',msa.length,'ms',ms,'max|dx|',dx.toExponential(2),'pLDDT',dpl.toExponential(2),'P(contact)',dpc.toExponential(2))}
console.log('worst',JSON.stringify(worst));
