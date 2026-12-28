const fs=require('node:fs'),path=require('node:path')
const input=path.resolve(process.argv[2]||''),out=process.env.MOV3D_OUTPUT
if(fs.existsSync(out))throw Error('Output exists: '+out)
require('./cv.js').then(async cv=>{
 const stream=require('./decoder.cjs')(input,'rgb24')
 try{
 if(process.argv[3]==='plate'){
  const plate=require('./plate.js')
  const frames=[]
  for await(const rgb of stream)frames.push(plate(cv,rgb,3))
  if(!frames.some(p=>p.estimated))throw Error("No plate")
  fs.writeFileSync(out,JSON.stringify({frames}),{flag:'wx'})
  return
 }
 const obs=[]
 const d=await require('./sequence.js')(cv,require('./solve.js'),Infinity,async()=>{
 const {value:rgb,done}=await stream.next();if(done)return
 obs.push(require('./object.js').redBody(rgb,3))
 const y=Buffer.alloc(129600)
 for(let k=0,j=0;k<y.length;k++,j+=3)y[k]=(77*rgb[j]+150*rgb[j+1]+29*rgb[j+2]+128)>>8
 return y
 },obs)
 if(!d.frames.some(Boolean))throw Error('No camera pose')
 fs.writeFileSync(out,JSON.stringify(d),{flag:'wx'})
 console.log('Saved',out,d.frames.filter(Boolean).length,d.cloud.length)
 }catch(e){console.error(String(e));process.exitCode=1}finally{await stream.return()}
})
