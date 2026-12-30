const fs=require('node:fs'),path=require('node:path')
const input=path.resolve(process.argv[2]||''),out=process.env.MOV3D_OUTPUT
if(fs.existsSync(out))throw Error('Output exists: '+out)
// With MOV3D_PROGRESS=1 the app gets one line per step on the standard output.
const report=require('./progress.cjs')(process.env.MOV3D_PROGRESS==='1'?s=>process.stdout.write(s):null)
require('./cv.js').then(async cv=>{
 report('read')
 const decode=require('./decoder.cjs'),size=decode.gridOf(input)
 // The stretch chosen in the app. The results still have one entry per frame of the whole video.
 let range=require('./range.cjs')()
 const total=range&&require('./frames.cjs').count(input)
 if(range){
  range=[range[0],Math.min(range[1],total-1)]
  if(range[1]<=range[0])throw Error(require('./lang.cjs')('Trecho fora do vídeo.','The range is outside the video.'))
  report.first=range[0]
 }
 report.size(size)
 // People in front of the camera are masked out: only the scenery says how the camera moved.
 const found=process.argv[3]!=='plate'&&await require('./people.cjs').apart(input,size)
 const source=decode(input,'rgb24',size,range),stream=found?found.frames(source):source,masks=[]
 // Repeated frames are not tracked: nothing moves between them, and it must not count as no motion.
 const once=decode.once(size,range?range[0]:0)
 try{
 if(process.argv[3]==='plate'){
  const plate=require('./plate.js')
  const frames=[]
  for await(const rgb of stream)frames.push(plate(cv,rgb,3,size))
  if(!frames.some(p=>p.estimated))throw Error("No plate")
  fs.writeFileSync(out,JSON.stringify({width:size[0],height:size[1],frames}),{flag:'wx'})
  return
 }
 const obs=[]
 let hidden=0
 const d=await require('./sequence.js')(cv,require('./solve.js'),Infinity,async i=>{
 let value,done,rgb
 do{({value,done}=await stream.next());if(done)return;rgb=found?value.rgb:value}while(!once.take(rgb))
 if(found){masks[i]=value.mask;delete masks[i-3];let n=0;for(const v of value.mask)if(v)n++;hidden+=n/value.mask.length}
 obs.push(require('./object.js').redBody(rgb,3,size[0]))
 return decode.luma(rgb)
 },obs,size,undefined,(stage,i,live)=>report(stage,once.real[i],live),found?i=>masks[i]:undefined)
 if(!d.frames.some(Boolean))throw Error('No camera pose')
 // How much of the image people covered, on average: with a moving camera the position is then less certain.
 if(found)d.people=+(hidden/obs.length).toFixed(3)
 once.back(d,total||undefined)
 if(range)d.range=range
 fs.writeFileSync(out,JSON.stringify(d),{flag:'wx'})
 console.log('Measured',d.frames.filter(Boolean).length,d.frames.length)
 console.log('Saved',out,d.frames.filter(Boolean).length,d.cloud.length)
 }catch(e){console.error(String(e));process.exitCode={texture:4,still:5,lost:6}[e.reason]||1}finally{await stream.return();if(found)found.stop()}
})
// The last line, after the result and any error: the app reads it and does not wait for the process to close.
.catch(e=>{console.error(String(e));process.exitCode=1})
.then(()=>{if(process.env.MOV3D_PROGRESS==='1')process.stdout.write(JSON.stringify({finished:process.exitCode||0})+'\n')})
