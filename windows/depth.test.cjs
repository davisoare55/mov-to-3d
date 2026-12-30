// Depth map without the model, the videos or FFmpeg: a stand-in network reads the depth from the red channel.
const test=require('node:test'),assert=require('node:assert/strict')
const fs=require('node:fs'),path=require('node:path'),os=require('node:os'),zlib=require('node:zlib'),{spawnSync}=require('node:child_process')
const D=require('./depth.cjs')

function read16(file){
 const b=fs.readFileSync(file),W=b.readUInt32BE(16),H=b.readUInt32BE(20),data=[]
 assert.deepEqual([b[24],b[25]],[16,0])
 for(let at=8;at<b.length;){
  const n=b.readUInt32BE(at),body=b.subarray(at+4,at+8+n)
  assert.equal(zlib.crc32(body),b.readUInt32BE(at+8+n))
  if(body.toString('latin1',0,4)==='IDAT')data.push(body.subarray(4))
  at+=12+n
 }
 const raw=zlib.inflateSync(Buffer.concat(data)),line=2*W+1,row=new Uint8Array(2*W),v=new Uint16Array(W*H)
 for(let y=0;y<H;y++){
  assert.equal(raw[y*line],2)
  for(let x=0;x<2*W;x++)row[x]+=raw[y*line+1+x]
  for(let x=0;x<W;x++)v[y*W+x]=row[2*x]<<8|row[2*x+1]
 }
 return {W,H,v}
}
// Frame i is flat with the given red level.
async function* film(levels,[W,H],green=()=>0){
 for(let i=0;i<levels.length;i++){const f=Buffer.alloc(W*H*3);for(let p=0;p<W*H;p++){f[3*p]=levels[i];f[3*p+1]=green(i)}yield f}
}
// Every window answers in a scale and shift of its own, as the real network does; a ramp gives the fit two dimensions.
function network(scale=()=>[1,0]){
 let window=0
 const inputs=[]
 return {inputs,infer:async(data,W,H)=>{
  const n=W*H,[s,t]=scale(window++),out=new Float32Array(32*n)
  inputs.push(Array.from({length:32},(_,i)=>Math.round((data[i*3*n]*.229+.485)*255)))
  for(let i=0;i<32;i++){const d=inputs.at(-1)[i];for(let p=0;p<n;p++)out[i*n+p]=s*(d+p%14)+t}
  return out
 }}
}
const size=[28,14],ramp=n=>Array.from({length:n},(_,i)=>20+i)

test('16 bit PNG is read back exactly',async()=>{
 const v=Uint16Array.from({length:7*5},(_,i)=>(i*9973)%65536),file=path.join(os.tmpdir(),'depth-test-'+process.pid+'.png')
 v[0]=65535
 fs.writeFileSync(file,await D.png(v,7,5))
 try{assert.deepEqual(read16(file),{W:7,H:5,v})}finally{fs.rmSync(file)}
})

test('windows with their own scales are aligned into the first one, one map per frame',async()=>{
 const net=network(k=>[1+k*.5,k*7]),got=[]
 await D.depths(film(ramp(70),size),size,net.infer,async m=>got.push(m[0]))
 assert.equal(got.length,70)
 got.forEach((v,i)=>assert.ok(Math.abs(v-(20+i))<.01,i+': '+v))
 // The second window starts with frames 0 and 12, then repeats the last 8 of the first.
 assert.deepEqual(net.inputs[1].slice(0,11),[20,32,44,45,46,47,48,49,50,51,52])
})

test('a scene cut restarts the windows',async()=>{
 const net=network(),got=[],cuts=[]
 const two=async function*(){yield* film(ramp(30),size);yield* film(ramp(30).map(v=>v+180),size,()=>220)}
 await D.depths(two(),size,net.infer,async(m,cut)=>{if(cut)cuts.push(got.length);got.push(m[0])})
 assert.equal(got.length,60)
 assert.deepEqual(cuts,[30])
 assert.ok(net.inputs.every(w=>w.every(v=>v<100)||w.every(v=>v>=100)))
})

test('limits ignore outliers; the model size keeps the shape, portrait or landscape',()=>{
 const sample=Float32Array.from({length:10000},(_,i)=>i<10?-1000:i>9990?1000:i%100)
 assert.deepEqual(D.limits(sample),{min:0,max:99})
 assert.deepEqual(D.modelSize(1280,720,280),[504,280])
 assert.deepEqual(D.modelSize(720,1280,392),[392,700])
 assert.ok(D.modelSize(2560,1080,280)[1]<280)
 assert.ok(D.plans(1280,720,'alta',true,4000).map(p=>p.quality+p.gpu).join()==='rapidatrue,rapidafalse')
 assert.ok(D.plans(1280,720,'alta',false,null).every(p=>!p.gpu))
})

const info=n=>({w:36,h:64,fps:30000/1001,times:Array(n).fill(0)})
const decoder=levels=>s=>film(levels,s)

test('a chosen stretch: only its frames are read on, numbered as in the video',async()=>{
 const dir=place(),out=path.join(dir,'take'),net=network(),said=[]
 let asked=0
 const decode=s=>(async function*(){for await(const f of film(ramp(60),s)){asked++;yield f}})()
 try{
  const d=await D.run('take.mp4',out,'rapida',{info:info(60),decode,open:async()=>net,card:false,range:[10,29],say:m=>said.push(m)})
  assert.deepEqual([d.first,d.frames],[10,20])
  const files=fs.readdirSync(out).filter(f=>f.endsWith('.png'))
  assert.deepEqual([files.length,files[0],files.at(-1)],[20,'take_0010.png','take_0029.png'])
  assert.equal(asked,3*30)
  assert.ok(net.inputs.every(w=>w.every(v=>v>=30&&v<=49)))
  assert.ok(said.filter(m=>m.step).every(m=>m.total===20&&m.frame<=20))
  assert.equal(D.layer(out).from,10)
  await assert.rejects(D.run('take.mp4',path.join(dir,'b'),'rapida',{info:info(20),decode,open:async()=>net,card:false,range:[10,20]}),/Trecho inválido/)
 }finally{fs.rmSync(dir,{recursive:true})}
})

test('a repeated frame gets the very map of the frame it repeats and the network does not see it',async()=>{
 const dir=place(),out=path.join(dir,'take'),net=network(),levels=ramp(20).flatMap(v=>[v*2,v*2])
 try{
  const d=await D.run('take.mp4',out,'rapida',{info:info(40),decode:decoder(levels),open:async()=>net,card:false})
  assert.equal(d.frames,40);assert.equal(d.first,undefined)
  const png=i=>fs.readFileSync(path.join(out,'take_'+String(i).padStart(4,'0')+'.png'))
  for(let i=0;i<40;i+=2)assert.ok(png(i).equals(png(i+1)))
  assert.ok(!png(1).equals(png(2)))
  // Twenty distinct pictures in one window of 32: each shown once, the last one filling the rest.
  assert.deepEqual([...new Set(net.inputs[0])],ramp(20).map(v=>v*2))
 }finally{fs.rmSync(dir,{recursive:true})}
})
const place=()=>fs.mkdtempSync(path.join(os.tmpdir(),'depth-test-'))

test('a portrait video becomes one PNG per frame, white near; nothing else is left',async()=>{
 const dir=place(),out=path.join(dir,'take'),levels=ramp(34),net=network()
 try{
  const d=await D.run('a/take.mp4',out,'rapida',{info:info(34),decode:decoder(levels),open:async()=>net,card:false})
  assert.deepEqual(fs.readdirSync(dir),['take'])
  assert.equal(fs.readdirSync(out).length,35)
  assert.deepEqual([d.frames,d.width,d.height,d.near],[34,36,64,'white'])
  const first=read16(path.join(out,'take_0000.png')),last=read16(path.join(out,'take_0033.png'))
  assert.deepEqual([first.W,first.H],[36,64])
  assert.ok(last.v[0]>first.v[0]+20000)
  assert.deepEqual(D.layer(out),{first:path.resolve(out,'take_0000.png').replace(/\\/g,'/'),frames:34,fps:30000/1001,width:36,height:64,duration:34/(30000/1001)})
  await assert.rejects(D.run('a/take.mp4',out,'rapida',{info:info(34),decode:decoder(levels),open:async()=>net,card:false}),/já existe/)
 }finally{fs.rmSync(dir,{recursive:true})}
})

test('cancelling removes the temporary folder and never makes the final one',async()=>{
 for(const at of ['depth','write']){
  const dir=place(),out=path.join(dir,'take')
  let stop=false
  try{
   await assert.rejects(D.run('take.mp4',out,'rapida',{info:info(34),decode:decoder(ramp(34)),open:async()=>network(),card:false,say:m=>{if(m.step===at)stop=true},stop:()=>stop}),/Cancelado/)
   assert.deepEqual(fs.readdirSync(dir),[])
  }finally{fs.rmSync(dir,{recursive:true})}
 }
})

test('a graphics card that answers nonsense is dropped for the processor, with a warning',async()=>{
 const dir=place(),out=path.join(dir,'take'),said=[]
 const open=async plan=>plan.gpu?{infer:async(data,W,H)=>new Float32Array(32*W*H)}:network()
 try{
  const d=await D.run('take.mp4',out,'rapida',{info:info(10),decode:decoder(ramp(10)),open,card:true,free:null,say:m=>said.push(m)})
  assert.equal(d.frames,10)
  assert.ok(said.some(m=>/processador/.test(m.warning||'')&&/errados/.test(m.detail)))
 }finally{fs.rmSync(dir,{recursive:true})}
})

test('without the model the program ends with code 8',()=>{
 const dir=place()
 try{
  const p=spawnSync(process.execPath,[path.join(__dirname,'depth.cjs'),'take.mp4',path.join(dir,'out')],{encoding:'utf8',env:{...process.env,MOV3D_AI:dir,LOCALAPPDATA:dir},timeout:30000})
  assert.equal(p.status,8)
  assert.match(p.stderr,/depth\.onnx/)
  assert.match(p.stdout,/"finished":8/)
 }finally{fs.rmSync(dir,{recursive:true})}
})
