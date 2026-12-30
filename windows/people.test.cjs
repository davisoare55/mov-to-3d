const {test}=require('node:test')
const assert=require('node:assert/strict')
const fs=require('node:fs'),path=require('node:path')
const people=require('./people.cjs')
const {dilate,outline,masked}=people
const size=[96,64],[W,H]=size
const on=(m,x,y)=>m[y*W+x],sum=m=>m.reduce((a,b)=>a+b,0)
const box=(x0,y0,x1,y1)=>[x0/W,y0/H,x1/W,y1/H]
const rect=([x0,y0,x1,y1])=>{const m=new Uint8Array(W*H);for(let y=y0;y<y1;y++)m.fill(1,y*W+x0,y*W+x1);return m}
test('a mask grows by the radius in both directions',()=>{
 const m=dilate(rect([40,30,41,31]),W,H,3)
 assert.equal(sum(m),49);assert.ok(on(m,37,27)&&on(m,43,33)&&!on(m,44,30))
})
test('persons and what they hold are masked, the rest is not',async()=>{
 const found=[{label:'person',score:.9,box:box(10,10,40,60)},{label:'bottle',score:.9,box:box(38,20,56,30)},{label:'bottle',score:.9,box:box(80,5,90,15)},{label:'chair',score:.9,box:box(40,40,70,60)}]
 const m=await outline(found,size,async b=>rect(b))
 assert.ok(on(m,20,30)&&on(m,54,25),'person and held bottle')
 assert.ok(!on(m,85,10)&&!on(m,66,55),'a bottle apart and a chair stay')
 // An outline that covers little of the box, or none at all, is replaced by the box.
 for(const cut of [async()=>rect([10,10,12,12]),async()=>null,undefined])assert.ok(on(await outline(found.slice(0,1),size,cut),35,55))
 assert.equal(sum(await outline([found[1]],size)),0)
})
test('a frame between two masks gets both, in order, and a failed mask keeps the last one',async()=>{
 const out=[]
 async function* stream(){for(let i=0;i<9;i++)yield i}
 const make=async i=>{if(i===8)throw Error('AI');return Uint8Array.from({length:3},(_,k)=>+(k===(i/4|0)))}
 for await(const f of masked(stream(),make,4))out.push([f.rgb,f.mask.join('')])
 assert.deepEqual(out,[[0,'100'],[1,'110'],[2,'110'],[3,'110'],[4,'010'],[5,'010'],[6,'010'],[7,'010'],[8,'010']])
})
test('a weak or tiny detection is not a person in the shot',async()=>{
 const decode=async function*(){yield Buffer.alloc(W*H*3)}
 for(const d of [{label:'person',score:.6,box:box(10,10,40,60)},{label:'person',score:.9,box:box(10,10,18,18)}])
  assert.equal(await people('x',size,decode,{dfine:()=>async()=>[d]}),null)
})
test('nobody in the video, or no AI: there is no mask',async()=>{
 const decode=async function*(){for(let i=0;i<40;i++)yield Buffer.alloc(W*H*3)}
 let asked=0
 assert.equal(await people('x',size,decode,{dfine:()=>async()=>{asked++;return [{label:'dog',score:.9,box:[0,0,1,1]}]}}),null)
 assert.ok(asked<=16,'only a few spread frames are looked at')
 assert.equal(await people('x',size,decode,{dfine:()=>{throw Error('Falta o modelo de IA')}}),null)
 const found=await people('x',size,decode,{dfine:()=>async()=>[{label:'person',score:.9,box:box(10,10,40,60)}],sam:()=>{throw Error('no SAM')}})
 let n=0
 for await(const {mask} of found.frames(decode())){assert.ok(on(mask,20,30));n++}
 assert.equal(n,40)
})
test('the masks come from a process of their own, which is killed once they are in',async()=>{
 // Answers "people", sends two masks and never closes.
 const child='process.stdout.write(Buffer.from([1,0,1,1,0]));setInterval(()=>{},1000)'
 const found=await people.apart('x',[2,1],['-e',child],2000),out=[]
 async function* stream(){for(let i=0;i<4;i++)yield i}
 for await(const {mask} of found.frames(stream()))out.push(mask.join(''))
 assert.deepEqual(out,['01','11','11','11'])
 assert.equal(await people.apart('x',[2,1],['-e','process.stdout.write(Buffer.from([0]))']),null)
 assert.equal(await people.apart('x',[2,1],['-e','process.exit(1)']),null)
 assert.equal(await people.apart('x',[2,1],['-e','setInterval(()=>{},1000)'],300),null)
})
// Only where the app's binaries are next to this file.
test('masked pixels never carry a point, and the camera follows the scenery behind them',{skip:!fs.existsSync(path.join(__dirname,'cv.js')),timeout:120000},async()=>{
 const cv=await new Promise(ok=>require('./cv.js').then(c=>{delete c.then;ok(c)}))
 const sequence=require('./sequence.js'),solve=require('./solve.js')
 const W=320,H=180,N=30
 let seed=7
 const noise=Array.from({length:200*120},()=>(seed=(1664525*seed+1013904223)>>>0)>>>24)
 const value=(x,y)=>noise[(y>>2)*200+(x>>2)]
 // The camera pans over the scenery, 0.007 rad a frame. A large textured block in front goes the other way.
 const smooth=(x,y)=>{const i=Math.floor(x),j=Math.floor(y),a=x-i,b=y-j;return (value(i,j)*(1-a)+value(i+1,j)*a)*(1-b)+(value(i,j+1)*(1-a)+value(i+1,j+1)*a)*b}
 const frame=i=>Uint8Array.from({length:W*H},(_,k)=>{
  const x=k%W,y=k/W|0,u=x-100-3*i
  if(u>=0&&u<120&&y>30)return value(500+u,250+y)
  const ray=Math.atan((x-160)/300),to=ray+.007*i
  return smooth(300+300*Math.tan(to),200+(y-90)*Math.cos(ray)/Math.cos(to))
 })
 const off=i=>Uint8Array.from({length:W*H},(_,k)=>{const x=k%W,y=k/W|0,u=x-100-3*i;return +(u>=-10&&u<130&&y>20)})
 let inside=0
 const report=(stage,i,live)=>{if(stage==='follow')for(const t of live){const [x,y]=t.p.at(-1);inside+=off(i)[Math.round(y)*W+Math.round(x)]}}
 const obs=[]
 const d=await sequence(cv,solve,N,async i=>{obs.push(null);return frame(i)},obs,[W,H],300,report,off)
 assert.equal(inside,0)
 assert.equal(d.motion,'rotation')
 const R=d.frames[N-1].R,turned=Math.atan2(R[2],R[8])
 assert.ok(Math.abs(Math.abs(turned)-.007*(N-1))<.01,'turned '+turned)
 // A camera that does not move, with the block still moving: said as such.
 await assert.rejects(sequence(cv,solve,N,async()=>frame(0),[],[W,H],300,undefined,off),e=>e.reason==='still')
 // Everything masked: no scenery to measure, and the block is never used instead.
 await assert.rejects(sequence(cv,solve,N,async i=>frame(i),[],[W,H],300,undefined,()=>new Uint8Array(W*H).fill(1)),e=>e.reason==='texture')
})
