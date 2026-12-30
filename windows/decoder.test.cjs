const {test}=require('node:test')
const assert=require('node:assert/strict')
const {Readable}=require('node:stream')
const {EventEmitter}=require('node:events')
const processApi=require('node:child_process')
const spawn=processApi.spawn
let mode='full',size=[480,270]
processApi.spawn=(bin,args,opts)=>{
 assert.equal(args.includes('-frames:v'),false)
 assert.equal(opts.timeout,undefined)
 assert.equal(args[args.indexOf('-protocol_whitelist')+1],'file')
 assert.equal(args[args.indexOf('-vf')+1],'scale='+size.join(':'))
 const p=new EventEmitter()
 p.stdout=Readable.from((async function*(){
   const frame=Buffer.alloc(size[0]*size[1])
   if(mode==='partial'){yield frame.subarray(0,7);return}
   if(mode==='failed')return
   for(let i=0;i<625;i++){const data=Buffer.alloc(frame.length,i%251);yield data.subarray(0,21);yield data.subarray(21)}
 })())
 p.stdout.once('close',()=>p.emit('close',mode==='failed'?1:0))
 return p
}
const decode=require('./decoder.cjs')
processApi.spawn=spawn
async function read(kind,stop){
 mode=kind
 let n=0
 for await(const x of decode('take.mp4','gray',size)){
  assert.equal(x.length,size[0]*size[1])
  assert.equal(x.at(-1),n%251)
  if(++n===stop)break
 }
 return n
}
test('luma keeps every pixel',()=>{
 assert.deepEqual([...decode.luma(Buffer.from([0,0,0,255,255,255,255,0,0,0,255,0,0,0,255]))],[0,255,77,149,29])
})
test('EOF, cancellation, retry and bad decoder output',{timeout:15000},async()=>{
 assert.equal(await read('full',12),12)
 for(const kind of ['failed','partial'])await assert.rejects(read(kind),/Video read failed/)
 assert.equal(await read('full'),625)
 size=[270,480]
 assert.equal(await read('full'),625)
 size=[480,201]
 assert.equal(await read('full'),625)
})
test('a chosen stretch gives its frames only, first and last included',{timeout:15000},async()=>{
 mode='full';size=[480,270]
 const seen=[]
 for await(const x of decode('take.mp4','gray',size,[10,14]))seen.push(x.at(-1))
 assert.deepEqual(seen,[10,11,12,13,14])
})
test('a repeated picture is taken once and gets the very result of the one it repeats',()=>{
 const picture=k=>Buffer.alloc(32*32,k*40),once=decode.once([32,32],2)
 assert.deepEqual([1,2,2,3,3,3,4].map(k=>once.take(picture(k))),[true,true,false,true,false,false,true])
 assert.deepEqual(once.real,[2,3,5,8])
 const d=once.back({frames:['a','b',null,'d'],object:['e','f','g','h'],seen:[[0,1],[2,3]]},11)
 assert.deepEqual(d.frames,[null,null,'a','b','b',null,null,null,'d',null,null])
 assert.deepEqual(d.object.slice(2,5),['e','f','f'])
 assert.deepEqual(d.seen,[[2,4],[5,8]])
})
