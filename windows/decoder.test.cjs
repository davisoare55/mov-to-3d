const {test}=require('node:test')
const assert=require('node:assert/strict')
const {Readable}=require('node:stream')
const {EventEmitter}=require('node:events')
const processApi=require('node:child_process')
const spawn=processApi.spawn
let mode='full'
processApi.spawn=(bin,args,opts)=>{
 assert.equal(args.includes('-frames:v'),false)
 assert.equal(opts.timeout,undefined)
 assert.equal(args[args.indexOf('-protocol_whitelist')+1],'file')
 const p=new EventEmitter()
 p.stdout=Readable.from((async function*(){
   const frame=Buffer.alloc(480*270*3)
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
 for await(const x of decode('take.mp4','gray')){
  assert.equal(x.length,129600)
  assert.equal(x.at(-1),n%251)
  if(++n===stop)break
 }
 return n
}
test('luma keeps grays and follows the usual weights',()=>{
 for(let v=0;v<256;v++)assert.equal(decode.luma(Buffer.from([v,v,v]))[0],v)
 assert.deepEqual([...decode.luma(Buffer.from([255,0,0,0,255,0,0,0,255]))],[77,149,29])
})
test('EOF, cancellation, retry and bad decoder output',{timeout:15000},async()=>{
 assert.equal(await read('full',12),12)
 for(const kind of ['failed','partial'])await assert.rejects(read(kind),/Video read failed/)
 assert.equal(await read('full'),625)
})
