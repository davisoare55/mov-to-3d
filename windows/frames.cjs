// Random access to the frames of a video in constant memory: one FFmpeg stream, restarted to go back.
// Going backwards, a whole chunk before the wanted frame is decoded and kept, so each restart serves many frames.
const {spawn,spawnSync}=require('node:child_process')
const decode=require('./decoder.cjs'),L=require('./lang.cjs')
const bin=process.platform==='win32'?require('node:path').join(__dirname,'ffmpeg.exe'):'ffmpeg'
// Like decoder.cjs, but silent: here streams are often dropped half way, and FFmpeg would complain each time.
async function* read(input,[W,H]){
 const child=spawn(bin,['-v','error','-nostdin','-protocol_whitelist','file','-i',input,'-vf',`scale=${W}:${H}`,'-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo','pipe:1'],{windowsHide:true,stdio:['ignore','pipe','ignore']})
 let failure
 child.on('error',e=>{failure=e})
 const closed=new Promise(done=>child.once('close',done))
 let frame=Buffer.allocUnsafe(W*H*3),used=0
 try{
  for await(const chunk of child.stdout)for(let i=0;i<chunk.length;){
   const n=Math.min(frame.length-used,chunk.length-i)
   chunk.copy(frame,used,i,i+n);used+=n;i+=n
   if(used===frame.length){yield frame;frame=Buffer.allocUnsafe(W*H*3);used=0}
  }
  if(await closed!==0||failure||used)throw failure||Error(L('Não foi possível ler o vídeo.','Could not read the video.'))
 }finally{
  if(child.exitCode===null&&child.pid)child.kill()
  await closed
 }
}
module.exports=function open(input,memory=400e6){
 const {w,h}=decode.inspect(input,['-frames:v','1']),k=Math.min(1,1920/Math.max(w,h)),size=[Math.round(w*k),Math.round(h*k)]
 const chunk=Math.max(8,Math.floor(memory/(size[0]*size[1]*3))),cache=new Map()
 let stream,next=0
 const close=async()=>{if(stream){await stream.return();stream=null}}
 return {size,close,async get(i){
  if(cache.has(i))return cache.get(i)
  if(i<0)return null
  let from=i
  if(!stream||i<next){from=i<next?Math.max(0,i-chunk+1):i;await close();cache.clear();stream=read(input,size);next=0}
  while(next<=i){
   const {value,done}=await stream.next()
   if(done){stream=null;return null}
   if(next>=from){cache.set(next,value);if(cache.size>chunk)cache.delete(cache.keys().next().value)}
   next++
  }
  return cache.get(i)
 }}
}
// The pictures that are worked on: those of the stretch [a,b], each once. A repeated picture is not work of its own,
// and it is not a moment without motion either. real[k] is the video frame of the k-th picture; of[i] is the picture
// that video frame i shows, -1 outside the stretch. Frames past the end of the video are left out.
module.exports.distinct=async(src,total,[a,b]=[0,total-1])=>{
 const seen=require('./repeat.cjs').repeats(src.size),real=[],of=Array(total).fill(-1),none=new Uint8Array(0)
 for(let i=a;i<=Math.min(b,total-1);i++){
  const picture=await src.get(i),first=a+seen(picture||none)
  if(picture&&first<i)of[i]=of[first]
  else{of[i]=real.length;real.push(i)}
 }
 return {real,of,size:src.size,close:src.close,get:async k=>k>=0&&k<real.length?src.get(real[k]):null}
}
// A list over the pictures, over the frames of the video again. A repeated frame holds the very same entry.
module.exports.spread=(list,of)=>of.map(k=>k<0?null:list[k])
// Number of frames, from a decode to nothing.
module.exports.count=input=>{
 const p=spawnSync(bin,['-hide_banner','-nostdin','-protocol_whitelist','file','-i',input,'-fps_mode','passthrough','-vf','scale=64:36','-f','rawvideo','-y',process.platform==='win32'?'NUL':'/dev/null'],{windowsHide:true,encoding:'utf8',maxBuffer:2**28})
 const n=[...String(p.stderr).matchAll(/frame=\s*(\d+)/g)].pop()
 if(!n)throw Error(L('Não foi possível ler o vídeo.','Could not read the video.'))
 return +n[1]
}
