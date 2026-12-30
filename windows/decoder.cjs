const {spawn,spawnSync}=require('node:child_process'),L=require('./lang.cjs')
const bin=process.platform==='win32'?require('node:path').join(__dirname,'ffmpeg.exe'):'ffmpeg'
// range: [first, last] frames to give, the whole video without it. FFmpeg stops after the last one.
module.exports=async function* decode(input,format,[W,H]=[480,270],range){
 const [a,b]=range||[0,Infinity]
 const size=W*H*(format==='gray'?1:3)
 const child=spawn(bin,['-v','error','-nostdin','-protocol_whitelist','file','-i',input,'-vf',`scale=${W}:${H}`,'-fps_mode','passthrough','-pix_fmt',format,'-f','rawvideo','pipe:1'],{windowsHide:true,stdio:['ignore','pipe','inherit']})
 let failure
 child.on('error',err=>{failure=err})
 const closed=new Promise(resolve=>child.once('close',resolve))
 let frame=Buffer.allocUnsafe(size),used=0,count=0
 try{
  for await(const chunk of child.stdout){
   for(let i=0;i<chunk.length;){
    const n=Math.min(size-used,chunk.length-i)
    chunk.copy(frame,used,i,i+n);used+=n;i+=n
    if(used!==size)continue
     used=0
     const at=count++
     if(at<a)continue
     yield frame;frame=Buffer.allocUnsafe(size)
     if(at>=b){if(child.pid)child.kill();return}
   }
  }
  if(await closed!==0||failure||used||!count)throw failure||Error('Video read failed')
 }finally{
  if(child.exitCode===null && child.pid)child.kill()
  await closed
 }
}
// Runs FFmpeg to a null output. Its log describes the stream after rotation metadata.
function inspect(input,args){
 const p=spawnSync(bin,['-hide_banner','-nostdin','-y','-protocol_whitelist','file','-i',input,'-fps_mode','passthrough',...args,'-f','rawvideo',process.platform==='win32'?'NUL':'/dev/null'],{windowsHide:true,encoding:'utf8',maxBuffer:2**28})
 if(p.error||p.status!==0)throw Error(L('Não foi possível ler o vídeo.','Could not read the video.'))
 const line=p.stderr.slice(p.stderr.indexOf('Output #0')).split(/\r?\n/).find(s=>/Stream #0:0.*Video:/.test(s))||''
 const size=line.match(/, (\d+)x(\d+)/),sar=line.match(/SAR (\d+):(\d+)/)
 if(!size)throw Error(L('Não foi possível ler a resolução do vídeo.','Could not read the video resolution.'))
 return {w:Math.round(size[1]*(sar?sar[1]/sar[2]:1)),h:+size[2],line,stdout:p.stdout}
}
// Analysis grid: longest side up to 480, any aspect ratio. 16:9 gives 480 x 270.
function grid(w,h){
 let best
 for(let long=480;long>=440;long--){
  const [W,H]=w>=h?[long,Math.round(long*h/w)]:[Math.round(long*w/h),long]
  const error=Math.abs(W*h/(H*w)-1)
  if(!best||error<best.error)best={size:[W,H],error}
  if(error<.0006)break
 }
 return best.size
}
// The bundled FFmpeg returns unstable pixels for -pix_fmt gray, so convert from rgb24 here.
module.exports.luma=rgb=>{
 const y=Buffer.alloc(rgb.length/3)
 for(let k=0,j=0;k<y.length;k++,j+=3)y[k]=(77*rgb[j]+150*rgb[j+1]+29*rgb[j+2]+128)>>8
 return y
}
// Feed every picture in order to take(): false for a repeated one, which is not worked on. back() turns a
// result over the pictures taken into one over the frames of the video: total of them, the first one fed being
// frame first. A repeated frame holds the very same entry as the one it repeats, outside the stretch is null.
module.exports.once=(size,first=0)=>{
 const seen=require('./repeat.cjs').repeats(size),real=[],of=[]
 return {real,
  take(rgb){const n=of.length,same=seen(rgb);if(same<n){of.push(of[same]);return false}of.push(real.length);real.push(first+n);return true},
  back(d,total=first+of.length){
   const frames=list=>list&&Array.from({length:total},(_,i)=>list[of[i-first]]??null)
   const end=k=>k+1<real.length?real[k+1]-1:first+of.length-1
   for(const key of ['frames','observed','raw','object'])if(d[key])d[key]=frames(d[key])
   if(d.seen)d.seen=d.seen.map(([s,e])=>[real[s],end(e)])
   return d
  }
 }
}
module.exports.inspect=inspect
module.exports.grid=grid
module.exports.gridOf=input=>{const {w,h}=inspect(input,['-frames:v','1']);return grid(w,h)}
