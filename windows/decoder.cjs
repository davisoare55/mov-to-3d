const {spawn}=require('node:child_process')
const bin=process.platform==='win32'?require('node:path').join(__dirname,'ffmpeg.exe'):'ffmpeg'
// Files without a pixel shape tag lose the picture shape in the output line. The scaler reports what it received, after rotation.
function sourceAspect(line){
 const m=line.match(/ w:(\d+) h:(\d+) .*sar:(\d+)\/(\d+) -> w:480 h:270 /)
 if(m && Number(m[1]) && Number(m[2]))return m[1]/m[2]*(Number(m[3])&&Number(m[4])?m[3]/m[4]:1)
}
function displayAspect(line,source=480/270){
 const raster=line.match(/,\s*480x270(?:\s|,)/)
 if(!raster || !/Video: rawvideo/.test(line))return
 const sar=line.match(/\[SAR (\d+):(\d+) DAR /)
 return sar && Number(sar[1]) && Number(sar[2]) ? (480/270)*Number(sar[1])/Number(sar[2]) : source
}

// Longest side up to 480, any display aspect. 16:9 gives 480 x 270.
function grid(aspect){
 let best
 for(let long=480;long>=440;long--){
  const [W,H]=aspect>=1?[long,Math.round(long/aspect)]:[Math.round(long*aspect),long]
  const error=Math.abs(W/(H*aspect)-1)
  if(!best||error<best.error)best={size:[W,H],error}
  if(error<.0006)break
 }
 return best.size
}
// FFmpeg 8.1.4 can return unstable pixels for -pix_fmt gray on some Windows processors, so convert from rgb24 here.
// Exact rounding in the scaler matters: the default flags darken the picture and cost tracked frames.
function luma(rgb){
 const y=Buffer.allocUnsafe(rgb.length/3)
 for(let k=0,j=0;k<y.length;k++,j+=3)y[k]=(77*rgb[j]+150*rgb[j+1]+29*rgb[j+2]+128)>>8
 return y
}

// fit: decode on grid() instead of the fixed 480 x 270 raster. onAspect receives the size used.
async function* decode(input,format,onAspect,fit){
 if(format!=='gray' && format!=='rgb24')throw Error('Invalid decode format')
 let W=480,H=270,known
 if(fit){
  const first=decode(input,'rgb24',aspect=>{known=aspect})
  try{await first.next()}finally{await first.return()}
  // Extreme shapes stay on the fixed raster: the short side would be too small to track.
  const best=grid(known)
  if(Math.min(...best)>=96)[W,H]=best
  else known=undefined
 }
 const inspect=onAspect&&!known
 const size=W*H*3
 const child=spawn(bin,['-v',inspect?'verbose':'error','-nostats','-nostdin','-protocol_whitelist','file','-i',input,'-map','0:V:0','-an','-sn','-dn','-vf',`scale=${W}:${H}${format==='gray'?':flags=bicubic+accurate_rnd+full_chroma_int':''}`,'-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo','pipe:1'],{windowsHide:true,stdio:['ignore','pipe',inspect?'pipe':'inherit']})
 let failure
 child.on('error',err=>{failure=err})
 const closed=new Promise(resolve=>child.once('close',resolve))
 let metadata
 if(inspect){
  metadata=new Promise(resolve=>{
   const lines=require('node:readline').createInterface({input:child.stderr})
   let output=false,source
   lines.on('line',line=>{
    source=sourceAspect(line)??source
    if(line.startsWith('Output #0, rawvideo,'))output=true
    if(output && /Stream #\d+:\d+.*Video: rawvideo/.test(line))resolve(displayAspect(line,source))
   })
   lines.once('close',()=>resolve(undefined))
  })
 }
 let frame=Buffer.allocUnsafe(size),used=0,count=0
 try{
  for await(const chunk of child.stdout){
   for(let i=0;i<chunk.length;){
    const n=Math.min(size-used,chunk.length-i)
    chunk.copy(frame,used,i,i+n);used+=n;i+=n
    if(used===size){
     if(!count && onAspect){
      const aspect=known||await metadata
      if(!aspect)throw Error('Could not determine the decoded display aspect')
      onAspect(aspect,[W,H])
     }
     count++;yield format==='gray'?luma(frame):frame;frame=Buffer.allocUnsafe(size);used=0
    }
   }
  }
  if(await closed!==0||failure||used||!count)throw failure||Error('Video read failed')
 }finally{
  if(child.exitCode===null && child.pid)child.kill()
  await closed
 }
}
module.exports=decode
module.exports.displayAspect=displayAspect
module.exports.sourceAspect=sourceAspect
module.exports.grid=grid
module.exports.luma=luma
