const {spawn}=require('node:child_process')
const bin=process.platform==='win32'?require('node:path').join(__dirname,'ffmpeg.exe'):'ffmpeg'
module.exports=async function* decode(input,format){
 const size=480*270*(format==='gray'?1:3)
 const child=spawn(bin,['-v','error','-nostdin','-protocol_whitelist','file','-i',input,'-vf','scale=480:270','-fps_mode','passthrough','-pix_fmt',format,'-f','rawvideo','pipe:1'],{windowsHide:true,stdio:['ignore','pipe','inherit']})
 let failure
 child.on('error',err=>{failure=err})
 const closed=new Promise(resolve=>child.once('close',resolve))
 let frame=Buffer.allocUnsafe(size),used=0,count=0
 try{
  for await(const chunk of child.stdout){
   for(let i=0;i<chunk.length;){
    const n=Math.min(size-used,chunk.length-i)
    chunk.copy(frame,used,i,i+n);used+=n;i+=n
    if(used===size){count++;yield frame;frame=Buffer.allocUnsafe(size);used=0}
   }
  }
  if(await closed!==0||failure||used||!count)throw failure||Error('Video read failed')
 }finally{
  if(child.exitCode===null && child.pid)child.kill()
  await closed
 }
}
