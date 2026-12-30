// People are not the scene: a mask of every person, and of what they hold, so the camera never follows them.
// Masks are made every EVERY frames; a frame in between gets the two around it together.
const {spawn}=require('node:child_process')
const EVERY=6,SPREAD=8
// Things a hand holds or a body wears. Furniture and vehicles are left in the scene.
const HELD=new Set(['backpack','umbrella','handbag','tie','suitcase','frisbee','skis','snowboard','sports ball','kite','baseball bat','baseball glove','skateboard','surfboard','tennis racket','bottle','wine glass','cup','fork','knife','spoon','bowl','banana','apple','sandwich','orange','hot dog','pizza','donut','cake','book','cell phone','remote','laptop','scissors','teddy bear','hair drier','toothbrush'])
// Grows the marked pixels by r in every direction.
function dilate(mask,W,H,r){
 const pass=(from,n,m,step,line)=>{
  const out=new Uint8Array(from.length)
  for(let j=0;j<m;j++)for(let i=0,last=-Infinity;i<n;i++){
   // Forward and backward: distance to the nearest marked pixel on either side.
   const at=j*line+i*step
   if(from[at])last=i
   if(i-last<=r)out[at]=1
  }
  for(let j=0;j<m;j++)for(let i=n-1,last=Infinity;i>=0;i--){
   const at=j*line+i*step
   if(from[at])last=i
   if(last-i<=r)out[at]=1
  }
  return out
 }
 return pass(pass(mask,W,H,1,W),H,W,W,1)
}
// Mask of one frame from the detections. cut(box) gives the outline of a person, or nothing: then the box is used.
async function outline(found,[W,H],cut){
 const mask=new Uint8Array(W*H),px=b=>[b[0]*W,b[1]*H,b[2]*W,b[3]*H].map(Math.round)
 const paint=([x0,y0,x1,y1])=>{for(let y=y0;y<y1;y++)mask.fill(1,y*W+x0,y*W+x1)}
 const persons=found.filter(d=>d.label==='person'&&d.score>=.35)
 for(const [i,d] of persons.entries()){
  const box=px(d.box),shape=i<8&&cut&&await cut(box)
  let inside=0
  if(shape)for(let y=box[1];y<box[3];y++)for(let x=box[0];x<box[2];x++)inside+=shape[y*W+x]
  // An outline that covers little of its own box missed the person.
  if(shape&&inside>.25*(box[2]-box[0])*(box[3]-box[1]))shape.forEach((v,k)=>{if(v)mask[k]=1})
  else paint(box)
 }
 if(!persons.length)return mask
 const near=dilate(mask,W,H,Math.round(Math.max(W,H)/48))
 for(const d of found){
  if(!HELD.has(d.label)||d.score<.5)continue
  const b=px(d.box),area=(b[2]-b[0])*(b[3]-b[1])
  let touch=0
  for(let y=b[1];y<b[3];y++)for(let x=b[0];x<b[2];x++)touch+=near[y*W+x]
  if(area<.25*W*H&&touch>.1*area){paint(b);dilate(mask,W,H,4).forEach((v,k)=>{near[k]|=v})}
 }
 return dilate(mask,W,H,Math.round(Math.max(W,H)/48))
}
// Adds its mask to every frame of a stream. make(rgb) is called on frames 0, EVERY, 2 EVERY... and on the last.
async function* masked(stream,make,every=EVERY){
 let last,held=[]
 const next=async rgb=>{try{return await make(rgb)}catch{return last}}
 const join=(a,b)=>a.map((v,k)=>v|b[k])
 for await(const rgb of stream){
  if(!last){last=await next(rgb);if(!last)throw Error('mask');yield {rgb,mask:last};continue}
  held.push(rgb)
  if(held.length<every)continue
  const before=last,after=await next(rgb),both=join(before,after)
  last=after
  for(const [i,f] of held.entries())yield {rgb:f,mask:i===every-1?after:both}
  held=[]
 }
 if(held.length){
  const both=join(last,await next(held.at(-1)))
  for(const f of held)yield {rgb:f,mask:both}
 }
}
// Somebody clearly in the shot. A weak or tiny detection is often a shape that only looks like a person, and
// must not change how a video without people is tracked.
const clearly=d=>d.label==='person'&&d.score>=.7&&(d.box[2]-d.box[0])*(d.box[3]-d.box[1])>=.02
// A few frames spread over the whole video, whatever its length.
async function spread(stream){
 let kept=[],step=1,i=0
 for await(const rgb of stream){
  if(i%step===0){
   kept.push(rgb)
   if(kept.length>2*SPREAD){kept=kept.filter((_,k)=>k%2===0);step*=2}
  }
  i++
 }
 return kept
}
// The AI runs in a process of its own (node people.cjs video width height): it may hang while closing, so it is
// killed as soon as it has answered, and the tracking never loads it. It answers one byte, 1 when there are
// people, and then the masks in the order masked() asks for them.
async function apart(input,size,args=[__filename,input,...size],patience=180000){
 const child=spawn(process.execPath,args.map(String),{stdio:['ignore','pipe','ignore'],windowsHide:true})
 const chunks=child.stdout[Symbol.asyncIterator]()
 let held=Buffer.alloc(0),ended=false
 const stop=()=>{ended=true;process.off('exit',stop);child.kill();child.stdout.destroy();child.unref()}
 process.on('exit',stop)
 child.on('error',()=>{})
 // The next n bytes. A child that dies or stays silent too long is given up.
 async function read(n){
  while(held.length<n){
   if(ended)throw Error('AI')
   let timer
   const late=new Promise((_,no)=>{timer=setTimeout(no,patience,Error('AI'))})
   try{
    const {value,done}=await Promise.race([chunks.next(),late])
    if(done)throw Error('AI')
    held=Buffer.concat([held,value])
   }catch(e){stop();throw e}finally{clearTimeout(timer)}
  }
  const out=held.subarray(0,n);held=held.subarray(n)
  return Uint8Array.from(out)
 }
 let seen
 try{seen=(await read(1))[0]===1}catch{}
 if(!seen){stop();return null}
 return {stop,frames:async function*(stream){
  try{yield* masked(stream,()=>read(size[0]*size[1]))}finally{stop()}
 }}
}
async function answer(input,size){
 // The chosen stretch comes from the environment: nothing outside it is looked at.
 const range=require('./range.cjs')(),whole=require('./decoder.cjs'),decode=(...a)=>whole(...a,range)
 const send=data=>new Promise((ok,no)=>process.stdout.write(data,e=>e?no(e):ok()))
 const found=await people(input,size,decode)
 await send(Uint8Array.of(found?1:0))
 if(!found)return
 // The masks are sent as they are made: masked() is run here only for the order of its requests.
 for await(const _ of found.frames(decode(input,'rgb24',size),send));
}
// null when nobody is seen, or when the AI cannot run here: the tracking is then the same as without it.
async function people(input,size,decode,ai){
 try{
  ai??=require('./ai.cjs')
  const find=ai.dfine(),shots=await spread(decode(input,'rgb24',size))
  let seen=false
  for(const rgb of shots)if((await find(rgb,size,.7)).some(clearly)){seen=true;break}
  if(!seen)return null
  const [W,H]=size
  let sam
  try{sam=ai.sam()}catch{}
  const make=async rgb=>{
   let open
   const cut=sam&&(async([x0,y0,x1,y1])=>{
    try{
     open??=await sam(rgb,size,[0,0,W,H])
     const r=await open({box:[x0,y0,x1,y1]}),m=r.masks[r.score.indexOf(Math.max(...r.score))].v
     return Uint8Array.from({length:W*H},(_,k)=>+(m[Math.floor((Math.floor(k/W)+.5)*256/H)*256+Math.floor((k%W+.5)*256/W)]>0))
    }catch{return null}
   })
   return outline(await find(rgb,size,.35),size,cut)
  }
  return {frames:(stream,send)=>masked(stream,send?async rgb=>{const m=await make(rgb);await send(m);return m}:make)}
 }catch{return null}
}
module.exports=people
Object.assign(module.exports,{apart,dilate,outline,masked,spread})
if(require.main===module){
 const [,,input,W,H]=process.argv
 answer(input,[+W,+H]).then(()=>process.exit(0),()=>process.exit(1))
}
