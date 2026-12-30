// The two networks, on the ONNX Runtime native binding kept flat in the app folder (no node_modules).
// D-FINE finds objects (always CPU: DirectML returns wrong values). SAM 2.1 Tiny cuts them out: the video model,
// whose memory carries each cut from frame to frame. A single cut is its image encoder and mask decoder alone.
const fs=require('node:fs'),path=require('node:path'),{spawnSync}=require('node:child_process')
const M=require('./mask.cjs')
const home=process.env.MOV3D_AI||__dirname
let binding
class Tensor{constructor(type,data,dims){this.type=type;this.data=data;this.dims=dims;this.size=data.length;this.location='cpu'}}
const tensor=(type,data,dims)=>new Tensor(type,data,dims)
// A missing or broken DirectML takes the whole process down, no error to catch. So the graphics card is tried first in a
// process of its own (node ai.cjs probe), and only used when that one comes back.
let card
function useCard(){
 if(process.env.MOV3D_CPU==='1')return false
 if(require.main===module)return true
 card??=String(spawnSync(process.execPath,[__filename,'probe'],{stdio:['ignore','pipe','ignore'],windowsHide:true,timeout:30000}).stdout).includes('ready')
 return card
}
function session(file,gpu,threads){
 if(!binding){binding=require(path.join(home,'onnxruntime_binding.node'));binding.initOrtOnce(3,Tensor,true)}
 if(!fs.existsSync(path.join(home,file)))throw Error(require('./lang.cjs')('Falta o modelo de IA: ','Missing AI model: ')+file)
 const load=async names=>{
  const s=new binding.InferenceSession()
  await s.loadModel(path.join(home,file),{executionProviders:names.map(name=>({name})),logSeverityLevel:3,...threads&&{intraOpNumThreads:threads}})
  return s
 }
 const open=load(gpu&&useCard()?['dml','cpu']:['cpu']).catch(e=>{if(!gpu)throw e;return load(['cpu'])})
 return async feeds=>{const s=await open;return s.run(feeds,Object.fromEntries(s.outputMetadata.map(m=>[m.name,null])),{})}
}
// Bilinear resample of the square or rectangle V = [x,y,w,h] of an RGB frame into a planar float tensor.
// Coordinates are continuous: pixel i covers i..i+1. Outside the frame the border repeats.
function sample(rgb,[W,H],V,n,mean,dev){
 const a=new Float32Array(3*n*n),xs=new Int32Array(n),ws=new Float32Array(n)
 for(let x=0;x<n;x++){const u=Math.max(0,Math.min(W-1.001,V[0]+(x+.5)*V[2]/n-.5));xs[x]=u|0;ws[x]=u-(u|0)}
 const k=[0,1,2].map(c=>1/(255*dev[c])),o=[0,1,2].map(c=>-mean[c]/dev[c])
 for(let y=0;y<n;y++){
  const v=Math.max(0,Math.min(H-1.001,V[1]+(y+.5)*V[3]/n-.5)),y0=v|0,t=v-y0
  for(let x=0;x<n;x++){
   const q=3*(y0*W+xs[x]),s=ws[x],r=q+3*W,p=y*n+x
   for(let c=0;c<3;c++)a[c*n*n+p]=((rgb[q+c]*(1-s)+rgb[q+3+c]*s)*(1-t)+(rgb[r+c]*(1-s)+rgb[r+3+c]*s)*t)*k[c]+o[c]
  }
 }
 return tensor('float32',a,[1,3,n,n])
}
const MEAN=[.485,.456,.406],DEV=[.229,.224,.225]
// The parts of SAM 2.1 Tiny, loaded once. On the processor the small mask decoder is far faster with a few threads.
let parts
function model(){
 if(parts)return parts
 const image=session('sam-image.onnx',true),mask=session('sam-mask.onnx',true,8)
 // One picture (the window V of a frame) through the encoder.
 const encode=async(rgb,size,V=[0,0,...size])=>({...await image({pixel_values:sample(rgb,size,V,1024,MEAN,DEV)}),V})
 // prompt = {box:[x0,y0,x1,y1], points:[[x,y]]} in frame coordinates. A box is two points labelled 2 and 3.
 // Without a prompt the features already carry the memory.
 const decode=async(code,features,{box,points=[]}={})=>{
  // A box that runs past the picture confuses the model: prompts stay inside the window.
  const V=code.V,inside=v=>Math.max(0,Math.min(1024,v)),to=([x,y])=>[inside((x-V[0])*1024/V[2]),inside((y-V[1])*1024/V[3])]
  const p=points.map(to),l=points.map(()=>1)
  if(box){p.push(to([box[0],box[1]]),to([box[2],box[3]]));l.push(2,3)}
  if(!p.length){p.push([0,0]);l.push(-1)}
  return mask({feats0:code.feats0,feats1:code.feats1,feats2_cond:features,input_points:tensor('float32',Float32Array.from(p.flat()),[1,1,p.length,2]),input_labels:tensor('int32',Int32Array.from(l),[1,1,l.length])})
 }
 return parts={encode,decode}
}
const cutOf=(r,V)=>({V,v:Float32Array.from(r.low_res_mask.data)})
// One cut of one picture: sam()(rgb,size,window) encodes it; the returned function decodes prompts.
function sam(){
 const {encode,decode}=model()
 return async(rgb,size,V)=>{
  const code=await encode(rgb,size,V)
  return async prompt=>{
   const r=await decode(code,code.feats2_no_mem,prompt)
   return {score:[r.iou.data[0]],present:r.object_score_logits.data[0],masks:[cutOf(r,code.V)]}
  }
 }
}
const WINDOW=2.4,AGREE=.7
// Following: each object keeps a memory of its cut in the first frame and in the last frames of each direction.
let memory
function video(){
 if(memory)return memory
 const {encode,decode}=model()
 const attention=session('sam-attention.onnx',true),encoder=session('sam-memory.onnx',true),place=session('sam-pointer.onnx',false)
 const K=JSON.parse(fs.readFileSync(path.join(home,'sam-constants.json'))),TIME=K.memory_temporal_positional_encoding.map(r=>Float32Array.from(r.flat(3)))
 // 7 memories of 4096 tokens and 16 object pointers of 4 tokens, each token 64 wide.
 const BLOCK=4096,SLOTS=7,POINTERS=16,TOKENS=SLOTS*BLOCK+4*POINTERS
 const remember=async(code,r,clicked)=>{
  const m=await encoder({feats2:code.feats2,high_res_mask:tensor('float32',r.high_res_mask.data,[1,1,1024,1024]),object_score_logits:tensor('float32',r.object_score_logits.data,[1,1]),binarize:tensor('float32',Float32Array.of(clicked),[])})
  return {t:m.memory_tokens.data,p:m.memory_pos.data,ptr:r.object_pointer.data}
 }
 const flat=t=>{const d=t.data,r=new Float32Array(BLOCK*256);for(let c=0;c<256;c++)for(let a=0;a<BLOCK;a++)r[a*256+c]=d[c*BLOCK+a];return tensor('float32',r,[BLOCK,1,256])}
 // The current picture as the attention takes it, shared by all objects of a frame. The positions never change.
 let places
 const prepare=code=>code.flat??={current_vision_features:flat(code.feats2),current_vision_position_embeddings:places??=flat(code.vision_pos_embed)}
 // The networks copy their inputs, so one pair of buffers serves every step.
 const mem=new Float32Array(TOKENS*64),pos=new Float32Array(TOKENS*64)
 const attend=async(code,seed,past,k,length)=>{
  const blocks=[{m:seed,row:SLOTS-1}]
  for(let q=1;q<SLOTS;q++){const m=past[past.length-q];if(m)blocks.push({m,row:q-1})}
  while(blocks.length<SLOTS)blocks.push(blocks.length>1?blocks[1]:blocks[0])
  blocks.forEach(({m,row},j)=>{
   const at=j*BLOCK*64,e=TIME[row]
   mem.set(m.t,at);pos.set(m.p,at)
   for(let a=at;a<at+BLOCK*64;a+=64)for(let c=0;c<64;c++)pos[a+c]+=e[c]
  })
  const list=[[seed.ptr,k]]
  for(let q=1;q<POINTERS&&q<=past.length;q++)list.push([past[past.length-q].ptr,q])
  while(list.length<POINTERS)list.push(list.at(-1))
  const far=(await place({normalized_diffs:tensor('float32',Float32Array.from(list,v=>v[1]/(Math.max(2,Math.min(length,POINTERS))-1)),[POINTERS])})).pointer_pos.data
  list.forEach(([d],j)=>{const at=(SLOTS*BLOCK+4*j)*64;mem.set(d,at);for(let a=0;a<4;a++)pos.set(far.subarray(64*j,64*j+64),at+64*a)})
  return (await attention({...prepare(code),memory:tensor('float32',mem,[TOKENS,1,64]),memory_pos:tensor('float32',pos,[TOKENS,1,64])})).conditioned_feats
 }
 const close=sam()
 return memory={
  encode:(rgb,size)=>encode(rgb,size),
  // The mask covers the whole frame with 256 x 256 dots: coarse for a small object. A second look in a window around
  // it gives a sharper outline, and is only taken when it agrees with what the memory says.
  async sharpen(rgb,size,mask){
   const got=M.measure(mask,size)
   if(!got)return mask
   const b=got.box,z=WINDOW*Math.max(b[2]-b[0],b[3]-b[1])
   // A large object is already sharp enough: the second look is skipped, and with it time.
   if(z>.5*Math.max(...size))return mask
   const fine=(await (await close(rgb,size,[(b[0]+b[2]-z)/2,(b[1]+b[3]-z)/2,z,z]))({box:b})).masks[0]
   return M.agree(M.clean(fine),mask)>AGREE?fine:mask
  },
  // A new object on the frame it was chosen. length is the number of frames of the video.
  object(length){
   let seed
   const past=[]
   const push=m=>{past.push(m);if(past.length>SLOTS-1){const old=past[past.length-SLOTS];old.t=old.p=null}if(past.length>POINTERS)past.shift()}
   return {
    async start(code,prompt){
     const r=await decode(code,code.feats2_no_mem,prompt)
     seed=await remember(code,r,1);past.length=0
     return {score:r.object_score_logits.data[0],iou:r.iou.data[0],mask:cutOf(r,code.V)}
    },
    // The other direction starts again from the chosen frame alone.
    rewind(){past.length=0},
    // k: how many frames away from the chosen one.
    async next(code,k){
     const r=await decode(code,await attend(code,seed,past,k,length)),score=r.object_score_logits.data[0]
     push(await remember(code,r,0))
     return {score,iou:r.iou.data[0],mask:cutOf(r,code.V)}
    }
   }
  }
 }
}
const COCO='person,bicycle,car,motorbike,aeroplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,sofa,pottedplant,bed,diningtable,toilet,tvmonitor,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush'.split(',')
function dfine(){
 const run=session('dfine.onnx',false)
 return async(rgb,size,least=.4)=>{
  const r=await run({pixel_values:sample(rgb,size,[0,0,...size],640,[0,0,0],[1,1,1])}),L=r.logits.data,B=r.pred_boxes.data,found=[]
  for(let i=0;i<300;i++){
   let best=0
   for(let c=1;c<80;c++)if(L[i*80+c]>L[i*80+best])best=c
   const score=1/(1+Math.exp(-L[i*80+best])),[x,y,w,h]=B.subarray(4*i,4*i+4)
   if(score>=least)found.push({label:COCO[best],score,box:[x-w/2,y-h/2,x+w/2,y+h/2].map(v=>Math.max(0,Math.min(1,v)))})
  }
  found.sort((a,b)=>b.score-a.score)
  return found.filter((a,i)=>!found.slice(0,i).some(b=>overlap(a.box,b.box)>.6))
 }
}
function overlap(a,b){
 const w=Math.min(a[2],b[2])-Math.max(a[0],b[0]),h=Math.min(a[3],b[3])-Math.max(a[1],b[1]),i=Math.max(0,w)*Math.max(0,h)
 return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i||1)
}
module.exports={sam,video,card:useCard,dfine,overlap,sample,COCO,session,tensor}
// One cut of a blank picture and one step with memory exercise every network that goes to the card.
if(require.main===module&&process.argv[2]==='probe')(async()=>{
 const {encode}=video(),o=video().object(2),code=await encode(new Uint8Array(64*64*3),[64,64])
 await o.start(code,{points:[[32,32]]});await o.next(code,1)
 process.stdout.write('ready\n')
})().catch(()=>process.exit(1))
