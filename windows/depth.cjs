// Depth map of a video: Video Depth Anything Small over windows of 32 frames, aligned into one scale, sharpened to the
// video size with the picture as a guide, written as one 16 bit grey PNG per frame (white = near). Relative, not metric.
// Usage: node depth.cjs video new-folder [rapida|alta]. Prints one JSON line per step, {"finished":code} at the end.
// MOV3D_RANGE: only that stretch of the video, PNGs numbered by the real frame. A repeated frame copies the map of
// the frame it repeats and is not shown to the network.
// Window and alignment follow DepthAnything/Video-Depth-Anything (video_depth.py, util.py), Apache 2.0.
const fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib'),{spawnSync}=require('node:child_process')
const stretch=require('./range.cjs'),{repeats}=require('./repeat.cjs'),L=require('./lang.cjs')
const home=process.env.MOV3D_AI||__dirname
const WINDOW=32,STEP=22,BLEND=8,KEYS=[0,12,24,25,26,27,28,29,30,31]
// Short side of the model input. Video memory grows with the pixels (MiB per pixel, measured on a RTX 3060).
const SHORT={rapida:280,alta:392},NEED=.022
const NO_MODEL=8
// Guided filter: radius in model pixels and how much the picture may vary before an edge is followed.
const RADIUS=1,EPS=1e-3
const LEVEL=1
// A graphics card short of memory can answer nonsense without any error (seen: whole windows black). Two guards: the
// first window is also run on the processor, and frames shared by two windows must come out nearly the same.
const SAME=.02,SEAM=.1
const fail=(message,code=1)=>Object.assign(Error(message),{code})

function modelFile(){
 const dirs=[home,process.env.LOCALAPPDATA&&path.join(process.env.LOCALAPPDATA,'MOV3D')]
 return dirs.filter(Boolean).map(d=>path.join(d,'depth.onnx')).find(f=>fs.existsSync(f))
}
// As the official resize: the short side becomes `short`, both multiples of 14; very wide pictures get smaller.
function modelSize(w,h,short){
 const ratio=Math.max(w,h)/Math.min(w,h)
 if(ratio>1.78)short=Math.round(short*1.777/ratio/14)*14
 const k=short/Math.min(w,h),fit=v=>Math.max(14,Math.round(v*k/14)*14)
 return [fit(w),fit(h)]
}
function planar(rgb,n){
 const a=new Float32Array(3*n),mean=[.485,.456,.406],dev=[.229,.224,.225]
 for(let c=0;c<3;c++){const k=1/(255*dev[c]),o=-mean[c]/dev[c];for(let p=0;p<n;p++)a[c*n+p]=rgb[3*p+c]*k+o}
 return a
}

// A cut: the colours of the whole picture and the picture itself both change at once.
function signature(rgb,[W,H]){
 const hist=new Float32Array(64),thumb=new Float32Array(32*18*3),count=new Float32Array(32*18)
 for(let y=0;y<H;y++)for(let x=0;x<W;x++){
  const q=3*(y*W+x),t=Math.floor(y*18/H)*32+Math.floor(x*32/W)
  hist[(rgb[q]>>6)*16+(rgb[q+1]>>6)*4+(rgb[q+2]>>6)]+=1/(W*H)
  for(let c=0;c<3;c++)thumb[3*t+c]+=rgb[q+c]
  count[t]++
 }
 for(let t=0;t<count.length;t++)for(let c=0;c<3;c++)thumb[3*t+c]/=count[t]||1
 return {hist,thumb}
}
function isCut(a,b){
 let h=0,d=0
 for(let i=0;i<64;i++)h+=Math.abs(a.hist[i]-b.hist[i])/2
 for(let i=0;i<a.thumb.length;i++)d+=Math.abs(a.thumb[i]-b.thumb[i])/a.thumb.length
 return h>.4&&d>25
}

// Least squares scale and shift that take `from` onto `to`.
function scaleShift(from,to){
 let n=0,x=0,y=0,xx=0,xy=0
 for(let j=0;j<from.length;j++){const a=from[j],b=to[j];for(let i=0;i<a.length;i++){n++;x+=a[i];y+=b[i];xx+=a[i]*a[i];xy+=a[i]*b[i]}}
 const det=xx*n-x*x
 return det>1e-9*xx*n?[(n*xy-x*y)/det,(xx*y-x*xy)/det]:[1,0]
}
// How far apart two sets of maps are, as a share of the range of the first.
function apart(a,b){
 let e=0,n=0,min=Infinity,max=-Infinity
 for(let j=0;j<a.length;j++)for(let i=0;i<a[j].length;i++){const v=a[j][i],d=v-b[j][i];e+=d*d;n++;if(v<min)min=v;if(v>max)max=v}
 return Math.sqrt(e/n)/(max-min||1)
}
// Joins the outputs of the windows of one shot. push() takes the 32 maps of a window and returns the finished ones.
function aligner(){
 let tail,refs
 return {
  push(raw){
   if(!tail){
    tail=raw.slice(WINDOW-BLEND).map(d=>d.slice());refs=[raw[0].slice(),raw[12].slice()]
    return raw.slice(0,WINDOW-BLEND).map(d=>d.slice())
   }
   const [s,t]=scaleShift([raw[0],raw[1]],refs),fit=d=>{const r=new Float32Array(d.length);for(let i=0;i<d.length;i++)r[i]=Math.max(0,s*d[i]+t);return r}
   const shared=tail.map((_,n)=>fit(raw[2+n]))
   this.error=apart(tail,shared)
   const out=tail.map((old,n)=>{const post=shared[n],w=n/(BLEND-1);for(let i=0;i<post.length;i++)post[i]=old[i]*(1-w)+post[i]*w;return post})
   for(let i=2+BLEND;i<WINDOW-BLEND;i++)out.push(fit(raw[i]))
   tail=raw.slice(WINDOW-BLEND).map(fit);refs=[refs[0],fit(raw[12])]
   return out
  },
  end(){return tail||[]}
 }
}
// One depth map per frame, in order. frames: RGB at model size. infer(tensor of 32 frames) gives the 32 maps in a row.
// A scene cut ends the shot: windows and alignment start again. emit(map, cutBefore) receives every frame.
async function depths(frames,size,infer,emit,seam=()=>{}){
 const [W,H]=size,n=W*H
 let buf=[],last=null,prev=null,join,given,seen,cut=false
 const fresh=()=>{buf=[];prev=null;join=aligner();given=0;seen=0}
 const give=async(maps,limit)=>{for(const m of maps){if(given>=limit)return;given++;await emit(m,cut);cut=false}}
 const window=async limit=>{
  const real=Array.from({length:WINDOW},(_,i)=>buf[Math.min(i,buf.length-1)])
  const input=prev?[prev[0],prev[12],...real.slice(2)]:real
  const data=new Float32Array(WINDOW*3*n)
  input.forEach((f,i)=>data.set(f,i*3*n))
  const out=await infer(data,W,H)
  prev=input
  const maps=join.push(Array.from({length:WINDOW},(_,i)=>out.subarray(i*n,(i+1)*n)))
  if(join.error!==undefined)seam(join.error)
  await give(maps,limit)
 }
 const finish=async()=>{
  while(buf.length){await window(seen);buf=buf.slice(STEP)}
  await give(join.end(),seen)
 }
 fresh()
 for await(const rgb of frames){
  const now=signature(rgb,size)
  if(last&&isCut(last,now)){await finish();fresh();cut=true}
  last=now;seen++
  buf.push(planar(rgb,n))
  if(buf.length===WINDOW){await window(Infinity);buf=buf.slice(STEP)}
 }
 await finish()
}

// Mean over a (2r+1) square, clipped at the borders.
function box(src,W,H,r){
 const mid=new Float32Array(W*H),out=new Float32Array(W*H),acc=new Float64Array(W)
 for(let y=0;y<H;y++){
  const row=y*W
  let s=0,c=0
  for(let x=0;x<r&&x<W;x++){s+=src[row+x];c++}
  for(let x=0;x<W;x++){
   if(x+r<W){s+=src[row+x+r];c++}
   if(x-r-1>=0){s-=src[row+x-r-1];c--}
   mid[row+x]=s/c
  }
 }
 let c=0
 for(let y=0;y<r&&y<H;y++){for(let x=0;x<W;x++)acc[x]+=mid[y*W+x];c++}
 for(let y=0;y<H;y++){
  if(y+r<H){for(let x=0;x<W;x++)acc[x]+=mid[(y+r)*W+x];c++}
  if(y-r-1>=0){for(let x=0;x<W;x++)acc[x]-=mid[(y-r-1)*W+x];c--}
  for(let x=0;x<W;x++)out[y*W+x]=acc[x]/c
 }
 return out
}
// Guided filter with a colour guide, coefficients at model size (He and Sun): depth p (0..1) and the picture `low` at
// that size give, around every pixel, depth = a.colour + b.
function coefficients(p,low,[W,H],r=RADIUS,eps=EPS){
 const n=W*H,I=[0,1,2].map(c=>{const a=new Float32Array(n);for(let i=0;i<n;i++)a[i]=low[3*i+c]/255;return a})
 const times=(a,b)=>{const o=new Float32Array(n);for(let i=0;i<n;i++)o[i]=a[i]*b[i];return o},mean=a=>box(a,W,H,r)
 const m=I.map(mean),mp=mean(p),ip=I.map(a=>mean(times(a,p)))
 const s=[[0,0],[0,1],[0,2],[1,1],[1,2],[2,2]].map(([i,j])=>mean(times(I[i],I[j])))
 const out=[0,1,2,3].map(()=>new Float32Array(n))
 for(let k=0;k<n;k++){
  const x=m[0][k],y=m[1][k],z=m[2][k]
  const a=s[0][k]-x*x+eps,b=s[1][k]-x*y,c=s[2][k]-x*z,d=s[3][k]-y*y+eps,e=s[4][k]-y*z,f=s[5][k]-z*z+eps
  const u=ip[0][k]-x*mp[k],v=ip[1][k]-y*mp[k],w=ip[2][k]-z*mp[k]
  const A=d*f-e*e,B=c*e-b*f,C=b*e-c*d,D=a*f-c*c,E=b*c-a*e,F=a*d-b*b,det=a*A+b*B+c*C
  const q=(A*u+B*v+C*w)/det,t=(B*u+D*v+E*w)/det,h=(C*u+E*v+F*w)/det
  out[0][k]=q;out[1][k]=t;out[2][k]=h;out[3][k]=mp[k]-q*x-t*y-h*z
 }
 return out.map(mean)
}
// Where each full size pixel falls in the small picture: the two neighbours and the weight of the second.
function spots(full,small){
 return Array.from({length:full},(_,i)=>{const u=Math.max(0,Math.min(small-1,(i+.5)*small/full-.5)),a=Math.min(u|0,Math.max(0,small-2));return [a,Math.min(a+1,small-1),u-a]})
}
// Full size depth, 0..65535. rgb is the full picture; without it (plain bilinear) only p is stretched.
function upsample(p,low,size,[W,H],rgb,r,eps){
 const [w,h]=size,planes=rgb?coefficients(p,low,size,r,eps):[p],out=new Uint16Array(W*H),xs=spots(W,w),ys=spots(H,h)
 const rows=planes.map(()=>new Float32Array(w))
 for(let y=0;y<H;y++){
  const [y0,y1,t]=ys[y]
  planes.forEach((plane,c)=>{const row=rows[c];for(let x=0;x<w;x++)row[x]=plane[y0*w+x]*(1-t)+plane[y1*w+x]*t})
  const [A,B,C,D]=rows
  for(let x=0;x<W;x++){
   const [a,b,s]=xs[x]
   let v
   if(rgb){
    const q=3*(y*W+x)
    v=((A[a]+(A[b]-A[a])*s)*rgb[q]+(B[a]+(B[b]-B[a])*s)*rgb[q+1]+(C[a]+(C[b]-C[a])*s)*rgb[q+2])/255+D[a]+(D[b]-D[a])*s
   }else v=A[a]+(A[b]-A[a])*s
   out[y*W+x]=v<=0?0:v>=1?65535:v*65535+.5
  }
 }
 return out
}

// 16 bit grey PNG. Every row is stored as the difference to the row above, which packs smooth depth well.
function png(values,W,H,level=LEVEL){
 const line=2*W+1,raw=Buffer.allocUnsafe(line*H)
 for(let y=0;y<H;y++){
  let at=y*line
  raw[at++]=2
  for(let x=0;x<W;x++){
   const v=values[y*W+x],u=y?values[(y-1)*W+x]:0
   raw[at++]=(v>>8)-(u>>8);raw[at++]=(v&255)-(u&255)
  }
 }
 const chunk=(type,data)=>{
  const c=Buffer.alloc(12+data.length)
  c.writeUInt32BE(data.length,0);c.write(type,4,'latin1');data.copy(c,8);c.writeUInt32BE(zlib.crc32(c.subarray(4,8+data.length)),8+data.length)
  return c
 }
 const head=Buffer.alloc(13)
 head.writeUInt32BE(W,0);head.writeUInt32BE(H,4);head[8]=16
 return new Promise((ok,no)=>zlib.deflate(raw,{level},(e,packed)=>e?no(e):ok(Buffer.concat([Buffer.from('89504e470d0a1a0a','hex'),chunk('IHDR',head),chunk('IDAT',packed),chunk('IEND',Buffer.alloc(0))]))))
}
// Robust limits of the whole video: a sample of every map, then the 0.5 and 99.5 percentiles.
function limits(sample){
 sample.sort()
 const at=q=>sample[Math.min(sample.length-1,Math.floor(q*sample.length))]
 const min=at(.005),max=at(.995)
 return {min,max:max>min?max:min+1}
}

// The session of the network. The graphics card only after ai.cjs has seen it work on this computer.
let binding
class Tensor{constructor(type,data,dims){this.type=type;this.data=data;this.dims=dims;this.size=data.length;this.location='cpu'}}
async function network(file,gpu){
 if(!binding){binding=require(path.join(home,'onnxruntime_binding.node'));binding.initOrtOnce(3,Tensor,true)}
 const s=new binding.InferenceSession()
 await s.loadModel(file,{executionProviders:(gpu?['dml','cpu']:['cpu']).map(name=>({name})),logSeverityLevel:3})
 return {close:()=>s.dispose?.(),infer:async(data,W,H)=>(await s.run({frames:new Tensor('float32',data,[1,WINDOW,3,H,W])},{depth:null},{})).depth.data}
}
// Free video memory in MiB, when the driver can say. NVIDIA only; elsewhere the run itself decides.
function freeMemory(){
 const p=spawnSync('nvidia-smi',['--query-gpu=memory.free','--format=csv,noheader,nounits'],{encoding:'utf8',windowsHide:true,timeout:10000})
 const v=parseInt(p.stdout)
 return Number.isFinite(v)?v:null
}
// The ways to try, best first.
function plans(w,h,quality,card,free){
 const all=(quality==='alta'?['alta','rapida']:['rapida']).map(q=>({quality:q,size:modelSize(w,h,SHORT[q]),gpu:true}))
 const fits=card?all.filter(p=>free===null||p.size[0]*p.size[1]*NEED<free-300):[]
 return [...fits,{quality:'rapida',size:modelSize(w,h,SHORT.rapida),gpu:false}]
}
const WARN={get rapida(){return L('Pouca memória na placa de vídeo: usando a qualidade rápida.','Low graphics card memory: using fast quality.')},get cpu(){return L('Placa de vídeo indisponível ou sem memória: usando o processador (mais demorado).','Graphics card unavailable or out of memory: using the processor (slower).')}}
const canceled=()=>L('Cancelado.','Canceled.')

// What the app and the exporters get from a folder made here. from: the video frame of the first PNG, of a stretch.
function layer(dir){
 const d=JSON.parse(fs.readFileSync(path.join(dir,'depth.json'),'utf8'))
 const first=fs.readdirSync(dir).filter(f=>f.endsWith('.png')).sort((a,b)=>a.length-b.length||(a<b?-1:1))[0]
 return {first:path.resolve(dir,first).replace(/\\/g,'/'),frames:d.frames,fps:d.fps,width:d.width,height:d.height,duration:d.frames/d.fps,...d.first!==undefined&&{from:d.first}}
}

function leftovers(out){
 const dir=path.dirname(out),head=path.basename(out)+'.parcial-'
 for(const f of fs.readdirSync(dir)){
  if(!f.startsWith(head))continue
  try{process.kill(+f.slice(head.length),0)}catch(e){if(e.code==='ESRCH')fs.rmSync(path.join(dir,f),{recursive:true,force:true})}
 }
}
// deps: {info, decode(size), open(plan), card, free, say, stop, range}, all replaceable in tests.
async function run(video,out,quality,deps){
 const {info,open,say=()=>{},stop=()=>false,range=null}=deps
 const {w,h,fps,times}=info
 const [first,end]=range||[0,times.length-1],total=end-first+1
 if(range&&!(end<times.length))throw fail(L('Trecho inválido: o vídeo tem '+times.length+' quadros.','Invalid range: the video has '+times.length+' frames.'))
 // Nothing after the stretch is decoded; what comes before it is only read past.
 const decode=!range?deps.decode:async function*(size){
  let i=0
  for await(const rgb of deps.decode(size)){
   if(i>=first)yield rgb
   if(i++>=end)return
  }
 }
 out=path.resolve(out)
 if(fs.existsSync(out))throw fail(L('A pasta de saída já existe: ','The output folder already exists: ')+out)
 fs.mkdirSync(path.dirname(out),{recursive:true})
 leftovers(out)
 const list=plans(w,h,quality,deps.card,deps.free??null)
 // PNGs of natural depth take about half of their raw size; the maps in between stay at model size.
 const need=total*(w*h*2*.6+list[0].size[0]*list[0].size[1]*4)+200e6
 const disk=fs.statfsSync(path.dirname(out))
 if(disk.bavail*disk.bsize<need)throw fail(L('Falta espaço em disco: são precisos cerca de '+Math.ceil(need/1e9)+' GB.','Not enough disk space: about '+Math.ceil(need/1e9)+' GB are needed.'))
 const temp=out+'.parcial-'+process.pid,pictures=path.join(temp,'png'),low=path.join(temp,'low.bin')
 const remove=()=>fs.rmSync(temp,{recursive:true,force:true})
 const check=()=>{if(stop())throw fail(canceled())}
 const quit=()=>{try{remove()}catch{}process.exit(1)}
 const signals=['SIGINT','SIGTERM','SIGHUP']
 signals.forEach(s=>process.once(s,quit))
 try{
  fs.mkdirSync(pictures,{recursive:true})
  if(quality!==list[0].quality)say({warning:WARN.rapida})
  if(!list[0].gpu)say({warning:WARN.cpu})
  // First pass: the model, all maps to disk in one scale.
  let plan,count,cuts,same
  for(let k=0;;k++){
   plan=list[k];count=0;cuts=[]
   // same[i]: the frame of the stretch that frame i repeats, or itself. The network sees only the latter.
   same=[]
   const distinct=[],own=repeats(plan.size)
   const pictures=async function*(){for await(const rgb of decode(plan.size)){const i=same.length,j=own(rgb);same.push(j);if(j===i){distinct.push(i);yield rgb}}}
   const file=fs.openSync(low,'w')
   let net,checked=!plan.gpu
   const bad=()=>{throw fail(L('A placa de vídeo devolveu valores errados.','The graphics card returned wrong values.'))}
   try{
    net=await open(plan)
    const infer=async(data,W,H)=>{
     const got=await net.infer(data,W,H)
     if(!checked){
      checked=true
      const cpu=await open({...plan,gpu:false})
      try{if(!(apart([await cpu.infer(data,W,H)],[got])<SAME))bad()}finally{await cpu.close?.()}
     }
     return got
    }
    await depths(pictures(),plan.size,infer,async(map,cut)=>{
     check()
     const i=distinct[count]
     if(cut)cuts.push(first+i)
     fs.writeSync(file,Buffer.from(map.buffer,map.byteOffset,map.byteLength))
     count++
     say({step:'depth',frame:i+1,total})
    },error=>{if(plan.gpu&&!(error<SEAM))bad()})
    // Repeated frames at the end.
    if(count&&distinct.at(-1)<same.length-1)say({step:'depth',frame:same.length,total})
    break
   }catch(e){
    if(e.message===canceled()||k+1>=list.length)throw e
    say({warning:list[k+1].gpu?WARN.rapida:WARN.cpu,detail:e.message})
   }finally{fs.closeSync(file);await net?.close?.()}
  }
  if(!count)throw fail(L('Não foi possível ler o vídeo.','Could not read the video.'))
  const [mw,mh]=plan.size,n=mw*mh,map=new Float32Array(n),bytes=Buffer.from(map.buffer)
  const file=fs.openSync(low,'r')
  try{
   const read=i=>fs.readSync(file,bytes,0,bytes.length,i*bytes.length)
   const stride=Math.max(1,Math.floor(count*n/2e6))|1,sample=[]
   for(let i=0;i<count;i++){read(i);for(let p=i%stride;p<n;p+=stride)sample.push(map[p])}
   const frames=same.length
   const {min,max}=limits(Float32Array.from(sample))
   // Second pass: each map sharpened with its picture and written.
   const name=path.basename(video,path.extname(video)),digits=Math.max(4,String(first+frames-1).length)
   const small=decode(plan.size)[Symbol.asyncIterator](),busy=new Set()
   let i=0,made=0,packed,broken
   try{
    for await(const rgb of decode([w,h])){
     if(i>=frames)break
     check();if(broken)throw broken
     const guide=(await small.next()).value
     const to=path.join(pictures,name+'_'+String(first+i).padStart(digits,'0')+'.png')
     // A repeated frame gets the very file of the frame it repeats, which is the last one made.
     if(same[i]===i){
      read(made++)
      for(let p=0;p<n;p++)map[p]=Math.max(0,Math.min(1,(map[p]-min)/(max-min)))
      packed=png(upsample(map,guide,plan.size,[w,h],rgb),w,h)
     }
     const job=packed.then(b=>fs.promises.writeFile(to,b)).catch(e=>{broken=e}).finally(()=>busy.delete(job))
     busy.add(job)
     if(busy.size>=4)await Promise.race(busy)
     say({step:'write',frame:++i,total:frames})
    }
   }finally{await Promise.all(busy);await small.return?.()}
   if(broken)throw broken
   if(i!==frames)throw fail(L('O vídeo mudou durante a leitura.','The video changed while it was being read.'))
   const data={version:1,width:w,height:h,fps,frames,near:'white',min,max,quality:plan.quality,model:plan.size,cuts,...range&&{first}}
   fs.writeFileSync(path.join(pictures,'depth.json'),JSON.stringify(data))
   check()
   if(fs.existsSync(out))throw fail(L('A pasta de saída já existe: ','The output folder already exists: ')+out)
   fs.renameSync(pictures,out)
   return data
  }finally{fs.closeSync(file)}
 }finally{signals.forEach(s=>process.off(s,quit));remove()}
}

async function main(){
 const [,,video,out,asked='rapida']=process.argv
 const quality=asked.replace('á','a')
 if(!out||!SHORT[quality])throw fail(L('Uso: depth.cjs <video> <pasta-de-saida> [rapida|alta]','Usage: depth.cjs <video> <output-folder> [rapida|alta]'))
 const file=modelFile()
 if(!file)throw fail(L('Falta o modelo de profundidade (depth.onnx). Baixe o complemento de profundidade.','The depth model (depth.onnx) is missing. Download the depth add-on.'),NO_MODEL)
 const input=path.resolve(video),decoder=require('./decoder.cjs'),{probe}=require('./after.cjs'),info=probe(input)
 const card=require('./ai.cjs').card()
 let last=0
 await run(input,out,quality,{
  info,card,free:card?freeMemory():null,range:stretch(),
  decode:size=>decoder(input,'rgb24',size),
  open:plan=>network(file,plan.gpu),
  // One line per step, at most ten a second.
  say:m=>{const now=Date.now();if(m.step&&process.env.MOV3D_RANGE)m.first=stretch()[0];if(m.step&&m.frame<m.total&&now-last<100)return;last=now;process.stdout.write(JSON.stringify(m)+'\n')}
 })
}
// The graphics card may, rarely, hold a finished process: the app reads this line and does not wait for it.
if(require.main===module)main().catch(e=>{console.error(e.message||String(e));process.exitCode=typeof e.code==='number'?e.code:1})
 .then(()=>process.stdout.write(JSON.stringify({finished:process.exitCode||0})+'\n'))
module.exports={run,depths,aligner,apart,scaleShift,signature,isCut,modelSize,plans,upsample,coefficients,box,png,limits,layer,modelFile,network,planar,NO_MODEL}
