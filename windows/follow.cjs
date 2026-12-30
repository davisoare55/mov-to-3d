// node follow.cjs <video> <camera.json|-> <request.json> <result.json>   Follows objects through the whole video.
const fs=require('node:fs'),path=require('node:path')
const F=require('./fit.cjs'),M=require('./mask.cjs'),open=require('./frames.cjs'),ai=require('./ai.cjs'),track=require('./track.cjs'),solid=require('./solid.cjs'),recover=require('./recover.cjs'),lathe=require('./lathe.cjs')
const range=require('./range.cjs'),L=require('./lang.cjs')
const round=(v,k=1e5)=>Math.round(v*k)/k
const median=v=>v.sort((a,b)=>a-b)[v.length>>1]
// Least IoU of the drawn solid and the cut (their hulls) for the mesh to be shown.
const COVER=.72
// Least squares for small dense systems (normal equations already built).
function gauss(A,b){
 const n=b.length
 for(let i=0;i<n;i++){
  let p=i
  for(let k=i+1;k<n;k++)if(Math.abs(A[k][i])>Math.abs(A[p][i]))p=k
  ;[A[i],A[p]]=[A[p],A[i]];[b[i],b[p]]=[b[p],b[i]]
  if(Math.abs(A[i][i])<1e-12)return null
  for(let k=0;k<n;k++)if(k!==i){const f=A[k][i]/A[i][i];for(let j=i;j<n;j++)A[k][j]-=f*A[i][j];b[k]-=f*b[i]}
 }
 return b.map((v,i)=>v/A[i][i])
}
// An object that stays put in the world gives its distance away: unit*t turns into one fixed point.
// poses = [{i,t}] in any unit. Returns the unit in camera-scene units, or null when it does not stay put.
function standing(poses,camera){
 const rows=[]
 for(const {i,t} of poses){const c=camera.frames[i];if(c?.C&&c.R)rows.push({a:F.tv(c.R,t),C:c.C})}
 if(rows.length<12)return null
 const A=[0,1,2,3].map(()=>[0,0,0,0]),b=[0,0,0,0]
 for(const {a,C} of rows)for(let k=0;k<3;k++){
  // s*a[k] - P[k] = -C[k]
  const row=[a[k],0,0,0];row[k+1]=-1
  for(let p=0;p<4;p++){b[p]-=row[p]*C[k];for(let q=0;q<4;q++)A[p][q]+=row[p]*row[q]}
 }
 const x=gauss(A,b)
 if(!x||!(x[0]>0))return null
 const [s,...P]=x,off=rows.map(({a,C})=>Math.hypot(...[0,1,2].map(k=>s*a[k]+C[k]-P[k]))),far=s*median(rows.map(r=>Math.hypot(...r.a)))
 const mean=[0,1,2].map(k=>rows.reduce((v,r)=>v+r.C[k],0)/rows.length),spread=Math.max(...rows.map(r=>Math.hypot(...[0,1,2].map(k=>r.C[k]-mean[k]))))
 return spread>.08*far&&Math.sqrt(off.reduce((v,d)=>v+d*d,0)/off.length)<.01*far?s:null
}
// Median depth of the camera's point cloud, or a nominal distance when there is no camera.
function depth(camera){
 const c=camera?.frames.find(f=>f?.C&&f.R)
 const z=c?(camera.cloud||[]).map(X=>F.mv(c.R,F.sub(X,c.C))[2]).filter(v=>v>0):[]
 return z.length?median(z):10
}
async function main(){
 const [,,video,cameraFile,requestFile,out]=process.argv
 if(!out)throw Error(L('Uso: follow.cjs <video> <camera.json|-> <pedido.json> <saida.json>','Usage: follow.cjs <video> <camera.json|-> <request.json> <output.json>'))
 if(fs.existsSync(out))throw Error('Output exists: '+out)
 const input=path.resolve(video),request=JSON.parse(fs.readFileSync(requestFile,'utf8').replace(/^﻿/,''))
 const camera=cameraFile==='-'?null:JSON.parse(fs.readFileSync(cameraFile,'utf8').replace(/^﻿/,''))
 if(!request.objects?.length)throw Error(L('Nenhum objeto no pedido.','No object in the request.'))
 const stretch=range(),full=open(input),{size}=full,[W,H]=size
 const total=camera?camera.frames.length:open.count(input)
 const [from,to]=stretch?[stretch[0],Math.min(stretch[1],total-1)]:[0,total-1]
 if(from>=to)throw Error(L('Trecho fora do vídeo.','The range is outside the video.'))
 for(const w of request.objects)if(stretch&&!((w.frame|0)>=from&&(w.frame|0)<=to))throw Error(L('O quadro escolhido de "'+w.name+'" está fora do trecho.','The frame picked for "'+w.name+'" is outside the range.'))
 // Lens in video pixels: the camera's, scaled, or the same assumption the camera tracking makes.
 const f=camera?camera.f*W/camera.width:.9*Math.max(W,H),cam={f,cx:W/2,cy:H/2}
 const grid=camera?[camera.width,camera.height]:require('./decoder.cjs').grid(W,H)
 const cv=await new Promise(ok=>require('./cv.js').then(c=>{delete c.then;ok(c)}))
 const sam=ai.sam(),engine=ai.video(),card=ai.card(),objects=[],of=request.objects.length
 // Without the graphics card each frame takes seconds: on long work the model sees one frame in a few.
 const look=card?1:Math.max(1,Math.min(4,Math.ceil(total*of/150)))
 const length=to-from+1,say=(object,step,frame)=>process.stdout.write(JSON.stringify({object,of,step,frame,total:length,...!card&&{slow:true}})+'\n')
 try{
  // Everything works on the pictures of the stretch, each once; the results go back to the frames of the video.
  const src=await open.distinct(full,total,[from,to]),count=src.real.length
  const scene=camera&&{...camera,frames:src.real.map(i=>camera.frames[i])}
  const chosen=request.objects.map(w=>({...w,frame:src.of[Math.max(from,Math.min(to,w.frame|0))]}))
  // All objects are followed together (object 0), so each frame is read by the model only once. A repeated frame is
  // reported along with its picture.
  const seenAt=Array.from({length:count},()=>[]);src.of.forEach((k,i)=>{if(k>=0)seenAt[k].push(i-from)})
  const all=await track(cv,src,engine,chosen,count,(k,i)=>seenAt[i].forEach(f=>say(0,'follow',f)),look)
  for(const [k,wanted] of chosen.entries()){
   const followed=all[k]
   if(!followed){console.error(L('Não consegui recortar: ','Could not cut out: ')+wanted.name);continue}
   const kind=['cylinder','ball','box'].includes(wanted.shape)?wanted.shape:'other'
   const sized=v=>round(Math.max(0,Math.min(1,v)),1e4)
   const frameBox=box=>box.map((v,i)=>sized(v/size[i%2]))
   const polygon=l=>l?M.simplify(l,Math.max(W,H)/900).map(p=>[sized(p[0]/W),sized(p[1]/H)]):[]
   const outline=f=>polygon(solid.loopsOf(f)[0])
   let entry=null
   if(kind!=='other'){
    const step=i=>say(k+1,'shape',Math.max(0,Math.min(length-1,Math.round((i+1)*length/count)-1)))
    let got=null
    if(kind==='cylinder'){
     // A profile that is not straight (bottle, glass) has its own solid.
     const found=lathe.profile(followed.frames.map(f=>f&&{loops:solid.loopsOf(f),cut:f.cut}))
     if(found.shape){
      const poses=lathe.poses(cam,followed.frames.map(f=>f&&{loops:solid.loopsOf(f)}),found,size,i=>step(Math.round(i*count/found.views.length)-1))
      // It is only kept when it explains the cuts well; a hand can carve a profile that the object does not have.
      const fits=poses.filter(Boolean).map(p=>p.iou)
      if(fits.length&&median(fits)>=.85)got={shape:found.shape,profile:found.shape.profile,rotation:'axis',frames:poses.map(p=>p&&{...p,spin:false})}
     }
    }
    got||=await measure(cv,src,sam,cam,kind,wanted.name,followed,step)
    if(got){
     // Entering and leaving: the solid is carried out from the frames that show all of it.
     got={...got,frames:lathe.edges(cam,got.shape,followed,got.frames)}
     entry=body(cam,scene,wanted,kind,got,followed,{frameBox,outline,scale:grid[0]/W})
    }
   }
   entry||=flat(cam,scene,wanted,followed,size,f=>frameBox(f.box),outline)
   if(entry)objects.push({...entry,frames:open.spread(entry.frames,src.of)});else console.error(L('Sem medida confiável: ','No reliable measure: ')+wanted.name)
  }
 }finally{await full.close()}
 if(!objects.length){console.error(L('Nenhum objeto pôde ser seguido.','No object could be followed.'));process.exitCode=7;return}
 const cameraF=camera?camera.f:.9*Math.max(...grid)
 fs.writeFileSync(out,JSON.stringify({version:1,width:grid[0],height:grid[1],f:cameraF,focal:camera?camera.focal:'presumida',camera:camera?'tracked':'still',...stretch&&{range:[from,to]},objects}),{flag:'wx'})
}
// Whether the solid drawn at this pose lands on the cut: a mesh off its object is worse than none.
function covers(cam,shape,pose,f){
 const P=shape.rim(pose.R,pose.t).map(p=>F.project(cam,p)),h=M.hull(P).map(i=>P[i]),loops=solid.loopsOf(f),all=loops.flat(),c=M.hull(all).map(i=>all[i])
 const span=k=>[Math.max(0,Math.min(...[...h,...c].map(p=>p[k]))),Math.min(2*(k?cam.cy:cam.cx),Math.max(...[...h,...c].map(p=>p[k])))]
 const [x0,x1]=span(0),[y0,y1]=span(1),step=Math.max(1,Math.sqrt(Math.max(1,(x1-x0)*(y1-y0)))/60)
 let both=0,any=0
 for(let y=y0+step/2;y<y1;y+=step)for(let x=x0+step/2;x<x1;x+=step){const a=solid.inHull(h,x,y),b=solid.inHull(c,x,y);both+=a&&b;any+=a||b}
 return both>=COVER*any
}
// Frames whose axis jumps away from what the frames around them say: seen nearly end on, a cylinder has two tilts with
// the same outline. Each frame is held against the straight line between neighbours on both sides (up to 6 frames);
// over 10 degrees off, and well over what is usual around it, it is a jump. A real fast turn is off everywhere alike.
function jumps(axes){
 const off=axes.map((y,i)=>{
  if(!y)return null
  const near=[];for(let j=Math.max(0,i-6);j<=Math.min(axes.length-1,i+6);j++)if(j!==i&&axes[j])near.push([j-i,axes[j]])
  const before=near.filter(n=>n[0]<0),after=near.filter(n=>n[0]>0)
  if(!before.length||!after.length||near.length<5)return null
  const p=[0,1,2].map(k=>median(before.flatMap(a=>after.map(b=>a[1][k]+(b[1][k]-a[1][k])*-a[0]/(b[0]-a[0])))))
  return Math.acos(Math.max(-1,Math.min(1,F.dot(y,p)/Math.hypot(...p))))*180/Math.PI
 })
 return off.map((d,i)=>d>10&&d>3*median(off.slice(Math.max(0,i-15),i+16).filter(v=>v!==null)))
}
// Where the middle of the whole object is on screen, for a cut that no solid explains: from the frames around it
// that are known (refs: {i, box of the cut, at: where the middle was}). A side of the cut on the border of the picture
// says nothing, so the place is taken from the side that is seen and the size of before.
function middle(refs,i,box,[W,H]){
 const near=.015*Math.max(W,H),size=[W,H]
 const before=refs.filter(r=>r.i<i).at(-1),after=refs.find(r=>r.i>i),list=[before,after].filter(Boolean),cut=box[0]<=near||box[1]<=near||box[2]>=size[0]-near||box[3]>=size[1]-near
 // An outline with all of it in sight: the offset of its neighbours only holds when they are close on both sides.
 if(!list.length||!cut&&!(before&&after&&after.i-before.i<=13))return [(box[0]+box[2])/2,(box[1]+box[3])/2]
 const from=r=>[0,1].map(k=>{
  const low=box[k]<=near,high=box[k+2]>=size[k]-near,was=r.box[k+2]-r.box[k]
  if(low&&!high)return box[k+2]-(r.box[k+2]-r.at[k])
  if(high&&!low)return box[k]+(r.at[k]-r.box[k])
  return (box[k]+box[k+2])/2+(r.at[k]-(r.box[k]+r.box[k+2])/2)*(low?1:(box[k+2]-box[k])/(was||1))
 })
 if(list.length<2)return from(list[0])
 const u=(i-before.i)/(after.i-before.i),a=from(before),b=from(after)
 return [a[0]+(b[0]-a[0])*u,a[1]+(b[1]-a[1])*u]
}
const touches=(b,[W,H])=>{const near=.015*Math.max(W,H);return b[0]<=near||b[1]<=near||b[2]>=W-near||b[3]>=H-near}
// The part of the drawn solid inside the picture, for a frame where nothing of it was seen.
function drawnBox(cam,shape,pose,[W,H]){
 const P=shape.rim(pose.R,pose.t).map(p=>F.project(cam,p)),x=P.map(p=>p[0]),y=P.map(p=>p[1]),within=(v,most)=>Math.max(0,Math.min(most,v))
 return [within(Math.min(...x),W),within(Math.min(...y),H),within(Math.max(...x),W),within(Math.max(...y),H)]
}
// The entry of a solid. Every frame with a mask is measured: with the solid where it covers the cut, else as an
// outline alone (R null), at the distance its apparent size gives. null when almost no frame takes the solid.
// Frames at the border come marked (edge): measured from the part seen, or predicted (guess).
function body(cam,camera,wanted,kind,got,followed,{frameBox,outline,scale}){
 const poses=followed.frames.map((f,i)=>{const p=got.frames[i];return p&&(p.edge||f&&covers(cam,got.shape,p,f))?p:null}),masked=followed.frames.filter(Boolean).length
 const sure=p=>p&&p.edge!=='guess'
 if(kind==='cylinder')jumps(poses.map(p=>sure(p)?[p.R[1],p.R[4],p.R[7]]:null)).forEach((bad,i)=>{if(bad)poses[i]=null})
 const held=poses.map((p,i)=>sure(p)&&followed.frames[i]?i:-1).filter(i=>i>=0)
 if(!held.length||held.length<.25*masked)return null
 // The scale comes from the frames that show the object, when there are enough of them.
 const own=held.filter(i=>!poses[i].edge),measured=(own.length>=12?own:held).map(i=>({i,t:poses[i].t}))
 const still=camera&&standing(measured,camera),unit=still||depth(camera)/median(measured.map(p=>p.t[2]))
 const size=[2*cam.cx,2*cam.cy],whole=held.filter(i=>!poses[i].edge&&!touches(followed.frames[i].box,size))
 const refs=(whole.length?whole:held).map(i=>({i,box:followed.frames[i].box,at:F.project(cam,poses[i].t)}))
 const frames=followed.frames.map((f,i)=>{
  const p=poses[i]
  if(!f&&!p)return null
  const common=f?{box:frameBox(f.box),outline:outline(f),...(f.cut||p?.edge)&&{cut:true}}:{box:frameBox(drawnBox(cam,got.shape,p,size)),outline:[],cut:true}
  if(p)return {t:p.t.map(v=>round(v*unit)),R:got.rotation==='none'&&kind!=='ball'?null:p.R.map(v=>round(v,1e6)),spin:p.spin,...common,...p.edge==='guess'&&{guess:true},error:round(p.error*scale,100)}
  // An outline alone still tells of the same point of the object: its middle, not that of the part seen.
  const before=held.filter(j=>j<i).at(-1),after=held.find(j=>j>i),j=before===undefined?after:after===undefined?before:i-before<=after-i?before:after,ref=followed.frames[j]
  const depthAt=k=>poses[k].t[2]*unit
  // Cut by the border the size on screen says nothing. Between two measured frames close by, the distance moves evenly.
  const Z=before!==undefined&&after!==undefined&&after-before<=13?depthAt(before)+(depthAt(after)-depthAt(before))*(i-before)/(after-before)
   :depthAt(j)*(touches(f.box,size)||touches(ref.box,size)?1:Math.max(.5,Math.min(2,Math.sqrt(ref.area/f.area))))
  return {t:F.times(F.ray(cam,...middle(refs,i,f.box,size)),Z).map(v=>round(v)),R:null,spin:false,...common,error:0}
 })
 return {id:wanted.id,name:wanted.name,shape:kind,size:got.shape.size.map(v=>round(v*unit)),...got.profile&&{profile:got.profile.map(p=>p.map(v=>round(v)))},distance:still?'measured':'estimated',rotation:got.rotation,frames}
}
// Poses of a solid. The outlines of the followed cuts give its shape; with texture on it and gaps in the video,
// a second pass follows the solid itself and trusts only what it can prove. Without texture only the unbroken cuts count.
async function measure(cv,src,sam,cam,kind,name,followed,report){
 const size=src.size,first=solid(cam,kind,name,followed,size,report)
 if(!first)return null
 const seen=first.frames.filter(Boolean).map(p=>p.seen)
 const loops=(p,i)=>p&&{...p,loops:solid.loopsOf(followed.frames[i])}
 const plain={...first,frames:first.frames.map(loops)}
 // Followed to nearly the whole video, the first pass is the more accurate; the second is for what has gaps.
 if(!seen.length||median(seen)<12||seen.length>=.9*first.frames.length)return plain
 const good=first.frames.map((p,i)=>p?i:-1).filter(i=>i>=0),top=median(good.map(i=>first.frames[i].seen))
 const i=good.filter(k=>first.frames[k].seen>=top).reduce((a,b)=>Math.abs(b-followed.start)<Math.abs(a-followed.start)?b:a)
 const found=await recover(cv,src,sam,cam,first.shape,followed,{i,pose:first.frames[i]},report)
 if(!found)return plain
 let shape=first.shape,solved=recover.finish(cam,shape,found,size)
 const better=recover.reshape(cam,shape,found,solved)
 if(better!==shape){shape=better;solved=recover.finish(cam,shape,found,size)}
 const kept=solved.filter(Boolean)
 const rotation=kept.filter(p=>p.seen>=12).length>.6*kept.length?'full':kind==='cylinder'?'axis':'none'
 return {shape,rotation,frames:solved.map((p,k)=>p&&{...p,spin:rotation==='full'&&p.seen>=12,loops:p.masked?found[k].loops:null})}
}
// Anything that is not one of the three solids: where it is and how big it looks, at a presumed distance.
function flat(cam,camera,wanted,followed,size,frameBox,outline){
 const seen=followed.frames.map((f,i)=>f&&{i,f,c:[(f.box[0]+f.box[2])/2,(f.box[1]+f.box[3])/2]}).filter(Boolean)
 if(!seen.length)return null
 const z=depth(camera),wide=median(seen.map(s=>s.f.box[2]-s.f.box[0])),tall=median(seen.map(s=>s.f.box[3]-s.f.box[1]))
 const frames=followed.frames.map(()=>null),pixels=[2*cam.cx,2*cam.cy],refs=seen.filter(s=>!touches(s.f.box,pixels)).map(s=>({i:s.i,box:s.f.box,at:s.c}))
 for(const {i,f,c} of seen){
  const at=touches(f.box,pixels)?middle(refs,i,f.box,pixels):c
  frames[i]={t:F.times(F.ray(cam,...at),z).map(v=>round(v)),R:null,spin:false,box:frameBox(f),outline:outline(f),error:0}
 }
 return {id:wanted.id,name:wanted.name,shape:'other',size:[round(wide*z/cam.f),round(tall*z/cam.f)],distance:'estimated',rotation:'none',frames}
}
// The graphics card may, rarely, hold a finished process: the app reads this line and does not wait for it.
if(require.main===module)main().catch(e=>{console.error(e.message||String(e));process.exitCode=1})
 .then(()=>process.stdout.write(JSON.stringify({finished:process.exitCode||0})+'\n'))
module.exports={standing,depth,gauss,measure,body,covers,jumps,middle,flat}
