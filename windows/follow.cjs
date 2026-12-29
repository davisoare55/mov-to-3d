// node follow.cjs <video> <camera.json|-> <request.json> <result.json>   Follows objects through the whole video.
const fs=require('node:fs'),path=require('node:path')
const F=require('./fit.cjs'),M=require('./mask.cjs'),open=require('./frames.cjs'),ai=require('./ai.cjs'),track=require('./track.cjs'),solid=require('./solid.cjs'),recover=require('./recover.cjs'),lathe=require('./lathe.cjs')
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
 if(!out)throw Error('Uso: follow.cjs <video> <camera.json|-> <pedido.json> <saida.json>')
 if(fs.existsSync(out))throw Error('Output exists: '+out)
 const input=path.resolve(video),request=JSON.parse(fs.readFileSync(requestFile,'utf8').replace(/^﻿/,''))
 const camera=cameraFile==='-'?null:JSON.parse(fs.readFileSync(cameraFile,'utf8').replace(/^﻿/,''))
 if(!request.objects?.length)throw Error('Nenhum objeto no pedido.')
 const src=open(input),{size}=src,[W,H]=size
 const total=camera?camera.frames.length:open.count(input)
 // Lens in video pixels: the camera's, scaled, or the same assumption the camera tracking makes.
 const f=camera?camera.f*W/camera.width:.9*Math.max(W,H),cam={f,cx:W/2,cy:H/2}
 const grid=camera?[camera.width,camera.height]:require('./decoder.cjs').grid(W,H)
 const cv=await new Promise(ok=>require('./cv.js').then(c=>{delete c.then;ok(c)}))
 const sam=ai.sam(),engine=ai.video(),card=ai.card(),objects=[],of=request.objects.length
 // Without the graphics card each frame takes seconds: on long work the model sees one frame in a few.
 const look=card?1:Math.max(1,Math.min(4,Math.ceil(total*of/150)))
 const say=(object,step,frame)=>process.stdout.write(JSON.stringify({object,of,step,frame,total,...!card&&{slow:true}})+'\n')
 try{
  // All objects are followed together (object 0), so each frame is read by the model only once.
  const all=await track(cv,src,engine,request.objects,total,(k,i)=>say(0,'follow',i),look)
  for(const [k,wanted] of request.objects.entries()){
   const followed=all[k]
   if(!followed){console.error('Não consegui recortar: '+wanted.name);continue}
   const kind=['cylinder','ball','box'].includes(wanted.shape)?wanted.shape:'other'
   const sized=v=>round(Math.max(0,Math.min(1,v)),1e4)
   const frameBox=box=>box.map((v,i)=>sized(v/size[i%2]))
   const polygon=l=>l?M.simplify(l,Math.max(W,H)/900).map(p=>[sized(p[0]/W),sized(p[1]/H)]):[]
   const outline=f=>polygon(solid.loopsOf(f)[0])
   let entry=null
   if(kind!=='other'){
    const step=i=>say(k+1,'shape',i)
    let got=null
    if(kind==='cylinder'){
     // A profile that is not straight (bottle, glass) has its own solid.
     const found=lathe.profile(followed.frames.map(f=>f&&{loops:solid.loopsOf(f),cut:f.cut}))
     if(found.shape){
      const poses=lathe.poses(cam,followed.frames.map(f=>f&&{loops:solid.loopsOf(f)}),found,size,i=>step(Math.round(i*total/found.views.length)-1))
      // It is only kept when it explains the cuts well; a hand can carve a profile that the object does not have.
      const fits=poses.filter(Boolean).map(p=>p.iou)
      if(fits.length&&median(fits)>=.85)got={shape:found.shape,profile:found.shape.profile,rotation:'axis',frames:poses.map(p=>p&&{...p,spin:false})}
     }
    }
    got||=await measure(cv,src,sam,cam,kind,wanted.name,followed,step)
    if(got)entry=body(cam,camera,wanted,kind,got,followed,{frameBox,outline,scale:grid[0]/W})
   }
   entry||=flat(cam,camera,wanted,followed,size,f=>frameBox(f.box),outline)
   if(entry)objects.push(entry);else console.error('Sem medida confiável: '+wanted.name)
  }
 }finally{await src.close()}
 if(!objects.length){console.error('Nenhum objeto pôde ser seguido.');process.exitCode=7;return}
 const cameraF=camera?camera.f:.9*Math.max(...grid)
 fs.writeFileSync(out,JSON.stringify({version:1,width:grid[0],height:grid[1],f:cameraF,focal:camera?camera.focal:'presumida',camera:camera?'tracked':'still',objects}),{flag:'wx'})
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
// The entry of a solid. Every frame with a mask is measured: with the solid where it covers the cut, else as an
// outline alone (R null), at the distance its apparent size gives. null when almost no frame takes the solid.
function body(cam,camera,wanted,kind,got,followed,{frameBox,outline,scale}){
 const poses=followed.frames.map((f,i)=>f&&got.frames[i]&&covers(cam,got.shape,got.frames[i],f)?got.frames[i]:null),masked=followed.frames.filter(Boolean).length
 if(kind==='cylinder')jumps(poses.map(p=>p&&[p.R[1],p.R[4],p.R[7]])).forEach((bad,i)=>{if(bad)poses[i]=null})
 const held=poses.map((p,i)=>p?i:-1).filter(i=>i>=0)
 if(!held.length||held.length<.25*masked)return null
 const measured=held.map(i=>({i,t:poses[i].t}))
 const still=camera&&standing(measured,camera),unit=still||depth(camera)/median(measured.map(p=>p.t[2]))
 const frames=followed.frames.map((f,i)=>{
  if(!f)return null
  const p=poses[i],common={box:frameBox(f.box),outline:outline(f),...f.cut&&{cut:true}}
  if(p)return {t:p.t.map(v=>round(v*unit)),R:got.rotation==='none'&&kind!=='ball'?null:p.R.map(v=>round(v,1e6)),spin:p.spin,...common,error:round(p.error*scale,100)}
  const j=held.reduce((a,b)=>Math.abs(b-i)<Math.abs(a-i)?b:a),ref=followed.frames[j]
  // Cut by the border the size on screen says nothing.
  const Z=poses[j].t[2]*unit*(f.cut||ref.cut?1:Math.max(.5,Math.min(2,Math.sqrt(ref.area/f.area))))
  return {t:F.times(F.ray(cam,(f.box[0]+f.box[2])/2,(f.box[1]+f.box[3])/2),Z).map(v=>round(v)),R:null,spin:false,...common,error:0}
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
 const frames=followed.frames.map(()=>null)
 for(const {i,f,c} of seen)frames[i]={t:F.times(F.ray(cam,...c),z).map(v=>round(v)),R:null,spin:false,box:frameBox(f),outline:outline(f),error:0}
 return {id:wanted.id,name:wanted.name,shape:'other',size:[round(wide*z/cam.f),round(tall*z/cam.f)],distance:'estimated',rotation:'none',frames}
}
// The graphics card may, rarely, hold a finished process: the app reads this line and does not wait for it.
if(require.main===module)main().catch(e=>{console.error(e.message||String(e));process.exitCode=1})
 .then(()=>process.stdout.write(JSON.stringify({finished:process.exitCode||0})+'\n'))
module.exports={standing,depth,gauss,measure,body,covers,jumps}
