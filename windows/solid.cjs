// From the followed outlines of one object to its poses, frame by frame. A frame without enough proof is null.
const F=require('./fit.cjs'),M=require('./mask.cjs')
const median=v=>v.sort((a,b)=>a-b)[v.length>>1]
const loopsOf=f=>f.loops.map(l=>{const p=[];for(let i=0;i<l.length;i+=2)p.push([l[i],l[i+1]]);return p})
// Usual diameter over height of a cylinder, by the name given to it, in either language.
function usual(name=''){
 if(/garrafa|\bbottle\b/i.test(name))return {mean:.3,sigma:.3}
 if(/copo|caneca|taça|\b(cup|mug|glass)\b/i.test(name))return {mean:.75,sigma:.3}
 if(/lata|\bcan\b/i.test(name))return {mean:.54,sigma:.08}
 return {mean:.54,sigma:.25}
}
const inHull=(h,x,y)=>h.every((a,k)=>{const b=h[(k+1)%h.length];return (b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0])>=0})
const inLoops=(loops,x,y)=>{
 let odd=false
 for(const l of loops)for(let i=0,j=l.length-1;i<l.length;j=i++){const a=l[i],b=l[j];if((a[1]>y)!==(b[1]>y)&&x<a[0]+(b[0]-a[0])*(y-a[1])/(b[1]-a[1]))odd=!odd}
 return odd
}
// Cosine of 35 degrees: the axis this close to the line of sight.
const END_ON=.82
// How well the drawn silhouette explains the cut: rim distances, and area left out on either side (fractions of the drawn one).
function judge(cam,shape,pose,frame,[W,H]){
 const P=shape.rim(pose.R,pose.t).map(p=>F.project(cam,p)),h=M.hull(P).map(i=>P[i]),xs=h.map(p=>p[0]),ys=h.map(p=>p[1])
 const box=[Math.max(0,Math.min(...xs)),Math.max(0,Math.min(...ys)),Math.min(W,Math.max(...xs)),Math.min(H,Math.max(...ys))]
 const step=Math.max(1,Math.sqrt((box[2]-box[0])*(box[3]-box[1]))/50)
 let drawn=0,missing=0,extra=0
 const loops=frame.loops,cut=frame.cut
 for(let y=Math.max(0,Math.min(box[1],cut[1]))+step/2;y<Math.max(box[3],cut[3]);y+=step)for(let x=Math.max(0,Math.min(box[0],cut[0]))+step/2;x<Math.max(box[2],cut[2]);x+=step){
  const d=inHull(h,x,y),c=inLoops(loops,x,y)
  drawn+=d;missing+=d&&!c;extra+=c&&!d
 }
 const size=Math.sqrt(Math.max(1,(box[2]-box[0])*(box[3]-box[1]))),tol=Math.max(3,.025*size),dist=[]
 const take=r=>dist.push(Math.abs(r));take.wantsJacobian=false
 // Distance from each rim point to the drawn silhouette.
 let beyond=0
 for(const o of frame.rim){
  let near=1e18
  for(let k=0;k<h.length;k++){const a=h[k],b=h[(k+1)%h.length],ex=b[0]-a[0],ey=b[1]-a[1],u=Math.max(0,Math.min(1,((o[0]-a[0])*ex+(o[1]-a[1])*ey)/(ex*ex+ey*ey||1)));near=Math.min(near,Math.hypot(o[0]-a[0]-u*ex,o[1]-a[1]-u*ey))}
  dist.push(near)
  if(near>=tol&&!inHull(h,...o))beyond++
 }
 const inliers=dist.filter(d=>d<tol).length/(dist.length||1),error=dist.length?median(dist):1e9
 // A cylinder seen nearly from its end: a round blob (a can and the hand around it, say) fits it just as well, and
 // nothing in the outline or the pattern tells them apart. Without proof it is not a measure.
 const endOn=shape.kind==='cylinder'&&Math.abs(F.dot(F.mv(pose.R,[0,1,0]),F.unit(pose.t)))>END_ON
 return {endOn,error,inliers,outside:beyond/(dist.length||1),missing:missing/(drawn||1),extra:extra/(drawn||1),size}
}
// proven: the object's own points hold the pose, so a hand may hide much more of it.
const good=(j,shape,proven)=>!j.endOn&&(proven?j.outside<.12&&j.inliers>.4&&j.missing<.65:j.error<Math.max(2.5,.018*j.size)&&j.inliers>.68&&j.missing<(shape.kind==='cylinder'?.4:.22))&&j.extra<.1&&j.size>12

module.exports=function solid(cam,kind,name,track,size,report=()=>{}){
 const n=track.frames.length,[W]=size
 const frames=track.frames.map(f=>{
  if(!f)return null
  const loops=loopsOf(f),rim=M.rim(loops,size)
  return rim.length<20?null:{loops,rim,points:f.points,cut:f.box,area:f.area}
 })
 const measured=frames.map((f,i)=>f?i:-1).filter(i=>i>=0)
 if(!measured.length)return null
 // Proportions.
 let shape
 if(kind==='ball')shape=F.ball()
 else if(kind==='cylinder'){
  const prior=usual(name),[a]=F.proportions(cam,frames,p=>F.cylinder(p[0]),[prior.mean],[prior],.25)
  shape=F.cylinder(a)
 }else{
  // The box starts from the frame where most of it shows, tried with several proportions.
  const view=i=>{const m=F.moments(frames[i].rim);return M.hull(frames[i].rim).length*m.area}
  const key=measured.reduce((a,b)=>view(b)>view(a)?b:a)
  let top
  for(const w of[.45,.75,1,1.4])for(const d of[.25,.5,1]){
   const s=F.box([w,1,d]),p=F.starts(cam,s,frames[key].rim)[0]
   if(p&&(!top||p.cost<top.cost))top={cost:p.cost,params:[w,d]}
  }
  const wide={mean:1,sigma:1.5},[w,d]=F.proportions(cam,frames,p=>F.box([p[0],1,p[1]]),top.params,[wide,wide],.25)
  shape=F.box([w,1,d])
 }
 // Candidates of each frame.
 const cands=[]
 let last=[],done=0
 for(let i=0;i<n;i++){
  report(++done)
  if(!frames[i]){last=[];continue}
  const from=last.map(p=>F.refine(cam,shape,p,{rim:frames[i].rim},[8,3],6))
  // A box has too many turns to search everywhere: it searches at the start of a run and now and then.
  const fresh=kind!=='box'||!last.length||i%20===0?F.starts(cam,shape,frames[i].rim):[]
  cands[i]=F.distinct(shape,[...from,...fresh],kind==='ball'?1:kind==='box'?3:2)
  if(!cands[i].length){frames[i]=null;last=[]}else last=cands[i]
 }
 // Chain each run of consecutive frames, then adjust all of it together.
 const poses=Array(n).fill(null),run=Array(n).fill(-1),runs=[]
 for(let i=0;i<n;i++){
  if(!frames[i])continue
  let j=i
  while(frames[j+1])j++
  const best=F.chain(cam,shape,frames,cands,i,j)
  for(let k=i;k<=j;k++){poses[k]=best[k];run[k]=runs.length}
  runs.push([i,j]);i=j
 }
 let list=F.tracks(cam,shape,frames,poses),out=poses
 const smooth={move:.004,turn:.025}
 for(const cut of[4,2.5]){
  out=F.bundle(cam,shape,frames,out,list,cut,10,smooth)
  // Points that do not ride on the surface (highlights, fingers, background) leave.
  list=list.filter(t=>{
   t.obs=t.obs.filter(o=>{const P=out[o.i];return F.dot(F.mv(P.R,shape.normal(t.X)),F.add(F.mv(P.R,t.X),P.t))<0&&Math.hypot(...F.project(cam,F.add(F.mv(P.R,t.X),P.t)).map((v,k)=>v-(k?o.v:o.u)))<cut})
   return t.obs.length>=3
  })
 }
 out=F.bundle(cam,shape,frames,out,list,2,6,smooth)
 // Judge every frame on its own evidence.
 const seen=Array(n).fill(0)
 for(const t of list)for(const o of t.obs)seen[o.i]++
 const result=out.map((p,i)=>{
  if(!p)return null
  const j=judge(cam,shape,p,frames[i],size)
  return good(j,shape)?{t:p.t,R:p.R,error:j.error,run:run[i],seen:seen[i]}:null
 })
 // The turn is only comparable within one run: that of the chosen frame, or else the longest.
 const main=run[track.start]>=0?run[track.start]:runs.map((r,k)=>[r[1]-r[0],k]).sort((a,b)=>b[0]-a[0])[0][1]
 const least=12,kept=result.filter(Boolean)
 for(const r of kept)r.spin=r.run===main&&r.seen>=least
 // Enough texture on most frames, or the solid only shows its outline.
 const rotation=kept.filter(r=>r.seen>=least).length>.6*kept.length?'full':kind==='cylinder'?'axis':'none'
 if(rotation!=='full')for(const r of kept)r.spin=false
 return {shape,rotation,frames:result,inliers:seen}
}
Object.assign(module.exports,{judge,good,loopsOf,inLoops,inHull})
module.exports.usual=usual
