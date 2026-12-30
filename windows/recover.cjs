// Second pass for a textured solid. Its shape and one good pose are known by now, so each frame is predicted by the
// model: the surface points carry the pose, the drawn silhouette asks SAM for the cut, and a cut that only shows a
// part of the object can no longer shrink what is looked for. A frame counts only with proof that it is the same
// object: its own points carried over, or, after a loss, its own pattern found again.
const F=require('./fit.cjs'),M=require('./mask.cjs'),{judge,good,loopsOf,inLoops,inHull}=require('./solid.cjs'),{crop,level,seed,flow}=require('./track.cjs')
const GAP=10
const median=v=>v.sort((a,b)=>a-b)[v.length>>1]
const silhouette=(cam,shape,pose)=>{const P=shape.rim(pose.R,pose.t).map(p=>F.project(cam,p));return M.hull(P).map(i=>P[i])}
const boxOf=(h,[W,H])=>{const x=h.map(p=>p[0]),y=h.map(p=>p[1]);return [Math.max(0,Math.min(...x)),Math.max(0,Math.min(...y)),Math.min(W,Math.max(...x)),Math.min(H,Math.max(...y))]}
const around=(b,k=2)=>{const z=k*Math.max(b[2]-b[0],b[3]-b[1]);return [(b[0]+b[2]-z)/2,(b[1]+b[3]-z)/2,z,z]}
const rect=(b,pad,[W,H])=>{const x=Math.max(0,Math.floor(b[0]-pad)),y=Math.max(0,Math.floor(b[1]-pad));return [x,y,Math.max(16,Math.min(W,Math.ceil(b[2]+pad))-x),Math.max(16,Math.min(H,Math.ceil(b[3]+pad))-y)]}
const off=(cam,pose,d)=>{const p=F.add(F.mv(pose.R,d.X),pose.t),q=F.project(cam,p);return Math.hypot(q[0]-d.u,q[1]-d.v)}
// Does a surface point face the camera?
const facing=(shape,pose,X)=>-F.dot(F.mv(pose.R,shape.normal(X)),F.unit(F.add(F.mv(pose.R,X),pose.t)))
// The points must be spread over the object, or they cannot hold its pose.
function spread(dots,box){
 if(dots.length<3)return 0
 const mean=[0,1].map(k=>dots.reduce((s,d)=>s+(k?d.v:d.u),0)/dots.length)
 let a=0,b=0,c=0
 for(const d of dots){const x=d.u-mean[0],y=d.v-mean[1];a+=x*x;b+=x*y;c+=y*y}
 return Math.sqrt(Math.max(0,(a+c-Math.hypot(a-c,2*b))/2)/dots.length)/Math.sqrt(Math.max(1,(box[2]-box[0])*(box[3]-box[1])))
}
// How much of the drawn silhouette and of the mask coincide.
function cover(h,m,got){
 const b=[Math.min(got.box[0],...h.map(p=>p[0])),Math.min(got.box[1],...h.map(p=>p[1])),Math.max(got.box[2],...h.map(p=>p[0])),Math.max(got.box[3],...h.map(p=>p[1]))]
 const step=Math.max(1,Math.sqrt((b[2]-b[0])*(b[3]-b[1]))/40)
 let both=0,any=0
 for(let y=b[1]+step/2;y<b[3];y+=step)for(let x=b[0]+step/2;x<b[2];x+=step){const p=inHull(h,x,y),q=M.at(m,x,y)>0;both+=p&&q;any+=p||q}
 return both/(any||1)
}
// The cut of this frame, if it explains the predicted pose: fits the pose to its rim and judges it.
function read(cam,shape,pose,dots,loops,size){
 const proven=dots.filter(d=>off(cam,pose,d)<2.5).length>=20
 const all=M.rim(loops,size)
 if(all.length<20)return null
 const h=silhouette(cam,shape,pose),b=boxOf(h,size),near=.14*Math.sqrt((b[2]-b[0])*(b[3]-b[1]))+4
 // Rim far from the drawn solid belongs to a hand or to whatever leaked into the cut.
 const rim=all.filter(o=>{let d=1e18;for(let k=0;k<h.length;k++){const p=h[k],q=h[(k+1)%h.length],ex=q[0]-p[0],ey=q[1]-p[1],u=Math.max(0,Math.min(1,((o[0]-p[0])*ex+(o[1]-p[1])*ey)/(ex*ex+ey*ey||1)));d=Math.min(d,Math.hypot(o[0]-p[0]-u*ex,o[1]-p[1]-u*ey))}return d<near})
 if(rim.length<20||rim.length<.5*all.length)return null
 const xs=loops.flat().map(p=>p[0]),ys=loops.flat().map(p=>p[1])
 const cut=[Math.min(...xs),Math.min(...ys),Math.max(...xs),Math.max(...ys)]
 // Points that drifted can hold the pose away from the outline: then the outline alone has a say.
 // It only counts when most of those points still fit what the outline says.
 const agreeing=Q=>dots.filter(d=>off(cam,Q,d)<5).length
 for(const held of dots.length?[dots,[]]:[dots]){
  const Q=F.refine(cam,shape,pose,{rim,dots:held,soft:proven&&held.length>0},held.length?[8,4,2]:[16,6,2],held.length?6:10)
  if((held.length||!dots.length||agreeing(Q)>=.6*agreeing(pose))&&good(judge(cam,shape,Q,{loops,rim,cut},size),shape,proven&&held.length>0))return {pose:Q,rim,loops,cut,soft:proven&&held.length>0}
 }
 return null
}
async function ask(cam,shape,pose,dots,sam,rgb,size){
 const h=silhouette(cam,shape,pose),box=boxOf(h,size)
 if(box[2]-box[0]<8||box[3]-box[1]<8)return null
 const decode=await sam(rgb,size,around(box)),points=dots.filter((d,i)=>i%Math.max(1,dots.length/6|0)===0).slice(0,8).map(d=>[d.u,d.v])
 let top
 for(const prompt of points.length?[{box},{box,points}]:[{box}]){
  const r=await decode(prompt)
  for(const raw of r.masks){
   const m=M.fill(M.clean(raw)),got=M.measure(m,size)
   if(!got||r.present<0)continue
   const iou=cover(h,m,got)
   if(!top||iou>top.iou)top={iou,m}
  }
 }
 return top&&top.iou>.5?M.contour(top.m).map(l=>l):null
}
// ---- The known pattern: ORB descriptors with their place on the surface. ----
function describe(cv,rgb,size,box,keep){
 const r=rect(box,12,size),gray=crop(rgb,size,r),k=Math.min(3,Math.max(1,500/Math.max(r[2],r[3])))
 const small=cv.matFromArray(r[3],r[2],cv.CV_8U,gray),big=new cv.Mat(),kp=new cv.KeyPointVector(),d=new cv.Mat(),none=new cv.Mat(),orb=new cv.ORB(600,1.2,8,15,0,2,0,31,8),out=[]
 cv.resize(small,big,new cv.Size(Math.round(r[2]*k),Math.round(r[3]*k)),0,0,cv.INTER_CUBIC)
 orb.detectAndCompute(big,none,kp,d)
 for(let i=0;i<d.rows;i++){const p=kp.get(i).pt,u=r[0]+(p.x+.5)/k,v=r[1]+(p.y+.5)/k;if(keep(u,v))out.push({u,v,d:d.data.slice(32*i,32*i+32)})}
 for(const v of[small,big,kp,d,none,orb])v.delete()
 return out
}
const BITS=Array.from({length:256},(_,i)=>{let n=0;for(let k=i;k;k>>=1)n+=k&1;return n})
// Pose from the pattern alone: matches that pass the ratio test, then a consensus on the geometry.
function locate(cv,cam,found,map){
 const obj=[],img=[],pairs=[]
 for(const q of found){
  let one=999,two=999,at
  for(const m of map){
   let n=0
   for(let k=0;k<32&&n<two;k++)n+=BITS[q.d[k]^m.d[k]]
   if(n<one){if(!at||F.norm(F.sub(m.X,at.X))>.04)two=one;one=n;at=m}else if(n<two&&F.norm(F.sub(m.X,at.X))>.04)two=n
  }
  if(one<64&&one<.82*two){pairs.push({X:at.X,u:q.u,v:q.v});obj.push(...at.X);img.push(q.u,q.v)}
 }
 if(pairs.length<10)return null
 const O=cv.matFromArray(pairs.length,3,cv.CV_32F,obj),U=cv.matFromArray(pairs.length,2,cv.CV_32F,img),K=cv.matFromArray(3,3,cv.CV_64F,[cam.f,0,cam.cx,0,cam.f,cam.cy,0,0,1])
 const D=new cv.Mat(),r=new cv.Mat(),t=new cv.Mat(),inl=new cv.Mat()
 let pose=null
 try{
  cv.setRNGSeed?.(1)
  if(cv.solvePnPRansac(O,U,K,D,r,t,false,400,3,.995,inl,cv.SOLVEPNP_EPNP)&&inl.rows>=10){
   const w=Array.from(r.data64F),T=Array.from(t.data64F)
   if(T[2]>0)pose={R:F.exp(w),t:T}
  }
 }catch{}
 for(const v of[O,U,K,D,r,t,inl])v.delete()
 return pose&&{pose,pairs}
}
// ---- One pass outwards from the anchor. ----
module.exports=async function recover(cv,src,sam,cam,shape,first,anchor,report=()=>{}){
 const {size}=src,[W,H]=size,n=first.frames.length,out=Array(n).fill(null),map=[],nextId={n:1e6}
 const old=i=>first.frames[i]&&loopsOf(first.frames[i])
 let done=0
 // Keeps the frame and grows the set of points from the cut (or, without one, keeps those carried over).
 function accept(i,rgb,pose,dots,cut){
  const h=silhouette(cam,shape,pose),box=boxOf(h,size)
  const points=dots.filter(d=>off(cam,pose,d)<2.5&&facing(shape,pose,d.X)>.15)
  if(cut){
   // Well inside: a corner on the edge of a finger is not a point of the object.
   const within=(x,y)=>inLoops(cut.loops,x,y)&&inHull(h,x,y),inside=(x,y)=>within(x,y)&&within(x-6,y)&&within(x+6,y)&&within(x,y-6)&&within(x,y+6),r=rect(box,10,size),fresh=points.map(d=>({id:d.id,x:d.u-.5,y:d.v-.5}))
   const before=fresh.length
   seed(crop(rgb,size,r),r,inside,{box,area:(box[2]-box[0])*(box[3]-box[1])},fresh,nextId)
   const o=F.tv(pose.R,F.times(pose.t,-1))
   for(const p of fresh.slice(before)){const X=shape.lift(o,F.tv(pose.R,F.ray(cam,p.x+.5,p.y+.5)));if(X&&facing(shape,pose,X)>.3)points.push({id:p.id,X,u:p.x+.5,v:p.y+.5})}
   if(map.length<6000&&!out.some((f,k)=>f&&f.stored&&Math.abs(k-i)<4)){
    for(const q of describe(cv,rgb,size,box,inside)){const X=shape.lift(o,F.tv(pose.R,F.ray(cam,q.u,q.v)));if(X&&facing(shape,pose,X)>.35)map.push({d:q.d,X})}
    cut.stored=true
   }
  }
  out[i]={pose,soft:cut?.soft,rim:cut?cut.rim:[],loops:cut?cut.loops:null,points:points.map(d=>[d.id,d.u,d.v]),stored:cut?.stored}
  return {pose,points,rgb,box,at:i}
 }
 let ghost=null
 // Follows from a state to the next frame. Returns the new state, or null when there is no proof.
 async function step(i,state,rgb){
  const {pose,before}=state,box=state.box,pad=.5*Math.max(box[2]-box[0],box[3]-box[1])+24,roi=rect(box,pad,size),flat=Math.max(8,Math.round(Math.sqrt((box[2]-box[0])*(box[3]-box[1]))/10))
  // Same motion as in the last step, unless that was a wild one.
  let guess=pose
  if(before){
   const turn=F.mm(pose.R,F.transpose(before.R))
   // Without square() the rounding error of the two last poses more than doubles in every frame.
   guess={R:F.norm(F.log(turn))<.35?F.square(F.mm(turn,pose.R)):pose.R,t:F.sub(F.times(pose.t,2),before.t)}
  }
  const was=F.project(cam,pose.t),is=F.project(cam,guess.t)
  const tracked=flow(cv,level(crop(state.rgb,size,roi),roi,flat),level(crop(rgb,size,roi),roi,flat),roi,state.points.map(d=>({id:d.id,x:d.u-.5,y:d.v-.5,X:d.X})),[is[0]-was[0],is[1]-was[1]])
  let dots=tracked.map(p=>({id:p.id,X:p.was.X,u:p.x+.5,v:p.y+.5}))
  let P=dots.length>=4?F.refine(cam,shape,guess,{rim:[],dots},[20,8,3],6):guess
  if(!(P.t[2]>0))return null
  let fit=old(i)&&read(cam,shape,P,dots.filter(d=>off(cam,P,d)<6),old(i),size)
  if(!fit){
   const loops=await ask(cam,shape,P,dots.filter(d=>off(cam,P,d)<3),sam,rgb,size)
   if(loops)fit=read(cam,shape,P,dots.filter(d=>off(cam,P,d)<6),loops,size)
  }
  if(fit)P=fit.pose
  const held=dots.filter(d=>off(cam,P,d)<2.5),h=boxOf(silhouette(cam,shape,P),size),wide=spread(held,h)
  const streak=fit?0:state.streak+1
  // Its own points must carry over. Without a usable cut they must be many, well spread, and not for long.
  const proof=held.length>=8&&wide>.06&&(fit||held.length>=20&&held.length>.65*dots.length&&streak<=15)
  if(!proof||h[2]-h[0]<8||h[3]-h[1]<8){
   // Not proof, but the points are followed on: a later frame may give it.
   if(held.length>=10&&state.gap<GAP)ghost={pose:{R:P.R,t:P.t},points:held.map(d=>({id:d.id,X:d.X,u:d.u,v:d.v})),rgb,box:h,before:pose,streak:99,gap:state.gap+1,at:i}
   return null
  }
  return {...accept(i,rgb,{R:P.R,t:P.t},dots,fit),before:pose,streak,gap:0}
 }
 // After a loss: the object's own pattern, then a cut that agrees with where the pattern puts it.
 async function find(i,rgb,last){
  if(map.length<20)return null
  const places=[rect(last,1.2*Math.max(last[2]-last[0],last[3]-last[1]),size)]
  if(first.frames[i]){const b=first.frames[i].box;places.push(rect(b,.4*Math.max(b[2]-b[0],b[3]-b[1]),size))}
  if(i%3===0)places.push([0,0,W,H])
  for(const [x,y,w,h] of places){
   const got=locate(cv,cam,describe(cv,rgb,size,[x,y,x+w,y+h],()=>true),map)
   if(!got)continue
   const dots=got.pairs.filter(d=>off(cam,got.pose,d)<3&&facing(shape,got.pose,d.X)>.1),box=boxOf(silhouette(cam,shape,got.pose),size)
   if(dots.length<10||spread(dots,box)<.07)continue
   const loops=await ask(cam,shape,got.pose,dots,sam,rgb,size),fit=loops&&read(cam,shape,got.pose,dots,loops,size)
   if(!fit||dots.filter(d=>off(cam,fit.pose,d)<3).length<10)continue
   return {...accept(i,rgb,{R:fit.pose.R,t:fit.pose.t},dots.map(d=>({...d,id:nextId.n++})),fit),before:null,streak:0,gap:0}
  }
  return null
 }
 const rgb=await src.get(anchor.i),loops=old(anchor.i),fit=read(cam,shape,anchor.pose,[],loops,size)
 if(!fit)return null
 const points=[],o=F.tv(fit.pose.R,F.times(fit.pose.t,-1))
 for(const [id,u,v] of first.frames[anchor.i].points){const X=shape.lift(o,F.tv(fit.pose.R,F.ray(cam,u,v)));if(X&&facing(shape,fit.pose,X)>.25)points.push({id,X,u,v})}
 const start={...accept(anchor.i,rgb,fit.pose,points,fit),before:null,streak:0,gap:0}
 const lost=[]
 for(const dir of[1,-1]){
  let state=start,last=start.box,kept=start
  for(let i=anchor.i+dir;i>=0&&i<n;i+=dir){
   const image=await src.get(i)
   report(++done)
   if(!image)continue
   if(state)ghost=null
   let next=state&&await step(i,state,image)
   // A short gap, a hand or a blur: try again from the last proven frame, and only with a cut as proof.
   if(!next&&!state){const from=ghost||kept&&{...kept,before:null,streak:99,gap:0};ghost=null;if(from&&Math.abs(i-kept.at)<=GAP)next=await step(i,from,image)}
   next=next||await find(i,image,last)
   if(next){last=next.box;kept=next}else lost.push([i,last])
   state=next
  }
 }
 // The pattern collected later may open frames that were passed over; try them once more, and carry on from there.
 for(const [i,last] of lost.sort((a,b)=>a[0]-b[0])){
  if(out[i])continue
  let state=await find(i,await src.get(i),last)
  for(const dir of[1,-1]){
   let s=state
   for(let k=i+dir;s&&k>=0&&k<n&&!out[k];k+=dir)s=await step(k,s,await src.get(k))
  }
 }
 return out
}
// All accepted frames adjusted together, then judged one by one.
module.exports.finish=function finish(cam,shape,found,size){
 const frames=found.map(f=>f&&{rim:f.rim,points:f.points,soft:f.soft})
 let poses=found.map(f=>f&&f.pose)
 let list=F.tracks(cam,shape,frames,poses)
 const smooth={move:.004,turn:.025}
 for(const cut of[4,2.5]){
  poses=F.bundle(cam,shape,frames,poses,list,cut,10,smooth)
  list=list.filter(t=>{
   t.obs=t.obs.filter(o=>{const P=poses[o.i];return facing(shape,P,t.X)>0&&off(cam,P,{X:t.X,u:o.u,v:o.v})<cut})
   return t.obs.length>=3
  })
 }
 poses=F.bundle(cam,shape,frames,poses,list,2,6,smooth)
 const seen=Array(found.length).fill(0)
 for(const t of list)for(const o of t.obs)seen[o.i]++
 return poses.map((p,i)=>{
  if(!p)return null
  const f=found[i]
  if(f.loops){
   const xs=f.loops.flat().map(v=>v[0]),ys=f.loops.flat().map(v=>v[1])
   const j=judge(cam,shape,p,{loops:f.loops,rim:f.rim,cut:[Math.min(...xs),Math.min(...ys),Math.max(...xs),Math.max(...ys)]},size)
   return good(j,shape,f.soft&&seen[i]>=20)?{t:p.t,R:p.R,error:j.error,seen:seen[i],masked:true}:null
  }
  // Points alone: enough of them must have agreed with the whole video.
  return seen[i]>=15?{t:p.t,R:p.R,error:1,seen:seen[i],masked:false}:null
 })
}
// Proportions checked again with the adjusted poses and the surface points, which tell more than outlines alone.
module.exports.reshape=function reshape(cam,shape,found,solved){
 const some=solved.map((p,i)=>p&&p.masked?i:-1).filter(i=>i>=0)
 if(shape.kind==='ball'||some.length<10)return shape
 const sample=some.filter((_,k)=>k%Math.max(1,some.length/24|0)===0)
 const base=shape.size.slice(),make=s=>shape.kind==='cylinder'?F.cylinder(s[0]):F.box(s)
 const data=sample.map(i=>{const p=solved[i],o=F.tv(p.R,F.times(p.t,-1));return {p,rim:found[i].rim,soft:found[i].soft,dots:found[i].points.map(([,u,v])=>{const X=shape.lift(o,F.tv(p.R,F.ray(cam,u,v)));return X&&{X,u,v}}).filter(Boolean)}})
 const cost=size=>{
  const s=make(size)
  return data.reduce((sum,d)=>sum+Math.min(600,F.refine(cam,s,d.p,{rim:d.rim,soft:d.soft,dots:d.dots.map(q=>({...q,X:q.X.map((v,k)=>v*(shape.kind==='cylinder'?(k===1?1:size[0]/base[0]):size[k]/base[k]))}))},[4,2],6).cost),0)
 }
 let size=base.slice(),best=cost(size)
 for(const step of[.08,.04,.02,.01])for(const k of shape.kind==='cylinder'?[0]:[0,2])for(let moves=0;moves<4;moves++){
  let found=false
  for(const f of[1+step,1/(1+step)]){const s=size.slice();s[k]*=f;const c=cost(s);if(c<best*.999){best=c;size=s;found=true;break}}
  if(!found)break
 }
 return make(size)
}
