// Without a given f, the focal length is searched in the shot itself.
// report(stage, frame, live tracks) only informs the app. It never changes the result.
// mask(i), when given, marks with 1 the pixels of frame i that are not scenery. It is ready once read(i) returned.
// A shot measured in less than WHOLE of its frames gets a second look. It needs every frame in memory: no more than
// MEMORY bytes of them are kept, a longer shot keeps its first result.
const WHOLE=.98,MEMORY=6e8
async function sequence(cv,solve,N,read,obs,[W,H]=[480,270],f,report=()=>{},mask){
 const node=typeof module!=='undefined'
 const cx=W/2,cy=H/2, owned=new Set()
 function mat(...args){let m=args.length?cv.matFromArray(...args):new cv.Mat();owned.add(m);return m}
 function drop(...ms){for(const m of ms){m.delete();owned.delete(m)}}
 let live=[],prev,shaky=false
 const grays=[],masks=[]
 let bytes=0
 const all=[],shifts=[[0,0]],full=Math.floor((W-20)/18)*Math.floor((H-20)/18)
 const fast=v=>v&&Math.hypot(...v)>Math.max(W,H)/80
 // One strong corner per free cell: dense at the start, sparser for the later additions.
 // Scenery behind a person is often out of focus. With hardly a sharp corner left, look again, outside the
 // mask only, at twice the scale and with a lower bar. The forward and backward check still applies.
 function plant(data,i,g,off){
  corners(data,i,g,off,400,1)
  if(off&&live.length<100)corners(data,i,12,off,150,2)
 }
 function corners(data,i,g,off,least,r){
  const busy=new Set(live.map(t=>{const [x,y]=t.p.at(-1);return Math.round(y/g)*W+Math.round(x/g)}))
  for(let y=g;y<H-10;y+=g)for(let x=g;x<W-10;x+=g){
   if(busy.has(y/g*W+x/g))continue
   let best=0,p
   for(let v=y-4;v<=y+4;v+=2)for(let u=x-4;u<=x+4;u+=2){
    let a=0,b=0,c=0
    for(let j=-2;j<=2;j++)for(let k=-2;k<=2;k++){
     const l=(v+j*r)*W+u+k*r,dx=data[l+r]-data[l-r],dy=data[l+r*W]-data[l-r*W]
     a+=dx*dx;b+=dx*dy;c+=dy*dy
    }
    const score=(a*c-b*b)/(a+c+1)
    if(score>best){best=score;p=[u,v]}
   }
   if(best>least&&!off?.[p[1]*W+p[0]]){const t={s:i,p:[p]};live.push(t);all.push(t)}
  }
 }
 // Averages of 8 x 8 and 4 x 4 pixels, for the estimate of the global image motion.
 function reduce(data){
  return [8,4].map(k=>{
   const w=Math.floor(W/k),h=Math.floor(H/k),p=new Float32Array(w*h)
   for(let y=0;y<h*k;y++)for(let x=0;x<w*k;x++)p[(y/k|0)*w+(x/k|0)]+=data[y*W+x]/(k*k)
   return {w,h,p}
  })
 }
 // Translation that best aligns two frames: a full search on the small pair, then a refinement.
 function shift(a,b){
  const score=({w,h,p},{p:q},dx,dy)=>{
   let n=0,s=0,ss=0
   for(let y=Math.max(0,-dy);y<Math.min(h,h-dy);y++)for(let x=Math.max(0,-dx);x<Math.min(w,w-dx);x++){const d=q[(y+dy)*w+x+dx]-p[y*w+x];n++;s+=d;ss+=d*d}
   return ss/n-(s/n)**2
  }
  let best=[0,0]
  for(const level of [0,1]){
   const rx=level?2:a[0].w>>2,ry=level?2:a[0].h>>2,[x0,y0]=best.map(v=>v*(level+1))
   let low=Infinity
   for(let y=y0-ry;y<=y0+ry;y++)for(let x=x0-rx;x<=x0+rx;x++){const e=score(a[level],b[level],x,y);if(e<low){low=e;best=[x,y]}}
  }
  const [x,y]=best,mid=score(a[1],b[1],x,y)
  const part=(l,r)=>l+r>2*mid?Math.max(-.5,Math.min(.5,(l-r)/(2*(l+r-2*mid)))):0
  return [4*(x+part(score(a[1],b[1],x-1,y),score(a[1],b[1],x+1,y))),4*(y+part(score(a[1],b[1],x,y-1),score(a[1],b[1],x,y+1)))]
 }
 // Box blur along a motion vector, for a shutter open half of the frame time.
 function smear(img,[x,y]){
  x/=2;y/=2
  const len=Math.hypot(x,y),n=Math.max(4,Math.ceil(4*len)),size=2*Math.ceil(len/2)+3,half=(size-1)/2,k=new Array(size*size).fill(0)
  for(let i=0;i<=n;i++){
   const u=half+(i/n-.5)*x,v=half+(i/n-.5)*y,p=Math.floor(u),q=Math.floor(v),a=u-p,b=v-q
   for(const [c,r,w] of [[p,q,(1-a)*(1-b)],[p+1,q,a*(1-b)],[p,q+1,(1-a)*b],[p+1,q+1,a*b]])k[r*size+c]+=w/(n+1)
  }
  const kernel=mat(size,size,cv.CV_32F,k),out=mat()
  cv.filter2D(img,out,-1,kernel)
  drop(kernel)
  return out
 }
 // New position of every live point, or null. Forward and backward flow must agree.
 function flow(a,b,guess,list=live,end=t=>t.p.at(-1)){
  const from=list.flatMap(end)
  const src=mat(list.length,1,cv.CV_32FC2,from),dst=guess?mat(list.length,1,cv.CV_32FC2,from.map((v,k)=>v+guess[k&1])):mat()
  const back=guess?mat(list.length,1,cv.CV_32FC2,from):mat(),ok=mat(),rev=mat(),err=mat()
  const more=guess?[new cv.Size(21,21),3,new cv.TermCriteria(3,30,.01),cv.OPTFLOW_USE_INITIAL_FLOW]:[]
  cv.calcOpticalFlowPyrLK(a,b,src,dst,ok,err,...more)
  cv.calcOpticalFlowPyrLK(b,a,dst,back,rev,err,...more)
  const found=list.map((t,j)=>{
   const x=dst.data32F[2*j],y=dst.data32F[2*j+1],p=end(t)
   return ok.data[j]&&rev.data[j]&&x>=6&&y>=6&&x<W-6&&y<H-6&&Math.hypot(back.data32F[2*j]-p[0],back.data32F[2*j+1]-p[1])<=.65?[x,y]:null
  })
  drop(src,dst,back,ok,rev,err)
  return found
 }
 // Points are only planted and then followed forwards. Followed backwards too, from the frame where each was born,
 // they also tie the frames before it. Returns new tracks: the others stay as they were.
 function rewind(){
  const tracks=all.map(t=>({s:t.s,p:t.p.slice()})),born=Array.from({length:N},()=>[])
  for(const t of tracks)born[t.s].push(t)
  let back=[],next=mat(H,W,cv.CV_8UC1,grays[N-1])
  for(let i=N-2;i>=0;i--){
   const img=mat(H,W,cv.CV_8UC1,grays[i]),off=masks[i]
   back=back.concat(born[i+1])
   if(back.length){
    const found=flow(next,img,undefined,back,t=>t.p[0])
    back=back.filter((t,j)=>{
     if(!found[j]||off?.[Math.round(found[j][1])*W+Math.round(found[j][0])])return false
     t.p.unshift(found[j]);t.s=i
     return true
    })
   }
   drop(next)
   next=img
  }
  drop(next)
  return tracks
 }
 try{
 // One frame ahead: the blur of a frame depends on the motion into it and out of it.
 let ahead=N?await read(0):undefined,coarse
 for(let i=0;i<N;i++){
  const data=ahead
  if(data===undefined && N===Infinity){N=i;break}
  if(data.length!==W*H)throw Error('frame size')
  if((bytes+=2*W*H)<MEMORY){grays[i]=data;masks[i]=mask?.(i)}
  ahead=i+1<N?await read(i+1):undefined
  coarse??=reduce(data)
  if(ahead?.length===W*H){const next=reduce(ahead);shifts.push(shift(coarse,next));coarse=next}
  const img=mat(H,W,cv.CV_8UC1,data)
  let quick=false
  if(i&&live.length){
   let found=flow(prev,img)
   const kept=found.filter(Boolean).length
   // The surviving points measure the motion better than the small images, when there are enough of them.
   if(kept>=30){
    const move=[0,1].map(k=>found.flatMap((p,j)=>p?[p[k]-live[j].p.at(-1)[k]]:[]).sort((a,b)=>a-b)[kept>>1])
    if(fast(move)||!fast(shifts[i]))shifts[i]=move
   }
   // Many points lost at once: the shot may come out in parts.
   shaky||=kept<.6*live.length
   // Fast motion that loses points: start from the predicted position and give both images the same motion blur.
   quick=fast(shifts[i])&&kept<.7*live.length
   if(quick){
    const speed=n=>[0,1].map(k=>(shifts[n][k]+(shifts[n+1]??shifts[n])[k])/2)
    const a=smear(prev,speed(i)),b=smear(img,speed(i-1))
    const other=flow(a,b,shifts[i])
    drop(a,b)
    if(other.filter(Boolean).length>kept)found=other
   }
   const off=mask?.(i)
   live=live.filter((t,j)=>found[j]&&!off?.[Math.round(found[j][1])*W+Math.round(found[j][0])]&&t.p.push(found[j]))
  }
  if(i)drop(prev)
  if(i%4===0)plant(data,i,i?18:12,mask?.(i))
  else if(quick&&live.length<.5*full)plant(data,i,12,mask?.(i))
  prev=img
  report('follow',i,live)
 }
 if(!all.length)throw fail('texture')
 // Behind a person, a camera on a stand leaves the scenery where it was: nothing to solve, and nothing to invent.
 if(mask&&stays())throw fail('still')
 const none=()=>obs.map(()=>null)
 report('lens')
 // A camera that only turns has no parallax: rule that out first.
 const spun=flat()&&turning()
 if(spun)return spun
 // The reconstruction with all cameras refined together. It also finds the focal length, when not given.
 // A second look, only used when the first result is partial: the points followed backwards as well, and the
 // parts joined. A shot that lost many points starts it at once, side by side with the first.
 const second=(value,sure)=>require('./lens.js').again(N,rewind(),cx,cy,value,sure),retry=node&&bytes<MEMORY
 let spare=retry&&shaky?second(f??.9*Math.max(W,H),!!f):null
 let found
 try{
  found=f?(node?require('./long.js').long:long)(cv,solve,N,all,f,cx,cy):await(node?require('./lens.js'):lens)(cv,solve,N,all,cx,cy,undefined,()=>report('build'))
  const measured=d=>d?d.frames.filter(Boolean).length:0
  if(retry&&measured(found)<WHOLE*N){
   report('build')
   if(found&&spare&&found.f!==spare.f&&found.measured){spare.stop();spare=null}
   spare??=second(found?.f??f??.9*Math.max(W,H),!!(f||found?.measured))
   // The frames of the first result stay as they were: the second only adds to them.
   const results=(await spare.done).map(d=>found?require('./long.js').extend(all,found,d):d&&{...d,measured:false})
   const more=require('./lens.js').choose(results,N)
   if(measured(more)>measured(found))found=more
  }
 }finally{spare?.stop()}
 const steps=found&&{f:found.f,frames:found.frames,cloud:found.cloud,seen:found.seen,error:found.error}
 f??=found?.f??.9*Math.max(W,H)
 const tag={focal:found?.measured?'medida':'presumida'}
 // Points visible in the whole shot give a direct solution. It carries the object, and is the fallback.
 let direct,problem
 const persistent=live.filter(t=>t.s===0).map(t=>t.p)
 try{direct=whole(persistent)}catch(e){problem=e}
 const count=d=>d.frames.filter(Boolean).length
 if(steps&&(!direct||count(steps)>=count(direct))){
  const out={observed:obs,raw:none(),object:none(),width:W,height:H,scale:'relative',persistent:direct?.persistent??0,...steps,...tag}
  return direct&&steps.frames[0]?carried(out,direct,persistent):out
 }
 if(direct)return {...direct,...tag}
 throw fail(all.some(t=>t.p.length>=12)&&still()?'still':'lost',problem)
 }finally{for(const m of owned)m.delete()}
 function fail(reason,cause){return Object.assign(Error(reason,{cause}),{reason})}
 // Hardly any followed point ever leaves where it started, at any frame.
 function stays(){
  const far=all.filter(t=>t.p.length>=12).map(t=>t.p.reduce((m,[x,y])=>Math.max(m,Math.hypot(x-t.p[0][0],y-t.p[0][1])),0)).sort((a,b)=>a-b)
  return far.length>0&&far[far.length>>1]<1.5
 }
 // Little image motion overall: there is no parallax to measure.
 function still(){
  const far=all.filter(t=>t.p.length>=12).map(t=>Math.hypot(t.p.at(-1)[0]-t.p[0][0],t.p.at(-1)[1]-t.p[0][1])).sort((a,b)=>a-b)
  return far[far.length>>1]<6
 }
 // Without moving, one homography links any two frames, whatever the focal length. Clear failure means parallax.
 function flat(){
  const shares=[]
  for(let a=0;a+24<N;a+=24){
   const b=a+24,both=all.filter(t=>t.s<=a&&t.s+t.p.length>b)
   if(both.length<20)continue
   const src=mat(both.length,1,cv.CV_32FC2,both.flatMap(t=>t.p[a-t.s])),dst=mat(both.length,1,cv.CV_32FC2,both.flatMap(t=>t.p[b-t.s])),mask=mat()
   cv.findHomography(src,dst,cv.RANSAC,1.5,mask).delete()
   shares.push(both.filter((_,j)=>mask.data[j]).length/both.length)
   drop(src,dst,mask)
  }
  shares.sort((a,b)=>a-b)
  return !shares.length||shares[shares.length>>1]>.6
 }
 // Accepted only when a pure rotation explains nearly the whole shot, and the image really moves.
 function turning(){
  const node=typeof module!=='undefined',model=node?require('./rotation.js'):rotation
  const lens=f?{f,measured:false}:(node?require('./long.js').focal:focal)(cx,cy,r=>({cost:model(N,all,r*2*Math.max(cx,cy),cx,cy).cost,cover:1}))
  const d=model(N,all,lens.f,cx,cy)
  if(!(d.cover>=.9&&d.fixed>=.7&&d.cloud.length>=12))return null
  const angle=Math.max(...d.frames.map(p=>p?Math.acos(Math.max(-1,Math.min(1,(p.R[0]+p.R[4]+p.R[8]-1)/2))):0))
  if(angle*lens.f<Math.max(W,H)/80)return null
  return {observed:obs,raw:obs.map(()=>null),object:obs.map(()=>null),f:lens.f,width:W,height:H,scale:'relative',persistent:0,motion:'rotation',focal:lens.measured?'medida':'presumida',cloud:d.cloud,seen:d.seen,error:d.error,frames:d.frames}
 }
 // The object is measured again with the refined cameras. Its limits expect the scale of the direct
 // solution, so the refined scene takes that scale: same median depth seen from the first camera.
 function carried(out,direct,tracks){
  const depth=(cloud,{C,R})=>{const z=cloud.map(X=>R[6]*(X[0]-C[0])+R[7]*(X[1]-C[1])+R[8]*(X[2]-C[2])).filter(z=>z>0).sort((a,b)=>a-b);return z[z.length>>1]}
  const k=depth(direct.cloud,{C:[0,0,0],R:[1,0,0,0,1,0,0,0,1]})/depth(out.cloud,out.frames[0])
  if(!(k>0&&k<Infinity))return out
  out.cloud=out.cloud.map(X=>X.map(v=>v*k))
  out.frames=out.frames.map(p=>p&&{...p,C:p.C.map(v=>v*k)})
  return Object.assign(out,object(tracks,out.cloud.filter(X=>X[2]>0),out.frames,out.f))
 }
 function object(tracks,cloud,frames,f){
  const model=node?require('./object.js').rigidObject:rigidObject
  const raw=model(obs,tracks,cloud,frames,f,false,cx,cy)
  const corrected=model(obs,tracks,cloud,frames,f,true,cx,cy)
  return {raw,object:raw.map((p,i)=>p&&!p.axis&&corrected[i]?.axis?corrected[i]:p)}
 }
 function whole(tracks){
 const pairs=tracks.map(t=>[...t[0],...t.at(-1)])
 if(pairs.length<12)throw Error('not enough persistent features')
 let seed=22,keep=[],pose
 // Keep sampling while fewer than 60% of the tracks agree. Twelve picks are rarely all good.
 for(let i=0;i<150||i<3000&&keep.length<.6*pairs.length;i++){
  const pick=new Set()
  while(pick.size<12)pick.add(Math.floor(((seed=(1664525*seed+1013904223)>>>0)/4294967296)*pairs.length))
  let fit
  try{fit=solve([...pick].map(j=>pairs[j]),f,cx,cy)}catch{continue}
  const [a,b,c]=fit.t
  const inliers=pairs.map(([x,y,u,v],j)=>{
   const [p,q,r]=fit.R.map(row=>row[0]*(x-cx)/f+row[1]*(y-cy)/f+row[2])
   const l=b*r-c*q,m=c*p-a*r,n=a*q-b*p
   return Math.abs(l*(u-cx)+m*(v-cy)+n*f)<1.2*Math.hypot(l,m)?j:-1
  }).filter(j=>j>=0)
  if(inliers.length>keep.length){keep=inliers;pose=fit}
 }
 if(!pose)throw Error("no consensus")
 const fit=solve(keep.map(j=>pairs[j]),f,cx,cy,pose)
 const ids=keep.filter((_,j)=>fit.points[j]),cloud=fit.points.filter(Boolean).map(p=>p.X)
 const world=mat(ids.length,1,cv.CV_32FC3,cloud.flat()),K=mat(3,3,cv.CV_64F,[f,0,cx,0,f,cy,0,0,1])
 const dist=mat(),r=mat(),t=mat(),R=mat(),inside=mat(),frames=[]
 let sum=0,agree=0
 for(let i=0;i<N;i++){
  const xy=mat(ids.length,1,cv.CV_32FC2,ids.flatMap(j=>tracks[j][i]))
  if(!cv.solvePnPRansac(world,xy,K,dist,r,t,false,150,2,.999,inside)||inside.rows<8)frames.push(null)
  else{
   cv.Rodrigues(r,R)
   const A=Array.from(R.data64F),B=Array.from(t.data64F)
   const C=[0,1,2].map(k=>-B.reduce((s,x,j)=>s+x*A[j*3+k],0))
   frames.push({C,R:A,inliers:inside.rows})
   for(const k of inside.data32S.slice(0,inside.rows)){
    const X=cloud[k],q=[0,1,2].map(j=>A[3*j]*X[0]+A[3*j+1]*X[1]+A[3*j+2]*X[2]+B[j]),[u,v]=tracks[ids[k]][i]
    sum+=Math.hypot(f*q[0]/q[2]+cx-u,f*q[1]/q[2]+cy-v);agree++
   }
  }
  drop(xy)
 }
 const {raw,object:body}=object(tracks,cloud,frames,f)
 return {observed:obs,raw,object:body,f,width:W,height:H,scale:'relative',persistent:pairs.length,error:agree?sum/agree:undefined,cloud,frames}
 }
}
if(typeof module!=='undefined')module.exports=sequence
