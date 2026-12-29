async function sequence(cv,solve,N,read,obs,f=432,options={}){
 const [W,H]=options.size||[480,270],cx=W/2,cy=H/2, owned=new Set()
 function mat(...args){let m=args.length?cv.matFromArray(...args):new cv.Mat();owned.add(m);return m}
 function drop(...ms){for(const m of ms){m.delete();owned.delete(m)}}
 let live=[],prev
 const all=[]
 // One strong corner per free cell: dense at the start, sparser for the later additions.
 function plant(data,i,g){
  const busy=new Set(live.map(t=>{const [x,y]=t.p.at(-1);return Math.round(y/g)*W+Math.round(x/g)}))
  for(let y=12;y<H-10;y+=g)for(let x=12;x<W-10;x+=g){
   if(busy.has(Math.round(y/g)*W+Math.round(x/g)))continue
   let best=0,p
   for(let v=y-4;v<=y+4;v+=2)for(let u=x-4;u<=x+4;u+=2){
    let a=0,b=0,c=0
    for(let j=-2;j<=2;j++)for(let k=-2;k<=2;k++){
     const l=(v+j)*W+u+k,dx=data[l+1]-data[l-1],dy=data[l+W]-data[l-W]
     a+=dx*dx;b+=dx*dy;c+=dy*dy
    }
    const score=(a*c-b*b)/(a+c+1)
    if(score>best){best=score;p=[u,v]}
   }
   if(best>400&&(!options.usable||options.usable(i,...p))){const t={s:i,p:[p]};live.push(t);all.push(t)}
  }
 }
 try{
 for(let i=0;i<N;i++){
  const data=await read(i)
  if(data===undefined && N===Infinity){N=i;break}
  if(data.length!==W*H)throw Error('frame size')
  const img=mat(H,W,cv.CV_8UC1,data)
  if(i&&live.length){
   const src=mat(live.length,1,cv.CV_32FC2,live.flatMap(t=>t.p.at(-1))),dst=mat(),back=mat(),ok=mat(),rev=mat(),err=mat()
   cv.calcOpticalFlowPyrLK(prev,img,src,dst,ok,err)
   cv.calcOpticalFlowPyrLK(img,prev,dst,back,rev,err)
   live=live.filter((t,j)=>{
    const x=dst.data32F[2*j],y=dst.data32F[2*j+1],p=t.p.at(-1)
    if(!ok.data[j]||!rev.data[j]||x<6||y<6||x>=W-6||y>=H-6||Math.hypot(back.data32F[2*j]-p[0],back.data32F[2*j+1]-p[1])>.65)return false
    if(options.usable&&!options.usable(i,x,y))return false
    t.p.push([x,y]);return true
   })
   drop(src,dst,back,ok,rev,err)
  }
  if(i)drop(prev)
  // A cut or a loss starts over at once instead of waiting for the next regular top-up.
  const lost=live.length<12
  if(i%4===0||lost)plant(data,i,lost?(options.compact?16:12):18)
  prev=img
 }
 if(!all.length)throw fail('texture','not enough persistent features')
 let problem
 const parts=solveRange(0,N).sort((a,b)=>a.start-b.start)
 if(!parts.length)throw fail(still()?'still':'lost',still()?'insufficient displacement':problem?.message||'insufficient tracks')
 const frames=Array(N).fill(null)
 for(const part of parts)part.frames.forEach((p,i)=>{frames[part.start+i]=p})
 const result={f,scale:'relative',persistent:parts[0].persistent,cloud:parts[0].cloud,frames}
 if(parts[0].seen)result.seen=parts[0].seen
 if(parts.length===1){
  if(parts[0].anchorFrame!==undefined)result.anchorFrame=parts[0].anchorFrame
 }else{
  // Each part has its own origin and scale. Never interpolate across them.
  delete result.seen;delete result.persistent
  result.scale='per-segment';result.cloud=[]
  result.segments=parts.map(({frames,...part})=>part)
 }
 if(!obs)return result
 const none=()=>obs.map(()=>null)
 if(!parts[0].tracks)return {observed:obs,raw:none(),object:none(),...result}
 const model=typeof module==='undefined'?rigidObject:require('./object.js').rigidObject
 const raw=model(obs,parts[0].tracks,result.cloud,frames,f)
 const corrected=model(obs,parts[0].tracks,result.cloud,frames,f,true)
 const object=raw.map((p,i)=>p&&!p.axis&&corrected[i]?.axis?corrected[i]:p)
 return {observed:obs,raw,object,...result}

 function solveRange(a,b){
  if(b-a<2)return []
  const count=d=>d?d.frames.filter(Boolean).length:0
  // Points visible in the whole range give the direct solution. Otherwise build the scene step by step.
  const spanning=(a,b)=>all.filter(t=>t.s<=a&&t.s+t.p.length>=b).map(t=>t.p.slice(a-t.s,b-t.s))
  const direct=(a,b)=>{try{const d=whole(spanning(a,b),b-a);if(count(d))return {...d,start:a,end:b,anchorFrame:a+d.anchorFrame}}catch(e){problem=e}}
  const one=direct(a,b)
  if(one&&count(one)>=.95*(b-a)&&one.cloud.length>=40&&one.cloud.length>=.2*one.persistent)return keep([one])
  const clip=all.filter(t=>t.s<b&&t.s+t.p.length>a).map(t=>{
   const s=Math.max(a,t.s),e=Math.min(b,t.s+t.p.length)
   return {s:s-a,p:t.p.slice(s-t.s,e-t.s)}
  })
  const steps=b-a<5?null:(typeof module==='undefined'?long:require('./long.js').long)(cv,solve,b-a,clip,f,cx,cy)
  if(steps&&count(steps)>=count(one)){
   const first=steps.frames.findIndex(Boolean),last=steps.frames.findLastIndex(Boolean)+1
   const part={start:a+first,end:a+last,frames:steps.frames.slice(first,last),cloud:steps.cloud,seen:steps.seen.map(s=>s.map(i=>i+a)),persistent:one?.persistent??0}
   if(obs)return [part]
   // Shots on the other side of a cut are measured too. Shorter leftovers stay empty.
   return [...(first>=12?solveRange(a,a+first):[]),part,...(b-a-last>=12?solveRange(a+last,b):[])]
  }
  if(one)return keep([one])
  if(obs)return []
  const pieces=[]
  for(let s=a;s<b;){
   let e=s+1
   while(e<b&&all.filter(t=>t.s<=s&&t.s+t.p.length>e).length>=12)e++
   const piece=(s>a||e<b)&&direct(s,e)
   if(piece)pieces.push(piece)
   s=e
  }
  return keep(pieces)
 }
 function keep(parts){if(!obs)for(const p of parts)delete p.tracks;return parts}
 }finally{for(const m of owned)m.delete()}
 function fail(reason,message){return Object.assign(Error(message),{reason})}
 // Little image motion overall: there is no parallax to measure.
 function still(){
  const old=all.filter(t=>t.p.length>=Math.min(12,N)).map(t=>Math.hypot(t.p.at(-1)[0]-t.p[0][0],t.p.at(-1)[1]-t.p[0][1])).sort((a,b)=>a-b)
  return old.length>0&&old[old.length>>1]<Math.max(W,H)/80
 }
 function whole(tracks,N){
 let anchor=N-1
 if(options.compact&&tracks.length>=12){
  let best=-1
  const stride=Math.max(1,Math.ceil((N-1)/24))
  for(let i=1;i<N;i+=stride){
   const motion=tracks.map(t=>Math.hypot(t[i][0]-t[0][0],t[i][1]-t[0][1])).sort((a,b)=>a-b)
   const score=motion[Math.floor(motion.length*.55)]
   if(score>best){anchor=i;best=score}
  }
 }
 const pairs=tracks.map(t=>[...t[0],...t[anchor]])
 if(pairs.length<12)throw Error('not enough persistent features')
 if(options.compact&&pairs.filter(([x,y,u,v])=>Math.hypot(x-u,y-v)>1.5).length<12)throw Error('insufficient displacement')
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
  if(options.compact&&i>=29&&keep.length>=pairs.length*.85)break
 }
 if(!pose)throw Error("no consensus")
 const fit=solve(keep.map(j=>pairs[j]),f,cx,cy,pose)
 const ids=keep.filter((_,j)=>fit.points[j]),cloud=fit.points.filter(Boolean).map(p=>p.X)
 const world=mat(ids.length,1,cv.CV_32FC3,cloud.flat()),K=mat(3,3,cv.CV_64F,[f,0,cx,0,f,cy,0,0,1])
 const dist=mat(),r=mat(),t=mat(),R=mat(),inside=mat(),frames=[]
 for(let i=0;i<N;i++){
  const xy=mat(ids.length,1,cv.CV_32FC2,ids.flatMap(j=>tracks[j][i]))
  if(ids.length<8||!cv.solvePnPRansac(world,xy,K,dist,r,t,false,options.compact?100:150,2,.999,inside)||inside.rows<8)frames.push(null)
  else{
   cv.Rodrigues(r,R)
   const A=Array.from(R.data64F),B=Array.from(t.data64F)
   const C=[0,1,2].map(k=>-B.reduce((s,x,j)=>s+x*A[j*3+k],0))
   frames.push({C,R:A,inliers:inside.rows})
  }
  drop(xy)
 }
 return {persistent:pairs.length,cloud,frames,anchorFrame:anchor,tracks}
 }
}
if(typeof module!=='undefined')module.exports=sequence
