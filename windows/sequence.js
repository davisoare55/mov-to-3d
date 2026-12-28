async function sequence(cv,solve,N,read,obs,f=432){
 const W=480,H=270, owned=new Set()
 function mat(...args){let m=args.length?cv.matFromArray(...args):new cv.Mat();owned.add(m);return m}
 function drop(...ms){for(const m of ms){m.delete();owned.delete(m)}}
 let tracks=[],prev
 try{
 for(let i=0;i<N;i++){
  const data=await read(i)
  if(data===undefined && N===Infinity){N=i;break}
  if(data.length!==W*H)throw Error('frame size')
  const img=mat(H,W,cv.CV_8UC1,data)
  if(!i){
   for(let y=12;y<H-10;y+=12)for(let x=12;x<W-10;x+=12){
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
    if(best>400)tracks.push([p])
   }
  }else{
   if(tracks.length<12)throw Error('insufficient tracks at '+i)
   const src=mat(tracks.length,1,cv.CV_32FC2,tracks.flatMap(t=>t.at(-1))),dst=mat(),back=mat(),ok=mat(),rev=mat(),err=mat()
   cv.calcOpticalFlowPyrLK(prev,img,src,dst,ok,err)
   cv.calcOpticalFlowPyrLK(img,prev,dst,back,rev,err)
   tracks=tracks.filter((t,j)=>{
    const x=dst.data32F[2*j],y=dst.data32F[2*j+1],p=t.at(-1)
    if(!ok.data[j]||!rev.data[j]||x<6||y<6||x>=W-6||y>=H-6||Math.hypot(back.data32F[2*j]-p[0],back.data32F[2*j+1]-p[1])>.65)return false
    t.push([x,y]);return true
   })
   drop(src,dst,back,ok,rev,err,prev)
  }
  prev=img
 }
 const pairs=tracks.map(t=>[...t[0],...t.at(-1)])
 if(pairs.length<12)throw Error('not enough persistent features')
 let seed=22,keep=[],pose
 for(let i=0;i<150;i++){
  const pick=new Set()
  while(pick.size<12)pick.add(Math.floor(((seed=(1664525*seed+1013904223)>>>0)/4294967296)*pairs.length))
  let fit
  try{fit=solve([...pick].map(j=>pairs[j]),f,240,135)}catch{continue}
  const [a,b,c]=fit.t
  const inliers=pairs.map(([x,y,u,v],j)=>{
   const [p,q,r]=fit.R.map(row=>row[0]*(x-240)/f+row[1]*(y-135)/f+row[2])
   const l=b*r-c*q,m=c*p-a*r,n=a*q-b*p
   return Math.abs(l*(u-240)+m*(v-135)+n*f)<1.2*Math.hypot(l,m)?j:-1
  }).filter(j=>j>=0)
  if(inliers.length>keep.length){keep=inliers;pose=fit}
 }
 if(!pose)throw Error("no consensus")
 const fit=solve(keep.map(j=>pairs[j]),f,240,135,pose)
 const ids=keep.filter((_,j)=>fit.points[j]),cloud=fit.points.filter(Boolean).map(p=>p.X)
 const world=mat(ids.length,1,cv.CV_32FC3,cloud.flat()),K=mat(3,3,cv.CV_64F,[f,0,240,0,f,135,0,0,1])
 const dist=mat(),r=mat(),t=mat(),R=mat(),inside=mat(),frames=[]
 for(let i=0;i<N;i++){
  const xy=mat(ids.length,1,cv.CV_32FC2,ids.flatMap(j=>tracks[j][i]))
  if(!cv.solvePnPRansac(world,xy,K,dist,r,t,false,150,2,.999,inside)||inside.rows<8)frames.push(null)
  else{
   cv.Rodrigues(r,R)
   const A=Array.from(R.data64F),B=Array.from(t.data64F)
   const C=[0,1,2].map(k=>-B.reduce((s,x,j)=>s+x*A[j*3+k],0))
   frames.push({C,R:A,inliers:inside.rows})
  }
  drop(xy)
 }
 const model=typeof module==='undefined'?rigidObject:require('./object.js').rigidObject
 const raw=model(obs,tracks,cloud,frames,f)
 const corrected=model(obs,tracks,cloud,frames,f,true)
 const object=raw.map((p,i)=>p&&!p.axis&&corrected[i]?.axis?corrected[i]:p)
 return {observed:obs,raw,object,f,scale:'relative',persistent:pairs.length,cloud,frames}
 }finally{for(const m of owned)m.delete()}
}
if(typeof module!=='undefined')module.exports=sequence
