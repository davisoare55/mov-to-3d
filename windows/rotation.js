// A camera that turns without moving, as on a tripod. There is no parallax, so no depth: only the
// rotation of each frame and the direction of each point. Tracks are {s, p}, as in long.js.
const {turn,mul,solveSym}=typeof module==='undefined'?{}:require('./long.js')
const apply=(R,d)=>[R[0]*d[0]+R[1]*d[1]+R[2]*d[2],R[3]*d[0]+R[4]*d[1]+R[5]*d[2],R[6]*d[0]+R[7]*d[1]+R[8]*d[2]]
const unit=d=>{const l=Math.hypot(...d);return d.map(v=>v/l)}
function rotation(N,tracks,f,cx,cy){
 tracks=tracks.filter(t=>t.p.length>=5)
 const at=Array.from({length:N},()=>[])
 tracks.forEach((t,j)=>t.p.forEach((uv,k)=>at[t.s+k]?.push([j,uv])))
 const dirs=Array(tracks.length).fill(null),Rs=Array(N).fill(null)
 const off=(q,[u,v])=>q[2]>1e-6?Math.hypot(f*q[0]/q[2]+cx-u,f*q[1]/q[2]+cy-v):Infinity
 // Direction in the world of an image point seen with rotation R.
 const ray=(R,[u,v])=>{const d=unit([(u-cx)/f,(v-cy)/f,1]);return [0,1,2].map(k=>R[k]*d[0]+R[3+k]*d[1]+R[6+k]*d[2])}
 // Gauss-Newton on the three angles, with less weight for points that disagree.
 function aim(i,R){
  const obs=at[i].filter(([j])=>dirs[j])
  if(obs.length<12)return null
  for(let round=0;round<20;round++){
   const A=Array.from({length:3},()=>new Float64Array(3)),b=new Float64Array(3)
   for(const [j,[u,v]] of obs){
    const q=apply(R,dirs[j]),[x,y,z]=q
    if(!(z>1e-6))continue
    const a=f/z,ru=a*x+cx-u,rv=a*y+cy-v,e=Math.hypot(ru,rv),w=e<=1?1:1/(e*e)
    const Ju=[-a*x*y/z,a*(z+x*x/z),-a*y],Jv=[-a*(z+y*y/z),a*x*y/z,a*x]
    for(let r=0;r<3;r++){for(let k=0;k<=r;k++)A[r][k]+=w*(Ju[r]*Ju[k]+Jv[r]*Jv[k]);b[r]-=w*(Ju[r]*ru+Jv[r]*rv)}
   }
   for(let k=0;k<3;k++)A[k][k]*=1+1e-6
   const d=solveSym(A,b)
   if(!d)return null
   R=mul(turn(Array.from(d)),R)
   if(Math.hypot(...d)<1e-7)break
  }
  return R
 }
 const born=i=>{for(const [j,uv] of at[i])if(!dirs[j])dirs[j]=ray(Rs[i],uv)}
 Rs[0]=[1,0,0,0,1,0,0,0,1];born(0)
 for(let i=1;i<N&&Rs[i-1];i++){Rs[i]=aim(i,Rs[i-1]);if(Rs[i])born(i)}
 // Alternate between the directions of the points and the rotations. The first frame stays put.
 for(let round=0;round<6;round++){
  tracks.forEach((t,j)=>{
   if(!dirs[j])return
   const sum=[0,0,0]
   t.p.forEach((uv,k)=>{const R=Rs[t.s+k];if(R&&off(apply(R,dirs[j]),uv)<3)ray(R,uv).forEach((v,c)=>{sum[c]+=v})})
   if(Math.hypot(...sum)>0)dirs[j]=unit(sum)
  })
  for(let i=1;i<N;i++)if(Rs[i])Rs[i]=aim(i,Rs[i])??Rs[i]
 }
 let apartness=0,agree=0
 const frames=Rs.map((R,i)=>{
  if(!R)return null
  const obs=at[i].filter(([j])=>dirs[j]),near=obs.map(([j,uv])=>off(apply(R,dirs[j]),uv)).filter(e=>e<2),inliers=near.length
  if(!(inliers>=12&&inliers>=.4*obs.length))return null
  apartness+=near.reduce((s,e)=>s+e,0);agree+=inliers
  return {C:[0,0,0],R,inliers}
 })
 let n=0,sum=0,long=0,still=0
 const solid=[]
 tracks.forEach((t,j)=>{
  let m=0,s=0
  t.p.forEach((uv,k)=>{
   n++
   const i=t.s+k,e=dirs[j]&&frames[i]?off(apply(frames[i].R,dirs[j]),uv):Infinity
   sum+=Math.min(e,2)**2
   if(e<Infinity){m++;s+=Math.min(e,10)**2}
  })
  // How many of the points followed for a while stay where a pure rotation puts them.
  if(m>=12){long++;if(s/m<1){still++;solid.push(j)}}
 })
 const measured=frames.filter(Boolean).length
 return {frames,error:agree?apartness/agree:undefined,cost:n?sum/n:4,cover:measured/N,fixed:long?still/long:0,cloud:solid.map(j=>dirs[j].map(v=>3*v)),seen:solid.map(j=>[tracks[j].s,tracks[j].s+tracks[j].p.length-1])}
}
if(typeof module!=='undefined')module.exports=rotation
