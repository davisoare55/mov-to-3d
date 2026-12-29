// Upright textured red cylinder on a static supporting plane. No metric scale.
function redBody(rgb,stride,W=480){
 const bins=new Uint16Array(W), pts=[]
 for(let i=0;i<rgb.length/stride;i++){
  const j=i*stride
  if(rgb[j]-Math.max(rgb[j+1],rgb[j+2])>55){
   bins[i%W]++;pts.push(i)
  }
 }
 let peak=0
 for(let i=1;i<W;i++)if(bins[i]>bins[peak])peak=i
 if(bins[peak]<8)return null
 let l=peak,r=peak
 while(l>1&&(bins[l-1]>=3||bins[l-2]>=5))l--
 while(r<W-2&&(bins[r+1]>=3||bins[r+2]>=5))r++
 if(r-l<15)return null
 const rows=pts.filter(i=>i%W>=l&&i%W<=r).map(i=>Math.floor(i/W))
 if(rows.length<100)return null
 const top=rows[Math.floor(rows.length*.01)],bottom=rows[Math.floor(rows.length*.99)]
 if(bottom-top<.75*(r-l)||bottom-top>2.4*(r-l))return null
 return {x:(l+r+1)/2,y:(top+bottom+1)/2,r:(r-l+1)/2,b:bottom+.5}
}
function rigidObject(obs,tracks,cloud,frames,f,repair=false,cx=240,cy=135){
 const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0)
 const add=(a,b,s=1)=>a.map((x,i)=>x+s*b[i])
 const unit=a=>a.map(x=>x/Math.hypot(...a))
 const cross=([x,y,z],[a,b,c])=>[y*c-z*b,z*a-x*c,x*b-y*a]
 const med=a=>a.sort((x,y)=>x-y)[a.length>>1]
 const blank=()=>frames.map(()=>null)
 // Symmetric median suppresses isolated silhouette jumps without filling missing frames.
 obs=obs.map((o,i)=>{
  if(!o)return null
  const near=obs.slice(Math.max(0,i-2),i+3).filter(Boolean)
  if(near.length<3)return o
  return Object.fromEntries(Object.keys(o).map(k=>[k,med(near.map(p=>p[k]))]))
 })
 if(repair)obs=obs.map((o,i)=>{
  if(!o)return null
  const a=obs.slice(Math.max(0,i-8),i+9).filter(Boolean)
  const typical=med(a.map(p=>p.r))
  if(o.r>=.87*typical)return o
  const left=o.x-o.r,right=o.x+o.r
  const predicted=med(a.map(p=>p.x))
  const x=Math.abs(left+typical-predicted)<Math.abs(right-typical-predicted)?left+typical:right-typical
  return {...o,x,r:typical}
 })
 const first=obs[0]
 if(!first)return blank()
 const candidates=cloud.filter(([x,y,z])=>{
  const u=cx+f*x/z,v=cy+f*y/z
  return Math.abs(u-first.x)<8*first.r&&v>first.y&&v<first.b+1.6*first.r&&
    (Math.abs(u-first.x)>1.25*first.r||v>first.b)
 })
 let plane,score=0
 for(let i=0;i<candidates.length;i++)for(let j=0;j<i;j++)for(let k=0;k<j;k++){
  const p=candidates[i]
  let n=unit(cross(add(candidates[j],p,-1),add(candidates[k],p,-1)))
  if(!(Math.abs(n[1])>.83))continue
  if(n[1]>0)n=n.map(x=>-x)
  const d=dot(n,p)
  if(d>=0)continue
  const count=candidates.filter(q=>Math.abs(dot(n,q)-d)<.008).length
  if(count>score){score=count;plane={n,d}}
 }
 if(score<7)return blank()
 const {n,d}=plane
 const samples=obs.map((o,i)=>{
  const cam=frames[i]
  if(!o||!cam)return null
  const {R,C}=cam
  const ray=v=>[0,1,2].map(k=>R[k]*(o.x-cx)/f+R[k+3]*(v-cy)/f+R[k+6])
  const base=ray(o.b-o.r*Math.abs(dot(n,unit(ray(o.b)))))
  const depth=(d-dot(n,C))/dot(n,base)
  if(!(depth>0&&depth<10))return null
  const side=unit(cross(n,ray(o.y))).map(x=>-x)
  return {depth,side,height:(o.b-o.y)*depth/f}
 })
 const valid=samples.filter(Boolean)
 if(valid.length<5)return blank()
 const h=med(valid.map(s=>s.height)),radius=med(samples.flatMap((s,i)=>s?[obs[i].r*s.depth/f]:[]))
 const features=tracks.filter(t=>Math.abs(t[0][0]-first.x)<first.r*.78&&Math.abs(t[0][1]-first.y)<first.r*.75)
 const phase=(x,o)=>Math.asin(Math.min(1,Math.max(-1,(x-o.x)/o.r)))
 return samples.map((s,i)=>{
  if(!s)return null
  const o=obs[i],{C,R}=frames[i]
  if(Math.abs(o.r*s.depth/f/radius-1)>.28)return null
  const ray=[0,1,2].map(k=>R[k]*(o.x-cx)/f+R[k+3]*(o.y-cy)/f+R[k+6])
  const z=(d+h-dot(n,C))/dot(n,ray)
  if(!(z>0&&Math.abs(z/s.depth-1)<.25))return null
  const angles=features.filter(t=>Math.abs(t[i][0]-o.x)<o.r*.96&&Math.abs(t[i][1]-o.y)<o.r)
   .map(t=>phase(t[i][0],o)-phase(t[0][0],first))
  const theta=angles.length>=3?med(angles):null
  const front=cross(n,s.side)
  const axis=theta===null?null:add(s.side.map(v=>v*Math.cos(theta)),front,Math.sin(theta))
  return {silhouette:o,center:add(C,ray,z),depth:z,up:n,axis,features:angles.length,status:'estimated'}
 })
}
if(typeof module!=='undefined')module.exports={redBody,rigidObject}
