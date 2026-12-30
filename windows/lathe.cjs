// Solids of revolution that are not straight cylinders (bottle, glass, cup): the profile, from the outlines of many
// frames, and one pose per frame from the whole outline, neck and all. The object is one unit tall, its Y axis runs
// from the top (-0.5) to the bottom (0.5). A lean towards or away from the camera is not told by an outline unless
// the object is seen whole, so it is held near zero.
const M=require('./mask.cjs'),F=require('./fit.cjs')
const SLICES=40,CAP=12,SKEW=.03
const median=v=>v.slice().sort((a,b)=>a-b)[v.length>>1]
const quantile=(v,p)=>v.slice().sort((a,b)=>a-b)[Math.min(v.length-1,p*v.length|0)]
const inLoops=(loops,x,y)=>{
 let odd=false
 for(const l of loops)for(let i=0,j=l.length-1;i<l.length;j=i++){const a=l[i],b=l[j];if((a[1]>y)!==(b[1]>y)&&x<a[0]+(b[0]-a[0])*(y-a[1])/(b[1]-a[1]))odd=!odd}
 return odd
}
// Lines across the mask at right angles to the direction d, each from one outer edge to the other.
function slices(loops,d,n=SLICES){
 const uv=loops.map(l=>l.map(([x,y])=>[x*d[0]+y*d[1],y*d[0]-x*d[1]]))
 let from=1e9,to=-1e9
 for(const l of uv)for(const p of l){from=Math.min(from,p[0]);to=Math.max(to,p[0])}
 const L=to-from,lo=Array(n).fill(1e9),hi=Array(n).fill(-1e9)
 for(const l of uv)for(let i=0,j=l.length-1;i<l.length;j=i++){
  const a=l[i],b=l[j],least=Math.min(a[0],b[0]),most=Math.max(a[0],b[0])
  for(let k=Math.max(0,Math.ceil((least-from)/L*n-.5));k<n&&from+(k+.5)*L/n<=most;k++){
   const u=from+(k+.5)*L/n,v=a[1]+(b[1]-a[1])*(u-a[0])/(b[0]-a[0]||1)
   lo[k]=Math.min(lo[k],v);hi[k]=Math.max(hi[k],v)
  }
 }
 for(let k=0;k<n;k++)if(lo[k]>hi[k])lo[k]=hi[k]=0
 return {from,L,lo,hi}
}
// The axis of the outline: the direction across which its two sides mirror each other best.
function axis(loops,near){
 // One scale for every direction, or the long way round would always win.
 const size=Math.sqrt(Math.abs(loops.reduce((s,l)=>s+l.reduce((v,a,i)=>{const b=l[(i+1)%l.length];return v+(a[0]*b[1]-a[1]*b[0])/2},0),0)))||1
 const score=angle=>{
  const s=slices(loops,[Math.cos(angle),Math.sin(angle)],24),mid=[],wide=[]
  for(let k=1;k<23;k++){mid.push((s.lo[k]+s.hi[k])/2);wide.push(s.hi[k]-s.lo[k])}
  const c=median(mid),W=quantile(wide,.9)||1,off=mid.map(v=>Math.abs(v-c)).sort((a,b)=>a-b).slice(0,18)
  // A slight taste for the long way round settles shapes that mirror both ways.
  // Between directions about as good, the one of the frame before.
  const turned=near===undefined?0:Math.abs(Math.sin(angle-near))
  return off.reduce((a,b)=>a+b,0)/18/size+.02*W/(s.L||1)+.008*turned
 }
 let best,at
 const look=(from,to,step)=>{for(let a=from;a<=to+1e-9;a+=step){const v=score(a);if(best===undefined||v<best){best=v;at=a}}}
 look(0,Math.PI-.01,Math.PI/36)
 const around=at
 look(around-.07,around+.07,Math.PI/180)
 return Math.sin(at)<0?at+Math.PI:at>Math.PI?at-Math.PI:at
}
// What one outline says: its axis (pointing down the picture), length, width and half-widths along the axis.
function view(loops,near){
 const angle=axis(loops,near),d=[Math.cos(angle),Math.sin(angle)],s=slices(loops,d)
 const centres=s.lo.map((v,k)=>(v+s.hi[k])/2),c=median(centres.slice(3,-3))
 // Sides that disagree: something covers one of them, the other is the real one.
 const half=s.lo.map((v,k)=>{const a=c-v,b=s.hi[k]-c;return a>1.12*b?a:b>1.12*a?b:(a+b)/2})
 // How unlike the two sides are: a solid of revolution mirrors itself, a mask bitten by a hand does not.
 const skew=median(s.lo.map((v,k)=>Math.abs(2*c-v-s.hi[k])/(s.hi[k]-v||1)/2))
 return {angle,d,c,skew,from:s.from,L:s.L,W:2*quantile(half,.95),half}
}
const mismatch=(a,b)=>a.reduce((s,v,k)=>s+Math.abs(v-b[k]),0)/a.length
// The profile of the object, from the frames that show all of it. null when it cannot be told or is straight.
function profile(frames){
 const seen=[]
 let near
 for(const [i,f] of frames.entries()){
  if(!f){near=undefined;continue}
  const v=view(f.loops,near);if(!f.cut)near=v.angle
  seen.push({i,v,cut:f.cut})
 }
 const open=seen.filter(s=>!s.cut&&s.v.L>24)
 if(open.length<5)return {views:seen,shape:null}
 // Whole: about the longest for its width. A hand over an end shortens it.
 const ratios=open.map(s=>s.v.L/s.v.W),full=quantile(ratios,.8)
 const whole=open.filter(s=>{const r=s.v.L/s.v.W;return r>.9*full&&r<1.12*full})
 for(const s of seen)s.whole=whole.includes(s)
 // Sides that mostly disagree would give a made up shape.
 if(median(whole.map(s=>s.v.skew))>SKEW)return {views:seen,shape:null}
 const own=s=>s.v.half.map(h=>h/s.v.L)
 // Which end is the top: each frame turned to agree with a reference, whose narrow end goes on top.
 let ref=own(whole.reduce((a,b)=>Math.abs(b.v.L/b.v.W-full)<Math.abs(a.v.L/a.v.W-full)?b:a))
 let mean,upright
 for(let pass=0;pass<3;pass++){
  upright=0
  const turned=whole.map(s=>{const a=own(s),b=a.slice().reverse(),keep=mismatch(a,ref)<=mismatch(b,ref);upright+=keep?1:-1;return keep?a:b})
  mean=ref.map((_,k)=>median(turned.map(t=>t[k])));ref=mean
 }
 // A neck is the top wherever it points. Without one, the top is the end that is mostly up in the picture.
 const end=(a,b)=>mean.slice(a,b).reduce((s,v)=>s+v,0)/(b-a),first=end(0,10),last=end(SLICES-10,SLICES)
 if(Math.min(first,last)<.55*Math.max(first,last)?first>last:upright<0)mean=mean.slice().reverse()
 const most=Math.max(...mean),middle=mean.slice(3,-3)
 if(Math.min(...middle)>.82*Math.max(...middle))return {views:seen,shape:null}
 // Corners of the profile only (Douglas-Peucker), with the two ends.
 const line=mean.map((r,k)=>[(k+.5)/SLICES-.5,r]);line.unshift([-.5,mean[0]]);line.push([.5,mean[SLICES-1]])
 const thin=(a,b,out)=>{
  const [y0,r0]=line[a],[y1,r1]=line[b]
  let far=.012*most,at
  for(let k=a+1;k<b;k++){const d=Math.abs(line[k][1]-r0-(r1-r0)*(line[k][0]-y0)/(y1-y0));if(d>far){far=d;at=k}}
  if(at===undefined)out.push(line[b]);else{thin(a,at,out);thin(at,b,out)}
  return out
 }
 return {views:seen,shape:lathe(thin(0,line.length-1,[line[0]])),reference:mean}
}
// points = [[y, r]] from top to bottom.
function lathe(points){
 const most=Math.max(...points.map(p=>p[1]))
 // Silhouette of the object at pose R,t, as a closed loop of camera points: two sides and the far halves of the ends.
 const rim=(R,t)=>{
  const a=[R[1],R[4],R[7]],side=F.unit(F.cross(a,F.unit(t))),depth=F.unit(F.cross(side,a))
  const at=(y,u,v)=>[t[0]+a[0]*y+side[0]*u+depth[0]*v,t[1]+a[1]*y+side[1]*u+depth[1]*v,t[2]+a[2]*y+side[2]*u+depth[2]*v]
  // Of the two halves of an end, the one that reaches farther out along the axis.
  const along=p=>p[1]/p[2]
  const way=(y,r,out)=>{
   const p=at(y,0,r),q=at(y,0,-r),o=at(y*1.2,0,0),c=at(y,0,0),ax=o[0]/o[2]-c[0]/c[2],ay=along(o)-along(c)
   return (p[0]/p[2]-q[0]/q[2])*ax+(along(p)-along(q))*ay>=0?1:-1
  }
  const first=points[0],last=points.at(-1),out=[]
  for(const [y,r] of points)out.push(at(y,r,0))
  const low=way(last[0],last[1])
  for(let k=1;k<CAP;k++){const h=k*Math.PI/CAP;out.push(at(last[0],last[1]*Math.cos(h),low*last[1]*Math.sin(h)))}
  for(let k=points.length-1;k>=0;k--)out.push(at(points[k][0],-points[k][1],0))
  const high=way(first[0],first[1])
  for(let k=CAP-1;k>0;k--){const h=k*Math.PI/CAP;out.push(at(first[0],first[1]*Math.cos(h),high*first[1]*Math.sin(h)))}
  return out
 }
 return {kind:'cylinder',profile:points,size:[2*most,1],rim}
}
// p = [centre x, centre y, log of pixels per height, turn in the picture, lean away].
function placed(cam,p){
 const Z=cam.f/Math.exp(p[2]),t=F.times(F.ray(cam,p[0],p[1]),Z)
 const a=[-Math.sin(p[3])*Math.cos(p[4]),Math.cos(p[3])*Math.cos(p[4]),Math.sin(p[4])],x=F.unit(F.cross(a,[0,0,1])),k=F.cross(x,a)
 return {R:[x[0],a[0],k[0],x[1],a[1],k[1],x[2],a[2],k[2]],t}
}
function toLine(x,y,loop){
 let near=1e18
 for(let i=0,j=loop.length-1;i<loop.length;j=i++){
  const a=loop[j],b=loop[i],ex=b[0]-a[0],ey=b[1]-a[1],u=Math.max(0,Math.min(1,((x-a[0])*ex+(y-a[1])*ey)/(ex*ex+ey*ey||1))),dx=x-a[0]-u*ex,dy=y-a[1]-u*ey,d=dx*dx+dy*dy
  if(d<near)near=d
 }
 return Math.sqrt(near)
}
// Evenly spaced points of the outline, away from the picture border.
function outlinePoints(loops,[W,H],many=90){
 const lengths=loops.map(l=>l.reduce((s,a,i)=>s+Math.hypot(l[(i+1)%l.length][0]-a[0],l[(i+1)%l.length][1]-a[1]),0)),all=lengths.reduce((a,b)=>a+b,0),out=[]
 loops.forEach((l,n)=>{
  let s=0,next=0
  const gap=all/many
  l.forEach((a,i)=>{
   const b=l[(i+1)%l.length],d=Math.hypot(b[0]-a[0],b[1]-a[1])
   while(next<s+d){const u=(next-s)/d,p=[a[0]+u*(b[0]-a[0]),a[1]+u*(b[1]-a[1])];if(p[0]>5&&p[1]>5&&p[0]<W-5&&p[1]<H-5)out.push(p);next+=gap}
   s+=d
  })
 })
 return out
}
// Residuals in pixels: the outline of the mask against the drawn silhouette and the other way round. What falls short
// on the mask side (a hand, the see-through part) counts less than what the drawn solid leaves outside.
function residuals(cam,shape,frame,p,prior){
 const {R,t}=placed(cam,p),loop=shape.rim(R,t).map(q=>F.project(cam,q)),[W,H]=frame.size,out=[],scale=frame.scale
 for(const [x,y] of frame.dots){
  const d=toLine(x,y,loop),inside=inLoops([loop],x,y)
  out.push([d,inside?.4:1])
 }
 const share=.7*frame.dots.length/loop.length
 for(let i=0;i<loop.length;i++){
  const a=loop[i],b=loop[(i+1)%loop.length]
  for(const q of[a,[(a[0]+b[0])/2,(a[1]+b[1])/2]]){
   if(q[0]<=5||q[1]<=5||q[0]>=W-5||q[1]>=H-5){out.push([0,0]);continue}
   let d=1e18
   for(const l of frame.loops)d=Math.min(d,toLine(q[0],q[1],l))
   out.push([d,share/2*(inLoops(frame.loops,q[0],q[1])?1:.5)])
  }
 }
 const r=out.map(([d,k])=>Math.sqrt(k*Math.log1p((d/scale)**2))*scale)
 r.push(p[4]/.14*scale*3)
 if(prior!==undefined)r.push((p[2]-prior)/.05*scale*4)
 return r
}
const cost=r=>r.reduce((s,v)=>s+v*v,0)
function solve(A,b){
 const n=b.length
 for(let i=0;i<n;i++)for(let k=i+1;k<n;k++){const f=A[k][i]/A[i][i];for(let j=i;j<n;j++)A[k][j]-=f*A[i][j];b[k]-=f*b[i]}
 for(let i=n-1;i>=0;i--){for(let j=i+1;j<n;j++)b[i]-=A[i][j]*b[j];b[i]/=A[i][i]}
 return b
}
// Levenberg-Marquardt with numeric derivatives. lean false: the lean stays where it is.
function refine(cam,shape,frame,start,times,prior,lean){
 let p=start.slice(),r=residuals(cam,shape,frame,p,prior),c=cost(r),lambda=1e-2
 const free=lean?5:4,step=[.7,.7,.006,.008,.03]
 for(let it=0;it<times;it++){
  const J=Array.from({length:free},(_,k)=>{const q=p.slice();q[k]+=step[k];const s=residuals(cam,shape,frame,q,prior);return s.map((v,i)=>(v-r[i])/step[k])})
  const A=J.map((a,i)=>J.map((b,j)=>a.reduce((s,v,n)=>s+v*b[n],0)*(i===j?1+lambda:1)+(i===j?1e-6:0))),g=J.map(a=>-a.reduce((s,v,n)=>s+v*r[n],0))
  const x=solve(A,g),q=p.map((v,k)=>v+(k<free?x[k]:0)),s=residuals(cam,shape,frame,q,prior),d=cost(s)
  if(d<c){const small=c-d<1e-3*c;p=q;r=s;c=d;lambda*=.3;if(small)break}else lambda*=10
 }
 return {p,cost:c}
}
// How much of the drawn silhouette and of the mask coincide, inside the picture.
function cover(cam,shape,frame,pose){
 const loop=shape.rim(pose.R,pose.t).map(q=>F.project(cam,q)),[W,H]=frame.size,all=[...loop,...frame.loops.flat()],xs=all.map(q=>q[0]),ys=all.map(q=>q[1])
 const b=[Math.max(0,Math.min(...xs)),Math.max(0,Math.min(...ys)),Math.min(W,Math.max(...xs)),Math.min(H,Math.max(...ys))],step=Math.max(1,Math.sqrt((b[2]-b[0])*(b[3]-b[1]))/60)
 let both=0,any=0
 for(let y=b[1]+step/2;y<b[3];y+=step)for(let x=b[0]+step/2;x<b[2];x+=step){const u=inLoops([loop],x,y),v=inLoops(frame.loops,x,y);both+=u&&v;any+=u||v}
 return both/(any||1)
}
const LEAST=.72
// found: what profile() returned. Poses per frame, or null where the drawn solid does not cover the cut.
function poses(cam,frames,found,size,report=()=>{}){
 const {shape,reference,views}=found,n=frames.length,most=shape.size[0]/2
 const list=views.map(({i,v,whole,cut})=>{
  const loops=frames[i].loops
  return {i,v,whole,cut,loops,size,dots:outlinePoints(loops,size),scale:Math.max(2,.03*v.W)}
 }).filter(f=>f.dots.length>=20)
 // Top or bottom: what each outline says, never changing sides between neighbouring frames.
 const says=list.map(f=>{const a=f.v.half.map(h=>h/f.v.L),k=f.whole?1:.15;return [k*mismatch(a,reference),k*mismatch(a.slice().reverse(),reference)]})
 const turn=(a,s,b,t)=>Math.cos(a.v.angle+s*Math.PI-b.v.angle-t*Math.PI)<0
 let total=says[0]?.slice()||[],back=[]
 for(let k=1;k<list.length;k++){
  const from=[],next=[0,1].map(t=>{
   const via=[0,1].map(s=>total[s]+(turn(list[k-1],s,list[k],t)?list[k].i-list[k-1].i<6?9:.02:0))
   from[t]=via[1]<via[0]?1:0
   return via[from[t]]+says[k][t]
  })
  back[k]=from;total=next
 }
 const flip=[]
 for(let k=list.length-1,s=total[1]<total[0]?1:0;k>=0;s=back[k]?.[s]??0,k--)flip[k]=s
 // One fit per frame, from the outline itself and from the frame before.
 let last
 list.forEach((f,k)=>{
  const {v}=f,d=flip[k]?[-v.d[0],-v.d[1]]:v.d,theta=Math.atan2(-d[0],d[1])
  const L=f.whole?v.L:Math.max(v.L,v.W/(2*most)),H=f.whole?v.L:v.W/(2*most)
  const u=flip[k]?-(v.from+v.L/2):v.from+v.L/2,c=flip[k]?-v.c:v.c
  const point=u=>[u*d[0]-c*d[1],u*d[1]+c*d[0]]
  const centres=f.whole?[u]:[u-v.L/2+H/2,u+v.L/2-H/2,u]
  const starts=centres.map(m=>[...point(m),Math.log(f.whole?L:H),theta,0])
  if(last&&last.i===f.i-1&&!turn(list[k-1],flip[k-1],f,flip[k])){
   const move=[0,1].map(a=>f.v.d&&(mid(f)[a]-mid(list[k-1])[a]))
   starts.push([last.p[0]+move[0],last.p[1]+move[1],last.p[2],last.p[3],last.p[4]])
  }
  let top
  for(const s of starts){const got=refine(cam,shape,f,s,4,undefined,false);if(!top||got.cost<top.cost)top=got}
  f.p=refine(cam,shape,f,top.p,12,undefined,f.whole).p
  last=f
  report(k+1)
 })
 // Frames that do not show all of it take their size, and a second place to start from, from those that do.
 const sure=list.filter(f=>f.whole&&cover(cam,shape,f,placed(cam,f.p))>LEAST)
 for(const f of list){
  if(f.whole)continue
  const a=sure.filter(s=>s.i<f.i).at(-1),b=sure.find(s=>s.i>f.i),n=a&&b?(f.i-a.i<b.i-f.i?a:b):a||b
  // Far from any whole view nothing tells the size.
  if(!n||Math.abs(n.i-f.i)>30){f.doubt=f.cut;continue}
  const want=a&&b?a.p[2]+(b.p[2]-a.p[2])*(f.i-a.i)/(b.i-a.i):n.p[2],d=[-Math.sin(n.p[3]),Math.cos(n.p[3])],H=Math.exp(want),m=mid(f),nm=mid(n)
  const starts=[[f.p[0],f.p[1],want,f.p[3],f.p[4]],[m[0]+n.p[0]-nm[0],m[1]+n.p[1]-nm[1],want,n.p[3],n.p[4]]]
  // Where it would sit with the part seen at one end or the other.
  const L=f.v.L
  for(const k of[-1,1])starts.push([m[0]+k*d[0]*(H-L)/2,m[1]+k*d[1]*(H-L)/2,want,n.p[3],n.p[4]])
  let top
  for(const s of starts){const got=refine(cam,shape,f,s,10,want,false);if(!top||got.cost<top.cost)top=got}
  if(Math.abs(top.p[2]-want)>.25)f.doubt=true;else f.p=top.p
 }
 smooth(cam,shape,list)
 const out=Array(n).fill(null)
 for(const f of list){
  const pose=placed(cam,f.p),iou=cover(cam,shape,f,pose)
  if(iou<LEAST||f.doubt)continue
  const loop=shape.rim(pose.R,pose.t).map(q=>F.project(cam,q))
  // With only a small part of it in the picture, how it lies cannot be told.
  if(f.cut&&inPicture(loop,size)<.35)continue
  out[f.i]={t:pose.t,R:pose.R,iou,error:median(f.dots.map(([x,y])=>toLine(x,y,loop)))}
 }
 return out
}
// Share of the silhouette's area that falls inside the picture.
function inPicture(loop,[W,H]){
 const xs=loop.map(q=>q[0]),ys=loop.map(q=>q[1]),b=[Math.min(...xs),Math.min(...ys),Math.max(...xs),Math.max(...ys)],step=Math.max(1,Math.sqrt((b[2]-b[0])*(b[3]-b[1]))/40)
 let seen=0,all=0
 for(let y=b[1]+step/2;y<b[3];y+=step)for(let x=b[0]+step/2;x<b[2];x+=step)if(inLoops([loop],x,y)){all++;seen+=x>0&&x<W&&y>0&&y<H}
 return seen/(all||1)
}
// Middle of the area of the outline.
const mid=f=>{
 if(f.middle)return f.middle
 let A=0,x=0,y=0
 for(const l of f.loops)l.forEach((a,i)=>{const b=l[(i+1)%l.length],c=a[0]*b[1]-b[0]*a[1];A+=c;x+=(a[0]+b[0])*c;y+=(a[1]+b[1])*c})
 return f.middle=[x/(3*A),y/(3*A)]
}
// The shake is taken out of what changes slowly: where the object sits against the middle of its mask, its size, its
// turn and lean. The motion of the mask itself is left as it is, so nothing lags behind a fast move.
function smooth(cam,shape,list){
 const raw=list.map(f=>{const m=mid(f),H=Math.exp(f.p[2]);return [(f.p[0]-m[0])/H,(f.p[1]-m[1])/H,f.p[2],f.p[3],f.p[4]]})
 list.forEach((f,k)=>{
  const near=r=>{const out=[];for(let j=Math.max(0,k-r);j<=Math.min(list.length-1,k+r);j++)if(Math.abs(list[j].i-f.i)<=r)out.push(j);return out}
  const around=near(3),v=raw[k].slice()
  for(const c of[0,1,2,3,4]){
   const at=j=>c===3?v[3]+Math.atan2(Math.sin(raw[j][3]-v[3]),Math.cos(raw[j][3]-v[3])):raw[j][c]
   const mids=around.map(j=>{const w=near(3).filter(i=>Math.abs(i-j)<=2);return median(w.map(at))})
   v[c]=mids.reduce((a,b)=>a+b,0)/mids.length
  }
  const m=mid(f),H=Math.exp(v[2]),p=[m[0]+v[0]*H,m[1]+v[1]*H,v[2],v[3],v[4]]
  // A frame that moved differently from its neighbours keeps its own fit.
  f.q=cover(cam,shape,f,placed(cam,p))>cover(cam,shape,f,placed(cam,f.p))-.025?p:f.p
 })
 for(const f of list)f.p=f.q
}
// ---- At the border of the picture. ----
// A solid that is entering or leaving is still the same solid: it is carried out from the frames that show all of it,
// its size and distance held by the motion so far, and only the part inside the picture has a say. Frames the picture
// cannot settle are predicted, a few, and only on the way in or out.
const FULL=.93,MOST=12,ENOUGH=.2,HELD=2
// The same number of points around any loop, evenly spaced.
function around(loop,n=96){
 const at=[0]
 for(let i=1;i<=loop.length;i++)at.push(at[i-1]+Math.hypot(loop[i%loop.length][0]-loop[i-1][0],loop[i%loop.length][1]-loop[i-1][1]))
 const out=[]
 for(let k=0,i=0;k<n;k++){
  const s=k/n*at[loop.length]
  while(at[i+1]<s)i++
  const a=loop[i],b=loop[(i+1)%loop.length],u=(s-at[i])/(at[i+1]-at[i]||1)
  out.push([a[0]+u*(b[0]-a[0]),a[1]+u*(b[1]-a[1])])
 }
 return out
}
const median2=v=>[0,1].map(k=>median(v.map(p=>p[k])))
// followed: the cuts of the object. poses: {t,R,..}|null per frame, t in units of the shape. Returns the poses with
// those at the border replaced: edge 'cut' (measured from the part seen) or 'guess' (predicted).
function edges(cam,shape,followed,poses){
 const size=[2*cam.cx,2*cam.cy],[W,H]=size,n=poses.length,near=.02*Math.max(W,H)
 const drawn=p=>{const P=shape.rim(p.R,p.t).map(q=>F.project(cam,q));return shape.profile?P:M.hull(P).map(i=>P[i])}
 const frames=followed.frames.map(f=>{
  if(!f)return null
  const loops=f.loops.map(l=>{const p=[];for(let i=0;i<l.length;i+=2)p.push([l[i],l[i+1]]);return p}),b=f.box
  return {loops,size,dots:outlinePoints(loops,size),touches:f.cut||b[0]<near||b[1]<near||b[2]>W-near||b[3]>H-near}
 })
 // How much of the drawn solid and of the cut coincide, inside the picture.
 const share=(f,p)=>{
  const loop=drawn(p),all=[...loop,...f.loops.flat()],xs=all.map(q=>q[0]),ys=all.map(q=>q[1])
  const b=[Math.max(0,Math.min(...xs)),Math.max(0,Math.min(...ys)),Math.min(W,Math.max(...xs)),Math.min(H,Math.max(...ys))],step=Math.max(1,Math.sqrt(Math.max(1,(b[2]-b[0])*(b[3]-b[1])))/60)
  let both=0,any=0
  for(let y=b[1]+step/2;y<b[3];y+=step)for(let x=b[0]+step/2;x<b[2];x+=step){const u=inLoops([loop],x,y),v=inLoops(f.loops,x,y);both+=u&&v;any+=u||v}
  return both/(any||1)
 }
 // A turn read from the points on it is proof of its own, even at the border.
 const anchor=frames.map((f,i)=>{const p=poses[i];if(!p||!f)return false;const within=inPicture(drawn(p),size);return (p.spin?within>=.5:!f.touches&&within>=FULL)&&share(f,p)>=LEAST})
 if(!anchor.some(Boolean))return poses
 // Where the object goes next, from where it was in the last two frames and how the points on it moved.
 function predict(a,b,i){
  const f=followed.frames[i],c=F.project(cam,a.t),keep=f?.8:1
  let v=[0,0],z=a.t[2],R=a.R
  if(b){
   const d=F.project(cam,b.t)
   v=[keep*(c[0]-d[0]),keep*(c[1]-d[1])]
   z*=Math.exp(Math.max(-.01,Math.min(.01,.5*Math.log(a.t[2]/b.t[2]))))
   const w=F.log(F.mm(a.R,F.transpose(b.R))),k=Math.min(.5,.06/(F.norm(w)||1))
   R=F.square(F.mm(F.exp(w.map(x=>x*k)),a.R))
  }
  const before=new Map((followed.frames[a.i]?.points||[]).map(p=>[p[0],p]))
  const moved=(f?.points||[]).flatMap(p=>{const q=before.get(p[0]);return q?[[p[1]-q[1],p[2]-q[2]]]:[]})
  if(moved.length>=8){const m=median2(moved);v=b?[(v[0]+m[0])/2,(v[1]+m[1])/2]:m}
  return {R,t:F.times(F.ray(cam,c[0]+v[0],c[1]+v[1]),z),speed:Math.hypot(...v)}
 }
 // The part seen against the drawn solid, with everything held to the prediction by how far it may stray.
 function fit(f,pred){
  const c=F.project(cam,pred.t),wide=cam.f*shape.size[0]/pred.t[2],scale=Math.max(2,.03*wide),loose=[6+.6*pred.speed,6+.6*pred.speed,.012,.035,.035,.07]
  const at=x=>({R:F.mm(F.exp(x.slice(3)),pred.R),t:F.times(F.ray(cam,c[0]+x[0],c[1]+x[1]),pred.t[2]*Math.exp(x[2]))})
  const res=x=>{
   const loop=drawn(at(x)),ring=around(loop),out=[],each=.7*f.dots.length/ring.length
   for(const [u,v] of f.dots)out.push([toLine(u,v,loop),inLoops([loop],u,v)?.4:1])
   for(const q of ring){
    if(q[0]<=5||q[1]<=5||q[0]>=W-5||q[1]>=H-5){out.push([0,0]);continue}
    let d=1e18
    for(const l of f.loops)d=Math.min(d,toLine(q[0],q[1],l))
    out.push([d,each*(inLoops(f.loops,q[0],q[1])?.5:1)])
   }
   return out.map(([d,k])=>Math.sqrt(k*Math.log1p((d/scale)**2))*scale).concat(x.map((v,k)=>v/loose[k]*scale*HELD))
  }
  const step=[.7,.7,.004,.008,.008,.008]
  const run=start=>{
   let x=start,r=res(x),best=cost(r),lambda=1e-2
   for(let it=0;it<14;it++){
    const J=step.map((h,k)=>{const q=x.slice();q[k]+=h;return res(q).map((v,i)=>(v-r[i])/h)})
    const A=J.map((a,i)=>J.map((b,j)=>a.reduce((s,v,n)=>s+v*b[n],0)*(i===j?1+lambda:1)+(i===j?1e-9:0))),g=J.map(a=>-a.reduce((s,v,n)=>s+v*r[n],0))
    const d=solve(A,g),q=x.map((v,k)=>v+d[k]),s=res(q),now=cost(s)
    if(now<best){const small=best-now<1e-3*best;x=q;r=s;best=now;lambda*=.3;if(small)break}else lambda*=10
   }
   return {x,cost:best}
  }
  // Also from where the sides of the cut that are not the border say it is.
  const span=(loops,k)=>{const v=loops.flat().map(p=>p[k]);return [Math.max(0,Math.min(...v)),Math.min(size[k],Math.max(...v))]}
  const loop0=drawn(pred)
  const slide=[0,1].map(k=>{
   const a=span(f.loops,k),b=span([loop0],k),low=a[0]>near,high=a[1]<size[k]-near
   return low&&high?(a[0]+a[1]-b[0]-b[1])/2:low?a[0]-b[0]:high?a[1]-b[1]:0
  })
  let top=run([0,0,0,0,0,0])
  const other=run([slide[0],slide[1],0,0,0,0])
  if(other.cost<top.cost)top=other
  const p=at(top.x),loop=drawn(p)
  return {t:p.t,R:p.R,iou:share(f,p),error:f.dots.length?median(f.dots.map(([u,v])=>toLine(u,v,loop))):0}
 }
 const pass=dir=>{
  const out=Array(n)
  let last,before,guesses=0,seen=1,carried=0
  for(let k=0;k<n;k++){
   const i=dir>0?k:n-1-k,f=frames[i]
   if(anchor[i]){
    const other=poses[i-dir]
    before=last&&last.i===i-dir?last:other&&{...other,i:i-dir}
    last={...poses[i],i};guesses=0;seen=1;carried=0
    continue
   }
   if(!last)continue
   const pred=predict(last,before,i)
   // Not a matter of the border: nothing is written. A few such frames on the way out are only followed through.
   if(f&&!f.touches&&inPicture(drawn(pred),size)>=FULL){
    const got=++carried<=4&&f.dots.length>=20?fit(f,pred):null
    if(got&&got.iou>=LEAST){before=last;last={...got,i}}else last=null
    continue
   }
   const got=f&&f.dots.length>=6?fit(f,pred):null,now=inPicture(drawn(got||pred),size)
   let pose
   if(got&&got.iou>=LEAST&&now>=ENOUGH&&f.dots.length>=20){pose={...got,edge:'cut'};guesses=0}
   else{
    // With nothing seen at all it must be on its way out of the picture.
    if(!f&&(now<=0||now>=.35||now>seen-.01)){last=null;continue}
    if(++guesses>MOST){last=null;continue}
    const p=got&&got.iou>=.4?got:pred
    pose={t:p.t,R:p.R,iou:got?.iou||0,error:0,edge:'guess'}
   }
   seen=now;out[i]={...pose,spin:false};before=last;last={...pose,i}
  }
  return out
 }
 const ahead=pass(1),back=pass(-1),out=poses.slice()
 for(let s=0;s<n;s++){
  if(anchor[s])continue
  let e=s
  while(e+1<n&&!anchor[e+1])e++
  const gone=[];for(let i=s;i<=e;i++)if(!frames[i])gone.push(i)
  const middle=s>0&&e<n-1&&!gone.length
  for(let i=s;i<=e;i++){
   let a=ahead[i],b=back[i]
   if(middle){
    // In the middle of the video only what is measured counts, the two sides blended.
    a=a?.edge==='cut'?a:null;b=b?.edge==='cut'?b:null
    if(a&&b){
     const u=(i-s+1)/(e-s+2),t=a.t.map((v,k)=>v+(b.t[k]-v)*u),R=F.mm(F.exp(F.log(F.mm(b.R,F.transpose(a.R))).map(v=>v*u)),a.R)
     out[i]={...u<.5?a:b,t,R}
    }else out[i]=a||b||poses[i]
   }else{
    const pick=a&&b?(gone.length?(i<gone[0]?a:b):a.edge===b.edge?(i-s<e-i?a:b):a.edge==='cut'?a:b):a||b
    // At the border and out of reach, the pose of the frame alone is not to be trusted.
    out[i]=pick||(frames[i]?.touches?null:poses[i])
   }
  }
  s=e
 }
 return out
}
module.exports={profile,poses,lathe,view,slices,placed,edges,inPicture}
