// 3D pose of a cylinder, ball or box from its rim (where it is and where it leans) and from texture points
// that travel on its surface (how it turns). Object to camera: p = R X + t, R in row order. No networks here.
const M=require('./mask.cjs')
const add=(a,b)=>[a[0]+b[0],a[1]+b[1],a[2]+b[2]],sub=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]],times=(a,s)=>[a[0]*s,a[1]*s,a[2]*s]
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2],norm=a=>Math.hypot(...a),unit=a=>times(a,1/(norm(a)||1))
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
const mv=(R,v)=>[R[0]*v[0]+R[1]*v[1]+R[2]*v[2],R[3]*v[0]+R[4]*v[1]+R[5]*v[2],R[6]*v[0]+R[7]*v[1]+R[8]*v[2]]
const tv=(R,v)=>[R[0]*v[0]+R[3]*v[1]+R[6]*v[2],R[1]*v[0]+R[4]*v[1]+R[7]*v[2],R[2]*v[0]+R[5]*v[1]+R[8]*v[2]]
const mm=(A,B)=>{const C=Array(9);for(let i=0;i<3;i++)for(let j=0;j<3;j++)C[3*i+j]=A[3*i]*B[j]+A[3*i+1]*B[3+j]+A[3*i+2]*B[6+j];return C}
const transpose=R=>[R[0],R[3],R[6],R[1],R[4],R[7],R[2],R[5],R[8]]
// The rotation nearest in practice to a matrix that rounding has bent: its rows made square and of length one again.
function square(R){
 const x=unit(R.slice(0,3)),z=unit(cross(x,R.slice(3,6)))
 return [...x,...cross(z,x),...z]
}
function exp(w){
 const a=norm(w)
 if(a<1e-12)return [1,-w[2],w[1],w[2],1,-w[0],-w[1],w[0],1]
 const [x,y,z]=times(w,1/a),c=Math.cos(a),s=Math.sin(a),k=1-c
 return [c+x*x*k,x*y*k-z*s,x*z*k+y*s,y*x*k+z*s,c+y*y*k,y*z*k-x*s,z*x*k-y*s,z*y*k+x*s,c+z*z*k]
}
function log(R){
 const c=Math.max(-1,Math.min(1,(R[0]+R[4]+R[8]-1)/2)),a=Math.acos(c),v=[R[7]-R[5],R[2]-R[6],R[3]-R[1]]
 if(a<1e-6)return times(v,.5)
 if(a>3.1){const d=[0,4,8].map(i=>Math.sqrt(Math.max(0,(R[i]-c)/(1-c)))),k=d.indexOf(Math.max(...d)),u=d.map((q,i)=>i===k?q:q*Math.sign(R[3*k+i]+R[3*i+k]||1));return times(unit(u),a*(dot(u,v)<0?-1:1))}
 return times(v,a/(2*Math.sin(a)))
}
const yaw=h=>[Math.cos(h),0,Math.sin(h),0,1,0,-Math.sin(h),0,Math.cos(h)]
// ---- Shapes. rim(R,t): camera points whose projection bounds the silhouette. lift(o,d): ray in object coordinates to surface. ----
const NECK=.085,LID=.81,AROUND=40
function cylinder(a){
 const r=a/2,rings=[[-.5,LID*r],[-.5+NECK,r],[.5-NECK,r],[.5,LID*r]],local=[]
 for(const [y,q] of rings)for(let k=0;k<AROUND;k++){const h=k*2*Math.PI/AROUND;local.push([q*Math.cos(h),y,q*Math.sin(h)])}
 return {kind:'cylinder',size:[a,1],local,
  rim:(R,t)=>local.map(X=>add(mv(R,X),t)),
  lift(o,d){
   const A=d[0]*d[0]+d[2]*d[2],B=o[0]*d[0]+o[2]*d[2],C=o[0]*o[0]+o[2]*o[2]-r*r,D=B*B-A*C
   let s=1e18,X=null
   if(D>0){const u=(-B-Math.sqrt(D))/A,p=add(o,times(d,u));if(u>0&&Math.abs(p[1])<.5-NECK*.5){s=u;X=p}}
   const end=-Math.sign(d[1])*.5,u=(end-o[1])/d[1],p=add(o,times(d,u))
   if(u>0&&u<s&&Math.hypot(p[0],p[2])<LID*r)X=p
   return X
  },
  snap(X){
   if(Math.abs(X[1])>.4999&&Math.hypot(X[0],X[2])<LID*r+1e-6)return [X[0],Math.sign(X[1])*.5,X[2]]
   const k=r/(Math.hypot(X[0],X[2])||1);return [X[0]*k,Math.max(-.5,Math.min(.5,X[1])),X[2]*k]
  },
  normal:X=>Math.abs(X[1])>.4999&&Math.hypot(X[0],X[2])<LID*r+1e-6?[0,Math.sign(X[1]),0]:unit([X[0],0,X[2]])
 }
}
function ball(){
 const r=.5,n=64
 return {kind:'ball',size:[1],local:null,
  // The circle where the rays from the camera touch the sphere.
  rim(R,t){
   const d=norm(t),c=times(t,1-r*r/(d*d)),q=r*Math.sqrt(Math.max(0,1-r*r/(d*d))),u=unit(cross(t,[0,1,0])),v=unit(cross(t,u))
   return Array.from({length:n},(_,k)=>{const h=k*2*Math.PI/n;return add(c,add(times(u,q*Math.cos(h)),times(v,q*Math.sin(h))))})
  },
  lift(o,d){const e=unit(d),B=dot(o,e),D=B*B-dot(o,o)+r*r;return D>0&&-B-Math.sqrt(D)>0?add(o,times(e,-B-Math.sqrt(D))):null},
  snap:X=>times(unit(X),r),normal:X=>unit(X)
 }
}
function box(dims){
 const half=dims.map(v=>v/2),local=[]
 for(const x of[-1,1])for(const y of[-1,1])for(const z of[-1,1])local.push([x*half[0],y*half[1],z*half[2]])
 const face=X=>{let k=0;for(let i=1;i<3;i++)if(Math.abs(X[i])/half[i]>Math.abs(X[k])/half[k])k=i;return k}
 return {kind:'box',size:dims,local,
  rim:(R,t)=>local.map(X=>add(mv(R,X),t)),
  lift(o,d){
   let lo=-1e18,hi=1e18
   for(let i=0;i<3;i++){const a=(-half[i]-o[i])/d[i],b=(half[i]-o[i])/d[i];lo=Math.max(lo,Math.min(a,b));hi=Math.min(hi,Math.max(a,b))}
   return lo>0&&lo<=hi?add(o,times(d,lo)):null
  },
  snap(X){const k=face(X),p=X.map((v,i)=>Math.max(-half[i],Math.min(half[i],v)));p[k]=Math.sign(X[k])*half[k];return p},
  normal(X){const k=face(X),n=[0,0,0];n[k]=Math.sign(X[k]);return n}
 }
}
const basis=n=>{const u=unit(cross(n,Math.abs(n[1])<.9?[0,1,0]:[1,0,0]));return [u,cross(n,u)]}
// ---- Residuals. cam = {f,cx,cy}. ----
const project=(cam,p)=>[cam.f*p[0]/p[2]+cam.cx,cam.f*p[1]/p[2]+cam.cy]
// d(pixel)/d(rotation, translation) for camera point p of an object at t: two rows of six.
function jacobian(cam,p,t){
 const k=cam.f/p[2],q=sub(p,t),du=[k,0,-k*p[0]/p[2]],dv=[0,k,-k*p[1]/p[2]]
 return [du,dv].map(g=>{const w=cross(q,g);return [w[0],w[1],w[2],g[0],g[1],g[2]]})
}
const RIM=1.6,DOT=.9
// Calls take(residual, jacobian row, weight) for each rim point: signed distance to the drawn silhouette.
function rimTerms(cam,shape,R,t,rim,take){
 const P=shape.rim(R,t)
 if(P.some(p=>p[2]<1e-6))return false
 const uv=P.map(p=>project(cam,p)),h=M.hull(uv),n=h.length,J=[]
 for(const o of rim){
  let near=1e18,edge,at,inside=true
  for(let k=0;k<n;k++){
   const a=uv[h[k]],b=uv[h[(k+1)%n]],ex=b[0]-a[0],ey=b[1]-a[1],u=Math.max(0,Math.min(1,((o[0]-a[0])*ex+(o[1]-a[1])*ey)/(ex*ex+ey*ey||1)))
   const dx=o[0]-a[0]-u*ex,dy=o[1]-a[1]-u*ey,d=dx*dx+dy*dy
   if(ex*(o[1]-a[1])-ey*(o[0]-a[0])<0)inside=false
   if(d<near){near=d;edge=k;at={u,dx,dy,ex,ey}}
  }
  const d=Math.sqrt(near),sign=inside?-1:1
  let nx,ny
  if(d>1e-6){nx=sign*at.dx/d;ny=sign*at.dy/d}else{const l=Math.hypot(at.ex,at.ey)||1;nx=at.ey/l;ny=-at.ex/l}
  let row=null
  if(take.wantsJacobian){
   const i=h[edge],j=h[(edge+1)%n];J[i]??=jacobian(cam,P[i],t);J[j]??=jacobian(cam,P[j],t)
   row=[0,1,2,3,4,5].map(c=>-((1-at.u)*(nx*J[i][0][c]+ny*J[i][1][c])+at.u*(nx*J[j][0][c]+ny*J[j][1][c])))
   if(shape.kind==='ball')row[0]=row[1]=row[2]=0
  }
  take(sign*d,row)
 }
 return true
}
const rho=(r,c)=>Math.log1p((r/c)**2)*c*c
const weight=(r,c)=>1/(1+(r/c)**2)
// Cost and normal equations of one pose: rim plus surface points held fixed, dots = [{X,u,v}].
function normal(cam,shape,pose,data,cut,H,g){
 let cost=0
 // soft: an outline that falls short of the drawn solid (a hand over it, a bare metal end the cut left out) counts
 // little, when the surface points can hold the pose on their own. One that sticks out still counts in full.
 const take=(r,row)=>{
  const k=data.soft&&r<-2?.08:1
  cost+=k*rho(r/RIM,cut)
  if(!row)return
  const w=k*weight(r/RIM,cut)/(RIM*RIM)
  for(let a=0;a<6;a++){g[a]-=w*row[a]*r;for(let b=0;b<=a;b++)H[a*6+b]+=w*row[a]*row[b]}
 }
 take.wantsJacobian=!!H
 if(!rimTerms(cam,shape,pose.R,pose.t,data.rim,take))return 1e18
 for(const d of data.dots||[]){
  const p=add(mv(pose.R,d.X),pose.t)
  if(p[2]<1e-6)return 1e18
  const uv=project(cam,p),r=[uv[0]-d.u,uv[1]-d.v],size=Math.hypot(...r)/DOT
  cost+=rho(size,cut)
  if(!H)continue
  const J=jacobian(cam,p,pose.t),w=weight(size,cut)/(DOT*DOT)
  for(let k=0;k<2;k++)for(let a=0;a<6;a++){g[a]-=w*J[k][a]*r[k];for(let b=0;b<=a;b++)H[a*6+b]+=w*J[k][a]*J[k][b]}
 }
 return cost
}
// In-place Cholesky solve of a symmetric positive matrix stored as its lower band: A[i*(m+1)+i-j] = a(i,j).
function solve(A,b,n,m){
 const w=m+1
 for(let i=0;i<n;i++){
  for(let j=Math.max(0,i-m);j<=i;j++){
   let s=A[i*w+i-j]
   for(let k=Math.max(0,i-m);k<j;k++)s-=A[i*w+i-k]*A[j*w+j-k]
   A[i*w+i-j]=i===j?Math.sqrt(Math.max(s,1e-12)):s/A[j*w]
  }
 }
 for(let i=0;i<n;i++){let s=b[i];for(let k=Math.max(0,i-m);k<i;k++)s-=A[i*w+i-k]*b[k];b[i]=s/A[i*w]}
 for(let i=n-1;i>=0;i--){let s=b[i];for(let k=i+1;k<Math.min(n,i+w);k++)s-=A[k*w+k-i]*b[k];b[i]=s/A[i*w]}
 return b
}
const move=(pose,x)=>({R:mm(exp([x[0],x[1],x[2]]),pose.R),t:[pose.t[0]+x[3],pose.t[1]+x[4],pose.t[2]+x[5]]})
// Levenberg-Marquardt for one pose.
function refine(cam,shape,pose,data,cuts=[8,4,2],times=6){
 let cost=1e18
 for(const cut of cuts){
  let lambda=1e-3
  cost=normal(cam,shape,pose,data,cut)
  for(let k=0;k<times;k++){
   const H=new Float64Array(36),g=new Float64Array(6)
   normal(cam,shape,pose,data,cut,H,g)
   const A=new Float64Array(36)
   for(let i=0;i<6;i++)for(let j=0;j<=i;j++)A[i*6+i-j]=H[i*6+j]+(i===j?lambda*H[i*6+i]+1e-6:0)
   const next=move(pose,solve(A,g.slice(),6,5)),c=normal(cam,shape,next,data,cut)
   if(c<cost){const small=cost-c<1e-4*cost;pose=next;cost=c;lambda*=.3;if(small)break}else lambda*=10
  }
 }
 return {...pose,cost}
}
// ---- Start from the rim alone. ----
// Centre, length, width and direction of the convex region inside the rim.
function moments(rim){
 const P=M.hull(rim).map(i=>rim[i])
 let A=0,x=0,y=0,xx=0,yy=0,xy=0
 P.forEach((a,i)=>{
  const b=P[(i+1)%P.length],c=a[0]*b[1]-b[0]*a[1]
  A+=c/2;x+=(a[0]+b[0])*c/6;y+=(a[1]+b[1])*c/6
  xx+=(a[0]**2+a[0]*b[0]+b[0]**2)*c/12;yy+=(a[1]**2+a[1]*b[1]+b[1]**2)*c/12;xy+=(a[0]*b[1]+2*a[0]*a[1]+2*b[0]*b[1]+b[0]*a[1])*c/24
 })
 x/=A;y/=A;xx=xx/A-x*x;yy=yy/A-y*y;xy=xy/A-x*y
 const angle=.5*Math.atan2(2*xy,xx-yy),d=[Math.cos(angle),Math.sin(angle)],along=P.map(p=>(p[0]-x)*d[0]+(p[1]-y)*d[1]),across=P.map(p=>(p[1]-y)*d[0]-(p[0]-x)*d[1])
 return {centre:[x,y],angle,area:Math.abs(A),length:Math.max(...along)-Math.min(...along),width:Math.max(...across)-Math.min(...across)}
}
const ray=(cam,u,v)=>[(u-cam.cx)/cam.f,(v-cam.cy)/cam.f,1]
function starts(cam,shape,rim){
 const m=moments(rim),dir=ray(cam,...m.centre)
 if(shape.kind==='ball'){
  const z=cam.f/Math.sqrt(m.area/Math.PI)*.5
  return [refine(cam,shape,{R:[1,0,0,0,1,0,0,0,1],t:times(dir,z)},{rim},[16,6,2],8)]
 }
 const out=[]
 if(shape.kind==='cylinder'){
  const z=cam.f/Math.max(m.length,m.width/shape.size[0]),side=[Math.cos(m.angle),Math.sin(m.angle)]
  for(const tilt of[-1,-.45,.45,1]){
   // Y of the object is the axis; it points down the picture.
   const flip=side[1]<0?-1:1,y=unit([flip*side[0]*Math.cos(tilt),flip*side[1]*Math.cos(tilt),Math.sin(tilt)]),x=unit(cross(y,[0,0,1])),k=cross(x,y)
   const R=[x[0],y[0],k[0],x[1],y[1],k[1],x[2],y[2],k[2]]
   out.push(refine(cam,shape,{R,t:times(dir,z*.95)},{rim},[16,6,2],8))
  }
 }else{
  const z=cam.f*norm(shape.size)*.6/m.length
  for(let k=0;k<60;k++){
   // Rotations spread evenly (Halton points to quaternions).
   const h=(i,b)=>{let f=1,r=0;while(i){f/=b;r+=f*(i%b);i=i/b|0}return r},u=h(k+1,2),v=h(k+1,3)*2*Math.PI,w=h(k+1,5)*2*Math.PI
   const q=[Math.sqrt(1-u)*Math.sin(v),Math.sqrt(1-u)*Math.cos(v),Math.sqrt(u)*Math.sin(w),Math.sqrt(u)*Math.cos(w)],[a,b,c,d]=q
   const R=[1-2*(b*b+c*c),2*(a*b-c*d),2*(a*c+b*d),2*(a*b+c*d),1-2*(a*a+c*c),2*(b*c-a*d),2*(a*c-b*d),2*(b*c+a*d),1-2*(a*a+b*b)]
   out.push(refine(cam,shape,{R,t:times(dir,z)},{rim},[16,6],5))
  }
  out.sort((a,b)=>a.cost-b.cost)
  return out.slice(0,4).map(p=>refine(cam,shape,p,{rim},[6,2],8))
 }
 return out
}
const axisGap=(a,b)=>Math.acos(Math.max(-1,Math.min(1,a[1]*b[1]+a[4]*b[4]+a[7]*b[7])))
// Candidates that really differ, best first.
function distinct(shape,list,most){
 const out=[]
 for(const p of list.filter(p=>p.cost<1e17&&p.t[2]>0).sort((a,b)=>a.cost-b.cost)){
  const same=q=>norm(sub(p.t,q.t))<.05*q.t[2]&&(shape.kind==='ball'||(shape.kind==='cylinder'?axisGap(p.R,q.R):norm(log(mm(p.R,transpose(q.R)))))<.12)
  if(!out.some(same)&&out.length<most)out.push(p)
 }
 return out
}
// ---- Along time. frames[i] = null | {rim:[[u,v]], points:[[id,u,v]]} ----
const liftAll=(cam,shape,pose,points,wanted)=>{
 const o=tv(pose.R,times(pose.t,-1)),out=new Map()
 for(const [id,u,v] of points)if(wanted.has(id)){const X=shape.lift(o,tv(pose.R,ray(cam,u,v)));if(X)out.set(id,X)}
 return out
}
// The turn of a ball between two frames that most points agree on, tried from pairs of them (two vectors fix a
// rotation). Shading and highlights that stay put on the screen are outvoted.
function consensus(cam,shape,a,b,data,lifted){
 const pairs=[],o=times(b.t,-1)
 for(const [id,u,v] of data.points){
  if(!lifted.has(id))continue
  const q=shape.lift(o,ray(cam,u,v))
  if(q)pairs.push([mv(a.R,lifted.get(id)),q])
 }
 let top=[1,0,0,0,1,0,0,0,1],most=-1
 if(pairs.length<3)return top
 const frame=(p,q)=>{const x=unit(p),z=unit(cross(p,q)),y=cross(z,x);return [x[0],y[0],z[0],x[1],y[1],z[1],x[2],y[2],z[2]]}
 const near=2/(cam.f*.5/norm(b.t))*.5
 let seed=1
 const pick=()=>(seed=seed*48271%2147483647)%pairs.length
 for(let k=0;k<150;k++){
  const [p,q]=pairs[pick()],[r,s]=pairs[pick()]
  if(norm(cross(p,r))<.05||norm(cross(q,s))<.05)continue
  const D=mm(frame(q,s),transpose(frame(p,r)))
  let score=0
  for(const [u,v] of pairs)score+=Math.max(0,1-(norm(sub(mv(D,u),v))/near)**2)
  if(score>most){most=score;top=D}
 }
 return top
}
// Carries pose a of the previous frame into candidate b of this one, using the texture points to choose the turn.
function carry(cam,shape,a,prev,data,b){
 const ids=new Set(data.points.map(p=>p[0])),lifted=liftAll(cam,shape,a,prev.points,ids)
 const dots=data.points.filter(p=>lifted.has(p[0])).map(p=>({X:lifted.get(p[0]),u:p[1],v:p[2]}))
 let R=b.R
 if(shape.kind==='cylinder'){
  // Same leaning as b, and as near to the previous turn as that allows.
  const D=mm(transpose(b.R),a.R)
  R=mm(b.R,yaw(Math.atan2(D[2]-D[6],D[0]+D[8])))
 }else if(shape.kind==='ball')R=mm(consensus(cam,shape,a,b,data,lifted),a.R)
 else{
  // A box looks the same turned half a circle about any of its axes.
  let least=9
  for(const s of[[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]]){const q=b.R.map((v,i)=>v*s[i%3]),d=norm(log(mm(q,transpose(a.R))));if(d<least){least=d;R=q}}
 }
 const got=refine(cam,shape,{R,t:b.t},{rim:data.rim,dots},dots.length?[8,3]:[4],8)
 const turn=shape.kind==='ball'?0:norm(log(mm(got.R,transpose(a.R)))),jump=norm(sub(got.t,a.t))/a.t[2]
 const used=data.rim.length+dots.length
 return {...got,dots:dots.length,step:got.cost/used*data.rim.length+(turn/.25)**2*4+(jump/.08)**2*4}
}
// Dynamic programming over the candidates of each frame, for one run of consecutive measured frames.
function chain(cam,shape,frames,cands,from,to){
 let states=cands[from].map(p=>({pose:p,total:p.cost,path:null}))
 for(let i=from+1;i<=to;i++){
  const next=[]
  for(const b of cands[i]){
   let top
   for(const s of states){const p=carry(cam,shape,s.pose,frames[i-1],frames[i],b),total=s.total+p.step;if(!top||total<top.total)top={pose:p,total,path:s}}
   next.push(top)
  }
  states=next.sort((a,b)=>a.total-b.total).slice(0,4)
 }
 let s=states.reduce((a,b)=>b.total<a.total?b:a)
 const out=[]
 for(let i=to;i>=from;i--,s=s.path)out[i]=s.pose
 return out
}
// Texture points seen in at least two consecutive frames, cut in pieces of at most LONG frames.
const LONG=30
function tracks(cam,shape,frames,poses){
 const open=new Map(),all=[]
 frames.forEach((f,i)=>{
  if(!f||!poses[i])return
  for(const [id,u,v] of f.points){
   let t=open.get(id)
   if(!t||t.obs[t.obs.length-1].i!==i-1||t.obs.length>=LONG){t={obs:[]};open.set(id,t);all.push(t)}
   t.obs.push({i,u,v})
  }
 })
 return all.filter(t=>{
  if(t.obs.length<3)return false
  // Start from the sighting that faces the camera best.
  let top=-1
  for(const o of t.obs){
   const P=poses[o.i],X=shape.lift(tv(P.R,times(P.t,-1)),tv(P.R,ray(cam,o.u,o.v)))
   if(!X)continue
   const face=-dot(mv(P.R,shape.normal(X)),unit(add(mv(P.R,X),P.t)))
   if(face>top){top=face;t.X=X}
  }
  return top>.2
 })
}
// All poses and all surface points together. Smoothness only ties neighbours that are both measured.
function bundle(cam,shape,frames,poses,list,cut,rounds,smooth){
 const index=[],at=[]
 poses.forEach((p,i)=>{if(p){at[i]=index.length;index.push(i)}})
 const n=index.length*6,m=6*LONG+5,w=m+1
 const terms=(P,X,H)=>{
  // H = {A,g,tracks:[{V,h,W}]} or null for the cost alone.
  let cost=0
  index.forEach((i,k)=>{
   const block=H&&new Float64Array(36),g=H&&new Float64Array(6)
   cost+=normal(cam,shape,P[k],{rim:frames[i].rim,soft:frames[i].soft},cut,block,g)
   if(H)for(let a=0;a<6;a++){H.g[6*k+a]+=g[a];for(let b=0;b<=a;b++)H.A[(6*k+a)*w+a-b]+=block[a*6+b]}
  })
  list.forEach((t,j)=>{
   const E=H&&basis(shape.normal(X[j])),V=H&&[0,0,0],h=H&&[0,0],W=H&&[]
   for(const o of t.obs){
    const k=at[o.i],q=mv(P[k].R,X[j]),p=add(q,P[k].t),uv=project(cam,p),r=[uv[0]-o.u,uv[1]-o.v],size=Math.hypot(...r)/DOT
    cost+=rho(size,cut)
    if(!H)continue
    const J=jacobian(cam,p,P[k].t),s=weight(size,cut)/(DOT*DOT),k3=cam.f/p[2]
    const Je=E.map(e=>mv(P[k].R,e)).map(e=>[k3*(e[0]-p[0]/p[2]*e[2]),k3*(e[1]-p[1]/p[2]*e[2])])
    const Wk=new Float64Array(12)
    for(let c=0;c<2;c++){
     for(let a=0;a<6;a++){
      H.g[6*k+a]-=s*J[c][a]*r[c]
      for(let b=0;b<=a;b++)H.A[(6*k+a)*w+a-b]+=s*J[c][a]*J[c][b]
      Wk[2*a]+=s*J[c][a]*Je[0][c];Wk[2*a+1]+=s*J[c][a]*Je[1][c]
     }
     V[0]+=s*Je[0][c]*Je[0][c];V[1]+=s*Je[0][c]*Je[1][c];V[2]+=s*Je[1][c]*Je[1][c]
     h[0]-=s*Je[0][c]*r[c];h[1]-=s*Je[1][c]*r[c]
    }
    W.push({k,W:Wk})
   }
   if(H)H.tracks.push({E,V,h,W})
  })
  // Second differences of position and turn: jitter costs, steady motion does not.
  for(let k=1;k<index.length-1;k++){
   if(index[k+1]-index[k-1]!==2)continue
   const a=P[k-1],b=P[k],c=P[k+1],z=b.t[2]
   const parts=[[3,sub(add(a.t,c.t),times(b.t,2)),smooth.move*z]]
   if(shape.kind!=='ball')parts.push([0,add(log(mm(a.R,transpose(b.R))),log(mm(c.R,transpose(b.R)))),smooth.turn])
   for(const [off,r,sigma] of parts)for(let d=0;d<3;d++){
    const e=r[d]/sigma
    cost+=e*e
    if(!H)continue
    const vars=[[6*(k-1)+off+d,1/sigma],[6*k+off+d,-2/sigma],[6*(k+1)+off+d,1/sigma]]
    for(const [i,ji] of vars){H.g[i]-=ji*e;for(const [j,jj] of vars)if(j<=i)H.A[i*w+i-j]+=ji*jj}
   }
  }
  return cost
 }
 let P=index.map(i=>poses[i]),X=list.map(t=>t.X),cost=terms(P,X),lambda=1e-4
 for(let it=0;it<rounds;it++){
  const H={A:new Float64Array(n*w),g:new Float64Array(n),tracks:[]}
  terms(P,X,H)
  for(let i=0;i<n;i++)H.A[i*w]+=lambda*H.A[i*w]+1e-6
  // Schur complement: every track is two unknowns that only touch the frames which saw it.
  for(const t of H.tracks){
   const a=t.V[0]*(1+lambda)+1e-6,b=t.V[1],c=t.V[2]*(1+lambda)+1e-6,det=a*c-b*b
   t.I=[c/det,-b/det,a/det]
   for(const p of t.W){
    const Y=p.Y=new Float64Array(12)
    for(let r=0;r<6;r++){Y[2*r]=p.W[2*r]*t.I[0]+p.W[2*r+1]*t.I[1];Y[2*r+1]=p.W[2*r]*t.I[1]+p.W[2*r+1]*t.I[2]
     H.g[6*p.k+r]-=Y[2*r]*t.h[0]+Y[2*r+1]*t.h[1]}
   }
   for(const p of t.W)for(const q of t.W){
    if(q.k>p.k)continue
    for(let r=0;r<6;r++){
     const i=6*p.k+r,y0=p.Y[2*r],y1=p.Y[2*r+1],top=q.k===p.k?r:5
     for(let s=0;s<=top;s++)H.A[i*w+i-(6*q.k+s)]-=y0*q.W[2*s]+y1*q.W[2*s+1]
    }
   }
  }
  const x=solve(H.A,H.g,n,m),P2=P.map((p,k)=>move(p,x.subarray(6*k,6*k+6)))
  const X2=H.tracks.map((t,j)=>{
   const h=[t.h[0],t.h[1]]
   for(const p of t.W)for(let r=0;r<6;r++){h[0]-=p.W[2*r]*x[6*p.k+r];h[1]-=p.W[2*r+1]*x[6*p.k+r]}
   const d=[t.I[0]*h[0]+t.I[1]*h[1],t.I[1]*h[0]+t.I[2]*h[1]]
   return shape.snap(add(X[j],add(times(t.E[0],d[0]),times(t.E[1],d[1]))))
  })
  const c=terms(P2,X2)
  if(c<cost){const small=cost-c<3e-4*cost;P=P2;X=X2;cost=c;lambda*=.3;if(small)break}else lambda*=10
 }
 const out=Array(poses.length).fill(null)
 index.forEach((i,k)=>out[i]=P[k])
 list.forEach((t,j)=>t.X=X[j])
 return out
}
// Proportions that explain the outlines best over a sample of frames, held near the usual ones.
function proportions(cam,frames,make,start,prior,free){
 const some=frames.map((f,i)=>f&&i).filter(i=>i!==null&&i!==false)
 const sample=some.filter((_,k)=>k%Math.max(1,some.length/14|0)===0)
 // A silhouette only tells proportions once its pose is good: each value restarts from the best poses.
 let params=start.slice()
 const seeds=sample.map(i=>distinct(make(params),starts(cam,make(params),frames[i].rim),3))
 const cost=p=>{
  const shape=make(p)
  let sum=0
  sample.forEach((i,k)=>{sum+=Math.min(400,...seeds[k].map(s=>refine(cam,shape,s,{rim:frames[i].rim},[4,2],5).cost))})
  return sum+prior.reduce((s,{mean,sigma},j)=>s+(Math.log(p[j]/mean)/sigma)**2*6,0)
 }
 let best=cost(params)
 for(let step=free;step>.015;step/=2)for(let j=0;j<params.length;j++){
  for(let moved=0;moved<6;moved++){
   let found=false
   for(const k of[1+step,1/(1+step)]){const p=params.slice();p[j]*=k;const c=cost(p);if(c<best){best=c;params=p;found=true;break}}
   if(!found)break
  }
 }
 return params
}
module.exports={cylinder,ball,box,basis,project,refine,starts,distinct,chain,tracks,bundle,proportions,moments,exp,log,mm,mv,tv,transpose,square,unit,norm,sub,add,times,dot,cross,ray,yaw,axisGap}
