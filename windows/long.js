// Incremental reconstruction for shots where no feature stays visible from start to end.
// Tracks are {s, p}: first frame and one [u, v] per consecutive frame. Poses map world to camera.
const mul=(A,B)=>[0,1,2].flatMap(r=>[0,1,2].map(c=>A[3*r]*B[c]+A[3*r+1]*B[3+c]+A[3*r+2]*B[6+c]))
const view=({R,t},X)=>[R[0]*X[0]+R[1]*X[1]+R[2]*X[2]+t[0],R[3]*X[0]+R[4]*X[1]+R[5]*X[2]+t[1],R[6]*X[0]+R[7]*X[1]+R[8]*X[2]+t[2]]
const center=({R,t})=>[0,1,2].map(k=>-(R[k]*t[0]+R[3+k]*t[1]+R[6+k]*t[2]))
const median=a=>a.length?a.slice().sort((x,y)=>x-y)[a.length>>1]:0
function turn(w){
 const a=Math.hypot(...w),s=a<1e-9?1:Math.sin(a)/a,c=a<1e-9?.5:(1-Math.cos(a))/(a*a),[x,y,z]=w
 return [1-c*(y*y+z*z),c*x*y-s*z,c*x*z+s*y,c*x*y+s*z,1-c*(x*x+z*z),c*y*z-s*x,c*x*z-s*y,c*y*z+s*x,1-c*(x*x+y*y)]
}
const moved=(cam,d,o=0)=>({R:mul(turn([d[o],d[o+1],d[o+2]]),cam.R),t:[0,1,2].map(k=>{const M=turn([d[o],d[o+1],d[o+2]]);return M[3*k]*cam.t[0]+M[3*k+1]*cam.t[1]+M[3*k+2]*cam.t[2]+d[o+3+k]})})
// Lower envelope Cholesky, in place. Short tracks keep the camera matrix banded.
function solveSym(S,b){
 const n=b.length,first=S.map((row,i)=>{let j=0;while(j<i&&row[j]===0)j++;return j}),x=Float64Array.from(b)
 for(let i=0;i<n;i++){
  const A=S[i]
  for(let j=first[i];j<=i;j++){
   const B=S[j];let v=A[j]
   for(let k=Math.max(first[i],first[j]);k<j;k++)v-=A[k]*B[k]
   if(i===j){if(!(v>1e-14))return null;A[i]=Math.sqrt(v)}else A[j]=v/B[j]
  }
 }
 for(let i=0;i<n;i++){for(let k=first[i];k<i;k++)x[i]-=S[i][k]*x[k];x[i]/=S[i][i]}
 for(let i=n-1;i>=0;i--){x[i]/=S[i][i];for(let k=first[i];k<i;k++)x[k]-=S[i][k]*x[i]}
 return x
}
const huber=e=>e<=1?e*e:2*e-1
// Bundle adjustment with the points eliminated. points: [{X, o:[[camera, u, v]]}]. 
function adjust(cams,free,points,{f,cx,cy},rounds){
 const slot=new Map(free.map((c,i)=>[c,6*i])),n=6*free.length
 const cost=(cams,Xs)=>{let s=0;for(let i=0;i<points.length;i++)for(const [c,u,v] of points[i].o){const q=view(cams[c],Xs[i]);s+=q[2]>1e-6?huber(Math.hypot(f*q[0]/q[2]+cx-u,f*q[1]/q[2]+cy-v)):1e4}return s}
 let Xs=points.map(p=>p.X),best=cost(cams,Xs),damp=1e-3
 for(let round=0;round<rounds;round++){
  const S=Array.from({length:n},()=>new Float64Array(n)),g=new Float64Array(n),diag=new Float64Array(n),keep=[]
  for(let i=0;i<points.length;i++){
   const X=Xs[i],V=[0,0,0,0,0,0],b=[0,0,0],cols=[],W=[]
   for(const [c,u,v] of points[i].o){
    const cam=cams[c],R=cam.R,q=view(cam,X),z=q[2]
    if(!(z>1e-6))continue
    const a=f/z,ru=a*q[0]+cx-u,rv=a*q[1]+cy-v,e=Math.hypot(ru,rv),w=e<=1?1:1/e
    const du=[a,0,-a*q[0]/z],dv=[0,a,-a*q[1]/z]
    const Pu=[0,1,2].map(k=>du[0]*R[k]+du[2]*R[6+k]),Pv=[0,1,2].map(k=>dv[1]*R[3+k]+dv[2]*R[6+k])
    V[0]+=w*(Pu[0]*Pu[0]+Pv[0]*Pv[0]);V[1]+=w*(Pu[0]*Pu[1]+Pv[0]*Pv[1]);V[2]+=w*(Pu[0]*Pu[2]+Pv[0]*Pv[2])
    V[3]+=w*(Pu[1]*Pu[1]+Pv[1]*Pv[1]);V[4]+=w*(Pu[1]*Pu[2]+Pv[1]*Pv[2]);V[5]+=w*(Pu[2]*Pu[2]+Pv[2]*Pv[2])
    for(let k=0;k<3;k++)b[k]-=w*(Pu[k]*ru+Pv[k]*rv)
    const s=slot.get(c)
    if(s===undefined)continue
    // Rotation acts on the point before translation.
    const p=[q[0]-cam.t[0],q[1]-cam.t[1],q[2]-cam.t[2]]
    const Ju=[du[2]*p[1],du[0]*p[2]-du[2]*p[0],-du[0]*p[1],...du],Jv=[dv[2]*p[1]-dv[1]*p[2],-dv[2]*p[0],dv[1]*p[0],...dv]
    for(let r=0;r<6;r++){
     const row=S[s+r]
     for(let k=0;k<=r;k++)row[s+k]+=w*(Ju[r]*Ju[k]+Jv[r]*Jv[k])
     g[s+r]-=w*(Ju[r]*ru+Jv[r]*rv)
     cols.push(s+r);W.push([0,1,2].map(k=>w*(Ju[r]*Pu[k]+Jv[r]*Pv[k])))
    }
   }
   const m=1+damp,A=V[0]*m+1e-9,D=V[3]*m+1e-9,E=V[5]*m+1e-9,[,B,C,,G]=V
   const c0=D*E-G*G,c1=C*G-B*E,c2=B*G-C*D,det=A*c0+B*c1+C*c2,I=[c0/det,c1/det,c2/det,(A*E-C*C)/det,(B*C-A*G)/det,(A*D-B*B)/det]
   const by=([x,y,z])=>[I[0]*x+I[1]*y+I[2]*z,I[1]*x+I[3]*y+I[4]*z,I[2]*x+I[4]*y+I[5]*z]
   keep.push({cols,W,by,b})
  }
  for(let i=0;i<n;i++)diag[i]=S[i][i]
  for(const {cols,W,by,b} of keep)for(let i=0;i<cols.length;i++){
   const T=by(W[i]),r=cols[i]
   g[r]-=T[0]*b[0]+T[1]*b[1]+T[2]*b[2]
   for(let j=0;j<cols.length;j++)if(cols[j]<=r){const w=W[j];S[r][cols[j]]-=T[0]*w[0]+T[1]*w[1]+T[2]*w[2]}
  }
  for(let i=0;i<n;i++)S[i][i]+=damp*diag[i]+1e-9
  const d=solveSym(S,g)
  if(d){
   const trial=cams.slice()
   for(const [c,s] of slot)trial[c]=moved(cams[c],d,s)
   const next=Xs.map((X,i)=>{const {cols,W,by,b}=keep[i],r=b.slice();cols.forEach((c,j)=>{for(let k=0;k<3;k++)r[k]-=W[j][k]*d[c]});const e=by(r);return [X[0]+e[0],X[1]+e[1],X[2]+e[2]]})
   const now=cost(trial,next)
   if(now<best){
    const gain=(best-now)/best
    for(const c of slot.keys())cams[c]=trial[c]
    Xs=next;best=now;damp=Math.max(1e-7,damp/6)
    if(gain<1e-4)break
    continue
   }
  }
  damp*=8
  if(damp>1e4)break
 }
 points.forEach((p,i)=>{p.X=Xs[i]})
}
const PER_KEY=350
function long(cv,solve,N,tracks,f,cx,cy){
 tracks=tracks.filter(t=>t.p.length>=5)
 const at=(t,i)=>t.p[i-t.s],has=(t,i)=>i>=t.s&&i<t.s+t.p.length
 const K={f,cx,cy},off=(cam,X,[u,v])=>{const q=view(cam,X);return q[2]>1e-6?Math.hypot(K.f*q[0]/q[2]+cx-u,K.f*q[1]/q[2]+cy-v):Infinity}
 let seed=22
 const random=n=>Math.floor((seed=(1664525*seed+1013904223)>>>0)/4294967296*n)
 // Keyframes: enough image motion, enough new tracks, or a dozen frames.
 const keys=[0],step=Math.max(cx,cy)/20
 for(let i=1;i<N;i++){
  const k=keys.at(-1),old=tracks.filter(t=>has(t,k)),both=old.filter(t=>has(t,i))
  if(i-k>=12||both.length<.7*old.length||median(both.map(t=>Math.hypot(at(t,i)[0]-at(t,k)[0],at(t,i)[1]-at(t,k)[1])))>step)keys.push(i)
 }
 if(keys.at(-1)!==N-1)keys.push(N-1)
 const M=keys.length,load=Array(M).fill(0)
 for(const t of tracks){t.k=[];keys.forEach((i,q)=>{if(has(t,i))t.k.push(q)})}
 // The longest tracks carry the geometry. Enough of them per keyframe keeps the solver fast.
 tracks=tracks.filter(t=>t.k.length>1).sort((a,b)=>b.k.length-a.k.length||a.s-b.s).filter(t=>{
  if(t.k.every(q=>load[q]>=PER_KEY))return false
  t.k.forEach(q=>load[q]++);return true
 })
 const inKey=keys.map(i=>tracks.filter(t=>has(t,i)))
 function pose(obs,guess){
  if(obs.length<12)return null
  const ms=[],m=(...a)=>{const x=a.length?cv.matFromArray(...a):new cv.Mat();ms.push(x);return x}
  try{
   const r=m(),t=m(),R=m(),inside=m()
   const good=(c,e)=>obs.filter(o=>off(c,o.X,o.uv)<e)
   // A nearby pose that already explains most points makes the slow search unnecessary.
   let cam=guess&&good(guess,6).length>.6*obs.length?guess:null
   if(!cam&&cv.solvePnPRansac(m(obs.length,1,cv.CV_32FC3,obs.flatMap(o=>o.X)),m(obs.length,1,cv.CV_32FC2,obs.flatMap(o=>o.uv)),m(3,3,cv.CV_64F,[K.f,0,cx,0,K.f,cy,0,0,1]),m(),r,t,false,200,2.5,.999,inside)&&inside.rows>=8){
    cv.Rodrigues(r,R);cam={R:Array.from(R.data64F),t:Array.from(t.data64F)}
   }
   if(guess&&(!cam||good(guess,4).length>good(cam,4).length))cam=guess
   if(!cam)return null
   for(const e of good(cam,6).length>.6*obs.length?[6,3,2]:[30,12,6,3,2]){
    const set=good(cam,e)
    if(set.length<8)return null
    for(let round=0;round<6;round++){
     const A=Array.from({length:6},()=>new Float64Array(6)),b=new Float64Array(6)
     for(const {X,uv} of set){
      const q=view(cam,X),z=q[2],a=K.f/z,ru=a*q[0]+cx-uv[0],rv=a*q[1]+cy-uv[1],e=Math.hypot(ru,rv),w=e<=1?1:1/e
      const p=[q[0]-cam.t[0],q[1]-cam.t[1],q[2]-cam.t[2]],c=-a*q[0]/z,d=-a*q[1]/z
      const Ju=[c*p[1],a*p[2]-c*p[0],-a*p[1],a,0,c],Jv=[d*p[1]-a*p[2],-d*p[0],a*p[0],0,a,d]
      for(let r=0;r<6;r++){for(let k=0;k<=r;k++)A[r][k]+=w*(Ju[r]*Ju[k]+Jv[r]*Jv[k]);b[r]-=w*(Ju[r]*ru+Jv[r]*rv)}
     }
     for(let k=0;k<6;k++)A[k][k]*=1+1e-6
     const d=solveSym(A,b)
     if(!d)return null
     cam=moved(cam,d)
     if(Math.hypot(...d)<1e-7)break
    }
   }
   return {cam,inliers:good(cam,2).length,total:obs.length}
  }finally{ms.forEach(x=>x.delete())}
 }
 function build(allowed){
  // Start from the pair of keyframes with the most reliable depth.
  let start=null
  const tries=[]
  for(let a=0;a<M;a++)if(allowed(a))for(let b=Math.min(M-1,a+10);b>a;b--){
   const both=inKey[a].filter(t=>has(t,keys[b]))
   if(!allowed(b)||both.length<40||both.length<.4*inKey[a].length)continue
   if(median(both.map(t=>Math.hypot(at(t,keys[b])[0]-at(t,keys[a])[0],at(t,keys[b])[1]-at(t,keys[a])[1])))>=step*1.2)tries.push({a,b,both})
   break
  }
  const every=Math.max(1,Math.ceil(tries.length/24))
  for(let i=0;i<tries.length;i+=every){
   const {a,b,both}=tries[i],pairs=both.map(t=>[...at(t,keys[a]),...at(t,keys[b])])
   let keep=[],fit
   for(let j=0;j<250||j<2500&&keep.length<.5*pairs.length;j++){
    const pick=new Set();while(pick.size<8)pick.add(random(pairs.length))
    let s;try{s=solve([...pick].map(k=>pairs[k]),K.f,cx,cy)}catch{continue}
    const [x,y,z]=s.t,inside=[]
    pairs.forEach(([u,v,p,q],k)=>{
     const [A,B,C]=s.R.map(r=>r[0]*(u-cx)/K.f+r[1]*(v-cy)/K.f+r[2]),l=y*C-z*B,m=z*A-x*C,n=x*B-y*A
     if(Math.abs(l*(p-cx)+m*(q-cy)+n*K.f)<Math.hypot(l,m))inside.push(k)
    })
    if(inside.length>keep.length){keep=inside;fit=s}
   }
   if(keep.length<30||keep.length<.4*pairs.length)continue
   try{fit=solve(keep.map(k=>pairs[k]),K.f,cx,cy,fit)}catch{continue}
   const angles=fit.points.filter(Boolean).map(({X})=>{const d=X.map((v,k)=>v-fit.C[k]);return Math.acos(Math.min(1,(X[0]*d[0]+X[1]*d[1]+X[2]*d[2])/Math.hypot(...X)/Math.hypot(...d)))*57.3})
   const angle=median(angles),score=angles.length*Math.min(angle,6)
   if(angles.length>=30&&angle>1&&(!start||score>start.score))start={score,a,b,fit}
  }
  if(!start)return null
  const cams=Array(M).fill(null)
  tracks.forEach(t=>{t.X=null})
  cams[start.a]={R:[1,0,0,0,1,0,0,0,1],t:[0,0,0]};cams[start.b]={R:start.fit.R.flat(),t:start.fit.t}
  const seen=t=>t.k.filter(q=>cams[q])
  function locate(t){
   const ks=seen(t);if(ks.length<2)return
   const a=cams[ks[0]],b=cams[ks.at(-1)],A=center(a),B=center(b)
   const ray=(c,[u,v])=>{const d=[(u-cx)/K.f,(v-cy)/K.f,1],l=Math.hypot(...d);return [0,1,2].map(k=>(c.R[k]*d[0]+c.R[3+k]*d[1]+c.R[6+k]*d[2])/l)}
   const x=ray(a,at(t,keys[ks[0]])),y=ray(b,at(t,keys[ks.at(-1)])),d=x[0]*y[0]+x[1]*y[1]+x[2]*y[2]
   if(1-d*d<4e-4)return
   const C=B.map((v,k)=>v-A[k]),cxr=C[0]*x[0]+C[1]*x[1]+C[2]*x[2],cy2=C[0]*y[0]+C[1]*y[1]+C[2]*y[2],m=(cxr-d*cy2)/(1-d*d),n=m*d-cy2
   if(!(m>0&&n>0))return
   const p={X:[0,1,2].map(k=>(A[k]+m*x[k]+B[k]+n*y[k])/2),o:ks.map(q=>[q,...at(t,keys[q])])}
   if(ks.length>2)adjust(cams,[],[p],K,5)
   if(p.o.every(([q,u,v])=>off(cams[q],p.X,[u,v])<2))t.X=p.X
  }
  function refine(free,rounds){
   const set=new Set(free),used=tracks.filter(t=>t.X&&t.k.some(q=>set.has(q))),points=used.map(t=>({X:t.X,o:seen(t).map(q=>[q,...at(t,keys[q])])}))
   adjust(cams,free,points,K,rounds)
   used.forEach((t,i)=>{t.X=points[i].X;if(!points[i].o.every(([q,u,v])=>off(cams[q],t.X,[u,v])<2.5))t.X=null})
  }
  const known=()=>cams.flatMap((c,q)=>c?[q]:[])
  const whole=rounds=>refine(known().filter(q=>q!==start.a),rounds)
  tracks.forEach(locate);whole(15)
  let done=0
  for(const dead=new Set();;){
   const ks=known(),next=keys.map((_,q)=>[q,ks.reduce((b,k)=>Math.abs(k-q)<Math.abs(b-q)?k:b)]).filter(([q,near])=>!cams[q]&&Math.abs(q-near)<=3&&allowed(q)&&!dead.has(q))
    .map(([q,near])=>({q,near,obs:inKey[q].filter(t=>t.X).map(t=>({X:t.X,uv:at(t,keys[q])}))})).sort((x,y)=>Math.abs(x.q-x.near)-Math.abs(y.q-y.near)||y.obs.length-x.obs.length)[0]
   if(!next)break
   const r=pose(next.obs,cams[next.near])
   if(!r||r.inliers<15||r.inliers<.4*r.total){dead.add(next.q);continue}
   cams[next.q]=r.cam;dead.clear()
   inKey[next.q].forEach(t=>{if(!t.X)locate(t)})
   refine(known().filter(q=>q!==start.a&&Math.abs(q-next.q)<7),5)
   if(++done%12===0)whole(5)
  }
  for(let i=0;i<3;i++){tracks.forEach(t=>{if(!t.X)locate(t)});whole(12)}
  // Every frame gets its own measurement. A frame without enough agreement stays null.
  const solid=tracks.filter(t=>t.X&&seen(t).length>=3),frames=Array(N).fill(null),ks=known()
  let last=null
  for(let i=keys[ks[0]];i<=keys[ks.at(-1)];i++){
   const q=ks.reduce((b,k)=>Math.abs(keys[k]-i)<Math.abs(keys[b]-i)?k:b)
   const r=pose(solid.filter(t=>has(t,i)).map(t=>({X:t.X,uv:at(t,i)})),last??cams[q])
   last=r&&r.inliers>=12&&r.inliers>=.4*r.total?r.cam:null
   if(last)frames[i]={...last,inliers:r.inliers}
  }
  return {frames,solid,count:frames.filter(Boolean).length,range:[ks[0],ks.at(-1)]}
 }
 // A cut or a lost stretch splits the shot. Keep the longest part: the others have an unrelated scale.
 let best=null
 const used=new Set()
 for(let i=0;i<4;i++){
  const part=build(q=>!used.has(q))
  if(!part)break
  if(!best||part.count>best.count)best={...part,points:part.solid.map(t=>({t,X:t.X}))}
  for(let q=part.range[0];q<=part.range[1];q++)used.add(q)
  if(M-used.size<4)break
 }
 if(!best||best.count<5)return null
 // First measured camera at the origin, median depth 3.
 const base=best.frames.findIndex(Boolean),B=best.frames[base],O=center(B)
 const local=best.points.map(({t,X})=>({t,X:view(B,X)})),scale=3/(median(local.filter(({t})=>has(t,base)).map(({X})=>X[2]))||1)
 const Bt=[0,1,2].flatMap(r=>[0,1,2].map(c=>B.R[3*c+r]))
 const frames=best.frames.map(p=>{
  if(!p)return null
  const C=center(p).map((v,k)=>v-O[k])
  return {C:[0,1,2].map(k=>scale*(B.R[3*k]*C[0]+B.R[3*k+1]*C[1]+B.R[3*k+2]*C[2])),R:mul(p.R,Bt),inliers:p.inliers}
 })
 return {f,frames,cloud:local.map(({X})=>X.map(v=>v*scale)),seen:local.map(({t})=>[t.s,t.s+t.p.length-1])}
}
if(typeof module!=='undefined')module.exports={long,adjust}
