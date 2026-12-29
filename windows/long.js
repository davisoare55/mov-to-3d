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
// Rotation vector of a rotation matrix, the inverse of turn().
function twist(R){
 const a=Math.acos(Math.max(-1,Math.min(1,(R[0]+R[4]+R[8]-1)/2))),s=a<1e-6?.5:a/(2*Math.sin(a))
 return [s*(R[7]-R[5]),s*(R[2]-R[6]),s*(R[3]-R[1])]
}
// The same solution for a focal length k times longer, around the camera ref: depths grow by k and the
// pan and tilt angles shrink by k. The image barely changes, so adjust() starts close to the new optimum.
function stretch(cams,Xs,ref,k){
 const Rt=[0,1,2].flatMap(r=>[0,1,2].map(c=>ref.R[3*c+r])),deep=X=>{const q=view(ref,X);return [q[0],q[1],k*q[2]]}
 return {cams:cams.map(cam=>{
  if(!cam)return null
  const w=twist(mul(cam.R,Rt)),R=turn([w[0]/k,w[1]/k,w[2]]),C=deep(center(cam))
  return {R,t:[0,1,2].map(r=>-(R[3*r]*C[0]+R[3*r+1]*C[1]+R[3*r+2]*C[2]))}
 }),Xs:Xs.map(deep)}
}
// Mean reprojection cost of adjust().
function misfit(cams,points,{f,cx,cy}){
 let s=0,n=0
 for(const p of points)for(const [c,u,v] of p.o){const q=view(cams[c],p.X);s+=q[2]>1e-6?huber(Math.hypot(f*q[0]/q[2]+cx-u,f*q[1]/q[2]+cy-v)):1e4;n++}
 return s/n
}
// The solution stretched to a focal length k times longer and adjusted again with it held fixed.
function refit(cams,free,points,ref,K,k,rounds=40){
 const w=stretch(cams,points.map(p=>p.X),ref,k),L={f:K.f*k,cx:K.cx,cy:K.cy},set=points.map((p,i)=>({X:w.Xs[i],o:p.o}))
 adjust(w.cams,free,set,L,rounds,1e-6)
 return {cost:misfit(w.cams,set,L),cams:w.cams,points:set,f:L.f}
}
// Where the lowest cost is, from the costs one step below, at and one step above the current focal length.
function downhill(low,mid,high){
 const curve=low+high-2*mid
 return Math.max(-2,Math.min(2,curve>0?(low-high)/(2*curve):2*Math.sign(low-high)))
}
// Bundle adjustment with the points eliminated. points: [{X, o:[[camera, u, v]]}].
// The inner loops reuse typed arrays: allocating per observation took most of the tracking time.
function adjust(cams,free,points,{f,cx,cy},rounds,enough=1e-4){
 const slot=new Int32Array(cams.length).fill(-1),n=6*free.length,P=points.length
 free.forEach((c,i)=>{slot[c]=6*i})
 const cost=(cams,Xs)=>{
  let s=0
  for(let i=0;i<P;i++){
   const X=Xs[i],o=points[i].o
   for(let j=0;j<o.length;j++){
    const m=o[j],cam=cams[m[0]],R=cam.R,t=cam.t,z=R[6]*X[0]+R[7]*X[1]+R[8]*X[2]+t[2]
    if(!(z>1e-6)){s+=1e4;continue}
    const du=f*(R[0]*X[0]+R[1]*X[1]+R[2]*X[2]+t[0])/z+cx-m[1],dv=f*(R[3]*X[0]+R[4]*X[1]+R[5]*X[2]+t[1])/z+cy-m[2]
    s+=huber(Math.sqrt(du*du+dv*dv))
   }
  }
  return s
 }
 // Per point: the camera blocks it touches (W: 6 x 3 each), the inverse of its own 3 x 3 block and its gradient.
 const at=new Int32Array(P+1)
 for(let i=0;i<P;i++)at[i+1]=at[i]+points[i].o.length
 const block=new Int32Array(at[P]),used=new Int32Array(P),W=new Float64Array(18*at[P]),I=new Float64Array(6*P),b=new Float64Array(3*P)
 const Ju=new Float64Array(6),Jv=new Float64Array(6),T=new Float64Array(18)
 let Xs=points.map(p=>p.X),best=cost(cams,Xs),damp=1e-3
 for(let round=0;round<rounds;round++){
  const S=Array.from({length:n},()=>new Float64Array(n)),g=new Float64Array(n),diag=new Float64Array(n)
  b.fill(0)
  for(let i=0;i<P;i++){
   const X=Xs[i],o=points[i].o
   let count=0,V0=0,V1=0,V2=0,V3=0,V4=0,V5=0
   for(let j=0;j<o.length;j++){
    const m=o[j],c=m[0],cam=cams[c],R=cam.R,t=cam.t
    const x=R[0]*X[0]+R[1]*X[1]+R[2]*X[2]+t[0],y=R[3]*X[0]+R[4]*X[1]+R[5]*X[2]+t[1],z=R[6]*X[0]+R[7]*X[1]+R[8]*X[2]+t[2]
    if(!(z>1e-6))continue
    const a=f/z,ru=a*x+cx-m[1],rv=a*y+cy-m[2],e=Math.sqrt(ru*ru+rv*rv),w=e<=1?1:1/e,u2=-a*x/z,v2=-a*y/z
    const P0=a*R[0]+u2*R[6],P1=a*R[1]+u2*R[7],P2=a*R[2]+u2*R[8],Q0=a*R[3]+v2*R[6],Q1=a*R[4]+v2*R[7],Q2=a*R[5]+v2*R[8]
    V0+=w*(P0*P0+Q0*Q0);V1+=w*(P0*P1+Q0*Q1);V2+=w*(P0*P2+Q0*Q2);V3+=w*(P1*P1+Q1*Q1);V4+=w*(P1*P2+Q1*Q2);V5+=w*(P2*P2+Q2*Q2)
    b[3*i]-=w*(P0*ru+Q0*rv);b[3*i+1]-=w*(P1*ru+Q1*rv);b[3*i+2]-=w*(P2*ru+Q2*rv)
    const s=slot[c]
    if(s<0)continue
    // Rotation acts on the point before translation.
    const p=x-t[0],q=y-t[1],r=z-t[2]
    Ju[0]=u2*q;Ju[1]=a*r-u2*p;Ju[2]=-a*q;Ju[3]=a;Ju[4]=0;Ju[5]=u2
    Jv[0]=v2*q-a*r;Jv[1]=-v2*p;Jv[2]=a*p;Jv[3]=0;Jv[4]=a;Jv[5]=v2
    const k0=at[i]+count++
    block[k0]=s
    for(let k=0;k<6;k++){
     const row=S[s+k],ju=Ju[k],jv=Jv[k]
     for(let l=0;l<=k;l++)row[s+l]+=w*(ju*Ju[l]+jv*Jv[l])
     g[s+k]-=w*(ju*ru+jv*rv)
     W[18*k0+3*k]=w*(ju*P0+jv*Q0);W[18*k0+3*k+1]=w*(ju*P1+jv*Q1);W[18*k0+3*k+2]=w*(ju*P2+jv*Q2)
    }
   }
   used[i]=count
   const m=1+damp,A=V0*m+1e-9,D=V3*m+1e-9,E=V5*m+1e-9,B=V1,C=V2,G=V4
   const c0=D*E-G*G,c1=C*G-B*E,c2=B*G-C*D,det=A*c0+B*c1+C*c2
   I[6*i]=c0/det;I[6*i+1]=c1/det;I[6*i+2]=c2/det;I[6*i+3]=(A*E-C*C)/det;I[6*i+4]=(B*C-A*G)/det;I[6*i+5]=(A*D-B*B)/det
  }
  for(let i=0;i<n;i++)diag[i]=S[i][i]
  for(let i=0;i<P;i++){
   const first=at[i],end=first+used[i],o=6*i,x=b[3*i],y=b[3*i+1],z=b[3*i+2]
   for(let k0=first;k0<end;k0++){
    const r=block[k0]
    for(let k=0;k<6;k++){
     const u=W[18*k0+3*k],v=W[18*k0+3*k+1],w=W[18*k0+3*k+2]
     const p=I[o]*u+I[o+1]*v+I[o+2]*w,q=I[o+1]*u+I[o+3]*v+I[o+4]*w,s=I[o+2]*u+I[o+4]*v+I[o+5]*w
     T[3*k]=p;T[3*k+1]=q;T[3*k+2]=s
     g[r+k]-=p*x+q*y+s*z
    }
    for(let k1=first;k1<end;k1++){
     const c=block[k1]
     if(c>r)continue
     for(let k=0;k<6;k++){
      const row=S[r+k],p=T[3*k],q=T[3*k+1],s=T[3*k+2],last=c===r?k:5
      for(let l=0;l<=last;l++){const h=18*k1+3*l;row[c+l]-=p*W[h]+q*W[h+1]+s*W[h+2]}
     }
    }
   }
  }
  for(let i=0;i<n;i++)S[i][i]+=damp*diag[i]+1e-9
  const d=solveSym(S,g)
  if(d){
   const trial=cams.slice()
   for(const c of free)trial[c]=moved(cams[c],d,slot[c])
   const next=Xs.map((X,i)=>{
    let x=b[3*i],y=b[3*i+1],z=b[3*i+2]
    for(let k0=at[i];k0<at[i]+used[i];k0++)for(let k=0,h=18*k0;k<6;k++,h+=3){const v=d[block[k0]+k];x-=W[h]*v;y-=W[h+1]*v;z-=W[h+2]*v}
    const o=6*i
    return [X[0]+I[o]*x+I[o+1]*y+I[o+2]*z,X[1]+I[o+1]*x+I[o+3]*y+I[o+4]*z,X[2]+I[o+2]*x+I[o+4]*y+I[o+5]*z]
   })
   const now=cost(trial,next)
   if(now<best){
    const gain=(best-now)/best
    for(const c of free)cams[c]=trial[c]
    Xs=next;best=now;damp=Math.max(1e-7,damp/6)
    if(gain<enough)break
    continue
   }
  }
  damp*=8
  if(damp>1e4)break
 }
 points.forEach((p,i)=>{p.X=Xs[i]})
}
const PER_KEY=350
// fit: the given f is only a starting point, refine it from the shot. The result says if it was measured.
function long(cv,solve,N,tracks,f,cx,cy,fit,perKey=PER_KEY){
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
  if(t.k.every(q=>load[q]>=perKey))return false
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
   const near=good(cam,2)
   return {cam,inliers:near.length,total:obs.length,sum:near.reduce((s,o)=>s+off(cam,o.X,o.uv),0)}
  }finally{ms.forEach(x=>x.delete())}
 }
 let most=0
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
  K.f=f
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
  function refine(free,rounds,enough){
   const set=new Set(free),used=tracks.filter(t=>t.X&&t.k.some(q=>set.has(q))),points=used.map(t=>({X:t.X,o:seen(t).map(q=>[q,...at(t,keys[q])])}))
   adjust(cams,free,points,K,rounds,enough)
   used.forEach((t,i)=>{t.X=points[i].X;if(!points[i].o.every(([q,u,v])=>off(cams[q],t.X,[u,v])<2.5))t.X=null})
  }
  const known=()=>cams.flatMap((c,q)=>c?[q]:[])
  const whole=(rounds,enough)=>refine(known().filter(q=>q!==start.a),rounds,enough)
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
  // Parts smaller than one already built cannot win: skip their focal search.
  const measured=fit&&known().length>most?settle():false
  most=Math.max(most,known().length)
  // Every frame gets its own measurement. A frame without enough agreement stays null.
  const solid=tracks.filter(t=>t.X&&seen(t).length>=3),frames=Array(N).fill(null),ks=known()
  let last=null,apartness=0,agree=0
  for(let i=keys[ks[0]];i<=keys[ks.at(-1)];i++){
   const q=ks.reduce((b,k)=>Math.abs(keys[k]-i)<Math.abs(keys[b]-i)?k:b)
   const r=pose(solid.filter(t=>has(t,i)).map(t=>({X:t.X,uv:at(t,i)})),last??cams[q])
   last=r&&r.inliers>=12&&r.inliers>=.4*r.total?r.cam:null
   if(last){frames[i]={...last,inliers:r.inliers};apartness+=r.sum;agree+=r.inliers}
  }
  // How well the keyframes are explained, comparable between focal lengths.
  let sum=0,total=0
  for(const t of tracks)for(const q of seen(t)){total++;sum+=t.X?Math.min(off(cams[q],t.X,at(t,keys[q])),2)**2:4}
  // Mean distance, in grid pixels, between the agreeing points and where the camera puts them.
  return {frames,error:agree?apartness/agree:undefined,solid,count:frames.filter(Boolean).length,range:[ks[0],ks.at(-1)],f:K.f,measured,score:{cost:sum/total,cover:ks.length/M}}
  // Moves the focal length to where the reprojection cost is lowest. Each trial starts from the solution
  // stretched to that length. The usual value stays when the cost cannot tell them clearly apart.
  function settle(){
   const usual=cams.slice(),points=tracks.map(t=>t.X),ref=()=>cams[known()[known().length>>1]],STEP=1.05
   // A spread of the points is enough to compare focal lengths. Fewer points and rounds in quick solutions.
   const quick=perKey<PER_KEY,most=quick?400:900,rounds=quick?25:40
   const trial=k=>{
    const all=tracks.filter(t=>t.X),used=all.filter((_,i)=>i%Math.ceil(all.length/most)===0)
    return refit(cams,known().slice(1),used.map(t=>({X:t.X,o:seen(t).map(q=>[q,...at(t,keys[q])])})),ref(),K,k,rounds)
   }
   for(let i=0;i<10;i++){
    const move=downhill(trial(1/STEP).cost,trial(1).cost,trial(STEP).cost),k=STEP**move
    if(Math.abs(move)<.1||K.f*k<.8*Math.max(cx,cy)||K.f*k>4.8*Math.max(cx,cy))break
    const w=stretch(cams,tracks.map(t=>t.X??[0,0,1]),ref(),k)
    w.cams.forEach((c,q)=>{cams[q]=c})
    tracks.forEach((t,j)=>{if(t.X)t.X=w.Xs[j]})
    K.f*=k
    for(const rounds of [10,8]){whole(rounds);tracks.forEach(t=>{if(!t.X)locate(t)})}
   }
   const here=trial(1),rise=Math.min(trial(1/1.1).cost,trial(1.1).cost)/here.cost-1
   // Deviation of log f if each point is one independent measurement.
   const spread=Math.log(1.1)/Math.sqrt(here.points.length*Math.max(rise,1e-9))
   const away=Math.abs(Math.log(K.f/(1.8*Math.max(cx,cy))))
   if(rise>.03&&away>Math.max(.04,3*spread)){
    for(let i=0;i<2;i++){whole(40,1e-6);tracks.forEach(t=>{if(!t.X)locate(t)})}
    return true
   }
   usual.forEach((c,q)=>{cams[q]=c});tracks.forEach((t,j)=>{t.X=points[j]});K.f=f
   return false
  }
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
 return {f:best.f,measured:best.measured,score:best.score,error:best.error,frames,cloud:local.map(({X})=>X.map(v=>v*scale)),seen:local.map(({t})=>[t.s,t.s+t.p.length-1])}
}
// Focal length in pixels that best explains the shot, searched between 0.45 and 2.2 times the longer side.
// measured is false when clearly different focal lengths explain it about equally well: then 0.9 is assumed.
function focal(cx,cy,probe){
 const STEP=1.35,seen=new Map()
 // k counts steps of 35% away from the usual 0.9.
 const cost=k=>{if(!seen.has(k)){const p=probe(.9*STEP**k);seen.set(k,p?{cost:p.cost,cover:p.cover}:{cost:4,cover:0})}return seen.get(k).cost}
 const best=()=>[...seen.keys()].reduce((a,b)=>seen.get(b).cost<seen.get(a).cost?b:a)
 for(const k of [0,-1,1])cost(k)
 const usual={f:.9*2*Math.max(cx,cy),measured:false,seen}
 // The usual value clearly wins: nothing to search.
 if(Math.min(cost(-1),cost(1))>1.1*cost(0))return usual
 for(;;){const k=best();if(k===Math.min(...seen.keys())&&k>-2)cost(k-1);else if(k===Math.max(...seen.keys())&&k<3)cost(k+1);else break}
 let k=best()
 cost(k-.5);cost(k+.5);k=best()
 cost(k-1);cost(k+1);k=best()
 // Only reconstructions of about the same stretch of the shot can be compared.
 const cover=seen.get(k).cover,fair=j=>seen.get(j).cover>=.9*cover
 const near=d=>[...seen.keys()].filter(j=>(j-k)*d>=.99&&fair(j)).sort((a,b)=>(a-b)*d)[0]
 const low=near(-1),high=near(1),min=cost(k)
 const measured=low!==undefined&&high!==undefined&&cover>=.3&&Math.min(cost(low),cost(high))>Math.max(1.1*min,min+.05)
 if(!measured)return usual
 // Parabola through the best value and its closest neighbors on both sides.
 const [a,b]=[-1,1].map(d=>[...seen.keys()].filter(j=>(j-k)*d>0&&fair(j)).sort((x,y)=>(x-y)*d)[0])
 const u=(a-k),v=(b-k),p=(cost(a)-min)/u,q=(cost(b)-min)/v,curve=(q-p)/(v-u),shift=curve>0?(p-curve*u)/(-2*curve):0
 const times=STEP**(k+Math.max(u/2,Math.min(v/2,shift)))
 // The search is only good to a few percent: a value this close to the usual one is not a measurement.
 return Math.abs(Math.log(times))<Math.log(1.1)?usual:{f:.9*times*2*Math.max(cx,cy),measured:true,seen}
}
if(typeof module!=='undefined')module.exports={long,adjust,focal,stretch,refit,downhill,turn,mul,solveSym}
