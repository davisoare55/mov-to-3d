// Two calibrated views. R maps world to camera 2. Scale: unit camera baseline.
function solvePair(pairs, f, cx, cy, pose) {
  if (![f,cx,cy].every(Number.isFinite)||f<=0||pairs.length<8||pairs.length>2000)
    throw Error('invalid calibration or track count')
  const dot=(a,b)=>a.reduce((v,x,i)=>v+x*b[i],0)
  const add=(a,b,s=1)=>a.map((x,i)=>x+s*b[i])
  const scale=(a,k)=>a.map(x=>k*x)
  const unit=a=>scale(a,1/Math.sqrt(dot(a,a)))
  const cross=([a,b,c],[x,y,z])=>[b*z-c*y,c*x-a*z,a*y-b*x]
  const T=A=>A[0].map((_,i)=>A.map(row=>row[i]))
  const mv=(A,x)=>A.map(row=>dot(row,x))
  // One-sided Jacobi SVD, ordered from largest to smallest singular value.
  function svd(A){
    const B=T(A), V=B.map((_,i)=>B.map((_,j)=>Number(i===j)))
    for(let sweep=0;sweep<80;sweep++){
      let changed=false
      for(let i=0;i<B.length;i++)for(let j=i+1;j<B.length;j++){
        const a=dot(B[i],B[i]),b=dot(B[j],B[j]),d=dot(B[i],B[j])
        if(Math.abs(d)<1e-15 || Math.abs(d)<=1e-13*Math.sqrt(a*b))continue
        const angle=.5*Math.atan2(2*d,a-b), c=Math.cos(angle),s=Math.sin(angle)
        for(const M of [B,V]){
          const x=M[i],y=M[j]
          M[i]=add(scale(x,c),y,s)
          M[j]=add(scale(y,c),x,-s)
        }
        changed=true
      }
      if(!changed)break
    }
    return B.map((x,i)=>({v:V[i],u:x,s:Math.sqrt(dot(x,x))})).sort((a,b)=>b.s-a.s)
  }
  const rays=pairs.map(p=>{
    if(p.length!==4||!p.every(Number.isFinite))throw Error('invalid pair')
    return [[(p[0]-cx)/f,(p[1]-cy)/f,1],[(p[2]-cx)/f,(p[3]-cy)/f,1]]
  })
  const fit=svd(rays.map(([a,b])=>b.flatMap(x=>scale(a,x))))
  if(!(fit[7].s>fit[0].s*1e-7))throw Error('degenerate tracks')
  const e=fit[8].v
  const [a,b]=svd([e.slice(0,3),e.slice(3,6),e.slice(6)])
  if(!(b.s>.75*a.s))throw Error('inconsistent geometry')
  const u=unit(a.u),v=unit(b.u),w=cross(u,v),z=cross(a.v,b.v)
  let best=null
  for(const k of [1,-1])for(const sign of [1,-1]){
    const R=pose?.R ?? u.map((x,i)=>add(add(scale(b.v,k*x),a.v,-k*v[i]),z,w[i]))
    const t=pose?.t ?? scale(w,sign), C=scale(mv(T(R),t),-1)
    const points=rays.map(([p,q])=>{
      const x=unit(p), y=unit(mv(T(R),q)), d=dot(x,y)
      if(1-d*d<1e-5)return null
      const m=(dot(C,x)-d*dot(C,y))/(1-d*d), n=m*d-dot(C,y)
      if(!(m>0&&n>0))return null
      const X=scale(add(scale(x,m),add(C,y,n)),.5)
      const Q=add(mv(R,X),t)
      const err=(P,r)=>f*Math.hypot(P[0]/P[2]-r[0],P[1]/P[2]-r[1])
      const px=Math.hypot(err(X,p),err(Q,q))/Math.SQRT2
      return px<=3?{X,px}:null
    })
    const count=points.filter(Boolean).length
    if(!best||count>best.count)best={R,C,t,points,count}
  }
  if(best.count<Math.max(8,pairs.length*.7))throw Error('insufficient reliable depth')
  return best
}
if(typeof module!=='undefined')module.exports=solvePair
