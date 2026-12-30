// Geometry of the people tracking: rotated crops, anchors, smoothing, head pose and identity. No models.

// Detector anchor centres, 0..1: per layer a grid of n x n cells with k anchors each.
const grid=spec=>{const out=[];for(const [n,k] of spec)for(let y=0;y<n;y++)for(let x=0;x<n;x++)for(let i=0;i<k;i++)out.push([(x+.5)/n,(y+.5)/n]);return out}
const ANCHORS={palm:grid([[24,2],[12,6]]),face:grid([[16,2],[8,6]]),person:grid([[28,2],[14,2],[7,6]])}

// A region is a square {x,y,s,a} in video pixels, turned by a: its own "up" (0,-1) points to (sin a,-cos a).
const toImage=(r,u,v)=>{const c=Math.cos(r.a),s=Math.sin(r.a);return [r.x+(c*u-s*v)*r.s,r.y+(s*u+c*v)*r.s]}
const upright=(from,to)=>Math.atan2(to[0]-from[0],from[1]-to[1])
// The box of some points as seen by a turned region: centre (in the image), width and height.
function turned(points,a){
 const c=Math.cos(a),s=Math.sin(a),u=points.map(p=>c*p[0]+s*p[1]),v=points.map(p=>c*p[1]-s*p[0])
 const u0=Math.min(...u),u1=Math.max(...u),v0=Math.min(...v),v1=Math.max(...v),mu=(u0+u1)/2,mv=(v0+v1)/2
 return {x:c*mu-s*mv,y:s*mu+c*mv,w:u1-u0,h:v1-v0}
}
// Square region around points, turned by a: side = scale x the longer side, moved down by shift x height.
function around(points,a,scale,shift=0){
 const b=turned(points,a),d=shift*b.h
 return {x:b.x-Math.sin(a)*d,y:b.y+Math.cos(a)*d,s:scale*Math.max(b.w,b.h),a}
}
// Planar (NCHW) or interleaved (NHWC) float picture of a region, n x n, value = pixel*gain+offset. Outside is black.
// This is most of the time spent, so the loop is written flat.
function crop(rgb,[W,H],r,n,gain=1/255,offset=0,planar=false){
 const out=new Float32Array(3*n*n),take=Math.min(2,Math.max(1,Math.round(r.s/n)))
 const c=Math.cos(r.a)*r.s/n,s=Math.sin(r.a)*r.s/n,g=gain/(take*take),next=planar?n*n:1,step=planar?1:3
 for(let j=0,at=0;j<n;j++)for(let i=0;i<n;i++,at+=step){
  let R=0,G=0,B=0
  for(let q=0;q<take;q++)for(let p=0;p<take;p++){
   const u=i+(p+.5)/take-n/2,v=j+(q+.5)/take-n/2,x=r.x+c*u-s*v-.5,y=r.y+s*u+c*v-.5
   if(x<=-1||y<=-1||x>=W||y>=H)continue
   const x0=Math.floor(x),y0=Math.floor(y),tx=x-x0,ty=y-y0
   const left=x0<0?0:x0,right=x0+1<W?x0+1:W-1,top=(y0<0?0:y0)*W,low=(y0+1<H?y0+1:H-1)*W
   const k=3*(top+left),l=3*(top+right),m=3*(low+left),o=3*(low+right),wk=(1-tx)*(1-ty),wl=tx*(1-ty),wm=(1-tx)*ty,wo=tx*ty
   R+=wk*rgb[k]+wl*rgb[l]+wm*rgb[m]+wo*rgb[o]
   G+=wk*rgb[k+1]+wl*rgb[l+1]+wm*rgb[m+1]+wo*rgb[o+1]
   B+=wk*rgb[k+2]+wl*rgb[l+2]+wm*rgb[m+2]+wo*rgb[o+2]
  }
  out[at]=R*g+offset;out[at+next]=G*g+offset;out[at+2*next]=B*g+offset
 }
 return out
}
const overlap=(a,b)=>{
 const w=Math.min(a[2],b[2])-Math.max(a[0],b[0]),h=Math.min(a[3],b[3])-Math.max(a[1],b[1]),i=Math.max(0,w)*Math.max(0,h)
 return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i||1)
}
const sigmoid=v=>1/(1+Math.exp(-Math.max(-60,Math.min(60,v))))
// Detections of one window r (turned 0): boxes and keypoints back in video pixels, best first, overlaps dropped.
function detections(boxes,scores,anchors,n,keys,r,least){
 const stride=4+2*keys,found=[]
 for(let i=0;i<anchors.length;i++){
  const score=sigmoid(scores[i])
  if(score<least)continue
  const [ax,ay]=anchors[i],v=boxes.subarray(i*stride,(i+1)*stride)
  const at=(x,y)=>[r.x+(x-.5)*r.s,r.y+(y-.5)*r.s]
  const c=at(ax+v[0]/n,ay+v[1]/n),w=v[2]/n*r.s,h=v[3]/n*r.s
  found.push({score,box:[c[0]-w/2,c[1]-h/2,c[0]+w/2,c[1]+h/2],points:Array.from({length:keys},(_,k)=>at(ax+v[4+2*k]/n,ay+v[5+2*k]/n))})
 }
 found.sort((a,b)=>b.score-a.score)
 const kept=[]
 for(const d of found)if(!kept.some(e=>overlap(d.box,e.box)>.3))kept.push(d)
 return kept
}

const median=v=>[...v].sort((a,b)=>a-b)[v.length>>1]
// Offline smoothing of one run of measured frames, rows of numbers. Each frame is averaged with the ones around it,
// symmetrically (no lag), widely while still and hardly at all while moving. speed[i] is in the unit of v0.
function smooth(rows,speed,v0,sigma=2.5){
 const n=rows.length
 return rows.map((row,i)=>{
  const s=sigma/(1+(speed[i]/v0)**4),reach=Math.min(i,n-1-i,Math.ceil(2.5*s))
  if(s<.25||!reach)return row.slice()
  const out=new Array(row.length).fill(0)
  let all=0
  for(let k=-reach;k<=reach;k++){
   const w=Math.exp(-.5*(k/s)**2);all+=w
   for(let c=0;c<row.length;c++)out[c]+=w*rows[i+k][c]
  }
  return out.map(v=>v/all)
 })
}
// Speed of a run of positions [x,y] per frame, measured over several frames so that jitter does not read as motion.
function speeds(path,span=3){
 return path.map((_,i)=>{
  const a=Math.max(0,i-span),b=Math.min(path.length-1,i+span)
  return b>a?Math.hypot(path[b][0]-path[a][0],path[b][1]-path[a][1])/(b-a):0
 })
}
// Runs of non null entries as [from,to).
function runs(list){
 const out=[]
 for(let i=0;i<list.length;i++)if(list[i]){const from=i;while(i<list.length&&list[i])i++;out.push([from,i])}
 return out
}

const mv=(R,p)=>[R[0]*p[0]+R[1]*p[1]+R[2]*p[2],R[3]*p[0]+R[4]*p[1]+R[5]*p[2],R[6]*p[0]+R[7]*p[1]+R[8]*p[2]]
const mm=(A,B)=>{const C=[];for(let i=0;i<3;i++)for(let j=0;j<3;j++)C.push(A[3*i]*B[j]+A[3*i+1]*B[3+j]+A[3*i+2]*B[6+j]);return C}
function exp(w){
 const t=Math.hypot(...w)
 if(t<1e-12)return [1,0,0,0,1,0,0,0,1]
 const [x,y,z]=w.map(v=>v/t),c=Math.cos(t),s=Math.sin(t),k=1-c
 return [c+x*x*k,x*y*k-z*s,x*z*k+y*s,y*x*k+z*s,c+y*y*k,y*z*k-x*s,z*x*k-y*s,z*y*k+x*s,c+z*z*k]
}
// Nearest rotation to a matrix (an average of rotations).
function orthonormal(M){
 let R=M.slice()
 for(let n=0;n<20;n++){
  const [a,b,c,d,e,f,g,h,i]=R,C=[e*i-f*h,f*g-d*i,d*h-e*g,c*h-b*i,a*i-c*g,b*g-a*h,b*f-c*e,c*d-a*f,a*e-b*d],det=a*C[0]+b*C[1]+c*C[2]
  R=R.map((v,k)=>(v+C[k]/det)/2)
 }
 return R
}
const angle=(A,B)=>Math.acos(Math.max(-1,Math.min(1,(A[0]*B[0]+A[1]*B[1]+A[2]*B[2]+A[3]*B[3]+A[4]*B[4]+A[5]*B[5]+A[6]*B[6]+A[7]*B[7]+A[8]*B[8]-1)/2)))*180/Math.PI
function solve(A,b){
 const n=b.length
 for(let i=0;i<n;i++){
  let p=i
  for(let k=i+1;k<n;k++)if(Math.abs(A[k][i])>Math.abs(A[p][i]))p=k
  ;[A[i],A[p]]=[A[p],A[i]];[b[i],b[p]]=[b[p],b[i]]
  if(Math.abs(A[i][i])<1e-12)return null
  for(let k=0;k<n;k++)if(k!==i){const f=A[k][i]/A[i][i];for(let j=i;j<n;j++)A[k][j]-=f*A[i][j];b[k]-=f*b[i]}
 }
 return b.map((v,i)=>v/A[i][i])
}
// Pose of rigid points X seen at pixels p with lens cam = {f,cx,cy}: X_cam = R X + t. Robust Gauss-Newton from a
// few starting turns, or from the pose given. error = median distance in pixels.
function pnp(cam,X,p,from){
 const project=(R,t,x)=>{const q=mv(R,x),z=q[2]+t[2];return z>1e-6?[cam.f*(q[0]+t[0])/z+cam.cx,cam.f*(q[1]+t[1])/z+cam.cy]:null}
 const off=(R,t)=>X.map((x,i)=>{const q=project(R,t,x);return q?Math.hypot(q[0]-p[i][0],q[1]-p[i][1]):1e6})
 const spread=(a,k)=>{const m=a.reduce((s,q)=>[s[0]+q[0]/a.length,s[1]+q[1]/a.length],[0,0]);return [m,Math.sqrt(a.reduce((s,q)=>s+(q[0]-m[0])**2+(q[1]-m[1])**2,0)/a.length)]}
 const [mp,sp]=spread(p),[mX,sX]=spread(X),Z=cam.f*sX/sp
 const start=R=>{const q=mv(R,[mX[0],mX[1],X.reduce((s,x)=>s+x[2],0)/X.length]);return [R,[(mp[0]-cam.cx)*Z/cam.f-q[0],(mp[1]-cam.cy)*Z/cam.f-q[1],Z-q[2]]]}
 const tries=from?[[from.R,from.t]]:[[0,0],[-.9,0],[.9,0],[0,-.6],[0,.6]].map(([y,x])=>start(mm(exp([x,0,0]),exp([0,y,0]))))
 let best=null
 for(let [R,t] of tries){
  const huber=Math.max(1,sp*.06),cost=(R,t)=>off(R,t).reduce((s,d)=>s+(d<huber?d*d:huber*(2*d-huber)),0)
  let now=cost(R,t),mu=1e-3
  for(let it=0;it<30;it++){
   const A=[0,1,2,3,4,5].map(()=>[0,0,0,0,0,0]),b=[0,0,0,0,0,0]
   for(let i=0;i<X.length;i++){
    const q=mv(R,X[i]),x=q[0]+t[0],y=q[1]+t[1],z=q[2]+t[2]
    if(z<=1e-6)continue
    const u=cam.f*x/z+cam.cx-p[i][0],v=cam.f*y/z+cam.cy-p[i][1],w=Math.min(1,huber/(Math.hypot(u,v)||1))
    const du=[cam.f/z,0,-cam.f*x/(z*z)],dv=[0,cam.f/z,-cam.f*y/(z*z)]
    // Turning by a small vector moves the point by w x q: the derivative is q x d.
    const row=d=>[q[1]*d[2]-q[2]*d[1],q[2]*d[0]-q[0]*d[2],q[0]*d[1]-q[1]*d[0],...d]
    for(const [J,r] of [[row(du),u],[row(dv),v]])for(let a=0;a<6;a++){b[a]-=w*J[a]*r;for(let c=0;c<6;c++)A[a][c]+=w*J[a]*J[c]}
   }
   for(let a=0;a<6;a++)A[a][a]*=1+mu
   const d=solve(A,b)
   if(!d)break
   const R2=mm(exp(d.slice(0,3)),R),t2=t.map((v,k)=>v+d[3+k]),next=cost(R2,t2)
   if(next<now){const done=now-next<1e-9*now;R=R2;t=t2;now=next;mu/=4;if(done)break}else mu*=8
   if(mu>1e8)break
  }
  if(t[2]>0&&(!best||now<best.cost))best={R,t,cost:now}
 }
 return best&&{R:best.R,t:best.t,error:median(off(best.R,best.t))}
}

// Joins pieces of tracks into identities. A piece is {frames:Map(i -> {x,y,size}), side?}. Pieces that share frames
// are never the same one; a piece joins the identity that was closest to where it starts. At most `most` identities.
function identities(pieces,most){
 const span=p=>{const k=[...p.frames.keys()];return [Math.min(...k),Math.max(...k)]}
 const list=pieces.map(p=>({p,span:span(p)})).sort((a,b)=>b.p.frames.size-a.p.frames.size),out=[]
 // The longest pieces found the identities.
 for(const {p,span:[from,to]} of list){
  let best=null,cost=Infinity
  for(const id of out){
   let shared=0,near=Infinity,at
   for(const i of p.frames.keys())if(id.frames.has(i))shared++
   if(shared>2)continue
   for(const i of id.frames.keys()){const d=i<from?from-i:i>to?i-to:0;if(d<near){near=d;at=i}}
   const a=id.frames.get(at),b=p.frames.get(at<from?from:at>to?to:at)||p.frames.get(from)
   const c=Math.hypot(a.x-b.x,a.y-b.y)/Math.max(a.size,b.size)+(p.side&&id.side&&p.side!==id.side?1.5:0)
   if(c<cost){cost=c;best=id}
  }
  if(best&&(cost<1.5||out.length>=most)){
   for(const [i,v] of p.frames)if(!best.frames.has(i))best.frames.set(i,v)
   best.pieces.push(p)
  }else if(out.length<most)out.push({frames:new Map(p.frames),side:p.side,pieces:[p]})
 }
 return out
}

// Rigid points of MediaPipe's canonical_face_model.obj (Apache-2.0, google-ai-edge/mediapipe), vertex = landmark,
// in centimetres: nose, eye corners, forehead, temples and cheeks. Mouth and chin move with speech and stay out.
const FACE_OBJ='4:0,-.463,7.587 6:0,2.473,5.789 195:0,1.059,6.775 197:0,1.728,6.317 5:0,.366,7.243 1:0,-1.127,7.476 168:0,3.271,5.236 8:0,4.019,5.285 9:0,4.886,5.385 151:0,6.545,5.027 10:0,8.262,4.482 33:-4.446,2.664,3.173 133:-1.856,2.585,3.758 362:1.856,2.585,3.758 263:4.446,2.664,3.173 127:-7.743,2.365,-2.005 356:7.743,2.365,-2.005 234:-7.664,.673,-2.436 454:7.664,.673,-2.436 93:-7.542,-1.049,-2.431 323:7.542,-1.049,-2.431 117:-5.259,.946,2.974 346:5.259,.946,2.974 121:-1.821,1.468,4.224 350:1.821,1.468,4.224 129:-1.786,-.978,4.85 358:1.786,-.978,4.85 54:-6.279,6.615,1.426 284:6.279,6.615,1.426 67:-3.524,8.006,3.729 297:3.524,8.006,3.729 21:-7.088,5.435,.1 251:7.088,5.435,.1'
// Head axes as the camera's when the face looks straight into it: x right in the picture, y down, z into the head.
// In metres.
const head=([x,y,z])=>[x/100,-y/100,-z/100]
const FACE=Object.fromEntries(FACE_OBJ.split(' ').map(s=>{const [i,v]=s.split(':');return [i,head(v.split(',').map(Number))]}))

module.exports={ANCHORS,toImage,upright,turned,around,crop,overlap,sigmoid,detections,median,smooth,speeds,runs,mv,mm,exp,orthonormal,angle,pnp,identities,FACE,head}
