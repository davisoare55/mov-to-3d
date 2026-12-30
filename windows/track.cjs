// Follows cut-outs through the video, forwards and backwards from the frame where each was chosen. The video model's
// memory carries the cuts and says on each frame whether the object is there. Per frame it keeps the outline loops
// and the positions of texture points inside the mask: they give the turn, and never decide whether it was lost.
const M=require('./mask.cjs'),{luma}=require('./decoder.cjs')
const LEAST=60
// Grey copy of a rectangle of the frame.
function crop(rgb,[W],[x0,y0,w,h]){
 const out=new Uint8Array(w*h)
 for(let y=0;y<h;y++)out.set(luma(rgb.subarray(3*((y0+y)*W+x0),3*((y0+y)*W+x0+w))),y*w)
 return out
}
// The light taken out, each pixel against the mean of its neighbourhood: shading stays still while the surface turns under
// it, and would hold the points back. Corners are still chosen on the plain grey, where noise is not blown up.
function level(g,[,,w,h],r){
 const n=w+1,sum=new Float64Array(n*(h+1)),out=new Uint8Array(w*h)
 for(let y=0;y<h;y++){let a=0;for(let x=0;x<w;x++){a+=g[y*w+x];sum[(y+1)*n+x+1]=sum[y*n+x+1]+a}}
 for(let y=0;y<h;y++){
  const top=Math.max(0,y-r)*n,low=Math.min(h,y+r+1)*n,tall=(low-top)/n
  for(let x=0;x<w;x++){
   const a=Math.max(0,x-r),b=Math.min(w,x+r+1)
   out[y*w+x]=Math.max(0,Math.min(255,128+g[y*w+x]-(sum[low+b]-sum[low+a]-sum[top+b]+sum[top+a])/(tall*(b-a))))
  }
 }
 return out
}
// New corners (strongest of each empty cell) well inside the mask.
function seed(gray,[x0,y0,w,h],inside,got,points,nextId){
 const g=Math.max(6,Math.round(Math.sqrt(got.area)/12)),busy=new Set(points.map(p=>(p.x/g|0)+','+(p.y/g|0))),deep=Math.max(2,Math.sqrt(got.area)/40)
 for(let cy=Math.floor(got.box[1]/g);cy*g<got.box[3];cy++)for(let cx=Math.floor(got.box[0]/g);cx*g<got.box[2];cx++){
  if(busy.has(cx+','+cy)||points.length>=200)continue
  let top=60,at
  for(let y=cy*g;y<cy*g+g;y+=2)for(let x=cx*g;x<cx*g+g;x+=2){
   const u=x-x0,v=y-y0
   if(u<5||v<5||u>=w-5||v>=h-5)continue
   let a=0,b=0,c=0
   for(let j=-3;j<=3;j++)for(let k=-3;k<=3;k++){const l=(v+j)*w+u+k,dx=gray[l+1]-gray[l-1],dy=gray[l+w]-gray[l-w];a+=dx*dx;b+=dx*dy;c+=dy*dy}
   const score=((a+c)-Math.hypot(a-c,2*b))/100
   if(score>top&&[[0,0],[deep,0],[-deep,0],[0,deep],[0,-deep]].every(([p,q])=>inside(x+.5+p,y+.5+q))){top=score;at=[x,y]}
  }
  if(at)points.push({id:nextId.n++,x:at[0],y:at[1]})
 }
}
// Pyramidal Lucas-Kanade on two crops of the same rectangle, checked forwards and backwards.
function flow(cv,a,b,[x0,y0,w,h],points,guess){
 if(!points.length)return []
 const A=cv.matFromArray(h,w,cv.CV_8U,a),B=cv.matFromArray(h,w,cv.CV_8U,b),from=points.flatMap(p=>[p.x-x0,p.y-y0])
 const src=cv.matFromArray(points.length,1,cv.CV_32FC2,from),dst=cv.matFromArray(points.length,1,cv.CV_32FC2,from.map((v,i)=>v+guess[i&1]))
 const back=cv.matFromArray(points.length,1,cv.CV_32FC2,from),ok=new cv.Mat(),rev=new cv.Mat(),err=new cv.Mat()
 const how=[new cv.Size(15,15),3,new cv.TermCriteria(3,30,.01),cv.OPTFLOW_USE_INITIAL_FLOW]
 cv.calcOpticalFlowPyrLK(A,B,src,dst,ok,err,...how)
 cv.calcOpticalFlowPyrLK(B,A,dst,back,rev,err,...how)
 const out=points.map((p,i)=>{
  const x=dst.data32F[2*i],y=dst.data32F[2*i+1]
  return ok.data[i]&&rev.data[i]&&Math.hypot(back.data32F[2*i]-from[2*i],back.data32F[2*i+1]-from[2*i+1])<.7?{id:p.id,x:x+x0,y:y+y0,was:p}:null
 }).filter(Boolean)
 for(const v of[A,B,src,dst,back,ok,rev,err])v.delete()
 return out
}
const median=v=>v.sort((a,b)=>a-b)[v.length>>1]
// Image motion of the points: shift of the middle and change of size.
function motion(tracked){
 if(tracked.length<4)return null
 const d=[median(tracked.map(p=>p.x-p.was.x)),median(tracked.map(p=>p.y-p.was.y))],c=[median(tracked.map(p=>p.was.x)),median(tracked.map(p=>p.was.y))],s=[]
 for(const p of tracked){const r=Math.hypot(p.was.x-c[0],p.was.y-c[1]);if(r>8)s.push(Math.hypot(p.x-d[0]-c[0],p.y-d[1]-c[1])/r)}
 return {d,s:s.length>5?Math.max(.93,Math.min(1.07,median(s))):1}
}
// The mask of a frame the model did not look at (slow processor): the last one, moved as the points on it moved.
// null without enough points to prove the move.
function carried(m,got,tracked,had){
 const move=tracked.length>=8&&tracked.length>=.5*had&&motion(tracked)
 if(!move)return null
 const [x,y,w,h]=m.V,c=got.centre,s=move.s
 return {v:m.v,V:[c[0]+move.d[0]+s*(x-c[0]),c[1]+move.d[1]+s*(y-c[1]),s*w,s*h]}
}
// wanted: the objects of the request. Returns, for each, {frames,start} or null when nothing could be cut out.
// look: the model sees one frame in every look frames (1 on the graphics card).
module.exports=async function track(cv,src,engine,wanted,total,report=()=>{},look=1){
 const {size}=src,[W,H]=size,nextId={n:0},edge=1.2*Math.max(W,H)/256
 const list=wanted.map(w=>({w,s:Math.max(0,Math.min(total-1,w.frame|0)),frames:Array(total).fill(null),memory:engine.object(total),convex:w.shape!=='other'}))
 // Cleans a cut and records the frame. Returns the state the next frame starts from.
 const keep=(o,i,rgb,raw,before,tracked,score)=>{
  const mask=M.clean(raw)
  if(o.convex)M.fill(mask)
  const got=M.measure(mask,size)
  if(!got||got.area<LEAST)return null
  const points=tracked.filter(p=>M.at(mask,p.x+.5,p.y+.5)>0).map(({id,x,y})=>({id,x,y}))
  const b=got.box,r=[Math.max(0,Math.floor(b[0]-10)),Math.max(0,Math.floor(b[1]-10))]
  r.push(Math.min(W,Math.ceil(b[2]+10))-r[0],Math.min(H,Math.ceil(b[3]+10))-r[1])
  if(r[2]>10&&r[3]>10)seed(crop(rgb,size,r),r,(x,y)=>M.at(mask,x,y)>0,got,points,nextId)
  o.frames[i]={loops:M.contour(mask).map(l=>Float32Array.from(l.flat())),box:got.box,area:got.area,score,cut:b[0]<edge||b[1]<edge||b[2]>W-edge||b[3]>H-edge,points:points.map(p=>[p.id,p.x+.5,p.y+.5])}
  return {rgb,mask,got,points,v:before?[got.centre[0]-before.got.centre[0],got.centre[1]-before.got.centre[1]]:[0,0]}
 }
 const step=async(o,i,rgb,code)=>{
  const before=o.state
  let tracked=[]
  if(before&&before.points.length){
   const b=before.got.box,pad=.6*Math.max(b[2]-b[0],b[3]-b[1])+20,roi=[Math.max(0,Math.floor(b[0]-pad)),Math.max(0,Math.floor(b[1]-pad))]
   roi.push(Math.min(W,Math.ceil(b[2]+pad))-roi[0],Math.min(H,Math.ceil(b[3]+pad))-roi[1])
   const flat=Math.max(8,Math.round(Math.sqrt(before.got.area)/10))
   tracked=flow(cv,level(crop(before.rgb,size,roi),roi,flat),level(crop(rgb,size,roi),roi,flat),roi,before.points,before.v)
  }
  if(code){
   const r=await o.memory.next(code,Math.abs(i-o.s))
   o.state=r.score>0?keep(o,i,rgb,await engine.sharpen(rgb,size,M.clean(r.mask)),before,tracked,r.score):null
  }else{
   const moved=before&&carried(before.mask,before.got,tracked,before.points.length)
   o.state=moved?keep(o,i,rgb,moved,before,tracked,0):null
  }
 }
 // The chosen frames.
 for(const o of[...list].sort((a,b)=>a.s-b.s)){
  const rgb=await src.get(o.s)
  if(!rgb)continue
  const code=await engine.encode(rgb,size),w=o.w,point=w.point&&w.point.map((v,i)=>v*size[i])
  // A box alone can take the hand along with the thing held: a point in its middle says which of the two it is.
  const r=await o.memory.start(code,{box:w.box.map((v,i)=>v*size[i%2]),points:[point||[(w.box[0]+w.box[2])/2*W,(w.box[1]+w.box[3])/2*H]]})
  o.origin=keep(o,o.s,rgb,await engine.sharpen(rgb,size,M.clean(r.mask)),null,[],r.score)
  report(list.indexOf(o),o.s)
 }
 for(const dir of[1,-1]){
  const live=list.filter(o=>o.origin),starts=live.map(o=>o.s)
  if(!live.length)break
  for(const o of live){o.state=o.origin;o.memory.rewind()}
  for(let i=(dir>0?Math.min(...starts):Math.max(...starts))+dir;i>=0&&i<total;i+=dir){
   const here=live.filter(o=>(i-o.s)*dir>0)
   if(!here.length)continue
   const rgb=await src.get(i)
   // One look at the frame serves every object.
   const code=rgb&&here.some(o=>Math.abs(i-o.s)%look===0)?await engine.encode(rgb,size):null
   for(const o of here){
    if(rgb)await step(o,i,rgb,Math.abs(i-o.s)%look===0?code:null);else o.state=null
    report(list.indexOf(o),i)
   }
  }
 }
 return list.map(o=>o.origin?{frames:o.frames,start:o.s}:null)
}
Object.assign(module.exports,{crop,level,seed,flow,motion})
