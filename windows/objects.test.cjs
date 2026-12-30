// Geometry of the object tracking against known poses. No models, video or OpenCV needed.
const test=require('node:test'),assert=require('node:assert')
const F=require('./fit.cjs'),M=require('./mask.cjs'),solid=require('./solid.cjs'),{standing}=require('./follow.cjs')
const size=[1280,720],cam={f:1100,cx:640,cy:360}
const disc=(cx,cy,r)=>{const n=64,v=new Float32Array(n*n);for(let j=0;j<n;j++)for(let i=0;i<n;i++)v[j*n+i]=r-Math.hypot(2*i+1-cx,2*j+1-cy);return {V:[0,0,128,128],v}}
test('outline of a mask is sub-pixel and a dent is not rim',()=>{
 const m=disc(64,64,40),loop=M.contour(m)[0]
 for(const p of loop)assert.ok(Math.abs(Math.hypot(p[0]-64,p[1]-64)-40)<.3)
 assert.ok(M.solidity(m)>.99&&M.circularity(m)>.95)
 // Bite a finger out of the right side.
 for(let j=28;j<36;j++)for(let i=44;i<64;i++)m.v[j*64+i]=-1
 const rim=M.rim(M.contour(m),[128,128])
 assert.ok(rim.length>40&&rim.every(p=>Math.abs(Math.hypot(p[0]-64,p[1]-64)-40)<2))
})
// A solid turning and drifting, seen as the tracker would: its silhouette and some points of its surface.
function film(shape,surface,n=40){
 const poses=[],frames=[]
 for(let i=0;i<n;i++){
  const R=F.mm(F.exp([.4+.3*Math.sin(i/9),0,.3*Math.sin(i/13)]),F.yaw(i*.07)),t=[-.6+i*.03,.1*Math.sin(i/7),6]
  const outline=M.hull(shape.rim(R,t).map(p=>F.project(cam,p))),uv=shape.rim(R,t).map(p=>F.project(cam,p)),loop=Float32Array.from(outline.flatMap((k,n)=>{const a=uv[k],b=uv[outline[(n+1)%outline.length]],m=Math.ceil(Math.hypot(b[0]-a[0],b[1]-a[1]));return Array.from({length:m},(_,j)=>[a[0]+(b[0]-a[0])*j/m,a[1]+(b[1]-a[1])*j/m]).flat()}))
  const points=[]
  surface.forEach((X,id)=>{const p=F.add(F.mv(R,X),t);if(F.dot(F.mv(R,shape.normal(X)),F.unit(p))<-.35)points.push([id,...F.project(cam,p)])})
  const xs=[],ys=[];for(let k=0;k<loop.length;k+=2){xs.push(loop[k]);ys.push(loop[k+1])}
  poses.push({R,t});frames.push({loops:[loop],box:[Math.min(...xs),Math.min(...ys),Math.max(...xs),Math.max(...ys)],area:1,points})
 }
 return {poses,track:{frames,start:5}}
}
const random=(seed=>()=>(seed=seed*48271%2147483647)/2147483647)(7)
const can=F.cylinder(.54),label=Array.from({length:160},()=>{const h=random()*2*Math.PI;return [.27*Math.cos(h),random()*.7-.35,.27*Math.sin(h)]})
const degrees=(a,b)=>F.norm(F.log(F.mm(a,F.transpose(b))))*57.3
test('cylinder: position, lean and turn follow the truth; a lost frame stays empty',()=>{
 const {poses,track}=film(can,label)
 track.frames[20]=null
 const got=solid(cam,'cylinder','Lata',track,size)
 assert.equal(got.rotation,'full')
 assert.equal(got.frames[20],null)
 assert.ok(Math.abs(got.shape.size[0]-.54)<.02)
 // The turn has a free origin in each run; the first run holds the start frame and is the measured one.
 let origin
 for(let i=0;i<20;i++){
  const g=got.frames[i],p=poses[i]
  assert.ok(g&&F.norm(F.sub(g.t,p.t))<.08,'position '+i)
  // Upside down is the same can.
  const axis=Math.abs(g.R[1]*p.R[1]+g.R[4]*p.R[4]+g.R[7]*p.R[7])
  assert.ok(axis>Math.cos(3/57.3),'axis '+i)
  origin??=F.mm(F.transpose(g.R),p.R)
  assert.ok(degrees(F.mm(g.R,origin),p.R)<4,'turn '+i)
  assert.ok(g.spin)
 }
 assert.ok(got.frames.slice(21).every(g=>g&&!g.spin))
})
test('smooth cylinder: only the axis is claimed',()=>{
 const got=solid(cam,'cylinder','Lata',film(can,[]).track,size)
 assert.equal(got.rotation,'axis')
 assert.ok(got.frames.every(g=>g&&!g.spin))
})
test('ball: centre from the outline, turn from the pattern',()=>{
 const shape=F.ball(),dots=Array.from({length:200},()=>shape.snap([random()-.5,random()-.5,random()-.5])),{poses,track}=film(shape,dots)
 const got=solid(cam,'ball','Bola',track,size)
 assert.equal(got.rotation,'full')
 const origin=F.mm(F.transpose(got.frames[0].R),poses[0].R)
 got.frames.forEach((g,i)=>{assert.ok(F.norm(F.sub(g.t,poses[i].t))<.08);assert.ok(degrees(F.mm(g.R,origin),poses[i].R)<4)})
})
test('an object that stays put gives its distance away, a moving one does not',()=>{
 const frames=Array.from({length:30},(_,i)=>({C:[i*.05,0,0],R:[1,0,0,0,1,0,0,0,1]})),P=[.3,.1,4]
 const still=frames.map((c,i)=>({i,t:F.times(F.sub(P,c.C),.5)}))
 assert.ok(Math.abs(standing(still,{frames})-2)<1e-6)
 const moving=still.map(v=>({i:v.i,t:F.add(v.t,[0,.05*Math.sin(v.i),0])}))
 assert.equal(standing(moving,{frames}),null)
})
test('a can has ends that curve off the corners, a block does not',()=>{
 const {profile}=require('./detect.cjs')
 const side=(a,b)=>Array.from({length:50},(_,i)=>[a[0]+(b[0]-a[0])*i/50,a[1]+(b[1]-a[1])*i/50])
 const corners=[[0,0],[52,0],[52,100],[0,100]],block=corners.flatMap((p,i)=>side(p,corners[(i+1)%4]))
 // Straight sides closed by the two half ellipses seen from above.
 const end=(y,from)=>Array.from({length:60},(_,i)=>{const a=from+Math.PI*i/60;return [26+26*Math.cos(a),y+13*Math.sin(a)]})
 const can=[...end(13,Math.PI),...side([52,13],[52,87]),...end(87,0),...side([0,87],[0,13])]
 const b=profile(block),c=profile(can)
 assert.ok(b.gap<.02&&b.fill>.99&&b.even>.99&&Math.abs(b.ratio-.52)<.01)
 assert.ok(c.gap>.11&&c.fill<.95&&c.even>.9&&Math.abs(c.ratio-.52)<.02)
})

test("a circle cut by the frame is still a ball outline, a rectangle is not",()=>{
 const {circle}=require("./detect.cjs"),ring=[],size=[400,300]
 for(let k=0;k<120;k++){const a=k*Math.PI/60;ring.push([200+90*Math.cos(a),Math.max(0,50+90*Math.sin(a))])}
 assert.ok(circle(ring,size)<.01)
 const box=[];for(let k=0;k<30;k++)box.push([100+4*k,100],[220,100+5*k],[220-4*k,250],[100,250-5*k])
 assert.ok(circle(box,size)>.05)
})

const lathe=require('./lathe.cjs'),{body}=require('./follow.cjs')
// A bottle moved across the picture and turned in it, as outlines of the silhouette the camera would see.
function bottled(shape,n=24){
 const poses=[],frames=[]
 for(let i=0;i<n;i++){
  const h=.3+i*.05,R=[Math.cos(h),-Math.sin(h),0,Math.sin(h),Math.cos(h),0,0,0,1],t=[-.8+i*.06,.1*Math.sin(i/4),5]
  const loop=shape.rim(R,t).map(p=>F.project(cam,p))
  poses.push({R,t});frames.push({loops:[loop],cut:false})
 }
 return {poses,frames}
}
const bottle=lathe.lathe([[-.5,.05],[-.3,.05],[-.18,.17],[.48,.17],[.5,.14]])
test('the profile of a bottle and its place and turn come from the outlines',()=>{
 const {poses,frames}=bottled(bottle),found=lathe.profile(frames)
 assert.ok(found.shape)
 const at=(p,y)=>{const k=p.findIndex(v=>v[0]>=y),[a,b]=[p[k-1],p[k]];return a[1]+(b[1]-a[1])*(y-a[0])/(b[0]-a[0])}
 // Neck on top, body below.
 assert.ok(Math.abs(at(found.shape.profile,-.4)-.05)<.01)
 assert.ok(Math.abs(at(found.shape.profile,.2)-.17)<.01)
 const got=lathe.poses(cam,frames,found,size)
 got.forEach((g,i)=>{
  assert.ok(g,'frame '+i)
  const p=poses[i],axis=g.R[1]*p.R[1]+g.R[4]*p.R[4]+g.R[7]*p.R[7]
  assert.ok(axis>Math.cos(5/57.3),'axis '+i)
  assert.ok(F.norm(F.sub(g.t,p.t))<.15,'position '+i)
 })
 // Straight sides have no profile of their own.
 assert.equal(lathe.profile(bottled(lathe.lathe([[-.5,.22],[-.45,.27],[.45,.27],[.5,.22]])).frames).shape,null)
})
test('a frame the solid does not cover stays measured as an outline; a solid that almost never fits is dropped',()=>{
 const pose={t:[0,0,5],R:[1,0,0,0,1,0,0,0,1],spin:false,error:1},helpers={frameBox:b=>b,outline:()=>[],scale:.375}
 // The cut is what the solid draws at that pose.
 const shape={...F.cylinder(.5),size:[.5,1]},P=shape.rim(pose.R,pose.t).map(p=>F.project(cam,p)),loops=[Float32Array.from(M.hull(P).flatMap(i=>P[i]))]
 const followed={frames:Array.from({length:10},(_,i)=>i===9?null:{box:[600,300,680,420],area:9600,cut:false,loops})}
 const solidFrames=followed.frames.map((f,i)=>f&&i<6?pose:null),got={shape,rotation:'axis',frames:solidFrames}
 const entry=body(cam,null,{id:1,name:'Garrafa'},'cylinder',got,followed,helpers)
 assert.equal(entry.frames[9],null)
 assert.ok(entry.frames[0].R&&!entry.frames[7].R&&entry.frames[7].spin===false)
 // Same place and size on screen: same depth.
 assert.ok(Math.abs(entry.frames[7].t[2]-entry.frames[0].t[2])<1e-3)
 assert.equal(body(cam,null,{id:1,name:'Garrafa'},'cylinder',{...got,frames:solidFrames.map((p,i)=>i?null:p)},followed,helpers),null)
 // A pose that draws the mesh off the cut is not shown.
 const off=body(cam,null,{id:1,name:'Garrafa'},'cylinder',{...got,frames:solidFrames.map((p,i)=>i===2?{...p,t:[.6,0,5]}:p)},followed,helpers)
 assert.ok(off.frames[1].R&&!off.frames[2].R)
})
test('A lone jump of the axis is dropped, a real turn is not',()=>{
 const {jumps}=require('./follow.cjs'),at=a=>[Math.sin(a),Math.cos(a),0]
 const slow=Array.from({length:60},(_,i)=>at(i*.01)),fast=Array.from({length:60},(_,i)=>at(i*.35))
 slow[30]=at(.3+.4);slow[31]=at(.31+.4)
 assert.deepEqual(jumps(slow).map((b,i)=>b?i:-1).filter(i=>i>=0),[30,31])
 assert.equal(jumps(fast).some(Boolean),false)
})
test('Predicting the next turn hundreds of times keeps a real rotation',()=>{
 let before=F.exp([.1,.2,.3]),R=F.mm(F.exp([.01,.05,.02]),before)
 for(let i=0;i<300;i++)[before,R]=[R,F.square(F.mm(F.mm(R,F.transpose(before)),R))]
 F.mm(R,F.transpose(R)).forEach((v,i)=>assert.ok(Math.abs(v-(i%4===0))<1e-9))
 const turn=F.mm(R,F.transpose(before))
 assert.ok(Math.abs(F.norm(F.log(turn))-Math.hypot(.01,.05,.02))<1e-6)
})

// A bottle that goes down and out of the picture, as the tracker sees it: the silhouette clipped to the picture.
function clip(loop,[W,H]){
 for(const [k,limit,sign] of [[0,0,1],[0,W,-1],[1,0,1],[1,H,-1]]){
  const out=[]
  loop.forEach((a,i)=>{const b=loop[(i+1)%loop.length],da=sign*(a[k]-limit),db=sign*(b[k]-limit);if(da>=0)out.push(a);if(da*db<0)out.push(a.map((v,j)=>v+(b[j]-v)*da/(da-db)))})
  loop=out
 }
 return loop
}
function leaving(n=30){
 const R=[Math.cos(.3),-Math.sin(.3),0,Math.sin(.3),Math.cos(.3),0,0,0,1],poses=[],frames=[]
 for(let i=0;i<n;i++){
  const t=[-.5,.2+Math.max(0,i-5)*.12,5],whole=bottle.rim(R,t).map(p=>F.project(cam,p)),seen=clip(whole,size)
  poses.push({R,t})
  if(seen.length<8){frames.push(null);continue}
  const x=seen.map(p=>p[0]),y=seen.map(p=>p[1]),box=[Math.min(...x),Math.min(...y),Math.max(...x),Math.max(...y)]
  // Many points along the outline, as a mask has.
  const loop=seen.flatMap((a,k)=>{const b=seen[(k+1)%seen.length],m=Math.ceil(Math.hypot(b[0]-a[0],b[1]-a[1])/3);return Array.from({length:m},(_,j)=>[a[0]+(b[0]-a[0])*j/m,a[1]+(b[1]-a[1])*j/m])})
  frames.push({loops:[Float32Array.from(loop.flat())],box,area:1,cut:box[3]>size[1]-3,points:[]})
 }
 return {poses,followed:{frames}}
}
test('a solid leaving the picture keeps its size, distance and middle; only a few frames are predicted',()=>{
 const {poses,followed}=leaving()
 // What one frame alone says is only trusted while all of it shows.
 const alone=poses.map((p,i)=>followed.frames[i]&&!followed.frames[i].cut?p:null),got=lathe.edges(cam,bottle,followed,alone)
 const cut=got.map((g,i)=>g?.edge==='cut'?i:-1).filter(i=>i>=0),guess=got.map((g,i)=>g?.edge==='guess'?i:-1).filter(i=>i>=0)
 assert.ok(cut.length>=3,'measured from a part: '+cut)
 assert.ok(guess.length>0&&guess.length<=12,'predicted: '+guess)
 assert.ok(cut.every(i=>followed.frames[i]))
 for(const i of cut){
  assert.ok(Math.abs(got[i].t[2]/poses[i].t[2]-1)<.04,'distance '+i)
  assert.ok(Math.hypot(...F.project(cam,got[i].t).map((v,k)=>v-F.project(cam,poses[i].t)[k]))<15,'middle '+i)
 }
 // Far out of the picture and out of sight nothing is made up.
 assert.equal(got[29],null)
 // Without any frame showing all of it, nothing changes.
 const none=alone.map(()=>null)
 assert.deepEqual(lathe.edges(cam,bottle,followed,none),none)
})
test('the middle of an outline cut by the border comes from the side that is seen and the size of before',()=>{
 const {middle}=require('./follow.cjs'),refs=[{i:0,box:[600,500,700,700],at:[650,600]}]
 // Gone down by 100: half of it below the picture.
 assert.deepEqual(middle(refs,1,[600,600,700,720],size),[650,700])
 assert.deepEqual(middle(refs,1,[600,650,700,720],size),[650,750])
 assert.deepEqual(middle(refs,1,[0,500,40,700],size),[-10,600])
 assert.deepEqual(middle([],1,[0,500,40,700],size),[20,600])
})
test('a predicted frame without a cut is kept, marked, with the part that would be seen',()=>{
 const R=[1,0,0,0,1,0,0,0,1],helpers={frameBox:b=>b.map((v,i)=>v/size[i%2]),outline:()=>[],scale:1},shape={...F.cylinder(.5),size:[.5,1]}
 const seen={t:[0,0,5],R,spin:false,error:1},P=shape.rim(R,seen.t).map(p=>F.project(cam,p)),loops=[Float32Array.from(M.hull(P).flatMap(i=>P[i]))]
 const followed={frames:[0,1,2,3].map(i=>i<3?{box:[580,250,700,470],area:26000,cut:false,loops}:null)}
 const got={shape,rotation:'axis',frames:[seen,seen,seen,{t:[0,1.8,5],R,spin:false,iou:0,error:0,edge:'guess'}]}
 const f=body(cam,null,{id:1,name:'Lata'},'cylinder',got,followed,helpers).frames[3]
 assert.ok(f.guess&&f.cut&&f.R&&!f.outline.length)
 assert.ok(f.box.every(v=>v>=0&&v<=1)&&f.box[3]===1)
})
test('repeated pictures are worked once and get the very same result; the stretch bounds the work',async()=>{
 const open=require('./frames.cjs'),range=require('./range.cjs')
 const picture=v=>new Uint8Array(64*48*3).fill(v),film=[10,10,40,70,70,100,130]
 let last=-1
 const src={size:[64,48],close:()=>{},get:async i=>{last=Math.max(last,i);return picture(film[i])}}
 const work=await open.distinct(src,7,[1,5])
 assert.deepEqual(work.real,[1,2,3,5])
 assert.deepEqual(work.of,[-1,0,1,2,2,3,-1])
 assert.equal(last,5)
 const list=[{a:1},{a:2},{a:3},{a:4}],all=open.spread(list,work.of)
 assert.equal(all[3],all[4])
 assert.equal(all[0],null)
 assert.equal(all.length,7)
 assert.deepEqual(range('3-9'),[3,9])
 assert.equal(range(''),null)
 assert.throws(()=>range('9-3'))
})
