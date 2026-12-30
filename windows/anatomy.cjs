// node anatomy.cjs <video> <camera.json|-> <request.json> <result.json>
// Hands, faces and bodies through the whole video, with MediaPipe's networks. request: {"parts":[..],"people":2}
const fs=require('node:fs'),path=require('node:path')
const G=require('./bodymath.cjs'),ai=require('./ai.cjs'),decode=require('./decoder.cjs'),open=require('./frames.cjs'),range=require('./range.cjs'),{depth}=require('./follow.cjs'),L=require('./lang.cjs')
const round=(v,k=1e5)=>Math.round(v*k)/k
const mean=v=>v.reduce((a,b)=>a+b,0)/v.length
const extent=p=>{const x=p.map(q=>q[0]),y=p.map(q=>q[1]);return [Math.min(...x),Math.min(...y),Math.max(...x),Math.max(...y)]}
// Where a result is and how big: what identity and duplicates are judged by.
const sized=(r,points=r.pts)=>{const b=extent(points);return {...r,x:(b[0]+b[2])/2,y:(b[1]+b[3])/2,size:Math.max(b[2]-b[0],b[3]-b[1]),box:b}}

// The six networks, loaded when first used. All small: the processor, so the same result everywhere.
function models(){
 const loaded={},run=(file,feeds)=>(loaded[file]??=ai.session(file,false,4))(feeds)
 const picture=(rgb,size,r,n,gain,shift,planar)=>ai.tensor('float32',G.crop(rgb,size,r,n,gain,shift,planar),planar?[1,3,n,n]:[1,n,n,3])
 const square=w=>({x:w[0],y:w[1],s:w[2],a:0})
 // Landmarks of the network's input back into the video. Depth is in video pixels.
 const back=(data,count,stride,n,r)=>Array.from({length:count},(_,i)=>{const [x,y]=G.toImage(r,data[i*stride]/n-.5,data[i*stride+1]/n-.5);return [x,y,data[i*stride+2]/n*r.s]})
 // The networks' metric points, turned as the picture was.
 const world=(data,count,r)=>{const c=Math.cos(r.a),s=Math.sin(r.a);return Array.from({length:count},(_,i)=>[c*data[3*i]-s*data[3*i+1],s*data[3*i]+c*data[3*i+1],data[3*i+2]])}
 const palmRegion=p=>G.around(p,G.upright(p[0],p[2]),3,-.4)
 return {
  hand:{
   async detect(rgb,size,window){
    const r=square(window),o=await run('palm.onnx',{input_1:picture(rgb,size,r,192)})
    return G.detections(o.Identity.data,o.Identity_1.data,G.ANCHORS.palm,192,7,r,.5).map(d=>({region:palmRegion(d.points),...sized(d,d.points),score:d.score}))
   },
   async read(rgb,size,r){
    const o=await run('hand.onnx',{input_1:picture(rgb,size,r,224)}),score=o.Identity_1.data[0]
    if(score<.5)return null
    const pts=back(o.Identity.data,21,3,224,r),part=[0,1,2,3,5,6,9,10,13,14,17,18].map(i=>pts[i])
    return sized({score,pts,world:world(o.Identity_3.data,21,r),right:o.Identity_2.data[0],next:G.around(part,G.upright(pts[0],pts[9]),2,-.1)})
   }
  },
  face:{
   async detect(rgb,size,window){
    const r=square(window),o=await run('face-find.onnx',{input:picture(rgb,size,r,128,2/255,-1)})
    return G.detections(o.regressors.data,o.classificators.data,G.ANCHORS.face,128,6,r,.5).map(d=>{
     const [x0,y0,x1,y1]=d.box,[p,q]=d.points
     return {region:{x:(x0+x1)/2,y:(y0+y1)/2,s:1.5*Math.max(x1-x0,y1-y0),a:Math.atan2(q[1]-p[1],q[0]-p[0])},x:(x0+x1)/2,y:(y0+y1)/2,size:Math.max(x1-x0,y1-y0),box:d.box,score:d.score}
    })
   },
   async read(rgb,size,r){
    const o=await run('face.onnx',{input_12:picture(rgb,size,r,256)}),score=G.sigmoid(o.Identity_1.data[0])
    if(score<.5)return null
    const pts=back(o.Identity.data,478,3,256,r),a=Math.atan2(pts[263][1]-pts[33][1],pts[263][0]-pts[33][0])
    return sized({score,pts,next:G.around(pts.slice(0,468),a,1.5)})
   }
  },
  body:{
   async detect(rgb,size,window){
    const r=square(window),o=await run('person.onnx',{'input_1:0':picture(rgb,size,r,224,2/255,-1,true)})
    return G.detections(o['Identity:0'].data,o['Identity_1:0'].data,G.ANCHORS.person,224,4,r,.5).map(d=>{
     const [hip,full]=d.points,far=Math.hypot(full[0]-hip[0],full[1]-hip[1])
     return {region:{x:hip[0],y:hip[1],s:2.5*far,a:G.upright(hip,full)},x:(d.box[0]+d.box[2])/2,y:(d.box[1]+d.box[3])/2,size:far,box:d.box,score:d.score}
    })
   },
   async read(rgb,size,r){
    const o=await run('body.onnx',{input_1:picture(rgb,size,r,256)}),score=o.Identity_1.data[0]
    if(score<.5)return null
    const d=o.Identity.data,all=back(d,39,5,256,r),pts=all.slice(0,33)
    const seen=pts.map((_,i)=>Math.min(G.sigmoid(d[5*i+3]),G.sigmoid(d[5*i+4])))
    // Points 33 and 34 give the region of the next frame: its centre and a point on its rim.
    const [c,e]=[all[33],all[34]]
    const ok=visible(seen),shown=pts.filter((_,i)=>ok[i])
    return sized({score,pts,ok,seen,world:world(o.Identity_4.data,33,r),next:{x:c[0],y:c[1],s:2.5*Math.hypot(e[0]-c[0],e[1]-c[1]),a:G.upright(c,e)}},shown.length>3?shown:pts)
   }
  }
 }
}
// Which body points to believe. An arm or leg that is not there often gets a middling visibility: limbs need more,
// and a wrist without its elbow (or a foot without its ankle) is not believed.
function visible(seen){
 const ok=seen.map((v,i)=>v>(i>12?.75:.5))
 for(const [i,from] of [[15,13],[16,14],[17,15],[18,16],[19,15],[20,16],[21,15],[22,16],[27,25],[28,26],[29,27],[30,28],[31,27],[32,28]])ok[i]&&=ok[from]
 return ok
}
const NEW={hand:.8,face:.5,body:.6}
// Least frames and mean score for a piece of track to be somebody: a shape that only looks like one does not last.
const LAST={hand:[8,.75],face:[8,.7],body:[8,.75]}
const near=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y)<.35*Math.max(a.size,b.size)

// Extra places to look for small hands and faces: around the wrists and heads of the bodies, then overlapping tiles.
function windows(kind,[W,H],bodies,attempt){
 const long=Math.max(W,H),out=[[W/2,H/2,long]]
 if(kind!=='body')for(const b of bodies){
  const p=b.pts,shoulders=Math.hypot(p[11][0]-p[12][0],p[11][1]-p[12][1])
  if(kind==='face'){if(b.ok[0])out.push([p[0][0],p[0][1],Math.max(3.5*Math.hypot(p[7][0]-p[8][0],p[7][1]-p[8][1]),shoulders,.15*long)])}
  else for(const [wrist,elbow] of [[15,13],[16,14]])if(b.seen[wrist]>.3)out.push([p[wrist][0]+.3*(p[wrist][0]-p[elbow][0]),p[wrist][1]+.3*(p[wrist][1]-p[elbow][1]),Math.max(.8*shoulders,.2*long)])
 }
 if(kind!=='body'&&attempt%3===2){
  const s=.55*long
  for(let x=0;x<3;x++)for(let y=0;y<2;y++)out.push([s/2+x*Math.max(0,W-s)/2,Math.min(H/2,s/2)+y*Math.max(0,H-s),s])
 }
 return out
}
// Forward through the video: follow what is already tracked, and now and then look for more.
async function forward(net,kinds,most,frames,size,report){
 const pieces=Object.fromEntries(kinds.map(k=>[k,[]]))
 let active=Object.fromEntries(kinds.map(k=>[k,[]])),looked={},attempt={},i=0
 for await(const rgb of frames){
  let bodies=[]
  for(const kind of kinds){
   const kept=[]
   for(const t of active[kind]){
    const got=await net[kind].read(rgb,size,t.region)
    // Two tracks on the same thing: the older one stays.
    if(!got||kept.some(o=>near(o.last,got)))continue
    t.frames.set(i,got);t.last=got;t.region=got.next;kept.push(t)
   }
   if(kept.length<most[kind]&&(looked[kind]===undefined||i-looked[kind]>=(kept.length?8:4))){
    looked[kind]=i;attempt[kind]=(attempt[kind]??-1)+1
    for(const w of windows(kind,size,bodies,attempt[kind])){
     if(kept.length>=most[kind])break
     for(const d of await net[kind].detect(rgb,size,w)){
      if(kept.length>=most[kind])break
      if(kept.some(t=>near(t.last,d)||G.overlap(t.last.box,d.box)>.3))continue
      const got=await net[kind].read(rgb,size,d.region)
      if(!got||got.score<NEW[kind]||kept.some(t=>near(t.last,got)))continue
      const t={frames:new Map([[i,got]]),last:got,region:got.next}
      kept.push(t);pieces[kind].push(t)
     }
    }
   }
   active[kind]=kept
   if(kind==='body')bodies=kept.map(t=>t.last)
  }
  report('follow',i)
  i++
 }
 return {pieces,total:i}
}
// Each piece of track goes back in time from its first frame, as far as the network still sees it.
async function backward(net,pieces,video,report){
 for(const [kind,list] of Object.entries(pieces))for(const t of list){
  const first=Math.min(...t.frames.keys())
  let region=t.frames.get(first).next
  for(let i=first-1;i>=0;i--){
   const others=list.filter(o=>o!==t&&o.frames.has(i)).map(o=>o.frames.get(i))
   const rgb=await video.get(i)
   if(!rgb)break
   const got=await net[kind].read(rgb,video.size,region)
   if(!got||others.some(o=>near(o,got)))break
   t.frames.set(i,got);region=got.next;report('back',i,kind)
  }
 }
}
// The body network sees people in shelves and cans, and is sure of it. A piece of body track is only kept when the
// app's object finder, a different network, also finds a person around its shoulders on half of a few of its frames.
async function confirm(list,video,find){
 const kept=[]
 for(const t of list){
  if(t.frames.size<LAST.body[0])continue
  const at=[...t.frames.keys()].sort((a,b)=>a-b),looks=[.1,.3,.5,.7,.9].map(q=>at[Math.floor(q*at.length)])
  let yes=0,no=0
  for(const i of looks){
   const rgb=await video.get(i),p=t.frames.get(i).pts,x=(p[11][0]+p[12][0])/2/video.size[0],y=(p[11][1]+p[12][1])/2/video.size[1]
   if((await find(rgb,video.size,.5)).some(d=>d.label==='person'&&x>=d.box[0]&&x<=d.box[2]&&y>=d.box[1]-.05&&y<=d.box[3]+.05))yes++
   else no++
   if(yes>=3||no>=3)break
  }
  if(yes>no)kept.push(t)
 }
 return kept
}
// Identities, their person and their side. parts: {kind: [identity]}
function people(pieces,most){
 const parts={}
 for(const [kind,list] of Object.entries(pieces)){
  const good=list.filter(t=>t.frames.size>=Math.min(LAST[kind][0],t.total)&&mean([...t.frames.values()].map(v=>v.score))>=LAST[kind][1])
  // The side the network answers is the person's own, checked against the arm it hangs from.
  if(kind==='hand')for(const t of good)t.side=G.median([...t.frames.values()].map(v=>v.right))>.5?'right':'left'
  parts[kind]=G.identities(good,most[kind]).sort((a,b)=>Math.min(...a.frames.keys())-Math.min(...b.frames.keys())||[...a.frames.values()][0].x-[...b.frames.values()][0].x)
 }
 const bodies=parts.body||[],faces=parts.face||[]
 bodies.forEach((b,n)=>b.person=n+1)
 // Median distance, in sizes of the part, from a part to a point of a body over the frames they share.
 const apart=(id,other,point)=>{
  const d=[]
  for(const [i,v] of id.frames){const o=other.frames.get(i),p=o&&point(o,v);if(p)d.push(Math.hypot(v.x-p[0],v.y-p[1])/v.size)}
  return d.length?G.median(d):Infinity
 }
 let count=bodies.length
 const taken=new Set()
 for(const f of faces){
  let best=null,cost=2
  for(const b of bodies){const d=apart(f,b,o=>o.pts[0]);if(d<cost&&!taken.has(b.person)){cost=d;best=b}}
  f.person=best?best.person:++count
  taken.add(f.person)
 }
 const hands=parts.hand||[],wrists=[[15,'left'],[16,'right']]
 for(const h of hands){
  // The hand's wrist against the wrists of the bodies: they say both whose hand it is and which.
  let best=null,cost=.8
  for(const b of bodies)for(const [k,side] of wrists){
   const d=[]
   for(const [i,v] of h.frames){const o=b.frames.get(i);if(o&&o.ok[k])d.push(Math.hypot(v.pts[0][0]-o.pts[k][0],v.pts[0][1]-o.pts[k][1])/v.size)}
   if(d.length>.3*h.frames.size&&G.median(d)<cost){cost=G.median(d);best={b,side}}
  }
  const votes=[...h.frames.values()].map(v=>v.right),sure=Math.abs(G.median(votes)-.5)
  h.side=G.median(votes)>.5?'right':'left';h.sure=sure
  if(best){h.person=best.b.person;if(sure<.3)h.side=best.side}
  else{
   let who=null,far=Infinity
   for(const o of [...bodies,...faces]){const d=apart(h,o,v=>[v.x,v.y]);if(d<far){far=d;who=o}}
   h.person=who?who.person:1
  }
 }
 // One person has one right and one left hand: of two seen together on the same side the less sure one is the other.
 for(const a of hands)for(const b of hands){
  if(a!==b&&a.person===b.person&&a.side===b.side&&a.sure>=b.sure&&[...b.frames.keys()].some(i=>a.frames.has(i)))b.side=b.side==='left'?'right':'left'
 }
 // The hand network, on its own, finding a hand where the body puts a doubtful wrist confirms that wrist.
 for(const b of bodies)for(const [i,v] of b.frames){
  for(const k of [15,16])if(!v.ok[k]&&v.seen[k]>.5&&hands.some(h=>{const o=h.frames.get(i);return o&&h.person===b.person&&Math.hypot(o.pts[0][0]-v.pts[k][0],o.pts[0][1]-v.pts[k][1])<.35*o.size}))v.ok[k]=true
 }
 return parts
}

const FINGERS=['polegar','indicador','médio','anelar','mínimo']
const HAND_LABELS=['Pulso',...FINGERS.flatMap(f=>['base','1ª junta','2ª junta','ponta'].map(p=>'Dedo '+f+': '+p))]
const HAND_ENGLISH=['Wrist',...['Thumb','Index finger','Middle finger','Ring finger','Pinky'].flatMap(f=>['base','joint 1','joint 2','tip'].map(p=>f+': '+p))]
const BODY_LABELS='Nariz,Olho esquerdo (dentro),Olho esquerdo,Olho esquerdo (fora),Olho direito (dentro),Olho direito,Olho direito (fora),Orelha esquerda,Orelha direita,Boca (esquerda),Boca (direita),Ombro esquerdo,Ombro direito,Cotovelo esquerdo,Cotovelo direito,Pulso esquerdo,Pulso direito,Mindinho esquerdo,Mindinho direito,Indicador esquerdo,Indicador direito,Polegar esquerdo,Polegar direito,Quadril esquerdo,Quadril direito,Joelho esquerdo,Joelho direito,Tornozelo esquerdo,Tornozelo direito,Calcanhar esquerdo,Calcanhar direito,Pé esquerdo,Pé direito'.split(',')
const BODY_ENGLISH='Nose,Left eye (inner),Left eye,Left eye (outer),Right eye (inner),Right eye,Right eye (outer),Left ear,Right ear,Mouth (left),Mouth (right),Left shoulder,Right shoulder,Left elbow,Right elbow,Left wrist,Right wrist,Left pinky,Right pinky,Left index,Right index,Left thumb,Right thumb,Left hip,Right hip,Left knee,Right knee,Left ankle,Right ankle,Left heel,Right heel,Left foot,Right foot'.split(',')
const FACE_ENGLISH={1:'Nose',4:'Nose tip',13:'Upper lip',14:'Lower lip',33:'Right eye (outer)',133:'Right eye (inner)',152:'Chin',151:'Forehead',263:'Left eye (outer)',362:'Left eye (inner)',468:'Right iris',473:'Left iris'}
const FACE_NAMES={1:'Nariz',4:'Ponta do nariz',13:'Lábio superior',14:'Lábio inferior',33:'Olho direito (fora)',133:'Olho direito (dentro)',152:'Queixo',151:'Testa',263:'Olho esquerdo (fora)',362:'Olho esquerdo (dentro)',468:'Íris direita',473:'Íris esquerda'}
const FACE_LABELS=Array.from({length:478},(_,i)=>FACE_NAMES[i]||'Rosto '+i)
const FACE_LABELS_ENGLISH=Array.from({length:478},(_,i)=>FACE_ENGLISH[i]||'Face '+i)
const labels=kind=>kind==='hand'?L(HAND_LABELS,HAND_ENGLISH):kind==='face'?L(FACE_LABELS,FACE_LABELS_ENGLISH):L(BODY_LABELS,BODY_ENGLISH)
const chain=(s,closed)=>{const v=s.split(' ').map(Number);return v.slice(1).map((b,i)=>[v[i],b]).concat(closed?[[v.at(-1),v[0]]]:[])}
const LINKS={
 hand:['0 1 2 3 4','0 5 6 7 8','9 10 11 12','13 14 15 16','0 17 18 19 20','5 9 13 17'].flatMap(s=>chain(s)),
 body:['11 12','11 13 15','12 14 16','11 23 25 27 29 31','12 24 26 28 30 32','23 24','15 17 19 15 21','16 18 20 16 22','8 6 5 4 0 1 2 3 7','10 9'].flatMap(s=>chain(s)),
 face:[...chain('10 338 297 332 284 251 389 356 454 323 361 288 397 365 379 378 400 377 152 148 176 149 150 136 172 58 132 93 234 127 162 21 54 103 67 109',true),
  ...chain('33 7 163 144 145 153 154 155 133 173 157 158 159 160 161 246',true),...chain('263 249 390 373 374 380 381 382 362 398 384 385 386 387 388 466',true),
  ...chain('70 63 105 66 107'),...chain('300 293 334 296 336'),...chain('61 146 91 181 84 17 314 405 321 375 291 409 270 269 267 0 37 39 40 185',true),...chain('168 6 197 195 5 4 1')]
}
// Anchors: name, the points whose mean it is, and the outward direction of the surface (head axes) if it can hide.
const POINTS={
 face:[['Nariz',[4],[0,-.15,-1]],['Olho esquerdo',[263,362],[.42,.13,-.9]],['Olho direito',[33,133],[-.42,.13,-.9]],['Boca',[13,14],[0,0,-1]],['Queixo',[152],[0,.69,-.72]],['Testa',[151],[0,-.25,-.97]]],
 hand:[['pulso',[0]],['palma',[0,5,9,13,17]],...FINGERS.map((f,i)=>['ponta do '+f,[4*i+4]])],
 body:[...[[11,'Ombro'],[13,'Cotovelo'],[15,'Pulso'],[23,'Quadril'],[25,'Joelho'],[27,'Tornozelo']].flatMap(([i,n])=>[[n+' esquerdo',[i]],[n+' direito',[i+1]]]),['Centro do peito',[11,12]]]
}
// The names above are also how the code knows each anchor; in English they are only translated on the way out.
const ENGLISH={Cabeça:'Head',Nariz:'Nose','Olho esquerdo':'Left eye','Olho direito':'Right eye',Boca:'Mouth',Queixo:'Chin',Testa:'Forehead',pulso:'wrist',palma:'palm','Centro do peito':'Chest center',
 ...Object.fromEntries(['thumb','index','middle','ring','pinky'].map((f,i)=>['ponta do '+FINGERS[i],f+' tip'])),
 ...Object.fromEntries([['Ombro','shoulder'],['Cotovelo','elbow'],['Pulso','wrist'],['Quadril','hip'],['Joelho','knee'],['Tornozelo','ankle']].flatMap(([pt,en])=>[[pt+' esquerdo','Left '+en],[pt+' direito','Right '+en]]))}
const say=label=>L(label,ENGLISH[label])
const V0={hand:.015,face:.01,body:.008}

// Jitter is taken out of each point by itself: a finger moves while the palm rests.
function steady(kind,frames,frame){
 const out=frames.slice()
 for(const [from,to] of G.runs(frames)){
  const run=frames.slice(from,to),size=G.median(run.map(v=>v.size))
  const pts=run.map(v=>v.pts.map(p=>p.slice()))
  for(let k=0;k<pts[0].length;k++){
   const rows=run.map(v=>v.pts[k]),done=G.smooth(rows,G.speeds(rows),V0[kind]*size)
   done.forEach((p,i)=>pts[i][k]=p)
  }
  run.forEach((v,i)=>out[from+i]={...v,pts:pts[i]})
 }
 return out
}
// Distance from apparent size: pixels per metre between the picture and the network's metric points.
function distance(f,v,use){
 const p=use.map(i=>v.pts[i]),w=use.map(i=>v.world[i]),mid=a=>[mean(a.map(q=>q[0])),mean(a.map(q=>q[1]))],mp=mid(p),mw=mid(w)
 const spread=(a,m)=>a.reduce((s,q)=>s+(q[0]-m[0])**2+(q[1]-m[1])**2,0)
 return f*Math.sqrt(spread(w,mw)/spread(p,mp))
}
// The head from its rigid points. The network only guesses the points on the side turned away, so after a first fit
// only the ones facing the camera are used (surface direction taken as the direction from the head's middle).
function headPose(cam,pts,from){
 const fit=(ids,start)=>G.pnp(cam,ids.map(i=>G.FACE[i]),ids.map(i=>pts[i]),start)
 const all=Object.keys(G.FACE)
 let pose=fit(all,from)
 for(let n=0;n<2&&pose;n++){
  const facing=all.filter(i=>{
   const [x,y,z]=G.FACE[i],p=G.mv(pose.R,G.FACE[i]).map((c,k)=>c+pose.t[k]),m=G.mv(pose.R,[x,y/2,z])
   return (m[0]*p[0]+m[1]*p[1]+m[2]*p[2])/(Math.hypot(...p)*Math.hypot(x,y/2,z))<.3
  })
  if(facing.length>=8)pose=fit(facing,pose)||pose
 }
 return pose
}
// Depth of each frame (metres) and, for faces, the head pose. Depth is smoothed hard: size jitters, heads do not.
function measure(kind,frames,cam,[W,H]){
 const out=frames.map(()=>null)
 for(const [from,to] of G.runs(frames)){
  let last
  const run=frames.slice(from,to).map(v=>{
   if(kind==='face'){
    let pose=last&&headPose(cam,v.pts,last)
    if(!pose||pose.error>.04*v.size)pose=headPose(cam,v.pts)
    last=pose
    return {Z:pose.t[2],pose}
   }
   const use=v.pts.map((_,i)=>i).filter(i=>kind==='hand'||v.ok[i])
   return {Z:distance(cam.f,v,use.length>3?use:v.pts.map((_,i)=>i))}
  })
  const path=frames.slice(from,to).map(v=>[v.x,v.y]),size=G.median(frames.slice(from,to).map(v=>v.size))
  const speed=G.speeds(path).map(s=>s/size)
  const Z=G.smooth(run.map(r=>[r.Z]),speed,.03,4)
  let poses
  if(kind==='face'){
   const rows=run.map(r=>[...r.pose.R,r.pose.t[0],r.pose.t[1]])
   const turn=run.map((r,i)=>G.angle(run[Math.max(0,i-3)].pose.R,run[Math.min(run.length-1,i+3)].pose.R)/6)
   poses=G.smooth(rows,turn,.8,2).map((row,i)=>({R:G.orthonormal(row.slice(0,9)),t:[row[9]*Z[i][0]/run[i].Z,row[10]*Z[i][0]/run[i].Z,Z[i][0]],error:run[i].pose.error}))
  }
  run.forEach((r,i)=>out[from+i]={Z:Z[i][0],...poses&&{pose:poses[i]}})
 }
 return out
}
const inside=(p,[W,H])=>p[0]>=0&&p[1]>=0&&p[0]<W&&p[1]<H
// The entry of one identity and its anchors. unit = camera-scene units per metre.
function entry(kind,id,total,size,grid,cam,unit,name,anchorName){
 const [W,H]=size,raw=Array.from({length:total},(_,i)=>id.frames.get(i)||null)
 const frames=steady(kind,raw),measured=measure(kind,frames,cam,size),scale=grid[0]/W
 const seen=(v,i)=>inside(v.pts[i],size)&&(kind!=='body'||v.ok[i])
 const box=b=>b.map((v,i)=>round(Math.max(0,Math.min(1,v/size[i%2])),1e4))
 const boxOf=v=>box(extent(v.pts.filter((_,i)=>seen(v,i)).concat(v.pts.every((_,i)=>!seen(v,i))?v.pts:[])))
 const track=frames.map((v,i)=>{
  if(!v)return null
  const Z=measured[i].Z,z=kind==='face'?v.pts.map(p=>p[2]*Z/cam.f):v.world.map(p=>p[2]),mid=mean(z)
  return {points:v.pts.map((p,k)=>[round(p[0]/W),round(p[1]/H),round(z[k]-mid),+seen(v,k)]),box:boxOf(v),score:round(v.score,1e3),...measured[i].pose&&{R:measured[i].pose.R.map(x=>round(x,1e6))}}
 })
 const anchor=(label,rotation,at)=>{
  const list=frames.map((v,i)=>{
   const got=v&&at(v,measured[i],track[i])
   return got?{t:got.t.map(x=>round(x*unit)),R:got.R||null,spin:false,box:track[i].box,error:round(got.error||0,100)}:null
  })
  // A point that shows up for a blink is noise, not an anchor.
  for(const [from,to] of G.runs(list))if(to-from<5)list.fill(null,from,to)
  return list.some(Boolean)?{name:label,shape:'point',size:[0,0,0],distance:'estimated',rotation,frames:list}:null
 }
 const ray=(x,y,Z)=>[(x-cam.cx)*Z/cam.f,(y-cam.cy)*Z/cam.f,Z]
 const anchors=[]
 if(kind==='face')anchors.push(anchor(anchorName(say('Cabeça')),'full',(v,m,t)=>({t:m.pose.t,R:t.R,error:m.pose.error*scale})))
 for(const [label,use,out] of POINTS[kind]){
  anchors.push(anchor(anchorName(say(label)),'none',(v,m)=>{
   if(!use.every(k=>seen(v,k)))return null
   let x=mean(use.map(k=>v.pts[k][0])),y=mean(use.map(k=>v.pts[k][1])),Z=m.Z
   if(label==='Centro do peito'){
    // Below the middle of the shoulders, square to their line, toward the feet.
    const [a,b]=[v.pts[11],v.pts[12]];x+=.3*(b[1]-a[1]);y+=.3*(a[0]-b[0])
   }
   if(kind==='face'){
    const c=G.mv(m.pose.R,G.FACE[use.length===1&&G.FACE[use[0]]?use[0]:4]),p=ray(x,y,m.pose.t[2])
    // A part turned away from the camera is hidden: its point is a guess.
    if(out){const n=G.mv(m.pose.R,out);if((n[0]*p[0]+n[1]*p[1]+n[2]*p[2])/Math.hypot(...p)>(label.startsWith('Olho')?-.3:-.15))return null}
    if(use.length===1&&G.FACE[use[0]])Z=m.pose.t[2]+c[2]
    else Z=m.pose.t[2]+G.mv(m.pose.R,G.head(label==='Boca'?[0,-4.27,5.3]:label==='Queixo'?[0,-9.4,4.26]:[label==='Olho esquerdo'?3.15:-3.15,2.62,3.47]))[2]
   }else Z=m.Z+mean(use.map(k=>v.world[k][2]))-mean(v.world.filter((_,k)=>kind!=='body'||v.ok[k]).map(p=>p[2]))
   return {t:ray(x,y,Z)}
  }))
 }
 return {track:{name,kind,side:kind==='hand'?id.side:null,person:id.person,labels:labels(kind),links:LINKS[kind],frames:track},anchors:anchors.filter(Boolean),measured}
}

// The whole work on one video. say(part,step,frame,total) reports progress.
async function run(input,camera,request,say){
 const wanted={hands:'hand',face:'face',body:'body'},asked=(request.parts||Object.keys(wanted)).map(p=>wanted[p]).filter(Boolean)
 if(!asked.length)throw Error(L('Nenhuma parte pedida.','No part was asked for.'))
 const count=Math.max(1,Math.min(6,Math.round(request.people||2)))
 // The body also tells where to look for hands and faces and whose they are, asked for or not.
 const kinds=['body','face','hand'].filter(k=>k==='body'||asked.includes(k)),most={body:count,face:count,hand:2*count}
 const stretch=range(),full=open(input,200e6),{size}=full,[W,H]=size,net=models()
 const total=camera?camera.frames.length:open.count(input)
 const [from,to]=stretch?[stretch[0],Math.min(stretch[1],total-1)]:[0,total-1]
 if(from>=to)throw Error(L('Trecho fora do vídeo.','The range is outside the video.'))
 const part=k=>k==='hand'?'hands':k
 let pieces,frames,video
 const report=(step,i,kind)=>{if(i%10===0||step==='follow'&&i===video.real.length-1)for(const k of kind?[kind]:asked)say(part(k),step,video.real[i]-from+1,to-from+1)}
 try{
  // The pictures of the stretch, each once: a repeated frame is neither looked at nor counted as standing still.
  video=await open.distinct(full,total,[from,to])
  const pictures=(async function*(){for(let k=0;k<video.real.length;k++){const rgb=await video.get(k);if(rgb)yield rgb}})()
  ;({pieces,total:frames}=await forward(net,kinds,most,pictures,size,report))
  for(const list of Object.values(pieces))for(const t of list)t.total=frames
  await backward(net,pieces,video,report)
  pieces.body=await confirm(pieces.body,video,ai.dfine())
 }finally{await full.close()}
 const found=people(pieces,most)
 const f=camera?camera.f*W/camera.width:.9*Math.max(W,H),cam={f,cx:W/2,cy:H/2}
 const grid=camera?[camera.width,camera.height]:decode.grid(W,H)
 // Metres into the units of the camera's scene, one factor for everybody: the typical part lands at the cloud's depth.
 const distances=[]
 for(const kind of asked)for(const id of found[kind]||[])for(const v of id.frames.values())distances.push(kind==='face'?f*.0889/Math.hypot(...[0,1,2].map(k=>v.pts[263][k]-v.pts[33][k])):distance(f,v,v.pts.map((_,i)=>i)))
 const unit=distances.length?depth(camera)/G.median(distances):1
 const tracks=[],anchors=[]
 const persons=Math.max(0,...asked.flatMap(k=>(found[k]||[]).map(i=>i.person)))
 for(const person of Array.from({length:persons},(_,i)=>i+1))for(const kind of ['body','face','hand']){
  if(!asked.includes(kind))continue
  for(const id of (found[kind]||[]).filter(i=>i.person===person).sort((a,b)=>String(b.side).localeCompare(String(a.side)))){
   const number=persons>1?' '+person:''
   let name=(kind==='hand'?id.side==='right'?L('Mão direita','Right hand'):L('Mão esquerda','Left hand'):kind==='face'?L('Rosto','Face'):L('Corpo','Body'))+number
   while(tracks.some(t=>t.name===name))name+=L(' (outra)',' (other)')
   const label=l=>kind==='hand'?name+': '+l:l+number
   const got=entry(kind,id,frames,size,grid,cam,unit,name,label)
   tracks.push({id:tracks.length+1,...got.track})
   for(const a of got.anchors)anchors.push({id:1001+anchors.length,track:tracks.length,...a})
  }
 }
 // Back to the frames of the video.
 for(const t of [...tracks,...anchors])t.frames=open.spread(t.frames,video.of)
 return {version:1,width:grid[0],height:grid[1],f:camera?camera.f:.9*Math.max(...grid),focal:camera?camera.focal:'presumida',camera:camera?'tracked':'still',...stretch&&{range:[from,to]},tracks,anchors}
}
async function main(){
 const [,,video,cameraFile,requestFile,out]=process.argv
 if(!out)throw Error(L('Uso: anatomy.cjs <video> <camera.json|-> <pedido.json> <saida.json>','Usage: anatomy.cjs <video> <camera.json|-> <request.json> <output.json>'))
 if(fs.existsSync(out))throw Error('Output exists: '+out)
 const read=file=>JSON.parse(fs.readFileSync(file,'utf8').replace(/^﻿/,''))
 const result=await run(path.resolve(video),cameraFile==='-'?null:read(cameraFile),read(requestFile),(part,step,frame,total)=>process.stdout.write(JSON.stringify({part,step,frame,total})+'\n'))
 if(!result.tracks.length){console.error(L('Não vi mãos, rosto nem corpo no vídeo.','No hands, face or body found in the video.'));process.exitCode=7;return}
 fs.writeFileSync(out,JSON.stringify(result),{flag:'wx'})
}
// The app reads this line and does not wait for a process that hangs while closing.
if(require.main===module)main().catch(e=>{console.error(e.message||String(e));process.exitCode=1})
 .then(()=>process.stdout.write(JSON.stringify({finished:process.exitCode||0})+'\n'))
module.exports={run,models,people,entry,windows,visible,labels,say,POINTS}
