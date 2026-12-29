const {test}=require('node:test')
const assert=require('node:assert/strict')
const fs=require('node:fs'),os=require('node:os'),path=require('node:path'),vm=require('node:vm')
const processApi=require('node:child_process')
const spawnSync=processApi.spawnSync
let info={}
const log=({w=1920,h=1080,sar='1:1',fps='29.97'})=>`Input #0, mov, from 'x':
  Stream #0:0: Video: h264, yuv420p, ${h}x${w}, 25 fps
Output #0, rawvideo, to 'NUL':
  Stream #0:0(und): Video: rawvideo (I420 / 0x30323449), yuv420p(tv, progressive), ${w}x${h} [SAR ${sar} DAR 16:9], q=2-31, 200 kb/s, ${fps} fps, 30k tbn`
const stats=(n,tick=1001,base=30000)=>Array.from({length:n},(_,i)=>`${i*tick+500} 1/${base}`).join('\r\n')
processApi.spawnSync=(bin,args)=>{
 assert.equal(args[args.indexOf('-protocol_whitelist')+1],'file')
 return info.fail?{status:1,stderr:'',stdout:''}:{status:0,stderr:info.log??log(info),stdout:info.stdout??stats(info.n)}
}
const {timing,scene,script,run}=require('./after.cjs')
const {inspect,grid}=require('./decoder.cjs')
processApi.spawnSync=spawnSync
// Same path as the real app: FFmpeg log and frame stamps in, size and times out.
function parse(opts,stdout){info={...opts,stdout};return timing(inspect('x.mp4',[]))}

const mul=(A,B)=>[0,1,2].flatMap(r=>[0,1,2].map(c=>[0,1,2].reduce((s,k)=>s+A[3*r+k]*B[3*k+c],0)))
const rx=a=>[1,0,0,0,Math.cos(a),-Math.sin(a),0,Math.sin(a),Math.cos(a)]
const ry=a=>[Math.cos(a),0,Math.sin(a),0,1,0,-Math.sin(a),0,Math.cos(a)]
const rz=a=>[Math.cos(a),-Math.sin(a),0,Math.sin(a),Math.cos(a),0,0,0,1]
const close=(a,b,e=1e-6)=>assert.ok(Math.abs(a-b)<e,a+' != '+b)
// Known world-to-camera poses and points on the 480 x 270 grid.
function synthetic(n=12,[W,H]=[480,270]){
 const cloud=[]
 for(let i=0;i<120;i++)cloud.push([(i%12-5.5)*.22,(Math.floor(i/12)-4.5)*.14,3+(i*7%11)*.2])
 const frames=Array.from({length:n},(_,i)=>({C:[i*.05,-i*.02,i*.03],R:mul(rz(i*.02),mul(rx(-i*.01),ry(-i*.03))),inliers:99}))
 return {f:432,width:W,height:H,scale:'relative',cloud,frames}
}
function pixel(d,i,X){
 const {C,R}=d.frames[i],q=[0,1,2].map(r=>[0,1,2].reduce((s,k)=>s+R[3*r+k]*(X[k]-C[k]),0))
 return [d.width/2+d.f*q[0]/q[2],d.height/2+d.f*q[1]/q[2]]
}
// Minimal After Effects: records what the generated script really builds.
function after(code,exists=true){
 const layers=[],result={layers}
 const layer=kind=>{
  const props={}
  const property=name=>props[name]??={property,keys:[],holds:[],
   setValue(v){this.value=v},
   setValueAtTime(t,v){this.keys.push([t,v])},
   setValuesAtTimes(t,v){assert.equal(t.length,v.length);this.keys=Array.from(t,(x,i)=>[x,v[i]])},
   setInterpolationTypeAtKey(k,i,o){assert.ok(k>=1&&k<=this.keys.length);assert.deepEqual([i,o],['linear','hold']);this.holds.push(k)}}
  const l={kind,property};layers.push(l);return l
 }
 const project={importFile:o=>Object.assign(o,{mainSource:{}}),bitsPerChannel:8,workingSpace:'',items:{addComp:(name,w,h,par,duration,fps)=>{
  Object.assign(result,{w,h,par,duration,fps})
  return {layers:{add:item=>Object.assign(layer('video'),{item}),addNull:()=>layer('null'),addCamera:()=>layer('camera')},openInViewer(){result.open=true}}
 }}}
 function File(name){result.file=name;this.exists=exists}
 File.openDialog=()=>null
 vm.runInNewContext(code,{app:{project,beginUndoGroup(){},endUndoGroup(){result.done=true}},File,ImportOptions:function(f){this.file=f},
  MarkerValue:function(c){this.comment=c},AutoOrientType:{NO_AUTO_ORIENT:'none'},KeyframeInterpolationType:{LINEAR:'linear',HOLD:'hold'}})
 return result
}
const video=(n,opts={})=>parse(opts,stats(n))

test('nulls land on the measured pixels through the exported camera',()=>{
 for(const [w,h] of [[1920,1080],[3840,2160],[480,270],[1080,1920],[1080,1080],[1440,1080],[2048,858]]){
  const d=synthetic(12,grid(w,h)),ae=after(script(scene(d,video(12,{w,h}),'C:/take.mp4')))
  assert.deepEqual([ae.w,ae.h,ae.par,ae.open,ae.done],[w,h,1,true,true])
  const cam=ae.layers.find(l=>l.kind==='camera'),nulls=ae.layers.filter(l=>l.kind==='null')
  assert.equal(cam.autoOrient,'none');assert.equal(nulls.length,30)
  assert.equal(new Set(nulls.map(l=>l.name)).size,30)
  const pos=cam.property('ADBE Position').keys,rot=cam.property('ADBE Orientation').keys,zoom=cam.property('ADBE Camera Zoom').value
  assert.equal(pos.length,12)
  for(let i=0;i<12;i++){
   const wanted=d.cloud.map(X=>pixel(d,i,X).map((v,k)=>k?h/2+(v-d.height/2)*w/d.width:v*w/d.width))
   const [a,b,c]=rot[i][1].map(v=>v*Math.PI/180),M=mul(rx(a),mul(ry(b),rz(c)))
   close(pos[i][0],i*1001/30000,1e-12)
   for(const l of nulls){
    assert.equal(l.threeDLayer,true)
    const v=l.property('ADBE Position').value.map((x,k)=>x-pos[i][1][k])
    const q=[0,1,2].map(k=>M[k]*v[0]+M[3+k]*v[1]+M[6+k]*v[2])
    assert.ok(q[2]>0)
    const x=w/2+zoom*q[0]/q[2],y=h/2+zoom*q[1]/q[2]
    assert.ok(Math.min(...wanted.map(p=>Math.hypot(p[0]-x,p[1]-y)))<1e-6)
   }
  }
 }
})
test('long shots keep nulls in view from start to end',()=>{
 const n=100,d=synthetic(n)
 d.frames=d.frames.map((_,i)=>({C:[i*.1,0,0],R:[1,0,0,0,1,0,0,0,1]}))
 d.frames[50]=null;d.cloud=[];d.seen=[]
 for(let k=0;k<400;k++){const X=[k*.03-1,(k*7%11-5)*.1,3+k%3];const s=d.frames.flatMap((p,i)=>p&&Math.abs(432*(X[0]-p.C[0])/X[2])<235?[i]:[]);if(s.length){d.cloud.push(X);d.seen.push([s[0],s.at(-1)])}}
 const s=scene(d,video(n),'x')
 assert.ok(s.points.length>10&&s.points.length<=130)
 s.pos.forEach(C=>assert.ok(s.points.filter(P=>Math.abs(s.zoom*(P[0]-C[0])/(P[2]-C[2]))<s.w/2).length>=5))
 assert.throws(()=>scene({...d,seen:[[0,1]]},video(n),'x'),/danificado/)
})
test('a long shot file with every point always in view still gets the full set of nulls',()=>{
 const d=synthetic()
 d.seen=d.cloud.map(()=>[0,11])
 const s=scene(d,video(12),'x')
 assert.equal(s.points.length,30)
 assert.equal(new Set(s.points.map(String)).size,30)
})
test('the scene starts at the default camera with its middle on the comp center',()=>{
 const d=synthetic(),A=mul(rx(.4),ry(1.1)),shift=[5,-3,8]
 // The same shot in any other world frame must give the same composition.
 const T=X=>[0,1,2].map(r=>[0,1,2].reduce((s,k)=>s+A[3*r+k]*X[k],0)+shift[r]),At=[0,1,2].flatMap(r=>[0,1,2].map(c=>A[3*c+r]))
 const other={...d,cloud:d.cloud.map(T),frames:d.frames.map(p=>({C:T(p.C),R:mul(p.R,At)}))}
 const a=scene(d,video(12),'x'),b=scene(other,video(12),'x')
 ;[960,540,-a.zoom].forEach((v,k)=>close(a.pos[0][k],v));a.rot[0].forEach(v=>close(v,0))
 const z=a.points.map(p=>p[2]).sort((x,y)=>x-y)
 assert.ok(z[0]<0&&z.at(-1)>0&&z[0]>-a.zoom)
 a.pos.flat().forEach((v,i)=>close(v,b.pos.flat()[i],1e-5));a.rot.flat().forEach((v,i)=>close(v,b.rot.flat()[i],1e-5))
})
test('deep scenes stay compact',()=>{
 const d=synthetic();d.cloud=d.cloud.map(([x,y],i)=>{const z=i%3?3:12;return [x*z/4,y*z/4,z]})
 const s=scene(d,video(12),'x'),far=Math.max(...s.points.map(p=>p[2]+s.zoom))
 close(far,1.25*s.zoom);close(s.pos[0][2],-s.zoom)
})
test('orientation survives a 90 degree pan',()=>{
 for(const angle of [Math.PI/2,-Math.PI/2]){
  const d=synthetic(2);d.frames=[{C:[0,0,0],R:[1,0,0,0,1,0,0,0,1]},{C:[0,0,0],R:mul(rz(.3),ry(angle))}]
  const X=[0,1,2].map(k=>d.frames[1].R[6+k]*3+(k===2?.5:0));d.cloud=[X]
  const [a,b,c]=scene(d,video(2),'x').rot[1].map(v=>v*Math.PI/180)
  mul(rx(a),mul(ry(b),rz(c))).forEach((v,i)=>close(v,d.frames[1].R[3*(i%3)+Math.floor(i/3)]))
 }
})
test('unmeasured frames get no keys, a hold and a marker',()=>{
 const d=synthetic()
 for(const i of [0,4,5,11])d.frames[i]=null
 const ae=after(script(scene(d,video(12),'x'))),cam=ae.layers.find(l=>l.kind==='camera'),t=i=>i*1001/30000
 for(const name of ['ADBE Position','ADBE Orientation']){
  const p=cam.property(name)
  assert.deepEqual(p.keys.map(k=>Math.round(k[0]/t(1))),[1,2,3,6,7,8,9,10])
  assert.deepEqual(p.holds,[3,8])
 }
 const marks=cam.property('ADBE Marker').keys
 assert.equal(marks.length,3)
 ;[[0,1],[4,2],[11,1]].forEach(([i,n],j)=>{close(marks[j][0],t(i));close(marks[j][1].duration,t(n));assert.equal(marks[j][1].comment,'sem medida')})
})
test('frame rate, anamorphic size and variable timing',()=>{
 assert.equal(video(3).fps,30000/1001)
 assert.equal(video(3,{fps:'23.98'}).fps,24000/1001)
 assert.equal(video(3,{fps:'25'}).fps,25)
 const hdv=video(2,{w:1440,sar:'4:3'});assert.deepEqual([hdv.w,hdv.h],[1920,1080])
 // Matroska rounds to milliseconds: keep the exact grid.
 assert.deepEqual(parse({fps:'30'},'0 1/1000\n33 1/1000\n67 1/1000').times,[0,1/30,2/30])
 assert.deepEqual(parse({fps:'30'},'0 1/1000\n33 1/1000\n167 1/1000').times,[0,.033,.167])
 assert.throws(()=>parse({},'0 1/30\n0 1/30'),/fora de ordem/)
 assert.throws(()=>parse({log:''},'0 1/30'),/resolução/)
})
test('analysis grid follows the aspect ratio',()=>{
 for(const [w,h] of [[1920,1080],[3840,2160],[1280,720]])assert.deepEqual(grid(w,h),[480,270])
 assert.deepEqual(grid(1080,1920),[270,480]);assert.deepEqual(grid(1080,1080),[480,480]);assert.deepEqual(grid(1440,1080),[480,360])
 for(const [w,h] of [[2048,858],[1998,1080],[1366,768],[848,480],[1920,1088],[1206,2622]]){
  const [W,H]=grid(w,h)
  assert.ok(Math.max(W,H)<=480&&Math.max(W,H)>=440)
  assert.ok(Math.abs(W*h/(H*w)-1)<.002,w+'x'+h)
 }
})
test('bad inputs are refused',()=>{
 const d=synthetic(),ok=video(12)
 assert.throws(()=>scene({frames:[{observed:[]}]},ok,'x'),/modo câmera/)
 assert.throws(()=>scene({...d,cloud:[[1,null,2]]},ok,'x'),/danificado/)
 assert.throws(()=>scene(d,video(11),'x'),/11 quadros/)
 assert.throws(()=>scene(d,video(12,{w:1080,h:1920}),'x'),/outro formato/)
 const old=synthetic();delete old.width;delete old.height
 assert.equal(scene(old,ok,'x').zoom,1728)
 assert.throws(()=>scene(old,video(12,{w:1080,h:1920}),'x'),/outro formato/)
 assert.throws(()=>scene(d,video(12,{fps:'120'}),'x'),/não aceita/)
 assert.throws(()=>scene({...d,frames:d.frames.map(()=>null)},ok,'x'),/nenhum quadro/)
})
test('accents, spaces, percent signs and existing files',()=>{
 const dir=fs.mkdtempSync(path.join(os.tmpdir(),'mov3d ação 你 '))
 try{
  const json=path.join(dir,'câmera 1.json'),take=path.join(dir,"plano d'água 100%20.mp4"),out=path.join(dir,'saída.jsx')
  fs.writeFileSync(json,JSON.stringify(synthetic()));info={n:12}
  run(json,take,out)
  const code=fs.readFileSync(out,'utf8')
  assert.match(code,/^[\x00-\x7f]*$/)
  assert.equal(path.normalize(decodeURI(after(code).file)),take)
  assert.equal(after(code,false).layers.length,0)
  assert.throws(()=>run(json,take,out),/já existe/)
  assert.equal(fs.readFileSync(out,'utf8'),code)
  assert.throws(()=>run(json,take,path.join(dir,'x.json')),/Uso/)
  info={fail:true}
  assert.throws(()=>run(json,take,path.join(dir,'y.jsx')),/ler o vídeo/)
  assert.equal(fs.existsSync(path.join(dir,'y.jsx')),false)
 }finally{fs.rmSync(dir,{recursive:true})}
})
test('a camera that only turns exports as a still camera that rotates',()=>{
 const d=synthetic()
 d.motion='rotation';d.focal='medida'
 d.frames=d.frames.map((p,i)=>({C:[0,0,0],R:ry(i*.03),inliers:99}))
 d.cloud=d.cloud.map(X=>{const l=Math.hypot(...X);return X.map(v=>3*v/l)})
 d.seen=d.cloud.map(()=>[0,11])
 const ae=after(script(scene(d,video(12),'x'))),cam=ae.layers.find(l=>l.kind==='camera'),nulls=ae.layers.filter(l=>l.kind==='null')
 const pos=cam.property('ADBE Position').keys,rot=cam.property('ADBE Orientation').keys,zoom=cam.property('ADBE Camera Zoom').value
 assert.equal(pos.length,12)
 pos.forEach(k=>k[1].forEach((v,j)=>close(v,pos[0][1][j])))
 assert.ok(nulls.length>=10)
 assert.ok(Math.abs(rot[11][1][1])>15)
 for(const i of [0,11]){
  const [a,b,c]=rot[i][1].map(v=>v*Math.PI/180),M=mul(rx(a),mul(ry(b),rz(c)))
  const wanted=d.cloud.map(X=>pixel(d,i,X).map(v=>v*4))
  for(const l of nulls){
   const v=l.property('ADBE Position').value.map((x,k)=>x-pos[i][1][k]),q=[0,1,2].map(k=>M[k]*v[0]+M[3+k]*v[1]+M[6+k]*v[2])
   const x=960+zoom*q[0]/q[2],y=540+zoom*q[1]/q[2]
   assert.ok(Math.min(...wanted.map(p=>Math.hypot(p[0]-x,p[1]-y)))<1e-6)
  }
 }
})

// Objects with known poses in the world of synthetic(): world = C + R' X_cam.
const turn=A=>[0,1,2].flatMap(r=>[0,1,2].map(c=>A[3*c+r]))
const app=(A,v)=>[0,1,2].map(r=>A[3*r]*v[0]+A[3*r+1]*v[1]+A[3*r+2]*v[2])
function withObjects(d,camera='tracked'){
 const n=d.frames.length
 const where=i=>[.3-i*.04,.1+i*.01,3+i*.05],spin=i=>mul(ry(i*.9),rx(.4+i*.1))
 const object=(id,shape,rotation)=>({id,name:'Lata açaí '+id,shape,size:[.1,.2],rotation,frames:d.frames.map((p,i)=>{
  const {C,R}=p||{C:[0,0,0],R:[1,0,0,0,1,0,0,0,1]}
  return {t:app(R,where(i).map((v,k)=>v-C[k])),R:rotation==='none'?null:mul(R,spin(i)),spin:rotation==='full',box:[.4,.4,.5+i*.001,.6],outline:[],error:.2}
 })})
 return {o:{version:1,width:d.width,height:d.height,f:d.f,camera,objects:[object(1,'cylinder','full'),object(2,'other','none')]},where,spin,n}
}
const matrix=v=>{const [a,b,c]=v.map(x=>x*Math.PI/180);return mul(rx(a),mul(ry(b),rz(c)))}
test('object nulls project back to their pixels through the exported camera',()=>{
 for(const [w,h] of [[1920,1080],[1080,1920]]){
  const d=synthetic(12,grid(w,h)),{o,spin}=withObjects(d),info=video(12,{w,h})
  const ae=after(script(scene(d,info,'x',o))),cam=ae.layers.find(l=>l.kind==='camera'),nulls=ae.layers.filter(l=>l.kind==='null')
  assert.equal(nulls.length,32)
  const zoom=cam.property('ADBE Camera Zoom').value,pos=cam.property('ADBE Position').keys,rot=cam.property('ADBE Orientation').keys
  // The same scale and transform as the point nulls: the first camera sets the composition.
  const first=matrix(rot[0][1])
  first.forEach((v,k)=>close(v,[1,0,0,0,1,0,0,0,1][k]))
  for(const [j,obj] of o.objects.entries()){
   const layer=nulls.find(l=>l.name===obj.name),keys=layer.property('ADBE Position').keys
   assert.equal(keys.length,12)
   for(let i=0;i<12;i++){
    close(keys[i][0],pos[i][0])
    const M=matrix(rot[i][1]),q=app(turn(M),Array.from(keys[i][1],(v,k)=>v-pos[i][1][k])),t=obj.frames[i].t
    assert.ok(Math.hypot(w/2+zoom*q[0]/q[2]-(w/2+d.f*w/d.width*t[0]/t[2]),h/2+zoom*q[1]/q[2]-(h/2+d.f*w/d.width*t[1]/t[2]))<.1)
    if(j)continue
    // Seen by the exported camera the null is turned as the object is seen by the real one.
    const seen=mul(turn(M),matrix(layer.property('ADBE Orientation').keys[i][1]))
    seen.forEach((v,k)=>close(v,obj.frames[i].R[k]))
    mul(matrix(layer.property('ADBE Orientation').keys[i][1]),turn(mul(d.frames[0].R,spin(i)))).forEach((v,k)=>close(v,[1,0,0,0,1,0,0,0,1][k]))
   }
   assert.equal(layer.property('ADBE Orientation').keys.length,j?0:12)
   const scale=layer.property('ADBE Scale').keys
   assert.equal(scale.length,j?12:0)
   if(j){close(scale[0][1][0],100);close(scale[11][1][0],100*Math.sqrt(.111/.1)*obj.frames[11].t[2]/obj.frames[0].t[2])}
  }
 }
})
test('object gaps get no keys, a hold and a marker, also where the camera is missing',()=>{
 const d=synthetic(),{o}=withObjects(d)
 for(const i of [5,6])o.objects[0].frames[i]=null
 o.objects[0].frames[0]=null;d.frames[9]=null
 const ae=after(script(scene(d,video(12),'x',o))),layer=ae.layers.find(l=>l.name===o.objects[0].name),t=i=>i*1001/30000
 for(const name of ['ADBE Position','ADBE Orientation']){
  const p=layer.property(name)
  assert.deepEqual(p.keys.map(k=>Math.round(k[0]/t(1))),[1,2,3,4,7,8,10,11])
  assert.deepEqual(p.holds,[4,6])
 }
 const marks=layer.property('ADBE Marker').keys
 assert.deepEqual(marks.map(m=>[Math.round(m[0]/t(1)),Math.round(m[1].duration/t(1)),m[1].comment]),[[0,1,'sem medida'],[5,2,'sem medida'],[9,1,'sem medida']])
 // An object that was never measured gets no null.
 o.objects[0].frames=o.objects[0].frames.map(()=>null)
 assert.equal(scene(d,video(12),'x',o).objects.length,1)
})
test('a still camera exports one fixed key and the objects in front of it',()=>{
 const d=synthetic(),{o}=withObjects(d,'still')
 o.objects[0].frames[3]=null
 const s=scene(null,video(12),'x',o),ae=after(script(s)),cam=ae.layers.find(l=>l.kind==='camera'),zoom=cam.property('ADBE Camera Zoom').value
 assert.equal(cam.property('ADBE Position').keys.length,1)
 ;[960,540,-zoom].forEach((v,k)=>close(cam.property('ADBE Position').keys[0][1][k],v))
 Array.from(cam.property('ADBE Orientation').keys[0][1]).forEach(v=>close(v,0))
 assert.equal(ae.layers.filter(l=>l.kind==='null').length,2)
 const keys=ae.layers.find(l=>l.name===o.objects[0].name).property('ADBE Position').keys
 assert.equal(keys.length,11)
 for(const [time,P] of keys){
  const i=Math.round(time*30000/1001),t=o.objects[0].frames[i].t,z=P[2]+zoom
  close(960+zoom*(P[0]-960)/z,960+1728*t[0]/t[2]);close(540+zoom*(P[1]-540)/z,540+1728*t[1]/t[2])
 }
 assert.throws(()=>scene(null,video(12),'x',{...o,camera:'tracked'}),/outro rastreio/)
 assert.throws(()=>scene(null,video(11),'x',o),/outro vídeo/)
})
test('objects of another tracking or damaged are refused and nothing changes without them',()=>{
 const d=synthetic(),{o}=withObjects(d)
 assert.throws(()=>scene(d,video(12),'x',{...o,f:o.f+1}),/outro rastreio/)
 assert.throws(()=>scene(d,video(12),'x',{...o,camera:'still'}),/outro rastreio/)
 assert.throws(()=>scene(d,video(12),'x',{objects:1}),/danificado/)
 assert.throws(()=>scene(d,video(12),'x',{...o,objects:[{name:'a',frames:[{t:[1,2]}]}]}),/danificado/)
 const plain=script(scene(d,video(12),'x'))
 assert.ok(!plain.includes('d.objects'))
 assert.equal(script(scene(d,video(12),'x',{...o,objects:[]})),plain)
})
test('frames measured as an outline alone keep the last turn in the scene, without a jump',()=>{
 const d=synthetic(),{o}=withObjects(d),layerOf=o=>after(script(scene(d,video(12),'x',o))).layers.find(l=>l.name===o.objects[0].name)
 const full=layerOf(o).property('ADBE Orientation').keys.map(k=>Array.from(k[1]))
 for(const i of [0,5,6])o.objects[0].frames[i].R=null
 const layer=layerOf(o),keys=layer.property('ADBE Orientation').keys
 assert.equal(layer.property('ADBE Position').keys.length,12)
 assert.equal(keys.length,12)
 // Before any pose the first one, after that the last one, as the object stands in the composition.
 for(const [i,from] of [[0,1],[5,4],[6,4],[7,7]])keys[i][1].forEach((v,k)=>close(v,full[from][k]))
 assert.equal(layer.property('ADBE Scale').keys.length,0)
 // Outlines only: the size on screen scales the null.
 for(const f of o.objects[0].frames)f.R=null
 const flat=layerOf(o)
 assert.equal(flat.property('ADBE Orientation').keys.length,0)
 assert.equal(flat.property('ADBE Scale').keys.length,12)
})

// Points of hands, faces and bodies, as People.cs adds them to the objects.
function withPoints(d){
 const {o,where}=withObjects(d),head={...o.objects[0],id:1001,shape:"point",size:[0,0,0],name:"Rosto: Cabeça"}
 const point=(id,name)=>({id,name,shape:"point",size:[0,0,0],rotation:"none",frames:o.objects[1].frames.map(f=>({...f,box:[...f.box]}))})
 o.objects=[head,point(1002,"Rosto: Nariz"),point(1003,"Mão direita: ponta do indicador")]
 o.objects[2].frames[4]=null
 return o
}
test("points become plain nulls: no scale, a turn only for the head, one label colour per part",()=>{
 const d=synthetic(),o=withPoints(d),code=script(scene(d,video(12),"x",o)),ae=after(code)
 assert.match(code,/^[\x00-\x7f]*$/)
 const [head,nose,finger]=o.objects.map(p=>ae.layers.find(l=>l.name===p.name))
 assert.equal(head.property("ADBE Orientation").keys.length,12)
 assert.equal(nose.property("ADBE Orientation").keys.length,0)
 for(const l of [head,nose,finger])assert.equal(l.property("ADBE Scale").keys.length,0)
 assert.equal(finger.property("ADBE Position").keys.length,11)
 assert.equal(finger.property("ADBE Marker").keys.length,1)
 assert.equal(head.label,nose.label);assert.notEqual(head.label,finger.label)
 // A still camera takes them as well, with no object at all.
 assert.equal(after(script(scene(null,video(12),"x",{...o,camera:"still"}))).layers.filter(l=>l.kind==="null").length,3)
})
test("the depth map sits right above the video, switched off, at the frame rate of the video",()=>{
 const dir=fs.mkdtempSync(path.join(os.tmpdir(),"mov3d ção "))
 try{
  const json=path.join(dir,"c.json"),maps=path.join(dir,"take.mp4-profundidade")
  fs.writeFileSync(json,JSON.stringify(synthetic()));fs.mkdirSync(maps)
  fs.writeFileSync(path.join(maps,"depth.json"),JSON.stringify({version:1,width:1920,height:1080,fps:30000/1001,frames:12}))
  fs.writeFileSync(path.join(maps,"take_0000.png"),"")
  info={n:12}
  run(json,"take.mp4",path.join(dir,"a.jsx"),"-",maps)
  const code=fs.readFileSync(path.join(dir,"a.jsx"),"utf8"),ae=after(code),[video_,depth]=ae.layers
  assert.match(code,/^[\x00-\x7f]*$/)
  assert.deepEqual([depth.kind,depth.name,depth.enabled,depth.startTime],["video","MOV3D Profundidade",false,0])
  assert.equal(depth.item.mainSource.conformFrameRate,30000/1001)
  assert.equal(ae.layers.length,33)
  // Cancelled file dialog or a map of another video: everything else is still made.
  assert.equal(after(code,false).layers.length,0)
  info={n:11};fs.writeFileSync(json,JSON.stringify(synthetic(11)))
  run(json,"take.mp4",path.join(dir,"b.jsx"),"-",maps)
  assert.ok(!fs.readFileSync(path.join(dir,"b.jsx"),"utf8").includes("Profundidade"))
  run(json,"take.mp4",path.join(dir,"c.jsx"),"-",path.join(dir,"gone"))
  assert.ok(fs.existsSync(path.join(dir,"c.jsx")))
 }finally{fs.rmSync(dir,{recursive:true})}
})
