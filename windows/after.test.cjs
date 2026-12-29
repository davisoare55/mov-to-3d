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
 return info.fail?{status:1,stderr:'',stdout:''}:{status:0,stderr:log(info),stdout:stats(info.n)}
}
const {calibration}=require('./calibration.cjs')
const {grid}=require('./decoder.cjs')
const {parse,scene,script,run}=require('./after.cjs')
processApi.spawnSync=spawnSync

const mul=(A,B)=>[0,1,2].flatMap(r=>[0,1,2].map(c=>[0,1,2].reduce((s,k)=>s+A[3*r+k]*B[3*k+c],0)))
const rx=a=>[1,0,0,0,Math.cos(a),-Math.sin(a),0,Math.sin(a),Math.cos(a)]
const ry=a=>[Math.cos(a),0,Math.sin(a),0,1,0,-Math.sin(a),0,Math.cos(a)]
const rz=a=>[Math.cos(a),-Math.sin(a),0,Math.sin(a),Math.cos(a),0,0,0,1]
const close=(a,b,e=1e-6)=>assert.ok(Math.abs(a-b)<e,a+' != '+b)
// Known world-to-camera poses and points on the 480 x 270 grid.
function synthetic(n=12){
 const cloud=[]
 for(let i=0;i<120;i++)cloud.push([(i%12-5.5)*.22,(Math.floor(i/12)-4.5)*.14,3+(i*7%11)*.2])
 const frames=Array.from({length:n},(_,i)=>({C:[i*.05,-i*.02,i*.03],R:mul(rz(i*.02),mul(rx(-i*.01),ry(-i*.03))),inliers:99}))
 return {f:432,scale:'relative',cloud,frames}
}
function pixel(d,i,X){
 const {C,R}=d.frames[i],q=[0,1,2].map(r=>[0,1,2].reduce((s,k)=>s+R[3*r+k]*(X[k]-C[k]),0))
 return [240+d.f*q[0]/q[2],135+d.f*q[1]/q[2]]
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
 const project={importFile:o=>o,items:{addComp:(name,w,h,par,duration,fps)=>{
  Object.assign(result,{w,h,par,duration,fps})
  return {layers:{add:()=>layer('video'),addNull:()=>layer('null'),addCamera:()=>layer('camera')},openInViewer(){result.open=true}}
 }}}
 function File(name){result.file=name;this.exists=exists}
 File.openDialog=()=>null
 vm.runInNewContext(code,{app:{project,beginUndoGroup(){},endUndoGroup(){result.done=true}},File,ImportOptions:function(f){this.file=f},
  MarkerValue:function(c){this.comment=c},AutoOrientType:{NO_AUTO_ORIENT:'none'},KeyframeInterpolationType:{LINEAR:'linear',HOLD:'hold'}})
 return result
}
const video=(n,opts={})=>parse(log(opts),stats(n))

test('nulls land on the measured pixels through the exported camera',()=>{
 for(const [w,h] of [[1920,1080],[3840,2160],[480,270],[1080,1920],[1440,1080],[2560,1080]]){
  const d=synthetic(),view=calibration(w/h);d.f=view.f;d.calibration=view
  const ae=after(script(scene(d,video(12,{w,h}),'C:/take.mp4')))
  assert.deepEqual([ae.w,ae.h,ae.par,ae.open,ae.done],[w,h,1,true,true])
  const cam=ae.layers.find(l=>l.kind==='camera'),nulls=ae.layers.filter(l=>l.kind==='null')
  assert.equal(cam.autoOrient,'none');assert.equal(nulls.length,30)
  assert.equal(new Set(nulls.map(l=>l.name)).size,30)
  const pos=cam.property('ADBE Position').keys,rot=cam.property('ADBE Orientation').keys,zoom=cam.property('ADBE Camera Zoom').value
  assert.equal(pos.length,12)
  for(let i=0;i<12;i++){
   const wanted=d.cloud.map(X=>pixel(d,i,X).map((v,k)=>(v-view.bounds[k])*w/view.bounds[2]))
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
test('orientation survives a 90 degree pan',()=>{
 for(const angle of [Math.PI/2,-Math.PI/2]){
  const d=synthetic(2);d.frames=[{C:[0,0,0],R:[1,0,0,0,1,0,0,0,1]},{C:[0,0,0],R:mul(rz(.3),ry(angle))}]
  const X=[0,1,2].map(k=>d.frames[1].R[6+k]*3+(k===2?.5:0));d.cloud=[X]
  const [a,b,c]=scene(d,video(2),'x').rot[1].map(v=>v*Math.PI/180)
  mul(rx(a),mul(ry(b),rz(c))).forEach((v,i)=>close(v,d.frames[1].R[3*(i%3)+Math.floor(i/3)]))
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
test('analysis grid follows the aspect ratio',()=>{
 for(const [w,h] of [[1920,1080],[3840,2160],[1280,720]])assert.deepEqual(grid(w/h),[480,270])
 assert.deepEqual(grid(1080/1920),[270,480]);assert.deepEqual(grid(1080/1080),[480,480]);assert.deepEqual(grid(1440/1080),[480,360])
 for(const [w,h] of [[2048,858],[1998,1080],[1366,768],[848,480],[1920,1088],[1206,2622]]){
  const [W,H]=grid(w/h)
  assert.ok(Math.max(W,H)<=480&&Math.max(W,H)>=440)
  assert.ok(Math.abs(W*h/(H*w)-1)<.002,w+'x'+h)
 }
})
test('independent parts get their own camera, nulls and time range',()=>{
 const a=synthetic(8),b=synthetic(6),d={f:432,scale:'per-segment',cloud:[],frames:[...a.frames,null,null,...b.frames],
  segments:[{start:0,end:8,cloud:a.cloud},{start:10,end:16,cloud:b.cloud}]}
 d.frames[3]=null
 const s=scene(d,video(16),'x'),ae=after(script(s)),t=i=>i*1001/30000
 const cams=ae.layers.filter(l=>l.kind==='camera').reverse()
 assert.equal(s.shots.length,2);assert.equal(cams.length,2)
 assert.deepEqual(s.shots.map(x=>x.times.length),[7,6])
 ;[[0,8],[10,16]].forEach(([i,e],k)=>{
  close(cams[k].inPoint,t(i));close(cams[k].outPoint,t(e))
  ;[960,540,-s.zoom].forEach((v,j)=>close(s.shots[k].pos[0][j],v))
 })
 assert.deepEqual(s.shots[0].gaps.map(g=>g.key),[3])
 assert.throws(()=>scene({...d,segments:[{start:0,end:8,cloud:a.cloud},{start:6,end:16,cloud:b.cloud}]},video(16),'x'),/danificado/)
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
 assert.deepEqual(parse(log({fps:'30'}),'0 1/1000\n33 1/1000\n67 1/1000').times,[0,1/30,2/30])
 assert.deepEqual(parse(log({fps:'30'}),'0 1/1000\n33 1/1000\n167 1/1000').times,[0,.033,.167])
 assert.throws(()=>parse(log({}),'0 1/30\n0 1/30'),/fora de ordem/)
 assert.throws(()=>parse('','0 1/30'),/resolução/)
})
test('bad inputs are refused',()=>{
 const d=synthetic(),ok=video(12)
 assert.throws(()=>scene({frames:[{observed:[]}]},ok,'x'),/modo câmera/)
 assert.throws(()=>scene({...d,cloud:[[1,null,2]]},ok,'x'),/danificado/)
 assert.throws(()=>scene(d,video(11),'x'),/11 quadros/)
 assert.throws(()=>scene(d,video(12,{w:1080,h:1920}),'x'),/outra proporção/)
 assert.throws(()=>scene({...d,calibration:calibration(9/16)},ok,'x'),/outra proporção/)
 assert.throws(()=>scene({...d,calibration:{}},ok,'x'),/danificado/)
 // Results saved by the previous preview carry only the size of the analysis grid.
 assert.equal(scene({...d,calibration:undefined,width:270,height:480},video(12,{w:1080,h:1920}),'x').zoom,d.f*4)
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
