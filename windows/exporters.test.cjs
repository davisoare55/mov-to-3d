const {test}=require('node:test')
const assert=require('node:assert/strict')
const fs=require('node:fs'),os=require('node:os'),path=require('node:path')
const blender=require('./blender.cjs'),fusion=require('./fusion.cjs')

const mul=(A,B)=>[0,1,2].flatMap(r=>[0,1,2].map(c=>[0,1,2].reduce((s,k)=>s+A[3*r+k]*B[3*k+c],0)))
const mv=(A,v)=>[0,1,2].map(r=>A[3*r]*v[0]+A[3*r+1]*v[1]+A[3*r+2]*v[2])
const tv=(A,v)=>[0,1,2].map(r=>A[r]*v[0]+A[3+r]*v[1]+A[6+r]*v[2])
const rx=a=>[1,0,0,0,Math.cos(a),-Math.sin(a),0,Math.sin(a),Math.cos(a)]
const ry=a=>[Math.cos(a),0,Math.sin(a),0,1,0,-Math.sin(a),0,Math.cos(a)]
const rz=a=>[Math.cos(a),-Math.sin(a),0,Math.sin(a),Math.cos(a),0,0,0,1]
const close=(a,b,e=1e-6)=>assert.ok(Math.abs(a-b)<e,a+' != '+b)
const info=(n,w=1920,h=1080)=>({w,h,fps:30000/1001,times:Array.from({length:n},(_,i)=>i*1001/30000)})
// Camera that turns a lot and moves, a cylinder that spins, a shape without a solid; gaps in both.
function shot(n=40){
 const cloud=Array.from({length:120},(_,i)=>[(i%12-5.5)*.22,(Math.floor(i/12)-4.5)*.14,3+(i*7%11)*.2])
 const frames=Array.from({length:n},(_,i)=>({C:[i*.02,-i*.01,i*.01],R:mul(rz(i*.01),mul(rx(-i*.004),ry(-i*.008)))}))
 const where=i=>[.3-i*.01,.1,3+i*.02],spin=i=>mul(ry(i*.4),rx(.4+i*.03))
 const object=(shape,rotation,size,extra)=>({id:1,name:'Lata "d\'água" 📦 '+shape,shape,size,rotation,...extra,frames:frames.map(({C,R},i)=>
  ({t:mv(R,where(i).map((v,k)=>v-C[k])),R:rotation==='none'?null:mul(R,spin(i)),spin:true,box:[.4,.4,.5+i*.001,.6]}))})
 const objects=[object('cylinder','full',[.2,.5],{profile:[[-.5,.1],[0,.2],[.5,.2]]}),object('other','none',[.2,.2])]
 const d={f:432,width:480,height:270,cloud,frames}
 const o={version:1,width:480,height:270,f:432,camera:'tracked',objects}
 for(const i of [10,11,12])d.frames[i]=null
 objects[0].frames[20]=objects[0].frames[21]=null
 objects[0].frames[30].R=null
 // A sheared turn, as some frames of follow.cjs come: the exporters take the nearest rotation.
 objects[0].frames[31].R=objects[0].frames[31].R.map((v,k)=>k<3?v*1.1:v)
 return {d,o}
}
const pixel=(t,w,h)=>[(432*t[0]/t[2]+240)*w/480,(432*t[1]/t[2]+135)*h/270]
const inCamera=({C,R},X)=>mv(R,X.map((v,k)=>v-C[k]))

test('Blender: camera, points and objects project back to their pixels',()=>{
 for(const [w,h] of [[1920,1080],[3840,2160]]){
  const {d,o}=shot(),s=blender.scene(d,info(40,w,h),'C:/take.mp4',o),c=s.camera
  const project=(n,P)=>{const q=tv(c.R[n],P.map((v,k)=>v-c.P[n][k]));assert.ok(q[2]<0);const z=c.lens/36*Math.max(w,h);return [w/2-z*q[0]/q[2],h/2+z*q[1]/q[2]]}
  const measured=d.frames.flatMap((p,i)=>p?[i]:[])
  assert.deepEqual(c.frames,measured.map(i=>i+1));assert.deepEqual(c.holds,[10])
  assert.deepEqual(s.markers,[{frame:11,name:'sem medida 11-13'}])
  assert.equal(s.points.length,30);assert.equal(s.end,40)
  measured.forEach((i,n)=>{
   const wanted=d.cloud.map(X=>pixel(inCamera(d.frames[i],X),w,h))
   for(const P of s.points){const g=project(n,P);assert.ok(Math.min(...wanted.map(p=>Math.hypot(p[0]-g[0],p[1]-g[1])))<1e-6)}
  })
  s.objects.forEach((obj,j)=>obj.frames.forEach((f,k)=>{
   const i=f-1,n=measured.indexOf(i),g=project(n,obj.P[k]),want=pixel(o.objects[j].frames[i].t,w,h)
   close(g[0],want[0]);close(g[1],want[1])
  }))
 }
})
test('Blender: unmeasured frames get no keys and are hidden, contour frames have no mesh',()=>{
 const {d,o}=shot(),s=blender.scene(d,info(40),'x',o),[can,flat]=s.objects
 assert.ok(![11,12,13,21,22].some(f=>can.frames.includes(f)))
 assert.deepEqual(can.shown,[[1,true],[11,false],[14,true],[21,false],[23,true]])
 assert.deepEqual(can.holds,[10,20])
 assert.deepEqual(can.mesh.shown,[[1,true],[11,false],[14,true],[21,false],[23,true],[31,false],[32,true]])
 assert.equal(can.mesh.verts.length,3*32);assert.equal(can.S,null)
 assert.equal(flat.mesh,null);assert.equal(flat.R,null);assert.equal(flat.S.length,flat.frames.length)
 // Turns are rotations, also from the sheared frame.
 for(const R of can.R)mul(R,[0,1,2].flatMap(r=>[0,1,2].map(c=>R[3*c+r]))).forEach((v,k)=>close(v,+(k%4===0)))
})
test('Blender: the script is ASCII and names cannot break out of it',()=>{
 const {d,o}=shot()
 o.objects[0].name="a''' \\ \"b\" é 📦\n"
 const data=blender.scene(d,info(40),"C:/vídeo d'água.mp4",o),code=blender.script(data)
 assert.match(code,/^[\x00-\x7f]*$/)
 const payload=code.match(/json\.loads\(r'''(.*)'''\)\n/)[1]
 assert.ok(!payload.includes("'"))
 assert.deepEqual(JSON.parse(payload),JSON.parse(JSON.stringify(data)))
})
test('shapes make closed meshes of the measured size',()=>{
 for(const [shape,size] of [['ball',[.4]],['box',[.2,.3,.4]],['cylinder',[.2,.5]]]){
  const {d,o}=shot()
  o.objects[0]={...o.objects[0],shape,size,profile:undefined}
  const {mesh}=blender.scene(d,info(40),'x',o).objects[0],edges=new Map
  for(const f of mesh.faces)f.forEach((a,k)=>{const b=f[(k+1)%f.length];edges.set(a+' '+b,(edges.get(a+' '+b)||0)+1)})
  for(const [e,n] of edges){assert.equal(n,1);assert.ok(edges.has(e.split(' ').reverse().join(' ')),shape+' open edge')}
 }
})

// Small reader for the table syntax of .setting files.
function lua(src){
 const t=src.match(/"(?:[^"\\\n]|\\.)*"|-?\d+(?:\.\d+)?(?:e[-+]?\d+)?|[A-Za-z_]\w*|\S/g)
 let i=0
 const eat=x=>assert.equal(t[i++],x)
 function value(){
  const s=t[i]
  if(s==='{')return table()
  i++
  if(s[0]==='"')return s.slice(1,-1)
  if(/^-?\d/.test(s)){assert.ok(Number.isFinite(+s));return +s}
  assert.match(s,/^[A-Za-z_]/)
  if(s==='true'||s==='false')return s==='true'
  if(s==='ordered'){eat('(');eat(')')}
  return table()
 }
 function table(){
  eat('{')
  const out={list:[],map:new Map}
  while(t[i]!=='}'){
   let key
   if(t[i]==='['){i++;key=value();eat(']');eat('=')}else if(t[i+1]==='='){key=t[i];i+=2}
   const v=value()
   if(key===undefined)out.list.push(v);else{assert.ok(!out.map.has(key),'duplicate '+key);out.map.set(key,v)}
   if(t[i]===',')i++;else assert.equal(t[i],'}')
  }
  i++
  return out
 }
 const root=value();assert.equal(i,t.length);return root.map.get('Tools').map
}
function reader(code){
 const tools=lua(code)
 const sample=(name,f)=>{
  const k=tools.get(name).map.get('KeyFrames').map,at=[...k.keys()]
  at.forEach((v,i)=>assert.ok(!i||v>at[i-1]))
  let i=0;while(i+1<at.length&&at[i+1]<=f)i++
  const a=at[i],b=at[i+1],u=k.get(a).list[0]
  return f<=a||b===undefined?u:u+(k.get(b).list[0]-u)*(f-a)/(b-a)
 }
 const input=(tool,key,f)=>{
  const v=tools.get(tool).map.get('Inputs').map.get(key)?.map
  return !v?undefined:v.has('SourceOp')?sample(v.get('SourceOp'),f):v.get('Value')
 }
 for(const tool of tools.values())for(const v of tool.map.get('Inputs')?.map.values()||[])if(v.map.has('SourceOp'))assert.ok(tools.has(v.map.get('SourceOp')))
 return {tools,input,vec:(tool,group,f)=>['X','Y','Z'].map(a=>input(tool,`Transform3DOp.${group}.${a}`,f))}
}
test('Fusion: the camera projects points and objects back to their pixels',()=>{
 for(const [w,h] of [[1920,1080],[1080,1920]]){
  const {d,o}=shot()
  if(h>w){d.width=270;d.height=480;o.width=270;o.height=480}
  const u=t=>[(432*t[0]/t[2]+d.width/2)*w/d.width,(432*t[1]/t[2]+d.height/2)*h/d.height]
  const {tools,input,vec}=reader(fusion.setting(fusion.scene(d,info(40,w,h),o)))
  const focal=input('MOV3D_Camera','FLength'),aw=input('MOV3D_Camera','ApertureW')*25.4,ah=input('MOV3D_Camera','ApertureH')*25.4
  close(aw/ah,w/h);close(Math.max(aw,ah),36)
  // Fusion: Y up, the camera looks down -Z, R = Rz Ry Rx in degrees.
  const project=(f,P)=>{
   const [a,b,c]=vec('MOV3D_Camera','Rotate',f).map(v=>v*Math.PI/180),C=vec('MOV3D_Camera','Translate',f),q=tv(mul(rz(c),mul(ry(b),rx(a))),P.map((v,k)=>v-C[k]))
   assert.ok(q[2]<0);return [w/2-focal/aw*w*q[0]/q[2],h/2+focal/ah*h*q[1]/q[2]]
  }
  const names=[...tools.keys()].filter(n=>/^MOV3D_\d+_.*_2D$/.test(n))
  assert.equal(names.length,2)
  d.frames.forEach((p,i)=>{
   names.forEach((flat,j)=>{
    const m=o.objects[j].frames[i],blend=input(flat,'Blend',i)??1
    close(blend,m?1:0)
    if(!m)return
    const path=tools.get(flat.slice(0,-3)+'_2D_Path').map.get('Inputs').map,at=['X','Y'].map(a=>input(flat+'_Path',a,i)),want=u(m.t)
    assert.ok(path);close(at[0]*w,want[0],1e-4);close((1-at[1])*h,want[1],1e-4)
    if(p){const g=project(i,vec(flat.slice(0,-3),'Translate',i));close(g[0],want[0],1e-4);close(g[1],want[1],1e-4)}
   })
   if(!p)return
   const wanted=d.cloud.map(X=>u(inCamera(p,X)))
   for(const n of tools.keys())if(/^MOV3D_Ponto/.test(n)){const g=project(i,vec(n,'Translate',i));assert.ok(Math.min(...wanted.map(v=>Math.hypot(v[0]-g[0],v[1]-g[1])))<1e-4)}
  })
  // The camera holds through its gap.
  close(input('MOV3D_Camera','Transform3DOp.Translate.X',12.5),input('MOV3D_Camera','Transform3DOp.Translate.X',9))
  assert.equal(tools.get('MOV3D_Merge3D').map.get('Inputs').map.size,1+30+2)
 }
})
test('Fusion: angles stay continuous through full turns and the pole',()=>{
 for(const axis of [rx,ry,rz]){
  let last
  for(let i=0;i<200;i++){
   const R=axis(i*.1),a=fusion.angles(R,last),[x,y,z]=a.map(v=>v*Math.PI/180)
   mul(rz(z),mul(ry(y),rx(x))).forEach((v,k)=>close(v,R[k]))
   if(last)a.forEach((v,k)=>assert.ok(Math.abs(v-last[k])<7,'jump '+v+' '+last[k]))
   last=a
  }
 }
})
test('both refuse what After refuses, and never overwrite',()=>{
 const {d,o}=shot()
 for(const make of [(d,o)=>blender.scene(d,info(40),'x',o),(d,o)=>fusion.scene(d,info(40),o)]){
  assert.throws(()=>make(d,{...o,f:1}),/outro rastreio/)
  assert.throws(()=>make({frames:[]},o),/outro rastreio|modo câmera/)
  assert.ok(make(null,{...o,camera:'still'}))
 }
 const dir=fs.mkdtempSync(path.join(os.tmpdir(),'mov3d '))
 try{
  const out=path.join(dir,'a.py');fs.writeFileSync(out,'mine')
  assert.throws(()=>blender.run('x.json','x.mp4',out),/já existe/)
  assert.throws(()=>blender.run('x.json','x.mp4',path.join(dir,'a.jsx')),/Uso: node blender/)
  assert.throws(()=>fusion.run('x.json','x.mp4',path.join(dir,'a.py')),/Uso: node fusion/)
  assert.equal(fs.readFileSync(out,'utf8'),'mine')
 }finally{fs.rmSync(dir,{recursive:true})}
})
