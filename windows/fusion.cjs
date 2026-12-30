// Export the camera mode JSON as a .setting file of nodes for the Fusion page of DaVinci Resolve.
// Usage: node fusion.cjs result.json|- video.mp4 new.setting [objects.json]
// Spline and presence keys follow scripts/export_fusion.py of davisoare55/mov-to-3d (branch windows-build6), GPL-3.0.
const {model,runs,product,command}=require('./after.cjs'),L=require('./lang.cjs')

// Camera axes (x right, y down, z forward) to Fusion's: Y up, a camera looks down -Z. Both flips are the same.
const FLIP=[1,0,0,0,-1,0,0,0,-1],flip=([x,y,z])=>[x,-y,-z]
// Degrees of R = Rz Ry Rx, Fusion's XYZ order. Of the two solutions, the one nearest the keys before.
function angles(R,last){
 const deg=180/Math.PI,s=Math.max(-1,Math.min(1,-R[6]))
 const a=(Math.abs(s)>.9999999?[Math.atan2(-R[5],R[4]),Math.asin(s),0]:[Math.atan2(R[7],R[8]),Math.asin(s),Math.atan2(R[3],R[0])]).map(v=>v*deg)
 if(!last)return a
 const near=b=>b.map((v,k)=>v+360*Math.round((last[k]-v)/360)),far=v=>v.reduce((t,x,k)=>t+Math.abs(x-last[k]),0)
 const one=near(a),two=near([a[0]+180,180-a[1],a[2]+180])
 return far(one)<=far(two)?one:two
}
// d and o as in after.cjs.
function scene(d,info,o){
 const m=model(d,info,o),{w,h}=info,{at}=m,long=Math.max(m.W,m.H)
 const before=(a,b)=>b-Math.min(.001,(b-a)/2)
 // [frame, value] at the measured frames. The value stays put until just before the end of a gap.
 const keys=(frames,values)=>frames.flatMap((i,n)=>n&&i>frames[n-1]+1?[[before(at[i-1],at[i]),values[n-1]],[at[i],values[n]]]:[[at[i],values[n]]])
 const axes=(frames,values)=>[0,1,2].map(k=>keys(frames,values.map(v=>v[k])))
 const turns=list=>{let last;return list.map(R=>last=angles(product(FLIP,product(R,FLIP)),last))}
 const lost=list=>list.length?L('sem medida: quadros ','not measured: frames ')+runs(list).map(([a,b])=>a===b?''+a:a+'-'+b).join(', '):''
 const missing=shown=>at.flatMap((f,i)=>shown.includes(i)?[]:[i])
 // Presence: 1 on measured frames, 0 elsewhere, switching right at the frame.
 const presence=shown=>{
  const on=new Set(shown),out=[]
  at.forEach((f,i)=>{
   const v=+on.has(i)
   if(out.length&&out.at(-1)[1]===v)return
   if(i&&before(at[i-1],f)>out.at(-1)[0])out.push([before(at[i-1],f),out.at(-1)[1]])
   out.push([f,v])
  })
  return out
 }
 const seen=m.camera.map(k=>k.i)
 return {w,h,fps:info.fps,
  // Film back with the shape of the picture, 36 mm on its longer side.
  lens:{focal:36*m.f/long,aperture:[36*m.W/long/25.4,36*m.W/long*h/w/25.4]},
  camera:{pos:axes(seen,m.camera.map(k=>flip(k.P))),rot:axes(seen,turns(m.camera.map(k=>k.A))),note:m.still?'':lost(m.missing)},
  points:m.points.map(flip),
  objects:m.objects.map(j=>{
   const posed=j.keys.map(k=>k.i),shown=j.screen.map(k=>k.i),gone=missing(shown)
   // Only the chosen stretch of the video counts in the notes; the object still vanishes outside it.
   const asked=list=>j.range?list.filter(i=>i>=j.range[0]&&i<=j.range[1]):list
   return {name:j.name,
    space:posed.length?{pos:axes(posed,j.keys.map(k=>flip(k.P))),rot:j.keys[0].A?axes(posed,turns(j.keys.map(k=>k.A))):null,
     scale:j.keys[0].k===null?null:keys(posed,j.keys.map(k=>k.k)),note:lost(asked(missing(posed)))}:null,
    screen:{x:keys(shown,j.screen.map(k=>k.x)),y:keys(shown,j.screen.map(k=>1-k.y)),size:j.screen[0].k===null?null:keys(shown,j.screen.map(k=>k.k)),
     presence:gone.length?presence(shown):null,note:lost(asked(gone))}}
  })}
}
const number=v=>{if(!Number.isFinite(v))throw Error(L('Valor inválido para o Fusion.','Invalid value for Fusion.'));return String(+v.toFixed(9))}
// Lua string, ASCII: other bytes as decimal escapes of their UTF-8.
const text=s=>'"'+Array.from(Buffer.from(s,'utf8'),b=>b===34||b===92?'\\'+String.fromCharCode(b):b<32||b>126?'\\'+String(b).padStart(3,'0'):String.fromCharCode(b)).join('')+'"'
// An identifier for the node name.
const safe=name=>name.normalize('NFKD').replace(/[\u0300-\u036f]/g,'').replace(/[^A-Za-z0-9]+/g,'_').replace(/^_|_$/g,'').slice(0,40)||L('Objeto','Object')

function setting(s){
 const tools=[]
 const link=(name,source='Value')=>`Input { SourceOp = "${name}", Source = "${source}" }`
 const value=v=>`Input { Value = ${v} }`
 const tool=(name,type,inputs,x,y,extra='')=>tools.push(`\t\t${name} = ${type} {\n${extra}\t\t\tInputs = {\n${inputs.map(([k,v])=>`\t\t\t\t${k} = ${v},\n`).join('')}\t\t\t},\n`
  +(x===undefined?'':`\t\t\tViewInfo = OperatorInfo { Pos = { ${x}, ${y} } },\n`)+'\t\t},\n')
 // Linear BezierSpline with its handles at thirds. A single key is a plain value.
 const spline=(name,list,[r,g,b])=>{
  const rows=list.map(([f,v],i)=>{
   const fields=[number(v)]
   for(const [n,side] of [[i-1,'LH'],[i+1,'RH']])if(list[n])fields.push(`${side} = { ${number((2*f+list[n][0])/3)}, ${number((2*v+list[n][1])/3)} }`)
   fields.push('Flags = { Linear = true }')
   return `\t\t\t\t[${number(f)}] = { ${fields.join(', ')} },\n`
  })
  tools.push(`\t\t${name} = BezierSpline {\n\t\t\tSplineColor = { Red = ${r}, Green = ${g}, Blue = ${b} },\n\t\t\tNameSet = true,\n\t\t\tKeyFrames = {\n${rows.join('')}\t\t\t},\n\t\t},\n`)
 }
 const colors=[[250,80,80],[80,220,80],[80,140,250]]
 const animated=(owner,suffix,list,color)=>{
  if(list.length===1)return value(number(list[0][1]))
  spline(owner+'_'+suffix,list,color)
  return link(owner+'_'+suffix)
 }
 const xyz=(owner,group,letter,list)=>list.map((keys,k)=>[`["Transform3DOp.${group}.${'XYZ'[k]}"]`,animated(owner,letter+'XYZ'[k],keys,colors[k])])
 const comment=note=>note?[['Comments',value(text(note))]]:[]
 const scene3d=['MOV3D_Camera']
 const camera='MOV3D_Camera'
 tool(camera,'Camera3D',[...xyz(camera,'Translate','T',s.camera.pos),...xyz(camera,'Rotate','R',s.camera.rot),
  ['FLength',value(number(s.lens.focal))],['ApertureW',value(number(s.lens.aperture[0]))],['ApertureH',value(number(s.lens.aperture[1]))],
  ['PerspNearClip',value('0.01')],['PerspFarClip',value('100000')],...comment(s.camera.note)],0,0)
 s.points.forEach((p,i)=>{
  const name=L('MOV3D_Ponto','MOV3D_Point')+String(i+1).padStart(2,'0')
  tool(name,'Locator3D',p.map((v,k)=>[`["Transform3DOp.Translate.${'XYZ'[k]}"]`,value(number(v))]),110*(i%8),99+33*(i>>3))
  scene3d.push(name)
 })
 s.objects.forEach((j,i)=>{
  const name=`MOV3D_${i+1}_${safe(j.name)}`,flat=name+'_2D'
  if(j.space){
   const {pos,rot,scale,note}=j.space
   tool(name,'Locator3D',[...xyz(name,'Translate','T',pos),...rot?xyz(name,'Rotate','R',rot):[],
    ...scale?[['["Transform3DOp.Scale.X"]',animated(name,'S',scale,[200,200,80])]]:[],...comment([j.name,note].filter(Boolean).join(' | '))],110*i,264)
   scene3d.push(name)
  }
  // The 2D path: a Transform to put over the video, its Center where the object is.
  const {x,y,size,presence,note}=j.screen,extra=[]
  if(x.length>1){
   spline(flat+'_X',x,colors[0]);spline(flat+'_Y',y,colors[1])
   tools.push(`\t\t${flat}_Path = XYPath {\n\t\t\tShowKeyPoints = false,\n\t\t\tDrawMode = "ModifyOnly",\n\t\t\tInputs = {\n\t\t\t\tX = ${link(flat+'_X')},\n\t\t\t\tY = ${link(flat+'_Y')},\n\t\t\t},\n\t\t},\n`)
   extra.push(['Center',link(flat+'_Path')])
  }else extra.push(['Center',value(`{ ${number(x[0][1])}, ${number(y[0][1])} }`)])
  if(size)extra.push(['Size',animated(flat,'Size',size,[200,200,80])])
  if(presence)extra.push(['Blend',animated(flat,'Presence',presence,[200,200,200])])
  tool(flat,'Transform',[...extra,...comment([j.name,note].filter(Boolean).join(' | '))],110*i,330)
 })
 tool('MOV3D_Merge3D','Merge3D',scene3d.map((n,i)=>['SceneInput'+(i+1),link(n,'Output')]),440,198)
 tool('MOV3D_Renderer3D','Renderer3D',[['UseFrameFormatSettings',value('0')],['Width',value(s.w)],['Height',value(s.h)],['SceneInput',link('MOV3D_Merge3D','Output')]],550,198)
 return `{\n\tTools = ordered() {\n${tools.join('')}\t},\n}\n`
}
const run=(...args)=>command('fusion','.setting',(d,info,video,o)=>{const data=scene(d,info,o);return {data,text:setting(data)}},args)
module.exports={scene,setting,angles,run}
if(require.main===module)try{
 const s=run(...process.argv.slice(2))
 console.log('Saved',s.camera.pos[0].length,s.points.length)
}catch(e){console.error(e.message);process.exitCode=1}
