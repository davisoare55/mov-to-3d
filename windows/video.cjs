const fs = require('node:fs'), path = require('node:path')
const decode = require('./decoder.cjs')
const {calibration, makeNormalizer, cameraGrid} = require('./calibration.cjs')
const {createPlaneTracker, validateRoi, planePose} = require('./planar.js')
const {validateQuad} = require('./rim.cjs')
const sequence = require('./sequence.js'), solve = require('./solve.js')
const {probe} = require('./after.cjs')
const plate = require('./plate.js'), {redBody} = require('./object.js')

// A verified image track is distinct from a pose inferred from those pixels.
// Both ROI solvers report the same disjoint groups, even for unknown dimensions.
function targetEvidence(target) {
  const image={selected:0,observed:0,reacquired:0,estimated:0,absent:0}
  const pose={estimatedFromImage:0,estimatedOnReturn:0,estimatedWithoutImage:0,unavailable:0}
  for(const [i,frame] of target.frames.entries()){
    frame.evidence=!frame.corners?'absent':!i?'selected':frame.reacquired?'reacquired':'observed'
    image[frame.evidence]++
    pose[!frame.pose?'unavailable':!frame.corners?'estimatedWithoutImage':
         frame.reacquired?'estimatedOnReturn':'estimatedFromImage']++
  }
  return {...target.counts,image,pose}
}

function poseEvidence(rows,visible) {
  const pose={estimatedFromImage:0,reobserved:0,estimatedWithoutImage:0,unavailable:0}
  let seen=false, lost=false
  for(const frame of rows){
    if(!visible(frame)){pose.unavailable++;lost=seen;continue}
    pose[lost?'reobserved':'estimatedFromImage']++
    seen=true;lost=false
  }
  return {pose}
}

// Track the background at the sides of the active picture, not the letterbox.
// A weak, flat or discontinuous reference cannot corroborate a bridge.
function stripSamples(gray,[x,y,w,h]){
  const pixels=[]
  for(let k=0;k<20;k++)for(const u of [.01,.026,.043,.957,.974,.99]){
    const row=Math.floor(y+h*(k+.5)/20),col=Math.floor(x+w*u)
    pixels.push(gray[row*480+col])
  }
  return pixels
}
function sameBackdrop(first,next){
  if(!first)return false
  const m=a=>a.reduce((s,p)=>s+p,0)/a.length
  const a=m(first),b=m(next)
  let xx=0,xy=0,yy=0
  for(let i=0;i<first.length;i++){
    const x=first[i]-a,y=next[i]-b
    xx+=x*x;xy+=x*y;yy+=y*y
  }
  return Math.abs(a-b)<20&&Math.min(xx,yy)>16*first.length&&xy>.55*Math.sqrt(xx*yy)
}

// Only predicted samples go here. Raw frames, poses, errors and evidence stay intact.
function bridgeTarget(cv,frames,breaks,camera,dimensions){
  const predictions=[]
  for(let b=0;b<frames.length;b++){
    const end=frames[b]
    if(!end.reacquired||!end.method?.includes('reference')||b+2>=frames.length)continue
    let a=b-1
    while(a>=0&&!frames[a].corners)a--
    const span=b-a
    if(span<2||span>13||a<2)continue
    const context=frames.slice(a-2,b+3)
    if(context.some((f,k)=>f.method==='disagreement'||(k&&breaks.has(a-2+k))))continue
    const anchors=[a-2,a-1,a,b,b+1,b+2].map(i=>frames[i])
    if(anchors.some((f,j)=>!f.corners||f.segment!==anchors[j<3?2:3].segment))continue
    const q=anchors.map(f=>f.corners.flat())
    const [l0,l1,l2,r0,r1,r2]=q
    const size=p=>Math.hypot(p[0]-p[4],p[1]-p[5])
    const scale=Math.min(...q.map(size))
    if(!(scale>18)||Math.max(...q.map(size))>1.35*scale)continue
    const v0=l2.map((v,j)=>(v-l0[j])*.5),v1=r2.map((v,j)=>(v-r0[j])*.5)
    const safe=l2.every((v,j)=>{
      const delta=r0[j]-v
      return Math.abs(v-2*l1[j]+l0[j])<.06*scale&&Math.abs(r2[j]-2*r1[j]+r0[j])<.06*scale&&
        Math.abs(delta)<.75*scale&&Math.max(Math.abs(delta-span*v0[j]),Math.abs(delta-span*v1[j]))<.32*scale
    })
    if(!safe)continue
    const rows=[]
    for(let i=a+1;i<b;i++){
      const t=(i-a)/span,u=1-t
      const raw=l2.map((x,j)=>x*u*u*(1+2*t)+r0[j]*t*t*(1+2*u)+span*t*u*(u*v0[j]-t*v1[j]))
      let corners
      try{corners=validateQuad(raw,camera.bounds)}catch{break}
      if(size(raw)<.92*scale||size(raw)>1.43*scale)break
      rows.push({frame:i,evidence:'estimated',method:'bounded-cubic',anchors:[a,b],corners})
    }
    if(rows.length!==span-1)continue
    if(dimensions&&anchors.every(f=>f.pose)){
      // All-or-none metric estimates. Never report residuals against synthetic corners.
      const poses=[]
      let previous=frames[a].pose
      for(const row of rows){
        const pool=[],own=m=>{pool.push(m);return m}
        try{
          const pose=planePose(cv,row.corners,dimensions,camera,own)
          if(!pose||!compatiblePose(previous,pose))break
          const {R,translation,from,to,units}=pose
          poses.push({R,translation,from,to,units,evidence:'estimated'})
          previous=pose
        }catch{break}finally{pool.reverse().forEach(m=>m.delete())}
      }
      if(poses.length===rows.length&&compatiblePose(previous,end.pose)){
        rows.forEach((row,j)=>{row.pose=poses[j]})
      }
    }
    predictions.push(...rows)
  }
  return predictions
}
function compatiblePose(a,b){
  const trace=a.R.reduce((s,v,j)=>s+v*b.R[j],0)
  return trace>1+2*Math.cos(Math.PI/9)&&Math.abs(Math.log(a.translation[2]/b.translation[2]))<.12
}

function settings(env, args = []) {
  const recover=env.MOV3D_RECOVERY??'auto'
  if(!['off','auto'].includes(recover))throw Error('Invalid recovery setting')
  const mode = env.MOV3D_MODE || args[1] || 'red'
  if (!['auto','camera','red','plate','planar'].includes(mode)) throw Error('Invalid tracking mode')
  const numeric = (value,n) => {
    if (!value?.trim()) return undefined
    const fields=value.trim().split(/\s+/)
    const values=fields.map(Number)
    if (values.length!==n || !fields.every(v=>/^[+-]?(?:\d+(?:\.\d+)?|\.\d+)$/.test(v)) || !values.every(Number.isFinite))
      throw Error('Invalid calibration or selection setting')
    return values
  }
  const [focal35] = numeric(env.MOV3D_FOCAL35,1) || []
  const [k1,k2] = numeric(env.MOV3D_RADIAL,2) || [0,0]
  const quad=env.MOV3D_ROI?.trim().split(/\s+/).length===8
  const roi = numeric(env.MOV3D_ROI,quad?8:4), dimensions = numeric(env.MOV3D_DIMENSIONS,2)
  calibration(480/270,focal35,k1,k2)
  if (roi) (quad?validateQuad:validateRoi)(roi)
  if (mode==='planar'&&!roi) throw Error('Select a rectangle or four corners')
  if (dimensions && (!roi || focal35==null || !dimensions.every(v=>v > 0 && v <= 100000)))
    throw Error('Target dimensions require a selection, a calibrated focal length and two positive lengths in mm')
  if ((roi||dimensions) && mode!=='auto' && mode!=='planar') throw Error('Target settings require automatic or planar mode')
  return {mode,focal35,k1,k2,roi,dimensions,recover}
}

function localPath(value) {
  if (!value) throw Error('Choose a local file')
  const absolute=path.resolve(value)
  if (process.platform==='win32'&&!/^[A-Za-z]:\\/.test(absolute)) throw Error('Choose a local drive')
  return absolute
}

async function analyze(cv,input,options,open=decode) {
  const {mode,focal35,k1,k2,roi,dimensions}=options
  const useRgb=mode==='red'||mode==='plate'
  const frameInfo=[],breaks=new Set()
  let previousStrip
  // Selections and targets use the fixed 480 x 270 grid. The camera may use a larger one.
  let camera, lens, lensImage, normalize, target, targetError, cameraError, ended=false
  const warnings=[]
  const stream=open(input,useRgb?'rgb24':'gray',(aspect,raster=[480,270])=>{
    camera=calibration(aspect,focal35,k1,k2)
    normalize=makeNormalizer(camera,raster)
    lens=camera
    if(raster[0]!==480||raster[1]!==270){
      lens=cameraGrid(raster,camera)
      lensImage=makeNormalizer(lens,raster)
    }
    if(roi)target=createPlaneTracker(cv,roi,{camera,dimensions})
  },mode==='auto'||mode==='camera')
  const observed=[], plateFrames=[]
  let decoded=0, decodeError
  async function read() {
    let current
    try{current=await stream.next()}catch(error){decodeError=error;throw error}
    if(current.done){ended=true;return}
    decoded++
    if(!normalize)throw Error('Missing display aspect')
    const image=lensImage&&lensImage(current.value)
    if(image&&(!target||targetError))return image
    const data=normalize(current.value)
    if(mode==='plate'){
      plateFrames.push(plate(cv,data,3,camera.f))
      return data
    }
    let gray=data
    if(useRgb){
      observed.push(redBody(data,3))
      gray=decode.luma(data)
    }
    if(target&&!targetError){
      try{
        if(options.recover!=='off'){
          const strip=stripSamples(gray,camera.bounds)
          if(!sameBackdrop(previousStrip,strip))breaks.add(decoded-1)
          previousStrip=strip
        }
        const frame=target.push(gray)
        if(frame.corners){
          const xs=frame.corners.map(p=>p[0]), ys=frame.corners.map(p=>p[1])
          frameInfo[decoded-1]=[Math.min(...xs)-7,Math.min(...ys)-7,Math.max(...xs)+7,Math.max(...ys)+7]
        }
      }catch(error){targetError=error}
    }
    return image||gray
  }

  try{
    const first=await read()
    if(first===undefined)throw Error('No video frames')
    let cameraResult
    if(mode==='auto'||mode==='camera'||mode==='red'){
      const [left,top,width,height]=lens.bounds, [l,t,w]=camera.bounds, zoom=w/width
      const usable=(i,x,y)=>{
        if(x<left+7||y<top+7||x>left+width-7||y>top+height-7)return false
        const box=frameInfo[i]
        x=l+(x-left)*zoom;y=t+(y-top)*zoom
        return !box || x<box[0]||x>box[2]||y<box[1]||y>box[3]
      }
      try{
        cameraResult=await sequence(cv,solve,Infinity,i=>i===0?first:read(),mode==='red'?observed:null,lens.f,
          {usable,compact:mode!=='red',size:[lens.width,lens.height]})
        cameraResult.f=camera.f
        if(cameraResult.segments)warnings.push({track:"camera",code:"separate_origins",message:"Trechos com origens independentes. Não unir as câmeras."})
        if(!cameraResult.frames.some(Boolean))throw Error('No camera pose')
      }catch(error){cameraError=error;cameraResult=undefined}
    }
    if(decodeError)throw decodeError
    if(cameraError&&(!target||targetError))throw targetError||cameraError
    while(!ended)await read()
    if(mode==='plate'){
      if(!plateFrames.some(p=>p.estimated))throw Error('No plate found')
      return {frames:plateFrames,calibration:camera,decoded,mode,evidence:poseEvidence(plateFrames,p=>p.estimated)}
    }
    let targetResult
    if(roi&&!targetError){
      if(target.frames.some(p=>p.status==='estimated')){
        targetResult={roi,width:480,height:270,frames:target.frames,evidence:targetEvidence(target)}
        if(dimensions)targetResult.dimensionsMm=dimensions
        const enabled=options.recover!=='off'
        const predictions=enabled ? bridgeTarget(cv,target.frames,breaks,camera,dimensions) : []
        targetResult.continuity={enabled,predictions,estimated:predictions.length,
          poses:predictions.filter(row=>row.pose).length,unresolved:targetResult.evidence.absent-predictions.length}
      }else targetError=Error('No verified target track after the first frame')
    }
    if(cameraError)warnings.push({track:'camera',message:cameraError.message})
    if(targetResult){
      const missing=targetResult.evidence.absent
      if(missing)warnings.push({track:'target',code:'target_gaps',frames:missing,
        message:'Target identity could not be verified in these frames'})
      if(dimensions){
        const withoutPose=targetResult.frames.filter(frame=>frame.corners&&!frame.pose).length
        if(withoutPose)warnings.push({track:'target',code:'pose_gaps',frames:withoutPose,
          message:'Target corners were tracked but a metric pose could not be estimated'})
      }
    }
    if(mode==='planar'){
      if(!targetResult)throw targetError
      return {...targetResult,calibration:camera,decoded,mode,warnings}
    }
    if(!cameraResult&&!targetResult)throw targetError||cameraError||Error('No tracking evidence')
    if(targetError)warnings.push({track:'target',message:targetError.message})
    return {...(cameraResult||{frames:Array(decoded).fill(null),cloud:[],scale:'relative',f:camera.f}),
      calibration:camera,decoded,mode,target:targetResult||null,warnings,
      cameraEvidence:poseEvidence(cameraResult?.frames||Array(decoded).fill(null),Boolean)}
  }finally{target?.close();await stream.return()}
}

async function main(args,env) {
  const preview=args[0]==='--preview'
  const options=settings(preview?{...env,MOV3D_MODE:'camera',MOV3D_ROI:'',MOV3D_DIMENSIONS:''}:env,args)
  const input=localPath(env.MOV3D_INPUT||(preview?undefined:args[0])), out=localPath(env.MOV3D_OUTPUT)
  if (!fs.statSync(input).isFile())throw Error('Choose an existing local video file')
  if (fs.existsSync(out))throw Error('Choose a new output file')
  if(preview){
    const image=await previewImage(input,options)
    fs.writeFileSync(out,image,{flag:'wx'})
    return
  }
  const cv=await require('./cv.js')
  const result=await analyze(cv,input,options)
  fs.writeFileSync(out,JSON.stringify(result),{flag:'wx'})
  if(result.calibration && ['camera','auto','red'].includes(result.mode)){
    try{
      const jsx=afterEffects(result)
      if(jsx){fs.writeFileSync(out+'.jsx',jsx,{flag:'wx'});console.log('AfterEffects')}
    }catch{console.log('Partial JSX')}
    try{
      let shape
      for(const quick of [false,true])if(!shape)try{
        const seen=probe(input,quick)
        shape={...seen,times:quick?undefined:seen.times,video:path.resolve(input)}
      }catch{} // Without it the cameras still open.
      const py=blenderScript(result,shape)
      if(py){fs.writeFileSync(out+'.py',py,{flag:'wx'});console.log('BlenderCamera')}
    }catch{console.log('Partial Blender')}
  }
  if(result.warnings?.length)console.log('Partial')
  if(result.cameraEvidence)console.log('Measured',result.frames.filter(Boolean).length,result.decoded)
  console.log('Saved',result.decoded,'frames')
}

async function previewImage(input,options,open=decode){
  let normalize
  const decoder=open(input,'rgb24',aspect=>{normalize=makeNormalizer(calibration(aspect,options.focal35,options.k1,options.k2))})
  try{
    const {value,done}=await decoder.next()
    if(done || !normalize)throw Error('No video frames available for preview')
    const rgb=normalize(value), w=480, h=270, stride=w*3, header=54
    const bmp=Buffer.alloc(header+h*stride)
    bmp.write('BM');bmp.writeUInt32LE(bmp.length,2);bmp.writeUInt32LE(header,10)
    bmp.writeUInt32LE(40,14);bmp.writeInt32LE(w,18);bmp.writeInt32LE(-h,22)
    bmp.writeUInt16LE(1,26);bmp.writeUInt16LE(24,28);bmp.writeUInt32LE(stride*h,34)
    for(let i=0,j=header;i<rgb.length;i+=3,j+=3){
      bmp[j]=rgb[i+2];bmp[j+1]=rgb[i+1];bmp[j+2]=rgb[i]
    }
    return bmp
  }finally{await decoder.return()}
}

if(require.main===module)main(process.argv.slice(2),process.env).catch(error=>{
  console.error(error.message)
  process.exitCode={texture:4,still:5,lost:6}[error.reason]||1
})
module.exports={analyze,settings,previewImage,bridgeTarget}

// Only numeric tracking data is serialized into the script.
function afterEffects(result){
  const [, ,w,h]=result.calibration.bounds
  const valid=(v,n)=>Array.isArray(v)&&v.length===n&&v.every(Number.isFinite)
  if(!(w>0&&h>0&&Number.isFinite(result.f)&&result.f>0))throw Error('Invalid camera')
  const runs=[]
  for(const segment of result.segments||[{start:0,end:result.frames.length,cloud:result.cloud,seen:result.seen}]){
    let run
    for(let i=segment.start;i<segment.end;i++){
      const pose=result.frames[i]
      if(!pose){run=null;continue}
      if(!valid(pose.C,3)||!valid(pose.R,9))throw Error('Invalid pose')
      if(!run){
        run={start:i,keys:[],segment}
        runs.push(run)
      }
      const r=pose.R,prev=run.keys.at(-1)?.[1]
      const degrees=[Math.atan2(-r[7],r[8]),Math.asin(Math.max(-1,Math.min(1,r[6]))),Math.atan2(-r[3],r[0])].map((a,k)=>{
        const d=a*180/Math.PI
        return prev?d+360*Math.round((prev[k]-d)/360):d
      })
      run.keys.push([pose.C,degrees])
    }
  }
  if(!runs.length)return
  for(const run of runs){
    // Long moves: only points visible in this stretch, spread over its duration.
    const {cloud,seen}=run.segment, last=run.start+run.keys.length-1
    const rows=cloud.map((p,j)=>[p,seen?.[j]]).filter(([p,s])=>valid(p,3)&&(!s||s[0]<=last&&s[1]>=run.start))
    if(seen)rows.sort((a,b)=>a[1][0]-b[1][0])
    const step=seen?Math.max(1,rows.length/40):1
    run.points=Array.from({length:Math.min(rows.length,seen?40:20)},(_,k)=>rows[Math.floor(k*step)][0])
    delete run.segment
  }
  return `(function(){
var c=app.project.activeItem;
if(!(c instanceof CompItem)||Math.abs(c.width*c.pixelAspect/c.height-${w/h})>0.005||c.duration/c.frameDuration+0.01<${result.frames.length})throw Error("Selecione a composição original com a mesma proporção, duração e FPS.");
var runs=${JSON.stringify(runs)},dt=c.frameDuration;
function pos(p){return [c.width/2+p[0]*1000,c.height/2+p[1]*1000,p[2]*1000];}
app.beginUndoGroup("MOV.3D");
try{
 for(var i=0;i<runs.length;i++){
  var s=runs[i],a=s.start*dt,b=(s.start+s.keys.length)*dt;
  var cam=c.layers.addCamera("MOV.3D "+(i+1),[c.width/2,c.height/2]);
  cam.autoOrient=AutoOrientType.NO_AUTO_ORIENT;
  cam.inPoint=a;cam.outPoint=b;
  cam.property("ADBE Camera Options Group").property("ADBE Camera Zoom").setValue(c.width*${result.f/w});
  var g=cam.property("ADBE Transform Group");
  for(var j=0;j<s.keys.length;j++){
   g.property("ADBE Position").setValueAtTime(a+j*dt,pos(s.keys[j][0]));
   g.property("ADBE Orientation").setValueAtTime(a+j*dt,s.keys[j][1]);
  }
  for(var k=0;k<s.points.length;k++){
   var n=c.layers.addNull();n.threeDLayer=true;n.name="MOV.3D "+(i+1)+" P"+(k+1);
   n.inPoint=a;n.outPoint=b;n.property("ADBE Transform Group").property("ADBE Position").setValue(pos(s.points[k]));
  }
 }
}finally{app.endUndoGroup();}
})();`
}
module.exports.afterEffects=afterEffects

// A new scene keeps the open one untouched. Independent reconstructions stay in separate collections,
// and timeline markers switch to the camera of each one.
function blenderScript(result,shape){
  if(!result.frames.some(Boolean))return
  const [,,w,h]=result.calibration.bounds
  if(![w,h,result.f].every(x=>Number.isFinite(x)&&x>0))throw Error('Invalid lens')
  const vector=(v,n)=>{
    if(!Array.isArray(v)||v.length!==n||!v.every(Number.isFinite))throw Error('Invalid camera vector')
    return v
  }
  const blocks=[]
  for(const s of result.segments||[{start:0,end:result.frames.length,cloud:result.cloud}]){
    let block
    for(let i=s.start;i<s.end;i++){
      const p=result.frames[i]
      if(!p){block=null;continue}
      if(!block){
        block={start:i,points:s.cloud.map(x=>vector(x,3)),poses:[]}
        blocks.push(block)
      }
      block.poses.push([vector(p.C,3),vector(p.R,9)])
    }
  }
  return `import bpy
from mathutils import Matrix, Vector
shape = ${shape?`dict(w=${shape.w}, h=${shape.h}, fps=${shape.fps}, video=${JSON.stringify(shape.video)})`:'None'}
scene = bpy.data.scenes.new("MOV.3D")
times = ${shape?.times?.length===result.frames.length?JSON.stringify(shape.times.map(t=>+t.toFixed(6))):'None'}
clip = None
if shape:
    r = scene.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = shape["w"], shape["h"], 100
    r.fps = max(1, round(shape["fps"]))
    r.fps_base = r.fps / shape["fps"]
    try:
        clip = bpy.data.movieclips.load(shape["video"], check_existing=True)
    except RuntimeError:
        print("MOV.3D: video not found, cameras only")
# Blender plays the clip at a fixed rate. In variable rate videos each key goes to the real moment of its frame.
count = ${result.frames.length}
at = [1 + i for i in range(count)]
if times and shape:
    rate = clip.fps if clip and clip.fps > 0 else shape["fps"]
    real = [1 + (t - times[0]) * rate for t in times]
    if max(abs(a - b) for a, b in zip(at, real)) >= .5 and all(b > a for a, b in zip(real, real[1:])):
        at = real
        scene.render.fps = max(1, round(rate))
        scene.render.fps_base = scene.render.fps / rate
scene.frame_start, scene.frame_end = 1, max(1, -int(-at[-1] // 1))
flip = Matrix.Diagonal(Vector((1,-1,-1)))
blocks = ${JSON.stringify(blocks)}
for index, block in enumerate(blocks, 1):
    first = block["start"]
    name = "MOV.3D %d [%d-%d]" % (index, first+1, first+len(block["poses"]))
    group = bpy.data.collections.new(name)
    scene.collection.children.link(group)
    data = bpy.data.cameras.new(name)
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = 36
    data.lens = ${36*result.f/w}
    cam = bpy.data.objects.new(name, data)
    group.objects.link(cam)
    if clip:
        bg = data.background_images.new()
        bg.source, bg.clip, bg.alpha = "MOVIE_CLIP", clip, 1
        data.show_background_images = True
    scene.timeline_markers.new(name, frame=round(at[first])).camera = cam
    if scene.camera is None:
        scene.camera = cam
    cam.rotation_mode = "QUATERNION"
    prev = None
    for frame, (center, r) in zip(at[first:], block["poses"]):
        cam.location = flip @ Vector(center)
        q = (flip @ Matrix((r[:3],r[3:6],r[6:])).transposed() @ flip).to_quaternion()
        if prev is not None and prev.dot(q)<0:
            q.negate()
        cam.rotation_quaternion = q
        prev = q
        cam.keyframe_insert(data_path="location",frame=frame)
        cam.keyframe_insert(data_path="rotation_quaternion",frame=frame)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(x,-y,-z) for x,y,z in block["points"]], [], [])
    mesh.update()
    group.objects.link(bpy.data.objects.new(name+" Points", mesh))
scene.frame_set(1)
if bpy.context.window:
    bpy.context.window.scene = scene
`
}
module.exports.blenderScript=blenderScript
