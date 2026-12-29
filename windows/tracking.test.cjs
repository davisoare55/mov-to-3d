const {test} = require('node:test')
const assert = require('node:assert/strict')
const {performance} = require('node:perf_hooks')
const {calibration,makeNormalizer} = require('./calibration.cjs')
const {displayAspect,sourceAspect} = require('./decoder.cjs')
const {analyze,settings,previewImage} = require('./video.cjs')
const {createPlaneTracker} = require('./planar.js')
const path=require('node:path'), fs=require('node:fs')
const cvPath=process.env.MOV3D_TEST_CV || path.join(__dirname,'cv.js')
const available=fs.existsSync(cvPath)
if(process.env.MOV3D_REQUIRE_CV==='1' && !available)throw Error('The required OpenCV test runtime is missing')
const cv=()=>require(cvPath)
const roi=[130,61,152,148], W=480,H=270

function pattern(seed) {
  const data=Buffer.alloc(roi[2]*roi[3])
  for(let y=0;y<roi[3];y+=4)for(let x=0;x<roi[2];x+=4){
    seed=(1664525*seed+1013904223)>>>0
    for(let i=0;i<4;i++)data.fill(35+(seed>>>25), (y+i)*roi[2]+x,(y+i)*roi[2]+x+4)
  }
  return data
}

function shot(texture,x,y,cut=false) {
  const data=Buffer.alloc(W*H,34)
  if(texture)for(let dy=0;dy<roi[3];dy++){
    if(cut && dy>60 && dy<105)continue
    data.set(texture.subarray(dy*roi[2],(dy+1)*roi[2]),(y+dy)*W+x)
  }
  return data
}
function source(frames,aspect=16/9) {
  return async function* (input,format,onAspect) {
    onAspect(aspect)
    for (const frame of frames) yield frame
  }
}
const known=pattern(22)

test('calibrated long side, portrait bounds, no change at native aspect',()=>{
  const sensor=calibration(16/9,36), portrait=calibration(9/16,36)
  assert.equal(sensor.f,480)
  assert.equal(portrait.f,270)
  assert.deepEqual(portrait.bounds,[164.0625,0,151.875,270])
  assert.equal(calibration(16/9).f,432)
  assert.equal(calibration(16/9).source,'assumed')
  const gray=Buffer.alloc(W*H,118)
  assert.equal(makeNormalizer(sensor)(gray),gray)
  const normalized=makeNormalizer(portrait)(gray)
  assert.equal(normalized[0],0)
  assert.equal(normalized[W*135+239],118)
  assert.equal(normalized[W*135+479],0)
  assert.throws(()=>makeNormalizer(calibration(16/9,4,-1,-1)),/fold/)
  assert.equal(displayAspect('  Stream #0:0: Video: rawvideo, gray, 480x270 [SAR 81:256 DAR 9:16], q=2'),9/16)
  assert.equal(displayAspect('  Stream #0:0: Video: rawvideo, gray, 480x270, q=2'),16/9)
  assert.equal(displayAspect('  Stream #0:0: Video: h264, yuv420p, 480x270, q=2'),undefined)
  const scaler=(w,h,sar)=>sourceAspect(`[Parsed_scale_0 @ 0x1] w:${w} h:${h} fmt:yuv420p csp:bt709 range:tv sar:${sar} -> w:480 h:270 fmt:gray csp:unknown range:pc sar:0/1 flags:0x4`)
  assert.equal(scaler(540,960,'0/1'),9/16)
  assert.equal(scaler(1440,1080,'4/3'),16/9)
  assert.equal(sourceAspect("[Parsed_scale_0 @ 0x1] w:480 h:270 flags:'' interl:0"),undefined)
  assert.equal(displayAspect('  Stream #0:0: Video: rawvideo, gray, 480x270, q=2',9/16),9/16)
})

test('reject unsupported modes, malformed inputs and unsupported pose',()=>{
  const opts=settings({MOV3D_MODE:'auto',MOV3D_ROI:roi.join(' '),MOV3D_FOCAL35:'36',MOV3D_DIMENSIONS:'152 148'})
  assert.deepEqual(opts.dimensions,[152,148])
  for(const env of [
    {MOV3D_MODE:'--inspect'},
    {MOV3D_FOCAL35:'1201'},{MOV3D_FOCAL35:'3.99'},{MOV3D_FOCAL35:'0x32'},
    {MOV3D_MODE:'planar'},{MOV3D_MODE:'planar',MOV3D_ROI:'100 100 480 270'},
    {MOV3D_MODE:'auto',MOV3D_RADIAL:'0.02 -0.05'},
    {MOV3D_MODE:'auto',MOV3D_DIMENSIONS:'0 20'},
    {MOV3D_MODE:'red',MOV3D_ROI:roi.join(' ')}
  ])assert.throws(()=>settings(env))
})

test('selection preview matches the calibrated tracking grid and releases its decoder',async()=>{
  let cancelled=false
  async function* video(input,format,onAspect){
    assert.equal(format,'rgb24')
    onAspect(9/16)
    const frame=Buffer.alloc(W*H*3)
    for(let p=0;p<frame.length;p+=3){frame[p]=19;frame[p+1]=87;frame[p+2]=143}
    try{yield frame;assert.fail('preview continued decoding after the first frame')}
    finally{cancelled=true}
  }
  const bmp=await previewImage('fake',settings({MOV3D_MODE:'camera'}),video)
  assert.equal(bmp.toString('ascii',0,2),'BM')
  assert.equal(bmp.readInt32LE(18),480)
  assert.equal(bmp.readInt32LE(22),-270)
  assert.deepEqual([...bmp.subarray(54,57)],[0,0,0])
  const center=54+(480*135+240)*3
  assert.deepEqual([...bmp.subarray(center,center+3)],[143,87,19])
  assert.ok(cancelled)
})

test('known-size planar targets reject impostors and reacquire after loss',{skip:!available},async t=>{
  const start=performance.now()
  const frames=Array.from({length:25},(_,i)=>shot(known,roi[0]+i,roi[1]))
  frames[11]=shot(null,0,0)
  frames[12]=shot(pattern(55),roi[0]+12,roi[1])
  frames[18]=shot(known,roi[0]+18,roi[1],true)
  const actual=await analyze(await cv(),'fake',settings({
    MOV3D_MODE:'planar',MOV3D_ROI:roi.join(' '),MOV3D_FOCAL35:'36',MOV3D_DIMENSIONS:'152 148'}),source(frames))
  assert.equal(actual.frames.length,25)
  assert.equal(actual.frames[0].pose.units,'mm')
  assert.ok(Math.abs(actual.frames[0].pose.translation[2]-480)<.1)
  assert.ok(actual.frames[10].corners)
  assert.equal(actual.frames[10].segment,0)
  for(const row of actual.frames.slice(11,13)){
    assert.equal(row.corners,null)
    assert.equal(row.pose,null)
    assert.equal(row.segment,null)
    assert.equal(row.reacquired,false)
  }
  assert.match(actual.frames[13].method,/reference/)
  assert.equal(actual.frames[13].pose.units,'mm')
  assert.equal(actual.frames[13].segment,1)
  assert.equal(actual.frames[13].reacquired,true)
  assert.equal(actual.frames[14].segment,1)
  assert.equal(actual.frames[14].reacquired,false)
  assert.deepEqual(actual.warnings.map(({code,frames})=>[code,frames]),[['target_gaps',2]])
  assert.ok(actual.evidence.flow>10)
  assert.ok(actual.frames.some(frame=>frame.method==='flow+appearance+reference'))
  let largestError=0
  for(const [i,frame] of actual.frames.entries()){
    if(!frame.corners)continue
    largestError=Math.max(largestError,...frame.corners.map(([x,y],j)=>Math.hypot(x-[130,282,282,130][j]-i,y-[61,61,209,209][j])))
  }
  assert.ok(largestError<3,largestError)
  t.diagnostic(JSON.stringify({frames:actual.frames.length,largestError,evidence:actual.evidence,seconds:(performance.now()-start)/1000}))
})

test('automatic exports independently verified target and reports missing camera',{skip:!available},async()=>{
  const frames=Array.from({length:9},(_,i)=>shot(known,roi[0]+i,roi[1]))
  const options=settings({MOV3D_MODE:'auto',MOV3D_ROI:roi.join(' ')})
  const result=await analyze(await cv(),'fake',options,source(frames))
  assert.equal(result.decoded,9)
  assert.ok(result.frames.every(frame=>frame===null))
  assert.ok(result.target.frames[8].corners)
  assert.equal(result.target.frames[8].pose,undefined)
  assert.deepEqual(result.calibration.distortion,{k1:0,k2:0})
  assert.equal(settings({MOV3D_RADIAL:'0 0'}).k1,0)
  assert.equal(result.warnings[0].track,'camera')
  const blank=shot(null,0,0)
  await assert.rejects(analyze(await cv(),'fake',options,source([blank,blank])),/Insufficient target texture/)
  await assert.rejects(analyze(await cv(),'fake',options,source(frames,9/16)),/active picture/)
  async function* truncated(input,format,onAspect){onAspect(16/9);yield frames[0];yield frames[1];throw Error('decode failed')}
  await assert.rejects(analyze(await cv(),'fake',options,truncated),/decode failed/)
})

test('periodic reference checks provide a compute saving while retaining verified frames',{skip:!available},async t=>{
  const c=await cv()
  const frames=Array.from({length:35},(_,i)=>shot(known,roi[0]+i,roi[1]))
  function time(referenceInterval){
    const started=performance.now(), tracker=createPlaneTracker(c,roi,{referenceInterval})
    try{
      frames.forEach(frame=>tracker.push(frame))
      return {ms:performance.now()-started,accepted:tracker.frames.filter(f=>f.corners).length,...tracker.counts}
    }finally{tracker.close()}
  }
  time(8)
  const periodic=time(8), everyFrame=time(1)
  assert.equal(periodic.accepted,frames.length)
  assert.equal(everyFrame.accepted,frames.length)
  assert.ok(periodic.referenceSearches<everyFrame.referenceSearches/3)
  t.diagnostic(JSON.stringify({periodic,everyFrame}))
})

test('constant and moving camera sequences produce distinct evidence',{skip:!available},async t=>{
  const markers=[]
  let seed=114
  const rng=()=>((seed=(1664525*seed+1013904223)>>>0)/2**32)
  for(let y=20;y<250;y+=18)for(let x=27;x<450;x+=18){
    const z=4+rng()*7, pixels=Array.from({length:121},()=>35+Math.floor(rng()*205))
    markers.push({x,y,z,pixels})
  }
  const c=await cv()
  const render=tx=>{
    const result=Buffer.alloc(W*H,36)
    for(const {x,y,z,pixels} of markers){
      const left=Math.round(x-432*tx/z)-5, top=y-5
      for(let dy=0;dy<11;dy++)for(let dx=0;dx<11;dx++)
        result[(top+dy)*W+left+dx]=pixels[dy*11+dx]
    }
    return result
  }
  const options=settings({MOV3D_MODE:'camera',MOV3D_FOCAL35:'32.4'})
  const still=render(0)
  await assert.rejects(analyze(c,'fake',options,source([still,still,still])),/insufficient displacement/)
  const positions=[0,.015,.03,.045,.06,.08,.10,.12,.15,.18,.16,.13,.09,.04,0]
  const start=performance.now()
  const actual=await analyze(c,'fake',options,source(positions.map(render)))
  assert.equal(actual.frames.length,positions.length)
  assert.ok(actual.frames.filter(Boolean).length>=12)
  assert.ok(actual.anchorFrame>3&&actual.anchorFrame<positions.length-1)
  assert.ok(actual.cloud.length>20)
  const cut=await analyze(c,'fake',options,source([...positions.map(render),Buffer.alloc(W*H),...positions.map(render)]))
  assert.equal(cut.frames.length,31)
  assert.equal(cut.frames[15],null)
  assert.deepEqual(cut.segments.map(s=>[s.start,s.end]),[[0,15],[16,31]])
  t.diagnostic(JSON.stringify({anchor:actual.anchorFrame,poses:actual.frames.filter(Boolean).length,points:actual.cloud.length,seconds:(performance.now()-start)/1000}))
})

const fixture=process.env.MOV3D_TEST_PLANAR_FIXTURE
test('only a reliable return with the same backdrop can close a short gap',()=>{
  const {bridgeTarget}=require('./video.cjs')
  const camera=calibration(16/9)
  const lane=Array.from({length:12},(_,i)=>i>=4&&i<8?
    {corners:null}:{corners:[[40+i,20],[140+i,20],[140+i,120],[40+i,120]],
      segment:i>=8?1:0,method:i===8?'rim-reference':'rim-flow',reacquired:i===8})
  const snap=JSON.stringify(lane)
  const bridge=(frames=lane,cuts=[])=>bridgeTarget(null,frames,new Set(cuts),camera)
  assert.deepEqual(bridge().map(row=>[row.frame,Math.round(row.corners[0][0])]),[[4,44],[5,45],[6,46],[7,47]])
  assert.deepEqual(bridge(lane,[7]),[])
  assert.deepEqual(bridge(lane.slice(0,10)),[])
  assert.deepEqual(bridge(lane.map((f,i)=>i===6?{...f,method:'disagreement'}:f)),[])
  assert.deepEqual(bridge(lane.map((f,i)=>i>=8?{...f,corners:f.corners.map(([x,y])=>[x+120,y])}:f)),[])
  assert.deepEqual(bridge(lane.map((f,i)=>i===8?{...f,method:'rim-flow'}:f)),[])
  assert.deepEqual(bridge([...lane.slice(0,4),...Array(14).fill({corners:null}),...lane.slice(8)]),[])
  assert.equal(JSON.stringify(lane),snap)
  assert.throws(()=>settings({MOV3D_RECOVERY:'force'}),/Invalid recovery/)
})

test('continuity toggle preserves pixel evidence and never scores estimates as real',{skip:!available||!fixture},async t=>{
  const input=path.join(fixture,'texture.mp4')
  const truth=JSON.parse(fs.readFileSync(path.join(fixture,'target.json')))
  const opts=settings({MOV3D_MODE:'planar',MOV3D_ROI:'120 55 239 159',MOV3D_FOCAL35:'36',MOV3D_DIMENSIONS:'239 159'})
  const out=await analyze(await cv(),input,opts)
  const off=await analyze(await cv(),input,{...opts,recover:'off'})
  assert.deepEqual(out.frames,off.frames)
  assert.deepEqual(out.evidence,off.evidence)
  assert.equal(out.evidence.absent,8)
  assert.equal(out.evidence.image.estimated,0)
  assert.equal(out.continuity.estimated,8)
  assert.equal(out.continuity.poses,8)
  assert.equal(out.continuity.unresolved,0)
  assert.equal(off.continuity.estimated,0)
  assert.equal(off.continuity.unresolved,8)
  const errors=[]
  for(const row of out.continuity.predictions){
    assert.equal(out.frames[row.frame].corners,null)
    assert.equal(out.frames[row.frame].pose,null)
    assert.equal(row.evidence,'estimated')
    assert.equal(row.pose.evidence,'estimated')
    assert.equal(row.pose.reprojectionPx,undefined)
    assert.ok(row.pose.translation.every(Number.isFinite))
    assert.equal(truth[row.frame].state,'hidden')
    row.corners.forEach(([x,y],j)=>errors.push(Math.hypot(x-truth[row.frame].corners[j][0],y-truth[row.frame].corners[j][1])))
  }
  const worst=Math.max(...errors)
  assert.ok(worst<1.3,worst)
  t.diagnostic(JSON.stringify({corners:errors.length,worst,estimated:out.continuity.estimated}))
})

test('planar fixture recovers after real occlusion with lower corner error',{skip:!available||!fixture},async t=>{
  const truth=JSON.parse(fs.readFileSync(path.join(fixture,'target.json')))
  const started=performance.now()
  const output=await analyze(await cv(),path.join(fixture,'texture.mp4'),
    settings({MOV3D_MODE:'planar',MOV3D_ROI:'120 55 239 159'}))
  assert.equal(output.frames.length,truth.length)
  const errors=[]
  for(const [i,frame] of output.frames.entries()){
    assert.equal(Boolean(frame.corners),truth[i].state!=='hidden','frame '+i)
    assert.equal(frame.reacquired,Boolean(frame.corners&&i&&truth[i-1].state==='hidden'),'frame '+i)
    if(!frame.corners){assert.equal(frame.segment,null);continue}
    assert.equal(frame.pose,undefined)
    frame.corners.forEach(([x,y],j)=>errors.push(Math.hypot(x-truth[i].corners[j][0],y-truth[i].corners[j][1])))
  }
  errors.sort((a,b)=>a-b)
  const p95=errors[Math.ceil(errors.length*.95)-1]
  assert.ok(p95<1.35,p95)
  t.diagnostic(JSON.stringify({p95,frames:output.frames.length,absent:output.evidence.absent,ms:performance.now()-started}))
})

test('inconsistent metric dimensions preserve the verified planar track',{skip:!available||!fixture},async()=>{
  const output=await analyze(await cv(),path.join(fixture,'texture.mp4'),settings({
    MOV3D_MODE:'planar',MOV3D_ROI:'120 55 239 159',MOV3D_FOCAL35:'36',MOV3D_DIMENSIONS:'1 100000'}))
  assert.equal(output.frames.filter(frame=>frame.corners).length,64)
  assert.ok(output.frames.every(frame=>frame.pose===null))
  assert.deepEqual(output.warnings.map(({code,frames})=>[code,frames]),
    [['target_gaps',8],['pose_gaps',64]])
})

const portraitFixture=process.env.MOV3D_TEST_PORTRAIT
test('real portrait material keeps aspect through decode, preview and tracking',{skip:!available||!portraitFixture},async t=>{
  const options=settings({MOV3D_MODE:'planar',MOV3D_ROI:'199 76 52 72'})
  const bmp=await previewImage(portraitFixture,options)
  assert.ok(bmp.subarray(54,54+164*3).every(byte=>byte===0))
  assert.ok(bmp.subarray(54+165*3,54+315*3).some(byte=>byte!==0))
  const actual=await analyze(await cv(),portraitFixture,options)
  assert.deepEqual(actual.calibration.bounds,[164.0625,0,151.875,270])
  assert.equal(actual.decoded,105)
  assert.equal(actual.frames.length,105)
  assert.ok(actual.frames.some(frame=>frame.status==='estimated'))
  const gaps=actual.frames.filter(frame=>!frame.corners).length
  assert.equal(actual.warnings.find(w=>w.code==='target_gaps')?.frames,gaps)
  t.diagnostic(JSON.stringify({decoded:actual.decoded,visible:actual.decoded-gaps,missing:gaps}))
})

test('four corners validate winding, edge length, finite values and active picture',()=>{
  const quad=[214,81,243,80,236,143,205,142]
  const {validateQuad}=require('./rim.cjs')
  assert.deepEqual(validateQuad(quad,calibration(9/16).bounds).flat(),quad)
  for(const q of [
    [214,81,205,142,236,143,243,80],[214,81,243,80,205,142,236,143],
    [214,81,214,81,236,143,205,142],[214,81,243,80,236,143,205,NaN],
    [214,81,215,80,236,143,205,142],[10,10,120,10,120,120,10,120],
  ])assert.throws(()=>validateQuad(q,calibration(9/16).bounds))
  assert.deepEqual(settings({MOV3D_MODE:'auto',MOV3D_ROI:quad.join(' ')}).roi,quad)
})

test('four corners keep a gap for blank frames, wrong texture, or two copies, then reacquire a unique target',{skip:!available},async()=>{
  const a=shot(known,30,61), b=shot(known,32,61)
  const twins=shot(known,50,61)
  const other=shot(known,270,61)
  for(let i=0;i<twins.length;i++)if(other[i]!==34)twins[i]=other[i]
  const frames=[a,b,shot(null,0,0),shot(pattern(9),32,61),twins,other,shot(known,272,61)]
  const options=settings({MOV3D_MODE:'planar',MOV3D_ROI:'30 61 182 61 182 209 30 209',MOV3D_FOCAL35:'36',MOV3D_DIMENSIONS:'152 148'})
  const result=await analyze(await cv(),'fake',options,source(frames))
  assert.deepEqual(result.frames.map(f=>f.status),['selected','estimated','absent','absent','absent','estimated','estimated'])
  for(const f of result.frames.slice(2,5)){
    assert.equal(f.corners,null);assert.equal(f.pose,null);assert.equal(f.segment,null)
  }
  assert.equal(result.frames[5].method,'rim-reference')
  assert.equal(result.frames[5].segment,1)
  assert.equal(result.frames[5].reacquired,true)
  assert.ok(result.frames[5].pose.reprojectionPx<1)
  assert.ok(Math.abs(result.frames[5].pose.translation[2]-480)<.1)
  assert.ok(result.frames[5].pose.R.every(Number.isFinite))
  assert.equal(result.frames[6].reacquired,false)
  assert.ok(Math.abs(result.frames[6].corners[0][0]-272)<1)
  assert.equal(result.evidence.absent,3)
  assert.deepEqual(result.evidence.image,{selected:1,observed:2,reacquired:1,estimated:0,absent:3})
  assert.equal(result.evidence.pose.estimatedOnReturn,1)
  assert.equal(result.evidence.pose.estimatedWithoutImage,0)
  assert.equal(Object.values(result.evidence.pose).reduce((a,b)=>a+b),7)
  assert.equal(result.frames[5].evidence,'reacquired')
  assert.equal(result.decoded,frames.length)
})

test('blank screen perimeter cannot turn noise into a track',{skip:!available},async()=>{
  const options=settings({MOV3D_MODE:'planar',MOV3D_ROI:'30 61 182 61 182 209 30 209'})
  const flat=Buffer.alloc(W*H,126)
  await assert.rejects(analyze(await cv(),'fake',options,source([flat,flat,shot(pattern(9),30,61)])),/No verified/)
})

test('real portrait with a moving screen keeps its outer rim and can be checked against annotated edges',
  {skip:!available||!portraitFixture},async t=>{
    const options=settings({MOV3D_MODE:'planar',MOV3D_ROI:'214 81 243 80 236 143 205 142'})
    const result=await analyze(await cv(),portraitFixture,options)
    assert.equal(result.decoded,105)
    assert.equal(result.evidence.absent,0)
    const marks=[
      [207,305,142,453,172,536,264,358],[226,301,160,443,191,525,284,358],
      [246,305,183,446,215,522,304,358],[240,309,177,453,208,533,300,358],
      [219,307,151,450,187,540,277,358],[219,307,144,461,176,547,275,358],
      [225,312,154,465,187,557,286,358],[205,316,133,470,168,569,267,358]
    ]
    const errors=[]
    for(const [i,m] of marks.entries()){
      const points=result.frames[(i+1)*13].corners.map(([u,v])=>[(u-164.0625)*960/270,v*960/270])
      for(const [j,k] of [0,3,2,1].entries()){
        const [x,y]=points[k], [a,b]=points[(k+1)%4]
        errors.push(Math.abs((a-x)*(m[2*j+1]-y)-(b-y)*(m[2*j]-x))/Math.hypot(a-x,b-y))
      }
    }
    errors.sort((a,b)=>a-b)
    const median=(errors[15]+errors[16])/2, p95=errors[29]*.55+errors[30]*.45
    assert.ok(median<6&&p95<14)
    t.diagnostic(JSON.stringify({observed:result.decoded-result.evidence.absent,compared:errors.length,
      medianPx:median,p95Px:p95,maxPx:errors.at(-1),raster:[540,960]}))
  })

test('JSX exports independent cameras and nulls, no animation across a lost frame',()=>{
  const {afterEffects}=require('./video.cjs')
  const pose={C:[1,0,0],R:[1,0,0,0,1,0,0,0,1]}
  const input={frames:[pose,pose,null,pose],cloud:[[1,0,4]],f:432,calibration:calibration(16/9)}
  const cameras=[],points=[],times=[],zoom=[]
  function layer(list){
    const obj={property(name){return this},setValueAtTime(t){times.push(t)},setValue(x){if(typeof x==='number')zoom.push(x)}}
    list.push(obj)
    return obj
  }
  class CompItem{}
  const activeItem=Object.assign(new CompItem(),{width:1920,height:1080,pixelAspect:1,duration:2,frameDuration:1/30,
    layers:{addCamera:()=>layer(cameras),addNull:()=>layer(points)}})
  const app={project:{activeItem},beginUndoGroup(){},endUndoGroup(){}}
  require('node:vm').runInNewContext(afterEffects(input),{app,CompItem,AutoOrientType:{NO_AUTO_ORIENT:0}})
  assert.deepEqual(zoom,[1728,1728])
  assert.equal(points.length,2)
  assert.equal(cameras[0].outPoint,2/30)
  assert.equal(cameras[1].inPoint,3/30)
  assert.deepEqual(times,[0,0,1/30,1/30,3/30,3/30])
  assert.throws(()=>afterEffects({...input,frames:[{...pose,C:[1,NaN,0]}]}),/Invalid pose/)
})

test('Blender preserves frame offsets and calibrated lens, rejecting corrupt geometry',()=>{
  const {blenderScript}=require('./video.cjs')
  const input={frames:[null,{C:[0,0,1],R:[1,0,0,0,1,0,0,0,1]}],cloud:[[1,2,3]],calibration:calibration(16/9),f:432}
  const script=blenderScript(input)
  assert.match(script,/"start":1/)
  assert.match(script,/data.lens = 32.4/)
  assert.match(script,/scene = bpy.data.scenes.new/) // The open scene and its camera stay untouched.
  assert.match(blenderScript(input,{w:1080,h:1920,fps:30000/1001,video:'C:\\a "b".mp4'}),/w=1080, h=1920, fps=29.97\d+, video="C:\\\\a \\"b\\".mp4"/)
  assert.throws(()=>blenderScript({...input,cloud:[[1,2,Infinity]]}))
  assert.equal(blenderScript({...input,frames:[null]}),undefined)
})
