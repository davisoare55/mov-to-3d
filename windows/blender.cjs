// Export the camera mode JSON as a Python script for Blender 4.2 or newer: a new scene, never the open one.
// Usage: node blender.cjs result.json|- video.mp4 new.py [objects.json]
// Ideas from the Blender export of davisoare55/mov-to-3d (branch windows-build6, windows/video.cjs), GPL-3.0.
const {model,runs,product,command}=require('./after.cjs'),L=require('./lang.cjs')
const AROUND=32

// Camera axes (x right, y down, z forward) to Blender's Z up: (x, z, -y). A Blender camera looks down its own -Z.
const UP=[1,0,0,0,0,1,0,-1,0],DOWN=[1,0,0,0,0,-1,0,1,0],LENS=[1,0,0,0,-1,0,0,0,-1]
const up=([x,y,z])=>[x,z,-y]
// Wire mesh of the measured shape, in the axes of its empty. Y of the object (downwards) becomes -Z.
function mesh({shape,size,profile}){
 if(!size)return null
 let verts=[],faces=[]
 // A solid of revolution from [y, radius] rings, top to bottom, closed at both ends.
 const lathe=rings=>{
  for(const [y,r] of rings)for(let k=0;k<AROUND;k++){const a=2*Math.PI*k/AROUND;verts.push(up([r*Math.cos(a),y,r*Math.sin(a)]))}
  for(let j=0;j+1<rings.length;j++)for(let k=0;k<AROUND;k++){const a=j*AROUND,n=(k+1)%AROUND;faces.push([a+k,a+n,a+AROUND+n,a+AROUND+k])}
  const last=(rings.length-1)*AROUND
  faces.push(Array.from({length:AROUND},(_,k)=>AROUND-1-k),Array.from({length:AROUND},(_,k)=>last+k))
 }
 if(shape==='cylinder'){
  const [wide,tall]=size
  lathe(profile?profile.map(([y,r])=>[y*tall,r*tall]):[[-tall/2,wide/2],[tall/2,wide/2]])
 }else if(shape==='ball'){
  const r=size[0]/2,n=16
  lathe(Array.from({length:n-1},(_,j)=>{const a=Math.PI*(j+1)/n;return [-r*Math.cos(a),r*Math.sin(a)]}))
  // The poles close the two end rings.
  faces.length-=2
  const top=verts.push(up([0,-r,0]))-1,bottom=verts.push(up([0,r,0]))-1,last=(n-2)*AROUND
  for(let k=0;k<AROUND;k++){const m=(k+1)%AROUND;faces.push([top,m,k],[bottom,last+k,last+m])}
 }else if(shape==='box'){
  const [x,y,z]=size.map(v=>v/2)
  for(const a of [-x,x])for(const b of [-y,y])for(const c of [-z,z])verts.push(up([a,b,c]))
  faces=[[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]]
 }else return null
 return {verts,faces}
}
// d and o as in after.cjs. Frames are one-based here: scene frame 1 is the first video frame.
function scene(d,info,video,o){
 const m=model(d,info,o),{w,h,fps}=info,at=m.at.map(f=>f+1),total=at.length
 // Held keys: the last one before frames without a measure.
 const holds=frames=>frames.filter((i,n)=>n+1<frames.length&&frames[n+1]>i+1).map(i=>at[i])
 // [frame, shown] each time it changes.
 const shown=list=>{const on=new Set(list);return at.flatMap((f,i)=>!i||on.has(i)!==on.has(i-1)?[[f,on.has(i)]]:[])}
 const gaps=missing=>runs(missing).map(([a,b])=>({frame:at[a],name:L('sem medida','not measured')+' '+Math.round(at[a])+(b>a?'-'+Math.round(at[b]):'')}))
 const camera={frames:m.camera.map(k=>at[k.i]),P:m.camera.map(k=>up(k.P)),R:m.camera.map(k=>product(UP,product(k.A,LENS))),holds:holds(m.camera.map(k=>k.i)),
  lens:36*m.f/Math.max(m.W,m.H)}
 if(m.still)camera.holds=[]
 const objects=m.objects.filter(j=>j.keys.length).map(j=>{
  const seen=j.keys.map(k=>k.i),solid=j.keys.filter(k=>k.solid).map(k=>k.i),shape=solid.length?mesh(j):null
  return {name:j.name,frames:seen.map(i=>at[i]),P:j.keys.map(k=>up(k.P)),R:j.keys[0].A?j.keys.map(k=>product(UP,product(k.A,DOWN))):null,
   S:j.keys[0].k===null?null:j.keys.map(k=>k.k),holds:holds(seen),shown:shown(seen),size:j.size?Math.max(...j.size)*.7:j.shape==='point'?.15:.5,
   // The mesh shows where the solid fitted: a frame measured as an outline alone has none.
   mesh:shape&&{...shape,shown:shown(solid)}}
 })
 return {w,h,fps,video,end:Math.max(1,Math.ceil(at[total-1])),camera,points:m.points.map(up),objects,markers:m.still?[]:gaps(m.missing)}
}
const CODE=()=>`# ${L('MOV.3D para Blender 4.2 ou mais novo: abra em Scripting > Abrir e clique em Executar.','MOV.3D for Blender 4.2 or newer: open it with Scripting > Open and click Run Script.')}
# ${L('Cria uma cena nova, sem mexer na que estiver aberta.','It creates a new scene and leaves the open one alone.')}
import json
import math
import os
import bpy
from mathutils import Matrix

D = json.loads(r'''PAYLOAD''')

scene = bpy.data.scenes.new("MOV.3D")
render = scene.render
render.resolution_x, render.resolution_y, render.resolution_percentage = D["w"], D["h"], 100
render.fps = max(1, round(D["fps"]))
render.fps_base = render.fps / D["fps"]
scene.frame_start, scene.frame_end = 1, D["end"]
scene.view_settings.view_transform = "Standard"


def add(name, data=None, group=None):
    ob = bpy.data.objects.new(name, data)
    (group or scene.collection).objects.link(ob)
    return ob


def curves(ob):
    action = ob.animation_data.action
    if getattr(action, "layers", None):
        for layer in action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    yield from bag.fcurves
    else:
        yield from action.fcurves


def key(ob, path, frame, value):
    setattr(ob, path, value)
    ob.keyframe_insert(data_path=path, frame=frame)


def move(ob, frames, places, turns, scales):
    last = None
    ob.rotation_mode = "QUATERNION"
    for n, frame in enumerate(frames):
        key(ob, "location", frame, places[n])
        if turns:
            r = turns[n]
            q = Matrix((r[0:3], r[3:6], r[6:9])).to_quaternion()
            if last is not None and last.dot(q) < 0:
                q.negate()
            last = q
            key(ob, "rotation_quaternion", frame, q)
        if scales:
            key(ob, "scale", frame, (scales[n],) * 3)


def show(ob, changes, render_too):
    for frame, visible in changes:
        key(ob, "hide_viewport", frame, not visible)
        if render_too:
            key(ob, "hide_render", frame, not visible)


def smooth(ob, holds):
    # Straight lines between keys; the held ones and visibility jump.
    if not ob.animation_data:
        return
    for curve in curves(ob):
        for point in curve.keyframe_points:
            held = curve.data_path.startswith("hide") or any(abs(point.co.x - f) < 0.01 for f in holds)
            point.interpolation = "CONSTANT" if held else "LINEAR"


far = max([10.0] + [math.hypot(*p) for p in D["points"]] + [math.hypot(*p) for o in D["objects"] for p in o["P"]])
data = bpy.data.cameras.new("MOV.3D Camera")
data.sensor_fit = "AUTO"
data.sensor_width = 36
data.lens = D["camera"]["lens"]
data.clip_start, data.clip_end = 0.01, max(1000.0, far * 4)
if os.path.isfile(D["video"]):
    clip = bpy.data.movieclips.load(D["video"], check_existing=True)
    back = data.background_images.new()
    back.source, back.clip, back.alpha = "MOVIE_CLIP", clip, 1
    back.display_depth, back.frame_method = "BACK", "STRETCH"
    data.show_background_images = True
else:
    print("${L('MOV.3D: video nao encontrado, escolha-o na camera (Imagens de fundo):','MOV.3D: video not found, choose it in the camera (Background Images):')}", D["video"])
camera = add("MOV.3D Camera", data)
scene.camera = camera
C = D["camera"]
move(camera, C["frames"], C["P"], C["R"], None)
smooth(camera, C["holds"])
for gap in D["markers"]:
    scene.timeline_markers.new(gap["name"], frame=int(round(gap["frame"])))

points = bpy.data.collections.new("${L('MOV.3D Pontos','MOV.3D Points')}")
scene.collection.children.link(points)
for n, place in enumerate(D["points"], 1):
    ob = add("${L('Ponto','Point')} %02d" % n, group=points)
    ob.location = place
    ob.empty_display_size = 0.15

for item in D["objects"]:
    empty = add(item["name"])
    empty.empty_display_type = "ARROWS"
    empty.empty_display_size = item["size"]
    move(empty, item["frames"], item["P"], item["R"], item["S"])
    show(empty, item["shown"], True)
    smooth(empty, item["holds"])
    if item["mesh"]:
        mesh = bpy.data.meshes.new(item["name"] + " ${L('malha','mesh')}")
        mesh.from_pydata(item["mesh"]["verts"], [], item["mesh"]["faces"])
        mesh.update()
        shape = add(item["name"] + " ${L('malha','mesh')}", mesh)
        shape.parent = empty
        shape.display_type = "WIRE"
        shape.hide_render = True
        show(shape, item["mesh"]["shown"], False)
        smooth(shape, [])

scene.frame_set(1)
if bpy.context.window:
    bpy.context.window.scene = scene
`
// The payload is ASCII without apostrophes, so names and paths cannot break out of the Python string.
function script(data){
 const payload=JSON.stringify(data).replace(/'|[^\x20-\x7e]/g,c=>'\\u'+c.charCodeAt(0).toString(16).padStart(4,'0'))
 return CODE().replace('PAYLOAD',()=>payload)
}
const run=(...args)=>command('blender','.py',(d,info,video,o)=>{
 const data=scene(d,info,video.replace(/\\/g,'/'),o)
 return {text:script(data),data}
},args)
module.exports={scene,script,run}
if(require.main===module)try{
 const s=run(...process.argv.slice(2))
 console.log('Saved',s.camera.frames.length,s.points.length)
}catch(e){console.error(e.message);process.exitCode=1}
