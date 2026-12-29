// Export the camera mode JSON as an editable After Effects script. Footage is linked, never embedded.
// Usage: node after.cjs result.json video.mp4 new.jsx
const fs=require('node:fs'),path=require('node:path')
const {spawnSync}=require('node:child_process')
const windows=process.platform==='win32'
const bin=windows?path.join(__dirname,'ffmpeg.exe'):'ffmpeg'
const W=480,H=270,NULLS=30

// The size and rate come from the output stream, so they already include rotation metadata.
function parse(log,stats){
 const line=log.slice(log.indexOf('Output #0')).split(/\r?\n/).find(s=>/Stream #0:0.*Video:/.test(s))||''
 const size=line.match(/, (\d+)x(\d+)/),sar=line.match(/SAR (\d+):(\d+)/),rate=line.match(/, ([\d.]+)(k?) fps/)
 const stamps=stats.trim().split(/\r?\n/).map(s=>{const m=s.match(/^(-?\d+) (\d+)\/(\d+)$/);return m?m[1]*m[2]/m[3]:NaN})
 if(!size||!rate||!stamps.every(Number.isFinite))throw Error('Não foi possível ler a resolução e o fps do vídeo.')
 let fps=rate[1]*(rate[2]?1000:1)
 // FFmpeg prints two decimals: 29.97 stands for 30000/1001.
 const ntsc=Math.round(fps)*1000/1001
 if(Math.abs(fps-ntsc)<.006)fps=ntsc
 let times=stamps.map(t=>t-stamps[0])
 if(times.some((t,i)=>i&&t<=times[i-1]))throw Error('O vídeo tem tempos fora de ordem.')
 // Constant rate with rounded container timestamps: use the exact frame grid.
 if(times.every((t,i)=>Math.abs(t*fps-i)<.25))times=times.map((_,i)=>i/fps)
 return {w:Math.round(size[1]*(sar?sar[1]/sar[2]:1)),h:+size[2],fps,times}
}
// quick: only the first frame, enough for size and rate.
function probe(video,quick){
 const p=spawnSync(bin,['-hide_banner','-nostdin','-y','-protocol_whitelist','file','-i',video,...(quick?['-frames:v','1']:[]),'-fps_mode','passthrough','-stats_enc_pre_fmt','{ptsi} {tbi}','-stats_enc_pre','pipe:1','-f','rawvideo',windows?'NUL':'/dev/null'],{windowsHide:true,encoding:'utf8',maxBuffer:2**28})
 if(p.error||p.status!==0)throw Error('Não foi possível ler o vídeo.')
 return parse(p.stderr,p.stdout)
}
const local=({C,R},X)=>[0,1,2].map(r=>[0,1,2].reduce((s,k)=>s+R[3*r+k]*(X[k]-C[k]),0))
// After Effects orientation, Rx*Ry*Rz, of the camera-to-world matrix (transpose of R).
function orientation(R){
 const M=(r,c)=>R[3*c+r],deg=180/Math.PI,s=Math.max(-1,Math.min(1,M(0,2)))
 return (Math.abs(s)>.9999999?[Math.atan2(M(2,1),M(1,1)),Math.asin(s),0]
  :[Math.atan2(-M(1,2),M(2,2)),Math.asin(s),Math.atan2(-M(0,1),M(0,0))]).map(a=>a*deg)
}
// Farthest point sampling in the image, starting near the center.
function select(points,limit,near=[]){
 const chosen=[]
 let gap=points.map(p=>near.length?Math.min(...near.map(q=>Math.hypot(p.x-q.x,p.y-q.y))):1e9-Math.hypot(p.x,p.y))
 while(chosen.length<Math.min(limit,points.length)){
  let j=0
  gap.forEach((g,i)=>{if(g>gap[j])j=i})
  if(gap[j]<=0)break
  chosen.push(points[j])
  gap=gap.map((g,i)=>Math.min(g,Math.hypot(points[i].x-points[j].x,points[i].y-points[j].y)))
 }
 return chosen
}
function scene(d,info,video){
 const damaged=()=>Error('O JSON da câmera está danificado.')
 const vector=(a,n)=>Array.isArray(a)&&a.length===n&&a.every(Number.isFinite)
 if(!d||!Array.isArray(d.cloud)||!Array.isArray(d.frames)||!(d.f>0))throw Error('Este JSON não é do modo câmera 3D.')
 if(!d.frames.every(p=>p===null||p&&vector(p.C,3)&&vector(p.R,9)))throw damaged()
 // Shots with cuts come in independent parts, each one with its own origin and scale.
 const parts=d.segments||[{start:0,end:d.frames.length,cloud:d.cloud,seen:d.seen}]
 if(!Array.isArray(parts)||!parts.length)throw damaged()
 let last=0
 for(const p of parts){
  if(!p||!Number.isInteger(p.start)||!Number.isInteger(p.end)||p.start<last||p.end<=p.start||p.end>d.frames.length
   ||!Array.isArray(p.cloud)||!p.cloud.every(X=>vector(X,3)))throw damaged()
  // seen: first and last frame of each point in long shots. Otherwise every point is always visible.
  if(p.seen!==undefined&&!(Array.isArray(p.seen)&&p.seen.length===p.cloud.length&&p.seen.every(s=>vector(s,2))))throw damaged()
  last=p.end
 }
 const {w,h,fps,times}=info
 if(d.frames.length!==times.length)throw Error('O vídeo tem '+times.length+' quadros e o JSON tem '+d.frames.length+'. Escolha o vídeo que foi analisado.')
 // The analysis fits the picture inside the grid. Bounds are that area, so any shape keeps its own scale.
 const bounds=d.calibration?d.calibration.bounds:[0,0,d.width||W,d.height||H]
 if(!vector(bounds,4)||!(bounds[2]>0&&bounds[3]>0))throw damaged()
 if(Math.abs(w*bounds[3]/(h*bounds[2])-1)>.004)throw Error('O vídeo tem outra proporção: '+w+' × '+h+'. Escolha o vídeo que foi analisado.')
 const duration=times.at(-1)+1/fps
 if(!(fps>=1&&fps<=99&&w<=30000&&h<=30000&&duration<=10800))throw Error('O After não aceita este fps, tamanho ou duração.')
 if(!d.frames.some(Boolean))throw Error('O JSON não tem nenhum quadro com câmera medida.')
 const zoom=d.f*w/bounds[2],until=i=>i<times.length?times[i]:duration
 const shots=parts.map(p=>shot(p)).filter(Boolean)
 if(!shots.length)throw Error('A nuvem não tem pontos utilizáveis.')
 const base={w,h,fps,duration,video,zoom}
 return shots.length===1&&!d.segments?{...base,...shots[0]}:{...base,shots}

 function shot({start:first,end,cloud,seen}){
  const measured=[]
  for(let i=first;i<end;i++)if(d.frames[i])measured.push(i)
  if(!measured.length)return
  const spot=(p,i)=>{const [x,y,z]=local(d.frames[i],p.X);return {...p,x:x/z,y:y/z,z}}
  const points=cloud.flatMap((X,j)=>{
   const at=seen?measured.filter(i=>i>=seen[j][0]&&i<=seen[j][1]):measured
   return at.length&&at.every(i=>local(d.frames[i],X)[2]>0)?[{...spot({X},at[0]),at:new Set(at),from:at[0]}]:[]
  })
  if(!points.length)return
  // The scale is relative. The first measured camera takes the default After Effects position and the median
  // point it sees lands on the comp center, so new 3D layers appear inside the scene at 100%.
  // Deep scenes shrink further: the far end (95%) stays within 1.25 times the zoom distance.
  const start=d.frames[measured[0]],near=points.filter(p=>p.from===measured[0])
  const depth=(near.length?near:points).map(p=>p.z).sort((a,b)=>a-b)
  const scale=zoom*Math.min(1/depth[depth.length>>1],1.25/depth[Math.floor(.95*(depth.length-1))])
  // Long shots: walk through the video and keep some nulls in view at all times.
  let chosen=seen?[]:select(points,NULLS)
  if(seen)for(let k=0;k<=12;k++){
   const i=measured[Math.round(k*(measured.length-1)/12)],visible=points.filter(p=>p.at.has(i)).map(p=>({...spot(p,i),p}))
   const old=visible.filter(v=>chosen.includes(v.p))
   chosen=chosen.concat(select(visible.filter(v=>!chosen.includes(v.p)),Math.max(0,10-old.length),old).map(v=>v.p))
  }
  const world=X=>{const [x,y,z]=local(start,X);return [w/2+scale*x,h/2+scale*y,scale*z-zoom]}
  const turned=R=>[0,1,2].flatMap(r=>[0,1,2].map(c=>[0,1,2].reduce((s,k)=>s+R[3*r+k]*start.R[3*c+k],0)))
  const gaps=[]
  let count=0
  for(let i=first;i<end;i++){
   if(d.frames[i]){count++;continue}
   if(i>first&&!d.frames[i-1])gaps.at(-1).end=until(i+1)
   // key: one-based index of the last measured key before the gap, 0 when there is none.
   else gaps.push({start:times[i],end:until(i+1),key:count})
  }
  return {start:times[first],end:until(end),gaps,times:measured.map(i=>times[i]),
   pos:measured.map(i=>world(d.frames[i].C)),rot:measured.map(i=>orientation(turned(d.frames[i].R))),
   points:chosen.map(p=>world(p.X))}
 }
}
// ExtendScript is ES3. The payload is ASCII, so the file encoding does not matter.
const JSX=`(function(d){
    var file=new File(d.video);
    if(!file.exists) file=File.openDialog("MOV.3D - Escolha o v\\u00eddeo original");
    if(!file) return;
    app.beginUndoGroup("MOV.3D");
    try {
        var proj=app.project || app.newProject();
        var footage;
        try { footage=proj.importFile(new ImportOptions(file)); }
        catch(e){  // After Effects does not read every format. The tracking still comes in, over an empty plate to replace.
            footage=proj.importPlaceholder(file.displayName.substr(0,31),d.w,d.h,d.fps,d.duration);
            alert("MOV.3D: O After Effects n\\u00e3o l\\u00ea este formato de v\\u00eddeo. Converta o v\\u00eddeo e use Substituir filmagem no item provis\\u00f3rio.");
        }
        var comp=proj.items.addComp("MOV.3D",d.w,d.h,1,d.duration,d.fps);
        comp.layers.add(footage).locked=true;
        // One camera with its own nulls for each continuous shot. Later shots go below the first.
        var shots=d.shots || [d];
        for(var n=shots.length-1;n>=0;n--){
            var s=shots[n], label=shots.length>1?" "+(n+1):"";
            for(var i=s.points.length-1;i>=0;i--){
                var layer=comp.layers.addNull(d.duration);
                layer.threeDLayer=true;
                layer.name="Ponto"+(label?label+".":" ")+(i<9?"0":"")+(i+1);
                layer.property("ADBE Transform Group").property("ADBE Position").setValue(s.points[i]);
                if(label){ layer.inPoint=s.start; layer.outPoint=s.end; }
            }
            var cam=comp.layers.addCamera("MOV.3D Camera"+label,[d.w/2,d.h/2]);
            cam.autoOrient=AutoOrientType.NO_AUTO_ORIENT;
            if(label){ cam.inPoint=s.start; cam.outPoint=s.end; }
            var tr=cam.property("ADBE Transform Group");
            var props=[tr.property("ADBE Position"),tr.property("ADBE Orientation")];
            props[0].setValuesAtTimes(s.times,s.pos);
            props[1].setValuesAtTimes(s.times,s.rot);
            cam.property("ADBE Camera Options Group").property("ADBE Camera Zoom").setValue(d.zoom);
            for(var g=0;g<s.gaps.length;g++){
                var gap=s.gaps[g], mark=new MarkerValue("sem medida");
                mark.duration=gap.end-gap.start;
                cam.property("ADBE Marker").setValueAtTime(gap.start,mark);
                for(var k=0;k<props.length && gap.key;k++)
                    props[k].setInterpolationTypeAtKey(gap.key,KeyframeInterpolationType.LINEAR,KeyframeInterpolationType.HOLD);
            }
        }
        comp.openInViewer();
    } finally { app.endUndoGroup(); }
})(PAYLOAD);
`
function script(data){
 const payload=JSON.stringify(data).replace(/[^\x20-\x7e]/g,c=>'\\u'+c.charCodeAt(0).toString(16).padStart(4,'0'))
 return JSX.replace('PAYLOAD',()=>payload)
}
// ExtendScript decodes % sequences in paths.
const link=file=>(windows?file.replace(/\\/g,'/'):file).replace(/%/g,'%25')
function run(json,video,out){
 if(!json||!video||!/\.jsx$/i.test(out||''))throw Error('Uso: node after.cjs resultado.json video.mp4 novo.jsx')
 ;[json,video,out]=[json,video,out].map(p=>path.resolve(p))
 if(fs.existsSync(out))throw Error('O arquivo já existe. Escolha outro nome.')
 let d
 try{d=JSON.parse(fs.readFileSync(json,'utf8'))}catch{throw Error('Não foi possível ler o JSON.')}
 const data=scene(d,probe(video),link(video))
 fs.writeFileSync(out,script(data),{flag:'wx'})
 return data
}
module.exports={parse,probe,scene,script,run}
if(require.main===module)try{
 const s=run(...process.argv.slice(2))
 const shots=s.shots||[s],sum=k=>shots.reduce((n,x)=>n+x[k].length,0)
 console.log('Saved',sum('times'),sum('points'))
}catch(e){console.error(e.message);process.exitCode=1}
