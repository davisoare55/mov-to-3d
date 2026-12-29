// The focal length is not known. Quick solutions with fewer points start from a few values, in parallel
// threads, and each refines its own. The best measured one is then solved again with all the points, and
// replaces the usual 0.9 x the longer side only when it explains the shot clearly better.
const path=require('node:path'),{Worker,isMainThread,parentPort,workerData}=require('node:worker_threads')
const {long}=require('./long.js')
const STARTS=[.9,.55,1.5,2.2]
function apart(job){
 return new Promise(done=>{
  const worker=new Worker(__filename,{workerData:{lens:job}}),end=d=>{done(d);worker.terminate()}
  worker.once('message',end);worker.once('error',()=>end(null));worker.once('exit',()=>done(null))
 })
}
async function lens(cv,solve,N,tracks,cx,cy,parallel=apart,chosen=()=>{}){
 const L=2*Math.max(cx,cy),plain=tracks.map(t=>({s:t.s,p:t.p}))
 const searching=STARTS.map(r=>parallel({N,tracks:plain,f:r*L,cx,cy}))
 // Meanwhile this thread solves the usual value with all the points. It is the answer when nothing is measured.
 const usual=long(cv,solve,N,tracks,.9*L,cx,cy)
 const tries=await Promise.all(searching)
 chosen()
 let best=null
 for(const d of tries){
  if(d?.measured&&(!best||d.score.cover>=.9*best.score.cover&&d.score.cost<best.score.cost))best=d
 }
 // Not worth it when even the quick usual solution explains the shot better.
 if(best&&(!tries[0]||tries[0].measured||best.score.cost<tries[0].score.cost)){
  const full=long(cv,solve,N,tracks,best.f,cx,cy,true)
  if(full?.measured&&(!usual||full.score.cover>=.9*usual.score.cover&&full.score.cost*1.1<usual.score.cost))return full
 }
 return usual
}
if(!isMainThread&&workerData?.lens)require(path.join(__dirname,'cv.js')).then(cv=>{
 const {N,tracks,f,cx,cy}=workerData.lens
 const d=long(cv,require('./solve.js'),N,tracks,f,cx,cy,true,150)
 parentPort.postMessage(d&&{f:d.f,measured:d.measured,score:d.score})
})
module.exports=lens
