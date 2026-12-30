// The focal length is not known. Quick solutions with fewer points start from a few values, in parallel
// threads, and each refines its own. The best measured one is then solved again with all the points, and
// replaces the usual 0.9 x the longer side only when it explains the shot clearly better.
const path=require('node:path'),{Worker,isMainThread,parentPort,workerData}=require('node:worker_threads')
const {long}=require('./long.js')
// A second look at a shot that came out partial: how far the alternatives to the focal length go, and how many
// more frames one of them must measure to replace it.
const AROUND=[8/9,10/9],WORTH=.05
const STARTS=[.9,.55,1.5,2.2]
function apart(job,started){
 return new Promise(done=>{
  const worker=new Worker(__filename,{workerData:{lens:job}}),end=d=>{done(d);worker.terminate()}
  started?.push(worker)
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
// The parts of a broken shot are joined, each focal length in a thread of its own. A wrong one bends the parts,
// which then do not fit each other. sure: the focal length was measured, only it is tried. stop() gives up.
function again(N,tracks,cx,cy,f,sure,parallel=apart){
 const plain=tracks.map(t=>({s:t.s,p:t.p})),values=sure?[f]:[f,...AROUND.map(k=>k*f)],started=[]
 return {f,done:Promise.all(values.map(v=>parallel({N,tracks:plain,f:v,cx,cy,joining:true},started))),stop(){started.forEach(w=>w.terminate())}}
}
// The result for the usual focal length, unless another one measures clearly more.
function choose(results,N){
 const count=d=>d?d.frames.filter(Boolean).length:0
 let best=results[0]
 for(const d of results.slice(1))if(count(d)>count(best)+WORTH*N)best=d
 return best
}
if(!isMainThread&&workerData?.lens)require(path.join(__dirname,'cv.js')).then(cv=>{
 const {N,tracks,f,cx,cy,joining}=workerData.lens,solve=require('./solve.js')
 if(joining)return parentPort.postMessage(long(cv,solve,N,tracks,f,cx,cy,false,undefined,true))
 const d=long(cv,solve,N,tracks,f,cx,cy,true,150)
 parentPort.postMessage(d&&{f:d.f,measured:d.measured,score:d.score})
})
module.exports=lens
module.exports.again=again
module.exports.choose=choose
