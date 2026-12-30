// Progress lines for the app: "PROGRESS {json}". Point coordinates are in analysis grid pixels.
const SHOWN=300,EVERY=100
// A fixed pseudo random order of the tracks, so the same ones are drawn from frame to frame.
const rank=n=>Math.imul(n+1,2654435761)>>>0
module.exports=(write,now=Date.now)=>{
 const ids=new WeakMap()
 let size,born=0,last=-Infinity,stage,held
 const send=data=>write('PROGRESS '+JSON.stringify(data)+'\n')
 function follow({frame,live}){
  live.forEach(t=>{if(!ids.has(t))ids.set(t,rank(born++))})
  const points=live.slice().sort((a,b)=>ids.get(a)-ids.get(b)).slice(0,SHOWN).flatMap(t=>t.p.at(-1).map(v=>Math.round(v*10)/10))
  send({stage:'follow',frame,n:live.length,points,...report.first!==undefined&&{first:report.first}})
 }
 function report(name,frame,live){
  if(!write)return
  if(name==='follow'){
   stage=name
   const t=now()
   // The arrays of a held frame still grow: it is only kept until the next frame replaces it.
   held={frame,live}
   if(t-last>=EVERY){last=t;follow(held);held=null}
   return
  }
  if(name===stage)return
  // The last frame is always shown before the next stage.
  if(held){follow(held);held=null}
  stage=name
  send(name==='read'?{stage:name}:{stage:name,size})
 }
 report.size=s=>{size=s;if(write)send({stage:'read',width:s[0],height:s[1]})}
 return report
}
