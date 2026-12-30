const test=require('node:test'),assert=require('node:assert/strict')
const {adjust,refit,downhill,turn}=require('./long.js')

const f=432,cx=240,cy=135
const view=({R,t},X)=>[0,1,2].map(r=>R[3*r]*X[0]+R[3*r+1]*X[1]+R[3*r+2]*X[2]+t[r])

function scene(){
 let seed=3
 const rnd=(a,b)=>a+(b-a)*((seed=(1664525*seed+1013904223)>>>0)/4294967296)
 const cams=Array.from({length:14},(_,i)=>{
  const R=turn([.03*Math.sin(i/3),-.4+.057*i,.02*Math.cos(i/4)]),C=[-2+.29*i,.15*Math.sin(i/2),.07*i]
  return {R,t:[0,1,2].map(r=>-(R[3*r]*C[0]+R[3*r+1]*C[1]+R[3*r+2]*C[2]))}
 })
 const points=[]
 while(points.length<220){
  const X=[rnd(-6,6),rnd(-3,3),rnd(4,12)],o=[]
  cams.forEach((c,i)=>{const q=view(c,X),u=cx+f*q[0]/q[2],v=cy+f*q[1]/q[2];if(q[2]>.5&&u>0&&u<480&&v>0&&v<270)o.push([i,u+rnd(-.2,.2),v+rnd(-.2,.2)])})
  if(o.length>=3)points.push({X,o})
 }
 return {cams,points,free:cams.map((_,i)=>i).slice(1)}
}

test('the focal length is found again from 5% and 10% away',()=>{
 for(const start of [.9,.95,1.05,1.1]){
  let {cams,points,free}=scene(),K={f:f*start,cx,cy}
  adjust(cams,free,points,K,40,1e-6)
  for(let i=0;i<10;i++){
   const at=k=>refit(cams,free,points,cams[7],K,k)
   const move=downhill(at(1/1.05).cost,at(1).cost,at(1.05).cost)
   if(Math.abs(move)<.05)break
   ;({cams,points,f:K.f}=at(1.05**move))
  }
  assert.ok(Math.abs(K.f/f-1)<.005,`from ${start}: ${K.f/f}`)
 }
})

test('the step points to the minimum of a parabola and is limited',()=>{
 assert.ok(Math.abs(downhill(4,1,0)-1)<1e-9)
 assert.equal(downhill(9,4,1),2)
 assert.equal(downhill(1,4,9),-2)
})
test('the second look keeps the usual focal length unless another one measures clearly more',async()=>{
 const {again,choose}=require('./lens.js'),frames=n=>Array.from({length:100},(_,i)=>i<n?{}:null)
 const run=(counts,sure)=>{const asked=[];return again(100,[],240,135,432,sure,async j=>{asked.push(j.f);assert.ok(j.joining);return {f:j.f,frames:frames(counts[asked.length-1])}}).done.then(r=>[choose(r,100).f,asked.length])}
 assert.deepEqual(await run([60,63,50]),[432,3])
 assert.deepEqual(await run([60,80,50]),[384,3])
 assert.deepEqual(await run([60],true),[432,1])
})
