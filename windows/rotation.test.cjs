const {test}=require('node:test')
const assert=require('node:assert/strict')
const rotation=require('./rotation.js'),{focal}=require('./long.js')
const cx=240,cy=135
let seed=9
const rnd=(a,b)=>a+(b-a)*((seed=(1664525*seed+1013904223)>>>0)/4294967296)
const yaw=a=>[Math.cos(a),0,-Math.sin(a),0,1,0,Math.sin(a),0,Math.cos(a)]
// Pans right and tilts a little, without moving.
const turning=i=>{const a=.012*i,b=.08*Math.sin(i/20),c=yaw(a),x=[1,0,0,0,Math.cos(b),-Math.sin(b),0,Math.sin(b),Math.cos(b)]
 return {C:[0,0,0],R:[0,1,2].flatMap(r=>[0,1,2].map(k=>x[3*r]*c[k]+x[3*r+1]*c[3+k]+x[3*r+2]*c[6+k]))}}
function shot(N,f,pose){
 const tracks=[]
 for(let n=0;n<1800;n++){
  const a=rnd(-1.2,2.6),d=rnd(3,12),X=[d*Math.sin(a),rnd(-.6,.6)*d,d*Math.cos(a)]
  let t=null
  for(let i=0;i<N;i++){
   const {C,R}=pose(i),q=[0,1,2].map(r=>[0,1,2].reduce((s,k)=>s+R[3*r+k]*(X[k]-C[k]),0)),u=cx+f*q[0]/q[2],v=cy+f*q[1]/q[2]
   if(q[2]>.3&&u>6&&u<474&&v>6&&v<264){if(!t)tracks.push(t={s:i,p:[]});t.p.push([u+rnd(-.15,.15),v+rnd(-.15,.15)])}else t=null
  }
 }
 return tracks
}
const angle=(A,B)=>Math.acos(Math.max(-1,Math.min(1,(A.reduce((s,v,k)=>s+v*B[k],0)-1)/2)))*180/Math.PI
test('a camera that only turns gives its rotation and a cloud of directions',{timeout:60000},()=>{
 const N=90,d=rotation(N,shot(N,432,turning),432,cx,cy)
 assert.equal(d.cover,1)
 assert.ok(d.error>.05&&d.error<.3,d.error)
 assert.ok(d.fixed>.95)
 d.frames.forEach((p,i)=>{assert.deepEqual(p.C,[0,0,0]);assert.ok(angle(p.R,turning(i).R)<.1,'frame '+i)})
 assert.equal(d.seen.length,d.cloud.length)
 d.cloud.forEach(X=>assert.ok(Math.abs(Math.hypot(...X)-3)<1e-9))
})
test('a camera that moves is not taken for a turning one',{timeout:60000},()=>{
 const move=i=>({C:[.06*i,0,0],R:turning(i/4).R})
 const d=rotation(90,shot(90,432,move),432,cx,cy)
 assert.ok(d.fixed<.3&&d.cover<.9,d.fixed+' '+d.cover)
})
test('the focal length of a turning camera is measured',{timeout:60000},()=>{
 const N=90,tracks=shot(N,288,turning)
 const lens=focal(cx,cy,r=>({cost:rotation(N,tracks,r*480,cx,cy).cost,cover:1}))
 assert.equal(lens.measured,true)
 assert.ok(Math.abs(lens.f/288-1)<.05,lens.f)
})
test('focal search: measured only when other lengths clearly explain less',()=>{
 const run=cost=>focal(cx,cy,r=>({cost:cost(r),cover:1}))
 const valley=(best,depth)=>r=>1+depth*Math.log(r/best)**2
 const found=run(valley(1.7,2))
 assert.equal(found.measured,true);assert.ok(Math.abs(found.f/480/1.7-1)<.05)
 assert.ok(Math.abs(run(valley(.5,2)).f/240-1)<.05)
 // Flat, or too close to the usual value to tell apart: the usual 0.9 is assumed.
 for(const cost of [()=>1,valley(1.7,.05),valley(.93,2)])assert.deepEqual([run(cost).f,run(cost).measured],[432,false])
 assert.deepEqual(focal(cx,cy,()=>null).f,432)
})
