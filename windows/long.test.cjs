const {test}=require('node:test')
const assert=require('node:assert/strict')
const solve=require('./solve.js'),{long}=require('./long.js')
// The random pose search needs OpenCV. Here it always fails, so poses grow from the neighbor keyframe.
class Mat{constructor(){this.rows=0}delete(){}}
const cv={Mat,matFromArray:()=>new Mat(),solvePnPRansac:()=>false}
const f=432,cx=240,cy=135
let seed=5
const rnd=(a,b)=>a+(b-a)*((seed=(1664525*seed+1013904223)>>>0)/4294967296)
const camera=i=>{const a=.25*Math.sin(i/25);return {C:[i*.1,.1*Math.sin(i/9),.02*i],R:[Math.cos(a),0,-Math.sin(a),0,1,0,Math.sin(a),0,Math.cos(a)]}}
const look=({C,R},X)=>{const q=[0,1,2].map(r=>[0,1,2].reduce((s,k)=>s+R[3*r+k]*(X[k]-C[k]),0));return q[2]>.3?[cx+f*q[0]/q[2],cy+f*q[1]/q[2]]:null}
// A sideways move past far more scenery than one frame shows, plus walkers that break the static scene.
function shot(N,pose=camera){
 const tracks=[]
 const add=place=>{let t;for(let i=0;i<N;i++){const p=look(pose(i),place(i));if(p&&p[0]>6&&p[1]>6&&p[0]<474&&p[1]<264){if(!t)tracks.push(t={s:i,p:[]});t.p.push([p[0]+rnd(-.15,.15),p[1]+rnd(-.15,.15)])}else t=null}}
 for(let k=0;k<1100;k++){const X=[rnd(-6,24),rnd(-2.5,2.5),rnd(3.5,11)];add(()=>X)}
 for(let k=0;k<40;k++){const X=[rnd(0,8),rnd(-1,1),rnd(3,4)];add(i=>[X[0]+.05*i*Math.sin(k%4+i/20),X[1],X[2]])}
 return tracks
}
function error(frames,pose,from,to){
 const D=(a,b)=>Math.hypot(...a.map((v,k)=>v-b[k])),pairs=[]
 for(let i=from;i<to;i+=5)for(let j=from;j<i;j+=5)pairs.push([D(frames[i].C,frames[j].C),D(pose(i).C,pose(j).C)])
 const k=pairs.reduce((s,[a,b])=>s+a*b,0)/pairs.reduce((s,[a])=>s+a*a,0)
 return Math.max(...pairs.map(([a,b])=>Math.abs(k*a-b)))/Math.max(...pairs.map(p=>p[1]))
}
test('a long move keeps one consistent scale with no point visible throughout',{timeout:60000},()=>{
 const N=150,tracks=shot(N)
 assert.equal(tracks.some(t=>t.p.length===N),false)
 const d=long(cv,solve,N,tracks,f,cx,cy)
 assert.equal(d.frames.filter(Boolean).length,N)
 assert.ok(error(d.frames,camera,0,N)<.01)
 // Noise of 0.15 px on each axis: the mean distance of the agreeing points is near 0.12 grid pixels.
 assert.ok(d.error>.05&&d.error<.3,d.error)
 assert.equal(d.seen.length,d.cloud.length)
 d.cloud.forEach((X,j)=>{const i=d.seen[j][0];const {C,R}=d.frames[i];assert.ok([0,1,2].reduce((s,k)=>s+R[6+k]*(X[k]-C[k]),0)>0)})
})
test('a cut keeps the longest part and leaves the rest unmeasured',{timeout:60000},()=>{
 const a=shot(50),b=shot(100)
 const d=long(cv,solve,150,[...a,...b.map(t=>({s:t.s+50,p:t.p}))],f,cx,cy)
 assert.ok(d.frames.slice(0,50).every(p=>p===null))
 assert.equal(d.frames.slice(50).filter(Boolean).length,100)
 assert.ok(error(d.frames.slice(50),camera,0,100)<.01)
})
test('a camera that only turns gives no result',{timeout:60000},()=>{
 assert.equal(long(cv,solve,60,shot(60,i=>({...camera(4*i),C:[0,0,0]})),f,cx,cy),null)
})
test('parts of a broken shot are placed by the similarity between them, and a cut is never joined',{timeout:120000},()=>{
 const {similar,carry,turn}=require('./long.js'),Q=turn([.3,-.5,.2]),move=X=>[0,1,2].map(r=>2.5*(Q[3*r]*X[0]+Q[3*r+1]*X[1]+Q[3*r+2]*X[2])+[1,-2,3][r])
 const B=Array.from({length:30},()=>[rnd(-3,3),rnd(-2,2),rnd(4,9)]),S=similar(B,B.map(move))
 assert.ok(Math.abs(S.scale-2.5)<1e-9)
 for(const X of B)assert.ok(Math.hypot(...S.point(X).map((v,k)=>v-move(X)[k]))<1e-8)
 // A camera of B, carried over, sees a carried point where it saw it before.
 const cam={R:turn([.1,.2,-.1]),t:[.5,-.3,.8]},see=({R,t},X)=>{const q=[0,1,2].map(r=>R[3*r]*X[0]+R[3*r+1]*X[1]+R[3*r+2]*X[2]+t[r]);return [q[0]/q[2],q[1]/q[2]]}
 for(const X of B)assert.ok(Math.hypot(...see(carry(cam,S),move(X)).map((v,k)=>v-see(cam,X)[k]))<1e-9)
 const a=shot(50),b=shot(100)
 const d=long(cv,solve,150,[...a,...b.map(t=>({s:t.s+50,p:t.p}))],f,cx,cy,false,undefined,true)
 assert.ok(d.frames.slice(0,50).every(p=>p===null))
 assert.equal(d.frames.slice(50).filter(Boolean).length,100)
})
test('a second result only adds frames: the first ones stay, and one that disagrees is refused',()=>{
 const {extend,turn,mul}=require('./long.js'),Q=turn([.2,.4,-.1]),inv=[Q[0],Q[3],Q[6],Q[1],Q[4],Q[7],Q[2],Q[5],Q[8]]
 const pose=i=>({C:camera(i).C,R:camera(i).R,inliers:20}),move=C=>[0,1,2].map(r=>.4*(Q[3*r]*C[0]+Q[3*r+1]*C[1]+Q[3*r+2]*C[2])+[2,0,-1][r])
 // The second one has the same cameras in a world of its own: turned, smaller and shifted.
 const other=i=>({C:move(camera(i).C),R:mul(camera(i).R,inv),inliers:30}),frames=(n,f,has)=>Array.from({length:n},(_,i)=>has(i)?f(i):null)
 const first={f,frames:frames(40,pose,i=>i<30),cloud:[],seen:[]},second={frames:frames(40,other,i=>i>5),cloud:[move([1,1,5])],seen:[[32,39]]}
 const d=extend([],first,{...second,f})
 assert.equal(d.added,10);assert.equal(d.frames[3],first.frames[3]);assert.equal(d.frames[29],first.frames[29])
 for(let i=30;i<40;i++)assert.ok(Math.hypot(...d.frames[i].C.map((v,k)=>v-camera(i).C[k]))<1e-6)
 assert.ok(Math.hypot(...d.cloud[0].map((v,k)=>v-[1,1,5][k]))<1e-6)
 const wrong={...second,f,frames:second.frames.map((p,i)=>p&&{...p,R:mul(turn([0,i*.01,0]),p.R)})}
 assert.equal(extend([],first,wrong),null)
})
test('a second result with another focal length takes the place of a guess only when it measures much more',()=>{
 const {extend}=require('./long.js'),res=(f,n,measured)=>({f,measured,frames:Array.from({length:100},(_,i)=>i<n?{}:null)})
 assert.equal(extend([],res(432,40),res(384,70)).f,384)
 for(const [a,b] of [[res(432,40),res(384,55)],[res(432,40,true),res(384,90)],[res(432,40),null]])assert.equal(extend([],a,b),null)
})
