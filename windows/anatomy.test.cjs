// Geometry of the people tracking. No models, video or OpenCV needed.
const test=require('node:test'),assert=require('node:assert')
const G=require('./bodymath.cjs'),{visible}=require('./anatomy.cjs')
const near=(a,b,tol)=>assert.ok(Math.abs(a-b)<tol,a+' ~ '+b)

test('detector anchors: count of each network, centres inside the picture',()=>{
 assert.deepStrictEqual([G.ANCHORS.palm.length,G.ANCHORS.face.length,G.ANCHORS.person.length],[2016,896,2254])
 assert.deepStrictEqual(G.ANCHORS.person[0],[.5/28,.5/28])
 assert.ok(Object.values(G.ANCHORS).flat(2).every(v=>v>0&&v<1))
})
test('a turned crop reads the pixels its landmarks are mapped back to',()=>{
 // One red pixel to the right of the centre; the region points to the right, so it is seen above the centre.
 const W=64,H=64,rgb=new Uint8Array(W*H*3)
 for(let y=30;y<34;y++)for(let x=46;x<50;x++)rgb[3*(y*W+x)]=255
 const r={x:32,y:32,s:64,a:G.upright([32,32],[48,32])},n=64,out=G.crop(rgb,[W,H],r,n,1/255,0)
 let best=0
 for(let k=0;k<n*n;k++)if(out[3*k]>out[3*best])best=k
 const [x,y]=G.toImage(r,(best%n+.5)/n-.5,(Math.floor(best/n)+.5)/n-.5)
 near(x,48,2.1);near(y,32,2.1)
 assert.ok(Math.floor(best/n)<n/2)
})
test('smoothing removes jitter at rest and adds no lag to motion',()=>{
 const jitter=Array.from({length:60},(_,i)=>[100+(i%2?1:-1),50])
 const still=G.smooth(jitter,G.speeds(jitter),2)
 assert.ok(still.slice(5,55).every(p=>Math.abs(p[0]-100)<.2))
 const ramp=Array.from({length:60},(_,i)=>[i*20,0]),moved=G.smooth(ramp,G.speeds(ramp),2)
 moved.forEach((p,i)=>near(p[0],i*20,.01))
})
test('two hands keep their identity across a gap',()=>{
 const piece=(from,to,x,side)=>({side,frames:new Map(Array.from({length:to-from},(_,i)=>[from+i,{x,y:100,size:40}]))})
 const ids=G.identities([piece(0,50,100,'left'),piece(0,30,300,'right'),piece(40,90,305,'right'),piece(60,90,104,'left')],2)
 assert.equal(ids.length,2)
 for(const id of ids)assert.deepStrictEqual([...new Set([...id.frames.values()].map(v=>v.x<200))],[id.side==='left'])
})
test('head pose: a known turn of the canonical points is found again',()=>{
 const cam={f:1100,cx:640,cy:360},X=Object.values(G.FACE)
 for(const [yaw,pitch] of [[0,0],[.9,.2],[-1.1,-.3]]){
  const R=G.mm(G.exp([pitch,0,0]),G.exp([0,yaw,0])),t=[.05,-.03,.6]
  const p=X.map(x=>{const q=G.mv(R,x).map((v,k)=>v+t[k]);return [cam.f*q[0]/q[2]+cam.cx,cam.f*q[1]/q[2]+cam.cy]})
  const got=G.pnp(cam,X,p)
  assert.ok(G.angle(got.R,R)<.1);near(got.t[2],.6,.002)
 }
})
test('a doubtful limb without its parent is not believed',()=>{
 const seen=Array(33).fill(.99)
 seen[13]=.6
 const ok=visible(seen)
 assert.ok(!ok[13]&&!ok[15]&&ok[14]&&ok[16]&&ok[11])
})
