const assert = require('node:assert/strict');
const html = require('node:fs').readFileSync(__dirname+'/../src/mov_to_3d/studio.html','utf8');
const slice=(a,b)=>html.slice(html.indexOf(a),html.indexOf(b,html.indexOf(a)));
const src=slice('let playEpoch=', '// ---------- opening things');
const draw=slice('function draw(now)', ' if(video){const v=cache.get');
assert.ok(draw.includes('if(!pair.every'));
const check = new Function('assert', `
let playing=false, frame=0, video=null, scene=null, n=20000, missing=-1, dirty=false,peek=null;
const total=()=>n, t=k=>k, $=()=>({setAttribute(){}}), requestAnimationFrame=()=>{};
const want=f=>[{value:true},{value:f!==missing}];
const seek=f=>frame=f;
${src}
${draw}return true}
for (const fps of [24000/1001,24,25,30000/1001,30,50,60000/1001,60,120]) {
 scene={fps};frame=0;play(true);tick(100);
 for(let i=1;i<=6000;i++){
  const ms=i*1000/60;
  tick(100+ms);assert.equal(frame,Math.floor(ms*fps/1000+1e-7));
 }
}
n=5;scene={fps:25,times:[9,9.02,9.08,9.09,9.14]};frame=0;play(true);tick(10);
for(const [time,expected] of [[19,0],[20,1],[79,1],[80,2],[90,3],[140,4],[180,0]]){
 tick(10+time);assert.equal(frame,expected)
}
frame=2;play(true);tick(500);tick(509);assert.equal(frame,2);
tick(510);assert.equal(frame,3);play(false);
for(const i of [0,4,1,3,0]){dirty=true;frame=i;missing=i;assert.equal(draw(0),undefined);missing=-1;assert.equal(draw(0),true)}
scene={fps:30,times:[3,3,2,4,6]};frame=0;play(true);tick(0);assert.equal(playTimes,null);
missing=2;tick(67);assert.equal(frame,1);tick(101);assert.equal(frame,3);
`);
check(assert);
