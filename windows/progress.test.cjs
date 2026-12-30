const {test}=require('node:test')
const assert=require('node:assert/strict')
const fs=require('node:fs'),os=require('node:os'),path=require('node:path'),{spawnSync}=require('node:child_process')
const progress=require('./progress.cjs')
const track=(x,y)=>({s:0,p:[[x,y]]})
function record(){
 const lines=[],clock={t:0}
 const report=progress(s=>{assert.match(s,/^PROGRESS .*\n$/);lines.push(JSON.parse(s.slice(9)))},()=>clock.t)
 return {lines,clock,report}
}
test('nothing is written when the app did not ask for progress',()=>{
 const report=progress(null)
 report('read');report.size([480,270]);report('follow',0,[track(1,2)]);report('lens')
})
test('frames are limited by time, and the last one is always sent before the next stage',()=>{
 const {lines,clock,report}=record(),live=[track(10.04,20.06)]
 report('read');report.size([480,270])
 for(let i=0;i<10;i++){clock.t=i*30;report('follow',i,live)}
 report('lens');report('lens');report('build')
 assert.deepEqual(lines.filter(l=>l.stage==='follow').map(l=>l.frame),[0,4,8,9])
 assert.deepEqual(lines.map(l=>l.stage),['read','read','follow','follow','follow','follow','lens','build'])
 assert.deepEqual(lines[2].points,[10,20.1])
 assert.deepEqual([lines[1].width,lines[1].height],[480,270])
})
test('at most 300 points are sent, and they stay the same ones',()=>{
 const {lines,clock,report}=record(),live=Array.from({length:500},(_,i)=>track(i,1))
 report('follow',0,live)
 clock.t=200;report('follow',1,live.slice(20).concat(track(900,1)))
 const [a,b]=lines.map(l=>new Set(l.points.filter((_,i)=>!(i&1))))
 assert.equal(a.size,300);assert.equal(lines[0].n,500)
 assert.ok([...b].filter(x=>a.has(x)).length>=280)
})
// An uncompressed AVI, written by hand: the app's FFmpeg reads it and no other tool is needed.
function avi(W,H,fps,frames){
 const u=(...v)=>{const b=Buffer.alloc(4*v.length);v.forEach((x,i)=>b.writeUInt32LE(x,4*i));return b}
 const chunk=(id,data)=>Buffer.concat([Buffer.from(id),u(data.length),data]),list=(id,...parts)=>chunk('LIST',Buffer.concat([Buffer.from(id),...parts]))
 const N=frames.length,size=W*H*3
 const head=list('hdrl',chunk('avih',u(Math.round(1e6/fps),0,0,0,N,0,1,size,W,H,0,0,0,0)),
  list('strl',chunk('strh',Buffer.concat([Buffer.from('vidsDIB '),u(0,0,0,1,fps,0,N,size,0,0,0,0)])),chunk('strf',Buffer.concat([u(40,W,H,24<<16|1,0,size,0,0,0,0)]))))
 return chunk('RIFF',Buffer.concat([Buffer.from('AVI '),head,list('movi',...frames.map(f=>chunk('00db',f)))]))
}
// Only where the app's binaries are next to this file.
const installed=['cv.js','ffmpeg.exe'].every(f=>fs.existsSync(path.join(__dirname,f)))
test('video.cjs reports the stages and writes the same result with or without progress',{skip:!installed,timeout:300000},()=>{
 const dir=fs.mkdtempSync(path.join(os.tmpdir(),'mov3d-'))
 try{
  const video=path.join(dir,'t.avi')
  // A textured flat card seen by a moving window: enough for the app to follow and solve.
  const W=320,H=180,N=30,frames=[]
  let seed=7
  const noise=Array.from({length:200*120},()=>(seed=(1664525*seed+1013904223)>>>0)>>>24)
  for(let i=0;i<N;i++){const b=Buffer.alloc(W*H*3);for(let y=0;y<H;y++)for(let x=0;x<W;x++)b.fill(noise[(y>>2)*200+((x+3*i)>>2)],3*(y*W+x),3*(y*W+x)+3);frames.push(b)}
  fs.writeFileSync(video,avi(W,H,30,frames))
  const run=(name,env)=>spawnSync(process.execPath,[path.join(__dirname,'video.cjs'),video],{env:{...process.env,...env,MOV3D_OUTPUT:path.join(dir,name)},encoding:'utf8'})
  const quiet=run('a.json',{MOV3D_PROGRESS:''}),loud=run('b.json',{MOV3D_PROGRESS:'1'})
  assert.equal(quiet.status,loud.status,loud.stderr)
  assert.match(loud.stdout,/PROGRESS \{"stage":"read","width":480,"height":270/,loud.stderr)
  assert.ok(!quiet.stdout.includes('PROGRESS')&&!quiet.stdout.includes('finished'))
  assert.equal(loud.stdout.trim().split(/\r?\n/).at(-1),JSON.stringify({finished:loud.status}))
  assert.match(loud.stdout,/PROGRESS \{"stage":"follow","frame":29,/)
  if(loud.status)assert.match(loud.stderr,/Error: (texture|still|lost)/,loud.stderr)
  else assert.equal(fs.readFileSync(path.join(dir,'a.json'),'utf8'),fs.readFileSync(path.join(dir,'b.json'),'utf8'))
 }finally{fs.rmSync(dir,{recursive:true,force:true})}
})
