// The whole path of a person in the window: drop a video, choose the range, track, look, export, come back.
// node tests/studio_flow.cjs URL VIDEO FOLDER [first last] [--no-gaussians] [--no-exports]. Screens and report.json go to FOLDER.
const {open}=require("../scripts/browser.cjs"),fs=require("node:fs"),path=require("node:path")
const [url,video,folder,...rest]=process.argv.slice(2),flags=rest.filter(a=>a.startsWith("--")),[first,last]=rest.filter(a=>!a.startsWith("--")).map(Number)
const HOUR=3600e3,report={video:path.basename(video),steps:[],errors:[]}
fs.mkdirSync(folder,{recursive:true})
;(async()=>{
 const b=await open(url),text=css=>b.run(`document.querySelector(${JSON.stringify(css)}).textContent`),mode=()=>b.run("document.body.dataset.mode")
 let n=0
 const step=async(name,call)=>{const at=Date.now();try{const more=await call();report.steps.push({name,ok:true,seconds:(Date.now()-at)/1000,...(more||{})})}catch(e){report.steps.push({name,ok:false,seconds:(Date.now()-at)/1000,error:e.message});throw e}finally{await b.shot(path.join(folder,`${String(++n).padStart(2,"0")}-${name}.png`))}}
 const check=(ok,what)=>{if(!ok)throw Error(what)}
 // What shows must be whole: no cut button, nothing outside the window.
 const tidy=()=>b.run(`(()=>{const bad=[];for(const e of document.querySelectorAll("button,select,h1,h2,#titles span")){const r=e.getBoundingClientRect();if(!r.width||!r.height||e.closest("aside")&&(r.bottom>innerHeight||r.top<0))continue;if(e.scrollWidth>e.clientWidth+1&&!e.matches("select,.job,span,h1,h2"))bad.push("cut: "+(e.id||e.textContent));if(r.right>innerWidth+1||r.left<-1||!e.closest("#jobs,#recentBox,aside")&&r.bottom>innerHeight+1)bad.push("outside: "+(e.id||e.textContent))}return bad})()`)
 // How much of the picture is not background, measured on what the person sees.
 const paint=async()=>{const r=await b.place("#stage"),shot=await b.send("Page.captureScreenshot",{format:"png",clip:{x:r.left,y:r.top,width:r.w,height:r.h,scale:1}});return b.run(`createImageBitmap(new Blob([Uint8Array.from(atob("${shot.data}"),c=>c.charCodeAt(0))],{type:"image/png"})).then(i=>{const c=document.createElement("canvas");c.width=i.width;c.height=i.height;const x=c.getContext("2d");x.drawImage(i,0,0);const d=x.getImageData(0,0,c.width,c.height).data;let n=0;for(let k=0;k<d.length;k+=4)if(d[k]+d[k+1]+d[k+2]>90)n++;return n*4/d.length})`)}
 try{
  await step("start",async()=>{await b.until("!!document.querySelector('#pickBig').textContent","the page");check(await mode()==="empty"||await b.run("!!video"),"the first screen")})
  await step("drop",async()=>{const data={items:[],files:[path.resolve(video)],dragOperationsMask:1};for(const type of["dragEnter","dragOver","drop"])await b.send("Input.dispatchDragEvent",{type,x:600,y:420,data});await b.until("document.body.dataset.mode==='video'","the dropped video",60000);await b.until("document.querySelector('#film').classList.contains('on')","the ruler pictures",60000);await b.wait(700);const bad=await tidy();check(!bad.length,bad.join("; "))})
  await step("range",async()=>{
   const s=await b.place("#strip"),total=await b.run("video.total"),at=v=>s.left+s.w*v/total,y=s.top+s.h/2,read=()=>b.run('[+document.querySelector("#from").value,+document.querySelector("#to").value]')
   await b.drag(at(0)+3,y,at(total*.3)+3,y);let r=await read();check(Math.abs(r[0]-total*.3)<=Math.max(2,total*.02),"the left end did not follow the mouse: "+r)
   await b.drag(at(total)-3,y,at(total*.8)-3,y);r=await read();check(Math.abs(r[1]+1-total*.8)<=Math.max(2,total*.02),"the right end did not follow the mouse: "+r)
   await b.drag(at(total*.5),y,at(total*.4),y);const moved=await read();check(moved[0]<r[0]&&moved[1]-moved[0]===r[1]-r[0],"the range did not move whole: "+moved)
   await b.click("#undo");check(String(await read())===String(r),"undo");await b.click("#redo");check(String(await read())===String(moved),"redo")
   await b.click("#whole");r=await read();check(r[0]===0&&r[1]===total-1,"whole video")
   if(last)await b.run(`range(${first},${last})`)
  })
  if(flags.includes("--no-gaussians"))await b.run('(()=>{const e=document.querySelector("#splats4d");if(e.checked){e.checked=false;e.dispatchEvent(new Event("change",{bubbles:true}))}})()')
  await step("track",async()=>{
   await b.click("#track");const seen=new Set();let shown=false
   await b.until("!document.querySelector('#running').hidden","the progress",30000)
   for(const end=Date.now()+HOUR;;await b.wait(250)){check(Date.now()<end,"tracking took over an hour");const s=await b.run("[document.querySelector('#running').hidden,document.querySelector('#step').textContent,document.querySelector('#error').textContent,!!scene]");if(s[1])seen.add(s[1]);check(!s[2],s[2]);if(!shown&&seen.size>1){shown=true;await b.shot(path.join(folder,"tracking.png"))}if(s[3]&&s[0])break}
   return{shown:[...seen]}
  })
  await step("scene",async()=>{await b.until("scene&&!document.querySelector('#found').hidden");if(!flags.includes("--no-gaussians"))await b.until("!!splat","the gaussians",120000);await b.run("seek(total()>>1)");await b.wait(1500);check(await paint()>.02,"the view is empty");const bad=await tidy();check(!bad.length,bad.join("; "));return{found:await b.run("scene.parts.map(p=>p.name)"),lens:await text("#layers .layer")}})
  for(const kind of["front","side","top","oblique"])await step(kind,async()=>{if(kind==="front")await b.click("[data-view=orbit]");await b.click(`[data-angle=${kind}]`);await b.wait(500);check(await paint()>.0005,"the view is empty")})
  await step("target",async()=>{if(await b.run("document.querySelector('#focus').disabled"))return{skipped:true};await b.click("#focus");await b.wait(500);check(await paint()>.0005,"the target is not in view");await b.click("#focus")})
  await step("filmed",async()=>{await b.click("#filmed");await b.wait(500);check(await paint()>.0005,"the video camera shows nothing");await b.click("#filmed")})
  await step("turn",async()=>{const before=await text("#turn"),s=await b.place("#stage");await b.drag(s.x,s.y,s.x+160,s.y+40);await b.wait(200);check(await text("#turn")!==before,"dragging did not turn the scene")})
  await step("camera",async()=>{await b.click("[data-view=camera]");await b.run("seek(total()>>1)");await b.wait(900);check(await paint()>.02,"no picture")})
  await step("play",async()=>{await b.click("#play");await b.wait(1500);await b.click("#play");const a=await b.run("frame");await b.click("#next");check(await b.run("frame")===Math.min(a+1,await b.run("total()-1")),"next frame");await b.click("#prev");check(await b.run("frame")===Math.min(a,await b.run("total()-2")),"previous frame")})
  await step("select",async()=>{await b.click("[data-view=split]");await b.click("#layers .pickone");await b.wait(500);check(await b.run("selected.size===1&&!document.querySelector('#fix').hidden"),"selection");await b.click("#layers .pickone")})
  if(!flags.includes("--no-exports"))for(const kind of["after","fusion","blender"])await step(kind,async()=>{
   const css=`#exports button[data-kind=${kind}]`;await b.until("!busyNow()","the screen to see the last file is ready",15000)  // the page asks once a second
   if(await b.run(`(()=>{const e=document.querySelector(${JSON.stringify(css)});return !e||e.disabled})()`)){if(kind==="blender")return{skipped:"Blender is not installed"};throw Error("the button is off")}
   await b.click(css);await b.until(`fetch("/api/state").then(r=>r.json()).then(s=>{const r=s.jobs.find(r=>r.job_id===job);return["failed","cancelled"].includes(r.state)||r.state==="done"&&!!r.files[${JSON.stringify(kind)}]})`,"the "+kind+" file",HOUR/4);const end=await b.run(`fetch("/api/state").then(r=>r.json()).then(s=>{const r=s.jobs.find(r=>r.job_id===job);return r.state==="done"?"":r.state+": "+(r.error||r.message||"")})`);check(!end,end);await b.wait(700);const e=await text("#error");check(!e,e)})
  await step("return",async()=>{await b.wait(1500);await b.send("Page.navigate",{url});await b.wait(500);await b.until("typeof scene!=='undefined'&&!!scene","the window as it was",60000);await b.wait(1500);check(await mode()==="split","the same view")})
  await step("small",async()=>{await b.size(1100,680);await b.wait(700);const bad=await tidy();check(!bad.length,bad.join("; "));check((await b.place("#stage")).h>200,"the picture is too small")})
 }catch(e){report.errors.push(e.message)}
 report.errors.push(...b.errors);report.ok=!report.errors.length
 fs.writeFileSync(path.join(folder,"report.json"),JSON.stringify(report,null,1));console.log(JSON.stringify(report,null,1));await b.close();process.exit(report.ok?0:1)
})().catch(e=>{console.error(e);process.exit(1)})
