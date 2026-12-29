// Drives Edge or Chrome without showing it, with real mouse and keyboard events. No packages: only what Node 22 has.
const {spawn}=require("node:child_process"),fs=require("node:fs"),path=require("node:path"),os=require("node:os")

const PLACES=process.platform==="win32"
 ?["PROGRAMFILES(X86)","PROGRAMFILES"].flatMap(k=>process.env[k]?[path.join(process.env[k],"Microsoft/Edge/Application/msedge.exe"),path.join(process.env[k],"Google/Chrome/Application/chrome.exe")]:[])
 :["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome","/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge","/usr/bin/google-chrome","/usr/bin/chromium"]
const wait=ms=>new Promise(r=>setTimeout(r,ms))

async function open(url,{width=1440,height=900,scale=1,language="pt-BR"}={}){
 const exe=process.env.BROWSER_EXE||PLACES.find(p=>fs.existsSync(p))
 if(!exe)throw Error("Edge or Chrome not found")
 const profile=fs.mkdtempSync(path.join(os.tmpdir(),"mov3d-ui-"))
 const child=spawn(exe,["--headless=new","--remote-debugging-port=0",`--user-data-dir=${profile}`,"--no-first-run","--no-default-browser-check","--enable-unsafe-swiftshader","--mute-audio",`--lang=${language}`,`--window-size=${width},${height}`,"about:blank"],{stdio:"ignore",windowsHide:true})
 const note=path.join(profile,"DevToolsActivePort")
 for(let i=0;i<150&&!fs.existsSync(note);i++)await wait(100)
 await wait(150)
 const port=fs.readFileSync(note,"utf8").split("\n")[0]
 const page=(await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find(t=>t.type==="page")
 const socket=new WebSocket(page.webSocketDebuggerUrl),waiting=new Map(),errors=[]
 await new Promise((ok,no)=>{socket.onopen=ok;socket.onerror=no})
 let id=0
 const send=(method,params={})=>new Promise((ok,no)=>{waiting.set(++id,{ok,no});socket.send(JSON.stringify({id,method,params}))})
 socket.onmessage=e=>{
  const m=JSON.parse(e.data)
  if(m.id){const w=waiting.get(m.id);waiting.delete(m.id);return m.error?w.no(Error(m.error.message)):w.ok(m.result)}
  if(m.method==="Runtime.exceptionThrown")errors.push(m.params.exceptionDetails.exception?.description||m.params.exceptionDetails.text)
  if(m.method==="Runtime.consoleAPICalled"&&m.params.type==="error")errors.push(m.params.args.map(a=>a.value??a.description).join(" "))
 }
 await send("Runtime.enable");await send("Page.enable")
 await send("Emulation.setDeviceMetricsOverride",{width,height,deviceScaleFactor:scale,mobile:false})
 await send("Emulation.setLocaleOverride",{locale:language}).catch(()=>{})
 await send("Page.navigate",{url})
 const run=async code=>{const r=await send("Runtime.evaluate",{expression:code,awaitPromise:true,returnByValue:true});if(r.exceptionDetails)throw Error(r.exceptionDetails.exception?.description||r.exceptionDetails.text);return r.result.value}
 const until=async(code,what=code,ms=30000)=>{for(const end=Date.now()+ms;Date.now()<end;await wait(100))if(await run(code).catch(()=>false))return;throw Error("Waited too long for: "+what)}
 const place=async css=>{const r=await run(`(()=>{const e=document.querySelector(${JSON.stringify(css)});if(!e)return null;e.scrollIntoView({block:"nearest"});const r=e.getBoundingClientRect();const x=r.x+r.width/2,y=r.y+r.height/2,top=document.elementFromPoint(x,y);return{x,y,w:r.width,h:r.height,left:r.x,top:r.y,seen:!!top&&(e===top||e.contains(top)||top.contains(e))}})()`);if(!r||!r.w)throw Error("Not on the screen: "+css);return r}
 const mouse=(type,x,y,o={})=>send("Input.dispatchMouseEvent",{type,x,y,button:type==="mouseWheel"||o.free?"none":"left",buttons:type==="mouseReleased"||o.free?0:1,clickCount:type==="mouseMoved"?0:1,...o,free:undefined})
 const click=async css=>{const p=await place(css);if(!p.seen)throw Error("Covered by something else: "+css);await mouse("mouseMoved",p.x,p.y,{free:true});await mouse("mousePressed",p.x,p.y);await mouse("mouseReleased",p.x,p.y);await wait(60)}
 const drag=async(x,y,X,Y,steps=8)=>{await mouse("mouseMoved",x,y,{free:true});await mouse("mousePressed",x,y);for(let i=1;i<=steps;i++){await mouse("mouseMoved",x+(X-x)*i/steps,y+(Y-y)*i/steps);await wait(25)}await mouse("mouseReleased",X,Y);await wait(80)}
 const key=async(name,code=name,vk=0)=>{for(const type of["keyDown","keyUp"])await send("Input.dispatchKeyEvent",{type,key:name,code,windowsVirtualKeyCode:vk});await wait(60)}
 const shot=async file=>{const r=await send("Page.captureScreenshot",{format:"png"});fs.writeFileSync(file,Buffer.from(r.data,"base64"))}
 const size=(width,height)=>send("Emulation.setDeviceMetricsOverride",{width,height,deviceScaleFactor:scale,mobile:false})
 const close=async()=>{await send("Browser.close").catch(()=>{});socket.close();child.kill();await wait(400);try{fs.rmSync(profile,{recursive:true,force:true,maxRetries:5})}catch{}}
 return{run,until,click,drag,key,mouse,place,shot,size,wait,errors,close,send}
}
module.exports={open}
