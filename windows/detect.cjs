// node detect.cjs <video> <frame> [x y]   One JSON line: the objects found in that frame, or the one at the click.
const path=require('node:path'),open=require('./frames.cjs'),ai=require('./ai.cjs'),M=require('./mask.cjs'),L=require('./lang.cjs')
// Portuguese name and suggested shape; the English name is the label itself, but for those in ENGLISH. Labels in SKIP stay out of the automatic list.
const NAMES={bottle:['Garrafa','cylinder'],cup:['Copo','cylinder'],vase:['Vaso','cylinder'],'wine glass':['Taça','cylinder'],'sports ball':['Bola','ball'],orange:['Laranja','ball'],apple:['Maçã','ball'],
 book:['Livro','box'],'cell phone':['Celular','box'],remote:['Controle','box'],suitcase:['Mala','box'],laptop:['Notebook','box'],keyboard:['Teclado','box'],microwave:['Micro-ondas','box'],tvmonitor:['Tela','box'],
 bowl:['Tigela','other'],banana:['Banana','other'],mouse:['Mouse','other'],clock:['Relógio','other'],scissors:['Tesoura','other'],'teddy bear':['Bicho de pelúcia','other'],backpack:['Mochila','other'],handbag:['Bolsa','other'],
 'hair drier':['Secador','other'],toothbrush:['Escova de dentes','other'],knife:['Faca','other'],fork:['Garfo','other'],spoon:['Colher','other'],'baseball bat':['Taco','other'],frisbee:['Disco','other'],donut:['Rosquinha','other'],cake:['Bolo','other'],
 pottedplant:['Planta','other'],'tennis racket':['Raquete','other'],skateboard:['Skate','other'],umbrella:['Guarda-chuva','other'],bird:['Pássaro','other'],cat:['Gato','other'],dog:['Cachorro','other'],car:['Carro','other'],bicycle:['Bicicleta','other'],motorbike:['Moto','other']}
const ENGLISH={'sports ball':'Ball',tvmonitor:'Screen','cell phone':'Phone','hair drier':'Hair dryer',pottedplant:'Plant','baseball bat':'Baseball bat','tennis racket':'Racket'}
const named=label=>NAMES[label]&&[L(NAMES[label][0],ENGLISH[label]||label[0].toUpperCase()+label.slice(1)),NAMES[label][1]]
const SKIP=new Set(['person','diningtable','chair','sofa','bed','toilet','refrigerator','oven','sink','bench'])
const round=v=>Math.round(v*1e4)/1e4
const outline=(m,[W,H])=>{const l=M.contour(m)[0];return l?M.simplify(l,Math.max(W,H)/900).map(p=>[round(p[0]/W),round(p[1]/H)]):[]}
const around=([x0,y0,x1,y1],k=2)=>{const z=k*Math.max(x1-x0,y1-y0);return [(x0+x1-z)/2,(y0+y1-z)/2,z,z]}
// Cuts out the box, looking at a window around it.
async function cut(sam,rgb,size,box,convex){
 const m=M.clean((await (await sam(rgb,size,around(box)))({box})).masks[0])
 return convex?M.fill(m):m
}
// A click: the mask under the point, refined in a window around what was found.
async function click(sam,rgb,size,point){
 const inside=m=>M.at(m,...point)>0
 let r=await (await sam(rgb,size,[0,0,...size]))({points:[point]})
 if(r.present<0||!inside(r.masks[0]))return null
 let best=M.clean(r.masks[0])
 const first=M.measure(best,size)
 if(!first)return null
 r=await (await sam(rgb,size,around(first.box)))({box:first.box,points:[point]})
 const m=M.clean(r.masks[0])
 if(inside(m)&&M.agree(m,best)>.5)best=m
 return best
}
// Measures of an upright outline along its own main axis: width over length, how even the sides are, how much of the
// enclosing rectangle it fills and how far the outline stays from that rectangle's corners (over the width).
function profile(loop){
 const h=M.hull(loop).map(i=>loop[i])
 let best
 // Smallest enclosing rectangle: one of its sides lies on a side of the hull.
 h.forEach((p,i)=>{
  const q=h[(i+1)%h.length],n=Math.hypot(q[0]-p[0],q[1]-p[1])
  if(!n)return
  const c=(q[0]-p[0])/n,s=(q[1]-p[1])/n,uv=h.map(([x,y])=>[x*c+y*s,y*c-x*s]),u=uv.map(v=>v[0]),v=uv.map(v=>v[1])
  const b=[Math.min(...u),Math.min(...v),Math.max(...u),Math.max(...v)],size=(b[2]-b[0])*(b[3]-b[1])
  if(!best||size<best.size)best={size,b,c,s}
 })
 const {b,c,s,size}=best,swap=b[2]-b[0]>b[3]-b[1]
 const P=loop.map(([x,y])=>{const u=x*c+y*s,v=y*c-x*s;return swap?[v,u]:[u,v]}),r=swap?[b[1],b[0],b[3],b[2]]:b,w=r[2]-r[0],l=r[3]-r[1]
 // Width at a given height: where the closed outline crosses it.
 const width=f=>{const y=r[1]+f*l,x=[];P.forEach((p,i)=>{const q=P[(i+1)%P.length];if((p[1]>y)!==(q[1]>y))x.push(p[0]+(y-p[1])*(q[0]-p[0])/(q[1]-p[1]))});return Math.max(...x)-Math.min(...x)}
 const widths=[.2,.35,.5,.65,.8].map(width)
 let area=0
 h.forEach((p,i)=>{const q=h[(i+1)%h.length];area+=(p[0]*q[1]-p[1]*q[0])/2})
 const gaps=[[r[0],r[1]],[r[2],r[1]],[r[2],r[3]],[r[0],r[3]]].map(k=>Math.min(...P.map(p=>Math.hypot(p[0]-k[0],p[1]-k[1])))/w)
 return {ratio:w/l,even:Math.min(...widths)/Math.max(...widths),fill:Math.abs(area)/size,gap:gaps.sort((a,b)=>a-b)[1]}
}
// The detector calls cans and plain blocks by container names; the outline tells them apart. A can has straight sides
// and ends that curve away from the corners; a block fills its enclosing rectangle up to the corners.
function rename(label,m,size){
 const loop=label&&['cup','vase','bottle'].includes(label)&&M.contour(m)[0]
 if(!loop)return named(label)
 const p=profile(loop)
 if(p.ratio>.45&&p.ratio<.65&&p.even>.9&&p.gap>.11&&p.fill<.95)return [L('Lata','Can'),'cylinder']
 return label==='vase'&&p.fill>.93&&p.gap<.1&&p.even>.85?[L('Caixa','Box'),'box']:named(label)
}
// Shape suggestion from the outline alone, for the user to confirm: a disc is a ball, an outline that fills its
// enclosing rectangle up to the corners a box, another upright blob with even sides a cylinder.
// A ball stays a circle where the frame does not cut it: spread of the outline around the best circle, over its radius.
function circle(loop,[W,H]){
 const p=loop.filter(([x,y])=>x>6&&y>6&&x<W-6&&y<H-6),n=p.length,mx=p.reduce((s,v)=>s+v[0],0)/n,my=p.reduce((s,v)=>s+v[1],0)/n
 if(n<20||n<.4*loop.length)return 1
 let a=0,b=0,c=0,d=0,e=0
 for(const [X,Y] of p){const x=X-mx,y=Y-my,z=x*x+y*y;a+=x*x;b+=x*y;c+=y*y;d+=x*z/2;e+=y*z/2}
 const det=a*c-b*b
 if(det<=1e-6*a*c)return 1
 const u=(d*c-e*b)/det,v=(a*e-b*d)/det,far=p.map(([x,y])=>Math.hypot(x-mx-u,y-my-v)),r=far.reduce((s,q)=>s+q,0)/n
 return Math.sqrt(far.reduce((s,q)=>s+(q-r)**2,0)/n)/r
}
function guess(m,size){
 const loop=M.contour(m)[0],h=M.hull(loop).map(i=>loop[i]),got=M.measure(m,size)
 let area=0,around=0
 h.forEach((p,i)=>{const q=h[(i+1)%h.length];area+=(p[0]*q[1]-p[1]*q[0])/2;around+=Math.hypot(q[0]-p[0],q[1]-p[1])})
 const solid=got.area/Math.abs(area),round=4*Math.PI*Math.abs(area)/around**2
 if(solid>.93&&round>.96||solid>.85&&circle(h,size)<.02)return 'ball'
 const p=profile(loop)
 if(p.fill>.9&&p.gap<.1&&p.even>.8)return 'box'
 return p.ratio>.35&&p.ratio<.85&&p.even>.7&&p.fill>.75?'cylinder':'other'
}
// A clear outline goes before the name the detector gives: it calls almost anything a vase.
const suggest=(label,m,size)=>{const s=guess(m,size);return s==='other'&&label&&rename(label,m,size)?.[1]||s}
async function main(){
 const [,,video,frame,x,y]=process.argv
 const src=open(path.resolve(video||'')),{size}=src,[W,H]=size
 try{
  const rgb=await src.get(Math.max(0,parseInt(frame)||0))
  if(!rgb)throw Error(L('Quadro fora do vídeo.','Frame outside the video.'))
  const sam=ai.sam(),finder=ai.dfine(),objects=[]
  const report=(m,label,score,shape,name)=>{
   const got=M.measure(m,size)
   if(got)objects.push({label,name,score:round(score),shape,box:got.box.map((v,i)=>round(Math.max(0,Math.min(1,v/size[i%2])))),outline:outline(m,size)})
  }
  if(x!==undefined){
   const point=[+x*W,+y*H],m=await click(sam,rgb,size,point)
   if(m){
    const got=M.measure(m,size),same=(await finder(rgb,size,.3)).find(d=>ai.overlap(d.box,got.box.map((v,i)=>v/size[i%2]))>.6)
    report(m,null,1,suggest(same?.label,m,size),L('Objeto','Object'))
   }
  }else{
   const found=(await finder(rgb,size)).filter(d=>!SKIP.has(d.label)&&(d.box[2]-d.box[0])*(d.box[3]-d.box[1])<.4).slice(0,8)
   for(const d of found){
    const m=await cut(sam,rgb,size,d.box.map((v,i)=>v*size[i%2])),[name,shape]=rename(d.label,m,size)||[L('Objeto','Object'),'other']
    report(m,d.label,d.score,shape,name)
   }
  }
  process.stdout.write(JSON.stringify({objects})+'\n')
 }finally{await src.close()}
}
// The graphics card may, rarely, hold a finished process: the app reads this line and does not wait for it.
if(require.main===module)main().catch(e=>{console.error(e.message||String(e));process.exitCode=1})
 .then(()=>process.stdout.write(JSON.stringify({finished:process.exitCode||0})+'\n'))
module.exports={cut,click,around,outline,profile,guess,suggest,circle,rename,named,NAMES}
