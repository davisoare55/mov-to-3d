// Two languages: the switch of the engines, the pairs of the window and nothing left in Portuguese in the English output.
const test=require('node:test'),assert=require('node:assert'),fs=require('node:fs'),path=require('node:path')
const L=require('./lang.cjs'),after=require('./after.cjs'),blender=require('./blender.cjs'),fusion=require('./fusion.cjs')
const anatomy=require('./anatomy.cjs'),detect=require('./detect.cjs'),{usual}=require('./solid.cjs')

const speak=(lang,f)=>{
 const before=process.env.MOV3D_LANG
 if(lang)process.env.MOV3D_LANG=lang;else delete process.env.MOV3D_LANG
 try{return f()}finally{if(before===undefined)delete process.env.MOV3D_LANG;else process.env.MOV3D_LANG=before}
}
const PORTUGUESE=/[ãõçáàâéêíóôú]|\b(sem|medida|medido|ponto|pontos|malha|quadro|quadros|escolha|profundidade|marque|estimada|anel|linha|giro|contorno|rosto|corpo|objeto|objetos|abra|cria|cena|imagens|fundo|arquivo|pasta|trecho|nulo|nulos)(?![a-z])/i
const clean=(text,what)=>{const m=PORTUGUESE.exec(text);assert.ok(!m,what+': '+(m&&text.slice(Math.max(0,m.index-60),m.index+60)))}
// Scripts carry other characters as \uXXXX.
const plain=s=>s.replace(/\\u([0-9a-f]{4})/g,(_,h)=>String.fromCharCode(parseInt(h,16)))

test('the engines speak Portuguese unless MOV3D_LANG=en',()=>{
 for(const [lang,want] of [[undefined,'oi'],['pt','oi'],['en','hi']])assert.equal(speak(lang,()=>L('oi','hi')),want)
})

// Every L("português","English") of the window, with the text of each side.
const pairs=file=>[...fs.readFileSync(path.join(__dirname,file),'utf8').matchAll(/\bL\("((?:[^"\\]|\\.)*)","((?:[^"\\]|\\.)*)"\)/g)].map(m=>[m[1],m[2]])
const marks=s=>(s.match(/\{\d+[^}]*\}/g)||[]).sort().join()
test('both languages of every text of the window take the same values',()=>{
 for(const file of ['Text.cs','Manual.cs']){
  const list=pairs(file)
  assert.ok(list.length>90,file)
  for(const [pt,en] of list){assert.ok(pt&&en,file+': '+pt);assert.equal(marks(en),marks(pt),pt);clean(en,file)}
 }
})
test('no text of the window is written in one language only',()=>{
 // What reads the same in both.
 const same=new Set(['MOV.3D','MOV.3D (GPL-3.0)','FFmpeg (LGPL)','Node.js','OpenCV.js','LLVM-MinGW','LETR Pro','Português','English','Language','{0} s','{0} min {1} s','{0} px','{0} mm, {1}','Blender','Fusion','JSON|*.json','Wireframe','pt-BR','en-US','en','Idioma'])
 const text=fs.readFileSync(path.join(__dirname,'Text.cs'),'utf8').replace(/^\s*\/\/.*$/gm,'').replace(/\bL\("(?:[^"\\]|\\.)*","(?:[^"\\]|\\.)*"\)/g,'')
 for(const m of text.matchAll(/"((?:[^"\\]|\\.)*)"/g))assert.ok(same.has(m[1]),m[1])
 const manual=fs.readFileSync(path.join(__dirname,'Manual.cs'),'utf8').split('// Small drawings')[0].replace(/\bL\("(?:[^"\\]|\\.)*","(?:[^"\\]|\\.)*"\)/g,'')
 assert.doesNotMatch(manual,/"/)
})

const I=[1,0,0,0,1,0,0,0,1]
function shot(){
 const info={w:1920,h:1080,fps:30,times:Array.from({length:12},(_,i)=>i/30)}
 const cloud=Array.from({length:60},(_,i)=>[(i%10-4.5)*.2,(Math.floor(i/10)-3)*.2,4+(i%7)*.1])
 const d={f:600,width:480,height:270,cloud,frames:info.times.map((_,i)=>i===5?null:{C:[i*.01,0,0],R:I})}
 const frames=info.times.map((_,i)=>i===7?null:{t:[.1,0,3],R:I,box:[.4,.3,.6,.7],spin:true,guess:i===2})
 const object=(id,name,shape,size)=>({id,name,shape,size,rotation:'full',distance:'measured',frames})
 const o={camera:'tracked',f:600,width:480,height:270,objects:[object(1,'Can','cylinder',[.3,.5]),object(2,'Box','box',[.3,.3,.3]),object(3,'Ball','ball',[.3]),object(4,'Thing','other',[.3,.3]),
  object(1001,'Right hand: wrist','point',[0,0,0])]}
 return {info,d,o}
}
test('English scripts for After, Blender and Fusion have no Portuguese in them',()=>speak('en',()=>{
 const {info,d,o}=shot(),data=after.scene(d,info,'x',o,true)
 data.depth={first:'x/a_0000.png',fps:30}
 const jsx=plain(after.script(data))
 clean(jsx,'after')
 for(const word of ['"Point "','not measured','estimated position','"ring 1"','"line 1"','"left face"','"outline"','"rotation"','MOV3D Depth','Preserve RGB'])assert.ok(jsx.includes(word),word)
 const py=plain(blender.script(blender.scene(d,info,'x',o)))
 clean(py,'blender');assert.ok(py.includes('MOV.3D Points')&&py.includes('not measured'))
 const nodes=fusion.setting(fusion.scene(d,info,o))
 // Lua strings carry other bytes as decimal escapes.
 const notes=nodes.replace(/(\\\d{3})+/g,s=>Buffer.from(s.split('\\').slice(1).map(Number)).toString('utf8'))
 clean(notes,'fusion');assert.ok(notes.includes('MOV3D_Point01')&&notes.includes('not measured: frames'))
 assert.throws(()=>after.prepare(null,info,{...o,camera:'still',objects:[]}),e=>(clean(e.message,'error'),true))
}))
test('the same scene without the variable stays in Portuguese',()=>speak(undefined,()=>{
 const {info,d,o}=shot(),jsx=plain(after.script(after.scene(d,info,'x',o,true)))
 for(const word of ['"Ponto "','sem medida','posição estimada','"anel 1"','"face esquerda"','"contorno"','"giro"'])assert.ok(jsx.includes(word),word)
}))
test('names of parts, points and found objects come in the language asked',()=>speak('en',()=>{
 for(const kind of ['hand','body','face']){
  clean(anatomy.labels(kind).join('\n'),kind)
  for(const [label] of anatomy.POINTS[kind])clean(anatomy.say(label)||label,label)
  assert.ok(anatomy.POINTS[kind].every(([label])=>anatomy.say(label)),kind)
 }
 assert.equal(anatomy.say('Cabeça'),'Head')
 assert.deepStrictEqual([anatomy.labels('hand').length,anatomy.labels('body').length,anatomy.labels('face').length],[21,33,478])
 for(const label of Object.keys(detect.NAMES))clean(detect.named(label)[0],label)
 assert.deepStrictEqual([detect.named('wine glass'),detect.named('cup')],[['Wine glass','cylinder'],['Cup','cylinder']])
}))
test('a cup, mug or glass has the proportions of one in either language',()=>{
 for(const name of ['Copo','Caneca 2','Taça','Cup','Mug 2','Wine glass','glass'])assert.equal(usual(name).mean,.75,name)
 for(const name of ['Sunglasses','Hourglass','Eyeglasses','Cupboard','Candle','Objeto'])assert.equal(usual(name).sigma,.25,name)
 assert.equal(usual('Bottle').mean,usual('Garrafa').mean)
 assert.equal(usual('Can 2').sigma,usual('Lata').sigma)
})
