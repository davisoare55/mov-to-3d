// Optional wireframe of the measured shapes for After Effects: 3D shape layers, children of the object's null, one per
// plane of the mesh. The same lines as the preview (Mesh in Objects.cs), drawn through: After cannot hide the back.
// The geometry stays put in the axes of the object. Only what follows the camera is keyed: the two sides, the lines of
// an object whose spin was not measured, and visibility.
const L=require('./lang.cjs')
const ACCENT=[74,232,201].map(v=>v/255),YELLOW=[255,225,74].map(v=>v/255),K=.5522847498
const product=(A,B)=>[0,1,2].flatMap(r=>[0,1,2].map(c=>A[3*r]*B[c]+A[3*r+1]*B[3+c]+A[3*r+2]*B[6+c]))
const turn=A=>[A[0],A[3],A[6],A[1],A[4],A[7],A[2],A[5],A[8]]
const apply=(A,v)=>[0,1,2].map(r=>A[3*r]*v[0]+A[3*r+1]*v[1]+A[3*r+2]*v[2])
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
// Matrix with these columns: the x, y and z axes of a layer in its parent.
const basis=(x,y,z=cross(x,y))=>[x[0],y[0],z[0],x[1],y[1],z[1],x[2],y[2],z[2]]
const about=a=>[Math.cos(a),0,-Math.sin(a),0,1,0,Math.sin(a),0,Math.cos(a)]
const around=(a,r,y)=>[r*Math.cos(a),y,r*Math.sin(a)]
const meridian=a=>basis([Math.cos(a),0,Math.sin(a)],[0,1,0])
const IDENTITY=[1,0,0,0,1,0,0,0,1]
const circle=r=>({c:true,v:[[r,0],[0,r],[-r,0],[0,-r]],i:[[0,-r*K],[r*K,0],[0,r*K],[-r*K,0]],o:[[0,r*K],[-r*K,0],[0,-r*K],[r*K,0]]})
const line=(v,c=false)=>({c,v})
// A half circle from the top to the bottom of the axis, on one side.
const half=(r,side)=>({c:false,v:[[0,-r],[side*r,0],[0,r]],i:[[0,0],[0,-r*K],[r*K*side,0]],o:[[r*K*side,0],[0,r*K],[0,0]]})

// The still layers of a shape: {n name, p paths, b axes, q origin (object units), spin follows the phase, mark, w width}.
function parts({shape,size,profile},turns){
 const list=[],add=(n,p,b,q=[0,0,0],more)=>list.push({n,p,b,q,w:1,...more})
 const anel=L('anel','ring'),ring=(y,radii,w)=>add(anel+' '+(list.filter(l=>l.n.startsWith(anel)).length+1),radii.map(circle),basis([1,0,0],[0,0,1]),[0,y,0],{w})
 const planes=(count,paths)=>{for(let k=0;k<count;k++)add(L('linha','line')+' '+(k+1),paths,meridian(k*Math.PI/count),[0,0,0],{spin:true})}
 const mark=(paths,b,q=[0,0,0])=>{if(turns)add(L('giro','rotation'),paths,b,q,{spin:true,mark:true,w:2.2})}
 if(shape==='cylinder'&&profile){
  const height=size[1],y=profile.map(v=>v[0]*height),r=profile.map(v=>v[1]*height),n=y.length
  planes(4,[1,-1].map(s=>line(y.map((v,j)=>[s*r[j],v]))))
  // Rings at the corners as in the preview, thinned further if they would make too many layers.
  let rings
  for(let gap=height/12;;gap*=1.25){
   let drawn=y[0]
   rings=y.map((v,j)=>j).filter(j=>{if(j===0||j===n-1)return true;if(y[j]-drawn<gap||y[n-1]-y[j]<height/20)return false;drawn=y[j];return true})
   if(rings.length<=14)break
  }
  for(const j of rings)ring(y[j],[r[j]],j===0||j===n-1?1.5:1)
 }else if(shape==='cylinder'){
  const radius=size[0]/2,h=size[1]/2,wide=radius/h,can=wide>=.45&&wide<=.75,neck=can?Math.min(.2*h,radius*.4):0,rim=can?radius*.82:radius
  const side=[[rim,-h],[radius,-h+neck],[radius,h-neck],[rim,h]]
  planes(6,[1,-1].map(s=>line(side.map(([r,y])=>[s*r,y]))))
  for(const y of can?[-h,-h+neck,-h/3,h/3,h-neck,h]:[-h,-h/3,h/3,h]){
   const end=Math.abs(y)===h
   ring(y,end?can?[rim,radius*.6]:[rim]:[radius],end?1.5:1)
  }
  mark([line(side),line([[0,-h],[rim,-h]]),line([[0,h],[rim,h]])],meridian(0))
 }else if(shape==='ball'){
  const radius=size[0]/2
  planes(6,[half(radius,1),half(radius,-1)])
  for(let k=-2;k<=2;k++)ring(radius*Math.sin(k*Math.PI/6),[radius*Math.cos(k*Math.PI/6)],1)
  mark([half(radius,1)],meridian(0))
 }else if(shape==='box'){
  const h=size.map(v=>v/2),axis=k=>[0,1,2].map(n=>+(n===k)),rect=(a,b)=>line([[-a,-b],[a,-b],[a,b],[-a,b]],true)
  const names=L([['esquerda','direita'],['cima','baixo'],['frente','fundo']],[['left','right'],['top','bottom'],['front','back']])
  for(let a=0;a<3;a++)for(const s of [-1,1]){
   const i=(a+1)%3,j=(a+2)%3,paths=[]
   for(const k of [1,2]){
    const u=h[i]*(2*k/3-1),v=h[j]*(2*k/3-1)
    paths.push(line([[u,-h[j]],[u,h[j]]]),line([[-h[i],v],[h[i],v]]))
   }
   add(L('face '+names[a][+(s>0)],names[a][+(s>0)]+' face'),[rect(h[i],h[j]),...paths],basis(axis(i),axis(j)),axis(a).map(v=>v*s*h[a]))
  }
  if(turns)add(L('giro','rotation'),[rect(h[1],h[2])],basis([0,1,0],[0,0,1]),[h[0]/2,0,0],{mark:true,w:2.2})
 }
 return list
}
// The two sides (the rim of a ball) as the camera at `eye` (object axes) sees them: one plane that faces it.
function sides({shape,size,profile},eye){
 const far=Math.hypot(eye[0],eye[2]),toward=Math.atan2(eye[2],eye[0])
 if(shape==='ball'){
  const radius=size[0]/2,d=Math.hypot(...eye)
  if(!(d>radius*1.02))return null
  const n=eye.map(v=>v/d),c=radius/d
  let u=Math.abs(n[1])<.9?[n[2],0,-n[0]]:[0,-n[2],n[1]]
  u=u.map(v=>v/Math.hypot(...u))
  return {b:basis(u,cross(n,u),n),q:n.map(v=>v*radius*c),p:[circle(radius*Math.sqrt(1-c*c))]}
 }
 if(shape!=='cylinder')return null
 let points
 if(profile){
  const height=size[1],y=profile.map(v=>v[0]*height),r=profile.map(v=>v[1]*height),n=y.length
  if(!(far>Math.max(...r)*1.05))return null
  points=[-1,1].map(s=>y.map((v,j)=>{
   const a=Math.max(0,j-1),b=Math.min(n-1,j+1),dy=y[b]-y[a],c=(dy*r[j]+(r[b]-r[a])*(eye[1]-v))/(dy*far)
   return around(toward+s*Math.acos(Math.max(-1,Math.min(1,c))),r[j],v)
  }))
 }else{
  const radius=size[0]/2,h=size[1]/2,wide=radius/h,can=wide>=.45&&wide<=.75,neck=can?Math.min(.2*h,radius*.4):0,rim=can?radius*.82:radius
  if(!(far>radius*1.02))return null
  points=[-1,1].map(s=>[[rim,-h],[radius,-h+neck],[radius,h-neck],[rim,h]].map(([r,y])=>around(toward+s*Math.acos(radius/far),r,y)))
 }
 // Each point is slid along its own line of sight onto the plane through the axis: same pixel, one flat layer.
 const n=[Math.cos(toward),0,Math.sin(toward)],u=[-n[2],0,n[0]]
 return {b:basis(u,[0,1,0]),q:[0,0,0],p:points.map(list=>line(list.map(P=>{
  const s=far/(far-dot(n,P))
  return [s*dot(u,P),eye[1]+s*(P[1]-eye[1])]
 })))}
}
const round=v=>Math.round(v*1000)/1000
const scaled=(path,k)=>{const f=list=>list.map(p=>p.map(v=>round(v*k)));return path.i?{c:path.c,v:f(path.v),i:f(path.i),o:f(path.o)}:{c:path.c,v:f(path.v)}}

// j: the object of the objects JSON. seen: frames with camera and object. parent(i): the turn the null really has there
// (layer to composition). first: rotation of the first camera. camera(i): rotation of the camera of frame i.
// orientation(R): the same function the null uses. scale: composition units per scene unit.
module.exports=function wire({j,seen,parent,first,camera,orientation,rigid,scale,zoom,long,times}){
 const sized=Array.isArray(j.size)&&j.size.every(v=>v>0)
 const solid=j.shape==='cylinder'&&sized&&j.size.length===2||j.shape==='ball'&&sized||j.shape==='box'&&sized&&j.size.length===3
 const frames=solid?seen.filter(i=>j.frames[i].R):[]
 if(!frames.length)return null
 const profile=j.shape==='cylinder'&&Array.isArray(j.profile)&&j.profile.length>1?j.profile:null,shape={shape:j.shape,size:j.size,profile}
 const turned=j.rotation!=='none',full=j.rotation==='full'
 const at=frames.map(i=>{
  const f=j.frames[i],r=turned?rigid(f.R):IDENTITY,eye=apply(turn(r),f.t).map(v=>-v)
  const spin=turned&&full&&f.spin===true,phase=spin?0:Math.atan2(eye[2],eye[0])+Math.PI/12
  // From the axes of the object to the axes of the null.
  const K0=product(turn(parent(i)),product(first,product(turn(camera(i)),r)))
  return {i,eye,spin,phase,K0,K:product(K0,about(phase))}
 })
 const depths=frames.map(i=>j.frames[i].t[2]*scale).sort((a,b)=>a-b)
 // About the same thickness on screen as the preview, at the usual distance of the object.
 const width=round(Math.max(1,long/800)*depths[depths.length>>1]/zoom)
 const same=list=>list.every(v=>v.every((x,k)=>Math.abs(x-list[0][k])<1e-4))
 const keyed=(list,values)=>same(values)?{v:values[0].map(round)}:{t:list.map(a=>times[a.i]),k:values.map(v=>v.map(round))}
 const shown=on=>{
  const t=[],v=[]
  let last
  times.forEach((time,i)=>{const now=on.has(i)?100:0;if(now!==last){t.push(time);v.push(now);last=now}})
  return t.length===1&&v[0]===100?null:{t,v}
 }
 const show=shown(new Set(frames))
 const layer=(part,list,paths,extra)=>{
  const local=list.map(a=>part.spin?a.K:a.K0)
  return {n:part.n,color:(part.mark?YELLOW:ACCENT).map(round),w:round(width*part.w),p:paths,
   o:keyed(list,local.map(M=>orientation(turn(product(M,part.b))))),q:keyed(list,local.map(M=>apply(M,part.q).map(v=>v*scale))),...extra}
 }
 const marked=at.filter(a=>a.spin)
 const layers=parts(shape,full&&marked.length>0).flatMap(part=>{
  const list=part.mark?marked:at
  return [layer(part,list,part.p.map(p=>scaled(p,scale)),{a:part.mark?shown(new Set(marked.map(a=>a.i))):show})]
 })
 // The sides change with the point of view: keys on every frame where the camera is outside the solid.
 const edge=at.flatMap(a=>{const s=sides(shape,a.eye);return s?[{...a,...s}]:[]})
 if(edge.length){
  const extra={o:keyed(edge,edge.map(a=>orientation(turn(product(a.K0,a.b))))),q:keyed(edge,edge.map(a=>apply(a.K0,a.q).map(v=>v*scale))),
   a:shown(new Set(edge.map(a=>a.i))),st:edge.map(a=>times[a.i])}
  layers.push({n:L('contorno','outline'),color:ACCENT.map(round),w:round(width*1.6),...extra,s:edge[0].p.map((_,k)=>edge.map(a=>scaled(a.p[k],scale)))})
 }
 return layers
}
// Added to the script only when some object has a wireframe.
module.exports.jsx=`    function wireframe(comp,parent,name,l){
        var layer=comp.layers.addShape();
        layer.name=name+" - wireframe "+l.n;
        var content=function(){return layer.property("ADBE Root Vectors Group").property(1).property("ADBE Vectors Group");};
        layer.property("ADBE Root Vectors Group").addProperty("ADBE Vector Group");
        var count=l.p?l.p.length:l.s.length;
        for(var k=0;k<count;k++) content().addProperty("ADBE Vector Shape - Group");
        content().addProperty("ADBE Vector Graphic - Stroke");
        var shape=function(p){
            var s=new Shape();
            s.vertices=p.v;
            if(p.i){s.inTangents=p.i;s.outTangents=p.o;}
            s.closed=p.c;
            return s;
        };
        for(var n=0;n<count;n++){
            var path=content().property(n+1).property("ADBE Vector Shape");
            if(l.p) path.setValue(shape(l.p[n]));
            else {
                var values=[];
                for(var m=0;m<l.s[n].length;m++) values.push(shape(l.s[n][m]));
                path.setValuesAtTimes(l.st,values);
            }
        }
        var stroke=content().property(count+1);
        stroke.property("ADBE Vector Stroke Color").setValue(l.color);
        stroke.property("ADBE Vector Stroke Width").setValue(l.w);
        layer.threeDLayer=true;
        layer.parent=parent;
        var tr=layer.property("ADBE Transform Group");
        var origin=parent.property("ADBE Transform Group").property("ADBE Anchor Point").value;
        var from=function(q){return [origin[0]+q[0],origin[1]+q[1],(origin[2]||0)+q[2]];};
        var set=function(match,data,change){
            var prop=tr.property(match);
            if(data.v) prop.setValue(change(data.v));
            else {
                var list=[];
                for(var a=0;a<data.k.length;a++) list.push(change(data.k[a]));
                prop.setValuesAtTimes(data.t,list);
            }
        };
        tr.property("ADBE Anchor Point").setValue([0,0,0]);
        tr.property("ADBE Scale").setValue([100,100,100]);
        tr.property("ADBE Rotate X").setValue(0);
        tr.property("ADBE Rotate Y").setValue(0);
        tr.property("ADBE Rotate Z").setValue(0);
        set("ADBE Position",l.q,from);
        set("ADBE Orientation",l.o,function(v){return v;});
        if(l.a){
            var seen=tr.property("ADBE Opacity");
            seen.setValuesAtTimes(l.a.t,l.a.v);
            for(var h=1;h<=l.a.t.length;h++) seen.setInterpolationTypeAtKey(h,KeyframeInterpolationType.LINEAR,KeyframeInterpolationType.HOLD);
        }
        layer.guideLayer=true;
        layer.locked=true;
    }
`
