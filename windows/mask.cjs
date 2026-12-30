// Mask geometry. A mask is {V:[x,y,w,h], v:Float32Array(n*n)}: network logits over the window V, inside > 0.
// Coordinates are continuous frame pixels: pixel i covers i..i+1.
const side=m=>Math.sqrt(m.v.length)
function at(m,x,y){
 const n=side(m),[x0,y0,w,h]=m.V,u=(x-x0)*n/w-.5,v=(y-y0)*n/h-.5
 if(u<0||v<0||u>n-1||v>n-1)return -10
 const i=Math.min(u|0,n-2),j=Math.min(v|0,n-2),a=u-i,b=v-j,q=j*n+i
 return (m.v[q]*(1-a)+m.v[q+1]*a)*(1-b)+(m.v[q+n]*(1-a)+m.v[q+n+1]*a)*b
}
// Area in frame pixels, bounding box and centre of the part inside the frame.
function measure(m,[W,H]){
 const n=side(m),[x0,y0,w,h]=m.V,b=[1e9,1e9,-1e9,-1e9]
 let count=0,sx=0,sy=0
 for(let j=0;j<n;j++){const y=y0+(j+.5)*h/n;if(y<0||y>H)continue
  for(let i=0;i<n;i++){const x=x0+(i+.5)*w/n;if(m.v[j*n+i]<=0||x<0||x>W)continue
   count++;sx+=x;sy+=y;b[0]=Math.min(b[0],x);b[1]=Math.min(b[1],y);b[2]=Math.max(b[2],x);b[3]=Math.max(b[3],y)}}
 if(!count)return null
 const half=[w/n/2,h/n/2]
 return {area:count*w*h/n/n,box:[b[0]-half[0],b[1]-half[1],b[2]+half[0],b[3]+half[1]],centre:[sx/count,sy/count]}
}
// IoU of mask m against mask p moved by the similarity {s, from, to}: p's point q lands on to+s*(q-from).
function agree(m,p,move={s:1,from:[0,0],to:[0,0]}){
 const n=side(m),[x0,y0,w,h]=m.V
 let both=0,any=0
 for(let j=0;j<n;j+=2)for(let i=0;i<n;i+=2){
  const x=x0+(i+.5)*w/n,y=y0+(j+.5)*h/n
  const a=m.v[j*n+i]>0,b=at(p,move.from[0]+(x-move.to[0])/move.s,move.from[1]+(y-move.to[1])/move.s)>0
  both+=a&&b;any+=a||b
 }
 return any?both/any:0
}
// Keeps the connected parts with at least a tenth of the largest one; smaller islands are noise.
function clean(m){
 const n=side(m),id=new Int32Array(n*n),sizes=[0],stack=[]
 for(let s=0;s<n*n;s++){
  if(m.v[s]<=0||id[s])continue
  const k=sizes.length;let count=0;stack.push(s);id[s]=k
  while(stack.length){const q=stack.pop(),x=q%n;count++
   for(const r of[x?q-1:-1,x<n-1?q+1:-1,q-n,q+n])if(r>=0&&r<n*n&&m.v[r]>0&&!id[r]){id[r]=k;stack.push(r)}}
  sizes.push(count)
 }
 const top=Math.max(...sizes)
 for(let s=0;s<n*n;s++)if(id[s]&&sizes[id[s]]<.1*top)m.v[s]=-1
 return m
}
// Fills the holes: outside pixels that cannot reach the window border (stripes of a ball, for one).
function fill(m){
 const n=side(m),out=new Uint8Array(n*n),stack=[]
 const visit=q=>{if(m.v[q]<=0&&!out[q]){out[q]=1;stack.push(q)}}
 for(let i=0;i<n;i++){visit(i);visit((n-1)*n+i);visit(i*n);visit(i*n+n-1)}
 while(stack.length){const q=stack.pop(),x=q%n;if(x)visit(q-1);if(x<n-1)visit(q+1);if(q>=n)visit(q-n);if(q<n*(n-1))visit(q+n)}
 for(let q=0;q<n*n;q++)if(m.v[q]<=0&&!out[q])m.v[q]=1
 return m
}
// Area of the mask over the area of its convex hull: near 1 for a whole convex object.
function solidity(m,loops=contour(m)){
 if(!loops.length)return 0
 const space=p=>p.reduce((s,a,i)=>{const b=p[(i+1)%p.length];return s+(a[0]*b[1]-a[1]*b[0])/2},0),all=loops.flat()
 return Math.min(1,Math.abs(loops.reduce((s,l)=>s+space(l),0))/(Math.abs(space(hull(all).map(i=>all[i])))||1))
}
// Sub-pixel outline: marching squares on the logits, joined into loops. Returns loops of [x,y], largest first.
function contour(m){
 const n=side(m),[x0,y0,w,h]=m.V,val=(i,j)=>i<0||j<0||i>=n||j>=n?-10:m.v[j*n+i]
 const next=new Map(),point=new Map()
 const edge=(i,j,d)=>{
  const key=((j+1)*(n+2)+i+1)*2+d
  if(!point.has(key)){const a=val(i,j),b=d?val(i,j+1):val(i+1,j),t=a/(a-b);point.set(key,[x0+(i+.5+(d?0:t))*w/n,y0+(j+.5+(d?t:0))*h/n])}
  return key
 }
 for(let j=-1;j<n;j++)for(let i=-1;i<n;i++){
  const c=[val(i,j)>0,val(i+1,j)>0,val(i+1,j+1)>0,val(i,j+1)>0]
  if(c[0]===c[1]&&c[1]===c[2]&&c[2]===c[3])continue
  // Walking the cell border clockwise, a segment starts where the walk leaves the inside.
  const sides=[[i,j,0],[i+1,j,1],[i,j+1,0],[i,j,1]]
  for(let k=0;k<4;k++)if(c[k]&&!c[(k+1)%4]){
   let e=(k+1)%4
   while(!(!c[e]&&c[(e+1)%4]))e=(e+1)%4
   next.set(edge(...sides[k]),edge(...sides[e]))
  }
 }
 const loops=[]
 while(next.size){
  let k=next.keys().next().value;const loop=[]
  while(next.has(k)){loop.push(point.get(k));const to=next.get(k);next.delete(k);k=to}
  if(loop.length>4)loops.push(loop)
 }
 return loops.sort((a,b)=>b.length-a.length)
}
// Convex hull (monotone chain) as indices, counter-clockwise in x right, y down screen terms.
function hull(P){
 const order=P.map((p,i)=>i).sort((a,b)=>P[a][0]-P[b][0]||P[a][1]-P[b][1])
 const turn=(a,b,c)=>(P[b][0]-P[a][0])*(P[c][1]-P[a][1])-(P[b][1]-P[a][1])*(P[c][0]-P[a][0])
 const half=list=>{const r=[];for(const i of list){while(r.length>1&&turn(r[r.length-2],r[r.length-1],i)<=0)r.pop();r.push(i)}r.pop();return r}
 return half(order).concat(half(order.reverse()))
}
// Points of the outline that really are the object's rim: on the convex hull of the mask (a finger in front
// leaves a dent, which is not rim) and away from the picture border. Evenly spaced along the hull.
function rim(loops,[W,H],many=90){
 const P=loops.flat()
 if(P.length<8)return []
 const ring=hull(P).map(i=>P[i]),length=[0]
 for(let i=1;i<=ring.length;i++)length.push(length[i-1]+Math.hypot(ring[i%ring.length][0]-ring[i-1][0],ring[i%ring.length][1]-ring[i-1][1]))
 const total=length[ring.length],tol=Math.max(1,total*.003),out=[]
 for(let k=0,i=0;k<many;k++){
  const s=(k+.5)/many*total
  while(length[i+1]<s)i++
  const a=ring[i%ring.length],b=ring[(i+1)%ring.length],t=(s-length[i])/(length[i+1]-length[i]||1),q=[a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1])]
  if(q[0]<2||q[1]<2||q[0]>W-2||q[1]>H-2)continue
  let near=1e9,best
  for(const p of P){const d=(p[0]-q[0])**2+(p[1]-q[1])**2;if(d<near){near=d;best=p}}
  if(near<=tol*tol)out.push(best)
 }
 return out
}
// Simplified closed polygon (Douglas-Peucker) for the preview.
function simplify(loop,tol){
 const keep=(a,b,out)=>{
  const [x,y]=loop[a],dx=loop[b%loop.length][0]-x,dy=loop[b%loop.length][1]-y,l=Math.hypot(dx,dy)||1
  let far=tol,at
  for(let i=a+1;i<b;i++){const d=l>1e-6?Math.abs((loop[i][0]-x)*dy-(loop[i][1]-y)*dx)/l:Math.hypot(loop[i][0]-x,loop[i][1]-y);if(d>far){far=d;at=i}}
  if(at===undefined)out.push(loop[a]);else{keep(a,at,out);keep(at,b,out)}
  return out
 }
 const mid=loop.length>>1
 return keep(mid,loop.length,keep(0,mid,[]))
}
// 1 for a disc, less for anything ragged or cut.
function circularity(m,loops=contour(m)){
 const l=loops[0]
 if(!l)return 0
 let a=0,p=0
 l.forEach((q,i)=>{const r=l[(i+1)%l.length];a+=(q[0]*r[1]-q[1]*r[0])/2;p+=Math.hypot(r[0]-q[0],r[1]-q[1])})
 return Math.min(1,4*Math.PI*Math.abs(a)/(p*p||1))
}
module.exports={circularity,at,measure,agree,clean,fill,solidity,contour,hull,rim,simplify}
