// Perimeter tracker for a manually outlined screen or rigid flat target.
// Local motion is a 2D similarity, never an observation of hidden 3D rotation.
const W=480,H=270

function validateQuad(values, bounds=[0,0,W,H]) {
  const [l,t,w,h]=bounds
  if(!Array.isArray(values)||values.length!==8||!values.every(Number.isFinite))
    throw Error('Provide four corners in clockwise order')
  const q=Array.from({length:4},(_,i)=>values.slice(2*i,2*i+2))
  for(let i=0;i<4;i++){
    const [x,y]=q[i], [u,v]=q[(i+1)%4], [r,s]=q[(i+2)%4]
    if(x<l-.5||x>l+w+.5||y<t-.5||y>t+h+.5||Math.hypot(u-x,v-y)<12
      ||(u-x)*(s-v)-(v-y)*(r-u)<100)
      throw Error('Choose four clockwise corners inside the picture, at least 12 pixels apart')
  }
  return q
}

function similarity(pairs) {
  const n=pairs.length
  if(n<16)return null
  let x=0,y=0,u=0,v=0
  for(const [a,b,c,d] of pairs){x+=a/n;y+=b/n;u+=c/n;v+=d/n}
  let dot=0,cross=0,s=0
  for(const [a,b,c,d] of pairs){
    dot+=(a-x)*(c-u)+(b-y)*(d-v)
    cross+=(a-x)*(d-v)-(b-y)*(c-u)
    s+=(a-x)**2+(b-y)**2
  }
  const scale=Math.hypot(dot,cross)/s
  if(!(scale>.78&&scale<1.26))return null
  return ([a,b])=>[u+(dot*(a-x)-cross*(b-y))/s,v+(cross*(a-x)+dot*(b-y))/s]
}

function sample(data,x,y) {
  if(x<0||x>=W-1||y<0||y>=H-1)return NaN
  const i=Math.floor(x),j=Math.floor(y),p=i+j*W,fx=x-i,fy=y-j
  return (1-fy)*((1-fx)*data[p]+fx*data[p+1])+fy*((1-fx)*data[p+W]+fx*data[p+W+1])
}

// Compare the rim itself. Moving video inside a phone is not a stable landmark.
function signature(data,quad) {
  return quad.map(([x,y],i)=>{
    const [u,v]=quad[(i+1)%4], length=Math.hypot(u-x,v-y), side=[]
    for(let j=1;j<20;j++){
      const a=x+(u-x)*j/20,b=y+(v-y)*j/20
      for(const offset of [-1,0,1,2])side.push(sample(data,a+(y-v)*offset/length,b+(u-x)*offset/length))
    }
    return side
  })
}

function agrees(a,b){
  let m=0,n=0,aa=0,bb=0,ab=0,count=0
  for(let i=0;i<a.length;i++){
    const p=a[i],q=b[i]
    if(!Number.isFinite(p+q))continue
    m+=p;n+=q;aa+=p*p;bb+=q*q;ab+=p*q;count++
  }
  const denom=Math.sqrt(Math.max(0,aa*count-m*m)*Math.max(0,bb*count-n*n))
  return count>=36&&denom>25*count*count&&(ab*count-m*n)/denom>.44
}

function follow(cv,before,after,q,own) {
  const points=[]
  for(let i=0;i<4;i++){
    const [x,y]=q[i],[u,v]=q[(i+1)%4],[s,t]=q[(i+3)%4]
    for(let j=1;j<20;j++)for(const off of [0,.045])
      points.push([x+j*(u-x)/20+off*(s-x),y+j*(v-y)/20+off*(t-y),i])
  }
  const coords=own(cv.matFromArray(points.length,1,cv.CV_32FC2,points.flatMap(([x,y])=>[x,y])))
  const [forward,ok,err,back,valid,residual]=Array.from({length:6},()=>own(new cv.Mat()))
  cv.calcOpticalFlowPyrLK(before,after,coords,forward,ok,err)
  cv.calcOpticalFlowPyrLK(after,before,forward,back,valid,residual)
  let pairs=[]
  for(const [i,[x,y,edge]] of points.entries()){
    if(ok.data[i]&&valid.data[i]&&err.data32F[i]<18
       && Math.hypot(back.data32F[2*i]-x,back.data32F[2*i+1]-y)<.9)
      pairs.push([x,y,forward.data32F[2*i],forward.data32F[2*i+1],edge])
  }
  for(const tolerance of [5,2.5,1.5]){
    const move=similarity(pairs)
    if(!move)return
    pairs=pairs.filter(p=>{
      const [x,y]=move(p)
      return Math.hypot(x-p[2],y-p[3])<tolerance
    })
  }
  const edges=[0,1,2,3].filter(i=>pairs.filter(p=>p[4]===i).length>=5)
  if(pairs.length<22||edges.length<3)return
  const move=similarity(pairs)
  if(move)return {corners:q.map(move),inliers:pairs.length}
}

function createRimTracker(cv,roi,options,pose) {
  const original=validateQuad(roi,options.camera?.bounds), frames=[]
  const counts={flow:0,reference:0,absent:0,referenceSearches:0}
  const xs=original.map(p=>p[0]),ys=original.map(p=>p[1])
  const left=Math.max(0,Math.floor(Math.min(...xs))),top=Math.max(0,Math.floor(Math.min(...ys)))
  const width=Math.min(W,Math.ceil(Math.max(...xs)))-left
  const height=Math.min(H,Math.ceil(Math.max(...ys)))-top
  let previous,base,initial,prior,segment=0

  function recover(image,own) {
    // On return, require one distinct global match. Two equally good copies
    // are ambiguous. No position is filled during the gap.
    counts.referenceSearches++
    const score=own(new cv.Mat())
    cv.matchTemplate(image,base,score,cv.TM_CCOEFF_NORMED)
    const a=score.data32F
    let best=-1
    for(let k=0;k<a.length;k++)if(a[k]>=.8&&(best<0||a[k]>a[best]))best=k
    if(best<0)return
    const x=best%score.cols,y=Math.floor(best/score.cols)
    for(let k=0;k<a.length;k++){
      if(a[k]<a[best]-.1)continue
      if(Math.abs(k%score.cols-x)>width*.35||Math.abs(Math.floor(k/score.cols)-y)>height*.35)return
    }
    return {corners:original.map(([u,v])=>[u+x-left,v+y-top]),inliers:0,correlation:a[best]}
  }

  function push(data) {
    if(data.length!==W*H)throw Error('Bad frame')
    const pool=[],own=m=>{pool.push(m);return m}
    const image=own(cv.matFromArray(H,W,cv.CV_8UC1,data))
    try{
      const i=frames.length
      if(!i){
        initial=signature(data,original)
        const crop=new Uint8Array(width*height)
        for(let y=0;y<height;y++)crop.set(data.subarray((y+top)*W+left,(y+top)*W+left+width),y*width)
        base=cv.matFromArray(height,width,cv.CV_8UC1,crop)
      }
      let match=i ? previous&&follow(cv,previous,image,frames[i-1].corners,own):{corners:original,inliers:0}
      let method=i?'rim-flow':'manual'
      function verify(candidate,continuous){
        if(!candidate)return
        try{validateQuad(candidate.corners.flat(),options.camera?.bounds)}catch{return}
        const now=signature(data,candidate.corners)
        const supported=now.filter((side,k)=>agrees(continuous?prior[k]:initial[k],side)).length
        if(supported<(continuous?2:3))return
        if(continuous&&!now.some((side,k)=>agrees(initial[k],side)))return
        candidate.supportedEdges=supported
        return now
      }
      let next=i?verify(match,true):initial
      if(!next){
        match=recover(image,own)
        next=verify(match,false)
        method='rim-reference'
      }
      const reacquired=Boolean(i&&next&&!frames[i-1].corners)
      if(reacquired)segment++
      const row=next?{...match,method,segment,reacquired,status:i?'estimated':'selected'}:
        {status:'absent',method:null,corners:null,segment:null,reacquired:false,inliers:0}
      if(options.dimensions)row.pose=next?pose(cv,row.corners,options.dimensions,options.camera,own):null
      if(i)counts[next?(method==='rim-flow'?'flow':'reference'):'absent']++
      previous?.delete()
      previous=next?image:null
      prior=next
      if(previous)pool.splice(pool.indexOf(image),1)
      frames.push(row)
      return row
    } finally {pool.reverse().forEach(m=>m.delete())}
  }
  return {frames,counts,push,close(){previous?.delete();base?.delete()}}
}
module.exports={validateQuad,createRimTracker}
