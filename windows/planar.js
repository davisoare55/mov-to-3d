// Match each frame to the selected patch, including after complete loss.
async function trackPlane(cv,count,read,roi){
 if(!Array.isArray(roi)||roi.length!==4||!roi.every(Number.isFinite))throw Error('Invalid selection')
 const [x,y,w,h]=roi
 if(x<0||y<0||w<48||h<48||x+w>480||y+h>270)throw Error('Invalid selection')
 const corners=[[x,y],[x+w,y],[x+w,y+h],[x,y+h]]
 const orb=new cv.ORB(),matcher=new cv.BFMatcher(cv.NORM_HAMMING,false)
 const first=new cv.KeyPointVector(),desc=new cv.Mat(),frames=[]
 try{
 orb.setMaxFeatures(1100)
 for(let i=0;i<count;i++){
  const pool=[],own=v=>{pool.push(v);return v}
  try{
   const data=await read(i)
  if(data===undefined && count===Infinity)break
   if(data.length!==129600)throw Error('Bad frame')
   const image=own(cv.matFromArray(270,480,cv.CV_8UC1,data))
   const mask=own(new cv.Mat())
   if(!i){
    mask.create(270,480,cv.CV_8UC1);mask.data.fill(0)
    for(let line=y+10;line<y+h-10;line++)mask.data.fill(255,line*480+x+10,line*480+x+w-10)
    orb.detectAndCompute(image,mask,first,desc)
    if(first.size()<16)throw Error('Insufficient texture')
    frames.push({status:'selected',corners,features:first.size()});continue
   }
   const kp=own(new cv.KeyPointVector()),d=own(new cv.Mat())
   orb.detectAndCompute(image,mask,kp,d)
   const row={status:'absent',matches:0,inliers:0,corners:null}
   frames.push(row)
   if(kp.size()<2)continue
   const matches=own(new cv.DMatchVectorVector())
   matcher.knnMatch(desc,d,matches,2)
   const seen=new Set(),a=[],b=[]
   for(let k=0;k<matches.size();k++){
    const pair=matches.get(k)
    try{
     if(pair.size()<2)continue
     const m=pair.get(0)
     if(m.distance>=.76*pair.get(1).distance||seen.has(m.trainIdx))continue
     seen.add(m.trainIdx)
     const p=first.get(m.queryIdx).pt,q=kp.get(m.trainIdx).pt
     a.push(p.x,p.y);b.push(q.x,q.y)
    }finally{pair.delete()}
   }
   row.matches=a.length/2
   if(row.matches<12)continue
   const pts=v=>own(cv.matFromArray(v.length/2,1,cv.CV_32FC2,v))
   const ok=own(new cv.Mat()),H=own(cv.findHomography(pts(a),pts(b),cv.RANSAC,2.5,ok))
   if(H.empty())continue
   row.inliers=ok.data.reduce((s,v)=>s+Number(v!==0),0)
   if(row.inliers<10||row.inliers<.45*row.matches)continue
   const t=Array.from(H.data64F)
   const projected=corners.map(([u,v])=>[0,3].map(j=>(t[j]*u+t[j+1]*v+t[j+2])/(t[6]*u+t[7]*v+t[8])))
   if(!projected.every(([u,v],j)=>{
    const [s,l]=projected[(j+1)%4],[q,r]=projected[(j+2)%4]
    const area=(s-u)*(r-v)-(l-v)*(q-u)
    return area>w*h*.15&&area<w*h*5
   }))continue
   Object.assign(row,{status:'estimated',corners:projected,H:t})
  }finally{pool.reverse().forEach(m=>m.delete())}
 }
 return {roi,width:480,height:270,frames}
 }finally{first.delete();desc.delete();orb.delete();matcher.delete()}
}
if(typeof module!=='undefined')module.exports=trackPlane
