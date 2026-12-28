// Marker layout in plate units. Pose is camera-relative.
function plate(cv,rgb,stride){
 const sums=Array.from({length:4},()=>[0,0,0])
 for(let i=0;i<129600;i++){
  const r=rgb[i*stride],g=rgb[i*stride+1],b=rgb[i*stride+2]
  const j=r>175&&g>175&&b<95?0:g>175&&r<95&&b<95?1:r>175&&b>175&&g<95?2:b>175&&g>175&&r<95?3:-1
  if(j<0)continue
  sums[j][0]+=i%480;sums[j][1]+=Math.floor(i/480);sums[j][2]++
 }
 const observed=sums.map(([x,y,n])=>n>=30&&n<500?[x/n,y/n]:null)
 const missing={observed,estimated:null,status:'absent'}
 if(observed.includes(null))return missing
 const mats=[]
 function mat(...a){const m=a.length?cv.matFromArray(...a):new cv.Mat();mats.push(m);return m}
 try{
  const layout=[-.8,-.5,0,.8,-.5,0,.8,.5,0,-.8,.5,0]
  const r=mat(),t=mat(),rot=mat()
  if(!cv.solvePnP(mat(4,1,cv.CV_64FC3,layout),mat(4,1,cv.CV_64FC2,observed.flat()),mat(3,3,cv.CV_64F,[432,0,240,0,432,135,0,0,1]),mat(),r,t))return missing
  cv.Rodrigues(r,rot)
  const R=Array.from(rot.data64F),T=Array.from(t.data64F)
  const error=Math.max(...observed.map(([u,v],i)=>{
   const [x,y,z]=T.map((a,k)=>a+R[3*k]*layout[3*i]+R[3*k+1]*layout[3*i+1])
   return z<=0?Infinity:Math.hypot(432*x/z+240-u,432*y/z+135-v)
  }))
  return error<2?{observed,estimated:{R,t:T},status:'estimated'}:missing
 }finally{mats.forEach(m=>m.delete())}
}
if(typeof module!=='undefined')module.exports=plate
