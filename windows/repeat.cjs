// Repeated frames: a video converted from a lower rate shows some pictures twice. Nothing moves between them, so
// nothing that is measured may move either. Compression changes a repeated picture a little; a real motion, however
// small the thing that moves, changes some small area much more.
const CELL=16,MEAN=.3,WORST=2.5
// a, b: pictures of W x H pixels, any number of bytes per pixel.
function same(a,b,[W,H]){
 const n=a.length/(W*H),across=Math.ceil(W/CELL),sums=new Float64Array(across*Math.ceil(H/CELL)),count=new Uint32Array(sums.length)
 let all=0
 for(let y=0,i=0;y<H;y++){
  const row=(y/CELL|0)*across
  for(let x=0;x<W;x++){
   const c=row+(x/CELL|0)
   for(let k=0;k<n;k++,i++){const d=Math.abs(a[i]-b[i]);sums[c]+=d;all+=d}
   count[c]+=n
  }
  if(all>MEAN*a.length)return false
 }
 return sums.every((s,c)=>s<=WORST*count[c])
}
// Feed the pictures in order: returns the number of the frame that each one repeats, or its own number.
// Always against the first of the run, so that a very slow motion is never taken for a picture standing still.
function repeats(size){
 let first,at=-1,i=-1
 return picture=>{
  i++
  if(first&&first.length===picture.length&&same(first,picture,size))return at
  first=Uint8Array.from(picture);at=i
  return i
 }
}
module.exports={same,repeats}
