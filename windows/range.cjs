// The stretch of the video to work on, chosen in the app: MOV3D_RANGE="first-last", frames counted from 0, both
// included. null is the whole video.
module.exports=(text=process.env.MOV3D_RANGE)=>{
 if(!text)return null
 const m=/^(\d+)-(\d+)$/.exec(text),a=m&&+m[1],b=m&&+m[2]
 if(!m||b<=a)throw Error(require('./lang.cjs')('Trecho inválido: ','Invalid range: ')+text)
 return [a,b]
}
