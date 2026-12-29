// What the app needs to show a video: size after rotation and pixel shape, then the real frame times.
// Usage: node probe.cjs video. Prints one JSON line for the size and, unless asked for size only, one for the times.
const path=require('node:path')
const {inspect}=require('./decoder.cjs'),{probe}=require('./after.cjs')
try{
 const input=path.resolve(process.argv[2]||''),{w,h}=inspect(input,['-frames:v','1'])
 console.log(JSON.stringify({w,h}))
 if(process.argv[3]!=='size'){const {fps,times}=probe(input);console.log(JSON.stringify({fps,times}))}
}catch(e){console.error(e.message);process.exitCode=1}
