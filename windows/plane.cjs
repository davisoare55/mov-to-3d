const {analyze,settings} = require('./video.cjs')
const fs = require('node:fs'), path = require('node:path')

// Compatibility for existing command-line planar callers.
async function main() {
  const [src,...roi] = process.argv.slice(2)
  if (!src || !process.env.MOV3D_OUTPUT) throw Error('Choose a local video and output')
  const input=path.resolve(src), out=path.resolve(process.env.MOV3D_OUTPUT)
  if (process.platform==='win32' && ![input,out].every(value=>/^[A-Za-z]:\\/.test(value)))
    throw Error('Choose a local drive')
  if (fs.existsSync(out)) throw Error('Output exists')
  if (!fs.statSync(input).isFile()) throw Error('Choose an existing local video file')
  const options=settings({...process.env,MOV3D_MODE:'planar',MOV3D_ROI:roi.join(' ')})
  const result=await analyze(await require('./cv.js'),input,options)
  fs.writeFileSync(out,JSON.stringify(result),{flag:'wx'})
}
main().catch(error=>{console.error(error.message);process.exitCode=1})
