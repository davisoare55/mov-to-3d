// The language of what reaches the screen or the exported files, set by the app: MOV3D_LANG=en or pt.
// Without it everything is in Portuguese. Use: L('português','English').
module.exports=(pt,en)=>process.env.MOV3D_LANG==='en'?en:pt
