const W = 480, H = 270

function project(H, [x, y]) {
  const z = H[6] * x + H[7] * y + H[8]
  return [(H[0] * x + H[1] * y + H[2]) / z, (H[3] * x + H[4] * y + H[5]) / z]
}

function validateRoi(roi, bounds = [0, 0, W, H]) {
  if (!Array.isArray(roi) || roi.length !== 4 || !roi.every(Number.isInteger)) throw Error('Invalid target rectangle')
  const [x, y, w, h] = roi, [left, top, width, height] = bounds
  if (x < left - .5 || y < top - .5 || w < 48 || h < 48 || x + w > left + width + .5 || y + h > top + height + .5)
    throw Error('Target rectangle must be at least 48 by 48 and within the active picture')
  return roi
}

// Correlate nine independent parts of the original image after applying the
// candidate transform. Require wide support so a few matching edges cannot
// inherit an occluded target's identity.
function referenceTiles(image, [x, y, w, h]) {
  const tiles = []
  for (let j = 0; j < 3; j++) for (let i = 0; i < 3; i++) {
    const points = [], values = []
    for (let v = 1; v <= 7; v++) for (let u = 1; u <= 7; u++) {
      const px = x + Math.floor((i + u/8) * w / 3)
      const py = y + Math.floor((j + v/8) * h / 3)
      points.push([px, py])
      values.push(image[py * W + px])
    }
    const mean = values.reduce((sum, v) => sum + v, 0) / values.length
    const norm = Math.hypot(...values.map(v => v - mean))
    if (norm > 42) tiles.push({points, normalized: values.map(v => (v - mean) / norm)})
  }
  return tiles
}

function appearance(tiles, image, transform) {
  let agree = 0
  for (const {points, normalized} of tiles) {
    const samples = []
    for (const p of points) {
      const [u,v] = project(transform,p), x = Math.floor(u), y = Math.floor(v)
      if (!(x >= 0 && y >= 0 && x < W-1 && y < H-1)) break
      const i = y*W+x, dx = u-x, dy = v-y
      const a = image[i] + dx*(image[i+1]-image[i]), b = image[i+W] + dx*(image[i+W+1]-image[i+W])
      samples.push(a + dy*(b-a))
    }
    if (samples.length !== points.length) continue
    const mean = samples.reduce((sum,v)=>sum+v,0) / samples.length
    const norm = Math.hypot(...samples.map(v=>v-mean))
    const score = norm > 36 ? samples.reduce((sum,v,i)=>sum+(v-mean)*normalized[i],0)/norm : 0
    if (score >= .55) agree++
  }
  return agree
}

function planePose(cv, corners, dimensions, camera, own) {
  const [w, h] = dimensions
  const {f,cx,cy} = camera
  const points = [[-w/2,-h/2],[w/2,-h/2],[w/2,h/2],[-w/2,h/2]]
  const world = own(cv.matFromArray(4,1,cv.CV_32FC3,points.flatMap(([x,y])=>[x,y,0])))
  const image = own(cv.matFromArray(4,1,cv.CV_32FC2,corners.flat()))
  const K = own(cv.matFromArray(3,3,cv.CV_64F,[f,0,cx,0,f,cy,0,0,1]))
  const r = own(new cv.Mat()), t = own(new cv.Mat()), dist = own(new cv.Mat()), rot = own(new cv.Mat())
  const solved=method=>cv.solvePnP(world,image,K,dist,r,t,false,method)
    && r.data64F.length===3 && t.data64F.length===3
    && r.data64F.every(Number.isFinite) && t.data64F.every(Number.isFinite)
  // IPPE can return success and NaNs for a perfectly front-facing rectangle.
  // The alternative must pass the same depth and corner reprojection tests.
  if (!solved(cv.SOLVEPNP_IPPE) && !solved(cv.SOLVEPNP_ITERATIVE)) return null
  cv.Rodrigues(r,rot)
  const R = Array.from(rot.data64F), translation = Array.from(t.data64F)
  const error = points.map(([x,y], i)=>{
    const z=R[6]*x+R[7]*y+translation[2]
    if (!(z > 0)) return Infinity
    return Math.hypot(f*(R[0]*x+R[1]*y+translation[0])/z+cx-corners[i][0],
      f*(R[3]*x+R[4]*y+translation[1])/z+cy-corners[i][1])
  })
  if (!(Math.max(...error) <= 4)) return null
  return {R, translation, reprojectionPx: Math.hypot(...error)/2, units: 'mm', from:'target', to:'camera'}
}

function createPlaneTracker(cv, roi, options = {}) {
  if (roi?.length===8) return require('./rim.cjs').createRimTracker(cv,roi,options,planePose)
  const [x,y,w,h] = validateRoi(roi, options.camera?.bounds)
  const corners = [[x,y],[x+w,y],[x+w,y+h],[x,y+h]]
  const orb = new cv.ORB(), matcher = new cv.BFMatcher(cv.NORM_HAMMING,false)
  const first = new cv.KeyPointVector(), desc = new cv.Mat()
  const frames = [], counts = {flow:0, reference:0, absent:0, referenceSearches:0}
  let tiles, previous, anchors, positions, segment = 0
  orb.setMaxFeatures(1100)

  function distribute(a,b) {
    const grid=new Set(), keptA=[], keptB=[]
    for(const [j,p] of a.entries()){
      const tile=Math.floor((p[0]-x)*12/w)+12*Math.floor((p[1]-y)*8/h)
      if(grid.has(tile))continue
      grid.add(tile);keptA.push(p);keptB.push(b[j])
    }
    return [keptA,keptB]
  }

  function push(data) {
    if (data.length !== W * H) throw Error('Bad frame')
    const i = frames.length, pool = []
    const own = obj => {pool.push(obj);return obj}
    const image = own(cv.matFromArray(H,W,cv.CV_8UC1,data))
    const mat = coords => own(cv.matFromArray(coords.length,1,cv.CV_32FC2,coords.flat()))
    const addPose = row => {
      if (options.dimensions) row.pose = row.corners ? planePose(cv,row.corners,options.dimensions,options.camera,own) : null
      return row
    }
    const commit = (row,a,b) => {
      previous?.delete()
      previous = b ? image : null
      if (b) pool.splice(pool.indexOf(image),1)
      const distributed = b ? distribute(a,b) : [null,null]
      anchors = distributed[0]
      positions = distributed[1]
      const reacquired = Boolean(i && b && !frames[i-1].corners)
      if (reacquired) segment++
      frames.push(addPose({...row, segment: b ? segment : null, reacquired}))
      return frames[i]
    }
    const fit = (a,b,independent = false) => {
      const matches = a.length
      if (matches < 12) return null
      const ok = own(new cv.Mat()), homography = own(cv.findHomography(mat(a),mat(b),cv.RANSAC,2.5,ok))
      if (homography.empty()) return null
      const aIn = a.filter((_,j)=>ok.data[j]), bIn = b.filter((_,j)=>ok.data[j])
      if (aIn.length < 10 || aIn.length < .45 * matches) return null
      const range = axis => Math.max(...aIn.map(p=>p[axis])) - Math.min(...aIn.map(p=>p[axis]))
      if (range(0) < w*.36 || range(1) < h*.36) return null
      const H = Array.from(homography.data64F), projected = corners.map(p=>project(H,p))
      if (!projected.every(([u,v],j)=>{
        const [s,l]=projected[(j+1)%4], [q,r]=projected[(j+2)%4]
        const area=(s-u)*(r-v)-(l-v)*(q-u)
        return area>w*h*.12 && area<w*h*5
      })) return null
      const referenceTiles = appearance(tiles,data,H)
      const required=Math.max(3,Math.ceil(tiles.length * (independent&&aIn.length>=22 ? .33 : .48)))
      if (referenceTiles < required) return null
      return {a:aIn,b:bIn,row:{status:'estimated',matches,inliers:aIn.length,corners:projected,H,referenceTiles}}
    }
    try {
      const mask = own(new cv.Mat())
      if (!i) {
        mask.create(H,W,cv.CV_8UC1)
        mask.data.fill(0)
        for (let line=y+8;line<y+h-8;line++) mask.data.fill(255,line*W+x+8,line*W+x+w-8)
        orb.detectAndCompute(image,mask,first,desc)
        tiles = referenceTiles(data,roi)
        if (first.size()<16 || tiles.length<3) throw Error('Insufficient target texture or target outside the active picture')
        const initial = Array.from({length:first.size()},(_,j)=>{const p=first.get(j).pt;return [p.x,p.y]})
        return commit({status:'selected',corners,features:first.size(),method:'selection'},initial,initial)
      }
      let flow
      if (previous && positions.length >= 12) {
        const start=mat(positions), end=own(new cv.Mat()), back=own(new cv.Mat())
        const ok=own(new cv.Mat()), reverse=own(new cv.Mat()), err=own(new cv.Mat())
        cv.calcOpticalFlowPyrLK(previous,image,start,end,ok,err)
        cv.calcOpticalFlowPyrLK(image,previous,end,back,reverse,err)
        const a=[],b=[]
        positions.forEach(([x,y],j)=>{
          if (!ok.data[j] || !reverse.data[j] || Math.hypot(back.data32F[j*2]-x,back.data32F[j*2+1]-y)>.8) return
          a.push(anchors[j]);b.push([end.data32F[j*2],end.data32F[j*2+1]])
        })
        flow=fit(a,b)
      }
      const refresh=options.referenceInterval ?? 8
      if (flow && i%refresh!==0 && flow.a.length>=18) {
        counts.flow++
        return commit({...flow.row,method:'flow+appearance'},flow.a,flow.b)
      }

      counts.referenceSearches++
      const kp=own(new cv.KeyPointVector()), d=own(new cv.Mat())
      orb.detectAndCompute(image,mask,kp,d)
      const matches=own(new cv.DMatchVectorVector()), candidates=[]
      if (kp.size()>=2) {
        matcher.knnMatch(desc,d,matches,2)
        for (let j=0;j<matches.size();j++) {
          const pair=matches.get(j)
          try {
            if(pair.size()<2)continue
            const best=pair.get(0), alternate=pair.get(1)
            if(best.distance<.76*alternate.distance && best.distance<64) candidates.push(best)
          } finally {pair.delete()}
        }
      }
      const seen=new Set(),a=[],b=[]
      for (const match of candidates.sort((p,q)=>p.distance-q.distance)) {
        if (seen.has(match.trainIdx)) continue
        seen.add(match.trainIdx)
        const p=first.get(match.queryIdx).pt,q=kp.get(match.trainIdx).pt
        a.push([p.x,p.y]);b.push([q.x,q.y])
      }
      const reference=fit(a,b,true)
      if (reference && flow) {
        const disagreement=Math.max(...reference.row.corners.map(([u,v],j)=>Math.hypot(u-flow.row.corners[j][0],v-flow.row.corners[j][1])))
        if (disagreement <= 4) {
          // Fit a single transform to the independently verified tracks.
          const tracks=new Map(reference.a.map((p,j)=>[p.join(','),{p,q:reference.b[j]}]))
          flow.a.forEach((p,j)=>{
            const key=p.join(','), point=tracks.get(key), q=flow.b[j]
            if(point)point.q=[(point.q[0]+q[0])/2,(point.q[1]+q[1])/2]
            else tracks.set(key,{p,q})
          })
          const pairs=[...tracks.values()]
          const combined=fit(pairs.map(j=>j.p),pairs.map(j=>j.q),true)
          counts.reference++
          if(combined)return commit({...combined.row,method:'flow+appearance+reference'},combined.a,combined.b)
          return commit({...reference.row,method:'reference+appearance'},reference.a,reference.b)
        }
      }
      if (reference && (!flow || reference.row.referenceTiles>=flow.row.referenceTiles+2)) {
        counts.reference++
        return commit({...reference.row,method:'reference+appearance'},reference.a,reference.b)
      }
      if (flow && !reference) {
        counts.flow++
        return commit({...flow.row,method:'flow+appearance'},flow.a,flow.b)
      }
      counts.absent++
      return commit({status:'absent',matches:a.length,inliers:0,corners:null,method:reference && flow?'disagreement':null},null,null)
    } finally {pool.reverse().forEach(m=>m.delete())}
  }

  return {push,frames,counts,close(){previous?.delete();first.delete();desc.delete();orb.delete();matcher.delete()}}
}

async function trackPlane(cv,count,read,roi,options){
  const tracker=createPlaneTracker(cv,roi,options)
  try {
    for (let i=0;i<count;i++) {
      const data = await read(i)
      if (data===undefined && count===Infinity) break
      tracker.push(data)
    }
    return {roi,width:W,height:H,frames:tracker.frames,evidence:tracker.counts}
  } finally {tracker.close()}
}

if(typeof module!=='undefined')module.exports=Object.assign(trackPlane,{createPlaneTracker,validateRoi,planePose})
