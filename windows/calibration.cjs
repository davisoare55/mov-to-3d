const W = 480, H = 270

function calibration(aspect, focal35, k1 = 0, k2 = 0) {
  if (!(Number.isFinite(aspect) && aspect > 0)) throw Error('Invalid display aspect')
  if (focal35 != null && !(Number.isFinite(focal35) && focal35 >= 4 && focal35 <= 1200))
    throw Error('Focal length must be 4 to 1200 mm equivalent')
  if (![k1, k2].every(v => Number.isFinite(v) && Math.abs(v) <= 1)) throw Error('Invalid radial distortion')
  if ((k1 || k2) && focal35 == null) throw Error('Radial distortion requires a calibrated focal length')
  const width = Math.min(W, H * aspect), height = Math.min(H, W / aspect)
  const left = (W - width) / 2, top = (H - height) / 2
  const cx = W / 2, cy = H / 2, f = Math.max(width, height) * (focal35 ?? 32.4) / 36
  const bounds = [left, top, width, height]
  return {width:W, height:H, bounds, f, cx, cy, focal35: focal35 ?? 32.4,
    source: focal35 == null ? 'assumed' : '35mm-equivalent-long-side', distortion: {k1, k2}}
}

// The decoder scales to one raster. Recover the display aspect, then map
// the corrected tracking grid to that raster once for the entire take.
function makeNormalizer({width: W, height: H, bounds, f, cx, cy, distortion: {k1, k2}}, [SW, SH] = [480, 270]) {
  const [left, top, width, height] = bounds
  if (SW === W && SH === H && Math.abs(width - W) < 1e-6 && Math.abs(height - H) < 1e-6 && !k1 && !k2) return data => data
  const index = new Int32Array(W * H).fill(-1), fx = new Float32Array(W * H), fy = new Float32Array(W * H)
  for (let y = Math.ceil(top-.5); y+.5 < top+height; y++) for (let x = Math.ceil(left-.5); x+.5 < left+width; x++) {
    const dx = x + .5 - cx, dy = y + .5 - cy, r2 = (dx * dx + dy * dy) / (f * f)
    const radial = 1 + r2 * (k1 + r2 * k2)
    if (!(radial > 0 && 1 + 3 * k1 * r2 + 5 * k2 * r2 * r2 > 0))
      throw Error('Radial coefficients fold the image; verify the focal length and calibration')
    const u = (cx + dx * radial - left) * SW / width - .5
    const v = (cy + dy * radial - top) * SH / height - .5
    if (u < -0.5 || v < -0.5 || u > SW - .5 || v > SH - .5) continue
    const a = Math.min(SW - 2, Math.floor(Math.max(0, u))), b = Math.min(SH - 2, Math.floor(Math.max(0, v)))
    const p = y * W + x
    index[p] = b * SW + a
    fx[p] = Math.max(0, Math.min(1, u - a))
    fy[p] = Math.max(0, Math.min(1, v - b))
  }
  return data => {
    const channels = data.length / (SW * SH), result = Buffer.alloc(W * H * channels)
    for (let p = 0; p < index.length; p++) {
      if (index[p] < 0) continue
      const x = fx[p], y = fy[p]
      for (let c = 0; c < channels; c++) {
        const a = index[p] * channels + c, b = a + SW * channels
        const top = data[a] + x * (data[a + channels] - data[a])
        const bottom = data[b] + x * (data[b + channels] - data[b])
        result[p * channels + c] = top + y * (bottom - top)
      }
    }
    return result
  }
}

// The camera solver keeps the whole raster: portrait and square takes get the full 480 pixels
// on the long side. Poses do not depend on the raster, so results stay in calibration() units.
function cameraGrid([width, height], {focal35, distortion}) {
  return {width, height, bounds: [0, 0, width, height], f: Math.max(width, height) * focal35 / 36,
    cx: width / 2, cy: height / 2, distortion}
}

module.exports = {calibration, makeNormalizer, cameraGrid}
