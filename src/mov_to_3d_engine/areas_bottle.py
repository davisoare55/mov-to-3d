"""One closed surface of revolution per shot, with screen-space poses."""
import cv2
import numpy as np

_BINS = 40


def _measure(mask):
    # Keep disconnected neck and body when a hand covers the shoulder.
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    areas = [cv2.contourArea(c) for c in contours]
    if max(areas, default=0) < 16:
        return None
    threshold = max(areas) * .025
    p = np.concatenate([c.reshape(-1, 2) for c, a in zip(contours, areas)
                        if a >= threshold]).astype(float)
    _, axis = np.linalg.eigh(np.cov(p.T))
    angle = np.arctan2(*axis[:, -1])
    for step in range(2):
        s, c = np.sin(angle), np.cos(angle)
        x, y = p[:, 0]*c - p[:, 1]*s, p[:, 0]*s + p[:, 1]*c
        h = np.ptp(y)
        if h < 10:
            return None
        idx = np.minimum(((y-y.min()) * (_BINS/h)).astype(int), _BINS-1)
        lo, hi = np.full(_BINS, np.inf), np.full(_BINS, -np.inf)
        np.minimum.at(lo, idx, x)
        np.maximum.at(hi, idx, x)
        width = hi-lo
        good = width > .025*h
        if good.sum() < 10 or np.percentile(width[good], 90) > .61*h:
            return None
        mid = (hi[good]+lo[good])/2
        if not step:
            t = ((np.flatnonzero(good)+.5)/_BINS-.5)*h
            i, j = np.where(t[:, None]-t > .3*h)
            if len(i):
                angle += np.clip(np.median((mid[i]-mid[j])/(t[i]-t[j])), -.22, .22)
    width[~good] = 0
    # A missing end should not be mistaken for a narrow cap.
    neck, base = (np.percentile(w, 75) for w in (width[:14], width[-14:]))
    if min(neck, base) <= 0:
        return None
    if neck > base:
        width = width[::-1]
        angle += np.pi
    u, v = np.median(mid), y.min()+h/2
    return (u*c + v*s, v*c - u*s, h, angle), width/h


def fit(masks, fps=30):
    """Return xyz vertices, zero-based faces and (cx, cy, height, angle) or None."""
    rows = [_measure(mask) for mask in masks]
    valid = [row[1] for row in rows if row is not None]
    if not valid:
        return np.empty((0, 3)), [], [None]*len(rows)
    complete = [w for w in valid if np.count_nonzero(w) >= .9*_BINS
                and np.median(w[:10]) < .85*np.median(w[-15:-5])]
    widths = np.array(complete or valid)
    profile = np.array([np.median(col[col > 0]) if col.any() else np.nan
                        for col in widths.T])
    known = np.flatnonzero(np.isfinite(profile))
    profile = np.interp(np.arange(_BINS), known, profile[known])
    radius = np.convolve(np.pad(profile, 1, mode='edge'), [.125, .25, .125], 'valid')
    n = 12
    phase = np.arange(n)*2*np.pi/n
    keep = np.array([0,2,5,8,11,14,18,25,33,37,39])
    r = radius[keep, None]
    y = np.linspace(-.5, .5, _BINS)[keep, None]
    verts = np.stack((r*np.cos(phase), np.broadcast_to(y, (len(keep), n)),
                      r*np.sin(phase)), axis=-1).reshape(-1, 3)
    faces = []
    for k in range(0, len(verts)-n, n):
        for i in range(n):
            a, b = k+i, k+(i+1)%n
            faces.append((a, a+n, b+n, b))
    for i in range(1, n-1):
        faces.append((0, i, i+1))
        end = len(verts)-n
        faces.append((end, end+i+1, end+i))
    poses = []
    last = None
    previous = None
    for i,row in enumerate(rows):
        if row is None:
            poses.append(None)
            continue
        (cx, cy, h, angle), _ = row
        # A short partial occlusion may swap the thin and wide ends.
        # Keep the directed axis only for a nearby, similarly sized return.
        if previous is not None and i > previous+1:
            x0,y0,h0,_ = poses[previous]
            if (i-previous-1 > .3*fps or abs(np.cos(angle-last)) < .8
                    or np.hypot(cx-x0,cy-y0) > .65*max(h,h0)
                    or min(h,h0) < .55*max(h,h0)):
                last = None
        previous = i
        if last is None:
            angle = np.arctan2(np.sin(angle), np.cos(angle))
        else:
            angle += np.pi*round((last-angle)/np.pi)
        last = angle
        poses.append(tuple(map(float, (cx, cy, h, angle))))
    return verts, faces, poses
