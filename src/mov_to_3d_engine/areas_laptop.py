"""Six image anchors for an open laptop. Hidden corners are inferred."""
import cv2
import numpy as np


def fit(mask):
    """Return top, hinge and front pairs in pixels, or None for inadequate support."""
    if mask is None or mask.ndim != 2 or not mask.size:
        return None
    contours = cv2.findContours(mask.astype(np.uint8, copy=False), cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    if min(w, h) < 12 or cv2.contourArea(c) < max(250, .12*w*h):
        return None
    p = cv2.approxPolyDP(c, .015*max(w, h), True).reshape(-1, 2).astype(float)
    if len(p) < 4:
        return None

    def support(dx, dy):
        return p[np.argmax(p @ [dx, dy])]

    upper = support(-.65, -1)
    right = support(1, .24)
    bottom = support(.08, 1)
    # Broad views expose two long almost horizontal rims.
    far = support(.6, -1)
    front = np.array([support(-.6, 1), support(.6, 1)])
    if front[1, 0]-front[0, 0] > .36*w and far[0] - upper[0] > .63*w and abs(far[1]-upper[1]) < .18*h:
        top = np.array([upper, far])
        hinge = top + .72*(front-top)
        for i in range(2):
            nearby = p[np.linalg.norm(p-hinge[i], axis=1) < .23*h]
            if len(nearby) == 1 and nearby[0, 1] < front[i, 1] - .12*h:
                hinge[i] = nearby[0]
        return np.vstack((top, hinge, front))

    # Left oblique view. Follow the lower silhouette back from the near
    # hinge. A clipped edge cannot be used to measure the panel width.
    clipped = y+h >= mask.shape[0]-3
    if clipped and bottom[0] > x+.42*w:
        bottom = right + [-.76*w, .38*w]
    if right[0]-bottom[0] < .22*w:
        return None
    depth = right-bottom
    span = np.clip(.99*np.linalg.norm(depth), .43*w, .82*w)
    candidates = p[(p[:, 0] < bottom[0]-.08*w) & (p[:, 1] < bottom[1]-.06*h)]
    axis = np.array([.69, .724])
    if len(candidates):
        d = bottom-candidates
        lengths = np.linalg.norm(d, axis=1)
        slopes = d[:, 1]/d[:, 0]
        good = (slopes > .55) & (slopes < 1.65) & (lengths > .32*span)
        if good.any():
            # Prefer the exposed lower edge over notches made by hands.
            j = np.argmax(np.where(good, d[:, 0]-.55*d[:, 1], -np.inf))
            axis = d[j]/lengths[j]
            if candidates[j, 0] > 4 and .76*span < lengths[j] < 1.18*span:
                span = lengths[j]
    hinge = bottom-axis*span
    front = right-axis*span*.95
    lift = upper-hinge
    if upper[0] < 5 or lift[1] > -.31*span or abs(lift[0]) > .66*span:
        lift = np.array([-.32, -.89])*span
    return np.array([hinge+lift, bottom+lift*1.05, hinge, bottom, front, right])
