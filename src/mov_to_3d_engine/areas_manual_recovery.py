"""Image evidence for marks that have neither a detector nor a persistent mask."""
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np


@dataclass
class Evidence:
    # Actual matched feature observations, not values projected through the homography.
    tracks: np.ndarray
    position: np.ndarray
    states: list[str]
    report: dict


class ManualRecovery:
    def __init__(self, frames, scale, cuts):
        self.frames = frames
        self.cuts = np.searchsorted(cuts, np.arange(len(frames)), side="right")
        self.resize = min(1., 760 / max(frames[0].shape[:2]))
        self.scale = float(scale) * self.resize
        self.gray = lru_cache(4)(self._gray)
        self.features = lru_cache(24)(self._features)
        self.sift = cv2.SIFT_create(1600, contrastThreshold=.012)
        self.matcher = cv2.BFMatcher()

    def to_image(self, points):
        return (np.asarray(points, float) + .5) * self.scale - .5

    def to_video(self, points):
        return (points + .5) / self.scale - .5

    def _gray(self, frame):
        image = self.frames[frame]
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if self.resize < 1:
            image = cv2.resize(image, None, fx=self.resize, fy=self.resize, interpolation=cv2.INTER_AREA)
        return image

    def _features(self, frame):
        keys, desc = self.sift.detectAndCompute(self.gray(frame), None)
        return np.float32([key.pt for key in keys]).reshape(-1, 2), desc

    def _patch(self, frame, box):
        h, w = self.gray(frame).shape
        x, y, dx, dy = box
        start = np.maximum(0, np.floor(self.to_image([x, y])).astype(int))
        end = np.minimum([w, h], np.ceil(self.to_image([x+dx, y+dy])).astype(int))
        x, y = start
        u, v = end
        return (int(x), int(y), int(u-x), int(v-y))

    def _reference(self, frame, box):
        x, y, w, h = box
        if min(w, h) < 24:
            return np.empty((0, 2), np.float32), None
        gray = self.gray(frame)
        left, top = max(0, x-24), max(0, y-24)
        crop = gray[top:y+h+24, left:x+w+24]
        mask = np.zeros(crop.shape, np.uint8)
        mask[y-top:y+h-top, x-left:x+w-left] = 255
        # Compute reference features at the mark so a small target has its own feature budget.
        keys, desc = self.sift.detectAndCompute(crop, mask)
        points = np.float32([key.pt for key in keys]).reshape(-1, 2) + np.float32([left, top])
        if desc is None:
            return points, None
        cell = np.clip(((points-[x,y])/[w,h]*4).astype(int),0,3)
        order = np.argsort([-key.response for key in keys], kind="stable")
        counts, chosen = np.zeros((4,4), int), []
        for j in order:
            row, column = cell[j]
            if counts[row,column] < 12:
                counts[row,column] += 1
                chosen.append(j)
        return points[chosen], desc[chosen]

    @staticmethod
    def _project(matrix, points):
        return cv2.perspectiveTransform(np.asarray(points, np.float32).reshape(1, -1, 2), matrix)[0]

    @staticmethod
    def _ncc(a, b):
        if min(a.std(), b.std()) < 6:
            return -1.
        return float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0])

    def _fit(self, reference, image, box, point, points, ids, seen):
        if len(ids) < 10:
            return None
        real = (seen >= 2).all(1) & (seen < [image.shape[1]-2, image.shape[0]-2]).all(1)
        ids, seen = ids[real], seen[real]
        if len(ids) < 10:
            return None
        x, y, w, h = box
        H, good = cv2.findHomography(points[ids], seen, cv2.RANSAC, 1.75)
        if H is None or not np.isfinite(H).all():
            return None
        keep = good.ravel() != 0
        if keep.sum() < max(9, .62 * len(ids)):
            return None
        ids, seen = ids[keep], seen[keep]
        if not (np.ptp(points[ids], axis=0) >= [.34*w, .34*h]).all():
            return None
        corners = np.float32([[x,y],[x+w,y],[x+w,y+h],[x,y+h]])
        quad = self._project(H, corners)
        if not np.isfinite(quad).all() or not cv2.isContourConvex(quad):
            return None
        area = cv2.contourArea(quad, oriented=True) / (w*h)
        if not .15 < area < 6:
            return None
        warp = H @ np.array([[1,0,x],[0,1,y],[0,0,1]], float)
        cropped = cv2.warpPerspective(image, warp, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        # Check independent image patches, not the keypoints used to fit the transform.
        patch = reference[y:y+h, x:x+w]
        if point is not None:
            where = tuple(np.float32(point - [x, y]))
            if min(where[0], where[1], w-where[0], h-where[1]) < 6:
                return None
            p, q = (cv2.getRectSubPix(v, (13, 13), where) for v in (patch, cropped))
            if self._ncc(p, q) < .77:
                return None
        # Small separated patches let a narrow occluder spoil its own part,
        # while the remaining patches must still cover distinct parts of the surface.
        grid = 5 if min(w,h) >= 60 else 3
        margin_x, margin_y = max(1,w//(6*grid)), max(1,h//(6*grid))
        X, Y = np.linspace(0,w,grid+1,dtype=int), np.linspace(0,h,grid+1,dtype=int)
        checks = []
        for a,b in zip(Y[:-1],Y[1:]):
            for c,d in zip(X[:-1],X[1:]):
                tile = np.s_[a+margin_y:b-margin_y, c+margin_x:d-margin_x]
                checks.append(self._ncc(patch[tile], cropped[tile]))
        agreeing = [j for j, score in enumerate(checks) if score >= .68]
        count = max(4, int(np.ceil(.44 * grid**2)))
        span = grid//2 + 1
        if len(agreeing) < count or len({j//grid for j in agreeing}) < span or len({j%grid for j in agreeing}) < span:
            return None
        return H, ids, seen

    @staticmethod
    def _flow(before, image, points):
        p = points.reshape(-1, 1, 2)
        lk = dict(winSize=(17,17), maxLevel=2)
        q, ok, _ = cv2.calcOpticalFlowPyrLK(before, image, p, None, **lk)
        back, rev, _ = cv2.calcOpticalFlowPyrLK(image, before, q, None, **lk)
        valid = ok.ravel().astype(bool) & rev.ravel().astype(bool)
        valid &= np.linalg.norm((back-p)[:,0], axis=1) <= .7
        return q[:,0], valid

    def _match(self, desc, frame):
        current, descriptors = self.features(frame)
        if desc is None or descriptors is None or min(len(desc), len(descriptors)) < 10:
            return np.empty(0, int), np.empty((0, 2), np.float32)
        def exclusive(a, b):
            return {p.queryIdx:p.trainIdx for p, q in self.matcher.knnMatch(a,b,k=2)
                    if p.distance < .73*q.distance}
        go = exclusive(desc, descriptors)
        back = exclusive(descriptors, desc)
        ids = np.array([j for j,k in go.items() if back.get(k)==j], int)
        return ids, current[[go[j] for j in ids]]

    def _track(self, frame, box, point=None, left=None, right=None):
        n = len(self.frames)
        box = self._patch(frame, box)
        reference = self.gray(frame)
        source, desc = self._reference(frame, box)
        O = np.full((len(source), n, 2), np.nan, np.float32)
        O[:, frame] = source
        xy = np.full((n, 2), np.nan)
        states = ["ausente"] * n
        states[frame] = "marcada"
        if point is not None:
            point = self.to_image(point)
            xy[frame] = point
        own = np.flatnonzero(self.cuts == self.cuts[frame])
        left = own[0] if left is None else max(left, own[0])
        right = own[-1] if right is None else min(right, own[-1])
        events, holes = [], 0
        if len(source) >= 10:
            for direction, bound in ((1,right),(-1,left)):
                ids, positions, before = np.arange(len(source)), source, reference
                missing = False
                for f in range(frame+direction, bound+direction, direction):
                    gray = self.gray(f)
                    fit = None
                    if len(ids) >= 10:
                        seen, valid = self._flow(before, gray, positions)
                        fit = self._fit(reference, gray, box, point, source, ids[valid], seen[valid])
                    if fit is None:
                        found, seen = self._match(desc, f)
                        fit = self._fit(reference, gray, box, point, source, found, seen)
                    if fit is None:
                        if not missing:
                            holes += 1
                        missing = True
                        ids = ids[:0]
                        continue
                    H, ids, positions = fit
                    O[ids, f] = positions
                    before = gray
                    if point is not None:
                        xy[f] = self._project(H, point)[0]
                    states[f] = "recuperada" if missing else ("textura" if point is not None else "medida")
                    if missing:
                        events.append(dict(estado="aceita", retorno=f, referencia=frame,
                                           metodo="textura_marcada", pontos=len(ids)))
                    missing = False
        return Evidence(self.to_video(O), self.to_video(xy), states,
                        dict(lacunas=holes, ligadas=len(events), eventos=events, metodo="textura_marcada"))

    def surface(self, frame, box):
        return self._track(frame, box)

    def point(self, anchors):
        anchors = sorted({int(f): (x, y) for f, x, y in anchors}.items())
        n = len(self.frames)
        states = ["ausente"] * n
        xy = np.full((n, 2), np.nan)
        events, holes = [], 0
        radius = max(29 / self.scale, .065 * max(self.frames[0].shape[:2]) * self.resize / self.scale)
        for j, (frame, (x, y)) in enumerate(anchors):
            left = None if j == 0 else (frame+anchors[j-1][0])//2+1
            right = None if j+1 == len(anchors) else (frame+anchors[j+1][0])//2
            result = self._track(frame, (x-radius,y-radius,2*radius,2*radius), [x,y], left, right)
            for f in np.flatnonzero(np.isfinite(result.position[:,0])):
                xy[f], states[f] = result.position[f], result.states[f]
            holes += result.report["lacunas"]
            events.extend(result.report["eventos"])
        return Evidence(np.empty((0, n, 2)), xy, states,
                        dict(lacunas=holes, ligadas=len(events), eventos=sorted(events,key=lambda x:x["retorno"]),
                             metodo="textura_marcada"))
