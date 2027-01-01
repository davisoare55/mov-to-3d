"""Turns a tracking result into small per-frame geometry for the web viewer. Nothing is measured here."""
import json
from pathlib import Path
import sys

import numpy as np

from . import engine

HAND = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13),
        (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
ABSENT = ("ausente", "incerta", "incerto", "perdida", "perdido")
MEASURED = ("medida", "marcada", "textura", "detectada", "recuperada")
CODES = dict(medida="m", textura="t", marcada="k", recuperada="r", detectada="d", estimada="e")
LIMBS = dict(Hand=range(15, 23), Foot=range(27, 33))


def covered(name, points, box):
    """Same rule as the Mac app: a loose limb that the body mesh already shows is not drawn twice."""
    x0, y0, x1, y1 = box[1:5]
    inside = lambda p: len(p) == 2 and x0 <= p[0] <= x1 and y0 <= p[1] <= y1
    if name.startswith("Arm_"):
        return any(inside([a + t * (b - a) for a, b in zip(points[j], points[j + 2])])
                   for j in range(11, 15) for t in (0, .25, .5, .75, 1) if j + 2 < len(points))
    return any(inside(points[j]) for j in LIMBS.get(name.split("_")[0], ()) if j < len(points))


class View:
    """Every area as triangles, lines or points in camera space, in the units of the solved scene."""

    def __init__(self, result):
        sys.path.insert(0, str(engine.ROOT / "src/mov_to_3d_engine"))
        try:
            from areas_place import physical_rigid_pose, place
            from areas_quality import audit
        finally:
            sys.path.pop(0)
        result = Path(result)
        raw = engine.load_result(result)
        data = place(raw)
        self.n, world = data["quadros"], data.get("mundo")
        if not world:
            raise ValueError("This result has no solved camera path")
        self.zoom = np.asarray(world["focal_px"], float) / data["focal_px"]
        self.parts, self.body, self.shots, self.audit = [], None, world["tomada"], audit
        body = data["areas"].get("Corpo") or {}
        if info := body.get("mhr"):
            path = result.with_name(Path(info["arquivo"]).name)
            if path.is_file() and not path.is_symlink():
                with np.load(path, allow_pickle=False) as z:
                    self.body = z["malha"], {int(f): i for i, f in enumerate(z["linhas"][:, 0])}
                    faces = z["faces"]
                self.add("Corpo", "body", self.body[0].shape[1], self.body_frame, body, faces=faces)
        for name, a in data["areas"].items():
            kind, start = a["tipo"], int(a.get("inicio") or 0)
            if name == "Corpo" and self.body:
                continue
            if kind in ("rosto", "superficie") and a.get("vertices"):
                self.add(name, kind, len(a["vertices"]), self.rigid(a["vertices"], a["R"], a["t"], start, True), a, faces=a["faces"])
            elif kind in ("mao", "corpo") and a.get("pontos3d"):
                self.add(name, kind, len(a["pontos3d"][0]), self.moving(a["pontos3d"], start, a.get("escala_previa"), a.get("escala_juntas")), a, lines=HAND if kind == "mao" else a["ossos"])
            elif kind == "ponto":
                self.add(name, kind, 1, self.moving([[p] for p in a["pontos3d"]], start), a)
            elif kind == "objeto" and a.get("malha_parcial") and any(a["malha_parcial"]):
                self.partial(name, a, start)
            elif kind == "objeto" and a.get("R"):
                solid = a.get("geometria") or {}
                R, t = physical_rigid_pose(a, self.zoom[start:start + len(a["R"])]) if solid else (a["R"], a["t"])
                points = solid.get("vertices") or a["pontos"]
                self.add(name, kind, len(points), self.rigid(points, R, t, start, not solid, a.get("tamanho_quadro")), a,
                         faces=[f[:3] for f in solid.get("faces", ())] + [[f[0], *f[2:4]] for f in solid.get("faces", ()) if len(f) == 4])
            elif kind == "objeto" and a.get("pontos_vivos"):
                live = [[p if ok else [np.nan] * 3 for p, ok in zip(row, seen)]
                        for row, seen in zip(a["pontos_vivos"], a.get("visivel") or [[True] * len(r) for r in a["pontos_vivos"]])]
                self.add(name, kind, len(live[0]) if live else 0, self.moving(live, start), a)
            elif kind == "objeto" and a.get("centro"):
                self.add(name, kind, 1, self.moving([[p] for p in a["centro"]], start), a)
        for name, a in data["areas"].items():
            if self.body and a.get("caixas") and body.get("pontos2d") and name.split("_")[0] in ("Arm", "Hand", "Foot"):
                self.hide_covered(name, a, body, world["tomada"])
        scene = data["areas"].get("Cenario") or {}
        plain = lambda v: json.loads(json.dumps(v, default=lambda x: x.tolist()))
        floor = next((a["rotacao"] for a in world.get("alinhamento") or [] if a.get("tomada") == world["tomada"][0]), None)
        near = [np.nanmedian(p[:, 2]) for part in self.parts for f in range(0, self.n, max(1, self.n // 8))
                if part["state"][f] != "0" and (p := part["at"](f)) is not None and np.isfinite(p[:, 2]).any()]
        self.index = dict(
            up=plain(floor), focus=float(np.median(near)) if near else None,
            times=plain((data.get("tempo") or {}).get("segundos")),
            size=data["tamanho"], fps=data["fps"], frames=self.n, first=data["primeiro_quadro"], cuts=data.get("cortes") or [],
            focal=plain(world["focal_px"]), center=plain(world.get("centro_px") or [v / 2 for v in data["tamanho"]]),
            R=plain(world["rotacao_camera"]), origin=plain(world["origem_camera"]), shot=plain(world["tomada"]),
            cloud=[p for p in plain(scene.get("pontos") or []) if all(v == v and abs(v) < 1e3 for v in p)],
            notes=data.get("avisos") or [], doubtful=bool(data.get("focal_provisoria")),
            planes=[p["name"] for p in self.parts if p["kind"] == "superficie"], marks=self.marks(world, data["tamanho"]),
            targets=plain(data.get("alvos") or []), floors=[{k: plain(a[k]) for k in ("tomada", "estado", "plano", "aviso", "evidencias") if k in a}
                                                           for a in world.get("alinhamento") or []],
            cameraStates="".join("2" if state in MEASURED else "0" if state in ABSENT else "1"
                                 for state in ((data["areas"].get("Camera") or {}).get("estado") or [])[:self.n]),
            camera=plain((data["areas"].get("Camera") or {}).get("validacao")),
            parts=[{k: v for k, v in p.items() if k not in ("at", "hidden")} for p in self.parts])

    def add(self, name, kind, count, at, area, faces=(), lines=()):
        start = int(area.get("inicio") or 0)
        states = ["ausente"] * start + [str(s) for s in area.get("estado") or ["estimada"] * (self.n - start)]
        states = (states + ["ausente"] * (self.n - len(states)))[:self.n]
        if kind == "ponto":  # The Mac app hides a point that the image no longer supports.
            states = ["ausente" if s == "estimada" else s for s in states]
        quality = area.get("validacao") or self.audit(area)
        seen = set(quality.get("reaparecimentos") or ())
        plain = lambda v: json.loads(json.dumps(v, default=lambda x: x.tolist()))
        self.parts.append(dict(name=name, kind=kind, count=count, at=at, hidden=set(), faces=np.asarray(faces, int).ravel().tolist(),
                               lines=np.asarray(lines, int).ravel().tolist(), state="".join(
                                   "0" if s in ABSENT else "2" if s in MEASURED else "1" for s in states),
                               states="".join("x" if s in ABSENT else "u" if f in seen else CODES.get(s, "e") for f, s in enumerate(states)),
                               quality=plain(quality), motion=plain(area.get("fixo") or []),
                               relative=plain((area.get("distancia_camera") or {}).get("relativa") or [])))

    def optical(self, points, f):
        """Results keep depth divided by the zoom, so the image matches; space needs it back."""
        return np.asarray(points, float) * [1, 1, self.zoom[f]]

    def moving(self, rows, start, earlier=None, joints=None):
        """`earlier` puts a hand skeleton at the depth of its own mesh, as the Mac app does."""
        def at(f):
            i = f - start
            if not 0 <= i < len(rows) or rows[i] is None:
                return None
            k = earlier[i] if earlier and i < len(earlier) and .25 < (earlier[i] or 0) < 4 else 1
            fit = joints[i] if joints and i < len(joints) else None
            if fit and len(fit) == len(rows[i]):
                k = k * np.asarray(fit, float)[:, None]
            return self.optical(np.asarray(rows[i], float) * k, f)
        return at

    def rigid(self, points, R, t, start, optical, size=None):
        points = np.asarray(points, float)

        def at(f):
            i = f - start
            if not 0 <= i < len(R) or R[i] is None or t[i] is None:
                return None
            p = points * (size[i] if size else 1) @ np.asarray(R[i], float).T + np.asarray(t[i], float)
            return self.optical(p, f) if optical else p
        return at

    def partial(self, name, area, start):
        """The visible patch of a limb changes shape, so its triangles are sent already unrolled."""
        rows = area["malha_parcial"]
        fits = {s["tomada"]: s.get("fator", 1) for s in area.get("ajuste_cenario") or [] if s.get("aplicado")}
        earlier = area.get("escala_previa")

        def triangles(row):
            return [i for f in row["faces"] for i in ([*f] if len(f) == 3 else [f[0], f[1], f[2], f[0], f[2], f[3]])]
        most = max((len(triangles(r)) for r in rows if r), default=0)

        def at(f):
            row = rows[f - start] if 0 <= f - start < len(rows) else None
            if not row:
                return None
            scale = fits.get(self.shots[f], 1) * (earlier[f - start] if earlier else 1)
            out = np.full((most, 3), np.nan)
            got = np.asarray(row["vertices"], float)[triangles(row)] * scale
            out[:len(got)] = got
            return self.optical(out, f)
        self.add(name, "limb", most, at, area, faces=np.arange(most))

    def body_frame(self, f):
        mesh, rows = self.body
        return mesh[rows[f]] if f in rows else None

    def hide_covered(self, name, area, body, shots):
        part, first = next((p for p in self.parts if p["name"] == name), None), int(body.get("inicio") or 0)
        if part is None:
            return
        for box in area["caixas"]:
            i = int(box[0]) - first
            if 0 <= i < len(body["pontos2d"]) and body["pontos2d"][i] and covered(name, body["pontos2d"][i], box):
                part["hidden"].update(f for f in range(int(box[0]) - 1, int(box[0]) + 2)
                                      if 0 <= f < self.n and shots[f] == shots[int(box[0])] and f in self.body[1])

    def marks(self, world, size):
        """Where each surface and point was first measured, to mark an older result again. Frames count from the start of the video range."""
        center, found = np.asarray(world.get("centro_px") or [v / 2 for v in size], float), []
        for p in self.parts:
            f = next((f for f, s in enumerate(p["states"]) if s in "mtkrd"), None)
            if p["kind"] not in ("superficie", "ponto") or f is None or (xyz := p["at"](f)) is None:
                continue
            xy = xyz[:, :2] / xyz[:, 2:] * float(world["focal_px"][f]) + (center[f] if center.ndim > 1 else center)
            low, high = np.clip(xy.min(0), 0, size), np.clip(xy.max(0), 0, size)
            if not np.isfinite(xy).all():
                continue
            if p["kind"] == "ponto":
                found.append([f, *low.round(1).tolist()])
            elif (high - low).min() > 6:
                found.append([f, *low.round(1).tolist(), *(high - low).round(1).tolist()])
        return found

    def frame(self, f):
        """float32 xyz of every part, in order. NaN where the part is absent."""
        out = []
        for p in self.parts:
            xyz = None if f in p["hidden"] or p["state"][f] == "0" else p["at"](f)
            out.append(np.full((p["count"], 3), np.nan) if xyz is None else xyz)
        return np.concatenate(out).astype("<f4").tobytes() if out else b""
