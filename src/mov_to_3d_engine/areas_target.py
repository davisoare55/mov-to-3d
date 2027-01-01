"""Alvo por nome em TODOS os quadros: uma identidade, recorte próprio e pose 3D.

1. o modelo de imagem (areas_world) procura o nome a cada segundo;
2. areas_dense segue o alvo principal quadro a quadro e confere cada achado no caminho;
3. pontos plantados só dentro do recorte medem o movimento e a mudança de tamanho;
4. a peça rígida é resolvida no trecho inteiro. Cabeças usam também a malha do rosto.
Sem recorte não há alvo: o quadro fica ausente.
"""
from pathlib import Path

import cv2
from areas_masks import bounds
import numpy as np

import areas_host
import areas_dense as D
import areas_solve as S

SECOND = 30         # quadros entre buscas por nome
PLANT = 6           # quadros entre plantios de pontos
POINTS = 110        # pontos vivos por alvo
HEADS = {"head", "face"}
PEOPLE = ("person", "head", "hand")    # quem se mexe sozinho no fundo
PAIRS = {"hand", "foot", "eye", "ear", "arm"}


def look_at(n, cuts=()):
    """Procure nomes nos dois lados do corte e reinicie a cadência em cada tomada."""
    if n <= 0:
        return []
    boundaries = sorted({int(c) for c in cuts if 0 < c < n})
    if not boundaries:
        # Preserve the original sampling and caches for an uninterrupted clip.
        return np.unique(np.linspace(0, n - 1, max(2, round((n - 1) / SECOND) + 1)).round().astype(int)).tolist()
    frames = []
    for start, stop in zip([0, *boundaries], [*boundaries, n]):
        frames.extend(range(start, stop, SECOND))
        if frames[-1] != stop - 1:
            frames.append(stop - 1)
    return frames


def unpack(d, size):
    """Achados de um nome por quadro, já no tamanho dos quadros: {quadro: [(máscara, nota)]}."""
    h, w = d["shape"]
    out = {}
    for row, bits in sorted(zip(d["obj"], d["obj_masks"]), key=lambda q: -q[0][2]):
        f = int(d["frames"][int(row[0])])
        m = cv2.resize(np.unpackbits(bits)[:h * w].reshape(h, w), size, interpolation=cv2.INTER_NEAREST) > 0
        rows = out.setdefault(f, [])
        # A mesma coisa achada duas vezes no quadro: fica a mais confiável.
        if m.sum() >= 40 and not any((m & o).sum() > .6 * min(m.sum(), o.sum()) for o, _ in rows):
            rows.append((m, float(row[2])))
    return {f: v for f, v in out.items() if v}


def salience(frame, mask, score):
    """Quanto o achado parece ser o assunto da filmagem: nítido, central, claro e grande."""
    h, w = mask.shape
    x, y, a, b = bounds(mask)
    gray = cv2.cvtColor(frame[y:y+b, x:x+a], cv2.COLOR_BGR2GRAY)
    m = mask[y:y+b, x:x+a]
    sharp = np.sqrt(np.mean(cv2.Laplacian(gray, cv2.CV_32F)[m]**2))
    middle = np.exp(-.5 * (((x + a / 2) / w - .5)**2 + ((y + b / 2) / h - .45)**2) / .28**2)
    return score * middle * np.sqrt(mask.mean()) * (sharp / (sharp + 12)) * min(1., gray[m].mean() / 50)


def thumb(frame, mask):
    x, y, a, b = bounds(mask)
    m = mask[y:y+b, x:x+a].astype(np.uint8)
    hist = cv2.calcHist([cv2.cvtColor(frame[y:y+b, x:x+a], cv2.COLOR_BGR2LAB)], [1, 2, 0], m, [12, 12, 4], [90, 166, 90, 166, 0, 256])
    return cv2.GaussianBlur(hist / max(hist.sum(), 1), (3, 3), 0)


def likeness(a, b):
    return 1 - cv2.compareHist(a.astype(np.float32), b.astype(np.float32), cv2.HISTCMP_BHATTACHARYYA)


SMALL = 14.     # lado do alvo, nos quadros lidos, abaixo do qual o recorte sozinho se perde


def shot_bounds(frame, n, cuts):
    """Intervalo fechado-aberto do plano do quadro, mesmo se o recorte começa após um corte."""
    lo, hi = 0, n
    for cut in cuts:
        if lo < cut <= frame:
            lo = int(cut)
        elif frame < cut < hi:
            hi = int(cut)
    return lo, hi


def strongest_seeds(rows, cuts):
    """Uma nova deteção por plano, sem usar memória visual do plano anterior."""
    used = set()
    for row in rows:
        shot = int(np.searchsorted(cuts, row[1], side="right"))
        if shot not in used:
            used.add(shot)
            yield row


def pursue(model, frames, found, seed, taken=(), cuts=(), tick=lambda: None, arm=None, way=None, steady=False, inside=None, *, detail=False):
    """Segue um alvo do quadro da semente às duas pontas. Cada achado do caminho corrige ou confirma.

    way: caminho da câmera (areas_way). O que aparece longe demais ou de outro tamanho é outra coisa.
    inside(f, m): recusa o que está fora do alcance do corpo.
    arm: guia da mão (areas_arms). Corta o antebraço, recusa o que não está no punho e aponta a mão perdida.
    """
    import torch
    import areas_arms
    from areas_way import Same, Trace
    same = Same(way, steady)
    if inside is not None:
        fits = same.fits
        same.fits = lambda f, m: fits(f, m) and (not m.any() or inside(f, m))
    trace = Trace(way, frames) if way is not None and steady else None
    n, (f0, m0) = len(frames), seed
    lo, hi = shot_bounds(f0, n, cuts)
    window = D.Window(frames, {f0: m0}, detail=detail)
    masks, checks, anchors = {f0: m0}, {}, {f0}
    looks = [thumb(frames[f0], m0)]
    free = lambda f: [m for m, _ in found.get(f, ()) if not any(f in t and D.iou(m, t[f]) > .5 for t in taken)]
    ctx = areas_host.exact(model.device.type)
    with torch.inference_mode(), ctx:
        state = D.new_state(model, D.Lazy(window, n))

        def anchor(f, m):
            window.fixed[f] = window.around(D.box_of(m))
            window.square(f)
            window.speed[:] = 0
            state["cached_features"].clear()
            state["frames_tracked_per_obj"].get(0, {}).pop(f, None)
            if 0 in state["output_dict_per_obj"]:
                state["output_dict_per_obj"][0]["non_cond_frame_outputs"].pop(f, None)
            small = cv2.warpAffine(m.astype(np.float32), window.matrix(window.at[f]), (D.SIDE, D.SIDE), flags=cv2.INTER_AREA) > .5
            model.add_new_mask(state, f, 1, small)
            masks[f] = m
            same.add(f, m)
            anchors.add(f)

        def retrace(f):
            """Pequeno demais para o recorte: procura quem se parece no lugar previsto e leva o último recorte para lá."""
            q = same.guess(f)
            if q is None or q[1] > SMALL:
                return None
            hit = trace.find(f, *q[:2], min(q[2], 5.))
            if hit is None:
                return None
            g = min(masks, key=lambda g: abs(g - f))
            c, s = same.spot(masks[g])
            k = q[1] / max(s, 1.)
            M = np.float32([[k, 0, hit[0][0] - k * c[0]], [0, k, hit[0][1] - k * c[1]]])
            m = cv2.warpAffine(masks[g].astype(np.float32), M, masks[g].shape[::-1]) > .5
            return m if m.sum() >= 9 else None

        def ask(f):
            """Mão perdida com o punho à vista: pergunta ao modelo o que há ali."""
            L, c = arm.length[f], arm.center[f]
            window.fixed[f] = window.around(np.r_[c - .5 * L, c + .5 * L])
            window.square(f)
            state["cached_features"].clear()
            M = window.matrix(window.at[f])
            to = lambda p: M[:, :2] @ p + M[:, 2]
            points, labels = [to(c)], [1]
            if arm.reach[f] > L:
                points.append(to(arm.wrist[f] - .6 * L * arm.arm[f])); labels.append(0)
            _, _, out = model.add_new_points_or_box(state, f, 1, points=np.float32(points), labels=np.int32(labels), normalize_coords=True)
            m = window.paste(f, out[0, 0].float().cpu().numpy())
            c = arm.clip(f, m) if m.any() else None
            state["point_inputs_per_obj"][0].pop(f, None)
            state["temp_output_dict_per_obj"][0]["cond_frame_outputs"].pop(f, None)
            window.fixed.pop(f)
            good = c is not None and (c | areas_arms._limb(arm, f, m, .5)).sum() > .75 * m.sum() and .08 * L * L < c.sum() < 1.1 * L * L
            return c if good and same.fits(f, c) and not any(f in t and D.iou(c, t[f]) > .5 for t in taken) else None

        def elsewhere(f, m, ghost):
            """Voltou no lugar errado: a busca acha, em outro ponto, quem se parece mais com o que era seguido."""
            rows = free(f)
            if not rows or m is not None and any((o & m).any() for o in rows):
                return None
            held = {g: same.seen.pop(g) for g in ghost if g in same.seen}     # o engano não diz por onde ele andou
            alike = lambda o: max(likeness(thumb(frames[f], o), t) for t in looks)
            near = sorted(((alike(o), i) for i, o in enumerate(rows) if same.fits(f, o)), reverse=True)
            if (near and near[0][0] > max(.45, .08 + (alike(m) if m is not None else 0))
                    and (len(near) == 1 or near[1][0] < near[0][0] - .08)):
                return rows[near[0][1]]
            same.seen.update(held)
            return None

        def run(start, step, limit=0):
            """Anda até a ponta. Com limite, para ao encontrar o que já existe ou ao perder o alvo."""
            stop = hi - 1 if step > 0 else lo
            missing, ghost = 0, []          # ghost: recortes que voltaram depois de sumir e nenhuma busca confirmou
            while start is not None and start != stop:
                again = None
                window.now, window.speed[:] = window.fixed[start], 0
                from areas_progress import report
                for f, _, out in model.propagate_in_video(state, start_frame_idx=start, max_frame_num_to_track=abs(stop - start), reverse=step < 0):
                    if not lo <= f < hi:
                        break
                    if f == start:
                        missing = 0
                        continue
                    if limit and f in masks:
                        return
                    row = state["output_dict_per_obj"][0]["non_cond_frame_outputs"].get(f)
                    if row is None:         # já é âncora
                        window.now = window.fixed.get(f, window.now)
                        missing = 0
                        continue
                    score = float(torch.sigmoid(row["object_score_logits"].float()).item())
                    m = window.paste(f, out[0, 0].float().cpu().numpy()) if score > .5 else None
                    m = m if m is not None and m.sum() >= 12 else None
                    tick()
                    if abs(f-start)%8==0 or f==stop:
                        report(f"Máscaras · {start+1} → {stop+1}|Masks · {start+1} → {stop+1}",abs(f-start),abs(stop-start))
                    if m is not None and not (same.fits(f, m) and (arm is None or arm.near[f])):
                        m = None
                    if arm is not None and m is not None:
                        c = arm.clip(f, m)
                        if c is not None and c.sum() < .8 * m.sum() and f - last_cut[0] not in range(-4, 5):
                            last_cut[0] = f
                            anchor(f, c)
                            again = f
                        m = c
                    if trace is not None:
                        if m is not None and len(trace.kept) and same.guess(f)[1] <= SMALL and missing:
                            c = retrace(f)          # voltou sozinho: só vale se for quem se parece
                            m = m if c is None or D.iou(c, m) > .2 else c
                        if m is not None:
                            trace.keep(f, m)
                        else:
                            m = retrace(f)
                            if m is not None and missing_cut(f):
                                anchor(f, m)
                                again = f
                    options = [o for o in free(f) if same.fits(f, o)] if arm is None or arm.near[f] else []
                    if again is None and arm is not None and m is None and not options and arm.sure[f] and missing % 4 == 1:
                        c = ask(f)
                        if c is not None:
                            anchor(f, c)
                            run_back.append(f)
                            again = f
                    if again is None and ghost and arm is None:
                        c = elsewhere(f, m, ghost)
                        if c is not None:
                            for g in ghost:
                                masks.pop(g, None)
                                state["output_dict_per_obj"][0]["non_cond_frame_outputs"].pop(g, None)
                            anchor(f, c)
                            run_back.append(f)
                            again = f
                    if again is not None:
                        pass
                    elif m is not None and options:
                        best = max(options, key=lambda o: D.iou(o, m))
                        checks[f] = D.iou(best, m)
                        if arm is not None and checks[f] < .3 and arm.sure[f]:      # o punho diz que a mão é o achado, não o que era seguido
                            best = min(options, key=lambda o: arm.off(f, o))
                            checks.pop(f)
                            anchor(f, best)
                            run_back.append(f)
                            again = f
                            break
                        if checks[f] > .5 or inside is not None and (best & m).sum() > .7 * best.sum():      # na lupa, a busca diz onde a mão acaba
                            looks.append(thumb(frames[f], best))
                            anchor(f, best)
                            again = f
                    elif options and missing >= 2:
                        # Voltou depois de sumir: só religa se parecer com o que era seguido.
                        near = [max(likeness(thumb(frames[f], o), t) for t in looks) for o in options]
                        i = int(np.argmax(near))
                        if near[i] > .45 and (len(near) == 1 or sorted(near)[-2] < near[i] - .08):
                            anchor(f, options[i])
                            run_back.append(f)
                            again = f
                    if again is not None:
                        break
                    if m is not None:
                        if missing >= 2 or ghost:
                            ghost.append(f)
                        masks[f], missing = m, 0
                        same.add(f, m)
                    else:
                        missing += 1
                        if limit and missing > limit:
                            return
                    window.advance(D.box_of(m) if m is not None else None)
                start, ghost = again, []
        run_back, last_cut, last_try = [], [-99], [-99]

        def missing_cut(f):
            """De tempos em tempos o recorte recomeça de onde a aparência o achou."""
            if abs(f - last_try[0]) < 6:
                return False
            last_try[0] = f
            return True
        anchor(f0, m0)
        if trace is not None:
            trace.keep(f0, m0)
        run(f0, 1)
        ahead, run_back = run_back, []
        for f in ahead:         # preenche a volta: do achado até onde ele entrou em cena
            if f - 1 not in masks:
                run(f, -1, D.LOST)
        if trace is not None:
            trace.kept = []
            trace.keep(f0, m0)
        run(f0, -1)
        for f in run_back:
            if f + 1 not in masks:
                run(f, 1, D.LOST)
    return masks, checks, sorted(anchors)


def restore_entry(model, frames, masks, checks, cuts, tick):
    """Uma confirmação forte no início isolada pela volta merece uma leitura para a frente."""
    if checks.get(0, 0) < .8 or 0 not in masks or 1 in masks or len(frames) < 4:
        return
    end = min([len(frames), 2*SECOND, *[c for c in cuts if c>0]])
    if end < 4:
        return
    gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    for i in range(1, end):
        prev = masks[i-1].astype(np.uint8)
        points = cv2.goodFeaturesToTrack(gray, 80, .01, 3, mask=cv2.erode(prev,np.ones((3,3),np.uint8)))
        if points is None or len(points)<6:
            break
        nxt = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        q, ok, _ = cv2.calcOpticalFlowPyrLK(gray,nxt,points,None)
        back, good, _ = cv2.calcOpticalFlowPyrLK(nxt,gray,q,None)
        keep = ((ok & good).ravel()>0) & (np.linalg.norm((points-back)[:,0],axis=1)<1.5)
        if keep.sum()<6:
            break
        mat, support = cv2.estimateAffinePartial2D(points[keep],q[keep],ransacReprojThreshold=2.)
        if mat is None or support.sum()<max(5,.6*keep.sum()) or not .8<np.linalg.norm(mat[:,0])<1.25:
            break
        pred = cv2.warpAffine(prev,mat,gray.shape[::-1],flags=cv2.INTER_NEAREST)>0
        if pred.sum()<40 or D.iou(pred,masks[i-1])<.15:
            break
        if i in masks and D.iou(masks[i],pred)>.4:
            break
        masks[i] = pred
        gray = nxt
        tick()


def tidy(masks, n):
    """Tira aparições soltas de um ou dois quadros, que são engano do rastreador."""
    on = np.isin(np.arange(n), list(masks))
    edge = np.flatnonzero(np.diff(np.r_[0, on, 0]))
    for a, b in zip(edge[::2], edge[1::2]):
        if b - a < 3 and b - a < on.sum():
            for f in range(a, b):
                masks.pop(f)
    # Recorte que quebra por um ou dois quadros e volta igual: vale o que os quadros em volta e ele têm em comum.
    for f in sorted(masks):
        for g in (f + 2, f + 3):
            if all(k in masks for k in range(f, g + 1)):
                a, b = masks[f], masks[g]
                same = D.iou(a, b)
                if same > .8 and all(D.iou(masks[k], a) < .75 and D.iou(masks[k], b) < .75 for k in range(f + 1, g)):
                    for k in range(f + 1, g):
                        masks[k] = a & b | masks[k] & (a | b)
    return masks


def solid(masks):
    """Tela não tem furo: o que some no meio dela é a imagem mostrada, e dedo entra sempre pela borda."""
    for f, m in masks.items():
        edges = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        masks[f] = cv2.drawContours(np.zeros(m.shape, np.uint8), edges, -1, 1, -1) > 0
    return masks


def lump(m):
    """Cabeça sem a sobra solta que o recorte pega no braço."""
    count, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    if count < 3:
        return m
    return np.isin(lab, 1 + np.flatnonzero(stats[1:, 4] > .35 * stats[1:, 4].max()))


def outside(d, size, screens):
    """Achados sem os que aparecem dentro de uma tela: a perna mostrada no celular não é a perna."""
    n = len(d["obj"])
    if not n or not screens:
        return d
    h, w = d["shape"]
    keep = np.ones(n, bool)
    for i, (row, bits) in enumerate(zip(d["obj"], d["obj_masks"])):
        f = int(d["frames"][int(row[0])])
        m = cv2.resize(np.unpackbits(bits)[:h * w].reshape(h, w), size, interpolation=cv2.INTER_NEAREST) > 0
        inside = np.any([s[f] for s in screens], 0) & m
        keep[i] = inside.sum() < .8 * max(m.sum(), 1)
    # Se só existe na tela, é ela mesma que a pessoa quer.
    return dict(d, obj=d["obj"][keep], obj_masks=d["obj_masks"][keep]) if keep.any() else d


def on_face(m, p):
    """O rosto lido no corpo cai dentro deste recorte?"""
    if not np.isfinite(p).all():
        return False
    x,y,w,h = bounds(m)
    return bool(w and h and (abs(p - np.array([x+(w-1)/2,y+(h-1)/2])) < .65*np.array([w,h])).all())


def track(frames, names, cache, many=3, cuts=(), log=print, tick=lambda: None, prefer=None, guides=(), way=None, main=None, pixels=None):
    """Alvos de cada nome. Devolve [dict(nome, m=(quadros, lado, lado) em bits, tem, conferencia)] e notas."""
    import areas_way
    from areas_sensor import MODELS, digest, digest_stream, load_part, save_part
    cuts = sorted({int(c) for c in cuts if 0 < c < len(frames)})
    size = frames[0].shape[1::-1]
    out, notes, model = [], [], None
    import areas_arms
    from areas_hand import NAMES as HANDS
    code = Path(__file__).read_text().split("\n# --- pose")[0] + Path(D.__file__).read_text() + Path(areas_way.__file__).read_text()
    from areas_card import SCREENS
    from areas_round import SHAPES as ROUND
    pixels = pixels or digest_stream(frames)
    order = [x for x, _ in names]
    from areas_progress import measured, report
    ordered=sorted(names, key=lambda x: (x[0] not in SCREENS, x[0] in HANDS))
    for name, d in measured(ordered,"Segmentação · categorias|Segmentation · categories"):
        label=name if name.replace(" ","").isalnum() and len(name)<32 else "objeto"
        report(f"Máscaras · {label}|Masks · {label}")
        arms = list(guides) if name in HANDS else []
        for arm in arms:
            arm.block = [r["m"] for r in out if r["nome"] in HEADS]
        if name not in SCREENS:
            d = outside(d, size, [r["m"] for r in out if r["nome"] in SCREENS])
        path = Path(cache) / f"alvo-{digest(code, name, pixels, many, np.asarray(d['frames']), np.asarray(d['shape']), d['obj'], d['obj_masks'], list(map(int, cuts)), way.at if way else 0, np.nan_to_num(main) if name in HEADS and main is not None else 0, *([Path(areas_arms.__file__).read_text(), *(np.nan_to_num(a.center) * a.sure[:, None] for a in arms), *(r["recorte"]["arquivo"] for r in out if r["nome"] in HEADS)] if arms else []))}.npz"
        z = load_part(path) if path.is_file() else None
        if z is None:
            found = unpack(d, size)
            rank = lambda f, m, s: salience(frames[f], m, s) * (prefer(name, f, m) if prefer else 1.)
            rows = sorted(((rank(f, m, s), f, i) for f, v in found.items() for i, (m, s) in enumerate(v)), reverse=True)
            alone = False
            if name in HEADS and main is not None:      # a cabeça da pessoa principal, e só ela
                mine = [q for q in rows if on_face(found[q[1]][q[2]][0], main[q[1]])]
                rows, alone = mine or rows, bool(mine)
            tracks = []
            for arm in arms:                    # as mãos da pessoa principal, uma de cada lado
                mine = areas_arms.share(found, arm, [a for a in arms if a is not arm])
                seeds = sorted(((salience(frames[f], m, s), f, i) for f, v in mine.items() for i, (m, s) in enumerate(v)), reverse=True)
                if not seeds:
                    continue
                model = model or D.predictor(MODELS)
                model.max_cond_frames_in_attn = D.RECALL
                # Só a identificação explícita pelo punho une a mesma mão em planos distintos.
                masks, checks = {}, {}
                for _, f, i in strongest_seeds(seeds, cuts):
                    found_masks, scores, _ = pursue(model, frames, mine, (f, mine[f][i][0]), [t[0] for t in tracks], cuts, tick, arm, way)
                    masks.update(tidy(found_masks, len(frames)))
                    checks.update(scores)
                tracks.append((masks, checks, arm.lado))
            if tracks:
                rows = []
            limit = 2 if name in PAIRS else 1 if alone else many
            if name == "train car":
                # Count separate high-confidence instances, without a predetermined consist length.
                limit = min(12, max([many] + [sum(s >= .6 for _, s in group) for group in found.values()]))
            # O limite é de alvos simultâneos. Após um corte o detector começa outra identidade.
            first, counts = {}, {}
            while rows:
                value, f, i = rows[0]
                shot = int(np.searchsorted(cuts, f, side="right"))
                if (counts.get(shot, 0) >= limit or
                        value < (.25 if name in PAIRS or name == "train car" else .5) * first.setdefault(shot, value)):
                    rows = [r for r in rows[1:] if np.searchsorted(cuts, r[1], side="right") != shot]
                    continue
                counts[shot] = counts.get(shot, 0) + 1
                model = model or D.predictor(MODELS)
                model.max_cond_frames_in_attn = -1      # uma conferência por segundo, todas limpas: com poucas a borda se perde
                masks, checks, _ = pursue(model, frames, found, (f, found[f][i][0]), [t[0] for t in tracks], cuts, tick, way=way, steady=name in HEADS | {"person"},
                                          detail=name not in HEADS | PAIRS | set(HANDS) | {"person"})
                if name in ROUND:
                    restore_entry(model, frames, masks, checks, cuts, tick)
                raw, masks = dict(masks), tidy(masks, len(frames))
                if name in SCREENS:
                    masks = solid(masks)
                if name in HEADS:
                    masks = {f: lump(m) for f, m in masks.items()}
                for g in checks:                # recorte consertado é conferido de novo contra a busca
                    if g in masks and masks[g] is not raw[g]:
                        checks[g] = max(D.iou(m, masks[g]) for m, _ in found[g])
                tracks.append((masks, checks))
                rows = [r for r in rows[1:] if not (r[1] in masks and D.iou(masks[r[1]], found[r[1]][r[2]][0]) > .3) and (r[1], r[2]) != (f, i)]
            z = dict(sobra=np.array(len(rows)))
            for k, (masks, checks, *lado) in enumerate(tracks):
                full = np.zeros((len(frames), *size[::-1]), bool)
                for f, m in masks.items():
                    full[f] = m
                z[f"m{k}"] = np.packbits(full.reshape(len(full), -1), 1)
                z[f"l{k}"] = np.array(lado, str)
                z[f"c{k}"] = np.array(sorted(checks.items()), float).reshape(-1, 2)
            save_part(path, z)
            log(f"{name}: {len(tracks)} alvo(s) em {len(found)} buscas")
        k = 0
        by = {x.lado: np.where(x.sure[:, None], np.c_[x.length, x.wrist], np.nan) for x in arms}     # tamanho da mão e punho, para a pose
        while f"m{k}" in z:
            m = np.unpackbits(z[f"m{k}"], axis=1, count=size[0] * size[1]).reshape(len(frames), *size[::-1]) > 0
            keep = m.any((1, 2))
            # Um plano curto não precisa ocupar 20% do vídeo inteiro para ser válido.
            if keep.any():
                lo, hi = shot_bounds(int(keep.argmax()), len(frames), cuts)
            if keep.any() and (k == 0 or keep.sum() >= min(45, .2 * (hi - lo))):
                out.append(dict(nome=name, m=m, tem=keep, conferencia=z[f"c{k}"], lado=str(z[f"l{k}"][0]) if len(z[f"l{k}"]) else None, guia=by.get(str(z[f"l{k}"][0])) if len(z[f"l{k}"]) else None,
                                recorte=dict(arquivo=path.name, parte=f"m{k}", lados=[*size])))
            k += 1
        if not k:
            notes.append(f"Não apareceu no trecho: {name}")
    return sorted(out, key=lambda r: order.index(r["nome"])), notes


# --- pose ---
def trails(grays, m, scale, cuts=(), *, filament=False):
    """Pontos que nascem e vivem dentro do recorte. Devolve (P,T,2) em pixels do original e o quadro do plantio."""
    n, (h, w) = len(grays), grays[0].shape
    lk = dict(winSize=(17, 17), maxLevel=3, criteria=(3, 20, .03))
    _done, live, ids, seed = [], np.zeros((0, 2), np.float32), np.zeros(0, int), []
    rows, last = [], None
    boundaries = set(cuts)
    for f in range(n):
        if f in boundaries:
            live, ids, last = live[:0], ids[:0], None
        mask = m[f].view(np.uint8) if m[f].dtype == np.bool_ else np.ascontiguousarray(m[f], dtype=np.uint8)
        x, y, a, b = cv2.boundingRect(mask)
        if not a:
            live, ids, last = live[:0], ids[:0], None
            continue
        # Include one pixel around the mask to keep image-border erosion identical.
        left, top = max(0, x-1), max(0, y-1)
        small = mask[top:y+b+1, left:x+a+1] if filament else cv2.erode(mask[top:y+b+1, left:x+a+1], None)
        small = small[y-top:y-top+b, x-left:x-left+a]
        if last is not None and len(live):
            # Conta só no pedaço que contém o alvo nos dois quadros.
            x0, y0, x1, y1 = last
            u0, v0 = max(0, min(x, x0) - 40), max(0, min(y, y0) - 40)
            u1, v1 = min(w, max(x + a, x1) + 40), min(h, max(y + b, y1) + 40)
            A, B = grays[f-1][v0:v1, u0:u1], grays[f][v0:v1, u0:u1]
            p = live - np.float32([u0, v0])
            q, ok, _ = cv2.calcOpticalFlowPyrLK(A, B, p[:, None], None, **lk)
            r, back, _ = cv2.calcOpticalFlowPyrLK(B, A, q, None, **lk)
            q, r = q[:, 0], r[:, 0]
            good = (ok.ravel() > 0) & (back.ravel() > 0) & (np.linalg.norm(r - p, axis=1) < .8)
            q = q + np.float32([u0, v0])
            i = np.clip(np.nan_to_num(np.rint(q) if filament else q), 0, [w - 1, h - 1]).astype(int)
            u, v = i[:, 0]-x, i[:, 1]-y
            inside = (u >= 0) & (v >= 0) & (u < a) & (v < b)
            inside[inside] = small[v[inside], u[inside]] > 0
            good &= (q > 1).all(1) & (q < [w - 2, h - 2]).all(1) & inside
            live, ids = q[good], ids[good]
        last = (x, y, x + a, y + b)
        if f % PLANT == 0 or len(live) < 25:
            area = small.copy()
            budget=2*POINTS if filament else POINTS
            gap = max(2. if filament else 3., np.sqrt(small.sum() / (1.6 * budget)))
            for p in live.astype(int):
                cv2.circle(area, (int(p[0])-x, int(p[1])-y), int(gap), 0, -1)
            want = budget - len(live)
            if want > 0 and area.any():
                cut = np.s_[y:y+b, x:x+a]
                new = cv2.goodFeaturesToTrack(grays[f][cut], want, .004, gap, mask=area, blockSize=5)
                if filament:
                    # Sparse textured corners leave long smooth spans without support.
                    # Only retain new samples that survive the same forward/backward test.
                    picks=[] if new is None else list(new[:,0])
                    for q0 in picks:
                        cv2.circle(area,tuple(q0.astype(int)),int(gap),0,-1)
                    yy,xx=np.nonzero(area)
                    for k in range(0,len(xx),max(1,len(xx)//(4*want))):
                        if len(picks)>=want:break
                        if area[yy[k],xx[k]]:
                            picks.append([xx[k],yy[k]])
                            cv2.circle(area,(int(xx[k]),int(yy[k])),int(gap),0,-1)
                    new=np.array(picks,np.float32).reshape(-1,1,2)
                if new is not None:
                    new = new[:, 0] + np.float32([x, y])
                    ids = np.r_[ids, np.arange(len(seed), len(seed) + len(new))]
                    live = np.r_[live, new]
                    seed += [f] * len(new)
        rows.append((f, ids.copy(), live.copy()))
    # Filtrar antes de expandir evita criar duas matrizes densas por alvo.
    times = np.asarray(seed, dtype=int)
    if not seed:
        return np.empty((0,n,2),np.float32), times
    frames,identities,positions = zip(*rows)
    ids = np.concatenate(identities)
    keep = np.bincount(ids, minlength=len(times)) >= 5
    valid = keep[ids]
    index = np.cumsum(keep) - 1
    O = np.full((int(keep.sum()), n, 2), np.nan, np.float32)
    ticks = np.repeat(frames, [len(i) for i in identities])
    O[index[ids[valid]], ticks[valid]] = (np.concatenate(positions)[valid] + .5) / scale - .5
    return O, times[keep]


def shape_of(m, scale):
    """Área, centro e caixa por quadro, em pixels do original (nan sem alvo)."""
    out = np.full((len(m), 7), np.nan)
    for f, frame in enumerate(m):
        mask = frame.view(np.uint8) if frame.dtype == np.bool_ else np.ascontiguousarray(frame, dtype=np.uint8)
        x, y, a, b = cv2.boundingRect(mask)
        if not a:
            continue
        q = cv2.moments(mask[y:y+b, x:x+a], True)
        # Restore full-frame first moments before dividing, preserving rounding.
        area = q["m00"]
        out[f, 0] = area / scale**2
        out[f, 1:] = np.array([(q["m10"] + x*area) / area, (q["m01"] + y*area) / area,
                               x, y, x + a, y + b]) / scale
    return out


def growth(O, step=5, least=8):
    """Mudança do tamanho na imagem entre quadros a `step` de distância, medida pelos pontos (log)."""
    n = O.shape[1]
    out = np.full(n, np.nan)
    for i in range(n - step):
        k = np.isfinite(O[:, i, 0]) & np.isfinite(O[:, i + step, 0])
        if k.sum() >= least:
            A, _ = cv2.estimateAffinePartial2D(O[k, i].copy(), O[k, i + step].copy(), ransacReprojThreshold=3)
            if A is not None:
                out[i] = np.log(np.hypot(A[0, 0], A[1, 0]))
    return out


def _band_distance(A, b, fixed, center, step):
    """Solve the same robust objective using its narrow temporal bandwidth."""
    from scipy.linalg import solveh_banded

    n = A.shape[1]
    # Acceleration rows never change weight. Each other row links at most two frames.
    smooth = A[fixed:].T @ A[fixed:]
    base = np.zeros((step + 1, n))
    for offset in range(3):
        base[offset, :n-offset] = smooth.diagonal(offset)
    base[0] += 1e-8
    rows, cols = np.nonzero(A[:fixed])
    values = A[rows, cols]
    pairs = np.flatnonzero(np.diff(rows) == 0)
    weights = np.ones(fixed)
    for _ in range(12):
        band = base.copy()
        weighted = values * weights[rows]
        band[0] += np.bincount(cols, weighted * values, minlength=n)
        band[step, cols[pairs]] += weighted[pairs] * values[pairs + 1]
        rhs = np.bincount(cols, weighted * b[rows], minlength=n) + 1e-8 * center
        x = solveh_banded(band, rhs, lower=True)
        weights = 1 / (1 + ((A[:fixed] @ x - b[:fixed]) / 1.5)**2)
    return x


def distance(refs, grow, here, step=5, cuts=()):
    """Distância por quadro: leituras `refs` (log z, nan sem leitura) ligadas pela mudança de tamanho."""
    n = len(refs)
    shot = np.searchsorted(cuts, np.arange(n), side="right")
    rows, goal = [], []
    unit = np.eye(n)
    for i in np.flatnonzero(np.isfinite(refs)):
        rows.append(unit[i] / .06); goal.append(refs[i] / .06)
    for i in np.flatnonzero(np.isfinite(grow)):
        if i + step < n and shot[i] == shot[i + step]:
            rows.append((unit[i + step] - unit[i]) / .012); goal.append(-grow[i] / .012)
    fixed = len(rows)
    for i in range(1, n - 1):
        if shot[i - 1] == shot[i + 1]:
            rows.append((unit[i - 1] - 2 * unit[i] + unit[i + 1]) / .004); goal.append(0.)
    A, b = np.array(rows), np.array(goal)
    if not np.isfinite(refs).any():
        return None
    anchors = np.flatnonzero(np.isfinite(refs))
    if (step == 5 and 32 <= n <= 512 and shot[0] == shot[-1]
            and len(anchors) >= 8 and anchors[-1] - anchors[0] >= n // 3
            and np.max(np.abs(b)) < 1e4):
        try:
            return _band_distance(A, b, fixed, np.nanmedian(refs), step)
        except np.linalg.LinAlgError:
            pass  # Keep the original least-squares fallback for unstable systems.
    w = np.ones(len(A))
    for _ in range(12):
        x = np.linalg.lstsq(np.r_[A * w[:, None], 1e-4 * unit], np.r_[b * w, np.full(n, 1e-4 * np.nanmedian(refs))], rcond=None)[0]
        w[:fixed] = 1 / np.sqrt(1 + ((A[:fixed] @ x - b[:fixed]) / 1.5)**2)
    return x


HEAD = np.array([0., .012, .072])          # centro do crânio visto da malha do rosto, em metros
SKULL = np.array([.084, .122, .104])        # meia largura, altura e profundidade com o cabelo


class Skull:
    """Cabeça desta pessoa: a malha do rosto e, atrás, um crânio com o cabelo no tamanho visto no recorte."""

    def __init__(self, face):
        self.V, self.F, self.C, self.size, self.fitted = face["vertices"], face["faces"], HEAD.copy(), SKULL.copy(), False

    def ends(self, R):
        """Esquerda, direita e topo em volta do centro, em metros, com a cabeça nesse giro."""
        R = np.asarray(R)
        half = np.sqrt(((R[..., :2, :] * self.size)**2).sum(-1))
        P = np.einsum("...ij,pj->...pi", R[..., :2, :], self.V[::3] - self.C)
        return np.stack([np.minimum(-half[..., 0], P[..., 0].min(-1)), np.maximum(half[..., 0], P[..., 0].max(-1)),
                         np.minimum(-half[..., 1], P[..., 1].min(-1))], -1)

    def middle(self, R, t):
        return R @ self.C + t

    def fit(self, lens, R, t, box):
        """Tamanho e lugar do crânio que explicam o recorte nos quadros em que o rosto foi lido."""
        from scipy.optimize import least_squares
        if len(R) < 20:
            return self
        pick = np.linspace(0, len(R) - 1, min(len(R), 120)).astype(int)
        R, t, seen = R[pick], t[pick], box[pick][:, [0, 2, 1]]
        side = np.median(box[pick][:, 2] - box[pick][:, 0])

        def miss(x):
            self.C, self.size = np.r_[0, HEAD[1:] + x[:2] * .02], SKULL * np.exp(x[2:] * .2)
            mid = self.middle(R, t)
            flat = lens.project(mid)
            e = flat[:, [0, 0, 1]] + self.ends(R) * lens.f / mid[:, 2:] - seen
            return np.r_[(e / (.03 * side)).ravel(), x * np.sqrt(len(R)) * .1]
        x = least_squares(miss, np.zeros(5), loss="soft_l1", bounds=(-2.5, 2.5)).x
        miss(x)
        self.fitted = True
        return self

    def mesh(self):
        """Rosto real na frente e o crânio atrás, para pousar pontos do cabelo e das laterais."""
        a, b = np.meshgrid(np.linspace(0, np.pi, 13), np.linspace(0, 2 * np.pi, 25)[:-1], indexing="ij")
        B = np.stack([np.sin(a) * np.cos(b), -np.cos(a), np.sin(a) * np.sin(b)], -1).reshape(-1, 3) * self.size + self.C
        i = np.arange(12)[:, None] * 24 + np.arange(24)
        j = np.arange(12)[:, None] * 24 + (np.arange(24) + 1) % 24
        T = np.r_[np.stack([i, j, i + 24], -1).reshape(-1, 3), np.stack([j, j + 24, i + 24], -1).reshape(-1, 3)]
        V, F = np.r_[self.V, B], np.r_[self.F, T + len(self.V)]
        return V, S.oriented(F, V)


def skull(face):
    return Skull(face).mesh()


def between(R, t, known, cuts=()):
    """Pose nos quadros sem leitura: caminho mais curto entre as leituras vizinhas da mesma tomada."""
    n, idx = len(R), np.flatnonzero(known)
    shot = np.searchsorted(cuts, np.arange(n), side="right")
    R, t = R.copy(), t.copy()
    left, right = S.frame_neighbors(n, idx, shot)
    fallback = None
    for i in np.flatnonzero(~known):
        a, b = left[i], right[i]
        if a >= 0 and b >= 0:
            s = (i - a) / (b - a)
            R[i] = S.rodrigues(s * S.rvec(R[b] @ R[a].T))[0] @ R[a]
            t[i] = (1 - s) * t[a] + s * t[b]
        else:
            k = max(a, b)
            if k < 0:
                if fallback is None:
                    fallback = S.nearest_frame(n, idx)[1]
                k = fallback[i]
            R[i], t[i] = R[k], t[k]
    return R, t


def bridge(state, tem, limit=5, cuts=()):
    """Estado por quadro: ausente sem recorte, salvo falhas curtas no meio, que ficam estimadas."""
    off = np.flatnonzero(np.diff(np.r_[0, ~tem, 0]))
    out = list(state)
    for a, b in zip(off[::2], off[1::2]):
        short = b - a <= limit and a > 0 and b < len(tem) and not any(a <= c <= b for c in cuts)
        out[a:b] = ["estimada" if short else "ausente"] * (b - a)
    return out


def nearest(A, B):
    """Giro que leva os pontos A para B."""
    U, _, V = np.linalg.svd(A.T @ B)
    return V.T @ np.diag([1, 1, np.linalg.det(V.T @ U.T)]) @ U.T


def carry(gap, solid, cuts=(), fade=12):
    """Correção medida nas pontas firmes, levada para dentro do trecho: liga as duas pontas ou some aos poucos."""
    n, out, idx = len(gap), np.zeros_like(gap), np.flatnonzero(solid)
    shot = np.searchsorted(cuts, np.arange(n), side="right")
    left, right = S.frame_neighbors(n, idx, shot)
    for i in np.flatnonzero(~solid):
        ends = [(gap[e], abs(e - i)) for e in (left[i], right[i]) if e >= 0]
        if len(ends) == 2:
            (p, u), (q, v) = ends
            near = p * v / (u + v) + q * u / (u + v)
            out[i] = near * max(0., 1 - min(u, v) / fade)
        elif ends:
            out[i] = ends[0][0] * max(0., 1 - ends[0][1] / fade)
    return out


def whole(lens, tem, sizes, zoom=None):
    """Quadros em que o recorte está inteiro: não encosta na borda nem encolhe por algo na frente."""
    n = len(tem)
    k = np.ones(n) if zoom is None else np.asarray(zoom, float)
    raw = lens.c + (sizes[:, 3:7].reshape(n, 2, 2) - lens.c) * k[:, None, None]
    with np.errstate(invalid="ignore"):
        ok = tem & (raw[:, 0] > 3).all(1) & (raw[:, 1] < 2 * np.asarray(lens.c) - 3).all(1)
        side = np.sqrt(np.maximum((sizes[:, 5] - sizes[:, 3]) * (sizes[:, 6] - sizes[:, 4]), 1e-6))
    out = ok.copy()
    for i in np.flatnonzero(ok):
        q = slice(max(0, i - 7), i + 8)
        out[i] = abs(np.log(side[i] / np.median(side[q][ok[q]]))) < .12 + 2 / (side[i] * k[i])       # um pixel pesa mais no recorte pequeno
    return out


def shade(lens, head, R, box):
    """Centro 3D da cabeça lido só pelo recorte, sabendo o giro."""
    l, r, up = np.moveaxis(head.ends(R), -1, 0)
    x0, y0, x1 = np.moveaxis(np.asarray(box, float)[..., :3], -1, 0)
    k = np.maximum(x1 - x0, 1e-3) / (r - l)         # pixels por metro
    return lens.ray(np.stack([(x0 + x1) / 2 - k * (l + r) / 2, y0 - k * up], -1)) * (lens.f / k)[..., None]


def onward(lens, R, t, known, X, O, land, head, box, good, tem):
    """Vai do último quadro com rosto para fora, um a um: os pontos já pousados dão a pose e os novos pousam nela.

    Sem isso, o cabelo que só aparece depois da virada pousaria como se a cabeça não tivesse girado.
    O contorno do recorte segura o lugar: ponto que desliza no cabelo não arrasta a cabeça para fora dele.
    """
    n, seen = len(R), np.isfinite(O[..., 0])
    idx = np.flatnonzero(known)
    shot = np.searchsorted(lens.cuts, np.arange(n), side="right")
    away, side = S.nearest_frame(n, idx, shot, missing=10**6)
    R, t, X = R.copy(), t.copy(), X.copy()
    held = np.zeros(n, bool)
    edge = lambda P, M: lens.project(P)[[0, 0, 1]] + head.ends(M) * lens.f / P[2]
    for i in np.argsort(away, kind="stable"):
        if not tem[i] or away[i] >= 10**6:
            continue
        if away[i]:
            j = i - np.sign(i - side[i])
            start = R[j]
            goal = head.middle(R[j], t[j])
            if good[i]:
                goal = shade(lens, head, start, box[i]) if not good[j] else goal + shade(lens, head, start, box[i]) - shade(lens, head, start, box[j])
            q = np.flatnonzero(np.isfinite(X[:, 0]) & seen[:, i])
            M, P0 = start, goal.copy()
            if len(q) >= 6:
                arm, unit = X[q] - head.C, lens.f / goal[2]
                lim = max(2., .02 * (box[i, 2] - box[i, 0]))
                for step in range(12):
                    A = arm @ M.T
                    P = A + P0
                    e = lens.project(P) - O[q, i]
                    w = 1 / (1 + (np.linalg.norm(e, axis=1) / (lim * (3 if step < 4 else 1)))**2)
                    J = np.zeros((len(q), 2, 3))
                    J[:, 0, 0] = J[:, 1, 1] = lens.f / P[:, 2]
                    J[:, :, 2] = -lens.f * P[:, :2] / P[:, 2:]**2
                    G = np.concatenate([J @ -S.cross(A), J], -1)
                    soft = np.r_[np.full(3, 1 / np.radians(12)), unit / 12, unit / 12, 1 / (.03 * goal[2])]**2
                    H = np.einsum("p,pki,pkj->ij", w, G, G) + np.diag(soft)
                    g = np.einsum("p,pki,pk->i", w, G, e) + soft * np.r_[S.rvec(M @ start.T), P0 - goal]
                    if good[i]:
                        r = edge(P0, M) - box[i, [0, 2, 1]]
                        K = np.stack([(edge(P0 + d[3:], S.rodrigues(d[:3])[0] @ M) - r - box[i, [0, 2, 1]]) / 1e-4 for d in np.eye(6) * 1e-4], 1)
                        v = len(q) / 6 / (1 + (r / (3 * lim))**2) / 4
                        H, g = H + K.T @ (K * v[:, None]), g + K.T @ (r * v)
                    d = -np.linalg.solve(H, g)
                    M, P0 = S.rodrigues(d[:3])[0] @ M, P0 + d[3:]
                held[i] = (np.linalg.norm(lens.project(arm @ M.T + P0) - O[q, i], axis=1) < 1.5 * lim).sum() >= 6
            R[i], t[i] = M, P0 - M @ head.C
        new = np.flatnonzero(seen[:, i] & ~np.isfinite(X[:, 0]))
        if len(new):
            X[new] = land(new, i, R[i], t[i])
    return R, t, X, held


def turned(lens, R, t, face, solid, tem, sizes, zoom=None, body=None, head=None, height=None):
    """Quadros sem rosto nem pontos: o recorte dá lugar e distância, o corpo dá o giro.

    Devolve (R, t, quais quadros tiveram lugar medido, quais tiveram giro medido).
    """
    n, none = len(tem), np.zeros(len(tem), bool)
    todo = tem & ~solid
    if not todo.any() or not head.fitted:
        return R, t, none, none
    good = whole(lens, tem, sizes, zoom)
    idx = np.flatnonzero(solid)
    shot = np.searchsorted(lens.cuts, np.arange(n), side="right")
    # Ligar duas leituras firmes erra pouco perto delas; as leituras fracas ganham peso no meio do trecho.
    left, right = S.frame_neighbors(n, idx, shot, strict=True)
    f = np.arange(n)
    far = np.minimum(np.where(left >= 0, f - left, n), np.where(right >= 0, right - f, n))
    far = np.where(far == n, 99, far).astype(float)
    far[(left < 0) | (right < 0)] *= 3
    spot, turn = good & todo, none.copy()
    mid = np.einsum("tij,j->ti", R, head.C) + t
    if body is not None:
        H = body - body.mean(1, keepdims=True)
        ok = np.isfinite(H).all((1, 2))
        q = face & solid & ok
        if q.sum() >= 20:
            shape = np.mean(np.einsum("tji,tpj->tpi", R[q], H[q]), 0)
            Q = np.array([nearest(shape, H[i]) if ok[i] else np.eye(3) for i in range(n)])
            miss = np.array([np.linalg.norm(S.rvec(Q[i] @ R[i].T)) for i in np.flatnonzero(q)])
            if np.degrees(np.median(miss)) < 25:                # o corpo lido é mesmo desta cabeça
                turn = ok & todo
                gap = np.array([S.rvec(R[i] @ Q[i].T) if ok[i] else np.zeros(3) for i in range(n)])
                gap = carry(gap, solid & ok, lens.cuts)
                trust = (far * 1.3)**2 / ((far * 1.3)**2 + 16**2)
                for i in np.flatnonzero(turn):
                    R[i] = S.rodrigues(trust[i] * S.rvec(S.rodrigues(gap[i])[0] @ Q[i] @ R[i].T))[0] @ R[i]
                R = calm(R, turn)
    if spot.any():
        place = shade(lens, head, R, np.nan_to_num(sizes[:, 3:7]))
        # Seguida só por pontos, a cabeça pode escorregar para longe sem mudar de tamanho na imagem: aí vale o contorno.
        with np.errstate(all="ignore"):
            size = place[:, 2] * np.exp(carry(np.log(mid[:, 2:] / place[:, 2:]), face & solid & good, lens.cuts, fade=6)[:, 0])
            slid = solid & ~face & good & (np.abs(np.log(mid[:, 2] / size)) > SLIDE)
        slid = np.convolve(np.r_[[0] * 3, slid, [0] * 3], np.ones(7), "valid").astype(bool) & solid & ~face & good
        mid = np.where(slid[:, None], mid * (size / mid[:, 2])[:, None], mid)
        place[~good] = mid[~good]
        place = place + carry(mid - place, solid & good, lens.cuts, fade=6)
        trust = (far * .004)**2 / ((far * .004)**2 + .05**2)
        z = np.exp((1 - trust) * np.log(mid[:, 2]) + trust * np.log(place[:, 2]))
        z = walk(z, (sizes[:, 5:7] - sizes[:, 3:5]).max(1), solid, spot, todo, zoom, lens.cuts, height, slid)
        mid = np.where(slid[:, None], mid * (z / mid[:, 2])[:, None], mid)
        mid = np.where(todo[:, None], place * (z / place[:, 2])[:, None], mid)
        # Quadro sem recorte no meio do trecho: a distância passa pelos vizinhos já corrigidos.
        for s in np.unique(shot[tem]):
            j, k = np.flatnonzero(~tem & (shot == s)), np.flatnonzero(tem & (shot == s))
            j = j[(j > k[0]) & (j < k[-1])]
            mid[j] *= (np.interp(j, k, mid[k, 2]) / mid[j, 2])[:, None]
    return R, mid - np.einsum("tij,j->ti", R, head.C), spot, turn


SLIDE = .1           # diferença de distância, em proporção, entre os pontos e o contorno que já não é erro de leitura
TINY = 25.           # px do vídeo: abaixo disso a cabeça é uma mancha


def walk(z, size, solid, spot, todo, zoom=None, cuts=(), height=None, slid=None, read=1.5, push=8., pose=.06, fps=30.):
    """Distância de quem é visto pequeno: 1 px a mais no recorte muda muito a distância, e gente não anda aos trancos.

    z e size já vêm sem o zoom; height vem como no vídeo. size: lado do recorte. read: erro do recorte em pixels do vídeo; ele se repete em quadros seguidos.
    push: aceleração possível, em m/s², que dura cerca de meio segundo. height: altura da pessoa inteira onde foi achada, régua muito maior
    que a cabeça; a passada a muda pouco (pose).
    """
    from scipy.linalg import solveh_banded
    zoom = np.ones(len(z)) if zoom is None else np.asarray(zoom, float)
    height = np.full(len(z), np.nan) if height is None else height
    slid = np.zeros(len(z), bool) if slid is None else slid
    todo = todo | slid
    out, shot = z.copy(), np.searchsorted(cuts, np.arange(len(z)), side="right")
    px = np.maximum(np.nan_to_num(size) * zoom, 1)
    fine = np.isfinite(z) & (z > 0)
    rule = np.log(zoom / height)                                    # distância a menos de uma constante: a altura da pessoa
    sure = np.isfinite(rule) & fine & (solid | spot) & (px > 25)
    rule += np.median(np.log(np.where(fine, z, 1.))[sure] - rule[sure]) if sure.sum() >= 3 else np.nan
    for s in np.unique(shot[todo]):
        fr = np.flatnonzero(shot == s)
        ok = (solid | spot)[fr] & fine[fr] & (np.nan_to_num(size[fr]) > 0)
        if ok.sum() < 5:
            continue
        x = np.log(np.where(ok, z[fr], 1.))
        near = np.where(solid[fr] & ~slid[fr], np.maximum(.003, read / px[fr]), 8 * read / px[fr])      # o erro do contorno se repete por muitos quadros
        g = np.isfinite(rule[fr])
        b, wide = np.where(g, rule[fr], 0), g / pose**2
        bend = 1 / (push / fps**2 * np.sqrt(fps / 2) / np.exp(np.median(x[ok])))**2 * np.ones(max(len(fr) - 2, 0))
        w = ok / near**2
        if (g & ok).sum() >= 3:                 # parte da régua grande; a cabeça só refina
            w = w * np.where(solid[fr], 1, 1e-3)
        for _ in range(12):
            y = solveh_banded(S._bands(w + wide, bend), w * x + wide * b, lower=True)
            w = ok / near**2 / np.where(solid[fr], 1, 1 + ((y - x) / (2.5 * near))**2)
            wide = g / pose**2 / (1 + ((y - b) / (2.5 * pose))**2)
        use = todo[fr]
        # Os quadros firmes ficam como estão: a passagem para eles é gradual.
        kept = np.flatnonzero(solid[fr] & ~slid[fr])
        if len(kept):
            k = np.arange(len(fr))
            away = np.abs(k[:, None] - kept)
            at = kept[away.argmin(1)]
            y = y + (x - y)[at] * np.exp(-away.min(1) / 6)
        out[fr[use]] = np.exp(y[use])
    return out


def calm(R, soft, rounds=6):
    """Tira o tremor da leitura fraca de giro sem mexer nos quadros firmes."""
    R = R.copy()
    for _ in range(rounds):
        old = R.copy()
        for i in np.flatnonzero(soft):
            a, b = old[max(0, i - 1)], old[min(len(R) - 1, i + 1)]
            step = S.rvec(a @ old[i].T) + S.rvec(b @ old[i].T)
            if np.linalg.norm(step) < 2:
                R[i] = S.rodrigues(step / 4)[0] @ old[i]
    return R


def solve_head(lens, face, O, seed, tem, sizes, zoom=None, body=None, height=None):
    """Cabeça: a malha do rosto manda onde foi lida, os pontos do recorte ligam o resto."""
    n = len(tem)
    known = np.array([s not in ("ausente", "estimada") for s in face["estado"]]) & tem
    # A cabeça lida precisa cair no recorte: outra pessoa não serve.
    at = lens.project(face["R"] @ HEAD + face["t"])
    box = sizes[:, 3:]
    known &= ((at > box[:, :2]) & (at < box[:, 2:])).all(1)
    if known.sum() < 3:
        return None
    R, t = between(face["R"], face["t"], known, lens.cuts)
    good = whole(lens, tem, sizes, zoom)
    head = Skull(face).fit(lens, face["R"][known & good], face["t"][known & good], sizes[known & good, 3:7])
    V, F = head.mesh()
    idx = np.flatnonzero(known)
    X = np.full((len(O), 3), np.nan)
    seen = np.isfinite(O[..., 0])

    def land(j, f, R, t):
        return (S.hit(np.zeros(3), lens.ray(O[j, f]), V @ R.T + t, F)[0] - t) @ R
    guide, held, far = np.full((1, n, 2), np.nan), np.zeros(n, bool), None
    if head.fitted and len(O):
        R, t, X, held = onward(lens, R, t, known, X, O.astype(float), land, head, sizes[:, 3:7], good, tem)
        k = np.isfinite(X[:, 0])
        X[k] = refit(lens, R, t, X[k], O[k].astype(float), .012)       # cada ponto fica no lugar que serve a todos os quadros
        soft = held & good
        mid = np.einsum("tij,j->ti", R, head.C) + t
        guide[0, soft] = lens.project(mid)[soft]
        far = np.where(soft, mid[:, 2] - np.einsum("tij,j->ti", R, head.C)[:, 2], np.nan)
    elif len(O):
        # Cada ponto pousa na cabeça no quadro visível mais perto de uma leitura do rosto.
        away = S.nearest_frame(n, idx)[0]
        at = np.array([np.flatnonzero(s)[np.argmin(away[s])] for s in seen])
        for f in np.unique(at):
            j = np.flatnonzero(at == f)
            X[j] = land(j, f, R[f], t[f])
    k = np.isfinite(X[:, 0])
    X, O = X[k], O[k].astype(float)
    P = np.einsum("tij,pj->pti", face["R"], face["vertices"][S.STABLE]) + face["t"]
    marks = np.where(known[None, :, None], lens.project(P), np.nan)
    allX, allO = np.r_[X, face["vertices"][S.STABLE], head.C[None]], np.concatenate([O, marks, guide])
    w = np.r_[np.full(len(X), .5), np.full(len(S.STABLE), 1.), 1.]        # o último é o centro lido pelo recorte
    cut = np.r_[np.full(len(allX) - 1, 1.5), 8.][:, None]
    R, t, Y, d = S.rigid_bundle(lens, R, t, allX, allO, w, rounds=12, prior=.012, cut=cut, far=far, ease=S.agility(R, t, known | held, lens.f))
    d = d[:len(X)]
    _, err, good = S.quality(d)
    mesh = [e for e in face["erro_px"]]
    state = ["medida" if known[i] or g >= 6 else "estimada" for i, g in enumerate(good)]
    err = [mesh[i] if known[i] and mesh[i] is not None else e for i, e in enumerate(err)]
    wide = (sizes[:, 5:7] - sizes[:, 3:5]).max(1) * (1 if zoom is None else np.asarray(zoom, float))
    tiny = tem & ~(wide >= TINY)                 # poucos pontos em poucos pixels dão o lugar, não o giro nem a distância
    solid = np.array([x == "medida" for x in state]) & ~tiny
    state = ["estimada" if q and x == "medida" else x for x, q in zip(state, tiny)]
    good_ = [0 if q else g for g, q in zip(good, tiny)]
    R, t, spot, turn = turned(lens, R, t, known, solid, tem, sizes, zoom, body, head, height)
    state = ["detectada" if a else x for x, a in zip(state, spot)]     # lugar medido; o giro diz de onde veio em origem_rotacao
    box = np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]) * head.size + head.C
    return dict(movimento="rigido", R=R, t=t, pontos=box, centro=np.einsum("tij,j->ti", R, head.C) + t, estado=state,
                erro_px=err, origem_rotacao=["rosto" if q else "pontos" if g >= 6 else "corpo" if b else "ligacao" for q, g, b in zip(known & ~tiny, good_, turn)])


def follow_head(face, heads, *, recovery="off"):
    """Rosto virado para trás ou pequeno demais: ele está preso à cabeça seguida."""
    for h in heads[:1]:
        if recovery != "off":
            visible = {int(box[0]) for box in h.get("caixas", ())}
            rotation = h.get("origem_rotacao", ())
            supported = []
        for i, (a, b) in enumerate(zip(face["estado"], h["estado"])):
            if a not in ("estimada", "ausente"):
                continue
            if recovery != "off":
                if i not in visible or b not in ("medida", "detectada") or i >= len(rotation) or rotation[i] not in ("pontos", "corpo"):
                    continue
                supported.append(i)
            face["R"][i], face["t"][i] = h["R"][i], h["t"][i]
            face["erro_px"][i] = None if recovery != "off" else h["erro_px"][i]
            face["estado"][i] = "estimada" if recovery != "off" else "detectada" if b == "medida" else b
        if recovery != "off" and supported:
            face["apoio_cabeca"] = supported


def solve_rigid(lens, O, seed, tem, sizes, Zp, z):
    """Peça rígida sem modelo prévio: a forma nasce dos pontos vistos e cresce quando a peça gira.

    z: distância do centro por quadro. Zp: relevo relativo de cada ponto (profundidade / centro).
    Devolve None quando um quarto dos pontos, fora da conta, não confirma que ela é rígida.
    """
    n = len(tem)
    O = O.astype(float)
    seen = np.isfinite(O[..., 0]) & tem
    if len(O) < 12 or seen.sum(0).max() < 10:
        return None
    ease = np.ones(n)
    center = lens.ray(sizes[:, 1:3]) * z[:, None]
    near = lambda f: O[seen[:, f], f] - sizes[f, 1:3]
    reach = np.array([np.percentile(np.linalg.norm(near(f), axis=1), 90) if seen[:, f].sum() >= 10 else 0 for f in range(n)])
    ref = int(np.argmax(np.minimum(seen.sum(0), 80) * np.minimum(reach, 60)))
    X = np.full((len(O), 3), np.nan)

    def lift(j, f, R, t):
        rel = np.where(np.isfinite(Zp[j, f]), Zp[j, f], 1.)
        X[j] = (lens.ray(O[j, f]) * (z[f] * np.clip(rel, .8, 1.25))[:, None] - t) @ R
    R, t = np.repeat(np.eye(3)[None], n, 0), center.copy()
    ok = np.zeros(n, bool)
    lift(np.flatnonzero(seen[:, ref]), ref, R[ref], t[ref])
    ok[ref] = True
    for step in (1, -1):
        last = ref
        for i in range(ref + step, n if step == 1 else -1, step):
            if not tem[i]:
                continue
            R[i], t[i] = R[last], center[i] + R[last] @ np.zeros(3)
            q = np.isfinite(X[:, 0]) & seen[:, i]
            if q.sum() >= 6:
                good, rv, tv, inside = cv2.solvePnPRansac(X[q], O[q, i], lens.K, None, cv2.Rodrigues(R[last])[0], t[last][:, None].copy(), True, 80, 3.)
                if good and inside is not None and len(inside) >= 6 and .5 * z[i] < tv[2, 0] < 2 * z[i]:
                    R[i], t[i], ok[i] = cv2.Rodrigues(rv)[0], tv.ravel(), True
                    last = i
            new = seen[:, i] & ~np.isfinite(X[:, 0])
            if new.any() and ok[i]:
                lift(np.flatnonzero(new), i, R[i], t[i])
    have = np.isfinite(X[:, 0])
    R, t = between(R, t, ok, lens.cuts)
    ease = S.agility(R, t, ok, lens.f)
    idx = np.flatnonzero(have)
    hold = idx[::4]
    fit = np.setdiff1d(idx, hold)
    prior = .08 * float(np.median(z[tem]))
    obs = np.where(seen[..., None], O, np.nan)
    if len(fit) < 10:
        return None
    pull = lambda j: dict(rounds=14, prior=prior, accel=(.3, .6), ease=ease)
    R2, t2, Y, _ = S.rigid_bundle(lens, R, t, X[fit], obs[fit], np.ones(len(fit)), **pull(fit))
    # A prova: a forma dos pontos reservados é ajustada só nos quadros pares e conferida nos ímpares.
    odd = np.arange(n) % 2 == 1
    half = np.where((seen & ~odd)[..., None], O, np.nan)[hold]
    Xh = refit(lens, R2, t2, X[hold], half, prior)
    e = np.linalg.norm(lens.project(np.einsum("tij,pj->pti", R2, Xh) + t2) - np.nan_to_num(O[hold]), axis=-1)
    e = e[seen[hold] & odd]
    side = float(np.median(np.sqrt(sizes[tem, 0])))
    test = float(np.median(e)) if len(e) else np.inf
    rigid = len(e) >= 20 and (e < max(3., .035 * side)).mean() > .65
    R, t, Y, d = S.rigid_bundle(lens, R2, t2, X[idx], obs[idx], np.ones(len(idx)), **pull(idx))
    if rigid:       # em pele lisa o ponto escorrega aos poucos: vira vários pontos de vida curta
        who, views = pieces(obs[idx], d)
        if len(who) > len(idx):
            R, t, Y, d = S.rigid_bundle(lens, R, t, Y[who], views, np.ones(len(who)), **dict(pull(idx), rounds=30))
            idx = idx[who]
    _, err, good = S.quality(d, max(2.5, .02 * side))
    return dict(rigido=bool(rigid), teste=round(test, 2), R=R, t=t, pontos=Y, d=d, erro_px=err, bons=np.array(good), usados=idx)


def pieces(obs, d, limit=1.2, life=60):
    """Corta em pedaços as trilhas longas que a pose não explica. Devolve (dono de cada pedaço, leituras)."""
    who, views = [], []
    for p, (o, e) in enumerate(zip(obs, d)):
        fr = np.flatnonzero(np.isfinite(o[:, 0]))
        k = max(1, round(len(fr) / life)) if np.isfinite(e).any() and np.nanmedian(e) > limit else 1
        for q in np.array_split(fr, k):
            v = np.full_like(o, np.nan)
            v[q] = o[q]
            who.append(p)
            views.append(v)
    return np.array(who, int), np.array(views)


def refit(lens, R, t, X, obs, prior, rounds=6):
    """Só a posição dos pontos, com a pose fixa."""
    seen = np.isfinite(obs[..., 0])
    X0, X = X.copy(), X.copy()
    for _ in range(rounds):
        P = np.einsum("tij,pj->pti", R, X) + t
        z = np.maximum(P[..., 2], 1e-4)
        e = np.where(seen[..., None], lens.project(P) - np.nan_to_num(obs), 0)
        W = seen / (1 + (np.linalg.norm(e, axis=-1) / 2)**2)
        J = np.zeros((*z.shape, 2, 3))
        J[..., 0, 0] = J[..., 1, 1] = lens.f / z
        J[..., 0, 2], J[..., 1, 2] = -lens.f * P[..., 0] / z**2, -lens.f * P[..., 1] / z**2
        J = np.einsum("ptki,tij->ptkj", J, R)
        A = np.einsum("pt,ptki,ptkj->pij", W, J, J) + np.eye(3) / prior**2
        b = np.einsum("pt,ptki,ptk->pi", W, J, e) + (X - X0) / prior**2
        X = X - np.linalg.solve(A, b[..., None])[..., 0]
    return X


def outline(m, scale):
    """Contorno de 48 pontos por quadro, em pixels do original."""
    out = np.full((len(m), 48, 2), np.nan)
    for f in np.flatnonzero(m.any((1, 2))):
        poly = D.contour_only(m[f])
        if len(poly) < 48:
            loop = np.r_[poly, poly[:1]]
            d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(loop, axis=0), axis=1))]
            s = np.linspace(0, d[-1], 49)[:-1]
            poly = np.stack([np.interp(s, d, loop[:, a]) for a in (0, 1)], 1)
        out[f] = (poly + .5) / scale - .5
    return out


def beside(row, grip, Y, t, others, arm=.7, ease=10):
    """Mão achada só pela lupa não tem tamanho que diga a distância: fica à da cabeça da mesma pessoa, no máximo a um braço dela."""
    head = next((np.asarray(a["centro"], float)[:, 2] for r, a in others if r["nome"] in HEADS and a.get("movimento") == "rigido"), None)
    if head is None:
        return t
    mid = Y.mean(0) @ grip["R"].transpose(0, 2, 1)
    c, f = t + mid, np.arange(len(t))
    tied = grip["tem"] & np.array([o == "ligacao" for o in grip["origem"]])
    far = tied & row.get("lupa", np.zeros(len(t), bool))
    if row.get("guia") is not None or far.any():        # a mão é desta pessoa: fora do alcance do braço, a distância estimada está errada
        far |= grip["tem"] & np.isfinite(head) & (np.abs(c[:, 2] - head) > arm)
    if not far.any():
        return t
    read = grip["tem"] & ~tied & ~far & np.isfinite(head)
    off = np.clip(c[read, 2] - head[read], -arm, arm)
    lone = far & (np.abs(f[:, None] - f[read]).min(1, initial=len(t) + ease + 1) > ease)      # longe de qualquer leitura não há por que afastá-la da pessoa
    k = np.r_[f[read], f[lone]]
    order = np.argsort(k)
    z = head + np.interp(f, k[order], np.r_[off, np.zeros(lone.sum())][order])
    far &= np.isfinite(z)
    t = t.copy()
    t[far] = c[far] * (z[far] / c[far, 2])[:, None] - mid[far]
    return t


ORGANIC = S.LIVING | {
    "irregular object",
    "bear", "giraffe", "rabbit", "mouse", "tiger", "monkey", "snake", "lizard", "turtle", "sheep",
    "cloth", "textile", "flag", "towel", "scarf", "t-shirt", "tee shirt", "blanket", "ribbon",
}
NOMINAL_SOLIDS = {"cone", "torus", "egg", "cylinder", "convex object", "box", "laptop", "book", "microphone", "car", "tool", "bottle", "cup", "ball", "toy"}


def organic_track(out, lens, observations, relative_depth, depth, present, seed=None):
    """Represent deformable targets with visible trajectories and depth inferred per shot."""
    shots = lens.shots(len(present))
    seen = np.isfinite(observations).all(axis=2) & present[None, :] & (np.isfinite(depth) & (depth > 0))[None, :]
    if seed is not None:
        seed = np.asarray(seed, int)
        if seed.shape == (len(seen),):
            planted = (seed >= 0) & (seed < len(shots))
            seen &= planted[:, None] & (shots[np.clip(seed, 0, len(shots) - 1), None] == shots[None, :])
    count = seen.sum(axis=1)
    keep = np.flatnonzero(count)
    ranked = keep[np.argsort(-count[keep], kind="stable")]
    from areas_interaction import CORD, PAGE
    if len(ranked)>256 and out.get("nome") in CORD | PAGE:
        # Reserve part of the fixed budget for brief observations during bends and re-entry.
        chosen = ranked[:128].tolist()
        coverage = seen[chosen].sum(axis=0)
        available = count>=2
        available[chosen] = False
        eligible = seen[available].any(axis=0)
        while len(chosen)<256 and eligible.any():
            f = np.argmin(np.where(eligible,coverage,np.inf))
            candidates = np.flatnonzero(available & seen[:,f])
            if not len(candidates):
                eligible[f]=False
                continue
            j = candidates[np.argmax(count[candidates])]
            chosen.append(j)
            available[j]=False
            coverage += seen[j]
        keep = np.sort(list(dict.fromkeys(chosen+ranked.tolist()))[:256])
    else:
        keep = np.sort(ranked[:256])
    if not len(keep):
        return out
    # A zero is only a serialization placeholder. Every reader must honor visivel.
    live = np.zeros((len(present), len(keep), 3))
    vis = seen[keep].T
    depth_seen = np.isfinite(relative_depth) & (relative_depth > 0) & seen
    for j, track in enumerate(keep):
        frames = np.flatnonzero(seen[track])
        groups = np.split(frames, np.flatnonzero((np.diff(frames) > 1) | (np.diff(shots[frames]) != 0)) + 1)
        for group in groups:
            measured = group[depth_seen[track, group]]
            relative = np.interp(group, measured, relative_depth[track, measured]) if len(measured) else np.ones(len(group))
            live[group, j] = lens.ray(observations[track, group]) * (depth[group] * relative)[:, None]
    states = np.asarray(out.get("estado", np.where(present, "detectada", "ausente")), dtype=object).copy()
    states[present] = np.where(vis.any(axis=1), "detectada", "estimada")[present]
    states[~present] = "ausente"
    out.update(movimento="organico", pontos_vivos=live, visivel=vis.astype(int),
               profundidade_lida=depth_seen[keep].T.astype(int), estado=states.tolist())
    return out


def solve_target(row, lens, depth, faces=(), camera=None, others=(), *, deformable=True, solids=True, force_deformable=False, recovery="off"):
    """Um alvo seguido vira uma área do resultado: posição em todo quadro em que ele aparece."""
    name, tem, sizes, O, seed = (row[k] for k in ("nome", "tem", "medidas", "trilhas", "plantio"))
    from areas_hand import NAMES as HANDS, held, solve_grip
    n = len(tem)
    anatomy = name in HEADS or name in HANDS or name == "person"
    bridge_limit = 0 if recovery != "off" and anatomy else 5
    base = dict(tipo="objeto", nome=name, caixas=np.c_[np.flatnonzero(tem), sizes[tem, 3:]], conferencia=row["conferencia"], recorte=row["recorte"])
    if row.get("linhas_tela"):
        base["linhas_tela"] = row["linhas_tela"]
    if solids and not force_deformable:
        from areas_ball import solve_ball

        sphere = solve_ball(row, lens, depth, camera)
        if sphere:
            return {**base, **sphere}
    if name in HEADS:
        fits = [h for h in (solve_head(lens, f, O, seed, tem, sizes, row.get("zoom"), row.get("corpo"), row.get("altura")) for f in faces) if h]
        if fits:
            h = max(fits, key=lambda h: h["origem_rotacao"].count("rosto"))
            return dict(base, **dict(h, estado=lens.absent(bridge(h["estado"], tem, limit=bridge_limit, cuts=lens.cuts), tem)))
    near = held(row, others, camera) if name in HANDS else None
    slack = .08
    if name in HANDS and not np.isfinite(near).any() and row.get("guia") is not None:      # mão vazia de dono conhecido: a um braço da cabeça dele
        own = next((np.asarray(a["centro"], float)[:, 2] for r, a in others if r["nome"] in HEADS and a.get("movimento") == "rigido"), None)
        if own is not None:
            near, slack = own, float(np.clip(.35 / np.nanmedian(own[tem]), .01, .25))
    grip = solve_grip(row, lens, lens.cuts, near=near, slack=slack) if name in HANDS else None
    if grip:                                    # trechos que não são mão saem do alvo
        tem = grip["tem"]
        sizes = np.where(tem[:, None], sizes, np.nan)
        base["caixas"] = np.c_[np.flatnonzero(tem), sizes[tem, 3:]]
    if not tem.any():
        return dict(base, movimento="posicao", centro=np.zeros((n, 3)), estado=["ausente"] * n)
    # Distância: leitura da imagem nos quadros-chave, ligada pela mudança de tamanho.
    refs, Zp = np.full(n, np.nan), np.full(O.shape[:2], np.nan)
    if depth:
        for i, f in enumerate(depth.f):
            q = np.isfinite(O[:, f, 0]) & tem[f]
            if q.sum() >= 6:
                v = depth.raw(i, O[q, f]) * depth.scale[i]
                if np.median(v) > 0:
                    refs[f] = np.log(np.median(v))
                    Zp[q, f] = v / np.median(v)
    if not np.isfinite(refs).any():
        refs[np.flatnonzero(tem)[0]] = 0.
    z = np.exp(distance(refs, growth(O), tem, cuts=lens.cuts))
    from areas_interaction import CORD, PAGE, ROD, rod_pose
    if solids and not force_deformable and name in ROD | {"tool","instrument","object"} and "m" in row:
        rod=rod_pose(row,lens,z)
        if rod is not None:
            return {**base,**rod}
    if deformable and (name in ORGANIC | CORD | PAGE or force_deformable) and name not in HANDS and name not in HEADS:
        # Locations used as anchors stay within the cut in which they were observed.
        centers = np.zeros((n, 3))
        shots = lens.shots(n)
        for shot in np.unique(shots[tem]):
            within = np.flatnonzero(shots == shot)
            visible = within[tem[within]]
            pixels = np.column_stack([np.interp(within, visible, sizes[visible, axis]) for axis in (1, 2)])
            centers[within] = lens.ray(pixels) * z[within, None]
        anchor = dict(base, movimento="posicao", centro=centers, estado=np.where(tem, "estimada", "ausente").tolist())
        return organic_track(anchor, lens, O, Zp, z, tem, seed)
    fill = lambda a: np.stack([np.interp(np.arange(n), np.flatnonzero(tem), c[tem]) for c in a.T], 1)
    sizes = fill(sizes)
    center = lens.ray(sizes[:, 1:3]) * z[:, None]
    out = dict(base, movimento="posicao", centro=center, estado=lens.absent(bridge(["medida"] * n, tem, limit=bridge_limit, cuts=lens.cuts), tem))
    from areas_card import PHONES, SHAPES, solve_card, visible_lines
    from areas_round import SHAPES as ROUND, solve_round

    if solids and name in PHONES and "m" in row:
        outlines = visible_lines(row["m"], row["escala"], row.get("maos") or {}, tem, lens.cuts)
        if outlines:
            out["_bordas_geometria"] = outlines
    card = solve_card(row, lens, z, camera) if name in SHAPES else None
    if name in ROUND:
        card = solve_round(row, lens, z, camera, lens.cuts)
        if card and recovery != "off":
            from areas_recheck import retry_round
            retry_round(card, row, lens, z, camera, lens.cuts)
    if card:
        out.update(movimento="rigido", R=card["R"], t=card["t"], pontos=card["pontos"], centro=card["t"], erro_px=card["erro_px"],
                   estado=lens.absent(bridge(["medida" if g else "estimada" for g in card["bons"]], tem, limit=bridge_limit, cuts=lens.cuts), tem),
                   origem_rotacao=[("estampa" if name in ROUND else "contorno") if g else "ligacao" for g in card["bons"]])
        if solids:
            out["forma_rigida"] = "cilindro" if name in ROUND else "contorno"
        return out
    if grip:
        good = np.array([o != "ligacao" for o in grip["origem"]])
        spot = row["m"].any((1, 2)) & ~grip["fora"]         # lugar lido no recorte; só o giro é ligado, como origem_rotacao diz
        # Tamanho da mão na escala da cena: pelo objeto que ela segura ou, sem ele, pela profundidade.
        far = np.median((near / grip["t"][:, 2])[grip["junto"]]) if grip["junto"] is not None else np.median((z / grip["t"][:, 2])[good & tem])
        Y, t = grip["C"] * far, grip["t"] * far
        t = beside(row, grip, Y, t, others)
        out.update(movimento="rigido", R=grip["R"], t=t, pontos=Y, centro=t + Y.mean(0) @ grip["R"].transpose(0, 2, 1), erro_px=grip["erro_px"],
                   estado=lens.absent(bridge(["medida" if o == "textura" else "detectada" if g or q else "estimada" for o, g, q in zip(grip["origem"], good, spot)], tem, limit=bridge_limit, cuts=lens.cuts), tem),
                   origem_rotacao=grip["origem"], teste_rigido_px=grip["teste_px"], palma_fora=np.flatnonzero(grip["fora"] & tem), tamanho=float(far))
        return out
    hit = solve_rigid(lens, O, seed, tem, sizes, Zp, z)
    if hit:
        out["teste_rigido_px"] = hit["teste"]
    if hit and hit["rigido"]:
        Y, R, t = hit["pontos"], hit["R"], hit["t"]
        middle = np.median(Y, 0)
        good = hit["bons"] >= 6
        out.update(movimento="rigido", R=R, t=t, pontos=Y, centro=np.einsum("tij,j->ti", R, middle) + t, erro_px=hit["erro_px"],
                   estado=lens.absent(bridge(["medida" if g else "estimada" for g in good], tem, limit=bridge_limit, cuts=lens.cuts), tem),
                   origem_rotacao=["pontos" if g else "ligacao" for g in good])
    elif solids and (name in SHAPES or name in ROUND or name in NOMINAL_SOLIDS):
        from areas_place import fallback_solid

        dimensions = (sizes[tem, 5:7] - sizes[tem, 3:5]) * z[tem, None] / lens.f
        valid = np.isfinite(dimensions).all(axis=1) & (dimensions > 0).all(axis=1)
        if valid.any():
            w, h = np.median(dimensions[valid], axis=0)
            model, shape = fallback_solid(name, w, h)
            out.update(movimento="rigido", R=np.broadcast_to(np.eye(3), (n, 3, 3)).copy(), t=center.copy(),
                       pontos=model, forma_rigida=shape, origem_rotacao=["ligacao"] * n, erro_px=[None] * n,
                       estado=np.where(tem, "estimada", "ausente").tolist())
    elif deformable and hit:
        return organic_track(out, lens, O, Zp, z, tem, seed)
    return out


def disambiguate_limbs(rows, cuts=()):
    """Do not let a propagated foot turn into the foreground arm or hand."""
    upper = [r for r in rows if r["nome"] in ("arm","hand","left hand","right hand")]
    for foot in rows:
        if foot["nome"] != "foot" or not upper:
            continue
        shots = np.searchsorted(cuts, np.arange(len(foot["tem"])), side="right")
        anchors = [int(f) for f,q in foot["conferencia"] if q >= .55]
        for i in np.flatnonzero(foot["tem"]):
            m = foot["m"][i]
            for other in upper:
                if not other["tem"][i]:
                    continue
                o = other["m"][i]
                if np.count_nonzero(m & o) < .72*max(np.count_nonzero(m),np.count_nonzero(o)):
                    continue
                support = [int(f) for f,q in other["conferencia"] if q >= .55]
                def nearest(ids):
                    return min((abs(i-j) for j in ids if shots[j]==shots[i]),default=np.inf)
                if nearest(support) < nearest(anchors):
                    m[:] = False
                    foot["tem"][i] = False
                    break
    return [r for r in rows if r["nome"] != "foot" or r["tem"].any()]


def own_foot(rows, P, cuts=(), cache=None, log=print, hold=3):
    """Cada alvo de pé fica com um pé só. Quando os dois se cruzam o recorte pode passar de um para o outro;
    os tornozelos, calcanhares e pontas da pessoa dizem de que lado ele está em cada quadro.

    P: pontos do corpo por quadro, em pixels dos quadros. Alvos que nunca trocam de lado ficam como estão.
    """
    feet = [r for r in rows if r["nome"] == "foot" and r["tem"].any()]
    if not feet:
        return rows
    n = len(P)
    shot = np.searchsorted(cuts, np.arange(n), side="right")
    ends = np.stack([np.asarray(P, float)[:, [27, 29, 31]], np.asarray(P, float)[:, [28, 30, 32]]], 1)     # (quadros, lado, pontas, xy)
    sides = []
    for r in feet:
        lean = np.zeros(n)
        for f in np.flatnonzero(r["tem"]):
            y, x = np.nonzero(r["m"][f])
            d = np.linalg.norm(ends[f] - [x.mean(), y.mean()], axis=-1).min(1)
            if np.isfinite(d).all():
                lean[f] = (d[1] - d[0]) / max(d.sum(), 1e-6)       # +1 esquerdo, -1 direito
        side = np.zeros(n, int)
        for s in np.unique(shot):
            live = np.flatnonzero(r["tem"] & (shot == s))
            known = live[abs(lean[live]) > .15]
            # Um lado só vale se durar: leitura solta do corpo não divide o alvo.
            for run in np.split(known, np.flatnonzero(np.diff(lean[known] > 0)) + 1):
                if len(run) >= hold:
                    side[run] = 1 if lean[run[0]] > 0 else -1
            fixed = live[side[live] != 0]
            for f in live[side[live] == 0]:
                if len(fixed):
                    before, after = fixed[fixed < f][-1:], fixed[fixed > f][:1]
                    around = {int(side[g]) for g in (*before, *after)}
                    side[f] = around.pop() if len(around) == 1 else 0       # no meio da troca: os dois juntos, não é de ninguém
        sides.append(side)
    if not any(len(np.unique(side[(shot == s) & (side != 0)])) > 1 for side in sides for s in np.unique(shot)):
        return rows
    from areas_sensor import digest, save_part
    out = []
    for want in (1, -1):
        m, seen = np.zeros_like(feet[0]["m"]), {}
        for r, side in sorted(zip(feet, sides), key=lambda q: -len(q[0]["conferencia"])):
            for f in np.flatnonzero(side == want):
                if not m[f].any():
                    m[f] = r["m"][f]
                    seen.update({int(g): q for g, q in r["conferencia"] if int(g) == f})
        if m.any():
            bits = np.packbits(m.reshape(n, -1), 1)
            name = f"pe-{digest(bits)}.npz"
            if cache:
                save_part(Path(cache) / name, dict(m0=bits))
            out.append(dict(feet[0], m=m, tem=m.any((1, 2)), conferencia=np.array(sorted(seen.items()), float).reshape(-1, 2),
                            recorte=dict(feet[0]["recorte"], arquivo=name, parte="m0")))
    log("Pés: o recorte trocava de pé e foi separado por lado")
    at = next(i for i, r in enumerate(rows) if r is feet[0])
    rest = [r for r in rows if not any(r is x for x in feet)]
    before = sum(1 for r in rows[:at] if not any(r is x for x in feet))
    return rest[:before] + sorted(out, key=lambda r: int(r["tem"].argmax())) + rest[before:]


def distinct(rows, log=print, shared=.7, least=10):
    """Um alvo só uma vez: de dois recortes do mesmo nome, um quase todo dentro do outro em mais da metade
    dos quadros comuns, fica o que mais buscas confirmaram (a mão, e não a mão com o braço)."""
    out = []
    for r in sorted(rows, key=lambda r: -len(r["conferencia"])):
        for o in out:
            if r["nome"] != o["nome"]:
                continue
            both = np.flatnonzero(r["tem"] & o["tem"])
            if len(both) < least:
                continue
            from areas_masks import containment
            ratios = [containment(r["m"][i], o["m"][i]) for i in both]
            if np.median(ratios) > shared:
                log(f"{r['nome']}: recorte repetido descartado")
                break
        else:
            out.append(r)
    return [r for r in rows if any(r is o for o in out)]


def prepare(video, first, n, names, cache, cuts=(), log=print, prefer=None, people=(), body=None, way=None, alone=False, recovery="auto"):
    """Lê os quadros, segue os alvos e mede tudo o que a solução precisa. As imagens não ficam na memória."""
    from areas_again import reconnect, separate_candidates
    from areas_card import PHONES
    from areas_hand import NAMES as HANDS, once
    from areas_round import SHAPES as ROUND, crop, sharp
    import areas_evidence as evidence
    from areas_sensor import digest_stream, load_frames
    if recovery not in {"auto", "off", "dense"}:
        raise ValueError("recovery deve ser auto, off ou dense")
    source_tracks=way
    frames, scale, _, _ = load_frames(video, first, n, 1280)
    size = frames[0].shape[1::-1]
    guides, main = (), None
    if way is not None:
        from areas_way import Way
        gray = lambda f: cv2.cvtColor(frames[f], cv2.COLOR_BGR2GRAY)  # noqa: F821
        way = Way(*way, cuts, scale, gray)
    if body is not None:
        if way is not None:
            from areas_way import one_person
            P, W, C, out = one_person(body[0] * scale, body[1], body[2], way)
            body = P / scale, W, C
            if alone and out.any():
                log(f"Corpo: {out.sum()} leituras eram de outra pessoa")
        main = body[0][:, :11].mean(1) * scale if alone else None
        from areas_arms import arms
        guides = arms(*body, scale, size)
    pixels = digest_stream(frames) if cache else None
    rows, notes = track(frames, names, cache, pixels=pixels, cuts=cuts, log=log, prefer=prefer, guides=guides, way=way, main=main)
    if any("confirmed_instance" in d for _, d in names):
        from areas_visual_set import reconcile
        rows = reconcile(frames, rows, names, cache, cuts, log)
    from areas_interaction import separate_leaves
    if cache:
        rows = separate_leaves(rows,cache,cuts)
    rows = disambiguate_limbs(distinct(rows, log), cuts)
    if alone and body is not None:
        rows = own_foot(rows, body[0] * scale, cuts, cache, log)
    if alone and guides:
        from areas_near import extend
        extend(video, first, rows, guides, way, size, cuts, cache, log)
    if body is not None:        # nariz, olhos, orelhas e boca em 3D: o giro da cabeça quando o rosto some
        for r in rows:
            if r["nome"] in HEADS:
                r["corpo"] = np.asarray(body[1][:, :11], float)
    for r in rows:
        if r["nome"] in HEADS:
            r["altura"] = tall(r["m"], people, size, scale)
    hands = {}
    if people:
        for x, d in people:
            for f, v in (unpack(d, size) if x == "hand" else {}).items():
                hands[f] = np.any([m for m, s in v if s > .4] or [np.zeros(size[::-1], bool)], 0)
    # Also exclude fingers between detector keyframes when tracking a handheld object alone.
    handheld = PHONES.union(ROUND)
    extra = []
    if any(r["nome"] in handheld for r in rows) and not any(r["nome"] == "hand" for r in rows) and any(m.any() for m in hands.values()):
        extra, _ = track(frames, [(x,d) for x,d in people if x=="hand"], cache, cuts=cuts, log=log, way=way, pixels=pixels)
    if any(r["nome"] in handheld for r in rows):
        for other in rows + extra:
            if other["nome"] in HANDS:
                for f in np.flatnonzero(other["m"].any((1, 2))):
                    m = other["m"][f]
                    hands[f] = hands[f] | m if f in hands else m
    from areas_blocks import append_frame
    grays = []
    for frame in frames:
        grays = append_frame(grays, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), len(frames))
    for r in rows:
        if r["nome"] in HANDS:
            r["leituras"] = once(frames, r["m"], cache, log)
    del frames
    def rivals(row, f):
        for other in rows:
            if other is not row and other["nome"] == row["nome"] and other["tem"][f]:
                yield other["m"][f]
        # Reusa máscaras já produzidas pela detecção. Desempacota só o quadro consultado.
        for name, data in names:
            if name != row["nome"]:
                continue
            h, w = data["shape"]
            for item, bits in zip(data["obj"], data["obj_masks"]):
                if data["frames"][int(item[0])] == f and item[2] >= .4:
                    yield cv2.resize(np.unpackbits(bits, count=h * w).reshape(h, w), size, interpolation=cv2.INTER_NEAREST) > 0

    sequence, key = evidence.context(rows, names, scale, cuts, pixels, recovery) if cache else (None, None)
    from areas_progress import measured
    reused = 0
    for i, r in enumerate(measured(rows,"Recuperação · alvos|Recovery · targets")):
        eligible = r["nome"] not in PEOPLE and r["nome"] not in HEADS and r["nome"] not in HANDS
        path = Path(cache) / f"trilhas-{key}-{i}.npz" if cache else None
        saved = evidence.recover_part(path, n, recovery if eligible else None) if path else None
        if saved is not None:
            reused += 1
            r.update(saved)
        else:
            from areas_interaction import CORD
            r["trilhas"], r["plantio"] = trails(grays, r["m"], scale, cuts, filament=r["nome"] in CORD)
            if eligible:     # pele e rosto têm leitura própria
                r["trilhas"], r["recuperacao"] = reconnect(grays, r["m"], r["trilhas"], scale, cuts, mode=recovery, rivals=lambda f: rivals(r, f))
                count, linked = r["recuperacao"]["lacunas"], r["recuperacao"]["ligadas"]
                if linked:
                    dense_count = sum(e.get("metodo") == "fluxo_denso" for e in r["recuperacao"]["eventos"])
                    log(f"{r['nome']}: {linked}/{count} lacuna(s) religada(s), {dense_count} por fluxo denso")
            if r["nome"] in ("cell phone", "phone", "smartphone"):
                from screen_edges import phone_evidence, stable_lines
                r["linhas_tela"] = [[i, *line] for i, gray in enumerate(grays)
                                    if (line := phone_evidence(gray, r["m"][i], scale)) is not None]
                r["linhas_tela"] = stable_lines(r["linhas_tela"], cuts, scale)
            r["medidas"] = shape_of(r["m"], scale)
            if path:
                evidence.persist(path, r, log)
        r["escala"], r["maos"] = scale, hands
        if r["nome"] in ROUND or r["nome"] in HANDS:        # a estampa ou a pele é lida de novo na solução
            r["recortes"] = {f: crop(grays[f], r["m"][f]) for f in np.flatnonzero(r["m"].any((1, 2)))}
    if reused:
        log(f"Trilhas de {reused} alvo(s) reutilizadas")
    if recovery != "off":
        separate_candidates(grays, rows, scale, cuts, rivals)
    near = [r for r in rows if "recortes" in r and r["nome"] in HANDS]      # na lata o detalhe extra não melhora a prova e dobra o tempo
    for r, fine in zip(near, near and sharp(video, first, [r["m"] for r in near], scale) or ()):
        r["fino"] = fine
    from areas_link import relink
    masks = [r["m"] for r in rows]
    thick = np.ones((9, 9), np.uint8)
    hide = (lambda f: cv2.dilate(np.any([m[f] for m in masks], 0).astype(np.uint8), thick)) if masks else None
    links = evidence.background(cache, sequence, n, lambda: relink(grays, scale, hide, cuts), log)
    if source_tracks is not None:
        from areas_interaction import phases
        phases(rows,source_tracks[0],source_tracks[1],cuts,source_tracks[2])
    return rows, notes, links, body if alone else None


def tall(head, people, size, scale):
    """Altura, em pixels do vídeo, da pessoa inteira que tem esta cabeça, nos quadros de busca. nan onde ela sai do quadro ou não foi achada."""
    out = np.full(len(head), np.nan)
    w, h = size
    for f, v in unpack(next((d for x, d in people if x == "person"), None) or dict(shape=(1, 1), obj=(), obj_masks=(), frames=()), size).items():
        if not head[f].any():
            continue
        m, s = max(v, key=lambda q: (q[0] & head[f]).sum())
        x, y, a, b = bounds(m)
        top = np.flatnonzero(head[f].any(1))
        whole_ = x > 1 and y > 1 and x + a < w - 1 and y + b < h - 1
        # Em pé e inteira: a cabeça fica no alto e a pessoa tem de 5 a 9 cabeças.
        if whole_ and (m & head[f]).sum() > .6 * head[f].sum() and top.mean() < y + .3 * b and 4 < b / len(top) < 10:
            out[f] = b / scale
    return out


def without(data, rows, notes):
    """Fundo da câmera sem os pontos que passam dentro dos alvos seguidos."""
    tracks = data["tracks"]
    bg = np.flatnonzero(data["cls"] == 0)
    if not rows or not len(bg):
        return data
    n = tracks.shape[1]
    inside = np.zeros((len(bg), n), bool)
    for r in rows:
        h, w = r["m"].shape[1:]
        for f in np.flatnonzero(r["tem"]):
            q = tracks[bg, f] * r["escala"]
            k = np.isfinite(q).all(1) & (q >= 0).all(1) & (q < [w, h]).all(1)
            x, y = q[k].astype(int).T
            mask=r["m"][f]
            if "fases" in r and r["fases"][f]=="movel":
                # Reject mixed edge pixels around moving foreground during blur.
                mask=cv2.dilate(mask.astype(np.uint8),np.ones((5,5),np.uint8))
            inside[np.flatnonzero(k)[mask[y,x].astype(bool)], f] = True
    seen = np.isfinite(tracks[bg, :, 0])
    # Preserve clean observations bracketing temporary occlusions.
    inside |= ((inside.sum(1) > .2 * np.maximum(seen.sum(1), 1)) &
               ((seen & ~inside).sum(1)<2))[:, None]
    if not (inside & seen).any():
        return data
    out = tracks.copy()
    p, f = np.nonzero(inside)
    out[bg[p], f] = np.nan
    left = (seen & ~inside).sum(0)
    if np.any((left < 12) & (left < seen.sum(0))):
        notes.append("Câmera com pouco fundo depois de tirar os alvos")
    return dict(data, tracks=out)


def movers(data, found, cuts, notes, least=40):
    """Fundo da câmera sem gente. A pessoa e a roupa dela se mexem sozinhas e podem ter mais pontos que o cenário.

    found: achados de PEOPLE nas buscas por segundo. Trilha vista numa busca segue o que se viu
    ali; a que nasceu e morreu entre duas buscas segue as vizinhas. Quando sobra pouco fundo
    (plateia, por exemplo) só são removidas observações dentro da silhueta.
    """
    bg = np.flatnonzero(data["cls"] == 0)
    if not len(bg) or not found:
        return data
    O = data["tracks"][bg]
    n = O.shape[1]
    seen = np.isfinite(O[..., 0])
    h, w = found[0]["shape"]
    masks = {}
    for d in found:
        for row, bits in zip(d["obj"], d["obj_masks"]):
            if row[2] >= .45:
                f = int(d["frames"][int(row[0])])
                masks[f] = masks.get(f, 0) | np.unpackbits(bits)[:h * w].reshape(h, w)
    blocked = np.zeros_like(seen)
    hits, looks = np.zeros(len(bg)), np.zeros(len(bg))
    previous = None
    for f in sorted(set(int(t) for d in found for t in d["frames"])):
        # Trilha religada só tem leitura de tempos em tempos: vale a mais próxima da busca.
        at = O[:, f].copy()
        for g in (f - 1, f + 1, f - 2, f + 2, f - 3, f + 3):
            if 0 <= g < n and np.searchsorted(cuts, g, side="right") == np.searchsorted(cuts, f, side="right"):
                at = np.where(np.isfinite(at), at, O[:, g])
        p = np.nan_to_num(at) / data["size"] * [w, h]
        k = np.isfinite(at[:, 0]) & (p >= 0).all(1) & (p < [w, h]).all(1)
        looks += k
        if f in masks:
            m = cv2.dilate(cv2.morphologyEx(masks[f], cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), np.ones((5, 5), np.uint8))
            x, y = p[k].astype(int).T
            hits[k] += m[y, x]
            blocked[k,f] = m[y,x].astype(bool) & seen[k,f]
        if previous is not None and f-previous <= 1.5*float(data.get("fps",30)) and not any(previous<c<=f for c in cuts):
            # Only bridge continuously observed tracks inside both silhouettes.
            bridge=blocked[:,previous] & blocked[:,f] & seen[:,previous:f+1].all(1)
            blocked[bridge,previous:f+1]=True
        previous=f
    known = looks > 0
    out = known & (hits > .25 * looks)
    for i in np.flatnonzero(~known):
        fr = np.flatnonzero(seen[i])
        if not len(fr):
            continue
        votes = []
        for f in fr[[0, len(fr) // 2, -1]]:
            j = np.flatnonzero(known & seen[:, f])
            near = j[np.argsort(np.sum((O[j, f] - O[i, f])**2, 1))[:5]]
            votes += out[near].tolist()
        out[i] = len(votes) and np.mean(votes) > .5
    left, had = (seen & ~out[:, None]).sum(0), seen.sum(0) >= least    # trilha religada só existe nos quadros-chave
    if had.any() and (left >= least)[had].mean() >= .95:
        blocked |= out[:,None]
    elif blocked.any():
        notes.append("Pouco fundo: exclusão localizada nas silhuetas observadas")
    if not blocked.any():return data
    tracks = data["tracks"].copy()
    ii,jj=np.nonzero(blocked)
    tracks[bg[ii],jj]=np.nan
    return dict(data, tracks=tracks)


def still(rows, lens, camera, log=print):
    """Pontos de alvos parados no cenário (uma perna sobre a mesa, um carro estacionado).

    Cada ponto ganha uma posição única no mundo pelos quadros pares e é conferido nos ímpares.
    Só vale quando quase todo o alvo fica no lugar; então ele também firma a câmera.
    """
    import areas_static as Q
    if "t" not in camera:
        return np.zeros((0, len(camera["R"]), 2), np.float32)
    R = np.asarray(camera["R"]).transpose(0, 2, 1)
    C = -np.einsum("tij,tj->ti", R, camera["t"])
    f = lens.f * np.asarray(camera["zoom"], float)
    even = np.arange(len(R)) % 2 == 0
    out = []
    for r in rows:
        if r.get("nome") in {"arm","foot","hand","left hand","right hand","person","head","face","leg","body"}:
            continue
        O = r["trilhas"].astype(float)
        seen = np.isfinite(O[..., 0])
        j = seen.sum(1) >= 20
        if j.sum() < 30:
            continue
        O, seen = O[j], seen[j]
        X, _ = Q._triangulate(C, R, f, lens.c, O, seen & even)
        with np.errstate(all="ignore"):
            e = Q._misfit(X, C, R, f, lens.c, O)
        m = np.array([np.median(v[k]) if k.any() else np.inf for v, k in zip(e, seen & ~even)])
        if np.median(m) < 2.5 and np.mean(m < 4) > .65:
            # Peça que depois é pega na mão só firma a câmera enquanto está largada.
            with np.errstate(all="ignore"):
                rest = np.nan_to_num((seen & (m < 4)[:, None]).sum(0) / seen.sum(0)) > .65
            keep = r["trilhas"][j][m < 4].copy()
            keep[:, ~rest] = np.nan
            out.append(keep[np.isfinite(keep[..., 0]).sum(1) >= 8])
            r["parado"] = True
            log(f"{r['nome']}: parado no cenário, ajuda a firmar a câmera")
    return np.concatenate(out) if out else np.zeros((0, len(R), 2), np.float32)


def exclude_arms(data):
    """Mask confident limb interiors per observation, including sparse links."""
    tracks=data['tracks']
    bg=np.flatnonzero(data['cls']==0)
    if not len(bg) or data.get('body') is None or data.get('body_score') is None:return data
    result=None
    people=[(data['body'],data['body_score']),*zip(data.get('bodies_extra',()),data.get('scores_extra',()))]
    for body,scores in people:
        for f,(joints,conf) in enumerate(zip(body,scores)):
            indices=bg[np.isfinite(tracks[bg,f]).all(1)]
            if not len(indices):continue
            x=tracks[indices,f]
            for a,b in ((11,13),(13,15),(12,14),(14,16)):
                if not (conf[a]>=.45 and conf[b]>=.45):continue
                u=joints[b]-joints[a]
                length=np.linalg.norm(u)
                if not np.isfinite(length) or length<4:continue
                delta=x-joints[a]
                frac=np.clip(delta@u/(length*length),0,1)
                radius=min(.11*length,.038*min(data['size']))
                hit=np.linalg.norm(delta-frac[:,None]*u,axis=1)<radius
                if hit.any():
                    if result is None:result=tracks.copy()
                    result[indices[hit],f]=np.nan
    return data if result is None else dict(data,tracks=result)
