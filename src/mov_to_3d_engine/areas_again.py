"""Objeto que some e volta: os pontos de antes são achados de novo depois, sem modelo de rede.

Um ponto seguido quadro a quadro morre quando algo passa na frente ou quando o objeto sai da tela, e os
pontos plantados na volta não têm ligação com os antigos. Aqui a estampa do objeto é reconhecida na volta,
dá o lugar aproximado de cada ponto antigo, e o encaixe fino na imagem confirma cada um, ida e volta.
Onde os pontos atravessam sozinhos nada muda.
"""
import cv2
import numpy as np

FEW = 8         # menos pontos que isso atravessando de um quadro ao outro: a ligação se perdeu
BEFORE = 45     # até onde procurar um quadro bom antes da perda
AFTER = 31      # trecho lido depois da volta
STEP = 6
LEAST = 8       # pares de estampa que precisam concordar
TURN = .08      # giro (radianos) ou crescimento a partir do qual a imagem antiga é deformada; abaixo disso a original encaixa melhor


def breaks(O, cuts=()):
    """Perdas de ligação: [(quadro bom antes, quadro da perda, quadros depois)]. Cortes separam tomadas e não contam."""
    seen = np.isfinite(O[..., 0])
    n, alive = seen.shape[1], seen.sum(0)
    weak = np.r_[(seen[:, 1:] & seen[:, :-1]).sum(0) < FEW, False]
    good = alive >= FEW
    first_good = np.flatnonzero(good)
    if not len(first_good):
        return []
    out, f, previous_return = [], int(first_good[0]), 0
    while f < n - 1:
        if not weak[f]:
            f += 1
            continue
        g = f + 1                       # a volta começa onde os pontos vivem outra vez de um quadro ao outro
        while g < n - 1 and (weak[g] or not good[g]):
            g += 1
        if g >= n - 1:
            break
        if not any(f < c <= g for c in cuts):
            start = max([previous_return, f - BEFORE] + [c for c in cuts if c <= f])
            near = np.arange(start, f + 1)
            top = alive[near].max()
            end = min(n, g + AFTER)
            # A próxima quebra começa depois do último quadro deste retorno.
            broken = np.flatnonzero(weak[g:end])
            if len(broken):
                end = g + int(broken[0]) + 1
            back = np.arange(g, end, STEP)
            back = back[[good[b] and not any(g < c <= b for c in cuts) for b in back]]
            if top >= FEW and len(back):
                out.append((int(near[alive[near] >= .8 * top][-1]), f, back.tolist()))
        f = previous_return = g
    return out


def pattern(sift, gray, m):
    x, y, w, h = cv2.boundingRect(m.astype(np.uint8))
    x, y, cut = max(0, x - 8), max(0, y - 8), np.s_[max(0, y - 8):y + h + 8, max(0, x - 8):x + w + 8]
    near = cv2.dilate(m[cut].astype(np.uint8), np.ones((9, 9), np.uint8))
    k, d = sift.detectAndCompute(cv2.createCLAHE(3., (4, 4)).apply(gray[cut]), near)
    return np.float32([v.pt for v in k]).reshape(-1, 2) + np.float32([x, y]), d


def move(a, b):
    """Deformação plana que leva a estampa a até a estampa b, ou None sem acordo suficiente."""
    (pa, da), (pb, db) = a, b
    if da is None or db is None or min(len(pa), len(pb)) < LEAST:
        return None
    pairs = [v[0] for v in cv2.BFMatcher().knnMatch(da, db, k=2) if len(v) > 1 and v[0].distance < .8 * v[1].distance]
    if len(pairs) < LEAST:
        return None
    cv2.setRNGSeed(0)
    M, ok = cv2.estimateAffine2D(pa[[v.queryIdx for v in pairs]], pb[[v.trainIdx for v in pairs]], ransacReprojThreshold=4.)
    if M is None or ok.sum() < LEAST:
        return None
    s = np.linalg.svd(M[:, :2])[1]
    return M if np.linalg.det(M[:, :2]) > 0 and s[1] > .2 and s[0] < 5 else None     # nunca espelhada nem esmagada


def rewind(grays, m, O, scale, j, f, start):
    """Leva as trilhas j do quadro f para trás, um quadro por vez, até start.

    Para quando sobra menos de um terço: poucos pontos numa beirada admitem mais de um giro."""
    h, w = grays[0].shape
    lk = dict(winSize=(17, 17), maxLevel=3)
    p, least = ((O[j, f] + .5) * scale - .5).astype(np.float32), max(6, len(j) / 3)
    for g in range(f - 1, start - 1, -1):
        q, s, _ = cv2.calcOpticalFlowPyrLK(grays[g+1], grays[g], p[:, None], None, **lk)
        r, t, _ = cv2.calcOpticalFlowPyrLK(grays[g], grays[g+1], q, None, **lk)
        q, r = q[:, 0], r[:, 0]
        i = np.clip(np.nan_to_num(q), 0, [w - 1, h - 1]).astype(int)
        ok = (s.ravel() > 0) & (t.ravel() > 0) & (np.linalg.norm(r - p, axis=1) < .8) & m[g][i[:, 1], i[:, 0]] & ~np.isfinite(O[j, g, 0])
        j, p = j[ok], q[ok]
        if len(j) < least:
            return
        O[j, g] = (p + .5) / scale - .5


def again(grays, m, O, scale, cuts=(), *, holes=None, direct=None):
    """Devolve as trilhas com as leituras religadas e quantas perdas foram religadas, de quantas achadas."""
    holes = breaks(O, cuts) if holes is None else holes
    if not holes:
        return O, 0, 0
    O, (h, w), done = O.copy(), grays[0].shape, 0
    sift = cv2.SIFT_create(1500, contrastThreshold=.005)
    lk = dict(winSize=(25, 25), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    for a, lost, back in holes:
        # Primeiro o caminho original. Só se falhar, tentar outras vistas da mesma tomada.
        start = max([0, lost - BEFORE] + [c for c in cuts if c <= lost])
        reference = np.isfinite(O[:, start:lost + 1, 0])
        separated = np.flatnonzero((reference[:, 1:] & reference[:, :-1]).sum(0) < FEW)
        if len(separated):
            start += int(separated[-1]) + 1
        views = [a] if a >= start else []
        for ref in (lost - 3, lost - 7):
            if ref >= start and ref not in views and np.isfinite(O[:, ref, 0]).sum() >= FEW:
                views.append(ref)
        cache = {} if direct is None else direct
        # Em perdas curtas, tentar também a translação entre centros de máscaras.
        # A máscara só inicializa a busca. A imagem precisa confirmar cada ponto.
        fallback = back[0] - lost <= 8 and np.isfinite(O[:, lost, 0]).sum() >= FEW
        attempts = [(v, False) for v in views]
        if direct is not None:
            attempts = [(a, False)] if a >= start else []
        elif fallback:
            attempts.extend((v, True) for v in (lost, lost - 1, lost - 2)
                            if v >= start and np.isfinite(O[:, v, 0]).sum() >= FEW)
        hit = False
        for a, local in attempts:
            who = np.flatnonzero(np.isfinite(O[:, a, 0]))
            # Uma recuperação anterior pode ter invalidado esta vista.
            if len(who) < 6:
                continue
            p = ((O[who, a] + .5) * scale - .5).astype(np.float32)
            first = None if local else pattern(sift, grays[a], m[a])
            reach = max(6., .06 * max(cv2.boundingRect(m[a].astype(np.uint8))[2:]))
            for f in (range(back[0], min(back[0]+3, len(grays))) if local else back):
                if local and (any(lost < c <= f for c in cuts) or not m[f].any()):
                    break
                if local and f > back[0]:
                    previous = np.isfinite(O[:, f - 1:f + 1, 0]).all(1)
                    if previous.sum() < FEW:
                        break
                if not local and f not in cache:
                    cache[f] = pattern(sift, grays[f], m[f])
                if local:
                    boxes = [cv2.boundingRect(m[t].astype(np.uint8)) for t in (a, f)]
                    if min(min(b[2:]) for b in boxes) < 10:
                        continue
                    delta = np.subtract(boxes[1], boxes[0])
                    M = np.c_[np.eye(2), delta[:2] + .5 * delta[2:]]
                else:
                    M = move(first, cache[f])
                if M is None:
                    continue
                g = (p @ M[:, :2].T + M[:, 2]).astype(np.float32)
                warped = np.abs(M[:, :2] - np.eye(2)).max() > TURN
                # Restrict repeated full-frame warps to the object plus optical-flow support.
                at = g if warped else p
                if direct is not None:
                    margin = 64 + int(np.ceil(reach))
                    lo = np.clip(np.minimum(at.min(0), g.min(0)).astype(int) - margin, 0, [w, h]) // 4 * 4
                    hi = np.clip(np.maximum(at.max(0), g.max(0)).astype(int) + margin, 0, [w, h])
                    if min(hi - lo) < 25:
                        continue
                    lo = lo.astype(np.float32)
                else:
                    lo, hi = np.zeros(2, np.float32), np.array([w, h])
                box = np.s_[int(lo[1]):hi[1], int(lo[0]):hi[0]]
                at, guess = at - lo, g - lo
                target = grays[f][box]
                if warped:
                    M[:, 2] -= lo
                    then = cv2.warpAffine(grays[a], M, target.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
                else:
                    then = grays[a][box]
                q, s, _ = cv2.calcOpticalFlowPyrLK(then, target, at[:, None], guess[:, None].copy(), **lk)
                r, t, _ = cv2.calcOpticalFlowPyrLK(target, then, q, at[:, None].copy(), **lk)
                q, r = q[:, 0], r[:, 0]
                i = np.clip(np.nan_to_num(q + lo), 0, [w - 1, h - 1]).astype(int)
                ok = (s.ravel() > 0) & (t.ravel() > 0) & (np.linalg.norm(r - at, axis=1) < .8) & (np.linalg.norm(q - guess, axis=1) < reach) & m[f][i[:, 1], i[:, 0]]
                ok &= ~np.isfinite(O[who, f, 0])
                # A textura precisa conferir dentro dos recortes, mesmo quando os contornos coincidem.
                before_mask = m[a].view(np.uint8)
                if warped:
                    before_mask = cv2.warpAffine(before_mask, M, target.shape[::-1], flags=cv2.INTER_NEAREST)
                else:
                    before_mask = before_mask[box]
                after_mask = m[f][box].view(np.uint8)
                edge = np.array(target.shape[::-1]) - 5
                ok &= ((at >= 5) & (at < edge) & (q >= 5) & (q < edge)).all(1)
                for idx in np.flatnonzero(ok):
                    src, dst = tuple(at[idx]), tuple(q[idx])
                    if not (cv2.getRectSubPix(before_mask, (11, 11), src).all()
                            and cv2.getRectSubPix(after_mask, (11, 11), dst).all()):
                        ok[idx] = False
                        continue
                    patches = cv2.getRectSubPix(then, (11, 11), src), cv2.getRectSubPix(target, (11, 11), dst)
                    ok[idx] = min(x.std() for x in patches) >= 5 and cv2.matchTemplate(
                        *patches, cv2.TM_CCOEFF_NORMED)[0, 0] >= .8
                if ok.sum() >= 6:
                    O[who[ok], f] = (q[ok] + lo + .5) / scale - .5
                    if direct is None and not hit:
                        least = max(6, ok.sum() / 3)
                        # os quadros entre a volta e a primeira confirmação também recebem os pontos antigos
                        rewind(grays, m, O, scale, who[ok], f, back[0])
                    hit = True
                    if local:
                        break
            if hit:
                break
        if direct is None and hit:  # ponto nascido durante a perda herdaria um lugar errado: só vale desde a volta dos antigos
            seen = np.isfinite(O[..., 0])
            tied = np.flatnonzero(seen[who][:, lost+1:].sum(0) >= least)[0] + lost + 1
            born = np.argmax(seen, 1)
            O[(born > lost) & (born < tied), :tied] = np.nan
        done += hit
    return O, done, len(holes)



def supplement_dense(original, baseline, measured, scale):
    """Acrescenta só lacunas com identidades compatíveis e preserva as leituras da estampa."""
    fresh = ~np.isfinite(original[..., 0]) & np.isfinite(measured[..., 0])
    has_baseline = np.isfinite(baseline[..., 0])
    shared = fresh & has_baseline
    who = np.flatnonzero(shared.any(1))
    conflicted = []
    for i in who:
        k = shared[i]
        error = np.linalg.norm((baseline[i, k] - measured[i, k]) * scale, axis=1)
        if np.median(error) > 2. or error.max() > 4.:
            conflicted.append(i)
    if len(who) - len(conflicted) < 6 or len(conflicted) > .4 * len(who):
        return np.zeros_like(fresh), len(conflicted)
    extra = fresh & ~has_baseline
    extra[conflicted] = False
    return extra, len(conflicted)


def check_return(grays, masks, original, baseline, measured, extra, scale, a, anchor, first, end, start, rivals):
    """Require a second witness for long flow chains after a confirmed return.

    Work on a short window, even for a long clip. Direct views never inherit
    a previous rewind, and no synthetic point becomes an image reference.
    """
    from areas_recovery import same_mask

    lo = max(start, a - 2 * STEP)
    seen = np.isfinite(original[:, lo:a + 1, 0])
    split = np.flatnonzero((seen[:, 1:] & seen[:, :-1]).sum(0) < FEW)
    if len(split):
        lo += int(split[-1]) + 1
    refs = [i for i in range(a, lo - 1, -STEP) if np.isfinite(original[:, i, 0]).sum() >= FEW]
    if not refs or end - first <= STEP or not extra.any():
        return 0
    # In a crowd keep the already validated result. A direct texture search
    # alone cannot decide which similar object is the original one.
    if any(not same_mask(masks[f], r) for f in [*refs, *range(first, end)] for r in rivals(f)):
        return 0
    indices = [*range(lo, a + 1), *range(first, end)]
    window = original[:, indices]
    after = a - lo + 1
    frames = [grays[i] for i in indices]
    silhouettes = [masks[i] for i in indices]
    patterns, estimates = {}, []
    for ref in refs:
        fitted, linked, _ = again(frames, silhouettes, window, scale,
                                  holes=[(ref - lo, after - 1, range(after, len(frames)))], direct=patterns)
        if linked:
            estimates.append(fitted[:, after:])
    if not estimates:
        return 0

    sl = np.s_[:, first:end]
    samples = np.stack(estimates)
    # Reject incompatible direct readings. For three sources prefer the
    # agreeing pair; do not average the outlier into the result.
    best = np.zeros(samples.shape[:-1], dtype=bool)
    for candidate in samples:
        agree = np.linalg.norm((samples - candidate) * scale, axis=-1) <= 1.5
        better = agree.sum(0) > best.sum(0)
        best[:, better] = agree[:, better]
    count = best.sum(0)
    center = np.where(best[..., None], samples, 0).sum(0) / np.maximum(1, count)[..., None]
    corroborated = np.linalg.norm((measured[sl] - center) * scale, axis=-1) <= 1.5
    free = ~np.isfinite(original[sl][..., 0]) & ~np.isfinite(baseline[sl][..., 0])
    # Do not reintroduce any identity already rejected by supplement_dense.
    disallowed = (np.isfinite(measured[sl][..., 0]) & free & ~extra[sl]).any(1, keepdims=True)
    add = free & ~disallowed & ((count >= 2) | ((count == 1) & corroborated))
    close = np.abs(np.arange(first, end) - anchor) <= STEP
    extra[sl] &= close[None, :]
    extra[sl] |= add
    measured[sl][add] = center[add]
    return int(add.sum())


def reconnect(grays, masks, obs, scale, cuts=(), *, mode="auto", rivals=lambda f: ()):
    """Religa lacunas reais e registra somente vínculos verificados nos recortes."""
    from areas_recovery import follow, recover, same_mask

    if mode == "off":
        out, linked, count = again(grays, masks, obs, scale, cuts)
        return out, dict(modo=mode, lacunas=count, ligadas=linked, eventos=[])
    holes = breaks(obs, cuts)
    events = []
    report = dict(modo=mode, lacunas=len(holes), ligadas=0, eventos=events)
    if not holes:
        return obs, report
    out = obs.copy()
    legacy = obs
    for i, (a, lost, back) in enumerate(holes):
        first = back[0]
        # A amostra precisa pertencer à tomada, inclusive quando a perda cair em um corte.
        if any(a < c <= first for c in cuts):
            continue
        stop = min((c for c in cuts if c > first), default=len(grays))
        start = max((c for c in cuts if c <= a), default=0)
        end = min(len(grays), first + AFTER, holes[i + 1][1] + 1 if i + 1 < len(holes) else len(grays), stop)
        # Após a saída, as bordas podem estar truncadas nos primeiros quadros.
        # Até três vistas, só dentro do trecho que já tem observações.
        visible = [f for f in back if f < end]
        probes = sorted({visible[0], visible[len(visible) // 2], visible[-1]})
        for f in probes:
            result, state = recover(grays, masks, out, scale, a, f, cuts, rivals)
            if result is not None or state in {"ambigua", "tempo_esgotado", "fluxo_indisponivel"}:
                break
        event = dict(referencia=a, perda=lost, retorno=first, estado=state)
        events.append(event)
        if state in {"tempo_esgotado", "fluxo_indisponivel"}:
            event["motivo_fluxo"] = state

        baseline, linked = legacy, 0
        if mode == "auto" and state not in {"ambigua", "corte"}:
            # A estampa pode consultar outras vistas e não arbitra entre concorrentes.
            probes = {a, lost, lost - 1, lost - 2, lost - 3, lost - 7, *back, first + 1, first + 2}
            dispute = any(not same_mask(masks[t], m) for t in probes if start <= t < stop for m in rivals(t))
            if not dispute:
                baseline, linked, _ = again(grays, masks, legacy, scale, cuts, holes=[(a, lost, back)])
            elif result is None:
                event["estado"] = "ambigua"
        if linked:
            event.update(metodo="estampa", estado="aceita")
        if result is not None:
            ids, points, support = result
            measured = out.copy()
            measured[ids, f] = points
            # A propagação só toca imagens e máscaras observadas depois da perda.
            follow(grays, masks, measured, scale, ids, f, first - 1, rivals, step=-1)
            follow(grays, masks, measured, scale, ids, f, end, rivals)
            if linked:
                extra, conflicts = supplement_dense(out, baseline, measured, scale)
                event.update(estampa=True, trilhas_em_conflito=conflicts)
                if extra.any():
                    try:
                        support_count = check_return(grays, masks, obs, baseline, measured, extra, scale,
                                                     a, f, first, end, start, rivals)
                        if support_count:
                            event["conferidas_por_vistas"] = support_count
                    except cv2.error:
                        event["motivo_fluxo"] = "fluxo_indisponivel"
            else:
                extra = np.isfinite(measured[..., 0]) & ~np.isfinite(out[..., 0])
            out[extra] = measured[extra]
            any_frame = np.flatnonzero(extra.any(0))
            if len(any_frame):
                event.update(metodo="fluxo_denso", pontos=len(ids), apoio=support, ancora=f,
                             primeiro=int(any_frame[0]), ultimo=int(any_frame[-1]), observacoes_fluxo=int(extra.sum()))
        if linked:
            # Mantenha a estampa independente das adições densas, inclusive na
            # escolha da referência para outra lacuna e nas podas que ela faz.
            updated = np.isfinite(baseline).all(2) & ~np.isfinite(legacy).all(2)
            pruned = ~np.isfinite(baseline).all(2) & np.isfinite(legacy).all(2)
            out[updated | pruned] = baseline[updated | pruned]
            legacy = baseline
        report["ligadas"] += int("metodo" in event)
    return out, report


def separate_candidates(grays, rows, scale, cuts, rivals):
    """Sinaliza possível reentrada quando o recorte veio em outra linha.

    As máscaras são produzidas pelo leitor e guardadas com referências distintas.
    Uma associação candidata preserva ambas e não transforma a lacuna em medidas.
    """
    from areas_recovery import recover

    intervals = []
    for row in rows:
        if "recuperacao" in row:
            where = np.flatnonzero(row["tem"])
            if len(where) >= 6:
                intervals.append((int(where[0]), int(where[-1]), row))
    proposals = []
    for i, (_, a, source) in enumerate(intervals):
        for j, (f, _, destination) in enumerate(intervals):
            if source["nome"] != destination["nome"] or not 2 <= f - a <= BEFORE + AFTER:
                continue
            if any(a < c <= f for c in cuts):
                continue
            # Reusa só as vistas laterais, sem concatenar máscaras ou trilhas.
            known = {a: source["m"][a], f: destination["m"][f]}
            found, _ = recover(grays, known, source["trilhas"], scale, a, f, cuts,
                               lambda t: rivals(source if t == a else destination, t))
            if found is not None and len(found[0]) >= 12 and found[2] >= .7:
                proposals.append((i, j, a, f, len(found[0]), found[2]))
    for i, j, a, f, points, support in proposals:
        if any((old_i, old_j) != (i, j) and (old_i == i or old_j == j) and old_support >= support - .12
               for old_i, old_j, _, _, _, old_support in proposals):
            continue
        source, destination = intervals[i][2], intervals[j][2]
        candidate = dict(referencia=a, retorno=f, pontos=points, apoio=support, recorte=destination["recorte"], estado="candidata")
        source["recuperacao"].setdefault("candidatas", []).append(candidate)

def hidden_projection(points, poses, K, trusted, hidden, size):
    """Experimental predictions only. Object-local XYZ, object-to-camera 4x4 poses.
    Supply independent pose confidence and occlusion flags per frame and point.
    Never insert these predictions into the observed tracks.
    """
    xyz = np.asarray(points, float)
    poses = np.asarray(poses, float)
    n, m = len(poses), len(xyz)
    if (xyz.shape != (m, 3) or poses.shape != (n, 4, 4) or np.shape(K) != (3, 3)
            or np.shape(trusted) != (n,) or np.shape(hidden) != (n, m)
            or np.asarray(trusted).dtype != bool or np.asarray(hidden).dtype != bool):
        raise ValueError("Invalid geometry or visibility flags")
    w, h = size
    out = np.full((n, m, 2), np.nan)
    for f in np.flatnonzero(trusted):
        pose = poses[f]
        R = pose[:3, :3]
        if (not np.isfinite(pose).all() or not np.allclose(pose[3], [0, 0, 0, 1])
                or not np.allclose(R.T @ R, np.eye(3), atol=1e-4) or np.linalg.det(R) < 0):
            continue
        camera = xyz @ R.T + pose[:3, 3]
        uvz = camera @ np.asarray(K).T
        good = hidden[f] & (camera[:, 2] > 0) & (uvz[:, 2] > 0) & np.isfinite(uvz).all(1)
        ids = np.flatnonzero(good)
        uv = uvz[ids, :2] / uvz[ids, 2:]
        inside = ((uv >= 0) & (uv < [w, h])).all(1)
        out[f, ids[inside]] = uv[inside]
    return out
