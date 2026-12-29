"""Audit observations, reacquisitions and predictions without comparing unlike samples."""
from collections import Counter
from math import ceil, isfinite
from numbers import Real
from statistics import median

DIRECT = frozenset(("medida", "marcada", "textura"))
MISSING = frozenset(("ausente", "perdida", "perdido"))
GROUPS = ("medidos", "deteccoes", "retomados", "reobservados", "estimados", "ausentes", "incertos")


def confirmed_returns(area):
    """Only the first verified re-observation. Dense support samples do not make new returns."""
    info = area.get("recuperacao") or {}
    returns = set()
    for event in info.get("eventos", ()):
        if event.get("estado") == "aceita" and "retorno" in event:
            returns.add(int(event["retorno"]))
    first = int(area.get("inicio") or 0)
    for j, state in enumerate(area.get("estado", ())):
        if state == "recuperada":
            returns.add(first + j)
    return returns


def unverified_returns(area):
    """First observations after anatomical losses do not establish identity across the gap."""
    anatomy = {int(e["retorno"]) for e in area.get("reentradas_anatomia", ())
               if e.get("estado") != "corte" and e.get("retorno") is not None}
    return anatomy | set((area.get("geometria") or {}).get("reaparecimentos", ()))


def classes(area):
    """A disjoint partition of the target's own timeline. Frame IDs are relative to the clip."""
    first = int(area.get("inicio") or 0)
    solid = area.get("geometria") or {}
    hidden = {int(i) for row in solid.get("fixos", ()) for i in row.get("quadros_fora", ())}
    hidden.update(int(row["quadro"]) for row in solid.get("apoio_mao", ()))
    hidden.update(int(row["quadro"]) for row in solid.get("continuidade", ()))
    hidden.update(int(row["quadro"]) for row in area.get("continuidade", ()))
    interpolated = set(solid.get("quadros_interpolados", ()))
    returns = confirmed_returns(area)
    reappeared = unverified_returns(area)
    origin = area.get("origem_rotacao") or []
    inferred_head = set(area.get("apoio_cabeca", ()))
    for j, state in enumerate(area.get("estado", ())):
        f = j + first
        if state in MISSING:
            yield "estimados" if f in hidden else "ausentes"
        elif (state == "estimada" or f in interpolated or f in inferred_head
              or (state in DIRECT and j < len(origin) and origin[j] == "ligacao")):
            yield "estimados"
        elif state in DIRECT or state in ("recuperada", "detectada"):
            if f in returns:
                yield "retomados"
            elif f in reappeared:
                yield "reobservados"
            else:
                yield "deteccoes" if state == "detectada" else "medidos"
        else:
            yield "incertos"


def residuals(values):
    valid = sorted(float(x) for x in values if isinstance(x, Real) and not isinstance(x, bool)
                   and isfinite(x) and x >= 0)
    return dict(amostras=len(valid), mediana_px=round(median(valid), 3) if valid else None,
                p90_px=round(valid[ceil(.9 * len(valid)) - 1], 3) if valid else None)


def audit(area):
    """Pixel residuals require real image evidence. Hidden poses have no ground truth."""
    groups = list(classes(area))
    counts = Counter(groups)
    report = {key: counts[key] for key in GROUPS}
    report["total"] = len(groups)
    report["residuos"] = {key: residuals(v for group, v in zip(groups, area.get("erro_px", ())) if group == key)
                          for key in ("medidos", "deteccoes", "retomados", "reobservados")}
    solid = area.get("geometria") or {}
    start = int(area.get("inicio") or 0)
    estimated = {i + start for i, k in enumerate(groups) if k == "estimados"}
    outside = {i for x in solid.get("fixos", ()) for i in x.get("quadros_fora", ())}
    report["fora_da_tela"] = len(estimated & outside)
    report["apoio_mao"] = len(estimated & {x["quadro"] for x in solid.get("apoio_mao", ())})
    report["oclusao"] = len(estimated & ({x["quadro"] for x in solid.get("continuidade", ())}
                                           | {x["quadro"] for x in area.get("continuidade", ())}))
    report["apoio_superficie"] = len(estimated & {x["quadro"] for x in area.get("continuidade", ())
                                                      if x.get("apoio_superficie")})
    report["transicoes_estimadas"] = len(estimated & set(area.get("transicoes_estimadas", ())))
    report["reaparecimentos"] = [i + start for i, k in enumerate(groups) if k == "reobservados"]
    report["previsoes"] = sorted(estimated)
    if area.get("estado_2d") is not None or (area.get("tipo")=="ponto" and "pontos2d" in area):
        image = {k:area[k] for k in ("inicio", "recuperacao") if k in area}
        image["estado"] = area.get("estado_2d", area.get("estado", ()))
        image_counts = Counter(classes(image))
        report["observacoes_2d"] = {k:image_counts[k] for k in GROUPS}
    report["malha_interpolada"] = len((area.get("mhr") or {}).get("quadros_interpolados", ()))
    report["retornos"] = [i + int(area.get("inicio") or 0) for i, k in enumerate(groups) if k == "retomados"]
    # Never assign a residual from a propagated pose to a held-out benchmark.
    report["estimativas_com_referencia"] = 0
    return report


def held_out(estimated, reference, removed):
    """Evaluate only intentionally hidden observations, never authentic gaps or their endpoints."""
    removed = sorted(set(removed))
    from math import dist
    errors = []
    for i in removed:
        if i < 0 or i >= len(reference) or i >= len(estimated):
            raise ValueError("Quadro ocultado fora do trecho")
        truth, guess = reference[i], estimated[i]
        if truth is None or len(truth) != 2 or not all(map(isfinite, truth)):
            raise ValueError("Teste sem posição visível de referência")
        if guess is not None and len(guess) == 2 and all(map(isfinite, guess)):
            errors.append(dist(truth, guess))
    return dict(ocultados=len(removed), sem_previsao=len(removed) - len(errors), **residuals(errors))
