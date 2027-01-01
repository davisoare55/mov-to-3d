"""Pacote de visualização local (TA4D0002). Cada tomada tem seu próprio conjunto fixo.
Índice por quadro: início e tamanho dos fixos e dos que podem estar vivos, em registros de 19 float32:
XYZ, covariância simétrica (xx xy xz yy yz zz), RGB, opacidade, grupo, instante central,
duração (0 = fixo) e velocidade por quadro. No quadro t, com d = t - instante:
posição = XYZ + velocidade * d, opacidade = opacidade * exp(-d² / (2 duração²)).
O instante conta desde o começo do trecho inteiro.
"""
from pathlib import Path
import argparse, hashlib, json, os, struct, tempfile
import numpy as np
import areas_film as F
import areas_host


def segment(d, lo, hi):
    shot=d["mundo"]["tomada"][lo]
    world={k:d["mundo"][k][lo:hi] for k in ("origem_camera","rotacao_camera","focal_px","tomada")}
    areas={"Camera":{}, "Cenario":d["areas"]["Cenario"]}
    for key,a in d["areas"].items():
        pose=[r for r in a.get("fixo",[]) if r["tomada"]==shot]
        if not pose:
            continue
        rows=[dict(r) for r in pose]
        for r in rows:
            if "movel_desde" in r:
                r["movel_desde"]-=lo
        areas[key]=dict(a,fixo=rows,inicio=int(a.get("inicio",0))-lo)
    out=dict(d,areas=areas,mundo=world,cortes=[],quadros=hi-lo,primeiro_quadro=d["primeiro_quadro"]+lo)
    body=d["areas"].get("Corpo",{})
    if "distancia_malha" in body:           # a pessoa em gaussianos fica na distância da malha
        far=body["distancia_malha"]
        start=int(body.get("inicio",0))
        points=body["pontos2d"]
        q=[j for j,t in enumerate(far["quadros"]) if lo<=t<hi and 0<=t-start<len(points)]
        out["pessoa"]=dict(quadros=[far["quadros"][j]-lo for j in q],meio=[far["meio"][j] for j in q],frente=[far["frente"][j] for j in q],
                           pontos2d=[[[np.nan if v is None else v for v in p] for p in row] for row in (points[t-start] if 0<=t-start<len(points) else [] for t in range(lo,hi))])
    elif "pontos3d" in body.get("mundo", {}) and "pontos2d" in body:
        # Sem malha, use a profundidade do esqueleto só na pessoa identificada.
        track = dict(quadros=[], meio=[], frente=[], pontos2d=[[] for _ in range(hi-lo)])
        for t in range(lo, hi):
            j = t - int(body.get("inicio", 0))
            if not 0 <= j < len(body["estado"]) or body["estado"][j] != "medida":
                continue
            uv = np.asarray(body["pontos2d"][j], float)
            xyz = np.asarray(body["mundo"]["pontos3d"][j], float)
            if uv.ndim != 2 or xyz.shape != (len(uv), 3):
                continue
            z = (xyz - d["mundo"]["origem_camera"][t]) @ np.asarray(d["mundo"]["rotacao_camera"][t])[:, 2]
            ok = np.isfinite(uv).all(1) & np.isfinite(z) & (z > 0)
            if "visivel" in body:
                ok &= np.asarray(body["visivel"][j], bool)
            if ok.sum() < 8:
                continue
            track["pontos2d"][t-lo] = uv[ok]
            track["quadros"].append(t-lo)
            track["meio"].append(float(np.median(z[ok])))
            track["frente"].append(float(np.quantile(z[ok], .25)))
        if track["quadros"]:
            out["pessoa"] = track
    return out


FAINT = .02         # mesmo corte do aprendizado
FIELDS = 19


def pack(a, lo=0):
    n = len(a["xyz"])
    m = a["R"] * a["scale"][:, None, :]
    cov = m @ m.transpose(0, 2, 1) + .12 * (a["pixel"]**2)[:, None, None] * np.eye(3)
    zero = np.zeros(n)
    rows = np.column_stack((a["xyz"], cov[:, *np.triu_indices(3)], a["color"][:, ::-1], a["opacity"], a.get("label", zero),
                            a["born"] + lo if "born" in a else zero, a.get("life", zero), a.get("v", np.zeros((n, 3))))).astype("<f4")
    if not np.isfinite(rows).all() or (a["scale"] <= 0).any():
        raise ValueError("Geometria inválida")
    return rows.tobytes()


def write_shot(stream, b, index, lo, hi, offset):
    """Grava uma tomada. Os de vida curta vêm em ordem de instante: cada quadro lê uma faixa só."""
    s, d = b["fixed"], b.get("brief")
    count = len(s["xyz"])
    stream.write(pack(s))
    index[lo:hi, 0], index[lo:hi, 1] = offset, count
    offset += count
    index[lo:hi, 2] = offset
    if d is None or not len(d["born"]):
        return offset
    if (np.diff(d["born"]) < 0).any():
        raise ValueError("Gaussians fora de ordem")
    stream.write(pack(d, lo))
    reach = d["life"] * np.sqrt(2 * np.log(np.maximum(d["opacity"], FAINT) / FAINT))
    for t in range(hi - lo):
        k = np.flatnonzero(np.abs(t - d["born"]) < reach)
        if len(k):
            index[lo+t, 2:] = offset + k[0], k[-1] + 1 - k[0]
    return offset + len(d["born"])


def outlined(d, cache):
    """Recorte por quadro dos alvos rastreados, guardado pelo rastreio. Some sem erro se o cache foi limpo."""
    out, open_files = None, {}
    for a in d["areas"].values():
        r = a.get("recorte")
        path = Path(cache) / Path(r["arquivo"]).name if r else None      # só nome de arquivo, nunca caminho
        if path is None or not path.is_file():
            continue
        try:
            z = open_files.get(path) or open_files.setdefault(path, np.load(path, allow_pickle=False))
            w, h = map(int, r["lados"])
            m = np.unpackbits(z[r["parte"]], axis=1, count=w * h).reshape(-1, h, w).astype(bool)
        except (OSError, KeyError, ValueError):
            continue
        if len(m) == d["quadros"] and (out is None or out.shape == m.shape):
            out = m if out is None else out | m
    return out


def linked_mesh(source,d):
    import zipfile
    path = Path(source).with_suffix(".mhr.npz")
    meta = d["areas"].get("Corpo",{}).get("mhr") or {}
    if not isinstance(meta,dict) or not meta.get("sha256"):
        return {}
    try:
        name=meta.get("arquivo")
        if name != path.name:
            # O leitor .mov3d extrai o rastreio como result.json, mas conserva
            # o nome e o hash do MHR originais. Só vincular membros do pacote.
            src=Path(source)
            manifest=src.with_name("project.json")
            if (src.name!="result.json" or src.is_symlink() or not src.is_file()
                    or not isinstance(name,str) or not name.endswith(".mhr.npz")
                    or Path(name).name!=name or len(name.encode())>255
                    or any(c in name for c in ("\0",":","\\"))
                    or manifest.is_symlink() or not manifest.is_file()
                    or manifest.stat().st_size>4*1024**2):
                return {}
            doc=json.loads(manifest.read_bytes())
            if (not isinstance(doc,dict) or doc.get("format")!="mov3d" or doc.get("system")!="mac"
                    or type(doc.get("version")) is not int or doc["version"]!=1
                    or not isinstance(doc.get("session"),dict) or doc["session"].get("result")!=src.name
                    or not isinstance(doc.get("members"),list) or doc["members"].count(name)!=1
                    or doc["members"].count(src.name)!=1):
                return {}
            path=src.with_name(name)
        if path.is_symlink() or not path.is_file():
            return {}
        with path.open("rb") as stream:
            if os.fstat(stream.fileno()).st_size > 320000000:
                return {}
            h = hashlib.sha256()
            for buf in iter(lambda:stream.read(1048576),b""):
                h.update(buf)
            if h.hexdigest()!=meta["sha256"]:
                return {}
            stream.seek(0)
            with zipfile.ZipFile(stream) as archive:
                if sum(x.file_size for x in archive.infolist())>320000000:
                    return {}
            stream.seek(0)
            with np.load(stream,allow_pickle=False) as a:
                frames,V,F = a["linhas"][:,0],a["malha"],a["faces"]
        if (V.ndim!=3 or V.shape[2]!=3 or len(V)!=len(frames) or len(V)>d["quadros"]
            or F.ndim!=2 or F.shape[1]!=3 or len(F)>50000 or F.dtype.kind not in "iu"
            or F.min()<0 or F.max()>=V.shape[1] or not np.isfinite(V).all()
            or not np.isfinite(frames).all() or len(np.unique(frames))!=len(frames)
            or (frames<0).any() or (frames>=d["quadros"]).any() or (frames!=np.floor(frames)).any()):
            return {}
        return {int(t):(v,F) for t,v in zip(frames,V)}
    except (OSError,ValueError,TypeError,IndexError,KeyError,EOFError,zipfile.BadZipFile):
        return {}


def export(video,source,dest,cache,measure=0,light=False):
    raw=Path(source).read_bytes()
    d=json.loads(raw)
    n=d["quadros"]
    if n<1 or "Camera" not in d["areas"] or "Cenario" not in d["areas"]:
        raise ValueError("Use câmera e profundidade")
    shots=np.asarray(d["mundo"]["tomada"])
    if len(shots)!=n:
        raise ValueError("Número de quadros incompatível")
    mesh={} if measure or light else linked_mesh(source,d)
    names={}
    suffix=[];extra_count=0
    # Contornos visíveis viajam com a cena. Sem evidência, mantém o fluxo anterior.
    if d.get("tamanho") and d.get("opcoes",{}).get("recuperacao") != "off":
        from areas_layers import work_size, build
        masks,names = build(d,cache,work_size(*d["tamanho"],F.G.WIDTH))
    else:
        masks=outlined(d,cache)
    edges=[0,*(np.flatnonzero(np.diff(shots))+1).tolist(),n]
    header=b"TA4D0002"+hashlib.sha256(raw).digest()+struct.pack("<I",n)
    index=np.zeros((n,4),"<u4")
    dest=Path(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    regional = np.zeros((n,32,32,2),np.float32) if cache and not measure and not light and n<=4096 else None
    report=[]
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path=Path(tmp)/"scene"
        with path.open("wb") as stream:
            stream.write(header+index.tobytes())
            offset=0
            for lo,hi in zip(edges,edges[1:]):
                print("TA4D",lo,hi,n,flush=True)
                if hi-lo<3:
                    report.append(dict(inicio=lo,fim=hi,motivo="menos de três quadros"))
                    continue
                part=segment(d,lo,hi)
                if not measure and not light and "polimento" in d:
                    from areas_consensus import anchors
                    part["_anchors"]=anchors(d,lo,hi)
                if mesh:
                    part["_mesh"]={t-lo:v for t,v in mesh.items() if lo<=t<hi}
                last=[-1]
                def tick(x):
                    done=int(100*(lo+(hi-lo)*x)/n)
                    if done>last[0]:
                        last[0]=done
                        print(f"TA4D_PROGRESS={done}",flush=True)
                try:
                    b=F.learn(video,part,cache,tick=tick,hold_width=measure, **({"light":True} if light else {}),
                              more=None if masks is None else masks[lo:hi])
                except ValueError as e:
                    if not str(e).startswith("Poucos pontos do cenário"):
                        raise
                    report.append(dict(inicio=lo,fim=hi,motivo=str(e)))
                    continue
                if "polimento" in d:
                    from areas_polish import audit
                    b["info"]["apoio_4d"]=audit(d,b,lo,hi)
                if regional is not None:
                    from areas_interaction import motion_grid
                    try:
                        regional[lo:hi]=motion_grid(d,b.get("brief"),lo,hi)
                    except (ValueError,KeyError,IndexError,TypeError) as exc:
                        print("Apoio regional 4D indisponível",type(exc).__name__)
                        regional=None
                offset=write_shot(stream,b,index,lo,hi,offset)
                # Append only after the final shot. No orbital sample ever enters
                # the measured ranges or affects an old reader, including its focus.
                if not (measure or light) and d.get("opcoes",{}).get("automatico"):
                    import areas_surround as orbit
                    try:
                        extra,coverage=orbit.complete(d,b,lo,hi,None if masks is None else masks[lo:hi],
                                                      names,mesh,orbit.LIMIT-extra_count)
                        if extra is not None:
                            suffix.append(pack(extra,lo))
                            extra_count+=len(extra["born"])
                        if coverage:
                            b["info"]["lados_4d"]=coverage
                        del extra
                    except orbit.FAIL as exc:
                        b["info"]["lados_4d"]={"indisponivel":type(exc).__name__}
                report.append(dict(b["info"],inicio=lo,fim=hi))
                del b
            if not offset:
                raise ValueError("Não há pontos suficientes para reconstruir essas tomadas")
            for layer in suffix:
                stream.write(layer)
            stream.seek(len(header))
            stream.write(index.tobytes())
        if "polimento" in d:
            checks=[row.get("apoio_4d",{}) for row in report]
            audit_result=dict(comparados=sum(row.get("quadros",0) for row in checks),
                              divergencias=sum(row.get("divergencias",0) for row in checks),
                              ajustes=len(d["polimento"].get("correcoes",[]))+len(d["polimento"].get("malha",[])))
            note=Path(tmp)/"audit"
            note.write_text(json.dumps(audit_result))
            os.replace(note,str(dest)+".audit.json")
        os.replace(path,dest)
        if regional is not None and "primeiro_quadro" in d:
            from areas_interaction import prior_path
            from areas_sensor import save_part
            try:
                save_part(prior_path(cache,video,d["primeiro_quadro"],n),dict(grid=regional))
            except OSError as exc:
                print("Cache regional 4D indisponível",exc.errno)
    return report


if __name__=="__main__":
    import signal,sys
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(130))
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video")
    ap.add_argument("areas")
    ap.add_argument("saida")
    ap.add_argument("--medir",type=int,nargs="?",const=1,default=0,metavar="QUADROS",help="esconde do treino blocos desse tamanho e mede neles")
    ap.add_argument("--cache",type=Path,default=areas_host.cache())
    ap.add_argument("--leve",action="store_true",help="Referência espacial com menos pontos e sem malha corporal")
    a=ap.parse_args()
    result=export(a.video,a.areas,a.saida,a.cache,a.medir,a.leve)
    print(json.dumps(result,ensure_ascii=False))
