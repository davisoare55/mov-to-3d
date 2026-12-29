"""Segunda leitura de corpo e mãos fora do Mac: RTMO e RTMPose (Apache 2.0).

Ocupa o lugar dos leitores do macOS. No Windows roda em qualquer placa de vídeo com DirectX 12 (NVIDIA, AMD ou Intel).
Sem placa, ou se a resposta dela não bater com a do processador, quem lê é o processador. O OpenCV fica para quando
faltar o ONNX Runtime: ele erra as juntas do corpo em 2 a 4 pixels.
"""
import os
import threading
import zipfile

import cv2
import numpy as np

BODY = "rtmo-m_16xb16-600e_body7-640x640-39e78cc4_20231211.zip"
HAND = "rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip"
MEAN, STD = np.array([123.675, 116.28, 103.53], np.float32), np.array([58.395, 57.12, 57.375], np.float32)
SURE = .8              # abaixo disso a rede vê gente em mão ou objeto sozinhos
JOINTS = range(5, 13)       # COCO: ombros, cotovelos, punhos e quadris, esquerda antes da direita
SAME = .65             # duas caixas mais sobrepostas que isto são a mesma pessoa
# A rede do corpo junta as caixas repetidas dentro dela, e aí a saída muda de tamanho a cada quadro: no Windows o OpenCV
# derruba o programa quando ela cresce. Com estes limites ela devolve sempre as 200 melhores, e quem junta é `lone`.
FIXED = ((b"\x08\x01\x10\x01J\x04" + np.float32(SAME).tobytes(), b"\x08\x01\x10\x01J\x04" + np.float32(2).tobytes()),
         (b"\x08\x01\x10\x01J\x04" + np.float32(.15).tobytes(), b"\x08\x01\x10\x01J\x04" + np.float32(0).tobytes()))
_mine = threading.local()
_card, _turn = {}, threading.Lock()      # rede aberta no ONNX Runtime: False quando não dá para usar


def there(name):
    from areas_sensor import MODELS
    return (MODELS / name).is_file()


def raw(name, most=2):
    """O arquivo da rede. most: sobreposição a partir da qual ela juntaria duas caixas; o DirectX não aceita mais que 1."""
    from areas_sensor import MODELS
    with zipfile.ZipFile(MODELS / name) as z:
        data = z.read(next(n for n in z.namelist() if n.endswith("end2end.onnx")))
    for old, new in FIXED if name == BODY else ():
        if data.count(old) != 1:
            raise ValueError(f"Unexpected model file: {name}")
        data = data.replace(old, new)
    return data if name != BODY or most == 2 else data.replace(FIXED[0][1], FIXED[0][1][:-4] + np.float32(most).tobytes())


def net(name):
    """Uma rede por linha de execução: a do OpenCV não aceita duas leituras ao mesmo tempo."""
    kept = _mine.__dict__.setdefault("nets", {})
    if name not in kept:
        kept[name] = cv2.dnn.readNetFromONNX(np.frombuffer(raw(name), np.uint8))
    return kept[name]


def card(name, gpu=True):
    """A mesma rede no ONNX Runtime: na placa de vídeo mais forte do computador ou no processador. False se não der."""
    if os.name != "nt" or gpu and os.environ.get("MOV_TO_3D_CPU"):
        return False
    import onnxruntime as ort
    if gpu and "DmlExecutionProvider" not in ort.get_available_providers():
        return False
    o = ort.SessionOptions()
    o.enable_mem_pattern, o.execution_mode, o.log_severity_level = False, ort.ExecutionMode.ORT_SEQUENTIAL, 3
    dml = ("DmlExecutionProvider", dict(performance_preference="high_performance", device_filter="gpu"))
    s = ort.InferenceSession(raw(name, 1), o, providers=[dml] if gpu else ["CPUExecutionProvider"])
    return s if not gpu or "DmlExecutionProvider" in s.get_providers() else False


def alike(name, a, b):
    """As respostas da placa e do processador dizem a mesma coisa?"""
    if name == BODY:
        (a, p), (b, q) = ((x.reshape(-1, 5), y.reshape(-1, 17, 3)) for x, y in (a, b))
        i, j = lone(a), lone(b)
        return len(i) == len(j) and np.allclose(a[i], b[j], atol=1) and np.allclose(a[i, 4], b[j, 4], atol=.02) and np.allclose(p[i], q[j], atol=1)
    return all(x.shape == y.shape and np.allclose(x, y, atol=.01) for x, y in zip(a, b))


def pick(name, run):
    """Quem vai ler o vídeo: a placa, se a primeira resposta dela bater com a do processador, senão ele."""
    try:
        host = card(name, False)
        right = run(host)
    except Exception:           # sem o ONNX Runtime
        return False
    try:
        fast = card(name)
        return fast if fast and alike(name, run(fast), right) else host
    except Exception:           # placa ou driver com problema
        return host


def ask(name, x, out):
    """Respostas da rede."""
    def run(s):
        return s.run(list(out), {"input": x})

    with _turn:
        if name not in _card:
            _card[name] = pick(name, run)
        if _card[name]:
            try:
                return run(_card[name])
            except Exception:   # a placa caiu no meio do vídeo
                _card[name] = card(name, False)
                return run(_card[name])
    n = net(name)
    n.setInput(x)
    return n.forward(out)


def close():
    """Fecha as redes e devolve a memória da placa; a próxima leitura abre de novo."""
    with _turn:
        _card.clear()


def lone(box):
    """Uma caixa por pessoa, da mais certa para a menos certa: índices das linhas x0, y0, x1, y1, certeza."""
    keep, area = [], (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
    for i in np.argsort(-box[:, 4], kind="stable"):
        if box[i, 4] <= SURE:
            break
        q = box[keep]
        cross = (np.minimum(q[:, 2:4], box[i, 2:4]) - np.maximum(q[:, :2], box[i, :2])).clip(0).prod(1)
        if not (cross > SAME * (area[keep] + area[i] - cross)).any():
            keep.append(i)
    return keep


def body(im):
    """Pessoas de um quadro: (pessoas, 8 juntas, x y confiança), na ordem de areas_sensor.BOTH."""
    h, w = im.shape[:2]
    k = min(640 / h, 640 / w)
    a = np.full((640, 640, 3), 114, np.uint8)
    small = cv2.resize(im, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    a[:small.shape[0], :small.shape[1]] = small
    box, pts = ask(BODY, a.transpose(2, 0, 1)[None].astype(np.float32), ("dets", "keypoints"))
    pts = pts.reshape(-1, 17, 3)[lone(box.reshape(-1, 5))][:, JOINTS].astype(float)
    pts[..., :2] /= k
    return pts[(pts[..., 2] > .3).sum(1) >= 4]


def hand(im):
    """21 pontos de uma mão num recorte quadrado (x, y de 0 a 1) e a confiança de cada um."""
    a = cv2.cvtColor(cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    x, y = ask(HAND, ((a - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32), ("simcc_x", "simcc_y"))
    x, y = x[0], y[0]
    return np.stack([x.argmax(1), y.argmax(1)], 1) / x.shape[1], np.minimum(x.max(1), y.max(1))
