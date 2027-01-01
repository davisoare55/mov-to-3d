"""Mac: a placa identifica as coisas enquanto o processador ainda lê rosto, mãos e pontos.

As duas leituras não dependem uma da outra e usam partes diferentes da máquina. O resultado vai para o
mesmo cache da leitura normal: se o adiantamento não servir, ela refaz sozinha e nada muda.
"""
import atexit
import os
import sys
import threading
import cv2
import numpy as np

ROOM = 16 * 1024**3     # as duas leituras juntas ocupam memória que um Mac menor não tem de sobra
JUMP = 18.              # diferença média entre quadros vizinhos (0 a 255) que pode ser um corte


def roomy():
    import platform
    if sys.platform != "darwin" or platform.machine() != "arm64":     # no Mac Intel tudo sai do processador
        return False
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") >= ROOM


def steady(images):
    """Sem salto grande de imagem. Os quadros procurados mudam com os cortes, que só se conhecem depois."""
    previous = None
    for frame in images:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        current = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.int16)
        if previous is not None and np.abs(current - previous).mean() >= JUMP:
            return False
        previous = current
    return True


class Ahead:
    def __init__(self, video, names, cache=None, depth=True, map_views=True):
        self.given, self.job, self.children = (video, names, cache, depth, map_views), None, []
        self.over = False

    def __call__(self, key, first, images):
        """Chamado assim que os quadros estão abertos."""
        if self.job is None and steady(images):
            self.job = threading.Thread(target=self.read, args=(key, first, images), daemon=True)
            atexit.register(self.stop)
            self.job.start()

    def read(self, key, first, images):
        from areas_sensor import _thumb, wanted, world_once
        from areas_target import look_at
        video, names, cache, depth, map_views = self.given
        n = len(images)
        try:
            ids = wanted(n, ())
            data = dict(key=key, n=n, first=first)
            if len(ids) <= 24:          # os mesmos quadros que a leitura normal usaria
                data.update(frames_idx=np.array(ids), frames_bgr=np.stack([_thumb(images[i], 1008) for i in ids]))
            del images
            world_once(data, video, (), names, depth=depth, cache=cache, look_frames=look_at(n, ()), map_views=map_views, children=self)
        except Exception as e:          # a leitura normal vem depois e diz o motivo, se houver
            if not self.over:
                print(f"Identificação adiantada não serviu: {e}", flush=True)

    def append(self, child):
        self.children.append(child)
        if self.over:               # o pedido de parar chegou enquanto ele nascia
            child.terminate()

    def stop(self):
        self.over = True
        for child in list(self.children):
            if child.poll() is None:
                child.terminate()
        if self.job is not None:
            self.job.join(10)

    def settle(self, cuts):
        """Espera o que foi adiantado; com cortes, os quadros são outros e não adianta esperar."""
        if self.job is None:
            return
        self.stop() if len(cuts) else self.job.join()
        atexit.unregister(self.stop)
