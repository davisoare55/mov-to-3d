"""Quadros sem perdas em blocos. O índice é sempre o da sequência inteira."""
from collections import OrderedDict
import operator
import shutil
import sys
import tempfile
import threading

import numpy as np

LIMIT = 128 * 1024**2
RESERVE = 5 * 1024**3


class Blocks:
    """Fase de escrita sequencial seguida de consultas concorrentes em qualquer direção."""

    def __init__(self, frame, chunk_bytes=4 * 1024**2, capacity=4):
        self.shape = frame.shape
        self.size = frame.nbytes
        if frame.dtype != np.uint8 or not self.size or capacity < 1:
            raise ValueError("Formato de quadro inválido")
        self.chunk = max(1, chunk_bytes // self.size)
        self.capacity = capacity
        self.count = 0
        self.lock = threading.Lock()
        self.blocks = OrderedDict()
        self.file = tempfile.TemporaryFile()

    def __len__(self):
        return self.count

    def append(self, frame):
        if frame.shape != self.shape or frame.dtype != np.uint8:
            raise ValueError("O formato mudou durante o vídeo")
        if self.count % self.chunk == 0:
            if shutil.disk_usage(tempfile.gettempdir()).free < RESERVE + self.chunk * self.size:
                raise OSError("Espaço insuficiente para o próximo bloco de vídeo")
        with self.lock:
            self.file.seek(self.count * self.size)
            if self.file.write(np.ascontiguousarray(frame)) != self.size:
                raise OSError("Gravação parcial de quadro")
            self.blocks.pop(self.count // self.chunk, None)
            self.count += 1

    def index(self, key):
        i = operator.index(key)
        if i < 0:
            i += self.count
        if not 0 <= i < self.count:
            raise IndexError(key)
        return i

    def __getitem__(self, key):
        if isinstance(key, slice):
            return [self[i] for i in range(*key.indices(self.count))]
        i = self.index(key)
        block, at = divmod(i, self.chunk)
        with self.lock:
            if block not in self.blocks:
                start = block * self.chunk
                self.file.seek(start * self.size)
                length = min(self.count - start, self.chunk) * self.size
                raw = self.file.read(length)
                if len(raw) != length:
                    raise OSError("Leitura parcial de bloco")
                if len(self.blocks) >= self.capacity:
                    self.blocks.popitem(last=False)
                self.blocks[block] = np.frombuffer(raw, np.uint8).reshape((-1, *self.shape))
            self.blocks.move_to_end(block)
            return self.blocks[block][at]

    def __setitem__(self, key, frame):
        i = self.index(key)
        if frame.shape != self.shape or frame.dtype != np.uint8:
            raise ValueError("Quadro incompatível")
        with self.lock:
            self.file.seek(i * self.size)
            if self.file.write(np.ascontiguousarray(frame)) != self.size:
                raise OSError("Gravação parcial de quadro")
            self.blocks.pop(i // self.chunk, None)


def append_frame(frames, frame, expected=0):
    if sys.platform == "darwin" and isinstance(frames, list) and max(expected, len(frames)+1)*frame.nbytes > LIMIT:
        store = Blocks(frame)
        for item in frames:
            store.append(item)
        frames = store
    frames.append(frame)
    return frames

def map_frames(pool, fn, frames):
    """A fila da CPU recebe índices em grupos limitados. Nunca prende o vídeo na fila."""
    if not isinstance(frames, Blocks):
        return list(pool.map(fn, frames))
    results = []
    for start in range(0, len(frames), 64):
        indices = range(start, min(len(frames), start+64))
        results.extend(pool.map(lambda i: fn(frames[i]), indices))
    return results
