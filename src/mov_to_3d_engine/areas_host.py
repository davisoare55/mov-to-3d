"""O que muda de um computador para outro: placa de vídeo, pastas do sistema e ambientes Python.

O resto do motor é o mesmo no Mac e no Windows; nada fora daqui deve perguntar em qual sistema está.
"""
import contextlib
import os
from pathlib import Path

WINDOWS = os.name == "nt"


def device():
    """Placa de vídeo do PyTorch: NVIDIA, Apple ou, sem nenhuma, o processador."""
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def tidy():
    """Devolve a memória de vídeo que o PyTorch guarda para reutilizar."""
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


def vacate():
    """Solta tudo o que dá para abrir de novo: redes de leitura e a sobra do PyTorch. Só do que já foi carregado aqui."""
    import gc
    import sys
    if "areas_second" in sys.modules:
        sys.modules["areas_second"].close()
    if "torch" in sys.modules:
        gc.collect()
        tidy()


def exact(kind):
    """Contexto que mantém a conta em precisão cheia na placa indicada."""
    import torch
    return torch.autocast(kind, enabled=False) if kind in ("mps", "cuda") else contextlib.nullcontext()


def support():
    if os.environ.get("MOV_TO_3D_HOME"):    # pasta escolhida na instalação
        return Path(os.environ["MOV_TO_3D_HOME"])
    if WINDOWS:
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local") / "MOVto3D"
    return Path.home() / "Library/Application Support/MOVto3D"


def cache():
    return support() / "Cache" if WINDOWS else Path.home() / "Library/Caches/MOVto3D"


def python(folder):
    """Interpretador dentro de um ambiente criado pelo uv."""
    return Path(folder) / ("Scripts/python.exe" if WINDOWS else "bin/python")


def vision_python():
    """Ambiente separado da identificação, da profundidade e do corpo."""
    return Path(os.environ.get("MOV_TO_3D_SAM31_PYTHON") or python(Path(__file__).resolve().parents[2] / ".venv-sam31"))


def vision_env():
    """Variáveis para abrir esse ambiente. No Windows, as bibliotecas da NVIDIA dele vêm antes das do PyTorch no PATH.

    O PyTorch põe as dele lá, a cuDNN acha as próprias partes pelo PATH, e duas versões misturadas abrem um aviso de erro.
    Antes, este processo solta a memória da placa que não está usando: sem espaço, o outro anda várias vezes mais devagar.
    """
    vacate()
    env = dict(os.environ)
    own = vision_python().parents[1] / "Lib/site-packages/nvidia"
    if WINDOWS and own.is_dir():
        env["PATH"] = os.pathsep.join([str(own / "cudnn/bin"), str(own / "cu13/bin/x86_64"), env.get("PATH", "")])
    return env
