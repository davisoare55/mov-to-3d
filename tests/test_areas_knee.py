import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src/mov_to_3d_engine"))
from areas_mesh import knee_support


def test_knee():
    j = np.zeros((12, 15, 3))
    j[:, 9:11, 1] = -.55
    j[:, 12, 1] = -.50
    j[:, 12, 2] = .5
    z = dict(juntas=j, linhas=np.arange(12)[:, None], malha=np.zeros((12, 1, 3)))
    visible = np.ones(12, bool)
    shots = np.zeros(12)
    assert (knee_support(z, shots, visible) == 1).all()
    visible[2] = False
    assert knee_support(z, shots, visible)[2] == -1
    shots[:4] = 1
    assert (knee_support(z, shots, visible)[:4] == -1).all()
    j[:, 11] = j[:, 12]
    assert (knee_support(z, shots, visible)[4:] == 0).all()
    j[5, 11] = np.nan
    assert knee_support(z, shots, visible)[5] == -1
