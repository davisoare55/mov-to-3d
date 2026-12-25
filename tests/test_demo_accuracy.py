"""The numbers in the README come from this committed result."""
from pathlib import Path
import sys

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_demo_camera_matches_the_scene_that_generated_it(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    from check_accuracy import main
    out = main(EXAMPLES / "demo.areas.json")
    sys.modules.pop("check_accuracy")
    assert out["camera_error_cm"]["median"] < .2 and out["camera_error_cm"]["max"] < .6
    assert abs(out["focal_px"] - out["true_focal_px"]) < 5
