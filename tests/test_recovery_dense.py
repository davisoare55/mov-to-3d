"""Dense evidence reaches actual observations and keeps hidden frames absent."""
import cv2
import numpy as np
import pytest

import areas_again
import areas_recovery
import areas_target
from test_areas_again import film, place


@pytest.mark.parametrize("start, end", [(20, 23), (20, 32), (8, 53)])
def test_real_flow_restores_measured_points_after_gap(start, end):
    grays, masks = film(range(start, end))
    scale = .65
    obs, _ = areas_target.trails(grays, masks, scale)
    new, report = areas_again.reconnect(grays, masks, obs, scale, mode="dense")
    assert report["ligadas"] == 1
    event = report["eventos"][0]
    assert event["metodo"] == "fluxo_denso" and event["ultimo"] > end
    assert np.isnan(new[:, start:end]).all()
    finite = np.isfinite(obs)
    np.testing.assert_array_equal(new[finite], obs[finite])
    ids = np.isfinite(obs[:, start - 1, 0]) & np.isfinite(new[:, end, 0])
    old, expected = place(start - 1), place(end)
    src = (obs[ids, start - 1] + .5) * scale - .5
    local = np.linalg.solve(old[:, :2], (src - old[:, 2]).T)
    target = (expected[:, :2] @ local).T + expected[:, 2]
    measured = (new[ids, end] + .5) * scale - .5
    assert ids.sum() > 60
    assert np.percentile(np.linalg.norm(measured - target, axis=1), 95) < 1


def test_wrong_background_print_and_cut_do_not_become_measurements():
    grays, masks = film(range(20, 32))
    obs, _ = areas_target.trails(grays, masks, 1.)
    out, report = areas_again.reconnect(grays, masks, obs, 1., cuts=[25], mode="dense")
    assert report["lacunas"] == 0
    np.testing.assert_array_equal(out, obs)
    for fill in (lambda im: np.full_like(im, 80), lambda im: 255 - im):
        wrong = grays[:32] + [fill(im) for im in grays[32:]]
        out, report = areas_again.reconnect(wrong, masks, obs, 1., mode="dense")
        assert report["ligadas"] == 0
        np.testing.assert_array_equal(out, obs)


@pytest.mark.parametrize("same", [True, False])
def test_destination_rival_reciprocity(same):
    grays, masks = film(range(20, 32))
    obs, _ = areas_target.trails(grays, masks, 1.)
    rivals = np.roll(masks[32], 155, axis=1)
    translated = np.roll(grays[32], 155, axis=1)
    grays[32][rivals] = translated[rivals] if same else 255 - translated[rivals]
    out, report = areas_again.reconnect(grays, masks, obs, 1., rivals=lambda f: [rivals] if f == 32 else [])
    event = report["eventos"][0]
    if same:
        assert report["ligadas"] == 0 and event["estado"] == "ambigua"
        np.testing.assert_array_equal(out, obs)
    else:
        assert report["ligadas"] == 1 and event["metodo"] == "fluxo_denso"


@pytest.mark.parametrize("issue", [TimeoutError, cv2.error])
def test_flow_failure_falls_back_without_partial_writes(monkeypatch, issue):
    grays, masks = film(range(20, 32))
    obs, _ = areas_target.trails(grays, masks, 1.)
    baseline, base = areas_again.reconnect(grays, masks, obs, 1., mode="off")

    def broken(*args):
        raise issue

    monkeypatch.setattr(areas_recovery, "pair", broken)
    dense, report = areas_again.reconnect(grays, masks, obs, 1., mode="dense")
    assert not report["ligadas"]
    assert report["eventos"][0]["estado"] in {"tempo_esgotado", "fluxo_indisponivel"}
    np.testing.assert_array_equal(dense, obs)
    auto, report = areas_again.reconnect(grays, masks, obs, 1.)
    assert report["ligadas"] == base["ligadas"] == 1
    assert report["eventos"][0]["metodo"] == "estampa"
    assert report["eventos"][0]["motivo_fluxo"] == ("tempo_esgotado" if issue is TimeoutError else "fluxo_indisponivel")
    np.testing.assert_array_equal(auto, baseline)


def test_prepare_uses_flow_only_with_loss_and_reuses_frames(monkeypatch):
    import areas_link
    import areas_sensor

    for cover, expected in [((), 0), (range(20, 32), 1)]:
        grays, masks = film(cover)
        calls = []

        def load(*args):
            calls.append("decode")
            return [cv2.cvtColor(g, cv2.COLOR_GRAY2BGR) for g in grays], 1., None, None

        def track(*args, **kwargs):
            return [dict(nome="box", m=masks, tem=masks.any((1, 2)), conferencia=[])], []

        monkeypatch.setattr(areas_sensor, "load_frames", load)
        monkeypatch.setattr(areas_target, "track", track)
        monkeypatch.setattr(areas_link, "relink", lambda *args: None)
        with monkeypatch.context() as promote:
            if not expected:
                promote.setattr(areas_recovery, "recover", lambda *args: pytest.fail("fluxo sem lacuna"))
            rows, _, _, _ = areas_target.prepare("fixture", 0, len(grays), [], None)
        assert calls == ["decode"]
        assert rows[0]["recuperacao"]["ligadas"] == expected
        if expected:
            assert rows[0]["recuperacao"]["eventos"][0]["metodo"] == "fluxo_denso"
            assert np.isfinite(rows[0]["trilhas"][:, 19, 0] + rows[0]["trilhas"][:, 32, 0]).sum() > 60
    with pytest.raises(ValueError, match="recovery"):
        areas_target.prepare("fixture", 0, 0, [], None, recovery="unknown")


def test_reentry_at_new_position_zoom_and_turn():
    rng = np.random.default_rng(12)
    print_gray = cv2.GaussianBlur(rng.integers(0, 255, (96, 96), dtype=np.uint8), (5, 5), 0)
    solid = np.ones_like(print_gray)
    transforms, grays, masks = [], [], []
    for f in range(36):
        after = f >= 20
        zoom, angle = (1.42, 44.) if after else (1., 2.)
        mat = cv2.getRotationMatrix2D((47.5, 47.5), angle, zoom)
        mat[:, 2] += [222. + f, 70.] if after else [9. + f, 65.]
        m = cv2.warpAffine(solid, mat, (450, 300), flags=cv2.INTER_NEAREST) > 0
        gray = cv2.warpAffine(print_gray, mat, (450, 300), borderValue=55)
        transforms.append(mat)
        masks.append(m if f < 10 or after else np.zeros_like(m))
        grays.append(gray if f < 10 or after else np.full_like(gray, 55))
    masks = np.stack(masks)
    obs, _ = areas_target.trails(grays, masks, 1.)
    linked, report = areas_again.reconnect(grays, masks, obs, 1., mode="dense")
    assert report["ligadas"] == 1
    a, f = (report["eventos"][0][key] for key in ("referencia", "retorno"))
    ids = np.isfinite(obs[:, a, 0]) & np.isfinite(linked[:, f, 0])
    truth = transforms[f] @ np.linalg.inv(np.vstack([transforms[a], [0, 0, 1]]))
    expected = obs[ids, a] @ truth[:, :2].T + truth[:, 2]
    assert ids.sum() >= 24
    assert np.percentile(np.linalg.norm(linked[ids, f] - expected, axis=1), 95) < 1.5
    assert np.isnan(linked[:, 10:20]).all()


def test_separate_reentry_exposes_candidate_and_keeps_tracks_independent():
    grays, masks = film(range(20, 32))
    rows = []
    for tag, section in [("before", slice(0, 20)), ("after", slice(32, None))]:
        visible = np.zeros_like(masks)
        visible[section] = masks[section]
        obs, _ = areas_target.trails(grays, visible, 1.)
        rows.append(dict(nome="box", m=visible, tem=visible.any((1, 2)), trilhas=obs, recuperacao={}, recorte={"arquivo": tag}))
    before = [r["trilhas"].copy() for r in rows]
    areas_again.separate_candidates(grays, rows, 1., cuts=[25], rivals=lambda r, f: [])
    assert all(not r["recuperacao"] for r in rows)
    areas_again.separate_candidates(grays, rows, 1., cuts=[], rivals=lambda r, f: [])
    candidate, = rows[0]["recuperacao"]["candidatas"]
    assert candidate["estado"] == "candidata" and candidate["recorte"]["arquivo"] == "after"
    for r, original in zip(rows, before):
        np.testing.assert_array_equal(r["trilhas"], original)


def test_auto_keeps_baseline_points_and_only_adds_consistent_new_samples():
    grays, masks = film(range(20, 32))
    obs, _ = areas_target.trails(grays, masks, 1.)
    off, _ = areas_again.reconnect(grays, masks, obs, 1., mode="off")
    auto, report = areas_again.reconnect(grays, masks, obs, 1.)
    known = np.isfinite(off)
    np.testing.assert_array_equal(auto[known], off[known])
    assert report["eventos"][0]["observacoes_fluxo"] > 0
    assert np.isnan(auto[:, 20:32]).all()


def test_baseline_and_flow_disagree_on_identity():
    original = np.full((10, 3, 2), np.nan)
    baseline, measured = original.copy(), original.copy()
    baseline[:, :2] = 10
    measured[:] = 10.1
    measured[0, 1] = 20
    extra, rejected = areas_again.supplement_dense(original, baseline, measured, 1.)
    assert rejected == 1
    assert not extra[:, :2].any() and extra[1:, 2].all() and not extra[0, 2]
    measured[1:6, :2] = 20
    extra, rejected = areas_again.supplement_dense(original, baseline, measured, 1.)
    assert rejected == 6 and not extra.any()


@pytest.mark.parametrize("mode", ["auto", "dense"])
@pytest.mark.parametrize("plausible", [True, False])
def test_unreadable_rival_blocks_only_plausible_identity(mode, plausible):
    grays, masks = film(range(20, 32))
    obs, _ = areas_target.trails(grays, masks, 1.)
    if plausible:
        rival = np.roll(masks[32], 145, axis=1)
    else:
        rival = np.zeros_like(masks[32])
        rival[15:21, 15:21] = True
    grays[32][rival] = 120
    out, report = areas_again.reconnect(grays, masks, obs, 1., mode=mode,
                                        rivals=lambda frame: [rival] if frame == 32 else [])
    if plausible:
        assert report["ligadas"] == 0
        assert report["eventos"][0]["estado"] == "ambigua"
        np.testing.assert_array_equal(out, obs)
    else:
        assert report["ligadas"] == 1
        assert report["eventos"][0]["metodo"] == "fluxo_denso"



def test_direct_consensus_never_inherits_a_duplicate_reference_or_a_conflicting_id(monkeypatch):
    n = 44
    base = np.full((12, n, 2), np.nan, np.float32)
    base[:, :17] = 5.
    baseline, flow = base.copy(), base.copy()
    flow[:, 21:] = 60.
    extra = np.isfinite(flow[..., 0]) & ~np.isfinite(base[..., 0])
    extra[2] = False
    seen = []

    def read(grays, masks, window, scale, *, holes, direct):
        ref, _, frames = holes[0]
        seen.append((grays[ref], [grays[i] for i in frames]))
        value = window.copy()
        value[:, list(frames)] = 60.25
        value[1, list(frames)] = 102. if len(seen) == 1 else np.nan
        value[3, list(frames)] = [500., 500.] if len(seen) == 1 else 60.
        return value, 1, 1

    monkeypatch.setattr(areas_again, "again", read)
    frames = list(range(n))
    count = areas_again.check_return(frames, frames, base, baseline, flow, extra, 1., 16, 21, 21, 41, 3, lambda i: [])
    assert count > 0 and [r[0] for r in seen] == [16, 10, 4]
    assert all(r[1] == list(range(21, 41)) for r in seen)
    assert not extra[1, 28:41].any() and not extra[2].any()
    assert extra[0, 21:41].all() and extra[3, 21:41].all()
    assert np.all(flow[3, 21:41] == 60.) and np.all(flow[0, 21:41] == 60.25)
    assert not extra[:, :21].any()
    # No observed value outside the independently tested window can be replaced.
    assert np.all(flow[:, 41:] == 60.) and np.all(flow[:, :17] == 5.)


def test_no_unverified_bridge_across_mask_loss_or_a_cut_in_direct_views():
    grays, masks = film(range(20, 32))
    obs, _ = areas_target.trails(grays, masks, 1.)
    new, report = areas_again.reconnect(grays, masks, obs, 1., cuts=[8, 45])
    event, = report["eventos"]
    assert event["retorno"] == 32 and event["ultimo"] < 45
    assert np.isnan(new[:, 20:32]).all()
    np.testing.assert_array_equal(new[:, 45:], obs[:, 45:])
