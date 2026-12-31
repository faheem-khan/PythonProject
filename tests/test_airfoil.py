"""Unit tests. They need the data files but no trained models, and run in a few seconds."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from airfoil.config import DUPLICATE_RMS, N_POINTS  # noqa: E402
from airfoil.data import (AirfoilData, Scaler, duplicate_groups, load_data, load_naca0012,  # noqa: E402
                          plausible_drag, rms_distance, split_rows)
from airfoil.metrics import rmse, scores  # noqa: E402
from airfoil.models import build_model, count_weights  # noqa: E402
from scripts.settle_labels import settle  # noqa: E402
from airfoil.train import predict, predict_noisy, train, weighted_mse  # noqa: E402


@pytest.fixture(scope="module")
def real():
    return load_data(include_synthetic=False)


@pytest.fixture(scope="module")
def small(real):
    rows = np.flatnonzero(real.airfoil < 40)
    return AirfoilData(real.names[:40], real.shapes[:40], real.airfoil[rows], real.flow[rows], real.targets[rows])


def test_data_shapes(real):
    assert real.shapes.shape[1:] == (N_POINTS, 2)
    assert len(real.airfoil) == len(real.flow) == len(real.targets)
    assert set(np.unique(real.flow[:, 1])) == {3e5, 5e5, 8e5}
    assert np.isfinite(real.targets).all() and (real.targets[:, 1] > 0).all()


def test_naca0012_is_removed_under_any_name(real):
    raw = load_data(include_synthetic=False, exclude_naca0012=False)
    assert "n0012" in raw.names                      # the copy that a name filter misses
    assert "n0012" not in real.names
    assert rms_distance(real.shapes, load_naca0012()).min() > DUPLICATE_RMS


def test_removing_shapes_keeps_rows_matched(real):
    raw = load_data(include_synthetic=False, exclude_naca0012=False)
    keep = raw.names[raw.airfoil] != "n0012"
    assert (raw.names[raw.airfoil[keep]] == real.names[real.airfoil]).all()
    assert (raw.targets[keep] == real.targets).all()


def test_plausible_drag_uses_the_flat_plate_limit():
    flow = np.array([[0.0, 5e5], [0.0, 5e5]])          # the limit at Re = 5e5 is 0.00376
    data = AirfoilData(np.array(["a"]), np.zeros((1, N_POINTS, 2)), np.zeros(2, int), flow,
                       np.array([[0.0, 0.0037], [0.0, 0.0038]]))
    assert plausible_drag(data).tolist() == [False, True]


def test_duplicate_groups():
    shape = load_naca0012()
    groups = duplicate_groups(np.stack([shape, shape * [1.0, 1.2], shape + 1e-5]))
    assert groups[0] == groups[2] != groups[1]


def test_turned_copy_counts_as_duplicate():
    shape = load_naca0012()
    turn = np.radians(1.0)
    turned = shape @ np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
    assert rms_distance(turned[None], shape)[0] > DUPLICATE_RMS
    groups = duplicate_groups(np.stack([shape, turned]))
    assert groups[0] == groups[1]


def test_settle_keeps_only_answers_two_ways_agree_on():
    right, close, false = (0.8, 0.0100), (0.8, 0.0103), (0.8, 0.0050)
    assert settle(right, close, None) == right          # the first two agree
    assert settle(right, false, close) == right         # the third way decides
    assert settle(false, right, close) == right
    assert settle(right, false, false) is None          # two false answers do not outvote more drag
    assert settle(None, right, close) == right
    assert settle(right, false, None) is None
    assert settle(right, None, None) is None


def test_airfoil_split_shares_no_shape(real):
    groups = duplicate_groups(real.shapes)[real.airfoil]
    sets = [set(groups[rows]) for rows in split_rows(real, "airfoil", seed=0)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])


def test_random_split_leaks_airfoils(real):
    train_rows, _, test_rows = split_rows(real, "random", seed=0)
    seen = np.isin(np.unique(real.airfoil[test_rows]), real.airfoil[train_rows])
    assert seen.mean() > 0.9


@pytest.mark.parametrize("protocol", ["random", "airfoil"])
def test_split_uses_every_row_once(real, protocol):
    rows = np.concatenate(split_rows(real, protocol, seed=1))
    assert len(rows) == len(real) and len(np.unique(rows)) == len(real)


def test_feature_scaler_matches_standardscaler(small):
    from sklearn.preprocessing import StandardScaler
    rows = np.arange(0, len(small), 2)
    expected = StandardScaler().fit_transform(small.shapes[small.airfoil[rows]].reshape(len(rows), -1))
    got = Scaler(small, rows, "feature").scale_shapes(small.shapes[small.airfoil[rows]]).reshape(len(rows), -1)
    assert np.allclose(got, expected, atol=1e-3)


def test_channel_scaler_keeps_the_outline(small):
    scaler = Scaler(small, np.arange(len(small)), "channel")
    assert np.ptp(scaler.shape_std, axis=0).max() < 1e-12
    scaled = scaler.scale_shapes(small.shapes[small.airfoil])
    assert np.allclose(scaled.mean(axis=(0, 1)), 0, atol=1e-3)
    assert np.allclose(scaled.std(axis=(0, 1)), 1, atol=1e-3)


def test_target_scaling_round_trip(small):
    scaler = Scaler(small, np.arange(len(small)), "feature")
    assert np.allclose(scaler.unscale_targets(scaler.scale_targets(small.targets)), small.targets, atol=1e-6)


@pytest.mark.parametrize("name", ["mlp", "cnn"])
def test_model_output_shape(name):
    assert build_model(name)(torch.zeros(5, N_POINTS, 2), torch.zeros(5, 2)).shape == (5, 2)


def test_models_have_similar_size():
    a, b = (count_weights(build_model(n)) for n in ("mlp", "cnn"))
    assert abs(a - b) / a < 0.05


def test_loss_counts_drag_twice():
    true = torch.zeros(4, 2)
    lift_off = torch.tensor([[1.0, 0.0]]).repeat(4, 1)
    drag_off = torch.tensor([[0.0, 1.0]]).repeat(4, 1)
    assert weighted_mse(drag_off, true) == 2 * weighted_mse(lift_off, true)


def test_metrics_on_known_values():
    true = np.array([[0.0, 0.0], [2.0, 2.0]])
    pred = np.array([[1.0, 0.0], [3.0, 2.0]])
    s = scores(true, pred)
    assert s["CL"] == {"RMSE": 1.0, "MAE": 1.0, "R2": 0.0}
    assert s["CD"]["R2"] == 1.0
    assert rmse([0, 0], [3, 3]) == 3.0


@pytest.mark.parametrize("name", ["mlp", "cnn"])
def test_training_lowers_the_loss_and_zero_noise_changes_nothing(small, name):
    rows = np.arange(len(small))
    model, scaler, history = train(small, rows, rows, name, "feature", seed=0, noise=1e-3, max_epochs=6)
    assert history[-1][1] < history[0][1]
    x, flow = small.shapes[small.airfoil[:8]], small.flow[:8]
    clean = predict(model, scaler, x, flow)
    noisy = predict_noisy(model, scaler, x, flow, 0.0, 3, np.random.default_rng(0))
    assert noisy.shape == (3, 8, 2) and np.allclose(noisy, clean, atol=1e-6)


def test_demo_page_packs_the_real_networks():
    """The weights inside the demo page are the ones of the saved networks."""
    import base64
    import json

    from airfoil.config import ROOT, RUNS
    from airfoil.runs import Run, load_run
    page, run = ROOT / "demo" / "airfoil_predictor.html", Run("cnn", "feature", True, "airfoil", 0)
    if not page.exists() or not (RUNS / f"{run.name}.pt").exists():
        pytest.skip("the page or the saved network is not here")
    start = page.read_text(encoding="utf-8").split("const W=")[1]
    packed = json.JSONDecoder().raw_decode(start)[0]["nets"]["cnn_feature"]
    first = load_run(run)[0].conv[0].weight.detach().numpy().ravel()
    assert np.array_equal(np.frombuffer(base64.b64decode(packed["conv"][0]["w"]), "<f4"), first)
