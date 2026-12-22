import numpy as np
import pytest

from bottle_volume.engine import Options, recalculate
from bottle_volume.geometry import Profile, build, cumulative
from bottle_volume.mesh import obj


@pytest.mark.parametrize(
    "top,bottom,aspect,k",
    [
        (30, 30, 1, np.pi / 4),
        (0, 40, 1, np.pi / 4),
        (15, 40, 1, np.pi / 4),
        (30, 30, 2, 1),
        (30, 30, 0.6, np.pi / 4),
    ],
)
def test_analytic(top, bottom, aspect, k):
    n = 2000
    w = top + (bottom - top) * (np.arange(n) + 0.5) / n
    p = Profile(
        width=w,
        depth=w * aspect,
        factor=[k] * n,
        shape="conical",
        wall=[0] * n,
        height_mm=200,
        full=0,
    )
    expected = 200 * k * aspect * (top**2 + top * bottom + bottom**2) / 3000
    assert p.values(0, None)[1] == pytest.approx(expected, rel=1e-6)
    assert np.all(np.diff(p.curve()) <= 0)
    assert p.values(1, 700) == (0, 0)
    assert p.values(0, 700) == (1, 700)


def test_mixed():
    assert cumulative(np.array([1.0, np.pi, 2.0]), 2).tolist() == pytest.approx(
        [6 + 2 * np.pi, 4 + 2 * np.pi, 4, 0]
    )
    with pytest.raises(ValueError):
        cumulative(np.array([-1]), 1)


def test_scale_two_views_and_mesh():
    a = build(np.full(240, 75.0), np.full(240, 42.0), 240, shape="rounded_rectangular")
    b = build(
        np.full(480, 150.0), np.full(960, 168.0), 240, shape="rounded_rectangular"
    )
    assert a.values(0.53, None) == pytest.approx(b.values(0.53, None))
    assert a.factor[20] < a.factor[140]
    assert obj(a).count("f ") > 100
    assert a.values(0.51, 700)[1] < a.values(0.5, 700)[1]


@pytest.mark.parametrize("capacity", [-1, 0, 50001, float("nan")])
def test_bad_capacity(capacity):
    with pytest.raises(ValueError):
        Options(nominal_capacity_ml=capacity)


def test_unknown():
    p = build(np.ones(240) * 80)
    assert recalculate(p, 0.5).estimated_remaining_ml is None
    assert recalculate(p, 1, 700).estimated_remaining_ml == 0
    assert recalculate(p, p.full, 700).estimated_remaining_ml == 700
    r = recalculate(p, 0.5, 700)
    assert (
        r.volume_interval_ml.lower
        <= r.estimated_remaining_ml
        <= r.volume_interval_ml.upper
    )
    assert not r.volume_interval_ml.calibrated
