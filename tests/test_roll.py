"""Tests for the roll search module, ``pandoravisibility.roll``."""

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time

from pandoravisibility import Visibility, roll

LINE1 = "1 67395U 80229J   26057.99991898  .00000000  00000-0  37770-3 0    03"
LINE2 = "2 67395  97.8045 237.7476 0005389  58.8601 301.3159 14.88429171    08"


def test_rank_rolls_orders_by_count_then_power_then_row():
    """Most usable samples first, mean power over them next, row last."""
    st_ok = np.array(
        [
            [True, False, False],  # 1 sample
            [True, True, False],  # 2 samples, low power
            [True, True, False],  # 2 samples, high power
            [True, True, False],  # 2 samples, same high power: later row
        ]
    )
    solar = np.array([[0.9] * 3, [0.5] * 3, [0.8] * 3, [0.8] * 3])
    usable = np.ones(3, dtype=bool)
    order = roll.rank_rolls(st_ok, solar, usable)
    assert order.tolist() == [2, 3, 1, 0]
    assert roll.pick_roll(st_ok, solar, usable) == 2


def test_rank_rolls_weights_and_unusable_samples():
    """Weights replace the plain count, and unusable samples never count."""
    st_ok = np.array([[True, False, True], [False, True, False]])
    solar = np.ones((2, 3))
    # Row 0 has two samples of weight 1, row 1 one sample of weight 5
    assert roll.pick_roll(st_ok, solar, np.ones(3, bool), np.array([1, 5, 1])) == 1
    # With every sample unusable there is nothing to rank
    assert roll.rank_rolls(st_ok, solar, np.zeros(3, bool)).size == 0
    assert roll.pick_roll(st_ok, solar, np.zeros(3, bool)) is None


def test_best_roll_matches_get_visibility():
    """The module search is the one get_visibility(optimize_roll=True) runs."""
    vis = Visibility(LINE1, LINE2)
    target = SkyCoord(ra=79.17, dec=45.99, unit="deg")
    times = Time("2026-02-27T00:00:00") + np.arange(0, 180, 2) * u.min
    expected = vis.get_visibility(
        target, times, optimize_roll=True, roll_step=5 * u.deg, min_power_frac=0.6
    )

    pre = vis._precompute(times)
    target_b = vis._target_unit(target, times)
    result = roll.best_roll(
        vis,
        target_b[:, 0].copy(),
        pre,
        np.arange(0, 360, 5.0),
        target_b=target_b,
        min_power_frac=0.6,
        trace_field=vis._trace_field(target, times),
    )
    assert result["roll_deg"] == expected["roll_deg"][0]
    assert result["n_visible"] == expected["n_visible"]
    np.testing.assert_array_equal(result["visible"], expected["visible"])
