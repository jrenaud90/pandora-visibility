"""Tests for the roll search module, ``pandoravisibility.roll``, and the radiator
keep-out it judges."""

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time

from pandoravisibility import Visibility, roll

LINE1 = "1 67395U 80229J   26057.99991898  .00000000  00000-0  37770-3 0    03"
LINE2 = "2 67395  97.8045 237.7476 0005389  58.8601 301.3159 14.88429171    08"
TARGET = SkyCoord(ra=79.17, dec=45.99, unit="deg")
TIMES = Time("2026-02-27T00:00:00") + np.arange(0, 180, 2) * u.min


def _table(passed, score, reaction="drop", boresight=None):
    """A hand-made RollTable with one per-sample criterion ``c``."""
    passed = np.asarray(passed, dtype=bool)
    n_rolls, n_samples = passed.shape
    criterion = roll.RollCriterion("c", False, 1.0, reaction, measure=None)
    return roll.RollTable(
        roll_degs=np.arange(n_rolls, dtype=float),
        sample_weights=np.ones(n_samples, int),
        boresight={"sun": np.ones(n_samples, bool) if boresight is None else boresight},
        criteria=[criterion],
        metric={"c": np.zeros(passed.shape)},
        passed={"c": passed},
        score={"c": np.asarray(score, dtype=float)},
        evaluated={"c": np.ones(n_rolls, bool)},
        tracker_ok=[np.zeros(passed.shape, bool)] * 2,
        solar=np.ones(passed.shape),
    )


# =====================================================================================
# Selection
# =====================================================================================
def test_select_roll_longest_duration_then_score():
    """The longest visible roll wins; within the tolerance the best score does."""
    passed = [[1] * 100, [1] * 99 + [0], [1] * 90 + [0] * 10]
    score = np.array([[0.2] * 100, [0.9] * 100, [1.0] * 100])
    table = _table(passed, score)
    assert roll.select_roll(table, tolerance=0.0) == 0
    assert roll.select_roll(table, tolerance=0.02) == 1
    assert roll.select_roll(table, tolerance=0.2) == 2


def test_select_roll_scores_only_visible_samples_and_ties():
    """The mean score skips samples that are not visible; ties go to the
    longer duration, then the lower row."""
    passed = [[1, 1, 0], [1, 1, 1], [1, 1, 1]]
    score = [[0.5, 0.5, 0.0], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]
    assert roll.select_roll(_table(passed, score), tolerance=0.5) == 1
    # Nothing visible anywhere
    assert roll.select_roll(_table(np.zeros((2, 3)), np.zeros((2, 3)))) is None


def test_reactions_and_relaxation_in_visible():
    """Only "drop" criteria and the boresight limit visibility."""
    boresight = np.array([True, True, False])
    drop = _table([[1, 0, 1]], [[1, 0, 1]], boresight=boresight)
    assert drop.visible().tolist() == [[True, False, False]]
    assert drop.visible(relax=["c"]).tolist() == [[True, True, False]]
    assert drop.visible(relax=["c", "boresight"]).tolist() == [[True, True, True]]
    warn = _table([[1, 0, 1]], [[1, 0, 1]], reaction="warn", boresight=boresight)
    assert warn.visible().tolist() == [[True, True, False]]


def test_composite_is_the_weighted_mean_of_scored_criteria():
    """Per-roll scores broadcast over the samples; weight-0 criteria are left
    out."""
    table = _table([[1, 1]], [[1.0, 0.0]])
    power = roll.RollCriterion("power", True, 3.0, "drop", measure=None)
    gate = roll.RollCriterion("gate", True, 0.0, "drop", measure=None)
    table.criteria = [power, gate] + table.criteria
    for name, value in (("power", 0.5), ("gate", 1.0)):
        table.metric[name] = table.score[name] = np.array([value])
        table.passed[name] = np.array([True])
        table.evaluated[name] = np.array([True])
    np.testing.assert_allclose(table.composite(), [[(3 * 0.5 + 1.0) / 4, 1.5 / 4]])


# =====================================================================================
# Evaluation and search
# =====================================================================================
def test_best_roll_matches_get_visibility():
    """The module search is the one get_visibility(optimize_roll=True) runs."""
    vis = Visibility(LINE1, LINE2)
    expected = vis.get_visibility(
        TARGET, TIMES, optimize_roll=True, roll_step=5 * u.deg, min_power_frac=0.6
    )
    pre = vis._precompute(TIMES)
    target_b = vis._target_unit(TARGET, TIMES)
    result = roll.best_roll(
        vis,
        target_b[:, 0].copy(),
        pre,
        np.arange(0, 360, 5.0),
        target_b=target_b,
        min_power_frac=0.6,
        trace_field=vis._trace_field(TARGET, TIMES),
    )
    assert result["roll_deg"] == expected["roll_deg"][0]
    assert result["n_visible"] == expected["n_visible"]
    assert result["roll_score"] == expected["roll_score"][0]
    np.testing.assert_array_equal(result["visible"], expected["visible"])


def test_get_roll_table_contents_and_pruning(monkeypatch):
    """The table holds every criterion, a roll the power floor drops is never
    measured on the trace, and pruning does not change the pick."""
    vis = Visibility(LINE1, LINE2, radiator_sun_min=60 * u.deg)
    measured = []
    real = roll.trace.robust_contamination

    def counting(roll_degs, *args):
        measured.append(len(roll_degs))
        return real(roll_degs, *args)

    monkeypatch.setattr(roll.trace, "robust_contamination", counting)
    kwargs = dict(roll_step=10 * u.deg, min_power_frac=0.8)
    table = vis.get_roll_table(TARGET, TIMES, **kwargs)
    names = [criterion.name for criterion in table.criteria]
    assert names == ["power", "star_tracker", "trace", "radiator"]
    assert set(table.boresight) == {"moon", "sun", "earthlimb"}
    assert table.passed["radiator"].shape == (36, len(TIMES))
    alive = table.evaluated["trace"]
    assert measured == [alive.sum()]
    assert not alive[~table.passed["power"]].any()
    full = vis.get_roll_table(TARGET, TIMES, prune=False, **kwargs)
    assert full.evaluated["radiator"].all()
    assert roll.select_roll(full) == roll.select_roll(table)


def test_nothing_visible_still_holds_a_roll():
    """A power floor no roll reaches drops everything, yet a roll is held."""
    vis = Visibility(LINE1, LINE2)
    result = vis.get_visibility(
        TARGET, TIMES, optimize_roll=True, roll_step=10 * u.deg, min_power_frac=1.0
    )
    assert result["n_visible"] == 0
    assert np.isfinite(result["roll_deg"][0])
    assert np.isnan(result["roll_score"][0])


# =====================================================================================
# Radiator keep-out
# =====================================================================================
def test_radiator_keepout_in_roll_search():
    """With the keep-out dropping, no visible timestep violates it; with it
    warning, the search sees as much as without it."""
    kwargs = dict(optimize_roll=True, roll_step=2 * u.deg, min_power_frac=0.6)
    on = Visibility(LINE1, LINE2, radiator_sun_min=90 * u.deg)
    result = on.get_visibility(TARGET, TIMES, **kwargs)
    assert np.all(result["radiator_sun_angle"][result["visible"]] >= 90)

    off = Visibility(LINE1, LINE2).get_visibility(TARGET, TIMES, **kwargs)
    warn = Visibility(
        LINE1, LINE2, radiator_sun_min=90 * u.deg, roll_reactions={"radiator": "warn"}
    ).get_visibility(TARGET, TIMES, **kwargs)
    assert warn["n_visible"] >= off["n_visible"] * (1 - on.roll_duration_tolerance)


def test_radiator_keepout_at_fixed_roll_and_in_constraints():
    """A fixed roll violating the keep-out is not visible, the constraint
    breakdown agrees step for step, and "warn" leaves visibility alone."""
    on = Visibility(LINE1, LINE2, radiator_sun_min=60 * u.deg)
    off = Visibility(LINE1, LINE2)
    warn = Visibility(
        LINE1, LINE2, radiator_sun_min=60 * u.deg, roll_reactions={"radiator": "warn"}
    )
    for test_roll in (0 * u.deg, 180 * u.deg):
        result_on = on.get_visibility(TARGET, TIMES, roll=test_roll)
        result_off = off.get_visibility(TARGET, TIMES, roll=test_roll)
        radiator_ok = result_on["radiator_sun_angle"] >= 60
        np.testing.assert_array_equal(
            result_on["visible"], result_off["visible"] & radiator_ok
        )
        np.testing.assert_array_equal(
            warn.get_visibility(TARGET, TIMES, roll=test_roll)["visible"],
            result_off["visible"],
        )
        constraints = on.get_all_constraints(TARGET, TIMES, roll=test_roll)
        np.testing.assert_array_equal(constraints["radiator"], radiator_ok)
    np.testing.assert_allclose(
        on.get_visibility(TARGET, TIMES, roll=0 * u.deg)["radiator_sun_angle"],
        off.get_radiator_sun_angle(TARGET, TIMES, roll=0 * u.deg),
    )
    assert "radiator" not in off.get_all_constraints(TARGET, TIMES)
    assert "Radiator" in on.summary(TARGET, TIMES[0])


def test_sun_constrained_attitude_keeps_radiator_clear():
    """+Y = Sun x Z puts +X opposite the Sun's projection, so at least 90 deg."""
    vis = Visibility(LINE1, LINE2, radiator_sun_min=90 * u.deg)
    angle = vis.get_visibility(TARGET, TIMES)["radiator_sun_angle"]
    assert np.all(angle >= 90 - 1e-9)


def test_settings_validation():
    with pytest.raises(ValueError):
        Visibility(LINE1, LINE2, roll_duration_tolerance=1.0)
    with pytest.raises(ValueError):
        Visibility(LINE1, LINE2, roll_reactions={"radiator": "keep"})
    with pytest.raises(TypeError):
        Visibility(LINE1, LINE2, radiator_sun_min=60)
    vis = Visibility(LINE1, LINE2, roll_weights={"radiator": 2.0})
    assert vis.roll_weights["radiator"] == 2.0
    assert vis.roll_weights["power"] == Visibility.ROLL_WEIGHTS["power"]
    assert "radiator_sun" in repr(Visibility(LINE1, LINE2, radiator_sun_min=60 * u.deg))
