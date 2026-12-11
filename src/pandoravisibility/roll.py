"""Roll search: which single roll about the boresight to hold over a set of samples.

Everything that decides a roll lives here; ``visibility.py`` keeps the geometry
(attitude construction, keep-out separations, ephemerides) and calls
:func:`best_roll` from ``Visibility.get_visibility(optimize_roll=True)``.

The functions take the ``Visibility`` instance for its keep-out settings and
geometry helpers. Samples are the timesteps of one call, precomputed by
``Visibility._precompute``; the boresight is held fixed across them.
"""

import numpy as np
from astropy import units as u

from . import trace

__all__ = ["sweep_rolls", "rank_rolls", "pick_roll", "best_roll"]


# =====================================================================================
# Sweep
# =====================================================================================
def sweep_rolls(visibility, target_unit, roll_rads, pre):
    """Star tracker verdicts and solar power for every roll over every sample.

    Parameters
    ----------
    visibility : Visibility
        Supplies the tracker keep-outs and ``st_required``.
    target_unit : np.ndarray
        (3,) boresight direction, held fixed across the samples.
    roll_rads : np.ndarray
        (n_rolls,) roll angles to try, in radians.
    pre : dict
        ``body_units``, ``zenith_unit`` and ``limb_angle_rad`` for the
        samples, as ``Visibility._precompute`` gives them.

    Returns
    -------
    st_ok : np.ndarray
        (n_rolls, n_samples) bool, True where the ``st_required``
        combination of trackers passes.
    solar : np.ndarray
        (n_rolls, n_samples) solar array power fraction.
    tracker_ok : list of np.ndarray
        The two per-tracker verdicts, (n_rolls, n_samples) each, that
        ``st_ok`` was reduced from.
    """
    body_units = pre["body_units"]
    n_samples = pre["zenith_unit"].shape[1]
    z_col = np.tile(target_unit.reshape(3, 1), (1, n_samples))
    x_payload, y_payload = visibility._roll_attitude_batch(target_unit, roll_rads)

    tracker_ok = [
        _sweep_tracker(
            x_payload,
            y_payload,
            z_col,
            np.array(visibility._get_star_tracker_body_xyz(tracker)),
            visibility._st_checks_for(tracker),
            body_units,
            pre["zenith_unit"],
            pre["limb_angle_rad"],
        )
        for tracker in (1, 2)
    ]
    st_ok = visibility._combine_tracker_results(*tracker_ok)

    cos_sy = np.clip(
        np.sum(y_payload[:, :, np.newaxis] * body_units["sun"][np.newaxis], axis=1),
        -1.0,
        1.0,
    )
    solar = np.cos(np.pi / 2 - np.arccos(np.abs(cos_sy)))
    return st_ok, solar, tracker_ok


def _sweep_tracker(
    x_payload, y_payload, z_col, st_body, checks, body_units, zenith_unit, limb_rad
):
    """One tracker's keep-out verdict for every roll at once.

    Parameters
    ----------
    x_payload, y_payload : np.ndarray
        (n_rolls, 3) payload axes from ``Visibility._roll_attitude_batch``.
    z_col : np.ndarray
        (3, n_samples) boresight direction, repeated over the samples.
    st_body : np.ndarray
        (3,) tracker boresight in body coordinates.
    checks : list
        Active checks from ``Visibility._st_checks_for``.
    body_units, zenith_unit, limb_rad
        Precomputed time-dependent quantities for the same samples.

    Returns
    -------
    np.ndarray
        (n_rolls, n_samples) bool, True where the tracker passes.
    """
    # (n_rolls, 3, n_samples)
    st_eci = (
        x_payload[:, :, np.newaxis] * st_body[0]
        + y_payload[:, :, np.newaxis] * st_body[1]
        + z_col[np.newaxis] * st_body[2]
    )
    st_eci = st_eci / np.linalg.norm(st_eci, axis=1, keepdims=True)

    ok = np.ones(st_eci.shape[::2], dtype=bool)  # (n_rolls, n_samples)
    for _, limit, key in checks:
        limit_deg = limit.to(u.deg).value
        if key == "sun_angle":
            dot = np.sum(st_eci * body_units["sun"][np.newaxis], axis=1)
            sep = np.rad2deg(np.arccos(np.clip(dot, -1.0, 1.0)))
        elif key == "moon_angle":
            dot = np.sum(st_eci * body_units["moon"][np.newaxis], axis=1)
            sep = np.rad2deg(np.arccos(np.clip(dot, -1.0, 1.0)))
        elif key == "earthlimb_angle":
            dot = np.sum(st_eci * zenith_unit[np.newaxis], axis=1)
            sep = np.rad2deg(np.arcsin(np.clip(dot, -1.0, 1.0)) + limb_rad)
        else:
            continue
        ok &= sep >= limit_deg
    return ok


# =====================================================================================
# Ranking
# =====================================================================================
def rank_rolls(st_ok, solar, usable, weights=None):
    """Rows of every roll with a usable sample, best first.

    Ranked by usable-sample count, then mean solar power over those
    samples, then row, so the first entry is the roll :func:`pick_roll`
    picks. The trace check steps down this list.

    Parameters
    ----------
    st_ok, solar, usable, weights
        As for :func:`pick_roll`.

    Returns
    -------
    np.ndarray
        Rows of the rolls with a nonzero count, best first; empty when no
        roll has a usable sample of nonzero weight.
    """
    good = usable[np.newaxis, :] & st_ok
    counts = good.sum(axis=1) if weights is None else good @ weights
    candidates = np.flatnonzero(counts > 0)
    avg_power = np.array([solar[r, good[r]].mean() for r in candidates])
    # lexsort orders by its last key first
    order = np.lexsort((candidates, -avg_power, -counts[candidates]))
    return candidates[order]


def pick_roll(st_ok, solar, usable, weights=None):
    """Row of the roll with the most usable samples, power breaking ties.

    Parameters
    ----------
    st_ok, solar : np.ndarray
        (n_rolls, n_samples) arrays from :func:`sweep_rolls`.
    usable : np.ndarray
        (n_samples,) bool marking samples a roll could be used at. Pass the
        boresight verdict to pick the roll that observes the most, or all
        True to ask which roll suits the star trackers alone, ignoring
        whether the boresight was clear.
    weights : np.ndarray, optional
        (n_samples,) weight of each sample in the count, default 1. Integer
        weights keep the count exact, so one group of samples can be ranked
        strictly above another by giving it a weight larger than the other
        group's total.

    Returns
    -------
    int or None
        Row of the winning roll, or None when no roll has a single usable
        sample of nonzero weight.
    """
    order = rank_rolls(st_ok, solar, usable, weights)
    return int(order[0]) if order.size else None


# =====================================================================================
# Search
# =====================================================================================
def best_roll(
    visibility,
    target_unit,
    pre,
    roll_degs,
    target_b=None,
    min_power_frac=None,
    weights=None,
    trace_field=None,
) -> dict:
    """Best single roll held over one set of precomputed samples.

    The search behind ``Visibility.get_visibility(optimize_roll=True)``: the
    roll with the most samples where boresight and trackers pass, the
    highest mean solar power among ties. When no roll observes a single
    sample the fallback is the roll best for the trackers alone, then the
    roll best for power alone, so an attitude is always returned.

    With a ``trace_field``, the rolls observing at least one sample are
    taken in that ranking and the first whose NIRDA trace contamination is
    within ``visibility.trace_contamination_tol`` wins. When none is, the
    top-ranked roll is kept and nothing is visible.

    Parameters
    ----------
    visibility : Visibility
        Supplies the keep-outs, ``st_required`` and the trace settings.
    target_unit : np.ndarray
        (3,) boresight direction the trackers are swept with, held fixed
        across the samples.
    pre : dict
        ``body_units``, ``zenith_unit`` and ``limb_angle_rad`` for the
        samples, as ``Visibility._precompute`` gives them.
    roll_degs : np.ndarray
        (n_rolls,) candidate rolls in degrees. A single entry evaluates that
        roll rather than searching.
    target_b : np.ndarray, optional
        (3, n_samples) per-sample boresight directions for the boresight
        keep-outs; default ``target_unit`` at every sample.
    min_power_frac : float, optional
        Rolls whose mean solar power over the samples is below this are not
        searched. None applies no floor, as does a floor no roll reaches.
    weights : np.ndarray, optional
        (n_samples,) sample weights for the count; see :func:`pick_roll`.
    trace_field : dict, optional
        Neighbor stars from ``star_field.query_field``; None skips the trace
        check.

    Returns
    -------
    dict
        roll_deg : float in [-180, 180].
        n_visible : int, samples visible at that roll.
        visible, boresight_visible : (n_samples,) bool.
        n_st_pass : (n_samples,) int, constrained trackers passing where
            visible, else 0.
        solar_power_frac : (n_samples,) float, NaN where not visible.
        trace_contamination : float, robust trace contamination at that
            roll (NaN without a trace check).
        trace_ok : bool, whether that roll passes the trace check (True
            without one).
        trace_min_contamination, trace_min_roll_deg : float, the lowest
            contamination over every swept roll and its roll in [-180, 180]
            (NaN without a trace check).
    """
    n_samples = pre["zenith_unit"].shape[1]
    if target_b is None:
        target_b = target_unit[:, np.newaxis]

    boresight_ok = visibility._boresight_ok(
        target_b, pre["body_units"], pre["zenith_unit"], pre["limb_angle_rad"]
    )
    st_ok, solar, tracker_ok = sweep_rolls(
        visibility, target_unit, np.deg2rad(roll_degs), pre
    )
    mean_power = solar.mean(axis=1)
    allowed = np.ones(len(roll_degs), dtype=bool)
    if min_power_frac is not None:
        floor_ok = mean_power >= min_power_frac
        if floor_ok.any():
            allowed = floor_ok
    searchable = st_ok & allowed[:, np.newaxis]

    order = rank_rolls(searchable, solar, boresight_ok, weights)
    best = int(order[0]) if order.size else None
    trace_score = None
    if trace_field is not None:
        # Every swept roll is scored in one vectorized call; the ranking
        # then decides which clean roll is held.
        trace_score = trace.robust_contamination(
            roll_degs, trace_field, visibility.nirda_roi_x, visibility.nirda_roi_y
        )
        clean = order[trace_score[order] <= visibility.trace_contamination_tol]
        if clean.size:
            best = int(clean[0])
    if best is None:
        # Nothing observable at any roll. Rank on the trackers alone: they
        # do not care why the boresight was lost, and a diagnostic still
        # has to name the tracker that would have failed.
        best = pick_roll(searchable, solar, np.ones(n_samples, dtype=bool), weights)
    if best is None:
        # No tracker passes anywhere, so there is no tie for solar power to
        # break. Keep the arrays best lit instead, which at least leaves the
        # attitude defined and physically sensible.
        best = int(np.argmax(np.where(allowed, mean_power, -np.inf)))

    visible = boresight_ok & st_ok[best]
    if trace_score is None:
        trace_ok = True
        trace_contamination = trace_min = trace_min_roll = np.nan
    else:
        trace_contamination = float(trace_score[best])
        trace_ok = trace_contamination <= visibility.trace_contamination_tol
        # A roll that fails the trace check observes nothing
        visible &= trace_ok
        least = int(np.argmin(trace_score))
        trace_min = float(trace_score[least])
        trace_min_roll = float((roll_degs[least] + 180) % 360 - 180)
    # Count only the trackers something was asked of, to match the rule
    # _combine_tracker_results applies inside the sweep.
    passing = sum(
        tracker_ok[tracker - 1][best].astype(int)
        for tracker in visibility._trackers_with_checks()
    )
    return {
        "roll_deg": float((roll_degs[best] + 180) % 360 - 180),
        "n_visible": int(visible.sum()),
        "visible": visible,
        "boresight_visible": boresight_ok,
        "n_st_pass": np.where(visible, passing, 0),
        "solar_power_frac": np.where(visible, solar[best], np.nan),
        "trace_contamination": trace_contamination,
        "trace_ok": trace_ok,
        "trace_min_contamination": trace_min,
        "trace_min_roll_deg": trace_min_roll,
    }
