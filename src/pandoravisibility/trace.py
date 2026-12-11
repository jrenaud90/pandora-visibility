"""NIRDA trace keep-out and contamination as a function of spacecraft roll.

NIRDA is a slitless prism, so every star in the field makes a trace of the
same length and orientation on the detector. The spacecraft holds the target
on its reference pixel (the pivot), so a roll rotates the sky about the pivot:
each neighbor moves on a circle of radius (separation / pixel scale) and
carries its parallel trace with it. A roll is unsafe when enough neighbor
light lands in the target's extraction aperture.

The contamination in extraction row (spectral channel) ``r`` is

    c(r) = sum_k F_k / F_t * [trace k covers row r] * E(v_k) / E(0)

with F_k / F_t the neighbor's J-band flux relative to the target, v_k its
offset across the dispersion and E the fraction of a trace's cross-dispersion
light inside the aperture. The score of a roll is the worst row, max_r c(r),
taken over every roll within ``ROLL_UNCERTAINTY`` of it (``robust_contamination``),
so a roll only scores well if a small roll error cannot spoil it.

The roll search does not threshold the contamination. It uses ``keepout``,
the data reduction team's rule on where a neighbor may sit relative to the
target on the detector (see the keep-out constants below), and keeps the
contamination model for diagnostics and plots.

The contamination model and its constants come from the "NIRDA trace contamination
vs. spacecraft roll" notebook (nirda_trace_roll_safety_v2, 2026-10), whose
on-orbit check against a V1298 Tau frame fixed the roll mapping and the
line-spread function. Angles are plain degrees and detector positions are
pixels relative to the pivot throughout; the field comes from
``star_field.query_field``.
"""

from math import erf

import numpy as np
from astropy import units as u

__all__ = [
    "trace_position_angle",
    "detector_offsets",
    "lsf_cdf",
    "pivot_in_roi",
    "roi_window",
    "contamination_vs_roll",
    "robust_contamination",
    "keepout",
    "render_roi",
    "plot_trace",
]

# =====================================================================================
# Detector and roll convention
# =====================================================================================
NIRDA_PIXEL_SCALE = 1.19  # arcsec per pixel
# Trace position angle (east of north) of the detector +row axis, along the
# dispersion: ROLL_TO_TRACE_PA_SIGN * roll + ROLL_TO_TRACE_PA_OFFSET, with the
# roll in the Visibility convention (+X from projected celestial north,
# right-handed about the boresight). Measured on orbit (V1298 Tau, 2026-10-15,
# roll -80 deg): the 6.339 deg detector twist is as in pandoraref 2.1.0, but the
# roll's rotation sense is reversed.
ROLL_TO_TRACE_PA_SIGN = -1
ROLL_TO_TRACE_PA_OFFSET = -6.339  # deg
# Parity of the detector column axis (measured on orbit; as in pandoraref).
COLUMN_SIGN = +1
# Target pivot (row, column) inside the flight NIRDA ROI (FLIGHT_ROI columns x
# rows), measured in the 2026-10-15 V1298 Tau frame (pandoraref CRPIX predicts
# (125, 43)). Any other ROI size centers the target's trace instead; see
# pivot_in_roi.
FLIGHT_ROI = (80, 256)
PIVOT_IN_ROI = (124, 39)
# The target's trace may sit no further than this from the ROI's right edge
# (highest column), in pixels.
PIVOT_MAX_FROM_RIGHT = 225

# =====================================================================================
# Trace and extraction geometry (pixels from the pivot)
# =====================================================================================
# Trace extent along rows; +row is blue on orbit (pandoraref PRF extent, flipped).
TRACE_ROW_MIN, TRACE_ROW_MAX = -101.592, 106.408
# PSF light beyond each trace end, about 3 sigma of the core.
TRACE_END_PAD = 5.0
# Science rows (pandoraref spectrum_normalization edges) and the half-width of
# the extraction aperture across the dispersion.
EXTRACTION_ROW_MIN, EXTRACTION_ROW_MAX = -97.874, 97.874
APERTURE_HALF_WIDTH = 5.0

# =====================================================================================
# Cross-dispersion line-spread function (LSF)
# =====================================================================================
# Two equal Gaussian lobes (measured on orbit) plus an optional Lorentzian wing.
LSF_CORE_SIGMA = 1.0
LSF_LOBE_SEPARATION = 3.5
LSF_WING_FRACTION = 0.0
LSF_WING_HWHM = 1.0

# =====================================================================================
# Roll uncertainty
# =====================================================================================
# Every roll within +-ROLL_UNCERTAINTY (deg) of a candidate must also be clean,
# sampled every ROLL_UNCERTAINTY_STEP (deg).
ROLL_UNCERTAINTY = 1.0
ROLL_UNCERTAINTY_STEP = 0.1

# =====================================================================================
# Keep-out (data reduction team, measured on HD 209458, 2026-08-19)
# =====================================================================================
# Center-to-center offsets between the target and a neighbor on the detector
# after the roll, in pixels. Only neighbors at most KEEPOUT_MAX_DELTA_J mag
# fainter than the target in J, and within KEEPOUT_ROWS along the dispersion,
# count. A counted neighbor fails the roll when it is closer across the
# dispersion than:
#   KEEPOUT_COLUMNS_FAINT for neighbors KEEPOUT_NEAR_DELTA_J mag fainter or more;
#   KEEPOUT_COLUMNS_NEAR for neighbors up to KEEPOUT_NEAR_DELTA_J mag fainter;
#   the ROI's column edge for neighbors brighter than the target, which must
#   stay out of the read-out window entirely.
KEEPOUT_MAX_DELTA_J = 7.5  # mag; 0.1% of the neighbor's light on the trace
KEEPOUT_ROWS = 220.0
KEEPOUT_NEAR_DELTA_J = 2.0  # mag
KEEPOUT_COLUMNS_FAINT = 15.0
KEEPOUT_COLUMNS_NEAR = 20.0
# A neighbor's score rises from 0 at its limit to 1 this many pixels beyond
# it: KEEPOUT_RAMP for fainter neighbors, KEEPOUT_BRIGHT_RAMP (the wings of a
# brighter neighbor's trace) beyond the ROI edge.
KEEPOUT_RAMP = 10.0
KEEPOUT_BRIGHT_RAMP = 5.0
# Rolls per pass in keepout (~2 MB per work array with 100 neighbors)
_KEEPOUT_CHUNK = 64

# Standard normal CDF tabulated once: numpy has no erf, and interpolating this
# 0.005-sigma grid is accurate to ~1e-6, far below any contamination tolerance.
_NORMAL_GRID = np.linspace(-12.0, 12.0, 4801)
_NORMAL_CDF = 0.5 * (1.0 + np.array([erf(x / np.sqrt(2.0)) for x in _NORMAL_GRID]))
# Sources rendered per pass in render_roi (~10 MB of work arrays at 80 x 256)
_RENDER_CHUNK = 64


def trace_position_angle(roll_deg):
    """Trace position angle (deg east of north, in [0, 360)) for roll(s) in deg."""
    return (
        ROLL_TO_TRACE_PA_SIGN * np.asarray(roll_deg, dtype=float)
        + ROLL_TO_TRACE_PA_OFFSET
    ) % 360.0


def detector_offsets(xi, eta, trace_pa_deg):
    """Pixel offsets of stars from the pivot for a trace position angle.

    Parameters
    ----------
    xi, eta : array_like
        Sky offsets from the target in arcsec, east and north.
    trace_pa_deg : array_like
        Trace position angle(s) in degrees; broadcasts against ``xi``.

    Returns
    -------
    row, col : np.ndarray
        Offsets along (row) and across (col) the dispersion, in pixels.
    """
    pa = np.deg2rad(trace_pa_deg)
    row = (xi * np.sin(pa) + eta * np.cos(pa)) / NIRDA_PIXEL_SCALE
    col = COLUMN_SIGN * (xi * np.cos(pa) - eta * np.sin(pa)) / NIRDA_PIXEL_SCALE
    return row, col


def _normal_cdf(x):
    return np.interp(x, _NORMAL_GRID, _NORMAL_CDF)


def lsf_cdf(col_offset):
    """Fraction of a trace's cross-dispersion light below a column offset.

    Parameters
    ----------
    col_offset : array_like
        Column offset from the trace center, in pixels.

    Returns
    -------
    np.ndarray
        Cumulative LSF in [0, 1].
    """
    col_offset = np.asarray(col_offset, dtype=float)
    half_separation = LSF_LOBE_SEPARATION / 2.0
    core = 0.5 * (
        _normal_cdf((col_offset + half_separation) / LSF_CORE_SIGMA)
        + _normal_cdf((col_offset - half_separation) / LSF_CORE_SIGMA)
    )
    wing = 0.5 + np.arctan(col_offset / LSF_WING_HWHM) / np.pi
    return (1.0 - LSF_WING_FRACTION) * core + LSF_WING_FRACTION * wing


def _lsf_density(col_offset):
    """Cross-dispersion LSF per pixel, used only to render images."""
    col_offset = np.asarray(col_offset, dtype=float)
    half_separation = LSF_LOBE_SEPARATION / 2.0
    core = sum(
        np.exp(-0.5 * ((col_offset + lobe) / LSF_CORE_SIGMA) ** 2)
        for lobe in (-half_separation, half_separation)
    ) / (2.0 * np.sqrt(2.0 * np.pi) * LSF_CORE_SIGMA)
    wing = LSF_WING_HWHM / (np.pi * (LSF_WING_HWHM**2 + col_offset**2))
    return (1.0 - LSF_WING_FRACTION) * core + LSF_WING_FRACTION * wing


def pivot_in_roi(roi_x: int, roi_y: int):
    """Target pivot (row, column) inside a NIRDA ROI.

    The flight ROI (``FLIGHT_ROI``) keeps the pivot measured on orbit,
    ``PIVOT_IN_ROI``. Any other size centers the target's trace (its full
    extent, ``TRACE_ROW_MIN`` to ``TRACE_ROW_MAX``) in the rows and the
    trace in the columns, except that the trace stays within
    ``PIVOT_MAX_FROM_RIGHT`` pixels of the right edge.

    Parameters
    ----------
    roi_x, roi_y : int
        NIRDA ROI size in columns (cross-dispersion) and rows (dispersion).

    Returns
    -------
    row, col : int
        Pivot pixel, counted from the ROI's first row and column.

    Raises
    ------
    ValueError
        If either size is not positive.
    """
    if roi_x < 1 or roi_y < 1:
        raise ValueError(f"NIRDA ROI size must be positive, got {roi_x} x {roi_y}")
    if (roi_x, roi_y) == FLIGHT_ROI:
        return PIVOT_IN_ROI
    trace_middle = 0.5 * (TRACE_ROW_MIN + TRACE_ROW_MAX)
    row = int(np.floor(0.5 * (roi_y - 1) - trace_middle + 0.5))
    col = int(np.floor(0.5 * (roi_x - 1) + 0.5))
    col = max(col, roi_x - 1 - PIVOT_MAX_FROM_RIGHT)
    return row, col


def roi_window(roi_x: int, roi_y: int):
    """Extraction rows and aperture column limits, clipped to the read-out ROI.

    Parameters
    ----------
    roi_x, roi_y : int
        NIRDA ROI size in columns (cross-dispersion) and rows (dispersion).
        The pivot sits at ``pivot_in_roi`` inside it.

    Returns
    -------
    rows : np.ndarray
        Integer extraction rows relative to the pivot.
    col_low, col_high : float
        Aperture edges across the dispersion relative to the pivot.

    Raises
    ------
    ValueError
        If either size is not positive.
    """
    pivot_row, pivot_col = pivot_in_roi(roi_x, roi_y)
    row_low = max(EXTRACTION_ROW_MIN, -pivot_row)
    row_high = min(EXTRACTION_ROW_MAX, roi_y - 1 - pivot_row)
    rows = np.arange(np.ceil(row_low), np.floor(row_high) + 1.0)
    # Pixel edges, half a pixel beyond the outermost pixel centers
    col_low = max(-APERTURE_HALF_WIDTH, -pivot_col - 0.5)
    col_high = min(APERTURE_HALF_WIDTH, roi_x - pivot_col - 0.5)
    return rows, col_low, col_high


def contamination_vs_roll(roll_degs, field: dict, roi_x: int, roi_y: int):
    """Worst-channel contamination of the target aperture at each roll.

    No roll uncertainty is applied; see ``robust_contamination``.

    Parameters
    ----------
    roll_degs : array_like
        Rolls in degrees.
    field : dict
        Neighbors from ``star_field.query_field`` (``xi``, ``eta``,
        ``flux_ratio``). An extended neighbor, such as a planet, is a set of
        entries sampling its light. An optional ``target_shape`` dict
        (``xi``, ``eta``, ``weight`` summing to 1) samples an extended
        target the same way; the default is a point at the pivot.
    roi_x, roi_y : int
        NIRDA ROI size; see ``roi_window``.

    Returns
    -------
    np.ndarray
        (n_roll,) contaminating / target flux in the worst extraction row.
    """
    rolls = np.atleast_1d(np.asarray(roll_degs, dtype=float))
    rows, col_low, col_high = roi_window(roi_x, roi_y)
    xi = np.asarray(field["xi"], dtype=float)
    eta = np.asarray(field["eta"], dtype=float)
    flux_ratio = np.asarray(field["flux_ratio"], dtype=float)
    if xi.size == 0 or rows.size == 0:
        return np.zeros(rolls.size)

    trace_pa = trace_position_angle(rolls)[:, np.newaxis]
    star_row, star_col = detector_offsets(
        xi[np.newaxis, :], eta[np.newaxis, :], trace_pa
    )
    shape = field.get("target_shape")
    if shape is None:
        target_capture = lsf_cdf(col_high) - lsf_cdf(col_low)
    else:
        # An extended target rotates with the roll, so the share of its own
        # light inside the aperture depends on the roll too
        _, shape_col = detector_offsets(
            np.asarray(shape["xi"], dtype=float)[np.newaxis, :],
            np.asarray(shape["eta"], dtype=float)[np.newaxis, :],
            trace_pa,
        )
        target_capture = (
            (lsf_cdf(col_high - shape_col) - lsf_cdf(col_low - shape_col))
            * np.asarray(shape["weight"], dtype=float)
        ).sum(axis=1, keepdims=True)
    weight = (
        flux_ratio[np.newaxis, :]
        * (lsf_cdf(col_high - star_col) - lsf_cdf(col_low - star_col))
        / target_capture
    )

    # Each (padded) trace covers a contiguous run of extraction rows, so the
    # per-row sum is a cumulative sum of +weight at the first row it covers and
    # -weight past the last, instead of a (roll, row, star) array.
    n_rows = rows.size
    first = np.clip(
        np.ceil(star_row + TRACE_ROW_MIN - TRACE_END_PAD - rows[0]), 0, n_rows
    )
    last = np.clip(
        np.floor(star_row + TRACE_ROW_MAX + TRACE_END_PAD - rows[0]), -1, n_rows - 1
    )
    first, last = first.astype(int), last.astype(int)
    covers = last >= first
    roll_index = np.broadcast_to(np.arange(rolls.size)[:, np.newaxis], star_row.shape)
    edges = np.zeros((rolls.size, n_rows + 1))
    np.add.at(edges, (roll_index[covers], first[covers]), weight[covers])
    np.add.at(edges, (roll_index[covers], last[covers] + 1), -weight[covers])
    return np.cumsum(edges[:, :n_rows], axis=1).max(axis=1)


def robust_contamination(roll_degs, field: dict, roi_x: int, roi_y: int):
    """Worst-channel contamination within the roll uncertainty of each roll.

    Thresholding this is the same as requiring every roll within
    +-``ROLL_UNCERTAINTY`` of the candidate to be clean.

    Parameters
    ----------
    roll_degs : array_like
        Candidate rolls in degrees.
    field : dict
        Neighbors from ``star_field.query_field``.
    roi_x, roi_y : int
        NIRDA ROI size; see ``roi_window``.

    Returns
    -------
    np.ndarray
        (n_roll,) worst contamination over the uncertainty window.
    """
    offsets = _uncertainty_offsets()
    rolls = np.atleast_1d(np.asarray(roll_degs, dtype=float))[:, np.newaxis] + offsets
    return (
        contamination_vs_roll(rolls.ravel(), field, roi_x, roi_y)
        .reshape(rolls.shape)
        .max(axis=1)
    )


def _uncertainty_offsets():
    """Roll offsets sampling +-ROLL_UNCERTAINTY, in degrees."""
    return np.arange(
        -ROLL_UNCERTAINTY,
        ROLL_UNCERTAINTY + ROLL_UNCERTAINTY_STEP / 2,
        ROLL_UNCERTAINTY_STEP,
    )


def keepout(roll_degs, field: dict, roi_x: int, roi_y: int):
    """Trace keep-out score and margin of each roll, worst over its uncertainty.

    Each counted neighbor (see the keep-out constants) has a margin, its
    distance across the dispersion beyond its limit in pixels, negative inside
    the keep-out, and a score rising from 0 at the limit to 1 one ramp beyond
    it. A roll's score is the product of its neighbors' scores, so every
    nearby trace lowers it. Both are taken at the worst roll within
    +-``ROLL_UNCERTAINTY`` of the candidate.

    Parameters
    ----------
    roll_degs : array_like
        Candidate rolls in degrees.
    field : dict
        Neighbors from ``star_field.query_field`` (``xi``, ``eta``,
        ``flux_ratio``). Each entry is judged as a star.
    roi_x, roi_y : int
        NIRDA ROI size; the pivot sits at ``pivot_in_roi`` inside it.

    Returns
    -------
    score : np.ndarray
        (n_roll,) in [0, 1]; 1 with no counted neighbor near.
    margin : np.ndarray
        (n_roll,) smallest margin of any counted neighbor in pixels; the
        roll passes where it is at least 0. Inf when no counted neighbor
        comes near enough to lower the score at any roll.
    """
    rolls = np.atleast_1d(np.asarray(roll_degs, dtype=float))
    flux_ratio = np.asarray(field["flux_ratio"], dtype=float)
    with np.errstate(divide="ignore"):
        delta_j = -2.5 * np.log10(flux_ratio)
    _, pivot_col = pivot_in_roi(roi_x, roi_y)
    # Pixel edges of the ROI's columns, relative to the pivot
    roi_left, roi_right = -pivot_col - 0.5, roi_x - pivot_col - 0.5
    brighter = delta_j < 0
    # Beyond this separation a neighbor is either too far along the
    # dispersion to count or past its ramp, at any roll
    reach = np.where(
        brighter,
        max(-roi_left, roi_right) + KEEPOUT_BRIGHT_RAMP,
        np.where(
            delta_j < KEEPOUT_NEAR_DELTA_J,
            KEEPOUT_COLUMNS_NEAR,
            KEEPOUT_COLUMNS_FAINT,
        )
        + KEEPOUT_RAMP,
    )
    xi = np.asarray(field["xi"], dtype=float)
    eta = np.asarray(field["eta"], dtype=float)
    separation = np.hypot(xi, eta) / NIRDA_PIXEL_SCALE
    near = (delta_j <= KEEPOUT_MAX_DELTA_J) & (
        separation < np.hypot(KEEPOUT_ROWS, reach)
    )
    score = np.ones(rolls.size)
    margin = np.full(rolls.size, np.inf)
    if not near.any():
        return score, margin

    xi, eta, delta_j, brighter = xi[near], eta[near], delta_j[near], brighter[near]
    limit = np.where(
        delta_j < KEEPOUT_NEAR_DELTA_J, KEEPOUT_COLUMNS_NEAR, KEEPOUT_COLUMNS_FAINT
    )
    ramp = np.where(brighter, KEEPOUT_BRIGHT_RAMP, KEEPOUT_RAMP)
    offsets = _uncertainty_offsets()
    for start in range(0, rolls.size, _KEEPOUT_CHUNK):
        part = slice(start, start + _KEEPOUT_CHUNK)
        # (n_part, n_offsets, n_neighbors)
        trace_pa = trace_position_angle(rolls[part, np.newaxis] + offsets)
        row, col = detector_offsets(xi, eta, trace_pa[..., np.newaxis])
        star_margin = np.where(
            brighter,
            np.maximum(roi_left - col, col - roi_right),
            np.abs(col) - limit,
        )
        star_margin = np.where(np.abs(row) < KEEPOUT_ROWS, star_margin, np.inf)
        star_score = np.clip(star_margin / ramp, 0.0, 1.0)
        score[part] = star_score.prod(axis=2).min(axis=1)
        margin[part] = star_margin.min(axis=(1, 2))
    return score, margin


def render_roi(field: dict, roll_deg: float, roi_x: int, roi_y: int):
    """Approximate NIRDA ROI image at one roll, for illustration only.

    Top-hat traces along rows (with Gaussian edges) times the LSF across them,
    scaled by flux ratio, the target's trace normalized to unit flux per row.

    Parameters
    ----------
    field : dict
        Neighbors from ``star_field.query_field``. The target is added at the
        pivot, as a point or, with a ``target_shape``, as its samples (see
        ``contamination_vs_roll``).
    roll_deg : float
        Roll in degrees.
    roi_x, roi_y : int
        NIRDA ROI size; see ``roi_window``.

    Returns
    -------
    np.ndarray
        (roi_y, roi_x) image, row index first.
    """
    shape = field.get("target_shape") or {"xi": [0.0], "eta": [0.0], "weight": [1.0]}
    star_row, star_col = detector_offsets(
        np.concatenate(
            [np.asarray(shape["xi"], float), np.asarray(field["xi"], float)]
        ),
        np.concatenate(
            [np.asarray(shape["eta"], float), np.asarray(field["eta"], float)]
        ),
        trace_position_angle(roll_deg),
    )
    flux_ratio = np.concatenate(
        [np.asarray(shape["weight"], float), np.asarray(field["flux_ratio"], float)]
    )
    # Only sources whose trace (with a few pixels of LSF) touches the ROI
    pivot_row, pivot_col = pivot_in_roi(roi_x, roi_y)
    touches = (
        (star_col > -pivot_col - 10)
        & (star_col < roi_x - pivot_col + 10)
        & (star_row + TRACE_ROW_MAX > -pivot_row - 5)
        & (star_row + TRACE_ROW_MIN < roi_y - pivot_row + 5)
    )
    star_row, star_col, flux_ratio = (
        star_row[touches],
        star_col[touches],
        flux_ratio[touches],
    )

    pixel_row = np.arange(roi_y)[:, np.newaxis, np.newaxis] - pivot_row
    pixel_col = np.arange(roi_x)[np.newaxis, :, np.newaxis] - pivot_col
    image = np.zeros((roi_y, roi_x))
    # In chunks of sources: a planet sampled by thousands of points would
    # otherwise need a (rows, columns, sources) array of gigabytes
    for start in range(0, flux_ratio.size, _RENDER_CHUNK):
        part = slice(start, start + _RENDER_CHUNK)
        along = _normal_cdf(
            (pixel_row - (star_row[part] + TRACE_ROW_MIN)) / LSF_CORE_SIGMA
        ) - _normal_cdf((pixel_row - (star_row[part] + TRACE_ROW_MAX)) / LSF_CORE_SIGMA)
        across = _lsf_density(pixel_col - star_col[part])
        image += (flux_ratio[part] * along * across).sum(axis=2)
    return image


def plot_trace(
    field: dict,
    roll,
    roi_x: int,
    roi_y: int,
    ax=None,
    title=None,
    label_neighbors: bool = True,
):
    """Plot the simulated NIRDA ROI at one roll, with the extraction aperture.

    The image is from ``render_roi`` on a log stretch; the dashed box is the
    extraction aperture and the title gives the roll, its robust
    worst-channel contamination (``robust_contamination``) and its keep-out
    score (``keepout``). Each neighbor
    trace inside the ROI is labeled, written along the trace at the middle of
    its visible part: with the field's ``label`` entry when it has a
    ``label`` array (empty strings are left unlabeled, e.g. the samples of an
    extended body), otherwise with its estimated J magnitude.

    Parameters
    ----------
    field : dict
        Neighbors from ``star_field.query_field``, optionally with a
        ``target_shape`` (see ``contamination_vs_roll``) and ``label``.
    roll : astropy.units.Quantity
        Spacecraft roll (angle).
    roi_x, roi_y : int
        NIRDA ROI size; see ``roi_window``.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is made when omitted.
    title : str, optional
        Text placed before the roll, contamination and score in the title.
    label_neighbors : bool, optional
        Label the neighbor traces in the ROI (default True).

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    try:
        import matplotlib.patheffects as patheffects
        import matplotlib.pyplot as plt
        from matplotlib.colors import LogNorm
        from matplotlib.patches import Rectangle
    except ImportError:
        raise ImportError(
            "matplotlib is required for plotting. Install with: pip install matplotlib"
        )
    if not isinstance(roll, u.Quantity):
        raise TypeError(
            f"roll must be an astropy angle Quantity, got {type(roll).__name__}"
        )
    roll_deg = float(roll.to_value(u.deg))

    image = render_roi(field, roll_deg, roi_x, roi_y)
    contamination = float(robust_contamination([roll_deg], field, roi_x, roi_y)[0])
    score = float(keepout([roll_deg], field, roi_x, roi_y)[0][0])
    if ax is None:
        _, ax = plt.subplots(figsize=(3.0, 7.0))
    ax.imshow(
        np.clip(image, 1e-6 * image.max(), None),
        origin="lower",
        cmap="magma",
        norm=LogNorm(vmin=1e-6 * image.max(), vmax=image.max()),
        aspect="equal",
    )
    rows, col_low, col_high = roi_window(roi_x, roi_y)
    pivot_row, pivot_col = pivot_in_roi(roi_x, roi_y)
    ax.add_patch(
        Rectangle(
            (pivot_col + col_low, pivot_row + rows[0] - 0.5),
            col_high - col_low,
            rows[-1] - rows[0] + 1.0,
            fill=False,
            edgecolor="cyan",
            linestyle="--",
        )
    )
    if label_neighbors and len(field["xi"]):
        star_row, star_col = detector_offsets(
            np.asarray(field["xi"]),
            np.asarray(field["eta"]),
            trace_position_angle(roll_deg),
        )
        # Image pixel coordinates of each trace: its column, and the rows it
        # spans clipped to the ROI
        column = pivot_col + star_col
        row_low = np.clip(pivot_row + star_row + TRACE_ROW_MIN, 0, roi_y - 1)
        row_high = np.clip(pivot_row + star_row + TRACE_ROW_MAX, 0, roi_y - 1)
        in_roi = (column >= -0.5) & (column <= roi_x - 0.5) & (row_high > row_low)
        labels = field.get("label")
        if labels is None:
            labels = [f"J={jmag:.1f}" for jmag in field["jmag"]]
        outline = [patheffects.withStroke(linewidth=1.5, foreground="black")]
        for index in np.flatnonzero(in_roi):
            if not labels[index]:
                continue
            ax.text(
                column[index],
                0.5 * (row_low[index] + row_high[index]),
                labels[index],
                color="white",
                fontsize=6,
                rotation=90,
                ha="center",
                va="center",
                path_effects=outline,
            )
    prefix = f"{title}\n" if title else ""
    ax.set_title(
        f"{prefix}roll {roll_deg:.1f}°, c = {contamination:.1e}, keep-out {score:.2f}",
        fontsize=9,
    )
    ax.set_xlabel("column")
    ax.set_ylabel("row (dispersion, blue up)")
    return ax
