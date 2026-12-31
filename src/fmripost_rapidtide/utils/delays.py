"""Combine rapidtide's delay maps across runs (``--combine-delays``).

Rapidtide estimates each run's delay map in the run's BOLD reference. To combine the
maps, each is resampled to a shared space (``--delay-space``), where the maps are
averaged or decomposed. The combined map is then resampled back to each run's BOLD
reference, where rapidtide is fit again with its delays fixed to the combined map.

The runs are grouped, and their resampling is planned, by :mod:`fmripost.utils.groups`.

.. autofunction:: parse_delay_space
.. autofunction:: plan_delay_groups
.. autofunction:: combine_delay_maps

"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

#: The space the delay maps are combined in when ``--delay-space`` is not given
DEFAULT_DELAY_SPACE = 'anat'

#: What the maps show, in error messages
QUANTITY = 'delay'

#: Entities of a group of runs' outputs, when every run has the same value. Runs are only
#: named with an echo when it is processed on its own (``--echo-idx``).
GROUP_ENTITIES = ('ses', 'echo')

#: Fraction of a voxel's interpolation weight that must come from valid voxels
#: for the voxel to count as valid after resampling
VALID_WEIGHT = 0.5


def parse_delay_space(value: str) -> tuple[str, dict]:
    """Parse ``--delay-space`` into a ``(space, spec)`` pair.

    See :func:`fmripost.utils.groups.parse_shared_space`.

    Examples
    --------
    >>> parse_delay_space('session')
    ('session', {})
    >>> parse_delay_space('MNI152NLin6Asym:res-2')
    ('MNI152NLin6Asym', {'res': '2'})

    """
    from fmripost.utils.groups import parse_shared_space

    return parse_shared_space(value, option='--delay-space', quantity=QUANTITY)


def delay_references() -> list[tuple[str, dict]]:
    """Return the template the delay maps are combined in, as a reference to collect.

    The transforms to and from a template delay space must be collected for each run,
    whether or not the template is an output space. Other delay spaces need nothing
    beyond what is always collected.
    """
    from fmripost.utils.groups import shared_space_kind

    from fmripost_rapidtide import config

    if not config.workflow.combine_delays:
        return []

    space, spec = parse_delay_space(config.workflow.delay_space or DEFAULT_DELAY_SPACE)
    if shared_space_kind(space, spec) != 'template':
        return []

    return [(space, spec)]


def plan_delay_groups(runs: Sequence, space: str, spec: dict | None = None) -> list:
    """Group runs whose delay maps are combined together.

    Runs are combined when they share the delay space. Every run must reach it, including
    those with no other run to combine with.

    Parameters
    ----------
    runs
        The runs' setups (:class:`~fmripost_rapidtide.workflows.base.RunSetup`).
    space, spec
        The delay space (see :func:`parse_delay_space`).

    Returns
    -------
    list of :class:`~fmripost.utils.groups.RunGroup`

    Raises
    ------
    ValueError
        If any run misses what the delay space needs. The message lists every such run.

    """
    from fmripost.utils.groups import plan_run_groups

    return plan_run_groups(runs, space, spec, quantity=QUANTITY)


def _valid_delays(delay_maps: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return the delays where the interpolation weight is large enough, NaN elsewhere.

    The delay maps were multiplied by their valid masks before resampling, so dividing
    by the resampled masks averages only valid voxels.
    """
    valid = weights >= VALID_WEIGHT
    delays = np.full(delay_maps.shape, np.nan)
    delays[valid] = delay_maps[valid] / weights[valid]
    return delays


def combine_delay_maps(
    delay_maps: np.ndarray,
    weights: np.ndarray,
    method: str,
    min_runs: int | None = None,
    strengths: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Combine the delay maps of several runs.

    Parameters
    ----------
    delay_maps : (voxels, runs) array
        Each run's delay map, multiplied by its valid mask before being resampled.
    weights : (voxels, runs) array
        Each run's valid mask, resampled as the delay map.
    method : ``'mean'``, ``'weighted-mean'`` or ``'pca'``
        ``mean`` averages the delays of the runs that are valid in each voxel.
        ``weighted-mean`` averages them too, but weights each run, in each voxel, by the
        squared correlation of the voxel's signal with the sLFO regressor at that delay
        (``strengths``): the share of the signal's variance the regressor explains.
        Voxels without a correlation in any run are averaged without weights.
        ``pca`` fits a rank-one model, ``delay[voxel, run] = map[voxel] * weight[run]``,
        with the first component of an uncentered PCA (a singular value decomposition)
        of the voxels valid in every run. In voxels valid in only some runs, the map is
        the least-squares fit to the runs that are valid there. The combined delay is
        ``map * mean(weight)``, which is in seconds and does not depend on the sign of
        the component.
    min_runs
        Number of runs a voxel must be valid in to be combined. Default: half of the
        runs, rounded up.
    strengths : (voxels, runs) array
        Each run's map of the maximum correlation, multiplied by its valid mask before
        being resampled, as the delay map. Only used, and needed, by ``weighted-mean``.

    Returns
    -------
    combined : (voxels,) array
        Combined delays, in seconds; zero where too few runs are valid.
    mask : (voxels,) array of bool
        Voxels valid in at least ``min_runs`` runs.
    metadata : dict
        What the combination did, for the sidecar.

    """
    delay_maps = np.asarray(delay_maps, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if delay_maps.shape != weights.shape or delay_maps.ndim != 2:
        raise ValueError('delay_maps and weights must be (voxels, runs) arrays of one shape.')

    n_runs = delay_maps.shape[1]
    if n_runs < 2:
        raise ValueError('At least two delay maps are needed to combine them.')

    if min_runs is None:
        min_runs = int(np.ceil(n_runs / 2))

    delays = _valid_delays(delay_maps, weights)
    valid = ~np.isnan(delays)
    mask = valid.sum(axis=1) >= min_runs
    combined = np.zeros(delays.shape[0])
    metadata = {
        'CombinationMethod': method,
        'NumberOfRuns': n_runs,
        'MinimumValidRuns': min_runs,
    }

    if method == 'mean':
        combined[mask] = np.nanmean(delays[mask], axis=1)
        return combined, mask, metadata

    if method == 'weighted-mean':
        if strengths is None:
            raise ValueError("The 'weighted-mean' method needs the runs' correlation strengths.")

        strengths = np.asarray(strengths, dtype=float)
        if strengths.shape != delay_maps.shape:
            raise ValueError('strengths must have the shape of delay_maps.')

        # Zero for the runs that are not valid in a voxel
        voxel_weights = np.nan_to_num(_valid_delays(strengths, weights)) ** 2
        unweighted = voxel_weights.sum(axis=1) == 0
        voxel_weights[unweighted] = valid[unweighted]
        voxel_weights = voxel_weights[mask] / voxel_weights[mask].sum(axis=1, keepdims=True)
        combined[mask] = np.sum(np.nan_to_num(delays[mask]) * voxel_weights, axis=1)
        if mask.any():
            run_weights = voxel_weights.mean(axis=0)
            metadata['RunWeights'] = (run_weights / run_weights.mean()).tolist()

        return combined, mask, metadata

    if method != 'pca':
        raise ValueError(f'Unknown method to combine delay maps: {method}')

    complete = valid.all(axis=1)
    if complete.sum() < n_runs:
        raise ValueError(
            f'Only {complete.sum()} voxels are valid in all {n_runs} runs: '
            'too few to decompose the delay maps.'
        )

    _, singular_values, vh = np.linalg.svd(delays[complete], full_matrices=False)
    if singular_values[0] == 0:
        # Every valid delay is zero: so is the combined map, and the runs have no weights
        metadata['VarianceExplained'] = 0.0
        return combined, mask, metadata

    run_weights = singular_values[0] * vh[0]

    # Least-squares fit of the map in each voxel, to the runs valid there
    filled = np.where(valid, delays, 0.0)
    numerator = filled @ run_weights
    denominator = valid.astype(float) @ (run_weights**2)
    fitted = np.zeros_like(numerator)
    np.divide(numerator, denominator, out=fitted, where=denominator > 0)
    combined[mask] = fitted[mask] * run_weights.mean()

    # The sign of the component is arbitrary: report weights with a positive mean
    sign = 1.0 if run_weights.mean() >= 0 else -1.0
    metadata.update(
        {
            'VarianceExplained': float(singular_values[0] ** 2 / np.sum(singular_values**2)),
            'RunWeights': (sign * run_weights / np.abs(run_weights).mean()).tolist(),
        }
    )
    return combined, mask, metadata


def fill_delay_map(
    combined: np.ndarray,
    weights: np.ndarray,
    run_delays: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fill a run's delay map with the combined delays, where they are defined.

    The delays are limited to rapidtide's default search range, in which it fits them.
    A run's own delays may be slightly past the range they were estimated in, and
    rapidtide hangs when a fixed delay is past the last lag of its correlation function.

    Parameters
    ----------
    combined
        The combined delay map, multiplied by its mask, resampled to the run's BOLD
        reference.
    weights
        The combined map's mask, resampled as the map.
    run_delays
        The run's own delay map.

    Returns
    -------
    delays
        The combined delays where they are defined, and the run's own elsewhere.
    used
        Where the combined delays were used.

    """
    from rapidtide.workflows.rapidtide_parser import DEFAULT_LAGMAX, DEFAULT_LAGMIN

    combined_delays = _valid_delays(combined, weights)
    used = ~np.isnan(combined_delays)
    delays = np.where(used, combined_delays, run_delays)
    # The last lag may be a rounding error short of the end of the range
    margin = 0.01
    return np.clip(delays, DEFAULT_LAGMIN + margin, DEFAULT_LAGMAX - margin), used


def delay_map_agreement(delay_maps: np.ndarray, weights: np.ndarray) -> dict:
    """Compare the delay maps of each pair of runs, in the voxels valid in both.

    Parameters
    ----------
    delay_maps : (voxels, runs) array
        Each run's delay map, multiplied by its valid mask before being resampled.
    weights : (voxels, runs) array
        Each run's valid mask, resampled as the delay map.

    Returns
    -------
    dict
        ``correlation``, the spatial correlation of each pair of maps; ``difference``,
        the median absolute difference of their delays, in seconds; and ``voxels``, the
        number of voxels valid in both. The matrices are (runs, runs), and NaN where
        fewer than two voxels are valid in both runs (or a map is constant, for the
        correlation).

    """
    delays = _valid_delays(delay_maps, weights)
    n_runs = delays.shape[1]
    agreement = {
        'correlation': np.full((n_runs, n_runs), np.nan),
        'difference': np.full((n_runs, n_runs), np.nan),
        'voxels': np.zeros((n_runs, n_runs), dtype=int),
    }
    for i_run in range(n_runs):
        for j_run in range(i_run, n_runs):
            both = ~np.isnan(delays[:, i_run]) & ~np.isnan(delays[:, j_run])
            pair = (i_run, j_run), (j_run, i_run)
            for index in pair:
                agreement['voxels'][index] = both.sum()

            if both.sum() < 2:
                continue

            first, second = delays[both, i_run], delays[both, j_run]
            difference = np.median(np.abs(first - second))
            correlation = np.nan
            if first.std() > 0 and second.std() > 0:
                correlation = np.corrcoef(first, second)[0, 1]

            for index in pair:
                agreement['difference'][index] = difference
                agreement['correlation'][index] = correlation

    return agreement


def delay_map_spread(delay_maps: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the spread of the runs' delays in each voxel, and how many runs are valid.

    Parameters
    ----------
    delay_maps : (voxels, runs) array
        Each run's delay map, multiplied by its valid mask before being resampled.
    weights : (voxels, runs) array
        Each run's valid mask, resampled as the delay map.

    Returns
    -------
    spread : (voxels,) array
        The standard deviation of the delays of the valid runs, in seconds; NaN where
        fewer than two runs are valid.
    coverage : (voxels,) array
        The number of runs valid in each voxel.

    """
    delays = _valid_delays(delay_maps, weights)
    coverage = (~np.isnan(delays)).sum(axis=1)
    spread = np.full(coverage.shape, np.nan)
    several = coverage >= 2
    spread[several] = np.nanstd(delays[several], axis=1, ddof=1)
    return spread, coverage
