"""Combine rapidtide's delay maps across runs (``--combine-delays``).

Rapidtide estimates each run's delay map in the run's BOLD reference. To combine the
maps, each is resampled to a shared space (``--delay-space``), where the maps are
averaged or decomposed. The combined map is then resampled back to each run's BOLD
reference, where rapidtide is fit again with its delays fixed to the combined map.

.. autofunction:: parse_delay_space
.. autofunction:: plan_delay_groups
.. autofunction:: combine_delay_maps

"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from pathlib import Path

import numpy as np

#: The space the delay maps are combined in when ``--delay-space`` is not given
DEFAULT_DELAY_SPACE = 'anat'

#: BOLD references shared by several runs, which fMRIPrep writes with
#: ``--bold-coreg-level session`` or ``subject``
SHARED_BOLD_REFERENCES = ('session', 'subject')

#: Fraction of a voxel's interpolation weight that must come from valid voxels
#: for the voxel to count as valid after resampling
VALID_WEIGHT = 0.5


def parse_delay_space(value: str) -> tuple[str, dict]:
    """Parse ``--delay-space`` into a ``(space, spec)`` pair.

    The value is written as for ``--output-spaces``, but names exactly one volumetric
    space. Besides templates (with an optional resolution and cohort) and the
    anatomical reference (``T1w``/``anat``), the BOLD references fMRIPrep shares
    across runs (``session`` and ``subject``) are accepted. The BOLD reference of
    a single run (``func``, ``run``, ``boldref``, ...) is not, since each run has its own.

    Examples
    --------
    >>> parse_delay_space('session')
    ('session', {})
    >>> parse_delay_space('subject')
    ('subject', {})
    >>> parse_delay_space('T1w')
    ('T1w', {})
    >>> parse_delay_space('MNI152NLin6Asym:res-2')
    ('MNI152NLin6Asym', {'res': '2'})

    """
    from fmripost.utils.planning import FUNC_SPACES
    from niworkflows.utils.spaces import Reference

    value = value.strip()
    name, _, specs = value.partition(':')
    if name in SHARED_BOLD_REFERENCES:
        if specs:
            raise ValueError(
                f'--delay-space {value}: the {name} BOLD reference takes no specifiers; '
                'the delay maps are combined at the resolution of the BOLD series.'
            )

        return name, {}

    if name in FUNC_SPACES:
        raise ValueError(
            f'--delay-space {value}: each run has its own BOLD reference, so delay maps '
            'cannot be combined in it. Use session, subject, T1w, or a template.'
        )

    try:
        references = Reference.from_string(value)
    except (ValueError, TypeError) as err:
        raise ValueError(f'--delay-space {value}: {err}') from err

    if len(references) != 1:
        raise ValueError(
            f'--delay-space {value}: name one space and resolution, not {len(references)}.'
        )

    reference = references[0]
    if reference.dim != 3:
        raise ValueError(f'--delay-space {value}: only volumetric spaces are supported.')

    return reference.space, dict(reference.spec)


def delay_space_kind(space: str, spec: dict | None = None) -> str:
    """Classify a delay space as ``session``, ``subject``, ``anat`` or ``template``.

    Examples
    --------
    >>> delay_space_kind('session')
    'session'
    >>> delay_space_kind('T1w')
    'anat'
    >>> delay_space_kind('MNI152NLin6Asym', {'res': '2'})
    'template'

    """
    from fmripost.utils.planning import space_kind

    if space in SHARED_BOLD_REFERENCES:
        return space

    return space_kind(space, spec)


def delay_references() -> list[tuple[str, dict]]:
    """Return the template the delay maps are combined in, as a reference to collect.

    The transforms to and from a template delay space must be collected for each run,
    whether or not the template is an output space. Other delay spaces need nothing
    beyond what is always collected.
    """
    from fmripost_rapidtide import config

    if not config.workflow.combine_delays:
        return []

    space, spec = parse_delay_space(config.workflow.delay_space or DEFAULT_DELAY_SPACE)
    if delay_space_kind(space, spec) != 'template':
        return []

    return [(space, spec)]


def delay_space_entities(space: str, spec: dict | None = None) -> dict:
    """Return the BIDS entities of outputs in a delay space.

    Examples
    --------
    >>> delay_space_entities('session')
    {'space': 'session'}
    >>> delay_space_entities('anat')
    {'space': 'T1w'}
    >>> delay_space_entities('MNI152NLin6Asym', {'res': '2'})
    {'space': 'MNI152NLin6Asym', 'res': '2'}

    """
    from fmripost.utils.planning import output_entities

    if space in SHARED_BOLD_REFERENCES:
        return {'space': space}

    return output_entities(space, spec)


@dataclasses.dataclass(frozen=True)
class DelayTransforms:
    """How one run's maps are resampled to the delay space and back."""

    #: Transforms from the run's BOLD reference to the delay space, in order
    to_space: tuple[str, ...]
    #: Transforms from the delay space to the run's BOLD reference, in order
    from_space: tuple[str, ...]
    #: Whether to invert each transform of ``from_space``
    from_space_inverse: tuple[bool, ...]
    #: Whether to invert each transform of ``to_space`` (none, when empty)
    to_space_inverse: tuple[bool, ...] = ()


@dataclasses.dataclass(frozen=True)
class DelayGroup:
    """Runs whose delay maps are combined together, and the grid they are combined on."""

    #: What the runs share (a BOLD or anatomical reference file, or the subject)
    key: str
    #: The runs, in the order they were given
    runs: tuple
    #: Each run's transforms (see :class:`DelayTransforms`), in the order of ``runs``
    transforms: tuple[DelayTransforms, ...]
    #: The grid of the delay space (see :class:`~.resampling.TargetGrid`)
    grid: object
    #: The run whose BOLD reference sets the resolution of a ``keep_native`` grid
    moving_image: str


def _chain_level(coreg_chain) -> str | None:
    """Return the level fMRIPrep coregistered a run at, from its transform chain.

    Examples
    --------
    >>> _chain_level(('sub-01_from-run_to-session_mode-image_desc-coreg_xfm.txt',
    ...               'sub-01_from-session_to-T1w_mode-image_xfm.txt'))
    'session'
    >>> _chain_level(('sub-01_from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt',))
    'run'
    >>> _chain_level(None) is None
    True

    """
    if not coreg_chain:
        return None

    first = Path(coreg_chain[0]).name
    for level in SHARED_BOLD_REFERENCES:
        if f'_to-{level}_' in first:
            return level

    return 'run'


def delay_transforms(run_inputs, space: str, spec: dict | None = None) -> DelayTransforms:
    """Return the transforms between a run's BOLD reference and a delay space.

    The anatomical reference and templates are reached from where the run's
    coregistration ends through a chain of fMRIPrep's anatomical transforms, and
    TemplateFlow's template-to-template transforms when fMRIPrep's alone don't reach
    the template (see :func:`fmripost.utils.planning.find_anat_chain`). The chain back
    is searched on its own, so fMRIPrep's transforms from a template are used where it
    wrote them, rather than inverting nonlinear transforms.

    Raises
    ------
    ValueError
        If fMRIPrep did not write what the delay space needs for this run, e.g. a
        session BOLD reference when it coregistered the run on its own, or no chain of
        transforms reaches the delay space.

    """
    from fmripost.utils.collect import template_key
    from fmripost.utils.planning import find_anat_chain

    name = Path(run_inputs.bold_file).name
    chain = tuple(run_inputs.coreg_chain or ())
    if not chain:
        raise ValueError(f'Cannot combine the delay map of {name}: no coregistration transforms.')

    kind = delay_space_kind(space, spec)
    if kind in SHARED_BOLD_REFERENCES:
        level = _chain_level(chain)
        if level != kind or not run_inputs.boldrefs.get(kind):
            raise ValueError(
                f'Cannot combine the delay map of {name} in the {kind} BOLD reference: '
                f'fMRIPrep coregistered the run at the {level} level. '
                f'The {kind} reference exists only with `--bold-coreg-level {kind}`.'
            )

        # Only the run-to-session (or subject) transform
        return DelayTransforms(
            to_space=chain[:1],
            from_space=chain[:1],
            from_space_inverse=(True,),
        )

    # The space the chain reaches, named as fMRIPost's planner names it
    if kind == 'template':
        target = template_key(space, dict(spec or {}))
    else:
        target = 'T1w' if space == 'T1w' else run_inputs.anat_ref

    try:
        if target is None:
            raise ValueError('fMRIPrep wrote no anatomical reference')

        forward, forward_inverse = find_anat_chain(run_inputs, target)
        backward, backward_inverse = _chain_back(run_inputs, target)
    except (ValueError, FileNotFoundError) as err:
        raise ValueError(
            f'Cannot combine the delay map of {name} in {target or space}: '
            f'missing transform chain ({err}).'
        ) from err

    return DelayTransforms(
        to_space=(*chain, *forward),
        to_space_inverse=(False,) * len(chain) + forward_inverse,
        from_space=(*backward, *reversed(chain)),
        from_space_inverse=backward_inverse + (True,) * len(chain),
    )


def _chain_back(run_inputs, source: str) -> tuple[tuple[str, ...], tuple[bool, ...]]:
    """Find the transforms from ``source`` to where the run's coregistration ends.

    Inputs without fMRIPrep's anatomical transforms (``anat_xfms``), such as those
    built by hand, use the direct template-to-anatomical transform in ``std2anat``.
    """
    from fmripost.utils.planning import find_anat_chain

    if run_inputs.anat_xfms:
        return find_anat_chain(run_inputs, run_inputs.coreg_target, source=source)

    if source in run_inputs.std2anat:
        return (run_inputs.std2anat[source],), (False,)

    if source in ('anat', 'T1w', 'T2w'):
        return (), ()

    raise ValueError(f'no transform from {source} to the anatomical reference')


def delay_group_key(run_inputs, space: str, spec: dict | None = None) -> str:
    """Return what a run shares with the runs its delay map is combined with.

    - ``session``/``subject``: the shared BOLD reference.
    - ``T1w``/``anat``: the anatomical reference, so runs whose sessions have their
      own anatomical reference are combined per session.
    - Templates: the subject, since every run can be resampled to the template.
    """
    kind = delay_space_kind(space, spec)
    if kind in SHARED_BOLD_REFERENCES:
        return str(run_inputs.boldrefs[kind])

    if kind == 'anat':
        reference = run_inputs.anat.get('t1w_preproc')
        if space == 'anat':
            reference = reference or run_inputs.anat.get('t2w_preproc')

        if not reference:
            raise ValueError(
                f'Cannot combine the delay map of {Path(run_inputs.bold_file).name} in '
                f'{space}: fMRIPrep wrote no anatomical reference.'
            )

        return str(reference)

    return f'sub-{run_inputs.entities["subject"]}'


def delay_grid(run_inputs, space: str, spec: dict | None = None):
    """Return the grid the delay maps are combined on.

    The shared BOLD references and the anatomical reference are sampled at the
    resolution of the BOLD series (as fMRIPrep's ``T1w`` outputs), and templates as
    for ``--output-spaces``.
    """
    from fmripost.utils.planning import SpacePlan
    from fmripost.workflows.resampling import TargetGrid, get_target_grid

    kind = delay_space_kind(space, spec)
    if kind in SHARED_BOLD_REFERENCES:
        return TargetGrid(fixed_image=str(run_inputs.boldrefs[kind]), keep_native=True)

    plan = SpacePlan(space=space, spec=dict(spec or {}), action='generate', kind=kind)
    return get_target_grid(plan, run_inputs)


def plan_delay_groups(runs: Sequence, space: str, spec: dict | None = None) -> list[DelayGroup]:
    """Group runs whose delay maps are combined together.

    Parameters
    ----------
    runs
        The runs' setups (:class:`~fmripost_rapidtide.workflows.base.RunSetup`).
    space, spec
        The delay space (see :func:`parse_delay_space`).

    Raises
    ------
    ValueError
        If any run misses what the delay space needs. The message lists every such run.

    """
    grouped: dict[str, list] = {}
    transforms = {}
    failures = []
    for run in runs:
        try:
            # The transforms first: they check that the delay space is defined
            transforms[run.bold_file] = delay_transforms(run.run_inputs, space, spec)
            key = delay_group_key(run.run_inputs, space, spec)
        except ValueError as err:
            failures.append(str(err))
            continue

        grouped.setdefault(key, []).append(run)

    if failures:
        raise ValueError('\n'.join(failures))

    groups = []
    for key, members in grouped.items():
        first = members[0].run_inputs
        groups.append(
            DelayGroup(
                key=key,
                runs=tuple(members),
                transforms=tuple(transforms[run.bold_file] for run in members),
                grid=delay_grid(first, space, spec),
                moving_image=str(first.boldrefs['run']),
            )
        )

    return groups


def group_name_source(name_sources: Sequence[str]) -> str:
    """Return a name source for the outputs of a group of runs.

    Only the subject, session and echo entities are kept, and the session and echo only
    if every run has the same one. Runs are only named with an echo when it is processed
    on its own (``--echo-idx``).

    Examples
    --------
    >>> group_name_source([
    ...     '/data/sub-01/ses-1/func/sub-01_ses-1_task-rest_run-1_bold.nii.gz',
    ...     '/data/sub-01/ses-1/func/sub-01_ses-1_task-rest_run-2_bold.nii.gz',
    ... ])
    '/data/sub-01/ses-1/func/sub-01_ses-1_bold.nii.gz'
    >>> group_name_source([
    ...     '/data/sub-01/ses-1/func/sub-01_ses-1_task-rest_bold.nii.gz',
    ...     '/data/sub-01/ses-2/func/sub-01_ses-2_task-rest_bold.nii.gz',
    ... ])
    '/data/sub-01/func/sub-01_bold.nii.gz'
    >>> group_name_source([
    ...     '/data/sub-01/func/sub-01_task-rest_echo-2_bold.nii.gz',
    ...     '/data/sub-01/func/sub-01_task-nback_echo-2_bold.nii.gz',
    ... ])
    '/data/sub-01/func/sub-01_echo-2_bold.nii.gz'

    """
    entities = []
    echoes = set()
    for name_source in name_sources:
        pairs = [part.split('-', 1) for part in Path(name_source).name.split('_') if '-' in part]
        parts = dict(pairs)
        entities.append((parts['sub'], parts.get('ses')))
        echoes.add(parts.get('echo'))

    subjects = {subject for subject, _ in entities}
    if len(subjects) != 1:
        raise ValueError(f'Runs of more than one subject: {sorted(subjects)}')

    subject = subjects.pop()
    sessions = {session for _, session in entities}
    session = sessions.pop() if len(sessions) == 1 else None
    echo = echoes.pop() if len(echoes) == 1 else None

    root = Path(name_sources[0]).parent
    # .../sub-<label>[/ses-<label>]/func
    while root.name and not root.name.startswith('sub-'):
        root = root.parent

    prefix = f'sub-{subject}'
    if session:
        root = root / f'ses-{session}'
        prefix += f'_ses-{session}'

    if echo:
        prefix += f'_echo-{echo}'

    return str(root / 'func' / f'{prefix}_bold.nii.gz')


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


def run_labels(name_sources: Sequence[str]) -> list[str]:
    """Label each run by the entities that differ between the runs.

    Examples
    --------
    >>> run_labels(['sub-01_task-a_run-1_bold.nii.gz', 'sub-01_task-a_run-2_bold.nii.gz'])
    ['run-1', 'run-2']
    >>> run_labels(['sub-01_task-a_run-1_bold.nii.gz', 'sub-01_task-b_bold.nii.gz'])
    ['task-a_run-1', 'task-b']

    """
    runs = []
    for name_source in name_sources:
        name = Path(name_source).name
        runs.append([part for part in name.split('_') if '-' in part])

    shared = set.intersection(*(set(parts) for parts in runs))
    labels = ['_'.join(part for part in parts if part not in shared) for parts in runs]
    if len(set(labels)) < len(labels) or not all(labels):
        return ['_'.join(parts) for parts in runs]

    return labels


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
