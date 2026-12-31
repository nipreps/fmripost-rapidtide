"""Tests for fmripost_rapidtide.utils.delays (``--combine-delays``)."""

import dataclasses

import numpy as np
import pytest
from fmripost.utils.collect import RunInputs
from fmripost.utils.groups import group_name_source

from fmripost_rapidtide.utils.delays import (
    GROUP_ENTITIES,
    combine_delay_maps,
    delay_map_agreement,
    delay_map_spread,
    fill_delay_map,
    parse_delay_space,
    plan_delay_groups,
)


@pytest.mark.parametrize(
    ('value', 'expected'),
    [
        ('session', ('session', {})),
        ('subject', ('subject', {})),
        ('anat', ('anat', {})),
        ('T1w', ('T1w', {})),
        ('MNI152NLin6Asym:res-2', ('MNI152NLin6Asym', {'res': '2'})),
        ('MNI152NLin2009cAsym', ('MNI152NLin2009cAsym', {})),
    ],
)
def test_parse_delay_space(value, expected):
    assert parse_delay_space(value) == expected


@pytest.mark.parametrize(
    'value',
    ['func', 'run', 'boldref', 'session:res-2', 'NotATemplate', 'fsaverage'],
)
def test_parse_delay_space_invalid(value):
    with pytest.raises(ValueError, match='--delay-space'):
        parse_delay_space(value)


def _weights(n_voxels, n_runs, missing=()):
    weights = np.ones((n_voxels, n_runs))
    for voxel, run in missing:
        weights[voxel, run] = 0.0

    return weights


def test_combine_mean():
    delays = np.array(
        [
            [1.0, 3.0, 2.0],
            [0.0, 4.0, 2.0],  # invalid in the first run
            [5.0, 0.0, 0.0],  # valid in one run only
        ]
    )
    weights = _weights(3, 3, missing=[(1, 0), (2, 1), (2, 2)])
    combined, mask, metadata = combine_delay_maps(delays, weights, 'mean')
    np.testing.assert_allclose(combined, [2.0, 3.0, 0.0])
    assert mask.tolist() == [True, True, False]
    assert metadata == {'CombinationMethod': 'mean', 'NumberOfRuns': 3, 'MinimumValidRuns': 2}


def test_combine_mean_partial_weights():
    """Resampled maps were multiplied by their masks: dividing undoes the edge blending."""
    # A voxel half inside the valid mask of the first run, after linear interpolation
    delays = np.array([[0.5 * 4.0, 2.0]])
    weights = np.array([[0.5, 1.0]])
    combined, mask, _ = combine_delay_maps(delays, weights, 'mean')
    np.testing.assert_allclose(combined, [3.0])
    assert mask.all()

    # Less than half of the weight from valid voxels: the run does not count
    weights = np.array([[0.4, 1.0]])
    combined, _, _ = combine_delay_maps(delays * [[0.8, 1.0]], weights, 'mean', min_runs=1)
    np.testing.assert_allclose(combined, [2.0])


def test_combine_weighted_mean():
    delays = np.array(
        [
            [1.0, 4.0, 7.0],
            [0.0, 4.0, 2.0],  # invalid in the first run
            [1.0, 2.0, 6.0],  # no correlation in any run
            [5.0, 0.0, 0.0],  # valid in one run only
        ]
    )
    strengths = np.array(
        [
            [0.2, 0.4, 0.0],
            [0.0, 0.3, 0.3],
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
        ]
    )
    weights = _weights(4, 3, missing=[(1, 0), (3, 1), (3, 2)])
    combined, mask, metadata = combine_delay_maps(
        delays,
        weights,
        'weighted-mean',
        strengths=strengths,
    )
    # The squared correlations of the first voxel are 1:4:0
    np.testing.assert_allclose(combined, [17 / 5, 3.0, 3.0, 0.0])
    assert mask.tolist() == [True, True, True, False]
    assert metadata['CombinationMethod'] == 'weighted-mean'
    # Averages over the combined voxels, of (1/5, 4/5, 0), (0, 1/2, 1/2) and (1/3, 1/3, 1/3)
    expected = np.array([1 / 5 + 1 / 3, 4 / 5 + 1 / 2 + 1 / 3, 1 / 2 + 1 / 3])
    np.testing.assert_allclose(metadata['RunWeights'], expected)


def test_combine_weighted_mean_partial_weights():
    """The correlations are divided by the resampled masks too, as the delays."""
    delays = np.array([[0.5 * 4.0, 2.0]])
    weights = np.array([[0.5, 1.0]])
    strengths = np.array([[0.5 * 0.6, 0.6]])
    combined, _, metadata = combine_delay_maps(
        delays,
        weights,
        'weighted-mean',
        strengths=strengths,
    )
    np.testing.assert_allclose(combined, [3.0])
    np.testing.assert_allclose(metadata['RunWeights'], [1.0, 1.0])


def test_combine_pca_recovers_shared_map():
    rng = np.random.default_rng(0)
    shared = rng.uniform(-3, 6, size=500)
    scales = np.array([0.9, 1.0, 1.1, 1.0])
    noise = rng.normal(scale=0.5, size=(500, 4))
    delays = shared[:, None] * scales + noise
    weights = _weights(500, 4)

    combined, mask, metadata = combine_delay_maps(delays, weights, 'pca')
    assert mask.all()
    # Closer to the shared map than any single run, and in seconds
    error = np.abs(combined - shared * scales.mean()).mean()
    assert error < np.abs(noise).mean(axis=0).min()
    assert metadata['VarianceExplained'] > 0.9
    np.testing.assert_allclose(np.mean(metadata['RunWeights']), 1.0)
    np.testing.assert_allclose(metadata['RunWeights'], scales / scales.mean(), atol=0.05)


def test_combine_pca_sign_and_partial_voxels():
    """The component's sign does not matter, and partly valid voxels are fit."""
    rng = np.random.default_rng(1)
    shared = rng.uniform(1, 4, size=50)
    delays = np.repeat(shared[:, None], 3, axis=1)
    weights = _weights(50, 3, missing=[(0, 0)])
    delays[0, 0] = 0.0

    combined, mask, _ = combine_delay_maps(delays, weights, 'pca')
    np.testing.assert_allclose(combined, shared)
    assert mask.all()

    combined_neg, _, _ = combine_delay_maps(-delays, weights, 'pca')
    np.testing.assert_allclose(combined_neg, -shared)


def test_combine_pca_zero_delays():
    """All-zero delays give a zero map, without NaN run weights."""
    combined, mask, metadata = combine_delay_maps(np.zeros((10, 3)), _weights(10, 3), 'pca')
    np.testing.assert_array_equal(combined, 0.0)
    assert mask.all()
    assert metadata['VarianceExplained'] == 0.0
    assert 'RunWeights' not in metadata


def test_delay_map_agreement():
    """Correlation ignores a shift between runs; the median difference shows it."""
    rng = np.random.default_rng(0)
    shared = rng.uniform(-2, 4, size=50)
    delays = np.stack([shared, shared, shared + 1.5, rng.uniform(-2, 4, size=50)], axis=1)
    weights = _weights(50, 4, missing=[(voxel, 3) for voxel in range(49)])
    agreement = delay_map_agreement(delays, weights)

    np.testing.assert_allclose(agreement['correlation'][:3, :3], 1.0)
    np.testing.assert_allclose(agreement['difference'][0, 1], 0.0)
    np.testing.assert_allclose(agreement['difference'][0, 2], 1.5)
    np.testing.assert_array_equal(agreement['difference'], agreement['difference'].T)
    assert agreement['voxels'][0, 1] == 50
    # One voxel shared with the fourth run: too few to compare
    assert agreement['voxels'][0, 3] == 1
    assert np.isnan(agreement['correlation'][0, 3])
    assert np.isnan(agreement['difference'][0, 3])


def test_delay_map_agreement_constant():
    """A constant map has no correlation, but a difference."""
    delays = np.stack([np.arange(5.0), np.full(5, 2.0)], axis=1)
    agreement = delay_map_agreement(delays, _weights(5, 2))
    assert np.isnan(agreement['correlation'][0, 1])
    np.testing.assert_allclose(agreement['difference'][0, 1], 1.0)


def test_delay_map_spread():
    delays = np.array(
        [
            [1.0, 3.0, 2.0],
            [0.0, 4.0, 2.0],  # invalid in the first run
            [5.0, 0.0, 0.0],  # valid in one run only
            [0.0, 0.0, 0.0],  # valid in no run
        ]
    )
    weights = _weights(4, 3, missing=[(1, 0), (2, 1), (2, 2), (3, 0), (3, 1), (3, 2)])
    spread, coverage = delay_map_spread(delays, weights)
    np.testing.assert_allclose(spread[:2], [1.0, np.sqrt(2.0)])
    assert np.isnan(spread[2:]).all()
    assert coverage.tolist() == [3, 2, 1, 0]


@pytest.mark.parametrize(
    ('names', 'expected'),
    [
        # Not named with the task or run, even if every run has the same one
        (['ses-1_task-a_run-1', 'ses-1_task-a_run-1'], 'ses-1/func/sub-01_ses-1_bold.nii.gz'),
        (['ses-1_task-a', 'ses-2_task-a'], 'func/sub-01_bold.nii.gz'),
        (['task-a_echo-2', 'task-b_echo-2'], 'func/sub-01_echo-2_bold.nii.gz'),
    ],
)
def test_group_entities(names, expected):
    """The combined maps are named with the session and echo that the runs share."""
    sources = [f'/data/sub-01/func/sub-01_{name}_bold.nii.gz' for name in names]
    assert group_name_source(sources, GROUP_ENTITIES) == f'/data/sub-01/{expected}'


def test_combine_errors():
    with pytest.raises(ValueError, match='two delay maps'):
        combine_delay_maps(np.ones((3, 1)), np.ones((3, 1)), 'mean')

    with pytest.raises(ValueError, match='Unknown method'):
        combine_delay_maps(np.ones((3, 2)), np.ones((3, 2)), 'median')

    with pytest.raises(ValueError, match='needs the runs'):
        combine_delay_maps(np.ones((3, 2)), np.ones((3, 2)), 'weighted-mean')

    with pytest.raises(ValueError, match='shape of delay_maps'):
        combine_delay_maps(
            np.ones((3, 2)),
            np.ones((3, 2)),
            'weighted-mean',
            strengths=np.ones((3, 1)),
        )

    with pytest.raises(ValueError, match='too few'):
        combine_delay_maps(np.ones((3, 4)), _weights(3, 4, missing=[(0, 0)]), 'pca')


def test_fill_delay_map():
    combined = np.array([2.0, 0.5 * 3.0, 0.0])
    weights = np.array([1.0, 0.5, 0.0])
    run_delays = np.array([7.0, 7.0, 7.0])
    delays, used = fill_delay_map(combined, weights, run_delays)
    np.testing.assert_allclose(delays, [2.0, 3.0, 7.0])
    assert used.tolist() == [True, True, False]


def test_fill_delay_map_limits_delays():
    """Rapidtide hangs on fixed delays past the end of its default search range."""
    run_delays = np.array([-31.0, -29.0, 29.0, 31.7])
    delays, used = fill_delay_map(np.zeros(4), np.zeros(4), run_delays)
    np.testing.assert_allclose(delays, [-29.99, -29.0, 29.0, 29.99])
    assert not used.any()


def _run_inputs(tmp_path, level='run', session='1', anat_session=None):
    """RunInputs of a run coregistered at ``level``, with fake file names."""
    func = tmp_path / 'sub-01' / f'ses-{session}' / 'func'
    prefix = f'sub-01_ses-{session}_task-rest'
    if level == 'run':
        chain = (str(func / f'{prefix}_from-boldref_to-T1w_mode-image_desc-coreg_xfm.txt'),)
    else:
        shared = f'sub-01_ses-{session}' if level == 'session' else 'sub-01'
        chain = (
            str(func / f'{prefix}_from-run_to-{level}_mode-image_desc-coreg_xfm.txt'),
            str(tmp_path / f'{shared}_from-{level}_to-T1w_mode-image_xfm.txt'),
        )

    boldrefs = {'run': str(func / f'{prefix}_desc-coreg_boldref.nii.gz')}
    if level == 'session':
        boldrefs['session'] = str(tmp_path / f'sub-01_ses-{session}_space-session_boldref.nii.gz')
    elif level == 'subject':
        boldrefs['subject'] = str(tmp_path / 'sub-01_space-subject_boldref.nii.gz')

    anat_label = f'_ses-{anat_session}' if anat_session else ''
    return RunInputs(
        bold_file=str(func / f'{prefix}_bold.nii.gz'),
        entities={'subject': '01', 'session': session, 'task': 'rest'},
        coreg_chain=chain,
        boldrefs=boldrefs,
        anat={'t1w_preproc': str(tmp_path / f'sub-01{anat_label}_desc-preproc_T1w.nii.gz')},
    )


@dataclasses.dataclass(frozen=True)
class _Run:
    bold_file: str
    name_source: str
    run_inputs: RunInputs


def _run(run_inputs):
    return _Run(run_inputs.bold_file, run_inputs.bold_file, run_inputs)


def test_plan_delay_groups(tmp_path):
    """Runs are combined when they share the delay space."""
    runs = [
        _run(_run_inputs(tmp_path / 'a', level='session', session='1', anat_session='1')),
        _run(_run_inputs(tmp_path / 'b', level='session', session='1', anat_session='1')),
        _run(_run_inputs(tmp_path / 'c', level='session', session='2', anat_session='2')),
    ]
    # The first two runs share their session's BOLD and anatomical references
    first = runs[0].run_inputs
    runs[1] = _run(
        dataclasses.replace(
            runs[1].run_inputs,
            boldrefs={**runs[1].run_inputs.boldrefs, 'session': first.boldrefs['session']},
            anat=first.anat,
        )
    )

    groups = plan_delay_groups(runs, 'session')
    assert [len(group.runs) for group in groups] == [2, 1]
    assert groups[0].grid.fixed_image == first.boldrefs['session']
    assert groups[0].grid.keep_native
    assert groups[0].moving_image == first.boldrefs['run']

    # Session-wise anatomical references: combined per session in T1w space too
    groups = plan_delay_groups(runs, 'T1w')
    assert [len(group.runs) for group in groups] == [2, 1]


def test_plan_delay_groups_failures(tmp_path):
    """Every run missing what the delay space needs is reported."""
    runs = [
        _run(_run_inputs(tmp_path / 'a', level='run')),
        _run(_run_inputs(tmp_path / 'b', level='run')),
    ]
    with pytest.raises(ValueError, match='--bold-coreg-level session') as excinfo:
        plan_delay_groups(runs, 'session')

    assert str(excinfo.value).count('coregistered the run at the run level') == 2


def test_plan_delay_groups_lone_failure(tmp_path):
    """A run that misses the delay space is an error, even if it has no run to combine with."""
    runs = [
        _run(_run_inputs(tmp_path, level='session', session='1')),
        _run(_run_inputs(tmp_path, level='run', session='2')),
    ]
    with pytest.raises(ValueError, match='the delay map of sub-01_ses-2'):
        plan_delay_groups(runs, 'session')
