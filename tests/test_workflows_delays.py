"""Tests for combining delay maps across runs (``--combine-delays``)."""

import dataclasses
import json

import nibabel as nb
import numpy as np
import pytest
from fmripost.utils.groups import RunGroup, SharedSpaceTransforms
from fmripost.workflows.resampling import TargetGrid

from fmripost_rapidtide import config
from fmripost_rapidtide.utils.docs import mock_config


@dataclasses.dataclass(frozen=True)
class _Run:
    bold_file: str
    name_source: str
    mem_gb: dict


def _save(data, path, dtype='float32'):
    img = nb.Nifti1Image(np.asarray(data, dtype=dtype), np.diag([2.0, 2.0, 2.0, 1.0]))
    img.to_filename(path)
    return str(path)


@pytest.mark.parametrize('method', ['mean', 'weighted-mean', 'pca'])
def test_combine_delays_wf(tmp_path, method):
    """The combined map is written in the delay space, and fills each run's delay map."""
    from fmripost_rapidtide.workflows.delays import init_combine_delays_wf

    rng = np.random.default_rng(0)
    shape = (6, 6, 6)
    shared = rng.uniform(-2, 4, size=shape)
    n_runs = 3
    delays, masks, strengths = [], [], []
    for i_run in range(n_runs):
        delay = shared + rng.normal(scale=0.1, size=shape)
        mask = np.ones(shape, dtype='uint8')
        # A slab fit in no run, and voxels fit in one run only
        mask[0] = 0
        if i_run > 0:
            mask[1] = 0

        # rapidtide's values outside its fit mask must not leak into the combination
        delay[mask == 0] = 25.0
        delays.append(_save(delay, tmp_path / f'delay{i_run}.nii.gz'))
        masks.append(_save(mask, tmp_path / f'mask{i_run}.nii.gz', dtype='uint8'))
        # The last run is barely correlated with the regressor
        strength = np.full(shape, 0.01 if i_run == n_runs - 1 else 0.5)
        strengths.append(_save(strength, tmp_path / f'strength{i_run}.nii.gz'))

    reference = _save(np.zeros(shape), tmp_path / 'reference.nii.gz')
    identity = SharedSpaceTransforms(
        to_space=(),
        to_space_inverse=(False,),
        from_space=(),
        from_space_inverse=(False,),
    )
    runs = tuple(
        _Run(
            bold_file=f'/data/sub-01/ses-1/func/sub-01_ses-1_task-rest_run-{i}_bold.nii.gz',
            name_source=f'/data/sub-01/ses-1/func/sub-01_ses-1_task-rest_run-{i}_bold.nii.gz',
            mem_gb={'filesize': 0.1},
        )
        for i in range(n_runs)
    )
    group = RunGroup(
        key=reference,
        runs=runs,
        transforms=(identity,) * n_runs,
        grid=TargetGrid(fixed_image=reference),
        moving_image=reference,
    )

    with mock_config():
        config.execution.output_dir = tmp_path / 'out'
        wf = init_combine_delays_wf(
            group=group,
            space='session',
            spec={},
            method=method,
            name='combine_delays_wf',
        )
        wf.base_dir = str(tmp_path / 'work')
        for i_run in range(n_runs):
            setattr(wf.inputs.inputnode, f'delay_map_{i_run}', delays[i_run])
            setattr(wf.inputs.inputnode, f'valid_mask_{i_run}', masks[i_run])
            if method == 'weighted-mean':
                setattr(wf.inputs.inputnode, f'strength_map_{i_run}', strengths[i_run])

        result = wf.run()

    nodes = {node.name: node for node in result.nodes()}
    out_dir = tmp_path / 'out' / 'sub-01' / 'ses-1' / 'func'
    combined_file = out_dir / 'sub-01_ses-1_space-session_desc-combineddelay_boldmap.nii.gz'
    combined = nb.load(combined_file).get_fdata()
    mask_file = out_dir / 'sub-01_ses-1_space-session_desc-combineddelay_mask.nii.gz'
    combined_mask = nb.load(mask_file).get_fdata()
    metadata = json.loads(combined_file.with_name(combined_file.name[:-7] + '.json').read_text())
    assert metadata['CombinationMethod'] == method
    assert metadata['NumberOfRuns'] == n_runs
    assert len(metadata['Sources']) == n_runs

    # The reports on the runs' agreement, in the delay space
    figures = tmp_path / 'out' / 'sub-01' / 'ses-1' / 'figures'
    for desc in ('delaysimilarity', 'delayspread', 'delaycoverage'):
        assert (figures / f'sub-01_ses-1_space-session_desc-{desc}_boldmap.svg').is_file()

    similarity = figures / 'sub-01_ses-1_space-session_desc-delaysimilarity_boldmap.svg'
    assert all(f'run-{i}' in similarity.read_text() for i in range(n_runs))
    coverage = nb.load(nodes['spread'].result.outputs.out_coverage).get_fdata()
    np.testing.assert_array_equal(coverage[0], 0)
    np.testing.assert_array_equal(coverage[1], 1)
    np.testing.assert_array_equal(coverage[2:], n_runs)

    # Fit in fewer than two runs: not combined
    assert not combined_mask[:2].any()
    assert combined_mask[2:].all()
    if method == 'weighted-mean':
        # The average of the other runs, without the poorly fit one
        well_fit = [nb.load(path).get_fdata()[2:] for path in delays[:-1]]
        np.testing.assert_allclose(combined[2:], np.mean(well_fit, axis=0), atol=1e-3)
        np.testing.assert_allclose(metadata['RunWeights'], [1.5, 1.5, 0], atol=1e-2)
    else:
        np.testing.assert_allclose(combined[2:], shared[2:], atol=0.15)

    for i_run in range(n_runs):
        final = nb.load(nodes[f'fill_delays_{i_run}'].result.outputs.out_file)
        run_delay = nb.load(delays[i_run])
        # On the grid of the run's delay map, which rapidtide checks
        assert final.shape == run_delay.shape
        np.testing.assert_allclose(final.affine, run_delay.affine)
        final = final.get_fdata()
        np.testing.assert_allclose(final[2:], combined[2:], atol=1e-4)
        # The run's own delays where the combined map is undefined
        np.testing.assert_allclose(final[:2], run_delay.get_fdata()[:2])


def _fit_config(tmp_path):
    config.execution.output_dir = tmp_path / 'out'
    config.execution.work_dir = tmp_path / 'work'
    config.workflow.err_on_warn = False
    config.workflow.ampthresh = -1.0
    config.workflow.autorespdelete = False
    config.workflow.autosync = False
    config.workflow.bipolar = False
    config.workflow.noconfoundderiv = False
    config.workflow.confoundpowers = 1
    config.workflow.corrweighting = 'regressor'
    config.workflow.detrendorder = 1
    config.workflow.filterband = 'lfo'
    config.workflow.regressderivs = 1
    config.workflow.globalpcacomponents = 0.8
    config.workflow.globalsignalmethod = 'sum'
    config.workflow.lagmaxthresh = 5.0
    config.workflow.lagminthresh = 0.5
    config.workflow.maxpasses = 1
    config.workflow.numnull = 100
    config.workflow.numskip = 0
    config.workflow.outputlevel = 'min'
    config.workflow.pcacomponents = 0.8
    config.workflow.sigmalimit = 1000.0
    config.workflow.searchrange = [-30, 30]
    config.workflow.sigmathresh = 100.0
    config.workflow.simcalcrange = [-1, -1]
    config.workflow.spatialfilt = 4.0
    config.workflow.timerange = [-1, -1]
    config.nipype.omp_nthreads = 1


@pytest.mark.parametrize(
    ('stage', 'fixdelay', 'delays', 'delay_desc', 'writes_strength'),
    [
        ('single', None, {'searchrange': [-30, 30]}, 'delay', True),
        ('single', 0.0, {'fixdelay': 0.0}, 'delay', True),
        ('initial', None, {'searchrange': [-30, 30]}, 'rundelay', False),
        ('combined', None, {}, 'delay', True),
    ],
)
def test_rapidtide_fit_stages(tmp_path, stage, fixdelay, delays, delay_desc, writes_strength):
    from nipype.interfaces.base import isdefined

    from fmripost_rapidtide.workflows.rapidtide import init_rapidtide_fit_wf

    with mock_config():
        _fit_config(tmp_path)
        config.workflow.fixdelay = fixdelay
        try:
            wf = init_rapidtide_fit_wf(
                bold_file='sub-01_task-rest_bold.nii.gz',
                metadata={'RepetitionTime': 2.0},
                mem_gb={'filesize': 1, 'resampled': 1, 'largemem': 2},
                stage=stage,
            )
        finally:
            config.workflow.fixdelay = None

    rapidtide = wf.get_node('rapidtide').inputs
    for name in ('searchrange', 'fixdelay'):
        if name in delays:
            assert getattr(rapidtide, name) == delays[name]
        else:
            assert not isdefined(getattr(rapidtide, name))

    assert wf.get_node('ds_delay_map').inputs.desc == delay_desc
    assert (wf.get_node('ds_strength_map') is not None) == writes_strength

    # Both fits of a run use the same masks, which are shown once
    assert (wf.get_node('ds_report_masks') is not None) == (stage != 'combined')

    # The correlation peak, and so its width, is only fit when the delays are not fixed
    writes_width = stage == 'single' and fixdelay is None
    width_nodes = [name for name in wf.list_node_names() if 'correlationwidthmap' in name]
    assert bool(width_nodes) == writes_width

    # The combined map reaches rapidtide only in the combined stage
    connected = {
        (source.name, dest.name)
        for source, dest, data in wf._graph.edges(data=True)
        if ('initial_delay', 'initialdelay_file') in data['connect']
    }
    assert connected == ({('inputnode', 'rapidtide')} if stage == 'combined' else set())


def test_rapidtide_fit_unknown_stage(tmp_path):
    from fmripost_rapidtide.workflows.rapidtide import init_rapidtide_fit_wf

    with mock_config():
        _fit_config(tmp_path)
        with pytest.raises(ValueError, match='Unknown stage'):
            init_rapidtide_fit_wf(
                bold_file='sub-01_task-rest_bold.nii.gz',
                metadata={'RepetitionTime': 2.0},
                mem_gb={'filesize': 1},
                stage='other',
            )


def _add_run(bids_dir):
    """Copy the skeleton's run as a second run, which shares its anatomical reference."""
    import shutil

    func_dir = bids_dir / 'sub-01' / 'func'
    for path in sorted(func_dir.glob('sub-01_task-rest_*')):
        target = path.name.replace('sub-01_task-rest_', 'sub-01_task-rest_run-2_')
        shutil.copy(path, func_dir / target)
        path.rename(func_dir / path.name.replace('sub-01_task-rest_', 'sub-01_task-rest_run-1_'))

    config.execution.bids_database_dir = None
    config.execution._layout = None
    config.execution.init()


def _nodes(wf, *parts):
    """Return the nodes whose full names contain every part, in order of their names."""
    return [
        wf.get_node(name)
        for name in sorted(wf.list_node_names())
        if all(part in name for part in parts)
    ]


@pytest.mark.parametrize('method', ['mean', 'weighted-mean'])
def test_single_subject_wf_combines_delays(method):
    """Both runs are fit twice and denoised with the combined delays."""
    from fmripost_rapidtide.workflows.base import init_single_subject_wf

    with mock_config():
        _add_run(config.execution.bids_dir)
        config.workflow.combine_delays = method
        config.workflow.delay_space = 'T1w'
        try:
            wf = init_single_subject_wf('01')
        finally:
            config.workflow.combine_delays = None
            config.workflow.delay_space = None

    assert 'combine_delays_0_wf.combine' in wf.list_node_names()
    # The correlations of the first fits only reach the combination that weights the runs
    combine_wf = wf.get_node('combine_delays_0_wf')
    strengths = {
        dest_field
        for _, dest, data in wf._graph.edges(data=True)
        if dest is combine_wf
        for source_field, dest_field in data['connect']
        if source_field == 'outputnode.strength_map'
    }
    expected = {'inputnode.strength_map_0', 'inputnode.strength_map_1'}
    assert strengths == (expected if method == 'weighted-mean' else set())
    for run in ('run_1', 'run_2'):
        fit = f'single_run_task_rest_{run}_'
        refit = f'rapidtide_combined_task_rest_{run}_'
        [initial_delay] = _nodes(wf, fit, '.ds_delay_map')
        assert initial_delay.inputs.desc == 'rundelay'
        assert not _nodes(wf, fit, '.ds_strength_map')
        [final_delay] = _nodes(wf, refit, '.ds_delay_map')
        assert final_delay.inputs.desc == 'delay'
        assert len(_nodes(wf, refit, '.ds_strength_map')) == 1
        [denoise] = _nodes(wf, f'rapidtide_denoise_task_rest_{run}_', '.denoise_bold')
        assert denoise.inputs.norefinedelay is True

    # The boilerplate describes the steps once each, in order, before its closing sections
    desc = wf.visit_desc()
    steps = (
        'The significance threshold of the correlations was estimated',
        'The delay maps of the runs were then combined.',
        'The delayed sLFO regressor was regressed out',
        '### Copyright Waiver',
        '### References',
    )
    assert [desc.count(step) for step in steps] == [1] * len(steps)
    positions = [desc.index(step) for step in steps]
    assert positions == sorted(positions)
    assert desc.rstrip().endswith('### References')


@pytest.mark.parametrize(
    ('regressderivs', 'expected'),
    [
        (0, 'The delayed sLFO regressor was regressed out'),
        (2, 'regressor, with its temporal derivatives up to order 2, was regressed out'),
    ],
)
def test_describe_denoising(regressderivs, expected):
    """The boilerplate mentions the regressor's derivatives only when they are used."""
    from fmripost_rapidtide.workflows.rapidtide import describe_denoising

    with mock_config():
        config.workflow.regressderivs = regressderivs
        assert expected in describe_denoising()


def test_single_subject_wf_single_run_group():
    """A run with no other run to combine with keeps its own delay map."""
    from nipype.interfaces.base import isdefined

    from fmripost_rapidtide.workflows.base import init_single_subject_wf

    with mock_config():
        config.workflow.combine_delays = 'pca'
        config.workflow.err_on_warn = False
        try:
            wf = init_single_subject_wf('01')
        finally:
            config.workflow.combine_delays = None

    assert not _nodes(wf, 'combine_delays')
    assert not _nodes(wf, 'rapidtide_combined')
    [denoise] = _nodes(wf, 'rapidtide_denoise_task_rest_', '.denoise_bold')
    assert not isdefined(denoise.inputs.norefinedelay) or not denoise.inputs.norefinedelay


def test_delay_similarity_report(tmp_path):
    """Many runs are plotted without values in the cells; each run needs a label."""
    from fmripost_rapidtide.interfaces.delays import DelaySimilarityRPT

    rng = np.random.default_rng(0)
    n_runs = 13
    delays = [
        _save(rng.normal(size=(4, 4, 4)), tmp_path / f'delay{i}.nii.gz') for i in range(n_runs)
    ]
    weights = [_save(np.ones((4, 4, 4)), tmp_path / f'weight{i}.nii.gz') for i in range(n_runs)]
    labels = [f'run-{i}' for i in range(n_runs)]

    interface = DelaySimilarityRPT(delay_maps=delays, weights=weights, run_labels=labels)
    result = interface.run(cwd=str(tmp_path))
    assert result.outputs.out_report.endswith('.svg')
    assert 'run-12' in (tmp_path / 'delay_similarity.svg').read_text()

    interface = DelaySimilarityRPT(delay_maps=delays, weights=weights, run_labels=labels[:2])
    with pytest.raises(ValueError, match='one run label'):
        interface.run(cwd=str(tmp_path))


def test_combine_delays_wf_inverse(tmp_path):
    """Each direction of a chain resamples with its own transforms and inverse flags."""
    from fmripost_rapidtide.workflows.delays import init_combine_delays_wf

    xfms = []
    for name in ('coreg.txt', 'to_std.h5', 'from_std.h5', 'std2tpl.txt'):
        (tmp_path / name).write_text('')
        xfms.append(str(tmp_path / name))

    coreg, to_std, from_std, std2tpl = xfms
    transforms = SharedSpaceTransforms(
        to_space=(coreg, to_std, std2tpl),
        to_space_inverse=(False, False, False),
        from_space=(std2tpl, from_std, coreg),
        from_space_inverse=(True, False, True),
    )
    reference = _save(np.zeros((2, 2, 2)), tmp_path / 'reference.nii.gz')
    runs = tuple(
        _Run(
            bold_file=f'/data/sub-01/func/sub-01_task-rest_run-{i}_bold.nii.gz',
            name_source=f'/data/sub-01/func/sub-01_task-rest_run-{i}_bold.nii.gz',
            mem_gb={'filesize': 0.1},
        )
        for i in range(2)
    )
    group = RunGroup(
        key='sub-01',
        runs=runs,
        transforms=(transforms, transforms),
        grid=TargetGrid(fixed_image=reference),
        moving_image=reference,
    )

    with mock_config():
        wf = init_combine_delays_wf(
            group=group,
            space='MNI152Lin',
            spec={},
            method='mean',
            name='combine_delays_wf',
        )

    to_space = wf.get_node('file_to_space_0')
    assert to_space.inputs.transforms == [coreg, to_std, std2tpl]
    assert to_space.inputs.inverse == [False, False, False]
    back = wf.get_node('combined_weight_to_run_1')
    assert back.inputs.transforms == [std2tpl, from_std, coreg]
    assert back.inputs.inverse == [True, False, True]
