"""Tests of the output spaces of fMRIPost-rapidtide: volumes, surfaces and CIFTI."""

import dataclasses

import pytest

from fmripost_rapidtide import config
from fmripost_rapidtide.utils.docs import mock_config


def _set_output_spaces(spaces):
    config.execution.output_spaces = spaces
    config.init_spaces()


def _denoise_wf(subject_wf):
    """The denoising workflow of the mock dataset's only run."""
    [name] = [
        node.name
        for node in subject_wf._graph.nodes()
        if node.name.startswith('rapidtide_denoise')
    ]
    return subject_wf.get_node(name)


def _edges(workflow, source, target):
    """The connections from the node or workflow ``source`` to ``target``."""
    return [
        connection
        for u, v, data in workflow._graph.edges(data=True)
        if u.name == source and v.name == target
        for connection in data['connect']
    ]


@pytest.fixture
def templates(tmp_path, monkeypatch):
    """Template images, without fetching them from TemplateFlow."""
    import nibabel as nb
    import numpy as np
    import smriprep.interfaces.templateflow as smriprep_tf

    img = nb.Nifti1Image(np.ones((3, 3, 3), dtype=np.uint8), np.eye(4))
    files = {'t1w': tmp_path / 'tpl_T1w.nii.gz', 'mask': tmp_path / 'tpl_mask.nii.gz'}
    for fname in files.values():
        img.to_filename(fname)

    monkeypatch.setattr(smriprep_tf, 'fetch_template_files', lambda *args, **kwargs: files)
    return files


def test_volume_outputs(templates, monkeypatch):
    """The denoised series and the delay map are resampled; the strength map is too."""
    from fmripost_rapidtide.workflows.base import init_single_subject_wf

    with mock_config():
        _set_output_spaces('func T1w MNI152NLin6Asym:res-2')
        subject_wf = init_single_subject_wf('01')

    denoise_wf = _denoise_wf(subject_wf)
    # Written as is in the BOLD reference
    assert ('denoised', 'in_file') in _edges(denoise_wf, 'denoise_bold', 'ds_denoised_bold_func')
    assert denoise_wf.get_node('ds_delay_map_func') is None
    assert denoise_wf.get_node('ds_strength_map_func') is None

    for slug, n_anat in (('T1w', 0), ('MNI152NLin6Asym_res_2', 1)):
        warp_wf = denoise_wf.get_node(f'warp_denoised_to_{slug}_wf')
        resample = warp_wf.get_node('resample')
        assert len(resample.inputs.coreg_xfms) == 1
        if n_anat:
            assert len(resample.inputs.anat2target_xfms) == n_anat
            assert resample.inputs.anat2target_inverse == [False]

        # The delay map with nearest neighbors, the mask too, with the same chain
        delay = warp_wf.get_node('resample_delay_map')
        assert delay.inputs.order == 0
        assert len(delay.inputs.transforms) == 1 + n_anat
        assert delay.inputs.transforms == warp_wf.get_node('resample_mask').inputs.transforms

        assert denoise_wf.get_node(f'ds_denoised_bold_{slug}').inputs.compress == [True]
        assert denoise_wf.get_node(f'ds_delay_map_{slug}').inputs.desc == 'delay'
        ds_strength = denoise_wf.get_node(f'ds_strength_map_{slug}')
        assert ds_strength.inputs.desc == 'strength'
        assert ds_strength.inputs.compress == [True]
        assert (f'outputnode.{slug}', 'in_file') in _edges(
            denoise_wf,
            'strength_to_spaces_wf',
            f'ds_strength_map_{slug}',
        )

    # The strength map is linear; there is no surface for the delay map
    strength_wf = denoise_wf.get_node('strength_to_spaces_wf')
    resample = strength_wf.get_node('resample_T1w_wf.resample')
    assert resample.inputs.order == 1
    assert resample.inputs.output_dtype == 'float32'
    assert denoise_wf.get_node('delay_to_surfaces_wf') is None

    # The FC inflation confounds reuse the MNI152NLin6Asym output
    assert denoise_wf.get_node('warp_denoised_to_MNI152NLin6Asym_res_2_wf') is not None
    names = denoise_wf.list_node_names()
    assert not [name for name in names if 'surf_' in name or 'cifti_' in name]

    desc = denoise_wf.__postdesc__
    assert 'resampled to T1w and MNI152NLin6Asym:res-2' in desc
    assert 'The strength map was resampled' in desc


def test_strength_map_reaches_denoising():
    """The fit's strength map is passed to the denoising workflow."""
    from fmripost_rapidtide.workflows.base import init_single_subject_wf

    with mock_config():
        subject_wf = init_single_subject_wf('01')

    denoise_name = _denoise_wf(subject_wf).name
    [fit_name] = [
        node.name for node in subject_wf._graph.nodes() if node.name.startswith('single_run')
    ]
    assert ('outputnode.strength_map', 'inputnode.strength_map') in _edges(
        subject_wf,
        fit_name,
        denoise_name,
    )


@pytest.fixture
def surface_plans(templates, monkeypatch, tmp_path):
    """Plan fsnative and CIFTI (fsLR, 91k) output spaces, with fake surface workflows.

    The mock run has no surfaces, so ``plan_run`` adds the generated surface plans to
    its plan of the output spaces: fsnative (if requested), an internal fsLR den-32k
    surface, and the CIFTI file made from it and an internal MNI152NLin6Asym volume.
    The surface and CIFTI workflows are stand-ins that record their arguments.
    """
    import nibabel as nb
    import numpy as np
    from fmripost.utils import planning
    from fmripost.utils.planning import RunPlan, SpacePlan
    from fmripost.workflows import surfaces
    from nipype.interfaces import utility as niu
    from nipype.pipeline import engine as pe
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    calls = {'surface': [], 'cifti': []}
    plan_run = planning.plan_run
    # The planner only generates surfaces with the subject's own
    midthickness = {}
    for hemi in 'LR':
        midthickness[hemi] = str(tmp_path / f'hemi-{hemi}_midthickness.surf.gii')
        coordinates = nb.gifti.GiftiDataArray(np.zeros((12, 3), dtype='float32'))
        nb.GiftiImage(darrays=[coordinates]).to_filename(midthickness[hemi])
    mni6 = ('MNI152NLin6Asym', {'res': '2'})

    def _plan_run(run_inputs, spaces, *, cifti_density=None, **kwargs):
        run_inputs.surfaces['midthickness'] = midthickness
        if not kwargs.get('from_boldref'):
            return plan_run(run_inputs, spaces, cifti_density=cifti_density, **kwargs)

        # The real planner sees the volumes only
        volumes = [(space, spec) for space, spec in spaces if space != 'fsnative']
        extra = [('T1w', {})] if ('T1w', {}) not in volumes else []
        if mni6 not in volumes:
            extra.append(mni6)

        run_plan = plan_run(run_inputs, [*volumes, *extra], **kwargs)
        plans = [
            dataclasses.replace(plan, internal=True) if (plan.space, plan.spec) in extra else plan
            for plan in run_plan.spaces
        ]
        [anat] = [plan for plan in plans if plan.kind == 'anat']
        [std] = [plan for plan in plans if plan.key == 'MNI152NLin6Asym:res-2']
        if ('fsnative', {}) in spaces:
            plans.append(
                SpacePlan('fsnative', {}, 'generate', 'surface', depends_on=(anat.key,)),
            )

        if cifti_density:
            plans = [
                dataclasses.replace(plan, target_image=str(templates['t1w']))
                if plan is std
                else plan
                for plan in plans
            ]
            fslr = SpacePlan(
                'fsLR',
                {'den': '32k'},
                'generate',
                'surface',
                internal=True,
                depends_on=(anat.key,),
            )
            cifti = SpacePlan(
                'fsLR',
                {'den': cifti_density},
                'generate',
                'cifti',
                depends_on=(fslr.key, std.key),
                template_files={
                    'dparc': {'L': 'L.dlabel.nii', 'R': 'R.dlabel.nii'},
                    'dseg': 'dseg.nii.gz',
                },
            )
            plans += [fslr, cifti]

        return RunPlan(spaces=tuple(plans), processing_key=run_plan.processing_key)

    def _fake_wf(kind, fields):
        def _init(**kwargs):
            calls[kind].append(kwargs)
            workflow = Workflow(name=kwargs.get('name') or f'fake_{kind}_{len(calls[kind])}_wf')
            workflow.__desc__ = f'Fake {kind} sampling. '
            inputnode = pe.Node(
                niu.IdentityInterface(fields=['bold_anat', 'bold_std']),
                name='inputnode',
            )
            outputnode = pe.Node(niu.IdentityInterface(fields=fields), name='outputnode')
            workflow.connect([(inputnode, outputnode, [('bold_anat', fields[0])])])
            return workflow

        return _init

    monkeypatch.setattr(planning, 'plan_run', _plan_run)
    monkeypatch.setattr(surfaces, 'init_bold_surface_wf', _fake_wf('surface', ['bold_gifti']))
    monkeypatch.setattr(
        surfaces,
        'init_bold_cifti_wf',
        _fake_wf('cifti', ['bold_cifti', 'cifti_metadata']),
    )
    return calls


@pytest.mark.parametrize('resample_slfo', [False, True])
def test_surface_outputs(surface_plans, monkeypatch, resample_slfo):
    """The denoised series is sampled onto surfaces and CIFTI grayordinates; so are the maps."""
    from fmripost_rapidtide.workflows.base import init_single_subject_wf

    with mock_config():
        _set_output_spaces('func fsnative')
        monkeypatch.setattr(config.workflow, 'cifti_output', '91k')
        monkeypatch.setattr(config.workflow, 'resample_slfo', resample_slfo)
        subject_wf = init_single_subject_wf('01')

    series = ['denoised', 'slfo'] if resample_slfo else ['denoised']
    # Each series once, and each map once (the delay and strength maps)
    assert len(surface_plans['surface']) == len(series) + 2
    assert len(surface_plans['cifti']) == len(series) + 2
    assert {call['repetition_time'] for call in surface_plans['cifti'][: len(series)]} == {2.0}

    denoise_wf = _denoise_wf(subject_wf)
    names = denoise_wf.list_node_names()
    # The volumes the surfaces and the CIFTI file are sampled from, not written
    for slug in ('T1w', 'MNI152NLin6Asym_res_2'):
        assert denoise_wf.get_node(f'warp_denoised_to_{slug}_wf') is not None
        assert denoise_wf.get_node(f'ds_denoised_bold_{slug}') is None
        assert denoise_wf.get_node(f'ds_delay_map_{slug}') is None
        assert denoise_wf.get_node(f'ds_strength_map_{slug}') is None

    assert not [name for name in names if 'fsLR_den_32k' in name]
    # The FC inflation confounds are not computed on the grid of the CIFTI atlas
    fc_warp = denoise_wf.get_node('warp_denoised_to_MNI152NLin6Asym_res_2_fcinflation_wf')
    assert ('outputnode.bold', 'inputnode.denoised_bold') in _edges(
        denoise_wf,
        fc_warp.name,
        'denoising_confounds_wf',
    )

    for bold_type in series:
        sink_name = 'ds_denoised_bold' if bold_type == 'denoised' else 'ds_slfo'
        assert (
            'outputnode.bold',
            'inputnode.bold_anat',
        ) in _edges(denoise_wf, f'warp_{bold_type}_to_T1w_wf', f'surf_{bold_type}_fsnative_wf')
        sink = denoise_wf.get_node(f'{sink_name}_fsnative')
        assert sink.inputs.hemi == ['L', 'R']
        assert sink.inputs.space == 'fsnative'
        assert sink.inputs.compress is not True
        assert ('outputnode.bold_gifti', 'in_file') in _edges(
            denoise_wf,
            f'surf_{bold_type}_fsnative_wf',
            f'{sink_name}_fsnative',
        )

        cifti_wf = f'cifti_{bold_type}_fsLR_den_91k_wf'
        assert ('outputnode.bold', 'inputnode.bold_std') in _edges(
            denoise_wf,
            f'warp_{bold_type}_to_MNI152NLin6Asym_res_2_wf',
            cifti_wf,
        )
        sink = denoise_wf.get_node(f'{sink_name}_fsLR_den_91k')
        assert sink.inputs.space == 'fsLR'
        assert sink.inputs.density == '91k'
        assert ('outputnode.cifti_metadata', 'metadata_file') in _edges(
            denoise_wf,
            cifti_wf,
            f'metadata_{sink_name}_fsLR_den_91k',
        )

    # The maps: linear onto surfaces, with the CIFTI file's metadata
    for map_name in ('delay_map', 'strength_map'):
        sink = denoise_wf.get_node(f'ds_{map_name}_fsnative')
        assert sink.inputs.hemi == ['L', 'R']
        assert sink.inputs.suffix == 'boldmap'
        assert denoise_wf.get_node(f'metadata_{map_name}_fsLR_den_91k') is not None

    assert denoise_wf.get_node('ds_delay_map_func') is None
    delay_wf = denoise_wf.get_node('delay_to_surfaces_wf')
    resample = delay_wf.get_node('resample_T1w_wf.resample')
    assert resample.inputs.order == 1

    desc = denoise_wf.__postdesc__
    assert 'sampled onto fsnative and fsLR (den-91k)' in desc
    if resample_slfo:
        assert 'the lagged sLFO regressor' in desc

    assert denoise_wf.get_node('ds_denoised_bold_func').inputs.desc == 'denoised'


@pytest.mark.parametrize('ignore', [[], ['goodvoxels']])
def test_ignore_goodvoxels(templates, monkeypatch, ignore):
    """--ignore goodvoxels reaches the plan of the output spaces."""
    from fmripost.utils import planning

    from fmripost_rapidtide.workflows.base import init_single_subject_wf

    plan_run = planning.plan_run
    ignored = []

    def _plan_run(*args, **kwargs):
        ignored.append(kwargs.get('ignore_goodvoxels', False))
        return plan_run(*args, **kwargs)

    monkeypatch.setattr(planning, 'plan_run', _plan_run)
    with mock_config():
        _set_output_spaces('func T1w')
        monkeypatch.setattr(config.workflow, 'ignore', ignore)
        init_single_subject_wf('01')

    # The processing space and the FC inflation space are volumes
    assert ignored == [False, bool(ignore), False]
