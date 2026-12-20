"""Tests for fmripost_rapidtide.workflows."""

import pytest

from fmripost_rapidtide import config
from fmripost_rapidtide.utils.docs import mock_config


def test_init_rapidtide_fit_wf(tmp_path_factory):
    from fmripost_rapidtide.workflows.rapidtide import init_rapidtide_fit_wf

    tempdir = tmp_path_factory.mktemp('test_init_rapidtide_fit_wf')

    with mock_config():
        config.execution.output_dir = tempdir / 'out'
        config.execution.work_dir = tempdir / 'work'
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

        wf = init_rapidtide_fit_wf(
            bold_file='sub-01_task-rest_bold.nii.gz',
            metadata={'RepetitionTime': 2.0},
            mem_gb={
                'filesize': 1,
                'resampled': 1,
                'largemem': 2,
            },
        )
        assert wf.name == 'rapidtide_task_rest_wf'


def test_cifti_output_needs_surfaces(monkeypatch):
    """``--cifti-output`` samples the denoised series from fMRIPrep's surfaces."""
    from fmripost_rapidtide.workflows.base import init_single_subject_wf

    with mock_config():
        monkeypatch.setattr(config.workflow, 'cifti_output', '91k')
        # The mock dataset has no surfaces
        with pytest.raises(ValueError, match='Cannot generate these output spaces'):
            init_single_subject_wf('01')


def test_prepare_run_options(monkeypatch):
    """``--force resample`` reaches planning, and the FC inflation space is collected."""
    from fmripost.utils import collect, planning

    from fmripost_rapidtide.utils.processing import FC_INFLATION_SPACE, REQUIRED_REFERENCES
    from fmripost_rapidtide.workflows.base import collect_bold_files, prepare_run

    calls = {}

    def _record(name, func):
        def wrapper(*args, **kwargs):
            # The first call to plan_run plans the series rapidtide runs on; the others
            # plan the output spaces and the FC inflation space
            calls.setdefault(name, kwargs)
            return func(*args, **kwargs)

        return wrapper

    monkeypatch.setattr(collect, 'collect_run', _record('collect_run', collect.collect_run))
    monkeypatch.setattr(planning, 'plan_run', _record('plan_run', planning.plan_run))

    # The FC inflation space needs only fMRIPrep's transforms, not its BOLD series
    assert REQUIRED_REFERENCES == ()
    with mock_config():
        bold_file = collect_bold_files('01')[0]
        run = prepare_run(bold_file)
        assert FC_INFLATION_SPACE in calls['collect_run']['references']
        assert calls['plan_run']['force_resample'] is False
        assert [space_plan.key for space_plan in run.plan.spaces] == ['func']
        # The output spaces and the FC inflation space are made from the BOLD reference
        assert [space_plan.key for space_plan in run.outputs.outputs] == [
            'MNI152NLin6Asym:res-2',
        ]
        assert run.fc_plan.key == 'MNI152NLin6Asym:res-2'
        assert run.fc_plan.source == 'input'

        # Without raw BOLD, forcing resampling cannot generate the BOLD reference series
        calls.clear()
        config.workflow.force = ['resample']
        try:
            with pytest.raises(ValueError, match='resampling was forced'):
                prepare_run(bold_file)
        finally:
            config.workflow.force = []

        assert calls['plan_run']['force_resample'] is True


@pytest.mark.parametrize(
    ('delay_space', 'expected'),
    [
        # Not an output space: its transforms are collected for the delay maps only
        ('MNI152NLin2009cAsym:res-2', ('MNI152NLin2009cAsym', {'res': '2'})),
        ('session', None),
        ('T1w', None),
    ],
)
def test_prepare_run_delay_space(monkeypatch, delay_space, expected):
    """The transforms to a template delay space are collected with --combine-delays."""
    from fmripost.utils import collect

    from fmripost_rapidtide.utils.processing import FC_INFLATION_SPACE
    from fmripost_rapidtide.workflows.base import collect_bold_files, prepare_run

    calls = {}

    def _record(*args, **kwargs):
        calls['references'] = kwargs['references']
        return original(*args, **kwargs)

    original = collect.collect_run
    monkeypatch.setattr(collect, 'collect_run', _record)

    with mock_config():
        bold_file = collect_bold_files('01')[0]
        for combine in (None, 'mean'):
            config.workflow.combine_delays = combine
            config.workflow.delay_space = delay_space
            try:
                prepare_run(bold_file)
            finally:
                config.workflow.combine_delays = None
                config.workflow.delay_space = None

            templates = [space for space, _ in calls['references']]
            assert FC_INFLATION_SPACE in calls['references']
            assert (expected in calls['references']) == bool(combine and expected)
            assert 'MNI152NLin2009cAsym' not in templates or bool(combine and expected)
