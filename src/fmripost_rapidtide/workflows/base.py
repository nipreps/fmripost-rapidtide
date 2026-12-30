# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright 2023 The NiPreps Developers <nipreps@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# We support and encourage derived works from this project, please read
# about our expectations at
#
#     https://www.nipreps.org/community/licensing/
#
"""
fMRIPost Rapidtide workflows
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autofunction:: init_fmripost_rapidtide_wf
.. autofunction:: init_single_subject_wf
.. autofunction:: init_fit_single_run_wf
.. autofunction:: init_denoise_single_run_wf

"""

import dataclasses
import sys
from copy import deepcopy
from pathlib import Path

import yaml
from fmripost.workflows.runs import estimate_datasink_mem_gb, output_shape
from nipype.pipeline import engine as pe
from packaging.version import Version

from fmripost_rapidtide import config
from fmripost_rapidtide.utils.processing import FC_INFLATION_SPACE
from fmripost_rapidtide.utils.utils import _get_wf_name, get_shm_jobs, list_to_str
from fmripost_rapidtide.workflows.runs import (
    bold_filters,
    clean_datasinks,
    collect_bold_files,
    get_nss,
    space_slug,
    warn_or_raise,
)

__all__ = ['bold_filters', 'clean_datasinks', 'collect_bold_files', 'get_nss']


def init_fmripost_rapidtide_wf():
    """Build *fMRIPost-rapidtide*'s pipeline.

    This workflow organizes the execution of fMRIPost-rapidtide,
    with a sub-workflow for each subject.

    Workflow Graph
        .. workflow::
            :graph2use: orig
            :simple_form: yes

            from fmripost_rapidtide.utils.docs import mock_config
            from fmripost_rapidtide.workflows.base import init_fmripost_rapidtide_wf

            with mock_config():
                wf = init_fmripost_rapidtide_wf()

    """
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    ver = Version(config.environment.version)

    fmripost_rapidtide_wf = Workflow(name=f'fmripost_rapidtide_{ver.major}_{ver.minor}_wf')
    fmripost_rapidtide_wf.base_dir = config.execution.work_dir

    for subject_id in config.execution.participant_label:
        single_subject_wf = init_single_subject_wf(subject_id)

        single_subject_wf.config['execution']['crashdump_dir'] = str(
            config.execution.output_dir / f'sub-{subject_id}' / 'log' / config.execution.run_uuid
        )
        for node in single_subject_wf._get_all_nodes():
            node.config = deepcopy(single_subject_wf.config)

        fmripost_rapidtide_wf.add_nodes([single_subject_wf])

        # Dump a copy of the config file into the log directory
        log_dir = (
            config.execution.output_dir / f'sub-{subject_id}' / 'log' / config.execution.run_uuid
        )
        log_dir.mkdir(exist_ok=True, parents=True)
        config.to_filename(log_dir / 'fmripost_rapidtide.toml')

    return fmripost_rapidtide_wf


def init_single_subject_wf(subject_id: str):
    """Organize the postprocessing pipeline for a single subject.

    It collects and reports information about the subject,
    and prepares sub-workflows to postprocess each BOLD series.

    Workflow Graph
        .. workflow::
            :graph2use: orig
            :simple_form: yes

            from fmripost_rapidtide.utils.docs import mock_config
            from fmripost_rapidtide.workflows.base import init_single_subject_wf

            with mock_config():
                wf = init_single_subject_wf('01')

    Parameters
    ----------
    subject_id : :obj:`str`
        Subject label for this single-subject workflow.

    Notes
    -----
    1.  Load fMRIPost-rapidtide config file.
    2.  List the BOLD runs (see :func:`collect_bold_files`).
        -   Two main possibilities:
            1.  bids_dir is a raw BIDS dataset and preprocessing derivatives
                are provided through ``--derivatives``.
            2.  bids_dir is an fMRIPrep derivatives dataset, with BOLD series in
                each run's BOLD reference space (fMRIPrep's ``func`` output space).
    3.  Loop over runs.
    4.  Collect each run's fMRIPrep derivatives with nipost
        (see :func:`~fmripost.utils.collect.collect_run`).
        -   Transforms to the output spaces
        -   Confounds file
        -   Rapidtide uses its own tissue masks, made from fMRIPrep's segmentation.
    5.  Collect the BOLD series in the run's BOLD reference space, or generate it from
        the raw BOLD series with nipost, replaying fMRIPrep's slice-timing and fieldmap
        corrections.
    6.  Warp the anatomical segmentation to the BOLD reference space.
    7.  Run rapidtide on the BOLD reference-space data.
    8.  With ``--combine-delays``, combine the delay maps of the runs in the delay space
        (``--delay-space``), and run rapidtide again on each run with its delays fixed
        to the combined map (see :func:`~.delays.init_combine_delays_wf`).
    9.  Denoise the BOLD series in the BOLD reference space, and resample the denoised
        series to the requested output spaces.
    10. Create reportlets.

    """
    from fmripost.utils.collect import drop_echo
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.bids import BIDSInfo
    from niworkflows.interfaces.nilearn import NILEARN_VERSION

    from fmripost_rapidtide.interfaces.bids import DerivativesDataSink
    from fmripost_rapidtide.interfaces.reportlets import AboutSummary, SubjectSummary
    from fmripost_rapidtide.workflows.rapidtide import init_rapidtide_fit_wf

    spaces = config.workflow.spaces

    workflow = Workflow(name=f'sub_{subject_id}_wf')
    workflow.__desc__ = f"""
Results included in this manuscript come from postprocessing
performed using *fMRIPost-rapidtide* {config.environment.version},
which is based on *Nipype* {config.environment.nipype_version}
(@nipype1; @nipype2; RRID:SCR_002502).

"""
    workflow.__postdesc__ = f"""

Many internal operations of *fMRIPost-rapidtide* use
*Nilearn* {NILEARN_VERSION} [@nilearn, RRID:SCR_001362].
For more details of the pipeline, see [the section corresponding
to workflows in *fMRIPost-rapidtide*'s documentation]\
(https://fmripost_rapidtide.readthedocs.io/en/latest/workflows.html \
"FMRIPrep's documentation").


### Copyright Waiver

The above boilerplate text was automatically generated by fMRIPost-rapidtide
with the express intention that users should copy and paste this
text into their manuscripts *unchanged*.
It is released under the [CC0]\
(https://creativecommons.org/publicdomain/zero/1.0/) license.

### References

"""
    bold_files = collect_bold_files(subject_id)

    # Make sure we always go through these two checks
    if not bold_files:
        task_id = config.execution.task_id
        sessions = config.execution.session_label
        echo_idx = config.execution.echo_idx
        raise RuntimeError(
            f'No BOLD images found for participant {subject_id}, '
            f'session {", ".join(sessions) if sessions else "<all>"}, '
            f'task {task_id if task_id else "<all>"} and '
            f'echo {"<all>" if echo_idx is None else echo_idx}. '
            'All workflows require BOLD images. '
            f'Please check your BIDS filters: {config.execution.bids_filters}.'
        )

    config.loggers.workflow.info(
        f'Collected BOLD runs:\n{yaml.dump(bold_files, default_flow_style=False, indent=4)}',
    )

    bids_info = pe.Node(
        BIDSInfo(
            bids_dir=config.execution.bids_dir,
            bids_validate=False,
            in_file=bold_files[0],
        ),
        name='bids_info',
    )

    summary = pe.Node(
        SubjectSummary(
            bold=bold_files,
            std_spaces=spaces.get_spaces(nonstandard=False),
            nstd_spaces=spaces.get_spaces(standard=False),
        ),
        name='summary',
        run_without_submitting=True,
    )
    workflow.connect([(bids_info, summary, [('subject', 'subject_id')])])

    about = pe.Node(
        AboutSummary(version=config.environment.version, command=' '.join(sys.argv)),
        name='about',
        run_without_submitting=True,
    )

    ds_report_summary = pe.Node(
        DerivativesDataSink(
            source_file=drop_echo(bold_files[0]),
            base_directory=config.execution.output_dir,
            desc='summary',
            datatype='figures',
        ),
        name='ds_report_summary',
        mem_gb=estimate_datasink_mem_gb(),
    )
    workflow.connect([(summary, ds_report_summary, [('out_report', 'in_file')])])

    ds_report_about = pe.Node(
        DerivativesDataSink(
            source_file=drop_echo(bold_files[0]),
            base_directory=config.execution.output_dir,
            desc='about',
            datatype='figures',
        ),
        name='ds_report_about',
        mem_gb=estimate_datasink_mem_gb(),
    )
    workflow.connect([(about, ds_report_about, [('out_report', 'in_file')])])

    # Append the functional section to the existing anatomical excerpt
    # That way we do not need to stream down the number of bold datasets
    func_pre_desc = f"""
Functional data postprocessing

: For each of the {len(bold_files)} BOLD runs found per subject
(across all tasks and sessions), the following postprocessing was performed.
"""
    workflow.__desc__ += func_pre_desc

    runs = [prepare_run(bold_file) for bold_file in bold_files]
    combined = set()
    groups = []
    method = config.workflow.combine_delays
    if method:
        from fmripost_rapidtide.utils.delays import (
            DEFAULT_DELAY_SPACE,
            parse_delay_space,
            plan_delay_groups,
        )

        space, spec = parse_delay_space(config.workflow.delay_space or DEFAULT_DELAY_SPACE)
        for group in plan_delay_groups(runs, space, spec):
            if len(group.runs) < 2:
                warn_or_raise(
                    f'--combine-delays: {Path(group.runs[0].bold_file).name} is the only run '
                    f'that shares {Path(group.key).name}, so its own delay map is used.'
                )
                continue

            groups.append(group)
            combined.update(run.bold_file for run in group.runs)

    fits = {}
    for run in runs:
        is_combined = run.bold_file in combined
        fit_single_run_wf = init_fit_single_run_wf(
            run=run,
            stage='initial' if is_combined else 'single',
        )
        denoise_single_run_wf = init_denoise_single_run_wf(run=run, fixed_delays=is_combined)
        fits[run.bold_file] = (fit_single_run_wf, denoise_single_run_wf)

        workflow.connect([
            (fit_single_run_wf, denoise_single_run_wf, [
                ('outputnode.bold_native', 'inputnode.bold'),
                ('outputnode.bold_mask_native', 'inputnode.bold_mask'),
            ]),
        ])  # fmt:skip
        if is_combined:
            continue

        # Denoise the BOLD data using the run-wise delay map
        workflow.connect([
            (fit_single_run_wf, denoise_single_run_wf, [
                ('outputnode.rapidtide_root', 'inputnode.rapidtide_root'),
                ('outputnode.lagtcgenerator', 'inputnode.lagtcgenerator'),
                ('outputnode.valid_mask', 'inputnode.valid_mask'),
                ('outputnode.runoptions', 'inputnode.runoptions'),
                ('outputnode.timeseries', 'inputnode.timeseries'),
                ('outputnode.delay_map', 'inputnode.delay_map'),
                ('outputnode.strength_map', 'inputnode.strength_map'),
            ]),
        ])  # fmt:skip

    for i_group, group in enumerate(groups):
        from fmripost_rapidtide.workflows.delays import init_combine_delays_wf

        combine_wf = init_combine_delays_wf(
            group=group,
            space=space,
            spec=spec,
            method=method,
            name=f'combine_delays_{i_group}_wf',
        )
        for i_run, run in enumerate(group.runs):
            fit_single_run_wf, denoise_single_run_wf = fits[run.bold_file]
            refit_wf = init_rapidtide_fit_wf(
                bold_file=run.name_source,
                metadata=run.metadata,
                mem_gb=run.mem_gb,
                stage='combined',
            )
            refit_wf.inputs.inputnode.boldref = run.run_inputs.boldrefs['run']
            refit_wf.inputs.inputnode.confounds = run.run_inputs.confounds
            refit_wf.inputs.inputnode.skip_vols = run.skip_vols
            clean_datasinks(refit_wf, source_file=run.name_source)

            if method == 'weighted-mean':
                workflow.connect([
                    (fit_single_run_wf, combine_wf, [
                        ('outputnode.strength_map', f'inputnode.strength_map_{i_run}'),
                    ]),
                ])  # fmt:skip

            # Denoise the BOLD data using the combined delay map
            workflow.connect([
                (fit_single_run_wf, combine_wf, [
                    ('outputnode.delay_map', f'inputnode.delay_map_{i_run}'),
                    ('outputnode.valid_mask', f'inputnode.valid_mask_{i_run}'),
                ]),
                (fit_single_run_wf, refit_wf, [
                    ('outputnode.bold_native', 'inputnode.bold'),
                    ('outputnode.bold_mask_native', 'inputnode.bold_mask'),
                    ('outputnode.dseg_native', 'inputnode.dseg'),
                ]),
                (combine_wf, refit_wf, [
                    (f'outputnode.delay_map_{i_run}', 'inputnode.initial_delay'),
                ]),
                (refit_wf, denoise_single_run_wf, [
                    ('outputnode.rapidtide_root', 'inputnode.rapidtide_root'),
                    ('outputnode.lagtcgenerator', 'inputnode.lagtcgenerator'),
                    ('outputnode.valid_mask', 'inputnode.valid_mask'),
                    ('outputnode.runoptions', 'inputnode.runoptions'),
                    ('outputnode.timeseries', 'inputnode.timeseries'),
                    ('outputnode.delay_map', 'inputnode.delay_map'),
                    ('outputnode.strength_map', 'inputnode.strength_map'),
                ]),
            ])  # fmt:skip

    return clean_datasinks(workflow)


@dataclasses.dataclass(frozen=True)
class RunSetup:
    """What the workflows of one BOLD run are built from (see :func:`prepare_run`)."""

    #: The file that identifies the run: raw BOLD (the first echo of a multi-echo run),
    #: or preprocessed BOLD in derivatives-only mode
    bold_file: str
    #: Name source of the run's outputs, without the ``echo`` entity
    name_source: str
    #: Metadata of ``bold_file``
    metadata: dict
    #: Memory estimates of ``bold_file`` (see ``utils.misc.estimate_bold_mem_usage``)
    mem_gb: dict
    #: fMRIPrep derivatives datasets the run's inputs come from
    fmriprep_dirs: tuple
    #: The run's collected derivatives
    run_inputs: object
    #: How the BOLD series rapidtide runs on is obtained
    plan: object
    #: Plans of the output spaces the denoised series is resampled to (a
    #: :class:`~fmripost.utils.planning.RunPlan`, see :func:`plan_outputs`)
    outputs: object
    #: Plan of the space the FC inflation confounds are computed in
    fc_plan: object
    #: Number of volumes of the BOLD series
    n_volumes: int
    #: Number of initial volumes rapidtide skips
    skip_vols: int


def prepare_run(bold_file: str) -> RunSetup:
    """Collect a run's fMRIPrep derivatives and decide how to obtain its inputs.

    Raises
    ------
    ValueError
        If fMRIPrep wrote no confounds for the run (rapidtide needs its motion
        parameters), or if a derivative needed by rapidtide or by an output space
        is missing.

    """
    from fmripost.utils.collect import collect_run, drop_echo, run_echoes
    from fmripost.utils.misc import estimate_bold_mem_usage
    from fmripost.utils.planning import get_output_spaces, plan_run

    from fmripost_rapidtide.utils.delays import delay_references
    from fmripost_rapidtide.utils.processing import PROCESSING_SPACE, REQUIRED_REFERENCES
    from fmripost_rapidtide.workflows.runs import fmriprep_dirs as find_fmriprep_dirs
    from fmripost_rapidtide.workflows.runs import log_run_inputs

    output_spaces = get_output_spaces(config.workflow.spaces, allow_surfaces=True)
    cifti_density = config.workflow.cifti_output or None

    # Outputs of a multi-echo run describe the combined series, which has no echo
    # entity, unless one echo is processed on its own (--echo-idx)
    echo_idx = config.execution.echo_idx
    name_source = drop_echo(bold_file) if echo_idx is None else str(bold_file)
    multi_echo = (
        echo_idx is None and bool(config.execution.derivatives) and len(run_echoes(bold_file)) > 1
    )

    metadata = config.execution.layout.get_metadata(bold_file)
    n_volumes, mem_gb = estimate_bold_mem_usage(bold_file)

    fmriprep_dirs = tuple(find_fmriprep_dirs())

    # The FC inflation confounds, and the delay maps combined in a template, need the
    # transforms to their space, whether or not it is an output space
    run_inputs = collect_run(
        bold_file,
        fmriprep_dirs=fmriprep_dirs,
        processing_space=PROCESSING_SPACE,
        required_references=REQUIRED_REFERENCES,
        references=[*output_spaces, FC_INFLATION_SPACE, *delay_references()],
        cifti_density=cifti_density,
        filters=config.execution.bids_filters,
        echo_idx=echo_idx,
    )
    log_run_inputs(run_inputs)

    run_name = Path(bold_file).name
    if not run_inputs.confounds:
        raise ValueError(
            f'fMRIPrep wrote no confounds for {run_name}. '
            "Rapidtide needs fMRIPrep's motion parameters."
        )

    if config.workflow.dummy_scans is not None:
        skip_vols = config.workflow.dummy_scans
    else:
        skip_vols = get_nss(run_inputs.confounds)

    # The BOLD series rapidtide runs on (in the run's BOLD reference): collect fMRIPrep's,
    # or generate it from the raw data
    plan = plan_run(
        run_inputs,
        [],
        processing_space=PROCESSING_SPACE,
        required_references=REQUIRED_REFERENCES,
        has_raw_bold=bool(config.execution.derivatives),
        multi_echo=multi_echo,
        force_resample='resample' in (config.workflow.force or ()),
    )

    missing = missing_for_rapidtide(run_inputs)
    if missing:
        raise ValueError(f'Cannot run rapidtide on {run_name}: missing {", ".join(missing)}.')

    outputs = plan_outputs(
        run_inputs,
        output_spaces,
        cifti_density=cifti_density,
        ignore_goodvoxels='goodvoxels' in (config.workflow.ignore or ()),
    )
    try:
        [fc_plan] = plan_outputs(run_inputs, [FC_INFLATION_SPACE]).outputs
    except ValueError as error:
        raise ValueError(
            f'Cannot run rapidtide on {run_name}: the FC inflation confounds are computed '
            f'in {FC_INFLATION_SPACE[0]}. {error}'
        ) from error

    return RunSetup(
        bold_file=bold_file,
        name_source=name_source,
        metadata=metadata,
        mem_gb=mem_gb,
        fmriprep_dirs=fmriprep_dirs,
        run_inputs=run_inputs,
        plan=plan,
        outputs=outputs,
        fc_plan=fc_plan,
        n_volumes=n_volumes,
        skip_vols=skip_vols,
    )


def missing_for_rapidtide(run_inputs) -> list[str]:
    """List what rapidtide needs that fMRIPrep did not write for a run.

    The anatomical segmentation is warped to the run's BOLD reference, to make
    rapidtide's tissue masks. What the FC inflation confounds need (in
    MNI152NLin6Asym, 2 mm) is checked when they are planned (see :func:`prepare_run`).
    """
    required = [
        ('anatomical segmentation', run_inputs.anat.get('dseg')),
        ('coregistration transforms', run_inputs.coreg_chain),
        ('coregistration BOLD reference', run_inputs.boldrefs.get('run')),
    ]
    return [name for name, value in required if not value]


def plan_outputs(
    run_inputs,
    output_spaces,
    *,
    cifti_density: str | None = None,
    ignore_goodvoxels: bool = False,
):
    """Plan how the denoised series of a run is written in each output space.

    Rapidtide denoises the series in the run's BOLD reference, so every output space
    is planned as made from it (:func:`~fmripost.utils.planning.plan_run` with
    ``from_boldref=True``): the denoised series is written as is in ``func``, resampled
    to volumes with fMRIPrep's coregistration and a chain of anatomical transforms
    (fMRIPrep's and TemplateFlow's), and sampled onto surfaces and CIFTI grayordinates
    from the series resampled to the anatomical reference (and MNI152NLin6Asym), as
    fMRIPrep samples its own. The volumes that only surfaces and CIFTI files need are
    internal plans.

    Parameters
    ----------
    run_inputs : :class:`~fmripost.utils.collect.RunInputs`
        The run's collected derivatives.
    output_spaces : :obj:`list` of :obj:`tuple`
        The output spaces, as ``(space, spec)`` pairs.
    cifti_density : :obj:`str` or :obj:`None`
        The grayordinate density of the CIFTI output (``--cifti-output``), if any.
    ignore_goodvoxels : :obj:`bool`
        Sample onto surfaces without fMRIPrep's good-voxels mask (``--ignore goodvoxels``).

    Returns
    -------
    :class:`~fmripost.utils.planning.RunPlan`

    Raises
    ------
    ValueError
        If any output space misses a derivative it needs. The message lists every
        such space and what it misses.

    """
    from fmripost.utils.planning import plan_run

    return plan_run(
        run_inputs,
        output_spaces,
        processing_space=('func', {}),
        required_references=(),
        has_raw_bold=False,
        multi_echo=False,
        from_boldref=True,
        ignore_goodvoxels=ignore_goodvoxels,
        cifti_density=cifti_density,
    )


def series_kind(plan) -> str:
    """Return the kind of a space's series: ``'volume'``, ``'surface'`` or ``'cifti'``.

    Examples
    --------
    >>> from fmripost.utils.planning import SpacePlan
    >>> series_kind(SpacePlan('fsnative', {}, 'generate', 'surface'))
    'surface'
    >>> series_kind(SpacePlan('fsLR', {'den': '91k'}, 'generate', 'cifti'))
    'cifti'
    >>> series_kind(SpacePlan('T1w', {}, 'generate', 'anat'))
    'volume'

    """
    return plan.kind if plan.kind in ('surface', 'cifti') else 'volume'


def _series_volumes(run_plan) -> set[str]:
    """Keys of the volumes the denoised series is resampled to.

    These are the volumetric output spaces other than ``func``, and the volumes that
    the surfaces and CIFTI files are sampled from.
    """
    plans = {plan.key: plan for plan in run_plan.spaces}
    needed = set()
    for plan in run_plan.outputs:
        if plan.kind == 'surface':
            needed.update(plan.depends_on)
        elif plan.kind == 'cifti':
            surface_key, volume_key = plan.depends_on
            needed.update(plans[surface_key].depends_on)
            needed.add(volume_key)
        elif plan.kind != 'func':
            needed.add(plan.key)

    return needed


def _map_plan(run_plan, kinds=('volume', 'surface', 'cifti')):
    """A run plan whose outputs are the output spaces of the given kinds, but ``func``."""
    from fmripost.utils.planning import RunPlan

    return RunPlan(
        spaces=tuple(
            dataclasses.replace(
                plan,
                internal=plan.internal or plan.kind == 'func' or series_kind(plan) not in kinds,
            )
            for plan in run_plan.spaces
        ),
        processing_key=run_plan.processing_key,
    )


def init_fit_single_run_wf(*, run: RunSetup, stage: str = 'single'):
    """Set up a single-run workflow for fMRIPost-rapidtide.

    For a multi-echo run in raw+derivatives mode, ``run.bold_file`` is the raw first
    echo. It provides the raw metadata, while the run is processed as fMRIPrep's
    optimally combined series, and its outputs and workflows are named without the
    ``echo`` entity.

    ``stage`` is passed to :func:`~.rapidtide.init_rapidtide_fit_wf`: ``initial`` when
    the run's delay map is to be combined with those of other runs.
    """
    from fmripost.interfaces.nipost import NiPostResampleImage
    from nipype.interfaces import utility as niu
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    from fmripost_rapidtide.workflows.rapidtide import init_rapidtide_fit_wf
    from fmripost_rapidtide.workflows.runs import init_space_buffers

    run_inputs = run.run_inputs

    workflow = Workflow(name=_get_wf_name(run.name_source, 'single_run'))
    workflow.__desc__ = ''

    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'bold_native',
                'bold_mask_native',
                'dseg_native',
                'rapidtide_root',
                'delay_map',
                'strength_map',
                'lagtcgenerator',
                'valid_mask',
                'runoptions',
                'timeseries',
            ],
        ),
        name='outputnode',
    )

    buffers, _ = init_space_buffers(
        workflow,
        plan=run.plan,
        bold_file=run.bold_file,
        metadata=run.metadata,
        run_inputs=run_inputs,
        fmriprep_dirs=run.fmriprep_dirs,
        omp_nthreads=config.nipype.omp_nthreads,
    )
    boldref_buffer = buffers[run.plan.processing.key]

    # Warp the dseg from anatomical space to boldref space
    dseg_to_boldref = pe.Node(
        NiPostResampleImage(
            in_file=run_inputs.anat['dseg'],
            target_ref=run_inputs.boldrefs['run'],
            transforms=list(reversed(run_inputs.coreg_chain)),
            inverse=[True],
            order=0,
        ),
        name='dseg_to_boldref',
        mem_gb=run.mem_gb['filesize'],
    )

    workflow.connect([
        (boldref_buffer, outputnode, [
            ('bold', 'bold_native'),
            ('bold_mask', 'bold_mask_native'),
        ]),
        (dseg_to_boldref, outputnode, [('out_file', 'dseg_native')]),
    ])  # fmt:skip

    # Run rapidtide
    rapidtide_wf = init_rapidtide_fit_wf(
        bold_file=run.name_source,
        metadata=run.metadata,
        mem_gb=run.mem_gb,
        stage=stage,
    )
    rapidtide_wf.inputs.inputnode.boldref = run_inputs.boldrefs['run']
    rapidtide_wf.inputs.inputnode.confounds = run_inputs.confounds
    rapidtide_wf.inputs.inputnode.skip_vols = run.skip_vols

    workflow.connect([
        (dseg_to_boldref, rapidtide_wf, [('out_file', 'inputnode.dseg')]),
        (boldref_buffer, rapidtide_wf, [
            ('bold', 'inputnode.bold'),
            ('bold_mask', 'inputnode.bold_mask'),
        ]),
        (rapidtide_wf, outputnode, [
            ('outputnode.rapidtide_root', 'rapidtide_root'),
            ('outputnode.delay_map', 'delay_map'),
            ('outputnode.strength_map', 'strength_map'),
            ('outputnode.lagtcgenerator', 'lagtcgenerator'),
            ('outputnode.valid_mask', 'valid_mask'),
            ('outputnode.runoptions', 'runoptions'),
            ('outputnode.timeseries', 'timeseries'),
        ]),
    ])  # fmt:skip

    return clean_datasinks(workflow, source_file=run.name_source)


def init_denoise_single_run_wf(*, run: RunSetup, fixed_delays: bool = False):
    """Denoise a single run using rapidtide.

    The BOLD series is denoised in the run's BOLD reference, where rapidtide's delay
    map was estimated. The denoised series is then resampled to each volumetric output
    space, and sampled onto each surface space and CIFTI grayordinates (see
    :func:`plan_outputs`). The delay and strength maps are written in each output space.

    Parameters
    ----------
    run
        The run's setup (see :func:`prepare_run`).
    fixed_delays
        Denoise with the delay map as it is, without retroregress's refinement of the
        delays (for a delay map combined across runs, ``--combine-delays``).

    Inputs
    ------
    bold
    bold_mask
    rapidtide_root
    lagtcgenerator
    delay_map
    strength_map
    valid_mask
    runoptions
    """
    import nibabel as nb
    from fmripost.workflows.maps import init_map_to_spaces_wf
    from fmripost.workflows.resampling import get_target_grid
    from fmripost.workflows.surfaces import init_bold_cifti_wf, init_bold_surface_wf
    from nipype.interfaces import utility as niu
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    from fmripost_rapidtide.interfaces.bids import DerivativesDataSink
    from fmripost_rapidtide.interfaces.confounds import RapidtideConfounds
    from fmripost_rapidtide.interfaces.rapidtide import RetroRegress
    from fmripost_rapidtide.utils.utils import load_json
    from fmripost_rapidtide.workflows.confounds import (
        init_carpetplot_wf,
        init_denoising_confounds_wf,
    )
    from fmripost_rapidtide.workflows.outputs import init_rapidtide_map_reporting_wf
    from fmripost_rapidtide.workflows.rapidtide import (
        _passband,
        describe_denoising,
        init_rapidtide_confounds_wf,
    )

    run_inputs = run.run_inputs
    mem_gb = run.mem_gb

    workflow = Workflow(name=_get_wf_name(run.name_source, 'rapidtide_denoise'))
    workflow.__postdesc__ = describe_denoising()

    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'bold',
                'bold_mask',
                'rapidtide_root',
                'lagtcgenerator',
                'delay_map',
                'strength_map',
                'skip_vols',
                'valid_mask',
                'runoptions',
                'timeseries',
            ],
        ),
        name='inputnode',
    )
    inputnode.inputs.skip_vols = run.skip_vols

    denoise_bold = pe.Node(
        RetroRegress(
            regressderivs=config.workflow.regressderivs or 0,
            nprocs=config.nipype.omp_nthreads,
            shm_jobs=get_shm_jobs(),
            norefinedelay=fixed_delays,
        ),
        name='denoise_bold',
        n_procs=config.nipype.omp_nthreads,
    )
    workflow.connect([
        (inputnode, denoise_bold, [
            ('bold', 'in_file'),
            ('rapidtide_root', 'datafileroot'),
        ]),
    ])  # fmt:skip

    # Where denoising removed signal, over the BOLD reference
    passband = _passband()
    band = f'{passband[0]:g}-{passband[1]:g} Hz' if passband else 'in-band'
    # A few voxels have extreme values in both maps, so their color scales are limited
    # to the 98th percentile of the absolute values
    denoising_maps = {
        'variancechange': [
            'lfovariancechange',
            'RdBu_r',
            f'Change in {band} variance (%)',
            False,
        ],
        'r2map': ['lfor2', 'hot', 'Variance explained by the sLFO (R\u00b2)', True],
    }
    for output, (metric, cmap, xlabel, nonnegative) in denoising_maps.items():
        map_report_wf = init_rapidtide_map_reporting_wf(
            title=xlabel,
            metric=metric,
            cmap=cmap,
            xlabel=xlabel,
            vmax_percentile=98,
            nonnegative=nonnegative,
            name=f'{output}_report_wf',
        )
        map_report_wf.inputs.inputnode.boldref = run_inputs.boldrefs['run']
        workflow.connect([
            (inputnode, map_report_wf, [('valid_mask', 'inputnode.mask')]),
            (denoise_bold, map_report_wf, [(output, 'inputnode.in_file')]),
        ])  # fmt:skip

    # rapidtide's per-volume time series, in one confounds file
    collect_timeseries = pe.Node(
        niu.Function(function=_flatten_timeseries),
        name='collect_timeseries',
        run_without_submitting=True,
    )
    rapidtide_confounds = pe.Node(
        RapidtideConfounds(
            n_volumes=run.n_volumes,
            repetition_time=run.metadata['RepetitionTime'],
        ),
        name='rapidtide_confounds',
    )
    ds_confounds = pe.Node(
        DerivativesDataSink(desc='confounds', suffix='timeseries', extension='.tsv'),
        name='ds_confounds',
        mem_gb=estimate_datasink_mem_gb(),
    )
    workflow.connect([
        (inputnode, collect_timeseries, [('timeseries', 'fit_timeseries')]),
        (denoise_bold, collect_timeseries, [
            ('regionalpostfilter', 'regionalpostfilter'),
            ('regionalpostfilter_json', 'regionalpostfilter_json'),
            ('noiseremoved', 'noiseremoved'),
            ('noiseremoved_json', 'noiseremoved_json'),
        ]),
        (collect_timeseries, rapidtide_confounds, [('out', 'in_files')]),
        (rapidtide_confounds, ds_confounds, [
            ('confounds_file', 'in_file'),
            ('confounds_metadata', 'meta_dict'),
        ]),
    ])  # fmt:skip

    # The voxelwise lagged sLFO regressor, written in the BOLD reference space
    rapidtide_confounds_wf = init_rapidtide_confounds_wf(
        bold_file=run.name_source,
        metadata={},
        mem_gb=mem_gb,
        bold_shape=(*nb.load(run_inputs.boldrefs['run']).shape[:3], run.n_volumes),
    )
    workflow.connect([
        (inputnode, rapidtide_confounds_wf, [
            ('bold', 'inputnode.bold'),
            ('bold_mask', 'inputnode.bold_mask'),
            # Rapidtide outputs
            ('lagtcgenerator', 'inputnode.lagtcgenerator'),
            ('delay_map', 'inputnode.delay_map'),
            ('valid_mask', 'inputnode.valid_mask'),
            ('skip_vols', 'inputnode.skip_vols'),
        ]),
    ])  # fmt:skip

    def _warp(bold_type, space_plan, name=None):
        """Resample a series in the BOLD reference and the brain mask to a volume.

        ``bold_type`` is ``'preprocessed'``, ``'denoised'`` (resampled with the delay
        map) or ``'slfo'`` (the voxelwise lagged sLFO regressor).
        """
        maps = ('delay_map',) if bold_type == 'denoised' else ()
        warp_wf = init_warp_boldref_series_wf(
            run_inputs=run_inputs,
            plan=space_plan,
            target=get_target_grid(space_plan, run_inputs),
            n_volumes=run.n_volumes,
            maps=maps,
            name=name or f'warp_{bold_type}_to_{space_slug(space_plan)}_wf',
        )
        workflow.connect([
            (inputnode, warp_wf, [
                ('bold_mask', 'inputnode.bold_mask'),
                *[(map_name, f'inputnode.{map_name}') for map_name in maps],
            ]),
        ])  # fmt:skip
        if bold_type == 'preprocessed':
            workflow.connect([(inputnode, warp_wf, [('bold', 'inputnode.bold')])])
        elif bold_type == 'slfo':
            workflow.connect([
                (rapidtide_confounds_wf, warp_wf, [('outputnode.slfo', 'inputnode.bold')]),
            ])  # fmt:skip
        else:
            workflow.connect([(denoise_bold, warp_wf, [('denoised', 'inputnode.bold')])])

        return warp_wf

    def _sink(space_plan, name, n_volumes=1, **entities):
        """A datasink for an output space: one per hemisphere of a surface space.

        ``n_volumes`` is that of a series, to estimate the memory writing it out needs.
        """
        kind = series_kind(space_plan)
        mem_gb = estimate_datasink_mem_gb(output_shape(space_plan, run_inputs, n_volumes))
        if kind == 'volume':
            # GIFTI and CIFTI files keep their extensions
            entities['compress'] = True

        interface = DerivativesDataSink(**entities, **space_plan.entities)
        if kind != 'surface':
            return pe.Node(interface, name=name, mem_gb=mem_gb)

        sink = pe.MapNode(
            interface,
            iterfield=['in_file', 'hemi'],
            name=name,
            mem_gb=mem_gb,
        )
        sink.inputs.hemi = ['L', 'R']
        return sink

    def _with_cifti_metadata(source, field, sink, cifti_source, cifti_field, name):
        """Write the sidecar of a CIFTI file: ``field``'s metadata and its grayordinates'."""
        merge = pe.Node(
            niu.Function(function=_merge_metadata, output_names=['metadata']),
            name=name,
            run_without_submitting=True,
        )
        workflow.connect([
            (source, merge, [(field, 'metadata')]),
            (cifti_source, merge, [(cifti_field, 'metadata_file')]),
            (merge, sink, [('metadata', 'meta_dict')]),
        ])  # fmt:skip

    # Write the denoised series (and, with --resample-slfo, the lagged sLFO regressor)
    # in each output space. Denoising was done in the run's BOLD reference, so the
    # series are resampled with the coregistration and anatomical transforms only, and
    # sampled from the anatomical (and MNI152NLin6Asym) volumes onto surfaces and CIFTI
    # grayordinates.
    run_plan = run.outputs
    plans = {space_plan.key: space_plan for space_plan in run_plan.spaces}
    series_volumes = _series_volumes(run_plan)
    series = {'denoised': (denoise_bold, 'denoised_json', load_json)}
    if config.workflow.resample_slfo:
        series['slfo'] = (rapidtide_confounds_wf, 'outputnode.slfo_json', load_json)

    series_entities = {'denoised': {'desc': 'denoised'}, 'slfo': {'desc': 'sLFO'}}
    warps = {bold_type: {} for bold_type in series}
    for space_plan in run_plan.topological():
        slug = space_slug(space_plan)
        kind = series_kind(space_plan)
        if space_plan.kind == 'func':
            if not space_plan.internal:
                # The lagged sLFO regressor is already written in this space
                ds_denoised_bold = _sink(
                    space_plan,
                    f'ds_denoised_bold_{slug}',
                    n_volumes=run.n_volumes,
                    desc='denoised',
                    suffix='bold',
                )
                workflow.connect([
                    (denoise_bold, ds_denoised_bold, [
                        ('denoised', 'in_file'),
                        (('denoised_json', load_json), 'meta_dict'),
                    ]),
                ])  # fmt:skip

            continue

        if kind == 'volume':
            if space_plan.key not in series_volumes:
                continue

            for bold_type in series:
                warps[bold_type][space_plan.key] = _warp(bold_type, space_plan)

            if space_plan.internal:
                continue

            ds_delay_map = _sink(
                space_plan,
                f'ds_delay_map_{slug}',
                desc='delay',
                suffix='boldmap',
            )
            workflow.connect([
                (warps['denoised'][space_plan.key], ds_delay_map, [
                    ('outputnode.delay_map', 'in_file'),
                ]),
                (inputnode, ds_delay_map, [(('delay_map', _sidecar), 'meta_dict')]),
            ])  # fmt:skip
        elif space_plan.internal:
            # A surface that only a CIFTI file is sampled from
            continue

        for bold_type, (source, field, read) in series.items():
            name = 'ds_denoised_bold' if bold_type == 'denoised' else 'ds_slfo'
            sink = _sink(
                space_plan,
                f'{name}_{slug}',
                n_volumes=run.n_volumes,
                suffix='bold',
                **series_entities[bold_type],
            )
            if kind == 'volume':
                sampled, sampled_field = warps[bold_type][space_plan.key], 'outputnode.bold'
            elif kind == 'surface':
                [anat_key] = space_plan.depends_on
                sampled = init_bold_surface_wf(
                    plan=space_plan,
                    run_inputs=run_inputs,
                    omp_nthreads=config.nipype.omp_nthreads,
                    mem_gb=mem_gb['resampled'],
                    name=f'surf_{bold_type}_{slug}_wf',
                    data=SERIES_NAMES[bold_type],
                )
                sampled_field = 'outputnode.bold_gifti'
                workflow.connect([
                    (warps[bold_type][anat_key], sampled, [
                        ('outputnode.bold', 'inputnode.bold_anat'),
                    ]),
                ])  # fmt:skip
            else:
                surface_key, volume_key = space_plan.depends_on
                surface_plan = plans[surface_key]
                [anat_key] = surface_plan.depends_on
                sampled = init_bold_cifti_wf(
                    plan=space_plan,
                    surface_plan=surface_plan,
                    run_inputs=run_inputs,
                    repetition_time=run.metadata['RepetitionTime'],
                    omp_nthreads=config.nipype.omp_nthreads,
                    mem_gb=mem_gb['resampled'],
                    name=f'cifti_{bold_type}_{slug}_wf',
                    data=SERIES_NAMES[bold_type],
                )
                sampled_field = 'outputnode.bold_cifti'
                workflow.connect([
                    (warps[bold_type][anat_key], sampled, [
                        ('outputnode.bold', 'inputnode.bold_anat'),
                    ]),
                    (warps[bold_type][volume_key], sampled, [
                        ('outputnode.bold', 'inputnode.bold_std'),
                    ]),
                ])  # fmt:skip

            if kind != 'volume':
                # The methods are in fMRIPost-rapidtide's own description
                sampled.__desc__ = None

            workflow.connect([(sampled, sink, [(sampled_field, 'in_file')])])
            if kind == 'cifti':
                _with_cifti_metadata(
                    source,
                    (field, read),
                    sink,
                    sampled,
                    'outputnode.cifti_metadata',
                    name=f'metadata_{name}_{slug}',
                )
            else:
                workflow.connect([(source, sink, [((field, read), 'meta_dict')])])

    # rapidtide's maps in the output spaces: the delay map is resampled to volumes with
    # nearest-neighbor interpolation (above), so that voxels where the fit failed do not
    # blend into fitted ones, and sampled onto surfaces linearly; the strength map is
    # resampled linearly to every output space
    map_wfs = {}
    surface_outputs = [
        space_plan for space_plan in run_plan.outputs if series_kind(space_plan) != 'volume'
    ]
    if surface_outputs:
        map_wfs['delay_map'] = init_map_to_spaces_wf(
            run_plan=_map_plan(run_plan, kinds=('surface', 'cifti')),
            run_inputs=run_inputs,
            order=1,
            output_dtype='float32',
            data='delay map',
            omp_nthreads=config.nipype.omp_nthreads,
            name='delay_to_surfaces_wf',
        )

    if any(space_plan.kind != 'func' for space_plan in run_plan.outputs):
        map_wfs['strength_map'] = init_map_to_spaces_wf(
            run_plan=_map_plan(run_plan),
            run_inputs=run_inputs,
            order=1,
            output_dtype='float32',
            data='strength map',
            omp_nthreads=config.nipype.omp_nthreads,
            name='strength_to_spaces_wf',
        )

    for map_name, map_wf in map_wfs.items():
        map_wf.__desc__ = None
        workflow.connect([(inputnode, map_wf, [(map_name, 'inputnode.in_file')])])
        desc = map_name.removesuffix('_map')
        for space_plan in run_plan.outputs:
            kind = series_kind(space_plan)
            if space_plan.kind == 'func' or (map_name == 'delay_map' and kind == 'volume'):
                continue

            slug = space_slug(space_plan)
            sink = _sink(space_plan, f'ds_{map_name}_{slug}', desc=desc, suffix='boldmap')
            workflow.connect([(map_wf, sink, [(f'outputnode.{slug}', 'in_file')])])
            if kind == 'cifti':
                _with_cifti_metadata(
                    inputnode,
                    (map_name, _sidecar),
                    sink,
                    map_wf,
                    f'outputnode.{slug}_metadata',
                    name=f'metadata_{map_name}_{slug}',
                )
            else:
                workflow.connect([(inputnode, sink, [((map_name, _sidecar), 'meta_dict')])])

    workflow.__postdesc__ += _outputs_desc(run_plan)

    # Generate non-rapidtide confounds (e.g., FC inflation metric) in MNI152NLin6Asym,
    # reusing the denoised series of that output space if it was requested
    fc_plan = run.fc_plan
    denoising_confounds_wf = init_denoising_confounds_wf(
        bold_file=run.name_source,
        mem_gb=mem_gb,
        repetition_time=run.metadata.get('RepetitionTime'),
    )
    workflow.__postdesc__ += (
        'Functional connectivity inflation [@korponay2024] was measured before and after '
        'denoising, with both series resampled to MNI152NLin6Asym (2 mm): '
        'the mean BOLD signals of the 100 parcels of the Schaefer 7-network atlas '
        'were correlated within 21.6-second sliding windows, and the mean and '
        'standard deviation of the Fisher z-transformed correlations were computed '
        'for each window.\n'
    )
    warp_preprocessed = _warp('preprocessed', fc_plan)
    # The volume of an output space, unless it is on the grid of the CIFTI atlas
    output_plan = plans.get(fc_plan.key)
    reuse = output_plan is not None and not output_plan.internal and not output_plan.target_image
    if reuse:
        warp_denoised = warps['denoised'][fc_plan.key]
    else:
        warp_denoised = _warp(
            'denoised',
            fc_plan,
            name=f'warp_denoised_to_{space_slug(fc_plan)}_fcinflation_wf',
        )
    workflow.connect([
        (warp_preprocessed, denoising_confounds_wf, [
            ('outputnode.bold', 'inputnode.preprocessed_bold'),
            ('outputnode.bold_mask', 'inputnode.mask'),
        ]),
        (warp_denoised, denoising_confounds_wf, [('outputnode.bold', 'inputnode.denoised_bold')]),
    ])  # fmt:skip

    # Carpet plots of the preprocessed and denoised series, in the same space
    for bold_type, warp_wf in (('preproc', warp_preprocessed), ('denoised', warp_denoised)):
        carpetplot_wf = init_carpetplot_wf(
            mem_gb=mem_gb['resampled'],
            metadata=run.metadata,
            name=f'{bold_type}_carpet_wf',
        )
        carpetplot_wf.inputs.inputnode.desc = f'{bold_type}Carpetplot'
        carpetplot_wf.inputs.inputnode.confounds_file = run_inputs.confounds
        carpetplot_wf.inputs.inputnode.dummy_scans = run.skip_vols
        workflow.connect([
            (warp_wf, carpetplot_wf, [
                ('outputnode.bold', 'inputnode.bold'),
                ('outputnode.bold_mask', 'inputnode.bold_mask'),
            ]),
        ])  # fmt:skip

    return clean_datasinks(workflow, source_file=run.name_source)


#: What each series written in the output spaces is, for the methods text
SERIES_NAMES = {
    'denoised': 'denoised BOLD series',
    'slfo': 'lagged sLFO regressor',
}


def _outputs_desc(run_plan) -> str:
    """Describe how the outputs were written in the output spaces, for the boilerplate.

    Examples
    --------
    >>> from fmripost.utils.planning import RunPlan, SpacePlan
    >>> run_plan = RunPlan(
    ...     spaces=(
    ...         SpacePlan('func', {}, 'generate', 'func'),
    ...         SpacePlan('T1w', {}, 'generate', 'anat', internal=True),
    ...         SpacePlan('MNI152NLin6Asym', {'res': '2'}, 'generate', 'template'),
    ...         SpacePlan('fsnative', {}, 'generate', 'surface', depends_on=('T1w',)),
    ...     ),
    ...     processing_key='func',
    ... )
    >>> print(_outputs_desc(run_plan))  # doctest: +ELLIPSIS
    The denoised BOLD series and the delay map were resampled to MNI152NLin6Asym:res-2...
    The denoised BOLD series and the delay map were sampled onto fsnative...
    >>> _outputs_desc(RunPlan(spaces=run_plan.spaces[:1], processing_key='func'))
    ''

    """
    from fmripost.workflows.resampling import _nipost_version

    series = (
        'The denoised BOLD series, the lagged sLFO regressor'
        if config.workflow.resample_slfo
        else 'The denoised BOLD series'
    )
    volumes = [
        space_plan.key
        for space_plan in run_plan.outputs
        if space_plan.kind != 'func' and series_kind(space_plan) == 'volume'
    ]
    surfaces = [
        _space_name(space_plan)
        for space_plan in run_plan.outputs
        if series_kind(space_plan) != 'volume'
    ]
    desc = ''
    if volumes:
        desc += (
            f'{series} and the delay map were resampled to {list_to_str(volumes)} '
            "with *fMRIPrep*'s coregistration and anatomical transforms, in a single step "
            f'with *nipost* {_nipost_version()} (the delay map with nearest-neighbor '
            'interpolation).\n'
        )

    if surfaces:
        desc += (
            f'{series} and the delay map were sampled onto {list_to_str(surfaces)} '
            'from the series resampled to the anatomical reference (and, for CIFTI, to '
            "MNI152NLin6Asym), as *fMRIPrep* samples its own, with *fMRIPrep*'s surfaces "
            'and their registration to the templates.\n'
        )

    if volumes or surfaces:
        desc += (
            'The strength map was resampled (or sampled) to each of them in the same way, '
            'with linear interpolation.\n'
        )

    return desc


def _space_name(plan) -> str:
    """Name an output space for the boilerplate, with its surface or CIFTI density.

    Examples
    --------
    >>> from fmripost.utils.planning import SpacePlan
    >>> _space_name(SpacePlan('fsLR', {'den': '91k'}, 'generate', 'cifti'))
    'fsLR (den-91k)'
    >>> _space_name(SpacePlan('fsnative', {}, 'generate', 'surface'))
    'fsnative'

    """
    if plan.spec.get('den'):
        return f'{plan.space} (den-{plan.spec["den"]})'

    return plan.key


def _merge_metadata(metadata, metadata_file):
    """Merge a file's metadata with a CIFTI file's (a JSON file), which take precedence."""
    import json
    from pathlib import Path

    return {**(metadata or {}), **json.loads(Path(metadata_file).read_text())}


def init_warp_boldref_series_wf(
    *,
    run_inputs,
    plan,
    target,
    n_volumes,
    maps=(),
    name='warp_boldref_series_wf',
):
    """Resample a BOLD series and its mask from the run's BOLD reference to a volume.

    The series is already corrected for head motion and susceptibility distortions,
    so only fMRIPrep's coregistration and the plan's chain of anatomical transforms
    (fMRIPrep's and TemplateFlow's) are applied, in one step with nipost.

    Inputs
    ------
    bold
        BOLD series in the run's BOLD reference space.
    bold_mask
        Brain mask in the run's BOLD reference space.
    <map>
        For each name in ``maps``, a 3D map in the run's BOLD reference space.

    Outputs
    -------
    bold
        BOLD series in the target space.
    bold_mask
        Brain mask in the target space.
    <map>
        For each name in ``maps``, the map in the target space (nearest-neighbor interpolation).

    """
    import nibabel as nb
    from fmripost.interfaces.nipost import (
        NiPostResample,
        NiPostResampleImage,
        estimate_resample_mem_gb,
    )
    from fmripost.workflows.maps import FUNC, map_chain
    from nipype.interfaces import utility as niu
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    from fmripost_rapidtide.workflows.runs import target_shape

    workflow = Workflow(name=name)
    fields = ['bold', 'bold_mask', *maps]
    inputnode = pe.Node(niu.IdentityInterface(fields=fields), name='inputnode')
    outputnode = pe.Node(niu.IdentityInterface(fields=fields), name='outputnode')

    transforms, inverse = map_chain(run_inputs, FUNC, plan)
    anat2target, anat2target_inverse = plan.anat_chain

    resample_mem_gb = estimate_resample_mem_gb(
        (*nb.load(run_inputs.boldrefs['run']).shape[:3], n_volumes),
        target_shape(target, run_inputs.boldrefs.get('run')),
    )
    resample = pe.Node(
        NiPostResample(
            metadata={},
            coreg_xfms=list(run_inputs.coreg_chain),
            nthreads=config.nipype.omp_nthreads,
        ),
        name='resample',
        n_procs=config.nipype.omp_nthreads,
        mem_gb=resample_mem_gb,
    )
    if anat2target:
        resample.inputs.anat2target_xfms = list(anat2target)
        resample.inputs.anat2target_inverse = list(anat2target_inverse)

    resample_mask = pe.Node(
        NiPostResampleImage(transforms=transforms, inverse=inverse, order=0),
        name='resample_mask',
    )
    resample_maps = {
        map_name: pe.Node(
            # Nearest neighbor, so voxels where the fit failed (0) do not blend into fitted ones
            NiPostResampleImage(
                transforms=transforms,
                inverse=inverse,
                order=0,
                output_dtype='float32',
            ),
            name=f'resample_{map_name}',
        )
        for map_name in maps
    }

    if target.keep_native:
        from niworkflows.interfaces.nibabel import GenerateSamplingReference

        # As fMRIPrep's init_bold_volumetric_resample_wf, for native-resolution outputs
        gen_ref = pe.Node(
            GenerateSamplingReference(
                fixed_image=target.fixed_image,
                moving_image=run_inputs.boldrefs['run'],
                keep_native=True,
            ),
            name='gen_ref',
            mem_gb=0.3,
        )
        if target.fov_mask:
            gen_ref.inputs.fov_mask = target.fov_mask

        workflow.connect([
            (gen_ref, node, [('out_file', 'target_ref')])
            for node in (resample, resample_mask, *resample_maps.values())
        ])  # fmt:skip
    else:
        for node in (resample, resample_mask, *resample_maps.values()):
            node.inputs.target_ref = target.fixed_image

    workflow.connect([
        (inputnode, resample, [('bold', 'bold_file')]),
        (inputnode, resample_mask, [('bold_mask', 'in_file')]),
        (resample, outputnode, [('out_file', 'bold')]),
        (resample_mask, outputnode, [('out_file', 'bold_mask')]),
    ])  # fmt:skip
    for map_name, resample_map in resample_maps.items():
        workflow.connect([
            (inputnode, resample_map, [(map_name, 'in_file')]),
            (resample_map, outputnode, [('out_file', map_name)]),
        ])  # fmt:skip

    return workflow


def _flatten_timeseries(
    fit_timeseries,
    regionalpostfilter,
    regionalpostfilter_json,
    noiseremoved,
    noiseremoved_json,
):
    """Gather the fit's and the denoising step's time series, and their sidecars."""
    return [
        *fit_timeseries,
        regionalpostfilter,
        regionalpostfilter_json,
        noiseremoved,
        noiseremoved_json,
    ]


def _sidecar(in_file):
    """Load the JSON sidecar of a NIfTI file, or return an empty dictionary."""
    import json
    import os
    import re

    sidecar = re.sub(r'\.nii(\.gz)?$', '.json', in_file)
    if not os.path.isfile(sidecar):
        return {}

    with open(sidecar) as fobj:
        return json.load(fobj)
