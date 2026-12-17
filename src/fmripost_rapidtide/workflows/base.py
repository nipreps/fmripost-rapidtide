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
from nipype.pipeline import engine as pe
from packaging.version import Version

from fmripost_rapidtide import config
from fmripost_rapidtide.utils.processing import FC_INFLATION_SPACE
from fmripost_rapidtide.utils.utils import _get_wf_name, list_to_str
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

    check_cifti_output()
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
        raise RuntimeError(
            f'No BOLD images found for participant {subject_id} and '
            f'task {task_id if task_id else "<all>"}. '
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
        run_without_submitting=True,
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
        run_without_submitting=True,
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
        from fmripost_rapidtide.workflows.delays import describe_delay_combination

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

        if groups:
            workflow.__postdesc__ = (workflow.__postdesc__ or '') + describe_delay_combination(
                method,
                space,
                spec,
            )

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
                ]),
            ])  # fmt:skip

    return clean_datasinks(workflow)


def check_cifti_output():
    """Refuse ``--cifti-output``, which fMRIPost-rapidtide does not support yet.

    Rapidtide removes the sLFO voxel by voxel, each voxel with the regressor shifted by
    its own delay. Its delay map is estimated in the run's BOLD reference, so denoising
    fMRIPrep's CIFTI dense time series would need a delay for every grayordinate.
    Neither the delay map nor the denoised series can be mapped to grayordinates with
    the transforms fMRIPost-rapidtide collects (fMRIPrep samples the cortex from its
    surfaces), and rapidtide is not run on the CIFTI series itself.

    Raises
    ------
    NotImplementedError
        If ``--cifti-output`` is set.

    """
    if config.workflow.cifti_output:
        raise NotImplementedError(
            f'--cifti-output {config.workflow.cifti_output} is not supported yet: '
            "fMRIPost-rapidtide denoises the BOLD series with rapidtide's voxelwise delay "
            "map, which it cannot map to the grayordinates of fMRIPrep's CIFTI dense time "
            'series. Run without --cifti-output.'
        )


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
    #: Plans of the output spaces the denoised series is resampled to
    outputs: tuple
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

    output_spaces = get_output_spaces(config.workflow.spaces)

    # Outputs of a multi-echo run describe the combined series, which has no echo
    name_source = drop_echo(bold_file)
    multi_echo = bool(config.execution.derivatives) and len(run_echoes(bold_file)) > 1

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
        filters=config.execution.bids_filters,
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

    outputs = plan_outputs(run_inputs, output_spaces)

    return RunSetup(
        bold_file=bold_file,
        name_source=name_source,
        metadata=metadata,
        mem_gb=mem_gb,
        fmriprep_dirs=fmriprep_dirs,
        run_inputs=run_inputs,
        plan=plan,
        outputs=outputs,
        n_volumes=n_volumes,
        skip_vols=skip_vols,
    )


def missing_for_rapidtide(run_inputs) -> list[str]:
    """List what rapidtide needs that fMRIPrep did not write for a run.

    The anatomical segmentation is warped to the run's BOLD reference, to make
    rapidtide's tissue masks. The FC inflation confounds are computed in
    MNI152NLin6Asym, 2 mm.
    """
    from fmripost.utils.collect import template_key

    required = [
        ('anatomical segmentation', run_inputs.anat.get('dseg')),
        ('coregistration transforms', run_inputs.coreg_chain),
        ('coregistration BOLD reference', run_inputs.boldrefs.get('run')),
        (
            f'anatomical-to-{template_key(*FC_INFLATION_SPACE)} transform',
            run_inputs.anat2std.get(template_key(*FC_INFLATION_SPACE)),
        ),
    ]
    return [name for name, value in required if not value]


def plan_outputs(run_inputs, output_spaces) -> tuple:
    """Plan how the denoised series of a run is resampled to each output space.

    Rapidtide denoises the series in the run's BOLD reference. The denoised series is
    written as is for ``func``-kind spaces, and resampled with fMRIPrep's coregistration
    (and normalization) transforms for the others.

    Raises
    ------
    ValueError
        If any output space misses a derivative it needs. The message lists every
        such space and what it misses.

    """
    from fmripost.utils.collect import template_key
    from fmripost.utils.planning import SpacePlan, is_native_resolution, space_kind

    plans = []
    failures = []
    for space, spec in output_spaces:
        kind = space_kind(space, spec)
        required = []
        if kind != 'func':
            required.append(('coregistration transforms', run_inputs.coreg_chain))

        if kind == 'template':
            required.append(
                (
                    f'anatomical-to-{template_key(space, spec)} transform',
                    run_inputs.anat2std.get(template_key(space, spec)),
                ),
            )
        elif kind == 'anat':
            reference = run_inputs.anat.get('t1w_preproc')
            if space == 'anat':
                reference = reference or run_inputs.anat.get('t2w_preproc')

            required += [
                ('preprocessed anatomical reference', reference),
                ('anatomical brain mask', run_inputs.anat.get('mask')),
            ]

        if kind != 'template' or is_native_resolution(spec):
            required.append(('coregistration BOLD reference', run_inputs.boldrefs.get('run')))

        missing = [name for name, value in required if not value]
        if missing:
            failures.append((f'{space}{spec or ""}', missing))
            continue

        plans.append(
            SpacePlan(
                space=space,
                spec=spec,
                action='generate',
                kind=kind,
                anat2std=(
                    run_inputs.anat2std[template_key(space, spec)] if kind == 'template' else None
                ),
            )
        )

    if failures:
        details = '\n'.join(f'- {key}: missing {", ".join(missing)}' for key, missing in failures)
        raise ValueError(
            f'Cannot resample the denoised series of {run_inputs.bold_file} to these '
            f'output spaces:\n{details}'
        )

    return tuple(plans)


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
    map was estimated. The denoised series is then resampled to each output space.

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
    valid_mask
    runoptions
    """
    from fmripost.utils.collect import template_key
    from fmripost.utils.planning import SpacePlan, space_kind
    from fmripost.workflows.resampling import get_target_grid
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
    from fmripost_rapidtide.workflows.rapidtide import _passband, init_rapidtide_confounds_wf

    run_inputs = run.run_inputs
    mem_gb = run.mem_gb

    workflow = Workflow(name=_get_wf_name(run.name_source, 'rapidtide_denoise'))
    workflow.__postdesc__ = ''

    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'bold',
                'bold_mask',
                'rapidtide_root',
                'lagtcgenerator',
                'delay_map',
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
        run_without_submitting=True,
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

    def _warp(bold_type, space_plan):
        """Resample a series in the BOLD reference and the brain mask to a space.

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
            name=f'warp_{bold_type}_to_{space_slug(space_plan)}_wf',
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

    # Write the denoised series (and, with --resample-slfo, the lagged sLFO regressor)
    # in each output space. Denoising was done in the run's BOLD reference, so the
    # series are resampled with the coregistration (and normalization) transforms only.
    denoised_warps = {}
    for space_plan in run.outputs:
        ds_denoised_bold = pe.Node(
            DerivativesDataSink(
                compress=True,
                desc='denoised',
                suffix='bold',
                **space_plan.entities,
            ),
            name=f'ds_denoised_bold_{space_slug(space_plan)}',
            run_without_submitting=True,
        )
        workflow.connect([
            (denoise_bold, ds_denoised_bold, [(('denoised_json', load_json), 'meta_dict')]),
        ])  # fmt:skip

        if space_plan.kind == 'func':
            # The lagged sLFO regressor is already written in this space
            workflow.connect([(denoise_bold, ds_denoised_bold, [('denoised', 'in_file')])])
            continue

        denoised_warps[space_plan.key] = _warp('denoised', space_plan)
        ds_delay_map = pe.Node(
            DerivativesDataSink(
                compress=True,
                desc='delay',
                suffix='boldmap',
                **space_plan.entities,
            ),
            name=f'ds_delay_map_{space_slug(space_plan)}',
            run_without_submitting=True,
        )
        workflow.connect([
            (denoised_warps[space_plan.key], ds_denoised_bold, [('outputnode.bold', 'in_file')]),
            (denoised_warps[space_plan.key], ds_delay_map, [('outputnode.delay_map', 'in_file')]),
            (inputnode, ds_delay_map, [(('delay_map', _sidecar), 'meta_dict')]),
        ])  # fmt:skip

        if config.workflow.resample_slfo:
            warp_slfo = _warp('slfo', space_plan)
            ds_slfo = pe.Node(
                DerivativesDataSink(
                    compress=True,
                    desc='sLFO',
                    suffix='bold',
                    **space_plan.entities,
                ),
                name=f'ds_slfo_{space_slug(space_plan)}',
                run_without_submitting=True,
            )
            workflow.connect([
                (warp_slfo, ds_slfo, [('outputnode.bold', 'in_file')]),
                (rapidtide_confounds_wf, ds_slfo, [
                    (('outputnode.slfo_json', load_json), 'meta_dict'),
                ]),
            ])  # fmt:skip

    resampled = [space_plan.key for space_plan in run.outputs if space_plan.kind != 'func']
    if resampled:
        series = (
            'The denoised BOLD series, the lagged sLFO regressor'
            if config.workflow.resample_slfo
            else 'The denoised BOLD series'
        )
        workflow.__postdesc__ += (
            f'{series} and the delay map were resampled to '
            f"{list_to_str(resampled)} with *fMRIPrep*'s coregistration and "
            'normalization transforms (the delay map with nearest-neighbor interpolation).\n'
        )

    # Generate non-rapidtide confounds (e.g., FC inflation metric) in MNI152NLin6Asym,
    # reusing the denoised series of that output space if it was requested
    fc_space, fc_spec = FC_INFLATION_SPACE
    fc_plan = SpacePlan(
        space=fc_space,
        spec=fc_spec,
        action='generate',
        kind=space_kind(fc_space, fc_spec),
        anat2std=run_inputs.anat2std[template_key(fc_space, fc_spec)],
    )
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
    warp_denoised = denoised_warps.get(fc_plan.key) or _warp('denoised', fc_plan)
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


def init_warp_boldref_series_wf(
    *,
    run_inputs,
    plan,
    target,
    n_volumes,
    maps=(),
    name='warp_boldref_series_wf',
):
    """Resample a BOLD series and its mask from the run's BOLD reference to a space.

    The series is already corrected for head motion and susceptibility distortions,
    so only fMRIPrep's coregistration (and, for templates, normalization) transforms
    are applied, in one step with nipost.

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
    from nipype.interfaces import utility as niu
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    from fmripost_rapidtide.workflows.runs import target_shape

    workflow = Workflow(name=name)
    fields = ['bold', 'bold_mask', *maps]
    inputnode = pe.Node(niu.IdentityInterface(fields=fields), name='inputnode')
    outputnode = pe.Node(niu.IdentityInterface(fields=fields), name='outputnode')

    transforms = list(run_inputs.coreg_chain)
    if plan.kind == 'template':
        transforms.append(plan.anat2std)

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
    if plan.kind == 'template':
        resample.inputs.anat2std_xfm = plan.anat2std

    resample_mask = pe.Node(
        NiPostResampleImage(transforms=transforms, order=0),
        name='resample_mask',
    )
    resample_maps = {
        map_name: pe.Node(
            # Nearest neighbor, so voxels where the fit failed (0) do not blend into fitted ones
            NiPostResampleImage(transforms=transforms, order=0, output_dtype='float32'),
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
