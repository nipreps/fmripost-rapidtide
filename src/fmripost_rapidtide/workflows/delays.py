"""Workflows to combine rapidtide's delay maps across runs (``--combine-delays``)."""

from fmripost.workflows.runs import estimate_datasink_mem_gb
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from fmripost_rapidtide import config


def init_combine_delays_wf(*, group, space: str, spec: dict, method: str, name: str):
    """Combine the delay maps of a group of runs, and resample the result to each run.

    #. Each run's delay map is zeroed outside rapidtide's fit mask, and resampled,
       with its mask, to the delay space (linear interpolation).
    #. The maps are combined (see :func:`~fmripost_rapidtide.utils.delays.combine_delay_maps`),
       and the combined map is written in the delay space.
    #. The combined map is resampled, with its mask, back to each run's BOLD reference.
       Voxels the combined map does not cover keep the run's own delay.

    The report shows how similar the runs' delay maps are in the delay space: the
    correlation and median absolute difference of each pair of runs
    (``desc-delaysimilarity``), the standard deviation of the runs' delays in each
    voxel (``desc-delayspread``), and the number of runs valid in each voxel
    (``desc-delaycoverage``).

    Parameters
    ----------
    group : :class:`~fmripost_rapidtide.utils.delays.DelayGroup`
        The runs and their transforms.
    space, spec
        The delay space (``--delay-space``).
    method
        ``mean``, ``weighted-mean`` or ``pca`` (``--combine-delays``).
    name
        Name of the workflow.

    Inputs
    ------
    delay_map_<i>
        Delay map of the ``i``-th run of the group, in its BOLD reference.
    valid_mask_<i>
        Rapidtide's fit mask of the ``i``-th run.
    strength_map_<i>
        Map of the maximum correlation of the ``i``-th run, which weights its delays
        (only with ``weighted-mean``).

    Outputs
    -------
    delay_map_<i>
        Combined delay map, in the BOLD reference of the ``i``-th run.

    """
    from fmripost.interfaces.nipost import NiPostResampleImage
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow
    from niworkflows.interfaces.nibabel import GenerateSamplingReference

    from fmripost_rapidtide.interfaces.bids import DerivativesDataSink
    from fmripost_rapidtide.interfaces.delays import (
        CombineDelayMaps,
        DelayMapSpread,
        DelaySimilarityRPT,
        FillDelayMap,
        MaskDelayMap,
    )
    from fmripost_rapidtide.interfaces.reportlets import StatisticalMapRPT
    from fmripost_rapidtide.utils.delays import (
        delay_space_entities,
        group_name_source,
        run_labels,
    )

    n_runs = len(group.runs)
    workflow = Workflow(name=name)
    # Placed between the descriptions of the fits and of the denoising
    workflow.__desc__ = describe_delay_combination(method, space, spec)

    weighted = method == 'weighted-mean'
    fields = ('delay_map', 'valid_mask', *(['strength_map'] if weighted else []))
    inputs = [f'{field}_{i}' for i in range(n_runs) for field in fields]
    inputnode = pe.Node(niu.IdentityInterface(fields=inputs), name='inputnode')
    outputnode = pe.Node(
        niu.IdentityInterface(fields=[f'delay_map_{i}' for i in range(n_runs)]),
        name='outputnode',
    )

    # The grid of the delay space
    grid = group.grid
    if grid.keep_native:
        delay_ref = pe.Node(
            GenerateSamplingReference(
                fixed_image=grid.fixed_image,
                moving_image=group.moving_image,
                keep_native=True,
            ),
            name='delay_ref',
            mem_gb=0.3,
        )
        if grid.fov_mask:
            delay_ref.inputs.fov_mask = grid.fov_mask

        ref_output = 'out_file'
    else:
        delay_ref = pe.Node(niu.IdentityInterface(fields=['out_file']), name='delay_ref')
        delay_ref.inputs.out_file = grid.fixed_image
        ref_output = 'out_file'

    merge_delays = pe.Node(niu.Merge(n_runs), name='merge_delays', run_without_submitting=True)
    merge_weights = pe.Node(niu.Merge(n_runs), name='merge_weights', run_without_submitting=True)
    combine = pe.Node(CombineDelayMaps(method=method), name='combine')
    workflow.connect([
        (merge_delays, combine, [('out', 'delay_maps')]),
        (merge_weights, combine, [('out', 'weights')]),
    ])  # fmt:skip
    if weighted:
        merge_strengths = pe.Node(
            niu.Merge(n_runs),
            name='merge_strengths',
            run_without_submitting=True,
        )
        workflow.connect([(merge_strengths, combine, [('out', 'strengths')])])

    for i_run, (run, transforms) in enumerate(zip(group.runs, group.transforms, strict=True)):
        mask_delay = pe.Node(MaskDelayMap(), name=f'mask_delay_{i_run}')
        workflow.connect([
            (inputnode, mask_delay, [
                (f'delay_map_{i_run}', 'delay_map'),
                (f'valid_mask_{i_run}', 'mask'),
            ]),
        ])  # fmt:skip

        to_resample = [
            ('file', mask_delay, 'out_file', merge_delays),
            ('weight', mask_delay, 'out_weight', merge_weights),
        ]
        if weighted:
            mask_strength = pe.Node(MaskDelayMap(), name=f'mask_strength_{i_run}')
            workflow.connect([
                (inputnode, mask_strength, [
                    (f'strength_map_{i_run}', 'delay_map'),
                    (f'valid_mask_{i_run}', 'mask'),
                ]),
            ])  # fmt:skip
            to_resample.append(('strength', mask_strength, 'out_file', merge_strengths))

        # To the delay space
        for label, source, image, merge in to_resample:
            to_space = pe.Node(
                NiPostResampleImage(
                    transforms=list(transforms.to_space),
                    order=1,
                    output_dtype='float32',
                ),
                name=f'{label}_to_space_{i_run}',
                mem_gb=run.mem_gb['filesize'],
            )
            if transforms.to_space_inverse:
                to_space.inputs.inverse = list(transforms.to_space_inverse)

            workflow.connect([
                (source, to_space, [(image, 'in_file')]),
                (delay_ref, to_space, [(ref_output, 'target_ref')]),
                (to_space, merge, [('out_file', f'in{i_run + 1}')]),
            ])  # fmt:skip

        # Back to the run's BOLD reference, on the grid of its delay map
        from_space = {}
        for image in ('out_file', 'out_weight'):
            from_space[image] = pe.Node(
                NiPostResampleImage(
                    transforms=list(transforms.from_space),
                    inverse=list(transforms.from_space_inverse),
                    order=1,
                    output_dtype='float32',
                ),
                name=f'combined_{image.removeprefix("out_")}_to_run_{i_run}',
                mem_gb=run.mem_gb['filesize'],
            )
            workflow.connect([
                (combine, from_space[image], [(image, 'in_file')]),
                (inputnode, from_space[image], [(f'delay_map_{i_run}', 'target_ref')]),
            ])  # fmt:skip

        fill_delays = pe.Node(FillDelayMap(), name=f'fill_delays_{i_run}')
        workflow.connect([
            (from_space['out_file'], fill_delays, [('out_file', 'combined')]),
            (from_space['out_weight'], fill_delays, [('out_file', 'weight')]),
            (inputnode, fill_delays, [(f'delay_map_{i_run}', 'run_delay_map')]),
            (fill_delays, outputnode, [('out_file', f'delay_map_{i_run}')]),
        ])  # fmt:skip

    # The combined map, in the delay space
    name_source = group_name_source([run.name_source for run in group.runs])
    merge_sources = pe.Node(
        niu.Merge(n_runs),
        name='merge_sources',
        run_without_submitting=True,
    )
    sources = pe.Node(
        niu.Function(function=_sources, output_names=['metadata']),
        name='sources',
        run_without_submitting=True,
    )
    sources.inputs.output_dir = str(config.execution.output_dir)
    for i_run in range(n_runs):
        workflow.connect([
            (inputnode, merge_sources, [(f'delay_map_{i_run}', f'in{i_run + 1}')]),
        ])  # fmt:skip

    workflow.connect([(merge_sources, sources, [('out', 'sources')])])

    ds_combined = pe.Node(
        DerivativesDataSink(
            base_directory=str(config.execution.output_dir),
            source_file=name_source,
            compress=True,
            desc='combineddelay',
            suffix='boldmap',
            **delay_space_entities(space, spec),
        ),
        name='ds_combined',
        mem_gb=estimate_datasink_mem_gb(),
    )
    ds_combined_mask = pe.Node(
        DerivativesDataSink(
            base_directory=str(config.execution.output_dir),
            source_file=name_source,
            compress=True,
            desc='combineddelay',
            suffix='mask',
            **delay_space_entities(space, spec),
        ),
        name='ds_combined_mask',
        mem_gb=estimate_datasink_mem_gb(),
    )
    workflow.connect([
        (combine, sources, [('metadata', 'metadata')]),
        (combine, ds_combined, [('out_file', 'in_file')]),
        (sources, ds_combined, [('metadata', 'meta_dict')]),
        (combine, ds_combined_mask, [('out_mask', 'in_file')]),
    ])  # fmt:skip
    # Reports: how similar the runs' delay maps are, in the delay space
    similarity = pe.Node(
        DelaySimilarityRPT(run_labels=run_labels([run.name_source for run in group.runs])),
        name='similarity',
    )
    spread = pe.Node(DelayMapSpread(), name='spread')
    spread_plot = pe.Node(
        StatisticalMapRPT(cmap='viridis', nonnegative=True, vmax_percentile=99),
        name='spread_plot',
        mem_gb=0.1,
    )
    coverage_plot = pe.Node(
        StatisticalMapRPT(cmap='viridis', nonnegative=True),
        name='coverage_plot',
        mem_gb=0.1,
    )
    workflow.connect([
        (merge_delays, similarity, [('out', 'delay_maps')]),
        (merge_weights, similarity, [('out', 'weights')]),
        (merge_delays, spread, [('out', 'delay_maps')]),
        (merge_weights, spread, [('out', 'weights')]),
        (spread, spread_plot, [
            ('out_spread', 'overlay'),
            ('out_spread_mask', 'mask'),
        ]),
        (delay_ref, spread_plot, [(ref_output, 'underlay')]),
        (spread, coverage_plot, [
            ('out_coverage', 'overlay'),
            ('out_coverage_mask', 'mask'),
        ]),
        (delay_ref, coverage_plot, [(ref_output, 'underlay')]),
    ])  # fmt:skip

    reports = (
        ('delaysimilarity', similarity),
        ('delayspread', spread_plot),
        ('delaycoverage', coverage_plot),
    )
    for desc, report in reports:
        ds_report = pe.Node(
            DerivativesDataSink(
                base_directory=str(config.execution.output_dir),
                source_file=name_source,
                datatype='figures',
                desc=desc,
                suffix='boldmap',
                **delay_space_entities(space, spec),
            ),
            name=f'ds_report_{desc}',
            mem_gb=estimate_datasink_mem_gb(),
        )
        workflow.connect([(report, ds_report, [('out_report', 'in_file')])])

    for node in workflow.list_node_names():
        if node.split('.')[-1].startswith('ds_'):
            workflow.get_node(node).interface.out_path_base = ''

    return workflow


def _sources(metadata, sources, output_dir):
    """Add the runs' delay maps, in order, to the combined map's metadata.

    >>> _sources({'NumberOfRuns': 2}, ['/out/sub-01/func/a.nii.gz', '/b.nii.gz'], '/out')
    {'NumberOfRuns': 2, 'Sources': ['bids::sub-01/func/a.nii.gz', '/b.nii.gz']}

    """
    from pathlib import Path

    metadata = dict(metadata)
    metadata['Sources'] = []
    for source in sources:
        path = Path(source)
        if path.is_relative_to(output_dir):
            metadata['Sources'].append(f'bids::{path.relative_to(output_dir).as_posix()}')
        else:
            metadata['Sources'].append(str(source))

    return metadata


def describe_delay_combination(method: str, space: str, spec: dict) -> str:
    """Describe the combination of the delay maps, for the boilerplate."""
    from fmripost_rapidtide.utils.delays import SHARED_BOLD_REFERENCES, delay_space_entities

    if space in SHARED_BOLD_REFERENCES:
        where = f'the {space}-level BOLD reference of *fMRIPrep* (`--bold-coreg-level {space}`)'
    else:
        entities = delay_space_entities(space, spec)
        where = ', '.join(f'{key}-{value}' for key, value in entities.items())

    if method == 'mean':
        combination = 'averaged across the runs that were valid in each voxel'
    elif method == 'weighted-mean':
        combination = (
            'averaged across the runs that were valid in each voxel, weighted by the squared '
            "correlation between the voxel's signal and the sLFO regressor in each run"
        )
    else:
        combination = (
            'combined with a rank-one model of the runs, fit by an uncentered principal '
            'component analysis of the voxels valid in every run'
        )

    return f"""\
The delay maps of the runs were then combined.
Each run's delay map was resampled, within the voxels rapidtide fit, to {where},
with linear interpolation, and the maps were {combination}
(voxels valid in fewer than half of the runs were excluded).
The combined delay map was resampled back to the BOLD reference of each run,
where it replaced the run's own delays in the voxels it covered,
and *rapidtide* was run again with the delays fixed to it, to estimate the sLFO regressor.
The runs were denoised with this regressor and the combined delays,
without refining the delays of each run further.
"""
