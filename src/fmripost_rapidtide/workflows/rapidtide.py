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
"""fMRIPost-rapidtide workflows to run Rapidtide."""

from fmripost.workflows.runs import estimate_datasink_mem_gb
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from fmripost_rapidtide import config
from fmripost_rapidtide.utils.utils import _get_wf_name, get_shm_jobs, load_json


def init_rapidtide_fit_wf(
    *,
    bold_file: str,
    metadata: dict,
    mem_gb: dict,
    stage: str = 'single',
):
    """Build a workflow that runs `Rapidtide`_.

    This workflow wraps `Rapidtide`_ to characterize and remove the traveling wave artifact.

    The following steps are performed:

    #. Remove non-steady state volumes from the bold series.
    #. Run rapidtide
    #. Collect rapidtide outputs
    #. Generate a confounds file with the rapidtide outputs

    .. _Rapidtide: https://rapidtide.readthedocs.io/

    Workflow Graph
        .. workflow::
            :graph2use: orig
            :simple_form: yes

            from fmripost_rapidtide.workflows.rapidtide import init_rapidtide_fit_wf

            wf = init_rapidtide_fit_wf(
                bold_file="fake.nii.gz",
                metadata={"RepetitionTime": 1.0},
            )

    Parameters
    ----------
    bold_file
        BOLD series used as name source for derivatives
    metadata : :obj:`dict`
        BIDS metadata for BOLD file
    stage : :obj:`str`
        ``single``: fit rapidtide once, and write its outputs.
        ``initial``: the first fit when the delay maps of the runs are combined
        (``--combine-delays``); only the run's delay map is written (``desc-rundelay``).
        ``combined``: fit rapidtide with its delays fixed to the combined delay map
        (input ``initial_delay``), and write its outputs.

    Inputs
    ------
    bold
        BOLD series in template space
    bold_mask
        BOLD series mask in template space
    dseg
        Tissue segmentation in template space
    confounds
        fMRIPrep-formatted confounds file, which must include the following columns:
        "trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z".
    skip_vols
        number of non steady state volumes
    initial_delay
        Delay map to fix the delays to (``stage='combined'``)

    Outputs
    -------
    denoised_bold
    confounds_file
    """

    from nipype.interfaces.base import Undefined
    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    from fmripost_rapidtide.interfaces.bids import DerivativesDataSink
    from fmripost_rapidtide.interfaces.confounds import RapidtideOversampled
    from fmripost_rapidtide.interfaces.nilearn import SplitDseg
    from fmripost_rapidtide.interfaces.rapidtide import Rapidtide
    from fmripost_rapidtide.interfaces.reportlets import RegressorPlotRPT, TissueMasksRPT
    from fmripost_rapidtide.workflows.outputs import init_rapidtide_map_reporting_wf

    if stage not in ('single', 'initial', 'combined'):
        raise ValueError(f'Unknown stage of the rapidtide fit: {stage}')

    initial = stage == 'initial'
    prefix = {'single': 'rapidtide', 'initial': 'rapidtide', 'combined': 'rapidtide_combined'}
    workflow = Workflow(name=_get_wf_name(bold_file, prefix[stage]))
    workflow.__postdesc__ = '' if stage == 'combined' else _describe_rapidtide()

    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'bold',
                'boldref',
                'bold_mask',
                'dseg',
                'confounds',
                'skip_vols',
                'initial_delay',
            ],
        ),
        name='inputnode',
    )

    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'rapidtide_root',
                'delay_map',
                'lagtcgenerator',
                'valid_mask',
                'run_options',
                'strength_map',
                'oversampled_timeseries',
                'runoptions',
                'timeseries',
            ],
        ),
        name='outputnode',
    )

    # Split tissue-type segmentation to get GM and WM masks
    split_tissues = pe.Node(
        SplitDseg(),
        name='split_tissues',
    )
    workflow.connect([(inputnode, split_tissues, [('dseg', 'dseg')])])

    # The delays are fit within --searchrange, or fixed (rapidtide refuses both)
    if stage == 'combined':
        delays = {}
    elif config.workflow.fixdelay is not None:
        delays = {'fixdelay': config.workflow.fixdelay}
    else:
        delays = {'searchrange': [int(float(i)) for i in config.workflow.searchrange]}

    # Run Rapidtide
    # XXX: simcalcrange is converted to list of strings
    rapidtide = pe.Node(
        Rapidtide(
            ampthresh=config.workflow.ampthresh,
            autorespdelete=config.workflow.autorespdelete,
            autosync=config.workflow.autosync,
            bipolar=config.workflow.bipolar,
            noconfoundderiv=config.workflow.noconfoundderiv,
            confoundfile=config.workflow.confoundfile or Undefined,
            confoundpowers=config.workflow.confoundpowers,
            convergencethresh=config.workflow.convergencethresh or Undefined,
            corrweighting=config.workflow.corrweighting,
            datatstep=metadata['RepetitionTime'],
            detrendorder=config.workflow.detrendorder,
            filterband=config.workflow.filterband,
            filterfreqs=config.workflow.filterfreqs or Undefined,
            filterstopfreqs=config.workflow.filterstopfreqs or Undefined,
            regressderivs=config.workflow.regressderivs,
            glmsourcefile=config.workflow.glmsourcefile or Undefined,
            globalpcacomponents=config.workflow.globalpcacomponents,
            globalsignalmethod=config.workflow.globalsignalmethod,
            lagmaxthresh=config.workflow.lagmaxthresh,
            lagminthresh=config.workflow.lagminthresh,
            maxpasses=config.workflow.maxpasses,
            nprocs=config.nipype.omp_nthreads,
            shm_jobs=get_shm_jobs(),
            numnull=config.workflow.numnull,
            numskip=config.workflow.numskip,
            outputlevel=config.workflow.outputlevel,
            pcacomponents=config.workflow.pcacomponents,
            sigmalimit=config.workflow.sigmalimit,
            sigmathresh=config.workflow.sigmathresh,
            simcalcrange=[int(float(i)) for i in config.workflow.simcalcrange],
            spatialfilt=config.workflow.spatialfilt,
            territorymap=config.workflow.territorymap or Undefined,
            timerange=[int(float(i)) for i in config.workflow.timerange],
            **delays,
        ),
        name='rapidtide',
        mem_gb=mem_gb['filesize'] * 6,
        n_procs=config.nipype.omp_nthreads,
    )
    if stage == 'combined':
        workflow.connect([(inputnode, rapidtide, [('initial_delay', 'initialdelay_file')])])

    workflow.connect([
        (inputnode, rapidtide, [
            ('bold', 'in_file'),
            ('bold_mask', 'brainmask'),
            ('confounds', 'motionfile'),
            ('skip_vols', 'numskip'),
        ]),
        (split_tissues, rapidtide, [
            ('gm', 'graymattermask'),
            ('wm', 'whitemattermask'),
            ('csf', 'csfmask'),
            ('gm', 'globalmeaninclude'),  # GM mask for initial regressor selection
        ]),
        (rapidtide, outputnode, [
            ('maskfile', 'valid_mask'),
            ('runoptions', 'runoptions'),
        ]),
    ])  # fmt:skip

    if stage != 'combined':
        # The fit with the combined delay map uses the same masks as the first fit
        plot_masks = pe.Node(TissueMasksRPT(), name='plot_masks', mem_gb=0.1)
        ds_report_masks = pe.Node(
            DerivativesDataSink(desc='masks', suffix='bold'),
            name='ds_report_masks',
            mem_gb=estimate_datasink_mem_gb(),
        )
        workflow.connect([
            (inputnode, plot_masks, [
                ('boldref', 'underlay'),
                ('bold_mask', 'brainmask'),
            ]),
            (split_tissues, plot_masks, [
                ('gm', 'gm'),
                ('wm', 'wm'),
                ('csf', 'csf'),
            ]),
            (plot_masks, ds_report_masks, [('out_report', 'in_file')]),
        ])  # fmt:skip

    combine_prefix = pe.Node(
        niu.Function(function=_combine_prefix),
        name='combine_prefix',
    )
    workflow.connect([
        (rapidtide, combine_prefix, [
            ('rapidtide_dir', 'in1'),
            ('prefix', 'in2'),
        ]),
        (combine_prefix, outputnode, [('out', 'rapidtide_root')]),
    ])  # fmt:skip

    # With --combine-delays, desc-delay is the combined map the run was denoised with
    ds_delay_map = pe.Node(
        DerivativesDataSink(
            compress=True,
            desc='rundelay' if initial else 'delay',
            suffix='boldmap',
        ),
        name='ds_delay_map',
        mem_gb=estimate_datasink_mem_gb(),
    )
    workflow.connect([
        (rapidtide, ds_delay_map, [
            ('maxtimemap', 'in_file'),
            (('maxtimemap_json', load_json), 'meta_dict'),
        ]),
        (ds_delay_map, outputnode, [('out_file', 'delay_map')]),
    ])  # fmt:skip

    if initial:
        # The rest is written by the fit with the combined delay map
        report_wf = init_rapidtide_map_reporting_wf(
            title='Run-wise Delay Map',
            metric='rundelay',
            cmap='viridis',
            xlabel='Delay (s)',
            name='maxtimemap_report_wf',
        )
        workflow.connect([
            (inputnode, report_wf, [('boldref', 'inputnode.boldref')]),
            (rapidtide, report_wf, [
                ('maxtimemap', 'inputnode.in_file'),
                ('maskfile', 'inputnode.mask'),
            ]),
            # Not written out, but it can weight the runs' delays
            (rapidtide, outputnode, [('strengthmap', 'strength_map')]),
        ])  # fmt:skip
        return workflow

    # rapidtide's per-volume time series, which go in the confounds file
    # (with their sidecars, which hold the column names and sampling)
    timeseries = [
        'lagtcgenerator',
        'initialregressor',
        'movingregressor',
        'refinedmovingregressor',
        'regionalprefilter',
    ]
    collect_timeseries = pe.Node(
        niu.Merge(2 * len(timeseries)),
        name='collect_timeseries',
        run_without_submitting=True,
    )
    workflow.connect([
        (rapidtide, outputnode, [('lagtcgenerator', 'lagtcgenerator')]),
        (rapidtide, collect_timeseries, [
            (f'{output}{suffix}', f'in{2 * i_output + i_suffix + 1}')
            for i_output, output in enumerate(timeseries)
            for i_suffix, suffix in enumerate(('', '_json'))
        ]),
        (collect_timeseries, outputnode, [('out', 'timeseries')]),
    ])  # fmt:skip

    ds_strength_map = pe.Node(
        DerivativesDataSink(
            compress=True,
            desc='strength',
            suffix='boldmap',
        ),
        name='ds_strength_map',
        mem_gb=estimate_datasink_mem_gb(),
    )
    workflow.connect([
        (rapidtide, ds_strength_map, [
            ('strengthmap', 'in_file'),
            (('strengthmap_json', load_json), 'meta_dict'),
        ]),
        (ds_strength_map, outputnode, [('out_file', 'strength_map')]),
    ])  # fmt:skip

    # rapidtide's series at its oversampled rate, in one file
    collect_oversampled = pe.Node(
        niu.Merge(4),
        name='collect_oversampled',
        run_without_submitting=True,
    )
    combine_oversampled = pe.Node(RapidtideOversampled(), name='combine_oversampled')
    ds_oversampled = pe.Node(
        DerivativesDataSink(
            recording='oversampled',
            desc='sLFO',
            suffix='timeseries',
            extension='.tsv.gz',
        ),
        name='ds_oversampled',
        mem_gb=estimate_datasink_mem_gb(),
    )
    workflow.connect([
        (rapidtide, collect_oversampled, [
            ('passregressors', 'in1'),
            ('passregressors_json', 'in2'),
            ('slfoamplitude', 'in3'),
            ('slfoamplitude_json', 'in4'),
        ]),
        (collect_oversampled, combine_oversampled, [('out', 'in_files')]),
        (combine_oversampled, ds_oversampled, [
            ('out_file', 'in_file'),
            ('metadata', 'meta_dict'),
        ]),
        (ds_oversampled, outputnode, [('out_file', 'oversampled_timeseries')]),
    ])  # fmt:skip

    # title, figure desc, colormap, axis label, and whether the map cannot be negative
    map_dict = {
        'maxtimemap': ['Delay Map', 'delay', 'viridis', 'Delay (s)', False],
        'strengthmap': ['Strength Map', 'strength', 'hot', 'Maximum correlation', True],
        'delayrankordermap': [
            'Delay Rank Order Map',
            'timepercentile',
            'viridis',
            'Percentile of the delay',
            True,
        ],
        'correlationwidthmap': [
            'Correlation Width Map',
            'maxwidth',
            'plasma',
            'Width of the correlation peak (s)',
            True,
        ],
    }

    # Without a fit of the correlation peak, rapidtide sets every width to 1
    if stage == 'combined' or config.workflow.fixdelay is not None:
        del map_dict['correlationwidthmap']

    for image, (title, metric, cmap, xlabel, nonnegative) in map_dict.items():
        report_wf = init_rapidtide_map_reporting_wf(
            title=title,
            metric=metric,
            cmap=cmap,
            xlabel=xlabel,
            nonnegative=nonnegative,
            name=f'{image}_report_wf',
        )
        workflow.connect([
            (inputnode, report_wf, [('boldref', 'inputnode.boldref')]),
            (rapidtide, report_wf, [
                (image, 'inputnode.in_file'),
                ('maskfile', 'inputnode.mask'),
            ]),
        ])  # fmt:skip

    passband = _passband()
    plot_regressor = pe.Node(
        RegressorPlotRPT(**({'passband': passband} if passband else {})),
        name='plot_regressor',
    )
    ds_report_regressor = pe.Node(
        DerivativesDataSink(desc='regressor', suffix='bold'),
        name='ds_report_regressor',
        mem_gb=estimate_datasink_mem_gb(),
    )
    workflow.connect([
        (rapidtide, plot_regressor, [
            ('initialregressor', 'initial_regressor'),
            ('initialregressor_json', 'initial_regressor_json'),
            ('passregressors', 'pass_regressors'),
            ('passregressors_json', 'pass_regressors_json'),
        ]),
        (plot_regressor, ds_report_regressor, [('out_report', 'in_file')]),
    ])  # fmt:skip

    return workflow


def init_rapidtide_denoise_wf(
    *,
    bold_file: str,
    metadata: dict,
    mem_gb: dict,
    bold_shape: tuple | None = None,
):
    """Build a workflow that runs `Rapidtide`_.

    XXX: UNUSED

    This workflow wraps `Rapidtide`_ to characterize and remove the traveling wave artifact.

    The following steps are performed:

    #. Remove non-steady state volumes from the bold series.
    #. Run rapidtide
    #. Collect rapidtide outputs
    #. Generate a confounds file with the rapidtide outputs

    .. _Rapidtide: https://rapidtide.readthedocs.io/

    Workflow Graph
        .. workflow::
            :graph2use: orig
            :simple_form: yes

            from fmripost_rapidtide.workflows.rapidtide import init_rapidtide_fit_wf

            wf = init_rapidtide_fit_wf(
                bold_file="fake.nii.gz",
                metadata={"RepetitionTime": 1.0},
            )

    Parameters
    ----------
    bold_file
        BOLD series used as name source for derivatives
    metadata : :obj:`dict`
        BIDS metadata for BOLD file
    bold_shape : :obj:`tuple` or None
        Shape of the BOLD series, to estimate the memory that writing one out needs

    Inputs
    ------
    bold
        BOLD series in template space
    bold_mask
        BOLD series mask in template space
    dseg
        Tissue segmentation in template space
    confounds
        fMRIPrep-formatted confounds file, which must include the following columns:
        "trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z".
    skip_vols
        number of non steady state volumes

    Outputs
    -------
    denoised_bold
    confounds_file
    """

    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    from fmripost_rapidtide.interfaces.bids import DerivativesDataSink
    from fmripost_rapidtide.interfaces.rapidtide import RetroRegress

    workflow = Workflow(name=_get_wf_name(bold_file, 'denoise'))
    workflow.__postdesc__ = """\
Identification and removal of traveling wave artifacts was performed using rapidtide.
"""

    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'bold',
                'bold_mask',
                'rapidtide_root',
                'skip_vols',
            ],
        ),
        name='inputnode',
    )

    # Remove the traveling wave artifact
    retro_regress = pe.Node(
        RetroRegress(
            nprocs=config.nipype.omp_nthreads,
            shm_jobs=get_shm_jobs(),
            regressderivs=config.workflow.regressderivs,
        ),
        name='retro_regress',
        mem_gb=mem_gb['filesize'] * 6,
        n_procs=config.nipype.omp_nthreads,
    )
    workflow.connect([
        (inputnode, retro_regress, [
            ('bold', 'in_file'),
            ('bold_mask', 'brainmask'),
            ('rapidtide_root', 'datafileroot'),
            ('skip_vols', 'numskip'),
        ]),
    ])  # fmt:skip

    ds_denoised_bold = pe.Node(
        DerivativesDataSink(
            compress=True,
            desc='denoised',
            suffix='bold',
        ),
        name='ds_denoised_bold',
        mem_gb=estimate_datasink_mem_gb(bold_shape),
    )
    workflow.connect([
        (retro_regress, ds_denoised_bold, [
            ('denoised', 'in_file'),
            (('denoised_json', load_json), 'meta_dict'),
        ]),
    ])  # fmt:skip

    return workflow


def init_rapidtide_confounds_wf(
    *,
    bold_file: str,
    metadata: dict,
    mem_gb: dict,
    bold_shape: tuple | None = None,
):
    """Generate rapidtide confounds from rapidtide derivatives.

    Workflow Graph
        .. workflow::
            :graph2use: orig
            :simple_form: yes

            from fmripost_rapidtide.workflows.rapidtide import init_rapidtide_fit_wf

            wf = init_rapidtide_fit_wf(
                bold_file="fake.nii.gz",
                metadata={"RepetitionTime": 1.0},
            )

    Parameters
    ----------
    bold_file
        BOLD series used as name source for derivatives
    metadata : :obj:`dict`
        BIDS metadata for BOLD file
    bold_shape : :obj:`tuple` or None
        Shape of the BOLD series, to estimate the memory that writing one out needs

    Inputs
    ------
    bold
        BOLD series in native space
    bold_mask
        BOLD series mask in native space
    dseg
        Tissue segmentation in native space
    confounds
        fMRIPrep-formatted confounds file, which must include the following columns:
        "trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z".
    skip_vols
        number of non steady state volumes

    Outputs
    -------
    voxelwise_regressor
        The 4D lagged sLFO regressor file, as written to the output directory.
    slfo
        The 4D lagged sLFO regressor, in the BOLD reference space.
    slfo_json
        Its sidecar.
    """

    from niworkflows.engine.workflows import LiterateWorkflow as Workflow

    from fmripost_rapidtide.interfaces.bids import DerivativesDataSink
    from fmripost_rapidtide.interfaces.rapidtide import RetroLagTCS

    workflow = Workflow(name=_get_wf_name(bold_file, 'confounds'))

    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'bold',
                'bold_mask',
                'valid_mask',  # desc-corrfit_mask
                'delay_map',
                'lagtcgenerator',
                'skip_vols',
                'anat_dseg',
                'boldref2anat',
                'anat2outputspaces',
            ],
        ),
        name='inputnode',
    )
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                'voxelwise_regressor',
                'slfo',
                'slfo_json',
            ]
        ),
        name='outputnode',
    )

    # Generate the traveling wave artifact voxel-wise regressor
    retrolagtcs = pe.Node(
        RetroLagTCS(
            nprocs=config.nipype.omp_nthreads,
            shm_jobs=get_shm_jobs(),
        ),
        name='retrolagtcs',
        mem_gb=mem_gb['filesize'] * 6,
        n_procs=config.nipype.omp_nthreads,
    )
    workflow.connect([
        (inputnode, retrolagtcs, [
            ('bold', 'in_file'),
            ('valid_mask', 'maskfile'),
            ('delay_map', 'lagtimesfile'),
            ('lagtcgenerator', 'lagtcgeneratorfile'),
            ('skip_vols', 'numskip'),
        ]),
        (retrolagtcs, outputnode, [
            ('filter_file', 'slfo'),
            ('filter_json', 'slfo_json'),
        ]),
    ])  # fmt:skip

    ds_voxelwise_regressor = pe.Node(
        DerivativesDataSink(
            compress=True,
            desc='sLFO',
            suffix='bold',
        ),
        name='ds_voxelwise_regressor',
        mem_gb=estimate_datasink_mem_gb(bold_shape),
    )
    workflow.connect([
        (retrolagtcs, ds_voxelwise_regressor, [
            ('filter_file', 'in_file'),
            (('filter_json', load_json), 'meta_dict'),
        ]),
        (ds_voxelwise_regressor, outputnode, [('out_file', 'voxelwise_regressor')])
    ])  # fmt:skip

    return workflow


def _combine_prefix(in1, in2):
    import os

    return os.path.join(in1, in2)


#: Passbands of rapidtide's named filter bands, in Hz (from ``rapidtide --help``)
FILTER_BANDS = {
    'vlf': (0.0, 0.009),
    'lfo': (0.01, 0.15),
    'lfo_legacy': (0.01, 0.15),
    'resp': (0.2, 0.5),
    'cardiac': (0.66, 3.0),
}


def _passband() -> tuple[float, float] | None:
    """Return the passband of rapidtide's filter, in Hz, or None if it is unknown."""
    workflow = config.workflow
    if workflow.filterfreqs:
        low, high = (float(freq) for freq in workflow.filterfreqs)
        return (low, high)

    return FILTER_BANDS.get(workflow.filterband)


def _describe_rapidtide() -> str:
    """Describe the rapidtide analysis, with the settings in effect, for the boilerplate."""
    from rapidtide import __version__ as rapidtide_version

    workflow = config.workflow
    if workflow.filterfreqs:
        low, high = (float(freq) for freq in workflow.filterfreqs)
        band = f'band-pass filtered to {low:g}-{high:g} Hz'
    elif workflow.filterband in (None, 'None'):
        band = 'not band-pass filtered'
    elif workflow.filterband in FILTER_BANDS:
        low, high = FILTER_BANDS[workflow.filterband]
        band = f'band-pass filtered to {low:g}-{high:g} Hz (the "{workflow.filterband}" band)'
    else:
        band = f'band-pass filtered to rapidtide\'s "{workflow.filterband}" band'

    if workflow.spatialfilt is None or workflow.spatialfilt < 0:
        smoothing = (
            'smoothed with a Gaussian kernel whose sigma was half the mean voxel size, and '
        )
    elif workflow.spatialfilt > 0:
        smoothing = f'smoothed with a Gaussian kernel (sigma = {workflow.spatialfilt:g} mm), and '
    else:
        smoothing = ''

    if workflow.fixdelay is not None:
        delays = f'The delay of every voxel was fixed to {workflow.fixdelay:g} s.'
    else:
        lags = ''
        if workflow.searchrange:
            lagmin, lagmax = (float(lag) for lag in workflow.searchrange)
            lags = f', between {lagmin:g} and {lagmax:g} s,'

        delays = (
            f'The delay of the sLFO in each voxel was estimated as the lag{lags} '
            'of the peak of the cross-correlation '
            "between the sLFO regressor and the voxel's time series "
            '[@rapidtide_riptide; @rapidtide_tong2019].'
        )

    significance = ''
    if workflow.numnull:
        significance = (
            'The significance threshold of the correlations was estimated '
            f'from {workflow.numnull} null correlations [@rapidtide_hocke2016].'
        )

    return f"""\
Systemic low-frequency oscillations (sLFOs) of the blood oxygenation signal
were characterized and removed with *rapidtide* {rapidtide_version} [@rapidtide],
in the BOLD reference space of each run.
The six head-motion parameters estimated by *fMRIPrep*, and their temporal derivatives,
were regressed out of the BOLD series, which was then {smoothing}{band}.
Analyses were restricted to *fMRIPrep*'s brain mask, and gray-matter,
white-matter, and CSF masks were derived from *fMRIPrep*'s anatomical segmentation,
resampled to the BOLD reference.
The initial sLFO regressor was the mean signal of gray-matter voxels.
{delays}
The regressor was then refined by realigning the voxels' time series by their delays
and combining them, and the delays were estimated again from the refined regressor.
{significance}
"""


def describe_denoising() -> str:
    """Describe the removal of the sLFO, with the settings in effect, for the boilerplate."""
    derivs = ''
    if config.workflow.regressderivs:
        derivs = f', with its temporal derivatives up to order {config.workflow.regressderivs},'

    return f"""\
The delayed sLFO regressor{derivs} was regressed out of the time series of each voxel
with *rapidtide*'s `retroregress` [@rapidtide_erdogan2016].
"""
