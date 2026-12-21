"""Interfaces to run rapidtide."""

import math
import os
import shutil

import nibabel as nb
import numpy as np
from nipype import logging
from nipype.interfaces.base import (
    CommandLine,
    CommandLineInputSpec,
    DynamicTraitedSpec,
    File,
    TraitedSpec,
    isdefined,
    traits,
)

LOGGER = logging.getLogger('nipype.interface')

# Where Linux keeps shared memory. Docker limits it to 64 MB unless told otherwise.
SHM_DIR = '/dev/shm'  # noqa: S108
# What a shell, or Python, reports for a command killed by a bus error (signal 7 on Linux)
BUS_ERROR_CODES = (128 + 7, -7)


def _count_voxels(in_file, mask_file=None):
    """Count an image's voxels, or those in a mask if there is one."""
    if mask_file and os.path.isfile(mask_file):
        return int(np.count_nonzero(np.asanyarray(nb.load(mask_file).dataobj) > 0))

    return math.prod(nb.load(in_file).shape[:3])


class _SharedMemoryInputSpec(CommandLineInputSpec):
    shm_jobs = traits.Range(
        low=1,
        value=1,
        usedefault=True,
        nohash=True,
        desc='Number of jobs that may use shared memory at the same time',
    )


class _SharedMemoryCommand(CommandLine):
    """Run a rapidtide command without shared memory when there is too little of it.

    With more than one process, rapidtide's commands keep their large arrays in shared
    memory, and are killed by a bus error (or hang, if only a worker process is killed)
    when it runs out.
    """

    def _shm_needed(self):
        """Estimate the bytes of shared memory the command needs."""
        raise NotImplementedError

    def _avoid_shm(self):
        """Change the command so that it doesn't use shared memory."""
        raise NotImplementedError

    def _check_shm(self):
        if self.inputs.nprocs == 1 or not os.path.isdir(SHM_DIR):
            return

        # Jobs fill their arrays gradually, so what is free now may be spoken for
        usage = shutil.disk_usage(SHM_DIR)
        available = min(usage.free, usage.total // self.inputs.shm_jobs)
        needed = self._shm_needed()
        if needed <= available:
            return

        LOGGER.warning(
            '%s needs about %.1f GB of shared memory, but only %.1f GB is available to it, '
            'so it will run without shared memory. '
            'To give a Docker container more, use "docker run --shm-size".',
            self._cmd.split()[0],
            needed / 1024**3,
            available / 1024**3,
        )
        self._avoid_shm()

    def _run_interface(self, runtime, correct_return_codes=(0,)):
        self._check_shm()
        runtime = super()._run_interface(runtime, correct_return_codes)
        # Nipype would report the first missing output instead
        if runtime.returncode in BUS_ERROR_CODES:
            raise RuntimeError(
                f'{self._cmd.split()[0]} was killed by a bus error, '
                'which usually means that it ran out of shared memory. '
                'To give a Docker container more, use "docker run --shm-size".'
            )

        return runtime


class _RapidtideInputSpec(_SharedMemoryInputSpec):
    in_file = File(
        exists=True,
        argstr='%s',
        position=0,
        mandatory=True,
        desc='File to denoise',
    )
    prefix = traits.Str(
        'rapidtide',
        argstr='%s',
        position=1,
        usedefault=True,
        mandatory=False,
        desc='Output name',
    )
    # Set by the workflow
    denoising = traits.Bool(
        argstr='--denoising',
        mandatory=False,
    )
    brainmask = File(
        exists=True,
        argstr='--brainmask %s',
        mandatory=False,
    )
    graymattermask = File(
        exists=True,
        argstr='--graymattermask %s',
        mandatory=False,
    )
    whitemattermask = File(
        exists=True,
        argstr='--whitemattermask %s',
        mandatory=False,
    )
    csfmask = File(
        exists=True,
        argstr='--csfmask %s',
        mandatory=False,
    )
    datatstep = traits.Float(
        argstr='--datatstep %f',
        mandatory=False,
    )
    padseconds = traits.Float(
        argstr='--padseconds %f',
        mandatory=False,
    )
    globalmeaninclude = File(
        exists=True,
        argstr='--globalmeaninclude %s',
        mandatory=False,
    )
    motionfile = File(
        exists=True,
        argstr='--motionfile %s',
        mandatory=False,
    )
    corrmask = File(
        exists=True,
        argstr='--corrmask %s',
        mandatory=False,
    )
    refineinclude = File(
        exists=True,
        argstr='--refineinclude %s',
        mandatory=False,
    )
    offsetinclude = File(
        exists=True,
        argstr='--offsetinclude %s',
        mandatory=False,
    )
    # Set by the user
    autosync = traits.Bool(
        argstr='--autosync',
        mandatory=False,
    )
    filterband = traits.Enum(
        'vlf',
        'lfo',
        'resp',
        'cardiac',
        'hrv_ulf',
        'hrv_vlf',
        'hrv_lf',
        'hrv_hf',
        'hrv_vhf',
        'lfo_legacy',
        argstr='--filterband %s',
        mandatory=False,
    )
    filterfreqs = traits.List(
        traits.Float,
        argstr='--filterfreqs %s',
        mandatory=False,
        minlen=2,
        maxlen=2,
    )
    filterstopfreqs = traits.List(
        traits.Float,
        argstr='--filterstopfreqs %s',
        mandatory=False,
        minlen=2,
        maxlen=2,
    )
    numnull = traits.Int(
        argstr='--numnull %d',
        mandatory=False,
    )
    detrendorder = traits.Int(
        argstr='--detrendorder %d',
        mandatory=False,
    )
    spatialfilt = traits.Float(
        argstr='--spatialfilt %f',
        mandatory=False,
    )
    confoundfile = File(
        exists=True,
        argstr='--confoundfile %s',
        mandatory=False,
    )
    confoundpowers = traits.Int(
        argstr='--confoundpowers %d',
        mandatory=False,
    )
    noconfoundderiv = traits.Bool(
        argstr='--noconfoundderiv',
        mandatory=False,
    )
    globalsignalmethod = traits.Enum(
        'sum',
        'meanscale',
        'pca',
        'random',
        argstr='--globalsignalmethod %s',
        mandatory=False,
    )
    globalpcacomponents = traits.Float(
        argstr='--globalpcacomponents %f',
        mandatory=False,
    )
    numskip = traits.Int(
        0,
        argstr='--numskip %d',
        usedefault=True,
        mandatory=False,
        desc='Skip NUMSKIP points at the beginning of the fmri file.',
    )
    timerange = traits.List(
        traits.Int,
        argstr='--timerange %s',
        mandatory=False,
        minlen=2,
        maxlen=2,
    )
    corrweighting = traits.Enum(
        'phat',
        'liang',
        'eckart',
        'regressor',
        argstr='--corrweighting %s',
        mandatory=False,
    )
    simcalcrange = traits.List(
        traits.Int,
        argstr='--simcalcrange %s',
        mandatory=False,
        minlen=2,
        maxlen=2,
    )
    fixdelay = traits.Float(
        argstr='--initialdelay %f --nodelayfit',
        desc='Fix the delay of every voxel to this value, in seconds, instead of fitting it.',
        mandatory=False,
        xor=['initialdelay_file', 'searchrange'],
    )
    initialdelay_file = File(
        exists=True,
        argstr='--initialdelay %s --nodelayfit',
        desc=(
            'Fix the delay of each voxel to its value in this map, in seconds, instead of '
            'fitting it. The map must be on the grid of the BOLD series.'
        ),
        mandatory=False,
        xor=['fixdelay', 'searchrange'],
    )
    # rapidtide refuses --searchrange with --nodelayfit
    searchrange = traits.List(
        traits.Int,
        argstr='--searchrange %s',
        mandatory=False,
        minlen=2,
        maxlen=2,
        xor=['fixdelay', 'initialdelay_file'],
    )
    sigmalimit = traits.Float(
        argstr='--sigmalimit %f',
        mandatory=False,
    )
    bipolar = traits.Bool(
        argstr='--bipolar',
        mandatory=False,
    )
    lagminthresh = traits.Float(
        argstr='--lagminthresh %f',
        mandatory=False,
    )
    lagmaxthresh = traits.Float(
        argstr='--lagmaxthresh %f',
        mandatory=False,
    )
    ampthresh = traits.Float(
        argstr='--ampthresh %f',
        mandatory=False,
    )
    sigmathresh = traits.Float(
        argstr='--sigmathresh %f',
        mandatory=False,
    )
    pcacomponents = traits.Float(
        argstr='--pcacomponents %f',
        mandatory=False,
    )
    convergencethresh = traits.Float(
        argstr='--convergencethresh %f',
        mandatory=False,
    )
    maxpasses = traits.Int(
        argstr='--maxpasses %d',
        mandatory=False,
    )
    glmsourcefile = File(
        exists=True,
        argstr='--denoisesourcefile %s',
        mandatory=False,
    )
    regressderivs = traits.Int(
        argstr='--regressderivs %d',
        mandatory=False,
    )
    outputlevel = traits.Enum(
        'min',
        'less',
        'normal',
        'more',
        'max',
        argstr='--outputlevel %s',
        mandatory=False,
    )
    territorymap = File(
        exists=True,
        argstr='--territorymap %s',
        mandatory=False,
    )
    autorespdelete = traits.Bool(
        argstr='--autorespdelete',
        mandatory=False,
    )
    nprocs = traits.Int(
        1,
        usedefault=True,
        argstr='--nprocs %d',
        mandatory=False,
    )


class _RapidtideOutputSpec(TraitedSpec):
    rapidtide_dir = traits.Directory(
        desc='Directory containing the results.',
        exists=True,
    )
    prefix = traits.Str(desc='Prefix, not including directory')
    maxtimemap = File(
        exists=True,
        desc='3D map of optimal delay times (usually called XXX_desc-maxtime_map.nii.gz)',
    )
    maxtimemap_json = File(
        exists=True,
        desc='3D map of optimal delay times sidecar (usually called XXX_desc-maxtime_map.json)',
    )
    lagtcgenerator = File(
        exists=True,
        desc=(
            'Time series of refined regressor (usually called '
            'XXX_desc-lagtcgenerator_timeseries.tsv)'
        ),
    )
    lagtcgenerator_json = File(
        exists=True,
        desc=(
            'Time series of refined regressor sidecar file (usually called '
            'XXX_desc-lagtcgenerator_timeseries.json)'
        ),
    )
    strengthmap = File(
        exists=True,
        desc='Strength map (usually called XXX_desc-maxcorr_map.nii.gz)',
    )
    strengthmap_json = File(
        exists=True,
        desc='Strength map sidecar file (usually called XXX_desc-maxcorr_map.json)',
    )
    slfoamplitude = File(
        exists=True,
        desc=(
            'Time series of sLFO amplitude (usually called XXX_desc-sLFOamplitude_timeseries.tsv)'
        ),
    )
    slfoamplitude_json = File(
        exists=True,
        desc=(
            'Time series of sLFO amplitude sidecar file (usually called '
            'XXX_desc-sLFOamplitude_timeseries.json)'
        ),
    )
    delayrankordermap = File(
        exists=True,
        desc='Delay rank order map (usually called XXX_desc-timepercentile_map.nii.gz)',
    )
    delayrankordermap_json = File(
        exists=True,
        desc='Delay rank order map sidecar file (usually called XXX_desc-timepercentile_map.json)',
    )
    correlationwidthmap = File(
        exists=True,
        desc='Correlation width map (usually called XXX_desc-maxwidth_map.nii.gz)',
    )
    correlationwidthmap_json = File(
        exists=True,
        desc='Correlation width map sidecar file (usually called XXX_desc-maxwidth_map.json)',
    )
    maskfile = File(exists=True, desc='Mask file (usually called XXX_desc-corrfit_mask.nii.gz)')
    initialregressor = File(
        exists=True, desc='Initial probe regressor, before and after filtering'
    )
    initialregressor_json = File(exists=True, desc='Initial probe regressor metadata')
    passregressors = File(exists=True, desc='Probe regressor in each pass')
    passregressors_json = File(exists=True, desc='Probe regressor in each pass, metadata')
    movingregressor = File(exists=True, desc='Probe regressor in each pass, at each volume')
    refinedmovingregressor = File(
        exists=True,
        desc='Refined probe regressor after each pass, at each volume',
    )
    regionalprefilter = File(
        exists=True,
        desc='Mean band-pass filtered signal in each tissue, before denoising',
    )
    # The sidecars must be outputs too, or nipype deletes them as unused
    movingregressor_json = File(exists=True, desc='movingregressor sidecar')
    refinedmovingregressor_json = File(exists=True, desc='refinedmovingregressor sidecar')
    regionalprefilter_json = File(exists=True, desc='regionalprefilter sidecar')
    runoptions = File(exists=True, desc='Run options json (XXX_desc-runoptions_info.json)')


class Rapidtide(_SharedMemoryCommand):
    """Run the rapidtide command-line interface."""

    _cmd = 'rapidtide --noprogressbar --spcalculation --nodenoise'
    input_spec = _RapidtideInputSpec
    output_spec = _RapidtideOutputSpec

    def _shm_needed(self):
        shape = nb.load(self.inputs.in_file).shape
        n_voxels = math.prod(shape[:3])
        brainmask = self.inputs.brainmask if isdefined(self.inputs.brainmask) else None
        n_valid = _count_voxels(self.inputs.in_file, brainmask)
        n_vols = shape[3]
        if isdefined(self.inputs.datatstep):
            tr = self.inputs.datatstep
        else:
            tr = nb.load(self.inputs.in_file).header.get_zooms()[3]

        searchrange = self.inputs.searchrange
        if not isdefined(searchrange):
            searchrange = (-30, 30)  # rapidtide's default

        n_pad = max(abs(lag) for lag in searchrange) / tr
        if isdefined(self.inputs.padseconds):
            n_pad += self.inputs.padseconds / tr
        else:
            n_pad += 30 / tr  # rapidtide's default

        # Correlations are computed at 0.5 s or finer
        n_lags = (searchrange[1] - searchrange[0]) * math.ceil(tr / 0.5) / tr + 2

        # The data, the lagged regressors, and the two arrays (each also padded) used to
        # refine the regressor; three arrays of correlations, and a few maps
        per_voxel = 6 * n_vols + 4 * n_pad + 3 * n_lags + 7
        return int(8 * (n_valid * per_voxel + n_voxels * n_lags))

    def _avoid_shm(self):
        self._cmd = f'{self._cmd} --nosharedmem'

    def _list_outputs(self):
        outputs = self._outputs().get()
        prefix = os.path.join(os.getcwd(), self.inputs.prefix)
        outputs['maxtimemap'] = f'{prefix}_desc-maxtime_map.nii.gz'
        outputs['maxtimemap_json'] = f'{prefix}_desc-maxtime_map.json'
        outputs['lagtcgenerator'] = f'{prefix}_desc-lagtcgenerator_timeseries.tsv.gz'
        outputs['lagtcgenerator_json'] = f'{prefix}_desc-lagtcgenerator_timeseries.json'
        outputs['strengthmap'] = f'{prefix}_desc-maxcorr_map.nii.gz'
        outputs['strengthmap_json'] = f'{prefix}_desc-maxcorr_map.json'
        outputs['slfoamplitude'] = f'{prefix}_desc-sLFOamplitude_timeseries.tsv.gz'
        outputs['slfoamplitude_json'] = f'{prefix}_desc-sLFOamplitude_timeseries.json'
        outputs['delayrankordermap'] = f'{prefix}_desc-timepercentile_map.nii.gz'
        outputs['delayrankordermap_json'] = f'{prefix}_desc-timepercentile_map.json'
        outputs['correlationwidthmap'] = f'{prefix}_desc-maxwidth_map.nii.gz'
        outputs['correlationwidthmap_json'] = f'{prefix}_desc-maxwidth_map.json'
        outputs['maskfile'] = f'{prefix}_desc-corrfit_mask.nii.gz'
        outputs['initialregressor'] = f'{prefix}_desc-initialmovingregressor_timeseries.tsv.gz'
        outputs['initialregressor_json'] = f'{prefix}_desc-initialmovingregressor_timeseries.json'
        outputs['passregressors'] = f'{prefix}_desc-oversampledmovingregressor_timeseries.tsv.gz'
        outputs['passregressors_json'] = (
            f'{prefix}_desc-oversampledmovingregressor_timeseries.json'
        )
        # Per-volume time series, for the confounds file (each has a JSON sidecar)
        for output, desc in (
            ('movingregressor', 'movingregressor'),
            ('refinedmovingregressor', 'refinedmovingregressor'),
            ('regionalprefilter', 'regionalprefilter'),
        ):
            outputs[output] = f'{prefix}_desc-{desc}_timeseries.tsv.gz'
            outputs[f'{output}_json'] = f'{prefix}_desc-{desc}_timeseries.json'
        outputs['runoptions'] = f'{prefix}_desc-runoptions_info.json'
        outputs['prefix'] = self.inputs.prefix
        outputs['rapidtide_dir'] = os.getcwd()

        return outputs


class _RetroLagTCSInputSpec(_SharedMemoryInputSpec):
    in_file = File(
        exists=True,
        argstr='%s',
        position=0,
        mandatory=True,
        desc='The name of 4D nifti fmri target file.',
    )
    maskfile = File(
        exists=True,
        argstr='%s',
        position=1,
        mandatory=True,
        desc='The mask file to use (usually called XXX_desc-corrfit_mask.nii.gz)',
    )
    lagtimesfile = File(
        exists=True,
        argstr='%s',
        position=2,
        mandatory=True,
        desc='The name of the lag times file (usually called XXX_desc-maxtime_map.nii.gz)',
    )
    lagtcgeneratorfile = File(
        exists=True,
        argstr='%s',
        position=3,
        mandatory=True,
        desc=(
            'The root name of the lagtc generator file '
            '(usually called XXX_desc-lagtcgenerator_timeseries)'
        ),
    )
    prefix = traits.Str(
        'retrolagtcs',
        argstr='%s',
        position=4,
        mandatory=False,
        usedefault=True,
        desc='Output root.',
    )
    regressderivs = traits.Int(
        0,
        argstr='--regressderivs %d',
        mandatory=False,
        desc='When doing final GLM, include derivatives up to NDERIVS order. Default is 0.',
        usedefault=True,
    )
    nprocs = traits.Int(
        1,
        usedefault=True,
        argstr='--nprocs %d',
        mandatory=False,
        desc=(
            'Use NPROCS worker processes for multiprocessing. '
            'Setting NPROCS to less than 1 sets the number of worker processes to n_cpus.'
        ),
    )
    numskip = traits.Int(
        0,
        argstr='--numskip %d',
        usedefault=True,
        mandatory=False,
        desc='Skip NUMSKIP points at the beginning of the fmri file.',
    )
    noprogressbar = traits.Bool(
        True,
        argstr='--noprogressbar',
        mandatory=False,
        usedefault=True,
        desc='Will disable showing progress bars (helpful if stdout is going to a file).',
    )
    debug = traits.Bool(
        False,
        argstr='--debug',
        mandatory=False,
        usedefault=True,
        desc='Output lots of helpful information.',
    )


class _RetroLagTCSOutputSpec(DynamicTraitedSpec):
    filter_file = File(exists=True, desc='Filter file')
    filter_json = File(exists=True, desc='Filter file json')


class RetroLagTCS(_SharedMemoryCommand):
    """Run the retrolagtcs command-line interface."""

    _cmd = 'retrolagtcs'
    input_spec = _RetroLagTCSInputSpec
    output_spec = _RetroLagTCSOutputSpec
    _single_process = False

    def _shm_needed(self):
        n_vols = nb.load(self.inputs.in_file).shape[3]
        n_valid = _count_voxels(self.inputs.in_file, self.inputs.maskfile)
        # The lagged regressors, and two maps per regressor
        return 8 * n_valid * (n_vols + 2 * (self.inputs.regressderivs + 1))

    def _avoid_shm(self):
        # There is no option for this, but a single process doesn't use shared memory
        self._single_process = True

    def _format_arg(self, name, trait_spec, value):
        if name == 'nprocs' and self._single_process:
            value = 1

        return super()._format_arg(name, trait_spec, value)

    def _list_outputs(self):
        outputs = self._outputs().get()
        out_dir = os.getcwd()
        prefix = self.inputs.prefix
        outputs['filter_file'] = os.path.join(out_dir, f'{prefix}_desc-lfofilterEV_bold.nii.gz')
        outputs['filter_json'] = os.path.join(out_dir, f'{prefix}_desc-lfofilterEV_bold.json')
        if self.inputs.regressderivs > 0:
            for i_deriv in range(self.inputs.regressderivs):
                outputs[f'filter_file_deriv{i_deriv + 1}'] = os.path.join(
                    out_dir, f'{prefix}_desc-lfofilterEVDeriv{i_deriv + 1}_bold.nii.gz'
                )

        return outputs


class _RetroRegressInputSpec(_SharedMemoryInputSpec):
    in_file = File(
        exists=True,
        argstr='%s',
        position=0,
        mandatory=True,
        desc='File to denoise',
    )
    datafileroot = traits.Directory(
        argstr='%s',
        position=1,
        mandatory=True,
        desc=(
            'The root name of the previously run rapidtide dataset '
            '(everything up to but not including the underscore.)'
        ),
    )
    prefix = traits.Str(
        'retroregress',
        argstr='--alternateoutput %s',
        mandatory=False,
        usedefault=True,
        desc='Output name',
    )
    regressderivs = traits.Int(
        0,
        argstr='--regressderivs %d',
        usedefault=True,
        mandatory=False,
        desc='When doing final GLM, include derivatives up to NDERIVS order.',
    )
    nprocs = traits.Int(
        1,
        usedefault=True,
        argstr='--nprocs %d',
        mandatory=False,
    )
    numskip = traits.Int(
        0,
        usedefault=True,
        argstr='--numskip %d',
        mandatory=False,
    )
    norefinedelay = traits.Bool(
        argstr='--norefinedelay',
        mandatory=False,
        desc=(
            "Denoise with the delay map as it is, without retroregress's per-run "
            'refinement of the delays.'
        ),
    )


class _RetroRegressOutputSpec(TraitedSpec):
    denoised = File(exists=True, desc='Denoised time series')
    denoised_json = File(exists=True, desc='Denoised time series metadata')
    variancechange = File(exists=True, desc='Variance change map')
    variancechange_json = File(exists=True, desc='Variance change map metadata')
    r2map = File(exists=True, desc='Variance explained by the sLFO regressors (R squared)')
    r2map_json = File(exists=True, desc='R squared map metadata')
    regionalpostfilter = File(
        exists=True,
        desc='Mean band-pass filtered signal in each tissue, after denoising',
    )
    noiseremoved = File(
        exists=True,
        desc='Variance, across voxels, of the signal removed at each volume',
    )
    # The sidecars must be outputs too, or nipype deletes them as unused
    regionalpostfilter_json = File(exists=True, desc='regionalpostfilter sidecar')
    noiseremoved_json = File(exists=True, desc='noiseremoved sidecar')


class RetroRegress(_SharedMemoryCommand):
    """Run the retroregress CLI to denoise BOLD with existing rapidtide outputs."""

    _cmd = 'retroregress --noprogressbar'
    input_spec = _RetroRegressInputSpec
    output_spec = _RetroRegressOutputSpec
    _single_process = False

    def _shm_needed(self):
        n_vols = nb.load(self.inputs.in_file).shape[3]
        n_valid = _count_voxels(
            self.inputs.in_file,
            f'{self.inputs.datafileroot}_desc-processed_mask.nii.gz',
        )
        # The lagged regressors, removed signal and denoised data; three maps, and two
        # per regressor (at least two regressors, to refine the delays)
        n_maps = 3 + 2 * max(2, self.inputs.regressderivs + 1)
        return 8 * n_valid * (3 * n_vols + n_maps)

    def _avoid_shm(self):
        # There is no option for this, but a single process doesn't use shared memory
        self._single_process = True

    def _format_arg(self, name, trait_spec, value):
        if name == 'nprocs' and self._single_process:
            value = 1

        return super()._format_arg(name, trait_spec, value)

    def _list_outputs(self):
        outputs = self._outputs().get()
        out_dir = os.getcwd()
        prefix = self.inputs.prefix
        outputs['denoised'] = os.path.join(out_dir, f'{prefix}_desc-lfofilterCleaned_bold.nii.gz')
        outputs['denoised_json'] = os.path.join(
            out_dir, f'{prefix}_desc-lfofilterCleaned_bold.json'
        )
        outputs['variancechange'] = os.path.join(
            out_dir, f'{prefix}_desc-lfofilterInbandVarianceChange_map.nii.gz'
        )
        outputs['variancechange_json'] = os.path.join(
            out_dir, f'{prefix}_desc-lfofilterInbandVarianceChange_map.json'
        )
        outputs['r2map'] = os.path.join(out_dir, f'{prefix}_desc-lfofilterR2_map.nii.gz')
        outputs['r2map_json'] = os.path.join(out_dir, f'{prefix}_desc-lfofilterR2_map.json')
        outputs['regionalpostfilter'] = os.path.join(
            out_dir,
            f'{prefix}_desc-regionalpostfilter_timeseries.tsv.gz',
        )
        outputs['noiseremoved'] = os.path.join(
            out_dir,
            f'{prefix}_desc-lfofilterNoiseRemoved_timeseries.tsv.gz',
        )
        outputs['regionalpostfilter_json'] = os.path.join(
            out_dir,
            f'{prefix}_desc-regionalpostfilter_timeseries.json',
        )
        outputs['noiseremoved_json'] = os.path.join(
            out_dir,
            f'{prefix}_desc-lfofilterNoiseRemoved_timeseries.json',
        )
        return outputs
