"""Interfaces to calculate confounds."""

from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    SimpleInterface,
    TraitedSpec,
    isdefined,
    traits,
)


class _FCInflationInputSpec(BaseInterfaceInputSpec):
    in_file = File(
        exists=True,
        mandatory=True,
        desc='4D BOLD file in MNI152NLin6Asym:res-2mm space.',
    )
    TR = traits.Float(
        mandatory=False,
        desc='Repetition time, in seconds. Will be inferred from the BOLD file if not provided.',
    )
    mask = File(
        exists=True,
        mandatory=True,
        desc='Brain mask in same space+resolution as in_file.',
    )
    window = traits.Float(
        21.6,
        usedefault=True,
        desc='Window length in seconds (not TRs) to compute FC inflation.',
    )


class _FCInflationOutputSpec(TraitedSpec):
    fc_inflation = File(exists=True, desc='FC inflation TSV file.')
    metrics = traits.Dict(desc='Metrics summarizing FC inflation.')


class FCInflation(SimpleInterface):
    """Compute functional connectivity inflation in a 4D BOLD file."""

    input_spec = _FCInflationInputSpec
    output_spec = _FCInflationOutputSpec

    def _run_interface(self, runtime):
        import os

        import nibabel as nb
        import numpy as np
        import pandas as pd
        from nilearn.maskers import NiftiLabelsMasker
        from templateflow.api import get as get_template

        atlas = str(
            get_template(
                'MNI152NLin6Asym',
                resolution='02',
                atlas='Schaefer2018',
                desc='100Parcels7Networks',
                extension='nii.gz',
            )
        )
        masker = NiftiLabelsMasker(labels_img=atlas, mask_img=self.inputs.mask)
        data = masker.fit_transform(self.inputs.in_file)
        n_vols, n_voxels = data.shape
        t_r = self.inputs.TR
        if not isdefined(t_r):
            t_r = nb.load(self.inputs.in_file).header.get_zooms()[3]

        window_t_r = int(np.ceil(self.inputs.window / t_r))

        if n_vols <= window_t_r:
            raise ValueError(
                f'Number of volumes ({n_vols}) must be greater than window length ({window_t_r}).'
            )

        idx = np.triu_indices(n_voxels, k=1)
        out_dfs = []
        for i in range(n_vols - window_t_r):
            sample_data = data[i : i + window_t_r, :]
            # Correlate and convert to z
            corrs = np.corrcoef(sample_data.T)
            corrs = np.arctanh(corrs[idx])
            df = pd.DataFrame(columns=['fishers_z'], data=corrs)
            df['timepoint'] = i
            out_dfs.append(df)

        df = pd.concat(out_dfs)

        # Calculate mean + SD z-value by timepoint
        mean_by_timepoint = df.groupby(['timepoint'])['fishers_z'].mean()
        std_by_timepoint = df.groupby(['timepoint'])['fishers_z'].std()
        summary_df = pd.DataFrame(
            columns=['mean', 'std'],
            data=np.vstack((mean_by_timepoint.values, std_by_timepoint.values)).T,
        )

        # Save to file
        self._results['fc_inflation'] = os.path.abspath('fc_inflation.tsv')
        summary_df.to_csv(self._results['fc_inflation'], sep='\t', index=False)

        # Calculate percent increase in FC in the last window relative to the first window
        percent_fc_increase = 100 * mean_by_timepoint.iloc[-1] / mean_by_timepoint.iloc[0]

        # Calculate average FC in 2nd half minus avg FC in 1st half
        z_first_half = mean_by_timepoint.loc[: (mean_by_timepoint.shape[0] // 2) - 1].mean()
        z_second_half = mean_by_timepoint.loc[mean_by_timepoint.shape[0] // 2 :].mean()
        fc_diff = z_second_half - z_first_half

        metrics = {
            # percent increase in FC in the last window relative to the first window
            'percent_fc_increase': percent_fc_increase,
            # 'Avg FC in 2nd Half of Scan' minus 'Avg FC in 1st Half of Scan'
            'fc_diff': fc_diff,
            # correlation of FC with time
            # XXX: Should I average within timepoints first? Def changes the results.
            'fc_time_corr': df['fishers_z'].corr(df['timepoint']),
        }
        self._results['metrics'] = metrics

        return runtime


#: How rapidtide's per-volume time series map onto confound columns, by ``desc`` entity.
#: Each entry maps rapidtide's column name to ours (None drops the column), and gives
#: the description written to the sidecar. ``{pass}`` is filled from rapidtide's names.
RAPIDTIDE_CONFOUNDS = {
    'lagtcgenerator': {
        'timecourse': (
            'slfo_regressor',
            'The sLFO regressor whose delayed copy was removed from each voxel',
        ),
    },
    'initialmovingregressor': {
        'prefilt': (
            'slfo_initial_unfiltered',
            'The initial sLFO regressor (mean gray-matter signal), before band-pass filtering',
        ),
        'postfilt': (
            'slfo_initial_filtered',
            'The initial sLFO regressor (mean gray-matter signal), after band-pass filtering',
        ),
    },
    'movingregressor': {
        r'pass(?P<n>\d+)': (
            'slfo_pass{n}',
            'The sLFO regressor used in pass {n} of the delay estimation',
        ),
    },
    'refinedmovingregressor': {
        r'unfiltered_pass(?P<n>\d+)': (
            'slfo_refined_unfiltered_pass{n}',
            'The sLFO regressor refined at the end of pass {n}, before band-pass filtering',
        ),
        r'filtered_pass(?P<n>\d+)': (
            'slfo_refined_filtered_pass{n}',
            'The sLFO regressor refined at the end of pass {n}, after band-pass filtering',
        ),
    },
    'regionalprefilter': {
        r'(?P<region>[A-Za-z]+)_LFO': (
            'lfo_{region}_before',
            'Mean band-pass filtered signal in the {region_name}, before denoising',
        ),
    },
    'regionalpostfilter': {
        # The sLFO regressor at each volume, which duplicates slfo_regressor
        'sLFO': (None, None),
        r'(?P<region>[A-Za-z]+)_LFO': (
            'lfo_{region}_after',
            'Mean band-pass filtered signal in the {region_name}, after denoising',
        ),
    },
    'lfofilterNoiseRemoved': {
        'removedbyglm': (
            'slfo_removed_variance',
            'Variance, across voxels, of the signal removed by denoising at each volume',
        ),
    },
}

#: rapidtide's region names in the regional time series
REGIONS = {
    'startregressormask': ('initial_mask', 'voxels used for the initial sLFO regressor'),
    'brain': ('brain', 'brain mask'),
    'GM': ('gm', 'gray matter'),
    'WM': ('wm', 'white matter'),
    'CSF': ('csf', 'CSF'),
}


class _RapidtideConfoundsInputSpec(BaseInterfaceInputSpec):
    in_files = traits.List(
        traits.Str,
        mandatory=True,
        desc=(
            "rapidtide's time series (TSV files, each with a JSON sidecar). "
            'Files that do not exist, or have no entry in RAPIDTIDE_CONFOUNDS, are skipped.'
        ),
    )
    n_volumes = traits.Int(mandatory=True, desc='Number of volumes in the BOLD series')
    repetition_time = traits.Float(mandatory=True, desc='Repetition time, in seconds')


class _RapidtideConfoundsOutputSpec(TraitedSpec):
    confounds_file = File(exists=True, desc='One column per time series, one row per volume')
    confounds_metadata = traits.Dict(desc='Description of each column, for the sidecar')


class RapidtideConfounds(SimpleInterface):
    """Collect rapidtide's per-volume time series into one confounds table."""

    input_spec = _RapidtideConfoundsInputSpec
    output_spec = _RapidtideConfoundsOutputSpec

    def _run_interface(self, runtime):
        import os

        import pandas as pd

        columns, metadata = {}, {}
        for in_file in self.inputs.in_files:
            for name, (values, description) in _read_confounds(
                in_file,
                self.inputs.n_volumes,
                self.inputs.repetition_time,
            ).items():
                columns[name] = values
                metadata[name] = {'Description': description}

        out_file = os.path.abspath('rapidtide_confounds.tsv')
        pd.DataFrame(columns).to_csv(out_file, sep='\t', index=False, na_rep='n/a')
        self._results['confounds_file'] = out_file
        self._results['confounds_metadata'] = metadata
        return runtime


def _read_confounds(in_file, n_volumes, repetition_time):
    """Read one rapidtide time series and return its columns, one value per volume.

    rapidtide writes headerless TSVs, with the column names, sampling frequency and
    start time in the sidecar. A series sampled once per volume, but padded before and
    after the scan (as the lagged-timecourse generator is), is cropped to the scan.
    """
    import json
    import os
    import re

    import numpy as np

    match = re.search(r'_desc-([A-Za-z0-9]+)_timeseries\.tsv(\.gz)?$', in_file)
    if not match or match.group(1) not in RAPIDTIDE_CONFOUNDS or not os.path.isfile(in_file):
        return {}

    column_map = RAPIDTIDE_CONFOUNDS[match.group(1)]
    sidecar = re.sub(r'\.tsv(\.gz)?$', '.json', in_file)
    with open(sidecar) as fobj:
        meta = json.load(fobj)

    data = np.loadtxt(in_file, ndmin=2)
    if data.shape[0] != n_volumes:
        freq = float(meta.get('SamplingFrequency', 0))
        if not np.isclose(freq * repetition_time, 1, rtol=1e-3):
            raise ValueError(
                f'{os.path.basename(in_file)} has {data.shape[0]} rows at {freq} Hz, '
                f'which cannot be matched to {n_volumes} volumes with a TR of {repetition_time} s'
            )

        first = int(round(-float(meta.get('StartTime', 0)) * freq))
        if first < 0 or first + n_volumes > data.shape[0]:
            raise ValueError(
                f'{os.path.basename(in_file)} does not cover all {n_volumes} volumes of the scan'
            )

        data = data[first : first + n_volumes]

    names = meta.get('Columns') or [f'column{i}' for i in range(data.shape[1])]
    out = {}
    for i_col, column in enumerate(names):
        for pattern, (template, description) in column_map.items():
            col_match = re.fullmatch(pattern, column)
            if not col_match:
                continue

            if template is not None:
                fields = col_match.groupdict()
                if 'region' in fields:
                    region, region_name = REGIONS.get(
                        fields['region'],
                        (fields['region'].lower(), fields['region']),
                    )
                    fields = {'region': region, 'region_name': region_name}

                out[template.format(**fields)] = (data[:, i_col], description.format(**fields))

            break

    return out


#: rapidtide's time series sampled at its oversampled rate, by ``desc`` entity
RAPIDTIDE_OVERSAMPLED = {
    'oversampledmovingregressor': {
        r'pass(?P<n>\d+)': (
            'slfo_pass{n}',
            'The sLFO regressor used in pass {n} of the delay estimation',
        ),
    },
    'sLFOamplitude': {
        'filteredRMS': (
            'slfo_amplitude',
            'Root mean square amplitude of the band-pass filtered sLFO regressor',
        ),
        'linearfit': (
            'slfo_amplitude_linearfit',
            'Linear fit of slfo_amplitude over the scan',
        ),
    },
}


class _RapidtideOversampledInputSpec(BaseInterfaceInputSpec):
    in_files = traits.List(
        traits.Str,
        mandatory=True,
        desc="rapidtide's oversampled time series (TSV files, each with a JSON sidecar)",
    )


class _RapidtideOversampledOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='Headerless, gzipped TSV, one column per series')
    metadata = traits.Dict(desc='Sampling, column names and descriptions, for the sidecar')


class RapidtideOversampled(SimpleInterface):
    """Combine rapidtide's oversampled time series into one file.

    The file follows the BIDS convention for continuous recordings: no header row, with
    ``Columns``, ``SamplingFrequency`` and ``StartTime`` in the sidecar.
    """

    input_spec = _RapidtideOversampledInputSpec
    output_spec = _RapidtideOversampledOutputSpec

    def _run_interface(self, runtime):
        import json
        import os
        import re

        import numpy as np

        columns, data, sampling = [], [], None
        metadata = {}
        for in_file in self.inputs.in_files:
            match = re.search(r'_desc-([A-Za-z0-9]+)_timeseries\.tsv(\.gz)?$', in_file)
            if not match or match.group(1) not in RAPIDTIDE_OVERSAMPLED:
                continue

            with open(re.sub(r'\.tsv(\.gz)?$', '.json', in_file)) as fobj:
                meta = json.load(fobj)

            values = np.loadtxt(in_file, ndmin=2)
            this_sampling = (
                float(meta['SamplingFrequency']),
                float(meta.get('StartTime', 0.0)),
                values.shape[0],
            )
            if sampling is None:
                sampling = this_sampling
            elif not np.allclose(sampling, this_sampling, rtol=1e-6):
                raise ValueError(
                    f'{os.path.basename(in_file)} is sampled differently '
                    f'(frequency, start time, rows: {this_sampling}) from the other '
                    f'oversampled series {sampling}'
                )

            names = meta.get('Columns') or [f'column{i}' for i in range(values.shape[1])]
            for i_col, column in enumerate(names):
                for pattern, (template, description) in RAPIDTIDE_OVERSAMPLED[
                    match.group(1)
                ].items():
                    col_match = re.fullmatch(pattern, column)
                    if col_match:
                        name = template.format(**col_match.groupdict())
                        columns.append(name)
                        data.append(values[:, i_col])
                        metadata[name] = {
                            'Description': description.format(**col_match.groupdict()),
                        }
                        break

        if sampling is None:
            raise ValueError('None of the input files is an oversampled rapidtide time series')

        out_file = os.path.abspath('rapidtide_oversampled.tsv.gz')
        np.savetxt(out_file, np.column_stack(data), delimiter='\t', fmt='%.8g')
        metadata.update(
            {
                'SamplingFrequency': sampling[0],
                'StartTime': sampling[1],
                'Columns': columns,
            },
        )
        self._results['out_file'] = out_file
        self._results['metadata'] = metadata
        return runtime
