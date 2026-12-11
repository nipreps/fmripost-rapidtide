"""Tests for fmripost_rapidtide.interfaces.bids."""

import gzip
from pathlib import Path

import nibabel as nb
import numpy as np
import pytest

from fmripost_rapidtide.interfaces.bids import DerivativesDataSink

SOURCE = 'sub-01_ses-1_task-rest_dir-AP_run-01_part-mag_bold.nii.gz'
RUN = 'sub-01_ses-1_task-rest_dir-AP_run-01_part-mag'


@pytest.mark.parametrize(
    ('in_name', 'entities', 'expected'),
    [
        (
            'denoised.nii.gz',
            {'desc': 'denoised', 'suffix': 'bold'},
            f'{RUN}_desc-denoised_bold.nii.gz',
        ),
        (
            'denoised.nii.gz',
            {'space': 'MNI152NLin6Asym', 'res': '2', 'desc': 'denoised', 'suffix': 'bold'},
            f'{RUN}_space-MNI152NLin6Asym_res-2_desc-denoised_bold.nii.gz',
        ),
        (
            'delay.nii.gz',
            {'desc': 'delay', 'suffix': 'boldmap'},
            f'{RUN}_desc-delay_boldmap.nii.gz',
        ),
        (
            'confounds.tsv',
            {'desc': 'confounds', 'suffix': 'timeseries', 'extension': '.tsv'},
            f'{RUN}_desc-confounds_timeseries.tsv',
        ),
        (
            'slfo.tsv.gz',
            {
                'recording': 'oversampled',
                'desc': 'sLFO',
                'suffix': 'timeseries',
                'extension': '.tsv.gz',
            },
            f'{RUN}_recording-oversampled_desc-sLFO_timeseries.tsv.gz',
        ),
        (
            'metrics.json',
            {'desc': 'fcinflation', 'suffix': 'metrics', 'extension': '.json'},
            f'{RUN}_desc-fcinflation_metrics.json',
        ),
    ],
)
def test_derivatives_names_keep_run_entities(tmp_path, in_name, entities, expected):
    """Outputs keep every entity that identifies the run, so runs do not overwrite each other."""
    source = tmp_path / 'raw' / 'sub-01' / 'ses-1' / 'func' / SOURCE
    source.parent.mkdir(parents=True)
    in_file = tmp_path / in_name
    if in_name.endswith('.nii.gz'):
        image = nb.Nifti1Image(np.zeros((2, 2, 2), dtype='float32'), np.eye(4))
        image.to_filename(source)
        image.to_filename(in_file)
    else:
        source.write_text('')
        if in_name.endswith('.gz'):
            with gzip.open(in_file, 'wt') as fobj:
                fobj.write('1\n')
        else:
            in_file.write_text('a\n1\n')

    sink = DerivativesDataSink(
        base_directory=str(tmp_path / 'out'),
        source_file=str(source),
        in_file=str(in_file),
        **entities,
    )
    result = sink.run()
    assert Path(result.outputs.out_file).name == expected
