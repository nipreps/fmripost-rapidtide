"""Command-line interface tests.

The tests in this file run the full fMRIPost-rapidtide workflow on local data
and check the outputs against a list of expected files. They are skipped unless
the paths of the data are set in the environment.
"""

import os
import sys
from unittest.mock import patch

import pytest

from fmripost_rapidtide.cli import run
from tests.utils import check_generated_files, get_test_data_path


def _env_path(name):
    """Return the path set in environment variable ``name``, or skip the test."""
    value = os.getenv(name)
    if not value:
        pytest.skip(f'Set {name} to run this test.')

    return value


@pytest.mark.integration
@pytest.mark.ds006131_raw_and_deriv
def test_ds006131_raw_and_deriv(tmp_path):
    """Run fMRIPost-rapidtide on raw ds006131 BOLD with ds006185 fMRIPrep derivatives.

    ``FMRIPOST_RAPIDTIDE_DS006131`` is a raw BIDS dataset with one single-echo run of
    sub-20188 (ses-1, task-bao, dir-AP, run-01): echo 2 of the multi-echo run, with
    its sidecar, renamed without the ``echo`` entity. ``FMRIPOST_RAPIDTIDE_DS006185``
    is fMRIPrep's derivatives of ds006131. The run's BOLD series is generated from the
    raw data (``--force resample``), with fMRIPrep's head-motion and fieldmap
    corrections.
    """
    test_name = 'test_ds006131_raw_and_deriv'
    raw_dir = _env_path('FMRIPOST_RAPIDTIDE_DS006131')
    fmriprep_dir = _env_path('FMRIPOST_RAPIDTIDE_DS006185')

    parameters = [
        raw_dir,
        str(tmp_path / 'out'),
        'participant',
        '--derivatives',
        f'fmriprep={fmriprep_dir}',
        '--participant-label',
        '20188',
        '--task-id',
        'bao',
        # ds006185 does not include fMRIPrep's configuration, so fMRIPrep's defaults
        # are assumed (Jacobian modulation for its PEPOLAR fieldmap)
        '--force',
        'resample',
        '--output-spaces',
        'func',
        'T1w',
        'MNI152NLin6Asym:res-2',
        '--work-dir',
        str(tmp_path / 'work'),
        '--skip-bids-validation',
    ]
    _run_and_check(test_name=test_name, parameters=parameters)


def _run_and_check(test_name, parameters):
    from fmripost_rapidtide import config

    parameters += ['--clean-workdir', '--stop-on-first-crash', '--notrack', '-v']

    argv = ['fmripost_rapidtide', *parameters]
    with patch.object(sys, 'argv', argv):
        with pytest.raises(SystemExit) as e:
            run.main()

        assert e.value.code == 0

    output_list_file = os.path.join(get_test_data_path(), f'{test_name}_outputs.txt')
    check_generated_files(config.execution.output_dir, output_list_file)
