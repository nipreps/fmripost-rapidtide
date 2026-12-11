"""Tests for collecting rapidtide's time series into the confounds file."""

import json

import numpy as np
import pandas as pd
import pytest

from fmripost_rapidtide.interfaces.confounds import RapidtideConfounds

TR = 2.0
N_VOLUMES = 10


def _write(tmp_path, desc, columns, data, freq=1 / TR, start=0.0):
    tsv = tmp_path / f'rapidtide_desc-{desc}_timeseries.tsv.gz'
    np.savetxt(tsv, np.atleast_2d(data).T if np.ndim(data) == 1 else data, delimiter='\t')
    sidecar = tmp_path / f'rapidtide_desc-{desc}_timeseries.json'
    sidecar.write_text(
        json.dumps({'Columns': columns, 'SamplingFrequency': freq, 'StartTime': start}),
    )
    return str(tsv)


def test_rapidtide_confounds(tmp_path, monkeypatch):
    """Per-volume series are renamed, padded ones cropped, and duplicates dropped."""
    monkeypatch.chdir(tmp_path)
    # The lagged-timecourse generator is padded by 3 volumes before and after the scan
    generator = np.arange(N_VOLUMES + 6, dtype=float)
    in_files = [
        _write(tmp_path, 'lagtcgenerator', ['timecourse'], generator, start=-3 * TR),
        _write(
            tmp_path,
            'movingregressor',
            ['pass1', 'pass2'],
            np.ones((N_VOLUMES, 2)),
        ),
        _write(
            tmp_path,
            'regionalpostfilter',
            ['sLFO', 'brain_LFO', 'GM_LFO'],
            np.zeros((N_VOLUMES, 3)),
        ),
        # Labeled with the oversampled rate, but with one row per volume
        _write(tmp_path, 'lfofilterNoiseRemoved', ['removedbyglm'], np.ones(N_VOLUMES), freq=4.0),
        # Not a per-volume series, and not collected
        _write(tmp_path, 'oversampledmovingregressor', ['pass1'], np.ones(40), freq=2.0),
        str(tmp_path / 'rapidtide_desc-refinedmovingregressor_timeseries.tsv.gz'),  # missing
    ]

    result = RapidtideConfounds(
        in_files=in_files,
        n_volumes=N_VOLUMES,
        repetition_time=TR,
    ).run()

    df = pd.read_table(result.outputs.confounds_file)
    assert list(df.columns) == [
        'slfo_regressor',
        'slfo_pass1',
        'slfo_pass2',
        'lfo_brain_after',
        'lfo_gm_after',
        'slfo_removed_variance',
    ]
    assert df.shape[0] == N_VOLUMES
    np.testing.assert_array_equal(df['slfo_regressor'], np.arange(3, 3 + N_VOLUMES))
    assert 'gray matter' in result.outputs.confounds_metadata['lfo_gm_after']['Description']


def test_rapidtide_confounds_mismatch(tmp_path, monkeypatch):
    """A series that cannot be matched to the volumes is an error, not a silent skip."""
    monkeypatch.chdir(tmp_path)
    in_files = [_write(tmp_path, 'movingregressor', ['pass1'], np.ones(N_VOLUMES + 1), freq=1.0)]
    with pytest.raises(ValueError, match='cannot be matched'):
        RapidtideConfounds(in_files=in_files, n_volumes=N_VOLUMES, repetition_time=TR).run()


def test_rapidtide_oversampled(tmp_path, monkeypatch):
    """Oversampled series with the same sampling are combined, with their sampling kept."""
    from fmripost_rapidtide.interfaces.confounds import RapidtideOversampled

    monkeypatch.chdir(tmp_path)
    in_files = [
        _write(tmp_path, 'oversampledmovingregressor', ['pass1', 'pass2'], np.ones((40, 2)), 2.0),
        _write(tmp_path, 'sLFOamplitude', ['filteredRMS', 'linearfit'], np.zeros((40, 2)), 2.0),
    ]
    result = RapidtideOversampled(in_files=in_files).run()

    data = np.loadtxt(result.outputs.out_file)
    assert data.shape == (40, 4)
    meta = result.outputs.metadata
    assert meta['Columns'] == [
        'slfo_pass1',
        'slfo_pass2',
        'slfo_amplitude',
        'slfo_amplitude_linearfit',
    ]
    assert meta['SamplingFrequency'] == 2.0

    # Series sampled differently cannot share the file
    in_files.append(_write(tmp_path, 'sLFOamplitude', ['filteredRMS'], np.zeros(41), 2.0))
    with pytest.raises(ValueError, match='sampled differently'):
        RapidtideOversampled(in_files=in_files).run()
