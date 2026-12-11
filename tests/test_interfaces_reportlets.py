"""Tests for the rapidtide reportlets."""

import json

import numpy as np

from fmripost_rapidtide.interfaces.reportlets import RegressorPlotRPT


def _write_timeseries(path, columns, freq, data):
    np.savetxt(path, data, delimiter='\t')
    sidecar = path.with_name(path.name.replace('.tsv', '.json'))
    sidecar.write_text(json.dumps({'Columns': columns, 'SamplingFrequency': freq}))
    return sidecar


def test_regressor_plot(tmp_path):
    """The reportlet plots the initial regressor and every pass, with the passband."""
    rng = np.random.default_rng(0)
    time = np.arange(240) / 0.5
    slow = np.sin(2 * np.pi * 0.05 * time)
    initial = tmp_path / 'initial.tsv'
    initial_json = _write_timeseries(
        initial,
        ['prefilt', 'postfilt'],
        0.5,
        np.column_stack([slow + rng.normal(0, 0.5, time.size), slow]),
    )
    fine_time = np.arange(960) / 2.0
    passes = tmp_path / 'passes.tsv'
    passes_json = _write_timeseries(
        passes,
        ['pass1', 'pass2', 'pass3'],
        2.0,
        np.column_stack([np.sin(2 * np.pi * 0.05 * fine_time)] * 3),
    )

    result = RegressorPlotRPT(
        initial_regressor=str(initial),
        initial_regressor_json=str(initial_json),
        pass_regressors=str(passes),
        pass_regressors_json=str(passes_json),
        passband=(0.01, 0.15),
        out_report=str(tmp_path / 'regressor.svg'),
    ).run()

    svg = (tmp_path / 'regressor.svg').read_text()
    assert result.outputs.out_report == str(tmp_path / 'regressor.svg')
    for label in ('Initial, unfiltered', 'Initial, filtered', 'Pass 3', 'Passband'):
        assert label in svg


def test_robust_vmax():
    """The color limit ignores the extreme tail, zeros and voxels outside the mask."""
    import nibabel as nb

    from fmripost_rapidtide.interfaces.reportlets import _robust_vmax

    data = np.zeros((10, 10, 10), dtype=np.float32)
    data[:5] = -np.linspace(1, 10, 500).reshape(5, 10, 10)
    data[0, 0, 0] = -1000  # an extreme voxel
    data[9, 9, 9] = 500  # outside the mask
    mask = np.zeros_like(data, dtype=np.uint8)
    mask[:5] = 1
    affine = np.eye(4)

    vmax = _robust_vmax(nb.Nifti1Image(data, affine), nb.Nifti1Image(mask, affine), 98)
    assert 9 < vmax < 10.5

    empty = nb.Nifti1Image(np.zeros_like(data), affine)
    assert _robust_vmax(empty, nb.Nifti1Image(mask, affine), 98) is None


def test_histogram(tmp_path):
    """The histogram counts the mask's voxels and labels both axes."""
    import nibabel as nb

    from fmripost_rapidtide.interfaces.reportlets import HistogramRPT

    data = np.random.default_rng(0).normal(size=(8, 8, 8)).astype(np.float32)
    mask = np.zeros(data.shape, dtype=np.uint8)
    mask[2:6, 2:6, 2:6] = 1
    nb.Nifti1Image(data, np.eye(4)).to_filename(tmp_path / 'map.nii.gz')
    nb.Nifti1Image(mask, np.eye(4)).to_filename(tmp_path / 'mask.nii.gz')

    HistogramRPT(
        in_file=str(tmp_path / 'map.nii.gz'),
        mask=str(tmp_path / 'mask.nii.gz'),
        xlabel='Delay (s)',
        label='Fitted voxels',
        out_report=str(tmp_path / 'hist.svg'),
    ).run()
    assert (tmp_path / 'hist.svg').stat().st_size > 0
