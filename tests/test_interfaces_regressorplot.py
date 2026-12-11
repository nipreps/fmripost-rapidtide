"""Tests for the sLFO regressor reportlet."""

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
