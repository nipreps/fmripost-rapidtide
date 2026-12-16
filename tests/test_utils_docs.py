"""Tests for fmripost_rapidtide.utils.docs."""

from fmripost_rapidtide.utils.docs import mock_config


def test_mock_config_builds_documented_workflows():
    """The ``.. workflow::`` directives of the documentation build without real data."""
    from fmripost_rapidtide import config
    from fmripost_rapidtide.workflows.base import (
        init_fmripost_rapidtide_wf,
        init_single_subject_wf,
    )

    with mock_config():
        temp_dirs = [
            config.execution.bids_dir,
            config.execution.output_dir,
            config.execution.work_dir,
            config.execution.log_dir,
        ]
        assert all(temp_dir.is_dir() for temp_dir in temp_dirs)

        subject_wf = init_single_subject_wf('01')
        assert subject_wf.name == 'sub_01_wf'

        wf = init_fmripost_rapidtide_wf()
        assert wf.list_node_names()

    assert not any(temp_dir.exists() for temp_dir in temp_dirs)


def test_resample_slfo():
    """``--resample-slfo`` writes the lagged sLFO regressor in each resampled space."""
    from fmripost_rapidtide import config
    from fmripost_rapidtide.workflows.base import init_single_subject_wf

    def _slfo_nodes():
        names = init_single_subject_wf('01').list_node_names()
        assert any('ds_voxelwise_regressor' in name for name in names)
        return sorted(name.rpartition('.')[2] for name in names if '.ds_slfo_' in name)

    with mock_config():
        config.workflow.resample_slfo = False
        assert _slfo_nodes() == []

        config.workflow.resample_slfo = True
        resampled = [
            name.rpartition('.')[2].removeprefix('ds_delay_map_')
            for name in init_single_subject_wf('01').list_node_names()
            if '.ds_delay_map_' in name
        ]
        assert resampled
        assert _slfo_nodes() == sorted(f'ds_slfo_{slug}' for slug in resampled)
        config.workflow.resample_slfo = False


def test_mock_config_restores_config(monkeypatch, tmp_path):
    """On exit, the config is as before: no setting points to a removed directory."""
    from fmripost_rapidtide import config

    monkeypatch.setattr(config.execution, 'output_dir', tmp_path)
    monkeypatch.setattr(config.workflow, 'dummy_scans', 3)
    with mock_config():
        assert config.execution.output_dir != tmp_path
        config.workflow.dummy_scans = 5
        config.workflow.mock_config_extra = True

    assert config.execution.output_dir == tmp_path
    assert config.workflow.dummy_scans == 3
    assert not hasattr(config.workflow, 'mock_config_extra')
