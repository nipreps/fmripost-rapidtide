"""Tests for fmripost_rapidtide.workflows.confounds."""


def test_carpetplot_resamples_parcellation_without_transform():
    """The atlas's labels are already aligned to MNI152NLin6Asym."""
    from nipype.interfaces.base import isdefined

    from fmripost_rapidtide.workflows.confounds import init_carpetplot_wf

    workflow = init_carpetplot_wf(mem_gb=1, metadata={'RepetitionTime': 2.0})
    resample_parc = workflow.get_node('resample_parc')
    assert resample_parc.inputs.order == 0
    assert 'desc-carpet_dseg' in resample_parc.inputs.in_file
    assert not isdefined(resample_parc.inputs.transforms)
    edges = workflow._graph.get_edge_data(workflow.get_node('inputnode'), resample_parc)
    assert edges['connect'] == [('bold_mask', 'target_ref')]
