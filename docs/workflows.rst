.. include:: links.rst

===========================
Processing pipeline details
===========================

*fMRIPost-rapidtide* adapts its pipeline depending on what data and metadata are
available and are used as the input.
Rapidtide runs on each run's BOLD series in the space of its BOLD reference
(*fMRIPrep*'s ``func`` output space).
If *fMRIPrep* wrote that series, it is used as is.
Otherwise (or with ``--force-resample``), it is generated from the raw BOLD series
in one resampling step, replaying what *fMRIPrep* did:
slice-timing correction is applied only if *fMRIPrep* applied it,
and susceptibility distortions are corrected with the fieldmap *fMRIPrep* applied.
When *fMRIPrep*'s records of these steps are missing, its defaults are assumed.
``--ignore slicetiming`` and ``--ignore fmap-jacobian`` skip slice-timing correction
and Jacobian modulation of the fieldmap correction, whatever *fMRIPrep* did.
The denoised series is then resampled to each output space (``--output-spaces``)
with *fMRIPrep*'s coregistration and normalization transforms.

A (very) high-level view of the simplest pipeline is presented below:

.. workflow::
    :graph2use: orig
    :simple_form: yes

    from fmripost_rapidtide.utils.docs import mock_config
    from fmripost_rapidtide.workflows.base import init_single_subject_wf

    with mock_config():
        wf = init_single_subject_wf('01')
