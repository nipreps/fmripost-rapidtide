.. include:: links.rst

===========================
Processing pipeline details
===========================

*fMRIPost-rapidtide* adapts its pipeline depending on what data and metadata are
available and are used as the input.
Rapidtide runs on each run's BOLD series in the space of its BOLD reference
(*fMRIPrep*'s ``func`` output space).
If *fMRIPrep* wrote that series, it is used as is.
Otherwise (or with ``--force resample``), it is generated from the raw BOLD series
in one resampling step, replaying what *fMRIPrep* did:
slice-timing correction is applied only if *fMRIPrep* applied it,
and susceptibility distortions are corrected with the fieldmap *fMRIPrep* applied,
with or without Jacobian modulation as *fMRIPrep* did.

Each of these decisions is read from *fMRIPrep*'s records, and the logs and the
citation boilerplate say where it came from:

- ``sidecars``: the JSON sidecars of *fMRIPrep*'s preprocessed BOLD series;
- ``fmriprep.toml``: *fMRIPrep*'s run configuration;
- ``estimator``: the method of the fieldmap estimator *fMRIPrep* applied to the run
  (Jacobian modulation only);
- ``fmriprep defaults``: *fMRIPrep* left no record, so its defaults are assumed
  (logged as a warning);
- ``force``: set with ``--force slicetiming`` or ``--force fmap-jacobian``;
- ``ignore``: set with ``--ignore slicetiming`` or ``--ignore fmap-jacobian``;
- ``no fieldmap``: no fieldmap applies to the run (Jacobian modulation only).

``--force`` applies a step, and ``--ignore`` skips it, whatever *fMRIPrep* did;
the same step cannot be both forced and ignored.
With ``--force slicetiming``, or without a record of the reference time *fMRIPrep*
used, the series is slice-time corrected to ``--slice-time-ref``.

The denoised series is then resampled to each output space (``--output-spaces``)
with *fMRIPrep*'s coregistration and normalization transforms.
The functional connectivity inflation confounds and the carpet plots are always computed
in ``MNI152NLin6Asym`` at 2 mm, so only *fMRIPrep*'s transforms to that space are needed.

*fMRIPrep*'s CIFTI dense time series (``--cifti-output``) are not supported yet:
rapidtide removes the sLFO voxel by voxel, with the delay map it estimates in the
BOLD reference, and that map cannot be mapped to grayordinates with the transforms
*fMRIPost-rapidtide* uses. The option is accepted, but the workflow is not built with it.
``--error-on-warnings`` turns warnings of *fMRIPost-rapidtide*'s checks of its inputs
and outputs into errors.

A (very) high-level view of the simplest pipeline is presented below:

.. workflow::
    :graph2use: orig
    :simple_form: yes

    from fmripost_rapidtide.utils.docs import mock_config
    from fmripost_rapidtide.workflows.base import init_single_subject_wf

    with mock_config():
        wf = init_single_subject_wf('01')
