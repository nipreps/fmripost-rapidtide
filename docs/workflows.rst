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

The denoised series is then resampled to each volumetric output space (``--output-spaces``)
with *fMRIPrep*'s coregistration transforms and a chain of its (and TemplateFlow's)
anatomical transforms, and sampled onto each surface space, and CIFTI grayordinates
(``--cifti-output``), from the series resampled to the anatomical reference (and to
MNI152NLin6Asym), as *fMRIPrep* samples its own. The delay and strength maps are written in
each output space too.
The functional connectivity inflation confounds and the carpet plots are always computed
in ``MNI152NLin6Asym`` at 2 mm, so the transforms to that space are always needed.

Combining delay maps across runs
--------------------------------

Delay maps estimated from a single run are noisy.
With ``--combine-delays`` (``mean``, ``weighted-mean`` or ``pca``), the delay maps of the runs
are combined, and each run is denoised with the combined map:

1.  rapidtide is fit on each run, as above.
2.  Each run's delay map is resampled, within the voxels rapidtide fit, to the delay space
    (``--delay-space``, written as for ``--output-spaces``) with linear interpolation.
3.  The maps are averaged (``mean``); averaged with each run weighted, in each voxel, by the
    squared correlation between the voxel's signal and the sLFO regressor, so that poor fits
    count less (``weighted-mean``); or fit with a rank-one model whose map and run weights
    come from the first component of an uncentered principal component analysis of the
    voxels valid in every run (``pca``).
    Only voxels valid in at least half of the runs are combined.
4.  The combined map is resampled back to the BOLD reference of each run,
    where it replaces the run's own delays in the voxels it covers.
5.  rapidtide is fit on each run again, with its delays fixed to that map
    (``--initialdelay <map> --nodelayfit``), which re-estimates the sLFO regressor.
6.  The run is denoised with the new regressor, shifted by the combined delays,
    without *retroregress*'s refinement of the delays.

The delay space decides which runs are combined:

``session``, ``subject``
    *fMRIPrep*'s BOLD reference shared by the runs of a session or subject
    (``--bold-coreg-level session`` or ``subject``), sampled at the resolution of the BOLD
    series. Runs are combined when they share that reference, and their maps are resampled
    with the run-to-session (or run-to-subject) transform only.
``T1w``/``anat`` (default)
    The anatomical reference, sampled at the resolution of the BOLD series.
    Runs are combined when they share an anatomical reference, so sessions with their own
    anatomical reference are combined separately.
Templates (e.g., ``MNI152NLin6Asym:res-2``)
    All runs of the subject are combined.
    The maps are resampled to the template through a chain of *fMRIPrep*'s anatomical
    transforms, and TemplateFlow's template-to-template transforms when *fMRIPrep*'s alone
    don't reach it, as for ``--output-spaces``.
    The chain back to each run is searched on its own, so *fMRIPrep*'s transforms from the
    template are used where it wrote them, rather than inverting nonlinear transforms.

A run that shares the delay space with no other run is denoised with its own delay map,
with a warning (an error with ``--error-on-warnings``).
``--combine-delays`` cannot be used with ``--fixdelay``, or with a ``--searchrange`` wider
than rapidtide's default of -30 to 30 s: rapidtide refuses ``--searchrange`` with
``--nodelayfit``, so the second fit always uses its default range, which must hold every
combined delay.

The report shows how well the runs' delay maps agree, in the delay space:

- the spatial correlation and the median absolute difference, in seconds, of the delays of
  each pair of runs, in the voxels valid in both. The correlation shows whether the runs
  share a pattern of delays; the difference also shows a run whose delays are shifted or
  scaled relative to the others;
- the standard deviation of the runs' delays in each voxel valid in at least two runs;
- the number of runs valid in each voxel.

Each run's own delay map, from the first fit, is shown in its section of the report.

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
