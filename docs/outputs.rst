.. include:: links.rst

.. _outputs:

---------------------------
Outputs of *fMRIPost-rapidtide*
---------------------------

*fMRIPost-rapidtide* outputs conform to the :abbr:`BIDS (brain imaging data structure)`
Derivatives specification (see `BIDS Derivatives`_, along with the
upcoming `BEP 011`_ and `BEP 012`_).
*fMRIPost-rapidtide* generates three broad classes of outcomes:

1.  **Visual QA (quality assessment) reports**:
    One :abbr:`HTML (hypertext markup language)` per subject,
    that allows the user a thorough visual assessment of the quality
    of processing and ensures the transparency of *fMRIPost-rapidtide* operation.

2.  **ICA outputs**:
    Outputs from the independent component analysis (ICA).
    For example, the mixing matrix and component weight maps.

3.  **Derivatives (denoised data)**:
    Denoised fMRI data in the requested output spaces and resolutions.

4.  **Confounds**:
    Time series of ICA components,
    as well as labels indicating if the components are accepted or rejected.


Layout
------

Assuming fMRIPost-rapidtide is invoked with::

    fmripost_rapidtide <input_dir>/ <output_dir>/ participant [OPTIONS]

The outputs will be a `BIDS Derivatives`_ dataset of the form::

    <output_dir>/
      logs/
      sub-<label>/
      sub-<label>.html
      dataset_description.json
      .bidsignore

For each participant in the dataset,
a directory of derivatives (``sub-<label>/``)
and a visual report (``sub-<label>.html``) are generated.
The log directory contains `citation boilerplate`_ text.
``dataset_description.json`` is a metadata file in which fMRIPost-rapidtide
records metadata recommended by the BIDS standard.


Visual Reports
--------------

*fMRIPost-rapidtide* outputs summary reports,
written to ``<output dir>/fmripost_rapidtide/sub-<label>.html``.
These reports provide a quick way to make visual inspection of the results easy.


Derivatives of *fMRIPost-rapidtide* (denoised data)
-----------------------------------------------

Derivative data are written to
``<output dir>/sub-<label>/``.
The `BIDS Derivatives`_ specification describes the naming and metadata conventions we follow.


Functional derivatives
~~~~~~~~~~~~~~~~~~~~~~

Functional derivatives are stored in the ``func/`` subfolder.
All derivatives contain ``task-<task_label>`` (mandatory) and ``run-<run_index>`` (optional), and
these will be indicated with ``[specifiers]``.
Files without a ``space`` entity are in the run's BOLD reference space, where rapidtide is run::

  sub-<label>/
    func/
      sub-<label>_[specifiers]_desc-delay_boldmap.nii.gz
      sub-<label>_[specifiers]_desc-strength_boldmap.nii.gz
      sub-<label>_[specifiers]_desc-sLFO_bold.nii.gz
      sub-<label>_[specifiers]_recording-oversampled_desc-sLFO_timeseries.tsv.gz
      sub-<label>_[specifiers]_recording-oversampled_desc-sLFO_timeseries.json
      sub-<label>_[specifiers]_desc-denoised_bold.nii.gz
      sub-<label>_[specifiers]_space-<label>_desc-delay_boldmap.nii.gz
      sub-<label>_[specifiers]_space-<label>_desc-strength_boldmap.nii.gz
      sub-<label>_[specifiers]_space-<label>_desc-denoised_bold.nii.gz
      sub-<label>_[specifiers]_space-<label>_desc-sLFO_bold.nii.gz

``desc-delay_boldmap`` is the delay, in seconds, of the systemic low-frequency oscillation (sLFO)
in each voxel, and ``desc-strength_boldmap`` is the maximum correlation between the voxel's signal
and the delayed sLFO regressor.
``desc-sLFO_bold`` holds the delayed sLFO regressor of each voxel, and ``desc-denoised_bold`` is
the BOLD series with those regressors removed.
The denoised series and the delay and strength maps are resampled to each requested volumetric
output space (``space-<label>``) in a single step, with *fMRIPrep*'s coregistration transforms and
a chain of its (and TemplateFlow's) anatomical transforms; nothing is registered anew.
The delay map uses nearest-neighbor interpolation, so that voxels without a delay estimate (0)
do not blend into neighboring estimates, and the strength map linear interpolation.
With ``--resample-slfo``, the delayed sLFO regressors (``desc-sLFO_bold``) are resampled to each
output space too; they are always written in the BOLD reference space.

On surface spaces (``fsnative``, ``fsaverage:den-<density>``, ``fsLR:den-<density>``), the
series are sampled, as *fMRIPrep* samples its own, from the series resampled to the anatomical
reference, with *fMRIPrep*'s surfaces and their registration to the template.
*fMRIPrep*'s good-voxels mask is used if it wrote one (with ``--project-goodvoxels``),
unless ``--ignore goodvoxels`` is given; it is never computed.
They are GIFTI files of each hemisphere, and the maps (sampled from the maps resampled linearly
to the anatomical reference) shape GIFTI files::

  sub-<label>/
    func/
      sub-<label>_[specifiers]_hemi-<L|R>_space-<label>[_den-<density>]_desc-denoised_bold.func.gii
      sub-<label>_[specifiers]_hemi-<L|R>_space-<label>[_den-<density>]_desc-sLFO_bold.func.gii
      sub-<label>_[specifiers]_hemi-<L|R>_space-<label>[_den-<density>]_desc-delay_boldmap.shape.gii
      sub-<label>_[specifiers]_hemi-<L|R>_space-<label>[_den-<density>]_desc-strength_boldmap.shape.gii

With ``--cifti-output``, the series are CIFTI dense time series, made from the series sampled
onto fsLR and the series resampled to MNI152NLin6Asym, and the maps CIFTI dense scalar files::

  sub-<label>/
    func/
      sub-<label>_[specifiers]_space-fsLR_den-<density>_desc-denoised_bold.dtseries.nii
      sub-<label>_[specifiers]_space-fsLR_den-<density>_desc-sLFO_bold.dtseries.nii
      sub-<label>_[specifiers]_space-fsLR_den-<density>_desc-delay_boldmap.dscalar.nii
      sub-<label>_[specifiers]_space-fsLR_den-<density>_desc-strength_boldmap.dscalar.nii

The series are denoised in the BOLD reference, voxel by voxel, and then sampled: no regression
is done on the surfaces.

With ``--combine-delays``, ``desc-delay_boldmap`` is the combined delay map each run was denoised
with, in the run's BOLD reference, and the other outputs come from the fit with that map.
Each run's own delay map is written as ``desc-rundelay_boldmap``, and the combined map is also
written in the delay space (``--delay-space``), with the voxels that were combined::

  sub-<label>/
    [ses-<label>/]
      func/
        sub-<label>_[specifiers]_desc-rundelay_boldmap.nii.gz
        sub-<label>[_ses-<label>]_space-<label>_desc-combineddelay_boldmap.nii.gz
        sub-<label>[_ses-<label>]_space-<label>_desc-combineddelay_boldmap.json
        sub-<label>[_ses-<label>]_space-<label>_desc-combineddelay_mask.nii.gz

The combined map is named for the subject, and for the session when all combined runs belong to
one. Its sidecar records the ``CombinationMethod``, the ``NumberOfRuns``, the ``MinimumValidRuns``,
and the ``Sources``. With ``--combine-delays pca``, it also records the ``VarianceExplained`` by the
component, and the ``RunWeights`` (scaled to a mean of 1): a run with a low weight agrees poorly
with the others.
With ``--combine-delays weighted-mean``, the weights differ between voxels, and ``RunWeights`` holds
each run's average weight across the combined voxels (also scaled to a mean of 1): a run with a low
weight was fit poorly.

``recording-oversampled_desc-sLFO_timeseries`` holds the series rapidtide computes at its
oversampled rate, a multiple of the BOLD sampling rate: the sLFO regressor used in each pass
(``slfo_pass<n>``), and the amplitude of the sLFO over the scan (``slfo_amplitude``) with its linear
fit (``slfo_amplitude_linearfit``).
As for other continuous recordings in BIDS, the file has no header row; its sidecar gives the
``Columns``, the ``SamplingFrequency`` and the ``StartTime``.

**Regularly gridded outputs (images)**.
Volumetric output spaces labels (``<label>`` above, and in the following) include
``MNI152NLin6Asym`` (default).

Confounds
---------

For each :abbr:`BOLD (blood-oxygen level dependent)` run, *fMRIPost-rapidtide* collects
rapidtide's time series that have one value per volume in a confounds file,
with a JSON sidecar that describes each column::

  sub-<label>/
    func/
      sub-<label>_[specifiers]_desc-confounds_timeseries.tsv
      sub-<label>_[specifiers]_desc-confounds_timeseries.json

The columns are:

``slfo_regressor``
    The sLFO regressor whose delayed copy was removed from each voxel.
``slfo_initial_unfiltered``, ``slfo_initial_filtered``
    The initial sLFO regressor (the mean gray-matter signal), before and after band-pass filtering.
``slfo_pass<n>``
    The sLFO regressor used in each pass of the delay estimation.
``slfo_refined_unfiltered_pass<n>``, ``slfo_refined_filtered_pass<n>``
    The sLFO regressor refined at the end of each pass, before and after band-pass filtering.
``lfo_<region>_before``, ``lfo_<region>_after``
    The mean band-pass filtered signal in the voxels used for the initial regressor
    (``initial_mask``, before denoising only), the brain, gray matter (``gm``),
    white matter (``wm``), and CSF, before and after denoising.
``slfo_removed_variance``
    The variance, across voxels, of the signal removed by denoising at each volume.

Functional connectivity inflation, which has one row per sliding window rather than per volume,
is written to its own file, with summary metrics::

  sub-<label>/
    func/
      sub-<label>_[specifiers]_desc-fcinflation_timeseries.tsv
      sub-<label>_[specifiers]_desc-fcinflation_metrics.json

Confounds and "carpet"-plot on the visual reports
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The visual reports provide several sections per task and run to aid designing
a denoising strategy for subsequent analysis.
Some of the estimated confounds are plotted with a "carpet" visualization of the
:abbr:`BOLD (blood-oxygen level-dependent)` time series [Power2016]_.
An example of these plots follows:

See implementation on :mod:`~fmripost_rapidtide.workflows.bold.confounds.init_bold_confs_wf`.
