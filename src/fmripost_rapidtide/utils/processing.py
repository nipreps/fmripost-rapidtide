"""What fMRIPost-rapidtide processes.

The modules shared by the fMRIPost pipelines (:mod:`~fmripost_rapidtide.utils.collect`,
:mod:`~fmripost_rapidtide.utils.planning`, :mod:`~fmripost_rapidtide.utils.fmriprep_records`,
:mod:`~fmripost_rapidtide.interfaces.nipost` and :mod:`~fmripost_rapidtide.workflows.resampling`)
are the same in every pipeline. What differs between pipelines is set here.
"""

#: The output reference the pipeline's processing runs in, as a ``(space, spec)`` pair.
#: ``('func', {})`` is the run's BOLD reference (fMRIPrep's ``func`` output space):
#: rapidtide estimates its delay map and denoises the BOLD series there.
PROCESSING_SPACE = ('func', {})

#: Output references written when ``--output-spaces`` is not given.
#: An empty ``--output-spaces`` writes none.
DEFAULT_OUTPUT_SPACES: tuple[tuple[str, dict], ...] = (('MNI152NLin6Asym', {'res': '2'}),)

#: Other output references that are always collected and planned, whether or not
#: they are requested with ``--output-spaces`` (e.g., a template that confounds are
#: computed in). They are planned as internal unless requested.
#:
#: fMRIPost-rapidtide needs none: the FC inflation confounds are computed in
#: :data:`FC_INFLATION_SPACE` from the series in the BOLD reference, resampled with
#: fMRIPrep's transforms, so only the transforms to that space are needed (not
#: fMRIPrep's BOLD series in it, which planning would require).
REQUIRED_REFERENCES: tuple[tuple[str, dict], ...] = ()

#: The space the FC inflation confounds (and the carpet plots) are computed in. Its
#: transforms are always collected (see :func:`~fmripost_rapidtide.workflows.base.prepare_run`).
FC_INFLATION_SPACE = ('MNI152NLin6Asym', {'res': '2'})
