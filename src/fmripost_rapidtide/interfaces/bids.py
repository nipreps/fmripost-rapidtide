"""BIDS-related interfaces for fMRIPost-rapidtide."""

from json import loads

from fmripost.interfaces.bids import DerivativesDataSink as _FMRIPostDataSink

from fmripost_rapidtide.data import load as load_data

#: fMRIPost-rapidtide's entities and path patterns
fmripost_rapidtide_spec = loads(load_data('io_spec.json').read_text())


class DerivativesDataSink(
    _FMRIPostDataSink,
    entities=fmripost_rapidtide_spec['entities'],
    patterns=fmripost_rapidtide_spec['patterns'],
):
    """Store derivative files.

    A child class of fMRIPost's DerivativesDataSink, which names surface and CIFTI
    outputs as fMRIPrep does, using fMRIPost-rapidtide's entities and path patterns.
    The surface or CIFTI density may be given as ``den`` or ``density``.
    """
