"""Utility functions for fMRIPost-rapidtide."""


def _get_wf_name(bold_fname, prefix):
    """Derive the workflow name for supplied BOLD file.

    >>> _get_wf_name("/completely/made/up/path/sub-01_task-nback_bold.nii.gz", "rapidtide")
    'rapidtide_task_nback_wf'
    >>> _get_wf_name(
    ...     "/completely/made/up/path/sub-01_task-nback_run-01_echo-1_bold.nii.gz",
    ...     "preproc",
    ... )
    'preproc_task_nback_run_01_echo_1_wf'

    """
    from nipype.utils.filemanip import split_filename

    fname = split_filename(bold_fname)[1]
    fname_nosub = '_'.join(fname.split('_')[1:-1])
    return f'{prefix}_{fname_nosub.replace("-", "_")}_wf'


def load_json(in_file):
    """Load JSON file into dictionary and return it."""
    import json

    with open(in_file) as fobj:
        data = json.load(fobj)

    return data


def list_to_str(items):
    """Join items into an English list, with a serial (Oxford) comma.

    Examples
    --------
    >>> list_to_str(['T1w'])
    'T1w'
    >>> list_to_str(['T1w', 'MNI152NLin6Asym'])
    'T1w and MNI152NLin6Asym'
    >>> list_to_str(['T1w', 'MNI152NLin6Asym', 'MNI152NLin2009cAsym'])
    'T1w, MNI152NLin6Asym, and MNI152NLin2009cAsym'
    """
    items = [str(item) for item in items]
    if len(items) < 3:
        return ' and '.join(items)

    return f'{", ".join(items[:-1])}, and {items[-1]}'


def get_shm_jobs():
    """Count the rapidtide jobs that may run, and share the shared memory, at once."""
    from fmripost_rapidtide import config

    return max(1, int(config.nipype.nprocs // (config.nipype.omp_nthreads or 1)))
