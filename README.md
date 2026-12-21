# fMRIPost-rapidtide

[![PyPI - Version](https://img.shields.io/pypi/v/fmripost-rapidtide.svg)](https://pypi.org/project/fmripost-rapidtide/)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/fmripost-rapidtide.svg)](https://pypi.org/project/fmripost-rapidtide/)
[![Docker Image](https://img.shields.io/badge/docker-nipreps/fmripost--rapidtide-brightgreen.svg?logo=docker&style=flat)](https://hub.docker.com/r/nipreps/fmripost-rapidtide/tags)
[![Documentation](https://readthedocs.org/projects/fmripost-rapidtide/badge/?version=latest)](https://fmripost-rapidtide.readthedocs.io/en/latest/)
[![Test Status](https://github.com/nipreps/fmripost-rapidtide/actions/workflows/test.yml/badge.svg)](https://github.com/nipreps/fmripost-rapidtide/actions/workflows/test.yml)
[![Codecov](https://codecov.io/gh/nipreps/fmripost-rapidtide/branch/main/graph/badge.svg)](https://app.codecov.io/gh/nipreps/fmripost-rapidtide)
[![License](https://img.shields.io/github/license/nipreps/fmripost-rapidtide)](https://github.com/nipreps/fmripost-rapidtide/blob/main/LICENSE)

fMRIPost-rapidtide is a BIDS App that runs [rapidtide](https://rapidtide.readthedocs.io)
on fMRI data preprocessed with [fMRIPrep](https://fmriprep.org).

## What it does

For each BOLD run, fMRIPost-rapidtide uses rapidtide to estimate the systemic
low-frequency oscillation (sLFO) in the BOLD reference space, and the delay and strength
of the sLFO in each voxel, then removes the delayed sLFO from the BOLD series.
It writes the delay and strength maps, the denoised BOLD series,
rapidtide's time series as confounds, and measures of functional connectivity inflation.
The denoised series and the delay and strength maps are also written in each space requested
with `--output-spaces` (by default, MNI152NLin6Asym at 2 mm; volumes or surfaces),
and as CIFTI files with `--cifti-output`.

## Inputs

fMRIPost-rapidtide runs on fMRIPrep derivatives, in one of two ways:

- **Derivatives only.** Give the fMRIPrep derivatives as the BIDS directory.
  They must include the BOLD series in the BOLD reference space,
  which fMRIPrep writes when `--output-spaces` includes `func`,
  and fMRIPrep's transforms to MNI152NLin6Asym, where the connectivity measures and the
  report's carpet plots are computed.
- **Raw data and derivatives.** Give the raw BIDS dataset as the BIDS directory and the
  fMRIPrep derivatives with `--derivatives fmriprep=<path>`.
  fMRIPost-rapidtide then generates any series it needs from the raw BOLD data,
  with the transforms fMRIPrep estimated.

## Installation

The Docker image includes every external tool fMRIPost-rapidtide needs:

```console
docker pull nipreps/fmripost-rapidtide:main
```

The Python package is on PyPI, but the external tools it runs (such as ANTs and AFNI)
must be installed separately:

```console
pip install fmripost-rapidtide
```

See the [installation guide](https://fmripost-rapidtide.readthedocs.io/en/latest/installation.html)
for details.

## Usage

fMRIPost-rapidtide follows the [BIDS Apps](https://bids-apps.neuroimaging.io) command line:

```console
# Derivatives only
fmripost-rapidtide /data/derivatives/fmriprep /data/derivatives/fmripost-rapidtide participant

# Raw data and derivatives
fmripost-rapidtide /data/bids /data/derivatives/fmripost-rapidtide participant \
    --derivatives fmriprep=/data/derivatives/fmriprep
```

With Docker, mount the data folders into the container and pass the same arguments
after the image name.
Give the container more shared memory than Docker's default of 64 MB, which is too little
for rapidtide to run at full speed:

```console
docker run --rm --shm-size=8g -v /data:/data nipreps/fmripost-rapidtide:main \
    /data/bids /data/derivatives/fmripost-rapidtide participant \
    --derivatives fmriprep=/data/derivatives/fmriprep
```

The [installation guide](https://fmripost-rapidtide.readthedocs.io/en/latest/installation.html#shared-memory)
explains how much it needs.
See the [usage notes](https://fmripost-rapidtide.readthedocs.io/en/latest/usage.html)
for every option.

## Documentation

The documentation is at <https://fmripost-rapidtide.readthedocs.io>.

## Support

Report bugs and ask for features on the
[issue tracker](https://github.com/nipreps/fmripost-rapidtide/issues).
Ask questions about using fMRIPost-rapidtide on [NeuroStars](https://neurostars.org).

## License

Copyright the NiPreps Developers.
fMRIPost-rapidtide is distributed under the terms of the
[Apache License 2.0](https://github.com/nipreps/fmripost-rapidtide/blob/main/LICENSE);
see also the [NOTICE](https://github.com/nipreps/fmripost-rapidtide/blob/main/NOTICE) file.
