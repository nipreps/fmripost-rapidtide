"""Tests for fmripost_rapidtide.interfaces.rapidtide."""

import pytest

from fmripost_rapidtide.interfaces.rapidtide import Rapidtide


def test_rapidtide_cmdline_uses_current_options(tmp_path):
    """Options map onto flags that rapidtide 3.2 accepts."""
    in_file = tmp_path / 'bold.nii.gz'
    in_file.write_bytes(b'')
    source = tmp_path / 'source.nii.gz'
    source.write_bytes(b'')

    interface = Rapidtide(in_file=str(in_file), fixdelay=2.5, glmsourcefile=str(source))
    cmdline = interface.cmdline

    # rapidtide only fits delays; the sLFO is removed later with retroregress
    assert cmdline.startswith('rapidtide --noprogressbar --spcalculation --nodenoise ')
    assert '--initialdelay 2.500000 --nodelayfit' in cmdline
    assert f'--denoisesourcefile {source}' in cmdline
    for retired in ('--noglm', '--fixdelay', '--glmsourcefile'):
        assert retired not in cmdline


def test_rapidtide_cmdline_delay_options(tmp_path):
    """rapidtide refuses --searchrange with --nodelayfit, so they are exclusive."""
    in_file = tmp_path / 'bold.nii.gz'
    in_file.write_bytes(b'')
    delay_map = tmp_path / 'delay.nii.gz'
    delay_map.write_bytes(b'')

    cmdline = Rapidtide(in_file=str(in_file), initialdelay_file=str(delay_map)).cmdline
    assert f'--initialdelay {delay_map} --nodelayfit' in cmdline
    assert '--searchrange' not in cmdline

    cmdline = Rapidtide(in_file=str(in_file), searchrange=[-5, 15]).cmdline
    assert '--searchrange -5 15' in cmdline
    assert '--nodelayfit' not in cmdline

    for delays in ({'fixdelay': 0.0}, {'initialdelay_file': str(delay_map)}):
        with pytest.raises(OSError, match='mutually exclusive'):
            _ = Rapidtide(in_file=str(in_file), searchrange=[-5, 15], **delays).cmdline


def test_retroregress_norefinedelay(tmp_path):
    from fmripost_rapidtide.interfaces.rapidtide import RetroRegress

    in_file = tmp_path / 'bold.nii.gz'
    in_file.write_bytes(b'')
    kwargs = {'in_file': str(in_file), 'datafileroot': str(tmp_path)}
    assert '--norefinedelay' not in RetroRegress(**kwargs).cmdline
    assert '--norefinedelay' not in RetroRegress(norefinedelay=False, **kwargs).cmdline
    assert '--norefinedelay' in RetroRegress(norefinedelay=True, **kwargs).cmdline


def _make_shm_interfaces(tmp_path):
    """Make one interface of each command that uses shared memory."""
    import nibabel as nb
    import numpy as np

    from fmripost_rapidtide.interfaces.rapidtide import RetroLagTCS, RetroRegress

    in_file = tmp_path / 'bold.nii.gz'
    nb.Nifti1Image(np.ones((10, 10, 10, 50), dtype='float32'), np.eye(4)).to_filename(in_file)
    mask = np.zeros((10, 10, 10), dtype='uint8')
    mask[:5] = 1
    mask_file = tmp_path / 'rapidtide_desc-processed_mask.nii.gz'
    nb.Nifti1Image(mask, np.eye(4)).to_filename(mask_file)
    kwargs = {'in_file': str(in_file), 'nprocs': 4}
    return {
        'rapidtide': Rapidtide(brainmask=str(mask_file), datatstep=2.0, **kwargs),
        'retrolagtcs': RetroLagTCS(
            maskfile=str(mask_file),
            lagtimesfile=str(mask_file),
            lagtcgeneratorfile=str(mask_file),
            **kwargs,
        ),
        'retroregress': RetroRegress(datafileroot=str(tmp_path / 'rapidtide'), **kwargs),
    }


def _set_shm(monkeypatch, tmp_path, total, free=None):
    from collections import namedtuple

    from fmripost_rapidtide.interfaces import rapidtide

    usage = namedtuple('usage', 'total used free')
    free = total if free is None else free
    monkeypatch.setattr(rapidtide, 'SHM_DIR', str(tmp_path))
    monkeypatch.setattr(
        rapidtide.shutil,
        'disk_usage',
        lambda _: usage(total, total - free, free),
    )


@pytest.mark.parametrize(
    ('command', 'fallback'),
    [
        ('rapidtide', '--nosharedmem'),
        ('retrolagtcs', '--nprocs 1'),
        ('retroregress', '--nprocs 1'),
    ],
)
def test_shared_memory_fallback(tmp_path, monkeypatch, command, fallback):
    """The commands avoid shared memory when their share of it is too small."""

    def check(total, free=None, **inputs):
        interface = _make_shm_interfaces(tmp_path)[command]
        interface.inputs.trait_set(**inputs)
        _set_shm(monkeypatch, tmp_path, total, free)
        interface._check_shm()
        return fallback in interface.cmdline

    needed = _make_shm_interfaces(tmp_path)[command]._shm_needed()
    # At least the masked data, in double precision
    assert needed > 500 * 50 * 8

    assert not check(total=needed)
    assert check(total=needed - 1)
    # Other jobs have used some of it, or may yet
    assert check(total=needed * 2, free=needed - 1)
    assert not check(total=needed * 2, shm_jobs=2)
    assert check(total=needed * 2 - 1, shm_jobs=2)


def test_shared_memory_unused(tmp_path, monkeypatch):
    """A single process doesn't use shared memory, and other systems have no /dev/shm."""
    from fmripost_rapidtide.interfaces import rapidtide

    interface = _make_shm_interfaces(tmp_path)['rapidtide']
    interface.inputs.nprocs = 1
    _set_shm(monkeypatch, tmp_path, total=0)
    interface._check_shm()
    assert '--nosharedmem' not in interface.cmdline

    interface.inputs.nprocs = 4
    monkeypatch.setattr(rapidtide, 'SHM_DIR', str(tmp_path / 'missing'))
    interface._check_shm()
    assert '--nosharedmem' not in interface.cmdline


def test_shared_memory_bus_error(tmp_path, monkeypatch):
    """A bus error is reported as such, not as a missing output."""
    interface = _make_shm_interfaces(tmp_path)['rapidtide']
    _set_shm(monkeypatch, tmp_path, total=2**40)
    # The rest of the command line is a comment
    interface._cmd = 'sh -c "kill -7 $$" #'
    with pytest.raises(RuntimeError, match='ran out of shared memory'):
        interface.run(cwd=str(tmp_path))


def test_get_shm_jobs(monkeypatch):
    from fmripost_rapidtide import config
    from fmripost_rapidtide.utils.utils import get_shm_jobs

    for nprocs, omp_nthreads, n_jobs in ((20, 10, 2), (8, 8, 1), (4, 8, 1), (7, 2, 3)):
        monkeypatch.setattr(config.nipype, 'nprocs', nprocs)
        monkeypatch.setattr(config.nipype, 'omp_nthreads', omp_nthreads)
        assert get_shm_jobs() == n_jobs
