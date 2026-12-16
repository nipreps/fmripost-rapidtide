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
