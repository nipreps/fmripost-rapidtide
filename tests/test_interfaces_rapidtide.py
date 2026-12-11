"""Tests for fmripost_rapidtide.interfaces.rapidtide."""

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
