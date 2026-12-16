"""Interfaces to combine rapidtide's delay maps across runs (``--combine-delays``)."""

from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    InputMultiObject,
    SimpleInterface,
    TraitedSpec,
    isdefined,
    traits,
)
from nipype.utils.filemanip import fname_presuffix


def _save_like(data, reference, in_file, suffix, newpath, dtype='float32'):
    import nibabel as nb
    import numpy as np

    img = nb.Nifti1Image(
        np.asarray(data, dtype=dtype).reshape(reference.shape[:3]),
        reference.affine,
        reference.header,
    )
    img.set_data_dtype(dtype)
    out_file = fname_presuffix(in_file, suffix=suffix, newpath=newpath)
    img.to_filename(out_file)
    return out_file


class _MaskDelayMapInputSpec(BaseInterfaceInputSpec):
    delay_map = File(exists=True, mandatory=True, desc="A run's delay map")
    mask = File(exists=True, mandatory=True, desc='Voxels whose delays are valid')


class _MaskDelayMapOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='The delay map, zero outside the mask')
    out_weight = File(exists=True, desc='The mask, as floats, to be resampled as the map')


class MaskDelayMap(SimpleInterface):
    """Zero a delay map outside its valid voxels, before it is resampled.

    The masked map and the mask are resampled with the same interpolation, so dividing
    one by the other averages only the delays of valid voxels.
    """

    input_spec = _MaskDelayMapInputSpec
    output_spec = _MaskDelayMapOutputSpec

    def _run_interface(self, runtime):
        import nibabel as nb
        import numpy as np

        img = nb.load(self.inputs.delay_map)
        mask = np.asanyarray(nb.load(self.inputs.mask).dataobj) > 0
        delays = np.nan_to_num(img.get_fdata()) * mask
        outputs = (
            ('out_file', delays, '_masked'),
            ('out_weight', mask, '_weight'),
        )
        for output, data, suffix in outputs:
            self._results[output] = _save_like(
                data,
                img,
                self.inputs.delay_map,
                suffix,
                runtime.cwd,
            )

        return runtime


class _CombineDelayMapsInputSpec(BaseInterfaceInputSpec):
    delay_maps = InputMultiObject(
        File(exists=True),
        mandatory=True,
        desc='Masked delay maps of the runs, resampled to the delay space',
    )
    weights = InputMultiObject(
        File(exists=True),
        mandatory=True,
        desc='Masks of the delay maps, resampled as the maps',
    )
    method = traits.Enum('mean', 'pca', mandatory=True, desc='How to combine the maps')
    min_runs = traits.Int(desc='Runs a voxel must be valid in (default: half of the runs)')


class _CombineDelayMapsOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='Combined delay map, zero outside its mask')
    out_weight = File(exists=True, desc='Mask of the combined map, as floats')
    out_mask = File(exists=True, desc='Mask of the combined map')
    metadata = traits.Dict(desc='Metadata of the combined map')


class CombineDelayMaps(SimpleInterface):
    """Combine the delay maps of several runs (see :func:`~.utils.delays.combine_delay_maps`)."""

    input_spec = _CombineDelayMapsInputSpec
    output_spec = _CombineDelayMapsOutputSpec

    def _run_interface(self, runtime):
        import nibabel as nb
        import numpy as np

        from fmripost_rapidtide.utils.delays import combine_delay_maps

        if len(self.inputs.delay_maps) != len(self.inputs.weights):
            raise ValueError('Each delay map needs one weight map.')

        images = [nb.load(path) for path in self.inputs.delay_maps]
        reference = images[0]
        for path, img in zip(self.inputs.delay_maps, images, strict=True):
            same_shape = img.shape[:3] == reference.shape[:3]
            if not same_shape or not np.allclose(img.affine, reference.affine):
                raise ValueError(f'{path} is not on the grid of {self.inputs.delay_maps[0]}.')

        delay_maps = np.stack([img.get_fdata().ravel() for img in images], axis=1)
        weights = np.stack(
            [nb.load(path).get_fdata().ravel() for path in self.inputs.weights],
            axis=1,
        )
        combined, mask, metadata = combine_delay_maps(
            delay_maps,
            weights,
            self.inputs.method,
            min_runs=self.inputs.min_runs if isdefined(self.inputs.min_runs) else None,
        )
        metadata.update({'Units': 's'})

        outputs = (
            ('out_file', combined, '_combined', 'float32'),
            ('out_weight', mask, '_combinedweight', 'float32'),
            ('out_mask', mask, '_combinedmask', 'uint8'),
        )
        for output, data, suffix, dtype in outputs:
            self._results[output] = _save_like(
                data,
                reference,
                self.inputs.delay_maps[0],
                suffix,
                runtime.cwd,
                dtype=dtype,
            )

        self._results['metadata'] = metadata
        return runtime


class _FillDelayMapInputSpec(BaseInterfaceInputSpec):
    combined = File(
        exists=True,
        mandatory=True,
        desc="Combined delay map, resampled to the run's BOLD reference",
    )
    weight = File(exists=True, mandatory=True, desc='Mask of the combined map, resampled as it')
    run_delay_map = File(exists=True, mandatory=True, desc="The run's own delay map")


class _FillDelayMapOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc='The delay map to fit rapidtide with')
    out_mask = File(exists=True, desc='Where the combined delays were used')


class FillDelayMap(SimpleInterface):
    """Use the combined delays where they are defined, and the run's own elsewhere.

    The output is written on the grid of the run's delay map, which is the grid of the
    BOLD series rapidtide is fit on.
    """

    input_spec = _FillDelayMapInputSpec
    output_spec = _FillDelayMapOutputSpec

    def _run_interface(self, runtime):
        import nibabel as nb
        import numpy as np

        from fmripost_rapidtide.utils.delays import fill_delay_map

        run_img = nb.load(self.inputs.run_delay_map)
        combined_img = nb.load(self.inputs.combined)
        if combined_img.shape[:3] != run_img.shape[:3]:
            raise ValueError(
                f'{self.inputs.combined} is not on the grid of {self.inputs.run_delay_map}.'
            )

        delays, used = fill_delay_map(
            combined_img.get_fdata().ravel(),
            nb.load(self.inputs.weight).get_fdata().ravel(),
            np.nan_to_num(run_img.get_fdata()).ravel(),
        )
        outputs = (
            ('out_file', delays, '_combined', 'float32'),
            ('out_mask', used, '_combinedmask', 'uint8'),
        )
        for output, data, suffix, dtype in outputs:
            self._results[output] = _save_like(
                data,
                run_img,
                self.inputs.run_delay_map,
                suffix,
                runtime.cwd,
                dtype=dtype,
            )

        return runtime
