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


def _load_runs(delay_map_files, weight_files):
    """Load the runs' delay maps and weights in the delay space, as (voxels, runs) arrays.

    Returns the first map's image too, whose grid the outputs are written on.
    """
    import nibabel as nb
    import numpy as np

    if len(delay_map_files) != len(weight_files):
        raise ValueError('Each delay map needs one weight map.')

    images = [nb.load(path) for path in delay_map_files]
    reference = images[0]
    for path, img in zip(delay_map_files, images, strict=True):
        same_shape = img.shape[:3] == reference.shape[:3]
        if not same_shape or not np.allclose(img.affine, reference.affine):
            raise ValueError(f'{path} is not on the grid of {delay_map_files[0]}.')

    delay_maps = np.stack([img.get_fdata().ravel() for img in images], axis=1)
    weights = np.stack([nb.load(path).get_fdata().ravel() for path in weight_files], axis=1)
    return reference, delay_maps, weights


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
    method = traits.Enum(
        'mean',
        'weighted-mean',
        'pca',
        mandatory=True,
        desc='How to combine the maps',
    )
    strengths = InputMultiObject(
        File(exists=True),
        desc=(
            "Masked maps of the runs' maximum correlations, resampled as the delay maps "
            '(needed by weighted-mean)'
        ),
    )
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
        from fmripost_rapidtide.utils.delays import combine_delay_maps

        reference, delay_maps, weights = _load_runs(self.inputs.delay_maps, self.inputs.weights)
        strengths = None
        if isdefined(self.inputs.strengths):
            _, strengths, _ = _load_runs(self.inputs.strengths, self.inputs.weights)

        combined, mask, metadata = combine_delay_maps(
            delay_maps,
            weights,
            self.inputs.method,
            min_runs=self.inputs.min_runs if isdefined(self.inputs.min_runs) else None,
            strengths=strengths,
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


class _RunDelaysInputSpec(BaseInterfaceInputSpec):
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


class _DelayMapSpreadOutputSpec(TraitedSpec):
    out_spread = File(exists=True, desc="Standard deviation of the runs' delays, in seconds")
    out_spread_mask = File(exists=True, desc='Voxels valid in at least two runs')
    out_coverage = File(exists=True, desc='Number of runs valid in each voxel')
    out_coverage_mask = File(exists=True, desc='Voxels valid in at least one run')


class DelayMapSpread(SimpleInterface):
    """Map how much the runs' delays vary, and how many runs are valid, in each voxel.

    See :func:`~fmripost_rapidtide.utils.delays.delay_map_spread`.
    """

    input_spec = _RunDelaysInputSpec
    output_spec = _DelayMapSpreadOutputSpec

    def _run_interface(self, runtime):
        import numpy as np

        from fmripost_rapidtide.utils.delays import delay_map_spread

        reference, delay_maps, weights = _load_runs(self.inputs.delay_maps, self.inputs.weights)
        spread, coverage = delay_map_spread(delay_maps, weights)
        outputs = (
            ('out_spread', np.nan_to_num(spread), '_spread', 'float32'),
            ('out_spread_mask', coverage >= 2, '_spreadmask', 'uint8'),
            ('out_coverage', coverage, '_coverage', 'float32'),
            ('out_coverage_mask', coverage >= 1, '_coveragemask', 'uint8'),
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

        return runtime


class _DelaySimilarityInputSpecRPT(_RunDelaysInputSpec):
    run_labels = traits.List(
        traits.Str,
        mandatory=True,
        desc='Label of each run, in the order of the delay maps',
    )
    out_report = File(
        'delay_similarity.svg',
        usedefault=True,
        desc='Filename for the visual report',
    )


class _DelaySimilarityOutputSpecRPT(TraitedSpec):
    out_report = File(exists=True, desc='Filename for the visual report')


class DelaySimilarityRPT(SimpleInterface):
    """Plot how similar the delay maps of each pair of runs are, in the delay space.

    Left, the spatial correlation of the delays in the voxels valid in both runs; right,
    their median absolute difference, in seconds (see
    :func:`~fmripost_rapidtide.utils.delays.delay_map_agreement`).
    """

    input_spec = _DelaySimilarityInputSpecRPT
    output_spec = _DelaySimilarityOutputSpecRPT

    def _run_interface(self, runtime):
        import os

        from matplotlib.figure import Figure

        from fmripost_rapidtide.interfaces.reportlets import _plot_style
        from fmripost_rapidtide.utils.delays import delay_map_agreement

        labels = self.inputs.run_labels
        if len(labels) != len(self.inputs.delay_maps):
            raise ValueError('Each delay map needs one run label.')

        _, delay_maps, weights = _load_runs(self.inputs.delay_maps, self.inputs.weights)
        agreement = delay_map_agreement(delay_maps, weights)

        out_file = os.path.abspath(self.inputs.out_report)
        size = min(4 + 0.5 * len(labels), 9)
        with _plot_style():
            fig = Figure(figsize=(2 * size + 1, size), layout='constrained')
            _plot_agreement(fig, agreement, labels)
            fig.savefig(out_file)

        self._results['out_report'] = out_file
        return runtime


def _plot_agreement(fig, agreement, labels):
    """Draw the correlation and difference matrices of the runs' delay maps."""
    import numpy as np

    difference = agreement['difference']
    max_difference = 0.0
    if np.isfinite(difference).any():
        max_difference = float(np.nanmax(difference))

    panels = (
        ('correlation', 'Spatial correlation', 'RdBu_r', -1.0, 1.0),
        ('difference', 'Median absolute difference (s)', 'viridis', 0.0, max_difference),
    )
    n_runs = len(labels)
    for ax, (key, title, cmap, vmin, vmax) in zip(fig.subplots(1, 2), panels, strict=True):
        values = agreement[key]
        image = ax.imshow(
            np.ma.masked_invalid(values),
            cmap=cmap,
            vmin=vmin,
            vmax=max(vmax, vmin + 1e-3),
        )
        fig.colorbar(image, ax=ax, shrink=0.8)
        ax.set_title(title)
        ax.set_xticks(range(n_runs), labels, rotation=45, ha='right')
        ax.set_yticks(range(n_runs), labels)

        # Print the values in the cells, while they fit
        if n_runs > 12:
            continue

        for (row, column), value in np.ndenumerate(values):
            if not np.isfinite(value):
                continue

            # Light text on dark cells
            red, green, blue, _ = image.cmap(image.norm(value))
            luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
            ax.text(
                column,
                row,
                f'{value:.2f}',
                ha='center',
                va='center',
                fontsize=8,
                color='white' if luminance < 0.5 else 'black',
            )
