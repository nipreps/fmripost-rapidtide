# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright 2021 The NiPreps Developers <nipreps@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# We support and encourage derived works from this project, please read
# about our expectations at
#
#     https://www.nipreps.org/community/licensing/
#
"""ReportCapableInterfaces for segmentation tools."""

import os
import re
import time
from collections import Counter
from uuid import uuid4

from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    InputMultiObject,
    SimpleInterface,
    Str,
    TraitedSpec,
    isdefined,
    traits,
)
from nireports._vendored.svgutils.transform import fromstring
from nireports.reportlets.utils import compose_view, cuts_from_bbox, extract_svg

SUBJECT_TEMPLATE = """\
\t<ul class="elem-desc">
\t\t<li>Subject ID: {subject_id}</li>
\t\t<li>Functional series: {n_bold:d}</li>
{tasks}
\t\t<li>Standard output spaces: {std_spaces}</li>
\t\t<li>Non-standard output spaces: {nstd_spaces}</li>
\t</ul>
"""

FUNCTIONAL_TEMPLATE = """\
\t\t<details open>
\t\t<summary>Summary</summary>
\t\t<ul class="elem-desc">
\t\t\t<li>Original orientation: {ornt}</li>
\t\t\t<li>Repetition time (TR): {tr:.03g}s</li>
\t\t\t<li>Phase-encoding (PE) direction: {pedir}</li>
\t\t\t<li>Slice timing correction: {stc}</li>
\t\t\t<li>Susceptibility distortion correction: {sdc}</li>
\t\t\t<li>Registration: {registration}</li>
\t\t\t<li>Non-steady-state volumes: {dummy_scan_desc}</li>
\t\t</ul>
\t\t</details>
"""

ABOUT_TEMPLATE = """\t<ul>
\t\t<li>fMRIPost-rapidtide version: {version}</li>
\t\t<li>fMRIPost-rapidtide command: <code>{command}</code></li>
\t\t<li>Date preprocessed: {date}</li>
\t</ul>
</div>
"""


class SummaryOutputSpec(TraitedSpec):
    out_report = File(exists=True, desc='HTML segment containing summary')


class SummaryInterface(SimpleInterface):
    output_spec = SummaryOutputSpec

    def _run_interface(self, runtime):
        segment = self._generate_segment()
        fname = os.path.join(runtime.cwd, 'report.html')
        with open(fname, 'w') as fobj:
            fobj.write(segment)
        self._results['out_report'] = fname
        return runtime

    def _generate_segment(self):
        raise NotImplementedError


class SubjectSummaryInputSpec(BaseInterfaceInputSpec):
    subject_id = Str(desc='Subject ID')
    bold = InputMultiObject(
        traits.Either(File(exists=True), traits.List(File(exists=True))),
        desc='BOLD functional series',
    )
    std_spaces = traits.List(Str, desc='list of standard spaces')
    nstd_spaces = traits.List(Str, desc='list of non-standard spaces')


class SubjectSummary(SummaryInterface):
    input_spec = SubjectSummaryInputSpec
    output_spec = SummaryOutputSpec

    def _generate_segment(self):
        BIDS_NAME = re.compile(
            r'^(.*\/)?'
            '(?P<subject_id>sub-[a-zA-Z0-9]+)'
            '(_(?P<session_id>ses-[a-zA-Z0-9]+))?'
            '(_(?P<task_id>task-[a-zA-Z0-9]+))?'
            '(_(?P<acq_id>acq-[a-zA-Z0-9]+))?'
            '(_(?P<rec_id>rec-[a-zA-Z0-9]+))?'
            '(_(?P<run_id>run-[a-zA-Z0-9]+))?'
        )

        # Add list of tasks with number of runs
        bold_series = self.inputs.bold if isdefined(self.inputs.bold) else []
        bold_series = [s[0] if isinstance(s, list) else s for s in bold_series]

        counts = Counter(
            BIDS_NAME.search(series).groupdict()['task_id'][5:] for series in bold_series
        )

        tasks = ''
        if counts:
            header = '\t\t<ul class="elem-desc">'
            footer = '\t\t</ul>'
            lines = [
                '\t\t\t<li>Task: {task_id} ({n_runs:d} run{s})</li>'.format(
                    task_id=task_id, n_runs=n_runs, s='' if n_runs == 1 else 's'
                )
                for task_id, n_runs in sorted(counts.items())
            ]
            tasks = '\n'.join([header] + lines + [footer])

        return SUBJECT_TEMPLATE.format(
            subject_id=self.inputs.subject_id,
            n_bold=len(bold_series),
            tasks=tasks,
            std_spaces=', '.join(self.inputs.std_spaces),
            nstd_spaces=', '.join(self.inputs.nstd_spaces),
        )


class AboutSummaryInputSpec(BaseInterfaceInputSpec):
    version = Str(desc='FMRIPREP version')
    command = Str(desc='FMRIPREP command')
    # Date not included - update timestamp only if version or command changes


class AboutSummary(SummaryInterface):
    input_spec = AboutSummaryInputSpec

    def _generate_segment(self):
        return ABOUT_TEMPLATE.format(
            version=self.inputs.version,
            command=self.inputs.command,
            date=time.strftime('%Y-%m-%d %H:%M:%S %z'),
        )


class _FCInflationPlotInputSpecRPT(BaseInterfaceInputSpec):
    fcinflation_file = File(
        exists=True,
        mandatory=True,
        desc='FC inflation time series',
    )
    repetition_time = traits.Float(
        desc='Repetition time, in seconds, to plot the windows in seconds',
    )
    window = traits.Float(
        21.6,
        usedefault=True,
        desc='Length of the sliding windows, in seconds',
    )
    out_report = File(
        'fcinflation_reportlet.svg',
        usedefault=True,
        desc='Filename for the visual report generated by Nipype.',
    )


class _FCInflationPlotOutputSpecRPT(TraitedSpec):
    out_report = File(
        exists=True,
        desc='Filename for the visual report generated by Nipype.',
    )


class FCInflationPlotRPT(SimpleInterface):
    """Plot functional connectivity inflation over the scan, before and after denoising."""

    input_spec = _FCInflationPlotInputSpecRPT
    output_spec = _FCInflationPlotOutputSpecRPT

    def _run_interface(self, runtime):
        import numpy as np
        import pandas as pd
        from matplotlib.figure import Figure

        out_file = os.path.abspath(self.inputs.out_report)

        df = pd.read_table(self.inputs.fcinflation_file)
        x = np.arange(df.shape[0], dtype=float)
        xlabel = 'Sliding window'
        if isdefined(self.inputs.repetition_time):
            x *= self.inputs.repetition_time
            xlabel = 'Start of the sliding window (s)'

        series = [
            ('preprocessed', 'Preprocessed', '#257de0'),
            ('denoised', 'Denoised', '#f47230'),
        ]
        with _plot_style():
            fig = Figure(figsize=(9, 3.6), layout='constrained')
            ax = fig.subplots()
            changes = []
            for column, label, color in series:
                mean = df[f'{column}_mean'].to_numpy()
                std = df[f'{column}_std'].to_numpy()
                ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)
                ax.plot(x, mean, color=color, linewidth=1.5, label=f'{label} (mean \u00b1 SD)')
                half = mean.size // 2
                changes.append(f'{label} {mean[half:].mean() - mean[:half].mean():+.3f}')

            ax.axhline(0, color='0.6', linewidth=0.8)
            ax.set_xlim(x[0], x[-1])
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Mean connectivity (Fisher's z)")
            ax.set_title(
                'Connectivity between 100 cortical parcels, in '
                f'{self.inputs.window:g}-s sliding windows',
                loc='left',
            )
            ax.grid(axis='y', color='0.9', linewidth=0.8)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)

            # The legend and the change over the scan sit above the axes, clear of the data
            ax.legend(
                loc='lower right',
                bbox_to_anchor=(1, 1),
                ncol=2,
                frameon=False,
                borderaxespad=0.2,
            )
            # A figure-level label, so that the layout leaves room for it below the x label
            fig.supxlabel(
                'Change in mean connectivity, second half minus first half of the scan: '
                + ', '.join(changes),
                x=0.01,
                ha='left',
                fontsize=8,
                color='0.3',
            )
            fig.savefig(out_file)

        self._results['out_report'] = out_file
        return runtime


class _RegressorPlotInputSpecRPT(BaseInterfaceInputSpec):
    initial_regressor = File(
        exists=True,
        mandatory=True,
        desc=(
            "rapidtide's initial probe regressor (desc-initialmovingregressor_timeseries), "
            'with "prefilt" and "postfilt" columns'
        ),
    )
    initial_regressor_json = File(exists=True, mandatory=True, desc='Its sidecar')
    pass_regressors = File(
        exists=True,
        mandatory=True,
        desc=(
            "rapidtide's probe regressor in each pass "
            '(desc-oversampledmovingregressor_timeseries), one column per pass'
        ),
    )
    pass_regressors_json = File(exists=True, mandatory=True, desc='Its sidecar')
    passband = traits.Tuple(
        traits.Float,
        traits.Float,
        desc='Passband of the filter applied to the data and regressors, in Hz',
    )
    out_report = File(
        'regressor_report.svg',
        usedefault=True,
        desc='Filename for the visual report generated by Nipype.',
    )


class _RegressorPlotOutputSpecRPT(TraitedSpec):
    out_report = File(
        exists=True,
        desc='Filename for the visual report generated by Nipype.',
    )


class RegressorPlotRPT(SimpleInterface):
    """Plot rapidtide's probe regressor in each pass, and its power spectrum."""

    input_spec = _RegressorPlotInputSpecRPT
    output_spec = _RegressorPlotOutputSpecRPT

    def _run_interface(self, runtime):
        import numpy as np
        from matplotlib import colormaps
        from matplotlib.figure import Figure
        from scipy import signal

        out_file = os.path.abspath(self.inputs.out_report)

        series = []
        for tsv, sidecar in (
            (self.inputs.initial_regressor, self.inputs.initial_regressor_json),
            (self.inputs.pass_regressors, self.inputs.pass_regressors_json),
        ):
            columns, freq, start, data = _read_rapidtide_timeseries(tsv, sidecar)
            time = start + np.arange(data.shape[0]) / freq
            for i_col, column in enumerate(columns):
                series.append((column, time, data[:, i_col], freq))

        labels = {'prefilt': 'Initial, unfiltered', 'postfilt': 'Initial, filtered'}
        # Shades of one hue, light to dark, for the passes in order; the unfiltered
        # regressor is gray
        n_passes = sum(column not in labels for column, *_ in series)
        pass_colors = colormaps['Blues'](np.linspace(0.45, 0.95, max(n_passes, 1)))
        colors = {'prefilt': '0.65', 'postfilt': '#f47230'}

        with _plot_style():
            # A bare Figure draws with Agg, whatever the session's default backend
            fig = Figure(figsize=(12, 4), layout='constrained')
            ax_time, ax_freq = fig.subplots(1, 2, gridspec_kw={'width_ratios': [2.2, 1]})
            i_pass = 0
            for column, time, values, freq in series:
                if column in labels:
                    label, color = labels[column], colors[column]
                else:
                    label, color = f'Pass {column.removeprefix("pass")}', pass_colors[i_pass]
                    i_pass += 1

                std = values.std()
                zvalues = (values - values.mean()) / std if std > 0 else values * 0
                linewidth = 2 if column == series[-1][0] else 1
                ax_time.plot(time, zvalues, color=color, linewidth=linewidth, label=label)

                # Welch's method, with segments long enough to resolve 0.01 Hz
                freqs, spectrum = signal.welch(
                    zvalues,
                    fs=freq,
                    nperseg=min(zvalues.size, int(round(200 * freq))),
                )
                if spectrum.max() > 0:
                    spectrum /= spectrum.max()

                ax_freq.plot(freqs, spectrum, color=color, linewidth=linewidth)

            ax_time.set_xlabel('Time (s)')
            ax_time.set_ylabel('Regressor (z-scored)')
            ax_time.set_title('Probe regressor (sLFO estimate) in each pass', loc='left')
            ax_time.set_xlim(series[0][1][0], max(time[-1] for _, time, _, _ in series))
            ax_time.legend(loc='lower left', frameon=False, ncol=min(len(series), 5), fontsize=9)

            initial_freq = series[0][3]
            ax_freq.set_xlim(0, min(0.5, initial_freq / 2))
            if isdefined(self.inputs.passband) and self.inputs.passband[1] > 0:
                ax_freq.axvspan(*self.inputs.passband, color='0.92', zorder=0, label='Passband')
                ax_freq.legend(loc='upper right', frameon=False, fontsize=9)

            ax_freq.set_xlabel('Frequency (Hz)')
            ax_freq.set_ylabel('Power (normalized)')
            ax_freq.set_title('Power spectrum', loc='left')
            for ax in (ax_time, ax_freq):
                ax.grid(axis='y', color='0.9', linewidth=0.8)
                for side in ('top', 'right'):
                    ax.spines[side].set_visible(False)

            fig.savefig(out_file)

        self._results['out_report'] = out_file
        return runtime


def _read_rapidtide_timeseries(tsv, sidecar):
    """Read a headerless rapidtide time series and its sampling information."""
    import json

    import numpy as np

    with open(sidecar) as fobj:
        meta = json.load(fobj)

    data = np.atleast_2d(np.loadtxt(tsv, ndmin=2))
    columns = meta.get('Columns') or [f'column{i}' for i in range(data.shape[1])]
    return columns, float(meta['SamplingFrequency']), float(meta.get('StartTime', 0.0)), data


#: Matplotlib settings for every plot drawn here. Other reportlets (seaborn's, in
#: particular) change matplotlib's global style in the worker process, so each plot
#: sets its own style instead of inheriting whatever ran before it.
PLOT_STYLE = {
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'svg.fonttype': 'path',
}


# Name and color of each tissue in the figure of the masks
TISSUES = {
    'gm': ('Gray matter', '#3b9dff'),
    'wm': ('White matter', '#ff9f1c'),
    'csf': ('CSF', '#2ee66b'),
}
BRAIN_MASK_COLOR = '#ff4040'


def _plot_style():
    """Return a context that draws with matplotlib's defaults plus :data:`PLOT_STYLE`."""
    from matplotlib import style

    return style.context(['default', PLOT_STYLE])


class _HistogramInputSpecRPT(BaseInterfaceInputSpec):
    in_file = File(exists=True, mandatory=True, desc='Map whose values are counted')
    mask = File(exists=True, mandatory=True, desc='Mask of the voxels to count')
    xlabel = traits.Str('Value', usedefault=True, desc='What the values are, with units')
    label = traits.Str('Voxels', usedefault=True, desc='What the voxels in the mask are')
    out_report = File(
        'histogram_report.svg',
        usedefault=True,
        desc='Filename for the visual report generated by Nipype.',
    )


class _HistogramOutputSpecRPT(TraitedSpec):
    out_report = File(exists=True, desc='Filename for the visual report generated by Nipype.')


class HistogramRPT(SimpleInterface):
    """Plot a histogram of a map's values within a mask."""

    input_spec = _HistogramInputSpecRPT
    output_spec = _HistogramOutputSpecRPT

    def _run_interface(self, runtime):
        import nibabel as nb
        import numpy as np
        from matplotlib.figure import Figure
        from nilearn.image import resample_to_img

        out_file = os.path.abspath(self.inputs.out_report)
        img = nb.load(self.inputs.in_file)
        mask_img = nb.load(self.inputs.mask)
        if mask_img.shape[:3] != img.shape[:3] or not np.allclose(mask_img.affine, img.affine):
            mask_img = resample_to_img(mask_img, img, interpolation='nearest')

        data = np.asanyarray(img.dataobj)
        values = data[(np.asanyarray(mask_img.dataobj) > 0) & np.isfinite(data)]

        with _plot_style():
            fig = Figure(figsize=(6, 3.5), layout='constrained')
            ax = fig.subplots()
            ax.hist(values, bins=50, color='#257de0', alpha=0.8, label=self.inputs.label)
            ax.set_xlabel(self.inputs.xlabel)
            ax.set_ylabel('Number of voxels')
            ax.legend(frameon=False)
            ax.grid(axis='y', color='0.9', linewidth=0.8)
            ax.set_axisbelow(True)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)

            fig.savefig(out_file)

        self._results['out_report'] = out_file
        return runtime


class _TissueMasksInputSpecRPT(BaseInterfaceInputSpec):
    underlay = File(exists=True, mandatory=True, desc='BOLD reference')
    brainmask = File(exists=True, mandatory=True, desc='Brain mask')
    gm = File(exists=True, mandatory=True, desc='Gray matter mask')
    wm = File(exists=True, mandatory=True, desc='White matter mask')
    csf = File(exists=True, mandatory=True, desc='CSF mask')
    out_report = File(
        'tissue_masks_report.svg',
        usedefault=True,
        desc='Filename for the visual report generated by Nipype.',
    )


class _TissueMasksOutputSpecRPT(TraitedSpec):
    out_report = File(exists=True, desc='Filename for the visual report generated by Nipype.')


class TissueMasksRPT(SimpleInterface):
    """Show the masks rapidtide is run with over the BOLD reference.

    The tissue masks are filled, and the brain mask is outlined. The legend gives the size of
    each mask, and how many of the tissue masks' voxels are outside the brain mask, where
    rapidtide does not use them.
    """

    input_spec = _TissueMasksInputSpecRPT
    output_spec = _TissueMasksOutputSpecRPT

    def _run_interface(self, runtime):
        import matplotlib.pyplot as plt
        import nibabel as nb
        import numpy as np
        from matplotlib.colors import ListedColormap
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        from nilearn import plotting

        out_file = os.path.abspath(self.inputs.out_report)
        brain_img = nb.load(self.inputs.brainmask)
        brain = _load_mask(brain_img)
        labels = np.zeros(brain.shape, dtype=np.uint8)
        handles = [
            Line2D(
                [],
                [],
                color=BRAIN_MASK_COLOR,
                label=f'Brain mask ({brain.sum():,} voxels)',
            ),
        ]
        for i_tissue, (tissue, (name, color)) in enumerate(TISSUES.items()):
            mask = _load_mask(nb.load(getattr(self.inputs, tissue)))
            labels[mask] = i_tissue + 1
            handles.append(Patch(color=color, label=f'{name} ({mask.sum():,} voxels)'))

        n_outside = int(((labels > 0) & ~brain).sum())
        brain_img = nb.Nifti1Image(brain.astype(np.uint8), brain_img.affine)
        labels_img = nb.Nifti1Image(labels, brain_img.affine)

        cuts = cuts_from_bbox(brain_img, cuts=7)
        with _plot_style():
            fig = plt.figure(figsize=(15, 8.5), facecolor='k')
            for i_row, mode in enumerate(('z', 'x', 'y')):
                display = plotting.plot_roi(
                    labels_img,
                    bg_img=self.inputs.underlay,
                    display_mode=mode,
                    cut_coords=cuts[mode],
                    figure=fig,
                    axes=(0, 0.7 - 0.3 * i_row, 1, 0.29),
                    cmap=ListedColormap([color for _, color in TISSUES.values()]),
                    vmin=1,
                    vmax=len(TISSUES),
                    alpha=0.6,
                    # A brighter background, so that the anatomy shows through the masks
                    dim=-1,
                    black_bg=True,
                    draw_cross=False,
                    colorbar=False,
                )
                display.add_contours(
                    brain_img,
                    levels=[0.5],
                    colors=BRAIN_MASK_COLOR,
                    linewidths=1.0,
                )

            fig.legend(
                handles=handles,
                loc='lower center',
                bbox_to_anchor=(0.5, 0.035),
                ncols=len(handles),
                frameon=False,
                labelcolor='w',
                fontsize=12,
            )
            fig.text(
                0.5,
                0.02,
                f'Tissue voxels outside the brain mask: {n_outside:,}',
                color='w',
                fontsize=12,
                ha='center',
            )
            fig.savefig(out_file, facecolor='k')
            plt.close(fig)

        self._results['out_report'] = out_file
        return runtime


def _load_mask(img):
    """Load a mask as a 3D boolean array (some have a fourth dimension of one volume)."""
    import numpy as np

    return np.asanyarray(img.dataobj).reshape(img.shape[:3]) > 0


class _StatisticalMapInputSpecRPT(BaseInterfaceInputSpec):
    overlay = File(
        exists=True,
        mandatory=True,
        desc='Map to plot',
    )
    underlay = File(
        exists=True,
        mandatory=True,
        desc='Underlay image',
    )
    mask = File(
        exists=True,
        mandatory=False,
        desc='Mask image',
    )
    cmap = traits.Str(
        'viridis',
        desc='Colormap',
        usedefault=True,
    )
    nonnegative = traits.Bool(
        False,
        usedefault=True,
        desc=(
            'The map cannot be negative, so its color scale starts at zero '
            '(rounding errors can make some values slightly negative)'
        ),
    )
    vmax_percentile = traits.Range(
        low=0.0,
        high=100.0,
        exclusive_low=True,
        desc=(
            'Limit the color scale to this percentile of the absolute values in the mask, '
            'so that a few extreme voxels do not wash out the rest of the map'
        ),
    )
    out_report = File(
        'statistical_map_report.svg',
        usedefault=True,
        desc='Filename for the visual report generated by Nipype.',
    )


class _StatisticalMapOutputSpecRPT(TraitedSpec):
    out_report = File(
        exists=True,
        desc='Filename for the visual report generated by Nipype.',
    )


class StatisticalMapRPT(SimpleInterface):
    """Create a reportlet for Rapidtide outputs."""

    input_spec = _StatisticalMapInputSpecRPT
    output_spec = _StatisticalMapOutputSpecRPT

    def _run_interface(self, runtime):
        from nilearn import image, masking, plotting

        out_file = os.path.abspath(self.inputs.out_report)

        if isdefined(self.inputs.mask):
            mask_img = image.load_img(self.inputs.mask)
            overlay_img = masking.unmask(
                masking.apply_mask(self.inputs.overlay, self.inputs.mask),
                self.inputs.mask,
            )
            # since the moving image is already in the fixed image space we
            # should apply the same mask
            underlay_img = image.load_img(self.inputs.underlay)
        else:
            overlay_img = image.load_img(self.inputs.overlay)
            underlay_img = image.load_img(self.inputs.underlay)
            mask_img = image.threshold_img(overlay_img, 1e-3)

        n_cuts = 7
        cuts = cuts_from_bbox(mask_img, cuts=n_cuts)
        order = ('z', 'x', 'y')
        out_files = []

        # Plot each cut axis
        plot_params = {}
        if self.inputs.nonnegative:
            plot_params['symmetric_cbar'] = False
            plot_params['vmin'] = 0

        if isdefined(self.inputs.vmax_percentile):
            plot_params['vmax'] = _robust_vmax(
                overlay_img,
                mask_img,
                self.inputs.vmax_percentile,
            )
        for mode in list(order):
            plot_params['display_mode'] = mode
            plot_params['cut_coords'] = cuts[mode]
            plot_params['title'] = None
            plot_params['cmap'] = self.inputs.cmap

            # Generate nilearn figure
            display = plotting.plot_stat_map(
                overlay_img,
                bg_img=underlay_img,
                # The default interpolation spreads small values around the mask
                resampling_interpolation='nearest',
                **plot_params,
            )

            svg = extract_svg(display, compress=False)
            display.close()

            # Find and replace the figure_1 id.
            svg = svg.replace('figure_1', f'{mode}-{uuid4()}', 1)
            out_files.append(fromstring(svg))

        compose_view(bg_svgs=out_files, fg_svgs=None, out_file=out_file)
        self._results['out_report'] = out_file
        return runtime


def _robust_vmax(overlay_img, mask_img, percentile):
    """Return a percentile of the absolute nonzero overlay values in the mask, for a color limit.

    Returns None, so that the plot chooses its own limit, if the mask holds no nonzero values.
    """
    import numpy as np

    data = np.asanyarray(overlay_img.dataobj)
    in_mask = np.asanyarray(mask_img.dataobj) > 0
    values = np.abs(data[in_mask & (data != 0) & np.isfinite(data)])
    if values.size == 0:
        return None

    vmax = float(np.percentile(values, percentile))
    return vmax if vmax > 0 else None
