"""Tests for fmripost_rapidtide.utils.bids."""

import json

from fmripost_rapidtide.utils.bids import (
    write_derivative_description,
)


def _write_description(root, description):
    root.mkdir(parents=True)
    (root / 'dataset_description.json').write_text(json.dumps(description))
    return root


def test_write_derivative_description_dataset_links(tmp_path):
    """GeneratedBy entries of linked derivatives are carried over."""
    deriv_dir = _write_description(
        tmp_path / 'fmriprep',
        {
            'Name': 'fMRIPrep',
            'BIDSVersion': '1.10.0',
            'DatasetType': 'derivative',
            'GeneratedBy': [{'Name': 'fMRIPrep', 'Version': '25.0.0'}],
        },
    )
    raw_dir = _write_description(tmp_path / 'raw', {'Name': 'raw', 'BIDSVersion': '1.10.0'})
    out_dir = tmp_path / 'out'
    out_dir.mkdir()

    write_derivative_description(
        raw_dir,
        out_dir,
        dataset_links={'raw': str(raw_dir), 'fmriprep': str(deriv_dir)},
    )

    desc = json.loads((out_dir / 'dataset_description.json').read_text())
    names = [entry['Name'] for entry in desc['GeneratedBy']]
    assert names == ['fMRIPost-rapidtide', 'fMRIPrep']
