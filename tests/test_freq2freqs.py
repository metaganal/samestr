"""samestr merge of already merged inputs (<clade>.npz + <clade>.names.txt)."""

import numpy as np

from samestr.merge.freq2freqs import freq2freqs


def _write(path, n_samples, value):
    np.savez_compressed(path, np.full((n_samples, 5, 4), value, dtype=float))


def test_merge_premerged_and_single_inputs(tmp_path):
    (tmp_path / 'a').mkdir()
    (tmp_path / 'b').mkdir()
    (tmp_path / 'out').mkdir()
    _write(tmp_path / 'a' / 't__X.npz', 1, 1)   # pre-merged, one sample
    _write(tmp_path / 'b' / 't__X.npz', 2, 2)   # pre-merged, two samples
    _write(tmp_path / 't__X.S4.npz', 1, 3)      # single sample from convert

    freq2freqs({
        'clade': 't__X',
        'output_dir': str(tmp_path / 'out'),
        'input_files': [
            [['S1'], str(tmp_path / 'a' / 't__X.npz')],
            [['S2', 'S3'], str(tmp_path / 'b' / 't__X.npz')],
            ['S4', str(tmp_path / 't__X.S4.npz')],
        ],
    })

    names = (tmp_path / 'out' / 't__X.names.txt').read_text().split()
    assert names == ['S1', 'S2', 'S3', 'S4']
    merged = np.load(tmp_path / 'out' / 't__X.npz')['arr_0']
    assert merged.shape == (4, 5, 4)
    assert merged[:, 0, 0].tolist() == [1, 2, 2, 3]
