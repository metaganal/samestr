"""stats / filter / compare give identical output for every accepted input
format: float64 npz (SameStr), integer npz, strainsim cube.npz (`counts`) and
a covtools-style zarr store (needs the optional zarr package)."""

import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from samestr.utils.file_mapping import clade_path
from samestr.utils.utilities import (
    is_zarr_store, load_numpy_file, load_sample_names)

SAMPLES = ['S1', 'S2', 'S3', 'S4', 'S5']
N_POS = 60


def _counts():
    rng = np.random.default_rng(7)
    x = rng.poisson(6, size=(len(SAMPLES), N_POS, 4)).astype(np.uint16)
    x[:, :, 1:] //= 4                       # mostly one dominant allele
    x[0, :10] = 0                           # uncovered stretch
    x[2, 20:30, :] = 0
    return x


def _marker_db(root, clade):
    base = Path(str(root) + clade_path(clade, filebase=True) + '.positions.txt.gz')
    base.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(base, 'wt') as f:
        f.write('marker\tstart\tlength\n')
        f.write('m1\t0\t30\nm2\t30\t30\n')
    (Path(root) / 'db_manifest.json').write_text(json.dumps({
        'database': {'name': 'synthetic', 'version': '1'},
        'records': {'total_n_files': 1, 'total_n_clades': 1,
                    'total_n_markers': 2, 'total_n_positions': N_POS}}))
    (Path(root) / 'db_clades.json').write_text(
        json.dumps({'records': {clade: {}}}))
    (Path(root) / 'db_taxonomy.tsv').write_text('clade\ttaxonomy\n%s\tx\n' % clade)
    return str(root)


def _zarr(path, x, samples, complete=True, nucleotide=('A', 'C', 'G', 'T')):
    zarr = pytest.importorskip('zarr')
    g = zarr.open_group(str(path), mode='w')
    g.attrs['complete'] = complete
    g.attrs['samples_written'] = len(samples)
    g.create_array('coverage', data=x)
    g.create_array('sample', data=np.array(samples, dtype='U8'))
    g.create_array('position', data=np.arange(1, x.shape[1] + 1))
    g.create_array('nucleotide', data=np.array(nucleotide, dtype='U1'))


def _write(fmt, outdir, clade, x=None):
    """Write the array in format `fmt`; return (input file, names file)."""
    x = _counts() if x is None else x
    outdir.mkdir(parents=True, exist_ok=True)
    names = outdir / f'{clade}.names.txt'
    if fmt == 'float64':
        np.savez_compressed(outdir / f'{clade}.npz', x.astype(np.float64),
                            allow_pickle=True)
    elif fmt == 'uint16':
        np.savez_compressed(outdir / f'{clade}.npz', x, allow_pickle=True)
    elif fmt == 'int32':
        np.savez_compressed(outdir / f'{clade}.npz', x.astype(np.int32),
                            allow_pickle=True)
    elif fmt == 'counts':      # strainsim cube.npz + cube.samples.txt
        np.savez_compressed(outdir / f'{clade}.npz', counts=x)
        names = outdir / f'{clade}.samples.txt'
    elif fmt == 'zarr':
        _zarr(outdir / f'{clade}.zarr', x, SAMPLES)
        return outdir / f'{clade}.zarr', None
    if fmt != 'zarr':
        names.write_text(''.join(f'{s}\n' for s in SAMPLES))
    return outdir / f'{clade}.npz', names


FORMATS = ['float64', 'uint16', 'int32', 'counts', 'zarr']


def _run(cmd, fmt, tmp_path, clade='t__X', extra=()):
    inp, names = _write(fmt, tmp_path / fmt / 'in', clade)
    out = tmp_path / fmt / 'out'
    db = _marker_db(tmp_path / 'db', clade)
    args = [sys.executable, '-c', 'from samestr._entrypoints import samestr; samestr()', cmd, '--marker-dir', db, '--input-files', str(inp),
            '--output-dir', str(out), *extra]
    if names is not None:
        args += ['--input-names', str(names)]
    r = subprocess.run(args, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return out


def _skip_zarr(fmt):
    if fmt == 'zarr':
        pytest.importorskip('zarr')


@pytest.mark.parametrize('fmt', FORMATS[1:])
def test_stats_identical(fmt, tmp_path):
    _skip_zarr(fmt)
    ref = _run('stats', 'float64', tmp_path)
    out = _run('stats', fmt, tmp_path)
    assert (out / 't__X.aln_stats.txt').read_bytes() == \
        (ref / 't__X.aln_stats.txt').read_bytes()


@pytest.mark.parametrize('fmt', FORMATS[1:])
def test_filter_identical(fmt, tmp_path):
    _skip_zarr(fmt)
    extra = ['--marker-trunc-len', '3', '--sample-var-min-n-vcov', '2',
             '--samples-min-n-hcov', '1', '--samples-min-f-hcov', '0.1']
    ref = _run('filter', 'float64', tmp_path, extra=extra)
    out = _run('filter', fmt, tmp_path, extra=extra)
    a = np.load(ref / 't__X.npz')['arr_0']
    b = np.load(out / 't__X.npz')['arr_0']
    assert b.dtype == np.float64
    assert np.isnan(a).any()
    np.testing.assert_array_equal(a, b)
    assert (out / 't__X.names.txt').read_bytes() == \
        (ref / 't__X.names.txt').read_bytes()


@pytest.mark.parametrize('fmt', FORMATS[1:])
def test_compare_identical(fmt, tmp_path):
    _skip_zarr(fmt)
    ref = _run('compare', 'float64', tmp_path)
    out = _run('compare', fmt, tmp_path)
    ref_files = sorted(p.relative_to(ref) for p in ref.rglob('*')
                       if p.is_file() and p.name != 'command_log.json')
    assert ref_files
    for rel in ref_files:
        assert (out / rel).read_bytes() == (ref / rel).read_bytes(), rel


def test_strainsim_cube_name(tmp_path):
    """strainsim writes cube.npz + cube.samples.txt: clade is `cube`."""
    out = _run('stats', 'counts', tmp_path / 'c', clade='cube')
    ref = _run('stats', 'float64', tmp_path / 'f', clade='cube')
    assert (out / 'cube.aln_stats.txt').read_bytes() == \
        (ref / 'cube.aln_stats.txt').read_bytes()


def test_loader_formats(tmp_path):
    x = _counts()
    for fmt in ('float64', 'uint16', 'int32', 'counts'):
        inp, _ = _write(fmt, tmp_path / fmt, 't__X')
        y = load_numpy_file(str(inp))
        assert y.dtype.kind == ('f' if fmt == 'float64' else
                                'i' if fmt == 'int32' else 'u')
        np.testing.assert_array_equal(y, x)


def test_loader_npz_without_array_member(tmp_path):
    np.savez(tmp_path / 'bad.npz', other=np.zeros((1, 2, 4)))
    with pytest.raises(ValueError, match='arr_0, counts'):
        load_numpy_file(str(tmp_path / 'bad.npz'))


def test_loader_zarr(tmp_path):
    pytest.importorskip('zarr')
    x = _counts()
    inp, _ = _write('zarr', tmp_path, 't__X')
    assert is_zarr_store(inp)
    assert not is_zarr_store(tmp_path)
    y = load_numpy_file(str(inp))
    assert y.dtype == np.uint16
    np.testing.assert_array_equal(y, x)
    assert load_sample_names(None, str(inp)) == SAMPLES


def test_zarr_incomplete_and_nucleotide_order(tmp_path):
    pytest.importorskip('zarr')
    _zarr(tmp_path / 'inc.zarr', _counts(), SAMPLES, complete=False)
    with pytest.raises(ValueError, match='not marked complete'):
        load_numpy_file(str(tmp_path / 'inc.zarr'))
    _zarr(tmp_path / 'ord.zarr', _counts(), SAMPLES,
          nucleotide=('T', 'G', 'C', 'A'))
    with pytest.raises(ValueError, match='nucleotide order'):
        load_numpy_file(str(tmp_path / 'ord.zarr'))


def test_zarr_without_zarr_package(tmp_path, monkeypatch):
    """A store detected by its metadata, zarr missing: clear error."""
    store = tmp_path / 'x.zarr'
    store.mkdir()
    (store / 'zarr.json').write_text(json.dumps({'zarr_format': 3}))
    import builtins
    real = builtins.__import__

    def fake(name, *a, **k):
        if name == 'zarr':
            raise ImportError('no zarr')
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, '__import__', fake)
    with pytest.raises(ImportError, match='optional zarr package'):
        load_numpy_file(str(store))


def test_zarr_detected_without_extension(tmp_path):
    pytest.importorskip('zarr')
    _zarr(tmp_path / 'store', _counts(), SAMPLES)
    assert is_zarr_store(tmp_path / 'store')
    assert load_numpy_file(str(tmp_path / 'store')).shape == (5, N_POS, 4)
