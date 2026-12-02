"""Console entry points for the scripts SameStr ships ([project.scripts]).

The scripts used to be installed with setup.py `scripts=`. For editable
installs built by uv (pixi, `uv pip install -e .`), setuptools writes the
temporary build environment's python into their shebang, which is gone after
the build ("bad interpreter"). Entry points get a launcher for the target
environment instead; each one runs the original script file from the package,
as if it had been executed directly.
"""

import os
import runpy
import sys

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))


def _run(relpath):
    path = os.path.join(_PKG_DIR, relpath)
    # as for `python <script>`: argv[0] and sys.path[0] are the script's
    sys.argv[0] = path
    sys.path.insert(0, os.path.dirname(path))
    runpy.run_path(path, run_name='__main__')


def samestr():
    _run('samestr')


def kpileup():
    _run(os.path.join('convert', 'kpileup.py'))


def kp2np():
    _run(os.path.join('convert', 'kp2np.py'))


def dump_file():
    _run(os.path.join('convert', 'dump_file.py'))


def filter_sam():
    _run(os.path.join('convert', 'filter_sam.py'))
