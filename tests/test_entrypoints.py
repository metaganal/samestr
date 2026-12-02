"""The installed commands start (launchers point at this environment's python).

Guards against setup.py `scripts=`, whose shebang pointed at uv's temporary
build environment in editable installs ("bad interpreter").
"""

import shutil
import subprocess

import pytest

COMMANDS = ['samestr', 'kpileup.py', 'kp2np.py', 'dump_file.py', 'filter_sam.py']


@pytest.mark.parametrize('cmd', COMMANDS)
def test_command_on_path(cmd):
    assert shutil.which(cmd), f'{cmd} is not on PATH'


def test_samestr_version():
    out = subprocess.run(['samestr', '--version'], capture_output=True, text=True, check=True)
    assert out.stdout.startswith('samestr-')


@pytest.mark.parametrize('cmd', ['kp2np.py', 'dump_file.py'])
def test_helper_help(cmd):
    out = subprocess.run([cmd, '--help'], capture_output=True, text=True, check=True)
    assert out.stdout.startswith('usage:')


def test_filter_sam_passes_header():
    out = subprocess.run(['filter_sam.py', '90', '40'], input='@SQ\tSN:x\tLN:1\n',
                         capture_output=True, text=True, check=True)
    assert out.stdout.startswith('@SQ')
    assert 'Warning' not in out.stderr
