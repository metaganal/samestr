"""parallelize / parallelize_async: worker failures fail the call, never hang.

multiprocessing.Pool waited forever when a worker process died (e.g. killed
for running out of memory) or called exit(); `samestr convert` then sat
silently until the job's time limit.
"""

import os
import signal
import subprocess
import sys
import time
from concurrent.futures.process import BrokenProcessPool

import pytest

import samestr
from samestr.utils.ooSubprocess import WorkerExit, parallelize, parallelize_async


def _square(x):
    return x * x


def _none_for_odd(x):
    return None if x % 2 else x


def _exit_on_two(x):
    if x == 2:
        exit(1)
    return x


def _killed_on_two(x):
    if x == 2:
        os.kill(os.getpid(), signal.SIGKILL)
    return x


def _slow_unless_two(x):
    if x == 2:
        raise ValueError('boom')
    time.sleep(30)
    return x


@pytest.fixture(autouse=True)
def no_hang():
    """A regression hangs; fail it after a minute instead."""
    def timeout(*_):
        raise TimeoutError('parallel call hung')
    old = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(60)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, old)


@pytest.mark.parametrize('run', [parallelize, parallelize_async])
@pytest.mark.parametrize('use_threads', [False, True])
def test_results_in_order_without_none(run, use_threads):
    assert run(_square, list(range(8)), nprocs=3, use_threads=use_threads) == [x * x for x in range(8)]
    assert run(_none_for_odd, list(range(6)), nprocs=3, use_threads=use_threads) == [0, 2, 4]


@pytest.mark.parametrize('run', [parallelize, parallelize_async])
def test_serial(run):
    assert run(_square, [1, 2, 3], nprocs=1) == [1, 4, 9]


@pytest.mark.parametrize('run', [parallelize, parallelize_async])
@pytest.mark.parametrize('use_threads', [False, True])
def test_exit_in_worker_raises(run, use_threads):
    with pytest.raises(WorkerExit, match='_exit_on_two exited with status 1'):
        run(_exit_on_two, [1, 2, 3, 4], nprocs=2, use_threads=use_threads)


@pytest.mark.parametrize('run', [parallelize, parallelize_async])
def test_killed_worker_raises(run):
    with pytest.raises(BrokenProcessPool):
        run(_killed_on_two, [1, 2, 3, 4], nprocs=2)


def test_error_does_not_wait_for_running_tasks():
    start = time.monotonic()
    with pytest.raises(ValueError, match='boom'):
        parallelize_async(_slow_unless_two, [2, 1, 3], nprocs=3)
    assert time.monotonic() - start < 15


def _exit_while_sibling_runs(task):
    pid_file, fail = task
    if fail:
        while not os.path.exists(pid_file):
            time.sleep(0.01)
        exit(1)
    with open(pid_file + '.tmp', 'w') as f:
        f.write(str(os.getpid()))
    os.rename(pid_file + '.tmp', pid_file)
    time.sleep(30)


def test_failure_terminates_workers_and_process_exits(tmp_path):
    # the raise alone is not enough: at exit, python waits for live workers
    pid_file = str(tmp_path / 'sibling.pid')
    code = ('import sys, test_parallelize as t; '
            't.parallelize_async(t._exit_while_sibling_runs, '
            '[(sys.argv[1], True), (sys.argv[1], False)], nprocs=2)')
    path = [os.path.dirname(os.path.abspath(__file__)),
            os.path.dirname(os.path.dirname(os.path.abspath(samestr.__file__)))]
    with open(tmp_path / 'stderr', 'w+') as stderr:
        # no pipes: a surviving worker would hold them open past the timeout
        child = subprocess.run([sys.executable, '-B', '-c', code, pid_file],
                               env=dict(os.environ, PYTHONPATH=os.pathsep.join(path)),
                               stdout=subprocess.DEVNULL, stderr=stderr, timeout=15)
        stderr.seek(0)
        assert child.returncode == 1
        assert 'WorkerExit' in stderr.read()
    with pytest.raises(ProcessLookupError):
        os.kill(int(open(pid_file).read()), 0)


def test_later_failure_does_not_wait_for_earlier_task():
    signal.alarm(10)  # raises TimeoutError instead of the expected ValueError
    with pytest.raises(ValueError, match='boom'):
        parallelize_async(_slow_unless_two, [1, 2], nprocs=2)
