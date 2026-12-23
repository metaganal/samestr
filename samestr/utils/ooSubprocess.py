#!/usr/bin/env python3
import subprocess
import os
import multiprocessing
from concurrent.futures import (FIRST_EXCEPTION, ProcessPoolExecutor,
                                ThreadPoolExecutor, wait)
import sys
from tempfile import NamedTemporaryFile
from . import which
import functools
import traceback
import logging

LOG = logging.getLogger(__name__)


class ooSubprocessException(Exception):
    pass


class ooSubprocess:
    def __init__(self, tmp_dir='tmp-ooSubprocess/'):
        self.chain_cmds = []
        self.tmp_dir = tmp_dir
        makedirs(tmp_dir)
        self.current_process = None

    def ex(self,
           prog,
           args=[],
           get_output=False,
           get_out_pipe=False,
           out_fn=None,
           in_pipe=None,
           verbose=True,
           **kwargs):

        try:
            if not which.is_exe(prog):
                raise ooSubprocessException(
                    "Error [ex]: cannot find the program {} in the executable path!".format(prog))

            if isinstance(args, str):
                args = args.split()

            if not isinstance(args, list):
                args = [args]

            cmd = [prog] + args
            print_cmd = 'ooSubprocess: ' + ' '.join(cmd)
            if verbose and out_fn and (not get_output):
                print_stderr(print_cmd + ' > ' + out_fn)
            elif verbose:
                print_stderr(print_cmd)

            if get_output:
                result = subprocess.check_output(cmd, stdin=in_pipe, **kwargs)
            elif get_out_pipe:
                tmp_file = NamedTemporaryFile(dir=self.tmp_dir)
                p = subprocess.Popen(cmd, stdin=in_pipe,
                                     stdout=tmp_file, **kwargs)
                self.current_process = p
                return_code = p.wait()
                tmp_file.seek(0)
                if in_pipe is not None:
                    in_pipe.close()

                result = tmp_file
            elif out_fn:
                with open(out_fn, 'w') as ofile:
                    result = subprocess.check_call(cmd,
                                                   stdin=in_pipe,
                                                   stdout=ofile,
                                                   **kwargs)
            else:
                result = subprocess.check_call(cmd, stdin=in_pipe, **kwargs)

            return result
        except KeyboardInterrupt:
            if self.current_process is not None:
                self.current_process.terminate()
            raise

    def chain(self,
              prog,
              args=[],
              stop=False,
              in_pipe=None,
              get_output=False,
              get_out_pipe=False,
              out_fn=None,
              verbose=True,
              **kwargs):

        try:
            if not which.is_exe(prog):
                raise ooSubprocessException(
                    "Error [chain]: cannot find the program {} in the executable path!".format(prog))

            if in_pipe is None and self.chain_cmds != []:
                raise ooSubprocessException(
                    "The pipeline was not stopped before creating a new one! In cache: {} in the executable path!".format(' | '.join(self.chain_cmds)))
            if out_fn and not stop:
                raise ooSubprocessException(
                    'out_fn (output_file_name) is only specified when stop = True!'
                )

            if isinstance(args, str):
                args = args.split()

            if not isinstance(args, list):
                args = [args]
            cmd = [prog] + args

            print_cmd = ' '.join(cmd)
            if out_fn and (not get_output):
                print_cmd += ' > ' + out_fn
            self.chain_cmds.append(print_cmd)

            if stop:
                if in_pipe is None:
                    raise ooSubprocessException(
                        'No input process to create a pipeline!')

                if verbose:
                    print_stderr('ooSubprocess: ' +
                                 ' | '.join(self.chain_cmds))

                self.chain_cmds = []
                if get_output:
                    result = subprocess.check_output(
                        cmd, stdin=in_pipe, **kwargs)
                elif get_out_pipe:
                    tmp_file = NamedTemporaryFile(dir=self.tmp_dir)
                    p = subprocess.Popen(cmd,
                                         stdin=in_pipe,
                                         stdout=tmp_file,
                                         **kwargs)
                    self.current_process = p
                    return_code = p.wait()

                    if return_code != 0:
                        raise ooSubprocessException(
                            'Failed when executing the command: {}\n'
                            'return code: {}'.format(' | '.join(self.chain_cmds), return_code))
                    tmp_file.seek(0)
                    if in_pipe is not None:
                        in_pipe.close()

                    result = tmp_file
                elif out_fn:
                    with (open(out_fn, 'w')) as ofile:
                        result = subprocess.check_call(cmd,
                                                       stdin=in_pipe,
                                                       stdout=ofile,
                                                       **kwargs)
                else:
                    result = subprocess.check_call(
                        cmd, stdin=in_pipe, **kwargs)
            else:
                tmp_file = NamedTemporaryFile(dir=self.tmp_dir)
                p = subprocess.Popen(cmd, stdin=in_pipe,
                                     stdout=tmp_file, **kwargs)
                self.current_process = p
                return_code = p.wait()
                if return_code != 0:
                    raise ooSubprocessException(
                        'Failed when executing the command: {}\n'
                        'return code: {}'.format(' | '.join(self.chain_cmds), return_code))
                tmp_file.seek(0)
                if in_pipe is not None:
                    in_pipe.close()

                result = tmp_file
            return result
        except KeyboardInterrupt:
            if self.current_process is not None:
                self.current_process.terminate()
            raise

    def ftmp(self, ifn):
        return os.path.join(self.tmp_dir, os.path.basename(ifn))


def fdir(dir, ifn):
    return os.path.join(dir, os.path.basename(ifn))


def makedirs(dir):
    if not os.path.exists(dir):
        try:
            os.makedirs(dir)
        except OSError as e:
            if e.errno != 17:
                raise
            pass
    elif not os.path.isdir(dir):
        raise ooSubprocessException(
            'Error: {} is not a directory!'.format(dir))


def replace_ext(ifn, old_ext, new_ext):
    if ifn[len(ifn) - len(old_ext):] != old_ext:

        new_ifn = ifn + new_ext
    else:
        new_ifn = ifn[:len(ifn) - len(old_ext)] + new_ext
    return new_ifn


def splitext(ifn):
    basename = os.path.basename(ifn)
    if ifn.endswith('.tar.bz2'):
        ext = '.tar.bz2'
    elif ifn.endswith('.tar.gz'):
        ext = '.tar.gz'
    else:
        ext = basename.split('.')[-1]
        if ext != basename:
            ext = '.' + ext
    base = basename[:-len(ext)]
    for t in ['.sam', '.fastq', '.fasta', '.fna']:
        if base.endswith(t):
            ext = t + ext
            base = base[:-len(t)]
    return base, ext


def trace_unhandled_exceptions(f):
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        try:
            return f(*args, **kwargs)
        except:
            raise Exception(traceback.format_exc())

    return wrapper


class WorkerExit(ooSubprocessException):
    """A parallel worker called exit() / sys.exit() instead of returning."""


def _call_checked(func, arg):
    # sys.exit() in a multiprocessing.Pool worker is not caught by the pool:
    # the worker dies, its result never arrives and the parent waits forever.
    # Turned into an exception here, it reaches the parent like any error.
    try:
        return func(arg)
    except SystemExit as e:
        raise WorkerExit('%s exited with status %s' % (
            getattr(func, '__name__', func), e.code)) from None


def _run_parallel(func, args, nprocs, use_threads):
    """func over args on nprocs workers, results in input order.

    Fails instead of hanging: a worker that raises or exits fails the call,
    and a worker process that dies (e.g. killed for running out of memory)
    raises concurrent.futures.process.BrokenProcessPool. multiprocessing.Pool
    would wait forever for the lost result in both of the latter cases.
    On failure, queued tasks are cancelled and running workers terminated.
    """
    if use_threads:
        executor = ThreadPoolExecutor(max_workers=nprocs)
    else:
        # the same start method multiprocessing.Pool used
        executor = ProcessPoolExecutor(max_workers=nprocs,
                                       mp_context=multiprocessing.get_context())
    futures = [executor.submit(_call_checked, func, a) for a in args]
    try:
        # react to the first failure, not to the first one in input order
        done, _ = wait(futures, return_when=FIRST_EXCEPTION)
        for f in futures:
            if f in done:
                f.result()
        results = [f.result() for f in futures]
    except BaseException:
        procs = list((getattr(executor, '_processes', None) or {}).values())
        executor.shutdown(wait=False, cancel_futures=True)
        # do not wait for the other running tasks (hours, for a pileup)
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
        raise
    executor.shutdown(wait=True)
    return results


def parallelize(func, args, nprocs=1, use_threads=False):
    if nprocs > 1:
        results = _run_parallel(func, args, nprocs, use_threads)
    else:
        results = serialize(func, args)
    return [r for r in results if r is not None]


def parallelize_async(func, args, nprocs=1, use_threads=False):
    if nprocs > 1:
        results = _run_parallel(func, args, nprocs, use_threads)
    else:
        results = serialize(func, args)
    return [r for r in results if r is not None]


def serialize(func, args):
    results = []
    for arg in args:
        results.append(func(arg))
    return [r for r in results if r is not None]


def print_stderr(*args):
    sys.stderr.write(' '.join(map(str, args)) + '\n')
    sys.stderr.flush()


def print_stdout(*args):
    sys.stdout.write(' '.join(map(str, args)) + '\n')
    sys.stdout.flush()
