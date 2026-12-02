from os.path import isfile, join, basename
from os import remove, replace
from shutil import copyfile
import re
import subprocess

import logging

from samestr.utils import ooSubprocess

LOG = logging.getLogger(__name__)

# number of alignment records spot-checked for coordinate order when the
# header claims the BAM is sorted. Bounded so the check is O(1) per sample
# regardless of sequencing depth; `samtools index` (which fails on unsorted
# input) acts as the full verification afterwards.
SORT_CHECK_N_RECORDS = 100000


def _samtools_major_version():
    """Returns the samtools major version (0 for 0.1.x, 1 for 1.x, ...)."""
    p = subprocess.run(['samtools'], stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, universal_newlines=True)
    m = re.search(r'Version:\s*(\d+)\.', p.stderr + p.stdout)
    return int(m.group(1)) if m else 1


def samtools_sort(in_bam, out_bam, tmp_dir):
    """Coordinate-sorts in_bam into out_bam (samtools 0.1.19 and >=1.x)."""
    prefix = join(tmp_dir, basename(out_bam) + '.sorttmp')
    if _samtools_major_version() < 1:
        # 0.1.19: `-o` writes to stdout, positional prefix is used for tmp files
        with open(out_bam, 'wb') as ofile:
            subprocess.check_call(['samtools', 'sort', '-o', in_bam, prefix],
                                  stdout=ofile)
    else:
        subprocess.check_call(['samtools', 'sort', '-T', prefix,
                               '-o', out_bam, in_bam])


def is_coordinate_sorted(bam, n_records=SORT_CHECK_N_RECORDS):
    """Fast check whether a BAM is coordinate-sorted.

    Requires `@HD SO:coordinate` in the header, then verifies the order of
    the first `n_records` alignments against the @SQ order. Cost is bounded
    by n_records, not by BAM size.
    """
    header = subprocess.run(['samtools', 'view', '-H', bam],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            universal_newlines=True, check=True).stdout

    hd = [l for l in header.splitlines() if l.startswith('@HD')]
    if not hd or 'SO:coordinate' not in hd[0].split('\t'):
        return False

    ref_idx = {}
    for l in header.splitlines():
        if l.startswith('@SQ'):
            for field in l.split('\t'):
                if field.startswith('SN:'):
                    ref_idx[field[3:]] = len(ref_idx)

    last = (-1, -1)
    seen_unmapped = False
    with subprocess.Popen(['samtools', 'view', bam], stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL,
                          universal_newlines=True) as p:
        try:
            for i, line in enumerate(p.stdout):
                if i >= n_records:
                    break
                rname, pos = line.split('\t', 4)[2:4]
                if rname == '*':
                    # unmapped reads are placed at the end of sorted BAMs
                    seen_unmapped = True
                    continue
                if seen_unmapped or rname not in ref_idx:
                    return False
                cur = (ref_idx[rname], int(pos))
                if cur < last:
                    return False
                last = cur
        finally:
            p.kill()
    return True


def _index(bam):
    """Indexes bam. Returns True on success."""
    try:
        subprocess.check_call(['samtools', 'index', bam],
                              stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError:
        pass
    return isfile(bam + '.bai')


def _sort_in_place(bam, tmp_dir):
    unsorted = bam + '.unsorted'
    replace(bam, unsorted)
    try:
        samtools_sort(unsorted, bam, tmp_dir)
    finally:
        remove(unsorted)


def sam2bam(arg):
    """
        formats mapping files
        from sequence alignment format (sam)
        by filtering, converting, sorting,
        to binary sequence alignment format (bam),
        unless the bam already exists.
        Finally, bam files are indexed.
    """

    oosp = ooSubprocess.ooSubprocess(tmp_dir=arg['tmp_dir'])

    if not isfile(arg['sorted_bam']):

        # metaphlan
        if isfile(arg['sam']) and not isfile(arg['bam']):
            error_pipe = None
            LOG.debug('Converting: %s' % (arg['sam']))
            # decompress
            p1 = oosp.chain('dump_file.py',
                            args=['--input_file', arg['sam']],
                            stderr=error_pipe)

            # filter len
            p2 = oosp.chain(
                'filter_sam.py',
                args=[
                    str(int(arg['min_aln_identity'] * 100)),  # float
                    str(arg['min_aln_len'])
                ],
                in_pipe=p1,
                stderr=error_pipe)

            # sam to bam
            p3 = oosp.chain('samtools',
                            args=['view', '-bS', '-'],
                            in_pipe=p2,
                            stderr=error_pipe)

            # sort
            oosp.chain('samtools',
                    args=['sort', '-', '-o', arg['bname']],
                    in_pipe=p3,
                    stderr=error_pipe,
                    out_fn=arg['sorted_bam'],
                    stop=True)

        # motus / user-provided bam: may not be coordinate-sorted
        elif not isfile(arg['sam']) and isfile(arg['bam']):
            if is_coordinate_sorted(arg['bam']):
                LOG.debug('BAM appears sorted, copying: %s' % arg['bam'])
                copyfile(arg['bam'], arg['sorted_bam'])
            else:
                LOG.info('BAM not coordinate-sorted, sorting: %s' % arg['bam'])
                samtools_sort(arg['bam'], arg['sorted_bam'], arg['tmp_dir'])

        else:
            LOG.error('Error parsing input sam/bam files: [%s/%s]' % (arg['sam'], arg['bam']))
            exit(1)

        # check that file was generated
        if not isfile(arg['sorted_bam']):
            LOG.error('No output generated from sam/bam files: [%s/%s]' % (arg['sam'], arg['bam']))
            return None

    # index (also for sorted_bam left over from a previous run without .bai).
    # `samtools index` fails on unsorted input, so it doubles as a full sort
    # verification: if it fails (header lied / spot check missed), sort and retry.
    if not isfile(arg['sorted_bam'] + '.bai'):
        if not _index(arg['sorted_bam']):
            LOG.warning('Indexing failed, re-sorting: %s' % arg['sorted_bam'])
            _sort_in_place(arg['sorted_bam'], arg['tmp_dir'])
            if not _index(arg['sorted_bam']):
                LOG.error('Could not index BAM: %s' % arg['sorted_bam'])
                return None

    LOG.debug('Finished: %s' % arg['sorted_bam'])
    return arg
