"""
The compiled per-column kernel (inStrain.profile._pileup) must give exactly the same results as
the pure-Python loop it replaced (tests/reference_profile.py), including the seeded rarefied
clonality draws.
"""

import os
from collections import defaultdict

import numpy as np
import pandas as pd
import pysam
import pytest

import inStrain
import inStrain.profile.profile_utilities
import inStrain.profile.snv_utilities
import tests.reference_profile as reference

from tests.test_utils import BTO
from tests.test_hot_loops import _first_scaffolds, _make_R2M

KWARGS = {'min_cov': 5, 'rarefied_coverage': 50, 'min_freq': 0.05, 'min_snp': 10, 'min_base_quality': 30}
SEED = 7


def _run(process_bam_sites, bam, scaffold, start, end, seq, R2M, store_everything):
    """Run one implementation of process_bam_sites on a split; return everything it fills"""
    mLen = len(seq)
    out = {
        'covT': {}, 'clonT': {}, 'clonTR': {}, 'p2c': {},
        'read_to_snvs': defaultdict(inStrain.profile.profile_utilities._dlist),
        'snv2mm2counts': {}, 'Stable': defaultdict(list),
        'pileup_counts': np.zeros(shape=(mLen, 4), dtype=int) if store_everything else None,
    }
    # Built the way 1.6.3's profile_controller builds it
    null_loc = os.path.join(os.path.dirname(inStrain.__file__), 'helper_files', 'NullModel.txt')
    null_model = inStrain.profile.snv_utilities.generate_snp_model(null_loc, fdr=1e-6)
    with pysam.AlignmentFile(bam) as samfile:
        iterator = samfile.pileup(scaffold, truncate=True, max_depth=100000, stepper='nofilter',
                                  compute_baq=True, ignore_orphans=True, ignore_overlaps=True,
                                  min_base_quality=KWARGS['min_base_quality'], start=start, stop=end + 1)
        process_bam_sites(scaffold, seq, iterator, out['covT'], out['clonT'], out['clonTR'], out['p2c'],
                          out['read_to_snvs'], out['snv2mm2counts'], out['Stable'], out['pileup_counts'],
                          mLen, null_model, R2M, np.random.default_rng(SEED), start=start,
                          store_everything=store_everything, **KWARGS)
    return out


def _assert_same(actual, expected):
    for name in ['covT', 'clonT', 'clonTR']:
        assert list(actual[name].keys()) == list(expected[name].keys()), name
        for mm in expected[name]:
            assert actual[name][mm].dtype == expected[name][mm].dtype, (name, mm)
            assert np.array_equal(actual[name][mm], expected[name][mm], equal_nan=True), (name, mm)

    assert actual['p2c'] == expected['p2c']

    pd.testing.assert_frame_equal(pd.DataFrame(actual['Stable']), pd.DataFrame(expected['Stable']))

    assert {mm: dict(r) for mm, r in actual['read_to_snvs'].items()} == \
           {mm: dict(r) for mm, r in expected['read_to_snvs'].items()}

    assert list(actual['snv2mm2counts'].keys()) == list(expected['snv2mm2counts'].keys())
    for pos, mm2counts in expected['snv2mm2counts'].items():
        assert {mm: c.tolist() for mm, c in actual['snv2mm2counts'][pos].items()} == \
               {mm: c.tolist() for mm, c in mm2counts.items()}, pos

    if expected['pileup_counts'] is not None:
        assert np.array_equal(actual['pileup_counts'], expected['pileup_counts'])


def _splits(bam, fasta, n_scaffolds, window):
    """(scaffold, start, end, seq) for the first windows of the first scaffolds with reads"""
    seqs = {r.name: r.sequence.upper() for r in pysam.FastxFile(fasta)}
    for scaffold in _first_scaffolds(bam, n_scaffolds):
        seq = seqs[scaffold]
        for start in range(0, min(len(seq), 2 * window), window):
            end = min(start + window, len(seq)) - 1
            yield scaffold, start, end, seq[start:end + 1]


@pytest.mark.parametrize('as_set', [False, True])
@pytest.mark.parametrize('store_everything', [False, True])
def test_kernel_matches_python_high_coverage(BTO, as_set, store_everything):
    """High-coverage scaffold: many reads per column, SNVs, linkage"""
    for scaffold, start, end, seq in _splits(BTO.highcov_bam, BTO.highcov_fasta, 1, 1500):
        R2M = _make_R2M(BTO.highcov_bam, scaffold)
        if as_set:
            R2M = set(R2M.keys())
        expected = _run(reference.process_bam_sites, BTO.highcov_bam, scaffold, start, end, seq, R2M, store_everything)
        actual = _run(inStrain.profile.profile_utilities.process_bam_sites, BTO.highcov_bam, scaffold, start, end,
                      seq, R2M, store_everything)
        assert len(expected['Stable']['position']) > 0
        _assert_same(actual, expected)


def test_kernel_matches_python_many_scaffolds(BTO):
    """Lower-coverage metagenome scaffolds, several splits each"""
    snvs = 0
    for scaffold, start, end, seq in _splits(BTO.bam1, BTO.fasta, 8, 4000):
        R2M = _make_R2M(BTO.bam1, scaffold)
        expected = _run(reference.process_bam_sites, BTO.bam1, scaffold, start, end, seq, R2M, False)
        actual = _run(inStrain.profile.profile_utilities.process_bam_sites, BTO.bam1, scaffold, start, end,
                      seq, R2M, False)
        _assert_same(actual, expected)
        snvs += len(expected['Stable']['position'])
    assert snvs > 0


def test_kernel_skips_reads_missing_from_R2M(BTO):
    """Reads that failed filtering (absent from R2M) are not counted"""
    scaffold, start, end, seq = next(_splits(BTO.highcov_bam, BTO.highcov_fasta, 1, 1500))
    R2M = _make_R2M(BTO.highcov_bam, scaffold)
    R2M = {name: mm for i, (name, mm) in enumerate(R2M.items()) if i % 3 != 0}
    expected = _run(reference.process_bam_sites, BTO.highcov_bam, scaffold, start, end, seq, R2M, False)
    actual = _run(inStrain.profile.profile_utilities.process_bam_sites, BTO.highcov_bam, scaffold, start, end,
                  seq, R2M, False)
    _assert_same(actual, expected)
