"""
The memory-mapped read table (inStrain.profile.read_table) must answer every lookup exactly as the
read -> mismatch dictionary it was built from, both in Python and in the compiled kernel.
"""

import pickle

import numpy as np
import pytest

import inStrain.profile.profile_utilities
from inStrain.profile.read_table import ReadLevelTable

from tests.test_utils import BTO
from tests.test_hot_loops import _make_R2M
from tests.test_pileup_kernel import _run, _assert_same, _splits

# Names that only differ in length or by a prefix, so the binary search's padding rules matter
TRICKY = {'r1': 0, 'r10': 3, 'r1/1': 1, 'r2': 7, 'a': 2, 'abc': 5, 'ab': 4, 'z' * 30: 9}
NOT_IN = ['r', 'r100', 'r1/', 'r3', 'abcd', 'b', '', 'z' * 29, 'z' * 31]


@pytest.fixture
def table_dir(tmp_path):
    return str(tmp_path)


def test_lookup_matches_dict(table_dir):
    sR2M = {'s1': dict(TRICKY), 's2': {'r1': 6, 'q': 1}, 'empty': {}}
    table = ReadLevelTable.build(sR2M, table_dir)
    for scaff, r2m in sR2M.items():
        reads = table.scaffold(scaff)
        assert len(reads) == len(r2m)
        for name, mm in r2m.items():
            assert reads.get(name) == mm and isinstance(reads.get(name), np.int64)
        for name in NOT_IN + (['q'] if scaff == 's1' else []):
            if name not in r2m:
                assert reads.get(name) is None, (scaff, name)
    with pytest.raises(KeyError):
        table.scaffold('missing')
    table.remove()


def test_lookup_from_sets(table_dir):
    table = ReadLevelTable.build({'s1': set(TRICKY), 's2': set()}, table_dir)
    reads = table.scaffold('s1')
    assert all(reads.get(name) == 0 for name in TRICKY)
    assert all(reads.get(name) is None for name in NOT_IN)
    assert len(table.scaffold('s2')) == 0
    table.remove()


def test_table_pickles_without_its_arrays(table_dir):
    table = ReadLevelTable.build({'s1': dict(TRICKY)}, table_dir)
    table.scaffold('s1')
    data = pickle.dumps(table)
    assert len(data) < 1000
    copy = pickle.loads(data)
    assert copy.scaffold('s1').get('r10') == 3
    table.remove()


def test_build_with_no_reads(table_dir):
    table = ReadLevelTable.build({'s1': {}, 's2': {}}, table_dir)
    assert len(table.scaffold('s1')) == 0
    table.remove()


def _table_reads(R2M, table_dir, as_set=False):
    source = set(R2M) if as_set else R2M
    return ReadLevelTable.build({'scaff': source}, table_dir).scaffold('scaff')


@pytest.mark.parametrize('as_set', [False, True])
def test_kernel_with_table_matches_dict(BTO, table_dir, as_set):
    """Profiling a split with the table gives what profiling it with the dictionary gives"""
    for scaffold, start, end, seq in _splits(BTO.highcov_bam, BTO.highcov_fasta, 1, 1500):
        R2M = _make_R2M(BTO.highcov_bam, scaffold)
        # Drop some reads, so lookups that miss are covered too
        R2M = {name: mm for i, (name, mm) in enumerate(R2M.items()) if i % 3 != 0}
        source = set(R2M) if as_set else R2M
        expected = _run(inStrain.profile.profile_utilities.process_bam_sites, BTO.highcov_bam, scaffold,
                        start, end, seq, source, False)
        actual = _run(inStrain.profile.profile_utilities.process_bam_sites, BTO.highcov_bam, scaffold,
                      start, end, seq, _table_reads(R2M, table_dir, as_set), False)
        assert len(expected['Stable']['position']) > 0
        _assert_same(actual, expected)


def test_kernel_with_table_many_scaffolds(BTO, table_dir):
    for scaffold, start, end, seq in _splits(BTO.bam1, BTO.fasta, 8, 4000):
        R2M = _make_R2M(BTO.bam1, scaffold)
        expected = _run(inStrain.profile.profile_utilities.process_bam_sites, BTO.bam1, scaffold,
                        start, end, seq, R2M, False)
        actual = _run(inStrain.profile.profile_utilities.process_bam_sites, BTO.bam1, scaffold,
                      start, end, seq, _table_reads(R2M, table_dir), False)
        _assert_same(actual, expected)
