"""
Equivalence tests for the profile hot-loop optimizations.

Each optimized function is checked against a verbatim copy of the implementation it replaced
(the `_reference_*` functions below), run on the bundled test data.
"""

from collections import defaultdict

import numpy as np
import pandas as pd
import pysam
import pytest

import inStrain.filter_reads
import inStrain.profile.linkage
import inStrain.profile.profile_utilities
import inStrain.profile.snv_utilities
import inStrain.GeneProfile
import inStrain.readComparer
import tests.reference_profile

from tests.test_utils import BTO

P2C = {'A': 0, 'C': 1, 'T': 2, 'G': 3}
MIN_BASE_QUALITY = 30
# Windows of the test BAMs that contain SNVs, deletions, and multiple mm levels
WINDOWS = [(0, 3000), (5000, 9000)]


# ---------------------------------------------------------------------------------------------
# Reference implementations (copied from inStrain 1.12.2 before optimization)
# ---------------------------------------------------------------------------------------------

def _reference_get_base_counts_mm(pileupcolumn, R2M):
    table = defaultdict(lambda: np.zeros(4, dtype=int))
    is_set = type(R2M) == type({})
    for pileupread in pileupcolumn.pileups:
        if not pileupread.is_del and not pileupread.is_refskip:
            try:
                if is_set:
                    table[R2M[pileupread.alignment.query_name]] \
                        [P2C[pileupread.alignment.query_sequence[pileupread.query_position]]] += 1
                elif pileupread.alignment.query_name in R2M:
                    table[0] \
                        [P2C[pileupread.alignment.query_sequence[pileupread.query_position]]] += 1
            except KeyError:
                pass
    return table


def _reference_linked_reads(pileupcolumn, bases, R2M):
    read_to_snvs = defaultdict(lambda: defaultdict(list))
    for pileupread in pileupcolumn.pileups:
        read_name = pileupread.alignment.query_name
        if not pileupread.is_del and not pileupread.is_refskip and read_name in R2M:
            mm = R2M[read_name] if type(R2M) == type({}) else 0
            val = pileupread.alignment.query_sequence[pileupread.query_position]
            if val in bases:
                read_to_snvs[mm][read_name].append(str(pileupcolumn.pos) + ":" + val)
    return read_to_snvs


def _reference_mm_counts_to_counts(MMcounts, maxMM=100):
    counts = None
    for mm, count in [(mm, count) for mm, count in MMcounts.items() if mm <= maxMM]:
        counts = count if counts is None else np.add(counts, count)
    return np.zeros(4, dtype=int) if counts is None else counts


def _reference_paired_read_info(samfile, scaff):
    pair2info = {}
    for read in samfile.fetch(scaff):
        if read.get_reference_positions() == []:
            continue
        elif read.query_name not in pair2info:
            pair2info[read.query_name] = np.array([read.get_tag('NM'), -1, read.mapping_quality,
                                                   read.infer_query_length(), 1,
                                                   read.get_reference_positions()[0],
                                                   read.get_reference_positions()[-1]], dtype="int64")
        else:
            info = pair2info[read.query_name]
            info[0] = int(info[0]) + int(read.get_tag('NM'))
            info[4] += 1
            info[3] += read.infer_query_length()
            info[2] = max(info[2], read.mapping_quality)
            if info[4] == 2:
                if read.get_reference_positions()[-1] > info[5]:
                    info[1] = read.get_reference_positions()[-1] - info[5]
                else:
                    info[1] = info[6] - read.get_reference_positions()[0]
            else:
                info[1] = -1
            info[5] = 0
            info[6] = 0
    return pair2info


def _reference_gene_coverage(gdb, covT):
    table = defaultdict(list)
    for mm, cov in inStrain.GeneProfile.iterate_covT_mms(covT):
        if len(cov) == 0:
            continue
        for i, row in gdb.iterrows():
            gcov = cov.loc[int(row['start']):int(row['end'])]
            gLen = abs(row['end'] - row['start']) + 1
            table['gene'].append(row['gene'])
            table['coverage'].append(gcov.sum() / gLen)
            table['breadth'].append(len(gcov) / gLen)
            table['mm'].append(mm)
    return pd.DataFrame(table)


def _reference_gene_clonality(gdb, clonT):
    table = defaultdict(list)
    for mm, cov in inStrain.GeneProfile.iterate_clonT_mms(clonT):
        if len(cov) == 0:
            continue
        for i, row in gdb.iterrows():
            gcov = cov.loc[int(row['start']):int(row['end'])]
            gLen = abs(row['end'] - row['start']) + 1
            table['gene'].append(row['gene'])
            table['nucl_diversity'].append(1 - gcov.mean())
            table['breadth_minCov'].append(len(gcov) / gLen)
            table['mm'].append(mm)
    return pd.DataFrame(table)


def _reference_mm2overlap(covT1, covT2, min_cov=5):
    mm2overlap, mm2coverage = {}, {}
    mms = sorted(set(covT1.keys()).union(set(covT2.keys())))
    cov1 = pd.Series(dtype='float64')
    cov2 = pd.Series(dtype='float64')
    for mm in mms:
        if mm in covT1:
            cov1 = cov1.add(covT1[mm], fill_value=0)
        if mm in covT2:
            cov2 = cov2.add(covT2[mm], fill_value=0)
        T1 = cov1[(cov1 >= min_cov)].index
        T2 = cov2[(cov2 >= min_cov)].index
        either = np.union1d(T1, T2)
        both = np.intersect1d(T1, T2, assume_unique=True)
        mm2overlap[mm] = both
        mm2coverage[mm] = len(both) / len(either) if len(either) > 0 else 0
    return mm2overlap, mm2coverage


def _reference_characterize_SNPs(gdb, Sdb, gene2sequence):
    from Bio.Seq import Seq, MutableSeq
    table = defaultdict(list)
    for i, row in Sdb.iterrows():
        db = gdb[(gdb['start'] <= row['position']) & (gdb['end'] >= row['position'])]
        if len(db) == 0:
            table['position'].append(row['position'])
            table['mutation_type'].append('I')
            table['mutation'].append('')
            table['gene'].append('')
        elif len(db) > 1:
            table['position'].append(row['position'])
            table['mutation_type'].append('M')
            table['mutation'].append('')
            table['gene'].append(','.join(db['gene'].tolist()))
        else:
            original_sequence = gene2sequence[db['gene'].tolist()[0]]
            if db['direction'].tolist()[0] == '-1':
                original_sequence = original_sequence.reverse_complement()
            snp_start = row['position'] - db['start'].tolist()[0]
            new_sequence = MutableSeq(str(original_sequence))
            new_sequence[snp_start] = row['con_base']
            if new_sequence[snp_start] == original_sequence[snp_start]:
                new_sequence[snp_start] = row['var_base']
            new_sequence = Seq(str(new_sequence))
            if db['direction'].tolist()[0] == '-1':
                old_aa_sequence = original_sequence.reverse_complement().translate()
                new_aa_sequence = new_sequence.reverse_complement().translate()
            else:
                old_aa_sequence = original_sequence.translate()
                new_aa_sequence = new_sequence.translate()
            mut_type = 'S'
            mut = 'S:' + str(snp_start)
            for aa in range(0, len(old_aa_sequence)):
                if new_aa_sequence[aa] != old_aa_sequence[aa]:
                    mut_type = 'N'
                    mut = 'N:' + str(old_aa_sequence[aa]) + str(snp_start) + str(new_aa_sequence[aa])
                    break
            table['position'].append(row['position'])
            table['mutation_type'].append(mut_type)
            table['mutation'].append(mut)
            table['gene'].append(db['gene'].tolist()[0])
    return pd.DataFrame(table)


def _reference_gene_snp_counts(gdb, xdb):
    table = defaultdict(list)
    for mm in sorted(xdb['mm'].unique()):
        fdb = xdb[xdb['mm'] <= mm].sort_values('mm').drop_duplicates(subset=['scaffold', 'position'], keep='last')\
            .sort_values('position').set_index('position')
        for i, row in gdb.iterrows():
            gLen = abs(row['end'] - row['start']) + 1
            db = fdb.loc[int(row['start']):int(row['end'])]
            table['mm'].append(mm)
            table['gene'].append(row['gene'])
            table['gene_length'].append(gLen)
            table['divergent_site_count'].append(len(db))
            for name, is_type in zip(['SNS', 'SNV'], [db['allele_count'] == 1, db['allele_count'] > 1]):
                table['{0}_count'.format(name)].append(len(db[is_type]))
                for snp_type in ['N', 'S']:
                    table["{0}_{1}_count".format(name, snp_type)].append(
                        len(db[is_type & (db['mutation_type'] == snp_type)]))
    return pd.DataFrame(table)


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------

def _first_scaffolds(bam_loc, n=3):
    with pysam.AlignmentFile(bam_loc) as samfile:
        return [s for s in samfile.references if samfile.count(s) > 0][:n]


def _make_R2M(bam_loc, scaffold):
    """read pair -> mismatches, the same way filter_reads builds it (unfiltered)"""
    with pysam.AlignmentFile(bam_loc) as samfile:
        pair2info = _reference_paired_read_info(samfile, scaffold)
    return {name: int(info[0]) for name, info in pair2info.items()}


def _pileup(samfile, scaffold, start, stop):
    return samfile.pileup(scaffold, truncate=True, max_depth=100000, stepper='nofilter',
                          compute_baq=True, ignore_orphans=True, ignore_overlaps=True,
                          min_base_quality=MIN_BASE_QUALITY, start=start, stop=stop)


def _as_plain(mm2counts):
    return {int(mm): list(map(int, c)) for mm, c in mm2counts.items()}


# ---------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize('as_set', [False, True])
def test_get_base_counts_mm_matches_reference(BTO, as_set):
    """Bulk pileup accessors give the same per-mm base counts as per-read access"""
    bam = BTO.highcov_bam
    for scaffold in _first_scaffolds(bam):
        R2M = _make_R2M(bam, scaffold)
        if as_set:
            R2M = set(R2M.keys())
        with pysam.AlignmentFile(bam) as samfile:
            for start, stop in WINDOWS:
                for col in _pileup(samfile, scaffold, start, stop):
                    expected = _as_plain(_reference_get_base_counts_mm(col, R2M))
                    actual = _as_plain(inStrain.profile.profile_utilities.get_base_counts_mm(col, R2M))
                    assert actual == expected, (scaffold, col.pos)


def test_update_linked_reads_matches_reference(BTO):
    """Linked-read collection at SNV columns is unchanged (the Python oracle the kernel is tested against)"""
    bam = BTO.highcov_bam
    scaffold = _first_scaffolds(bam, 1)[0]
    R2M = _make_R2M(bam, scaffold)
    with pysam.AlignmentFile(bam) as samfile:
        for col in _pileup(samfile, scaffold, *WINDOWS[0]):
            bases = {'A', 'C', 'T', 'G'}
            expected = _reference_linked_reads(col, bases, R2M)
            actual = defaultdict(inStrain.profile.profile_utilities._dlist)
            MMcounts = inStrain.profile.profile_utilities.get_base_counts_mm(col, R2M)
            tests.reference_profile.update_linked_reads(actual, col, MMcounts, col.pos, bases, R2M)
            assert {k: dict(v) for k, v in actual.items()} == {k: dict(v) for k, v in expected.items()}


def test_cumulative_counts_match_reference():
    """Running cumulative mm counts equal mm_counts_to_counts at every level"""
    rng = np.random.default_rng(0)
    for _ in range(200):
        mms = sorted(rng.choice(20, size=rng.integers(1, 8), replace=False).tolist())
        MMcounts = {mm: rng.integers(0, 50, size=4) for mm in mms}
        cumulative = inStrain.profile.profile_utilities.cumulative_mm_counts(MMcounts)
        assert [mm for mm, _ in cumulative] == mms
        for mm, counts in cumulative:
            assert np.array_equal(counts, _reference_mm_counts_to_counts(MMcounts, mm))


def test_rarefied_clonality_is_seeded_and_unbiased():
    """Same seed -> same values; mean converges on the exact (non-rarefied) expectation"""
    counts = np.array([70, 20, 10, 0])
    draws_a = [inStrain.profile.snv_utilities.calculate_rarefied_clonality(
        counts, rarefied_coverage=50, rng=rng) for rng in [np.random.default_rng(1)] for _ in range(5)]
    draws_b = [inStrain.profile.snv_utilities.calculate_rarefied_clonality(
        counts, rarefied_coverage=50, rng=rng) for rng in [np.random.default_rng(1)] for _ in range(5)]
    assert draws_a == draws_b

    rng = np.random.default_rng(2)
    values = [inStrain.profile.snv_utilities.calculate_rarefied_clonality(counts, rarefied_coverage=50, rng=rng)
              for _ in range(20000)]
    # E[sum (k_i/n)^2] for multinomial k: sum(p_i^2) + sum(p_i (1 - p_i)) / n
    p = counts / counts.sum()
    expected = (p ** 2).sum() + (p * (1 - p)).sum() / 50
    assert abs(np.mean(values) - expected) < 0.002


def test_get_paired_reads_matches_reference(BTO):
    """Using reference_start / reference_end gives the same pair info"""
    for bam in [BTO.bam1, BTO.highcov_bam]:
        with pysam.AlignmentFile(bam) as samfile:
            for scaffold in _first_scaffolds(bam, 5):
                expected = _reference_paired_read_info(samfile, scaffold)
                actual, _ = inStrain.filter_reads.get_paired_reads(samfile, scaffold)
                assert actual.keys() == expected.keys()
                for name, info in expected.items():
                    assert np.array_equal(actual[name], info), name


def test_gene_coverage_and_clonality_match_reference(BTO):
    """Vectorized gene-level coverage / clonality equal the iterrows versions"""
    IS = inStrain.SNVprofile.SNVprofile(BTO.IS)
    scaff2geneinfo, _ = inStrain.GeneProfile.parse_genes(BTO.genes)
    covTs = IS.get('covT')
    clonTs = IS.get('clonT')
    checked = 0
    for scaffold, gdb in scaff2geneinfo.items():
        if scaffold not in covTs:
            continue
        for actual, expected in [
            (inStrain.GeneProfile.calc_gene_coverage(gdb, covTs[scaffold]),
             _reference_gene_coverage(gdb, covTs[scaffold])),
            (inStrain.GeneProfile.calc_gene_clonality(gdb, clonTs[scaffold]),
             _reference_gene_clonality(gdb, clonTs[scaffold])),
        ]:
            pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected.reset_index(drop=True),
                                          check_dtype=False, rtol=1e-12)
        checked += 1
        if checked >= 20:
            break
    assert checked > 0


def _snv_tables_with_genes(BTO, max_scaffolds=15):
    """(scaffold, gene table, gene sequences, cumulative SNV table) for test scaffolds with SNVs in genes"""
    IS = inStrain.SNVprofile.SNVprofile(BTO.IS1)
    snvs = IS.get('cumulative_snv_table')
    scaff2geneinfo, scaff2gene2sequence = inStrain.GeneProfile.parse_genes(BTO.genes)
    found = []
    for scaffold, Ldb in snvs.groupby('scaffold'):
        if scaffold in scaff2geneinfo and len(Ldb) > 0:
            found.append((scaffold, scaff2geneinfo[scaffold], scaff2gene2sequence[scaffold], Ldb))
        if len(found) >= max_scaffolds:
            break
    assert len(found) > 0
    return found


def test_characterize_snps_matches_full_translation(BTO):
    """Codon-only translation gives the same mutation calls as translating the whole gene"""
    for scaffold, gdb, gene2sequence, Ldb in _snv_tables_with_genes(BTO):
        Sdb = Ldb.sort_values('mm').drop_duplicates(subset=['scaffold', 'position'], keep='last') \
            .sort_index().drop(columns=['mm'])
        Sdb['position'] = Sdb['position'].astype(int)
        Sdb = Sdb[Sdb['allele_count'].astype(int) > 0]
        expected = _reference_characterize_SNPs(gdb, Sdb, gene2sequence)
        actual = inStrain.GeneProfile.characterize_SNPs(gdb, Sdb, gene2sequence)
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False)


def test_gene_snp_counts_match_reference(BTO):
    """Prefix-sum SNP counts per gene equal the per-gene .loc version"""
    for scaffold, gdb, gene2sequence, Ldb in _snv_tables_with_genes(BTO):
        sdb = inStrain.GeneProfile.Characterize_SNPs_wrapper(Ldb, gdb, gene2sequence)
        xdb = pd.merge(Ldb, sdb[['position', 'mutation_type', 'gene']], on=['position'], how='left') \
            .reset_index(drop=True)
        expected = _reference_gene_snp_counts(gdb, xdb)
        actual, _ = inStrain.GeneProfile.calc_gene_snp_counts(gdb, Ldb, sdb, gene2sequence, scaffold=scaffold)
        pd.testing.assert_frame_equal(actual[expected.columns], expected, check_dtype=False)


def test_mm2overlap_matches_reference(BTO):
    """Precomputed per-sample coverage masks give the same overlaps as the pairwise version"""
    IS1 = inStrain.SNVprofile.SNVprofile(BTO.IS1)
    IS2 = inStrain.SNVprofile.SNVprofile(BTO.IS2)
    covT1s, covT2s = IS1.get('covT'), IS2.get('covT')
    shared = sorted(set(covT1s.keys()) & set(covT2s.keys()))[:20]
    assert len(shared) > 0
    for scaffold in shared:
        expected_overlap, expected_cov = _reference_mm2overlap(covT1s[scaffold], covT2s[scaffold])
        actual_overlap, actual_cov = inStrain.readComparer.calc_mm2overlap_v3(covT1s[scaffold], covT2s[scaffold])
        assert actual_cov == expected_cov
        assert actual_overlap.keys() == expected_overlap.keys()
        for mm in expected_overlap:
            assert np.array_equal(np.asarray(actual_overlap[mm]), np.asarray(expected_overlap[mm]))
