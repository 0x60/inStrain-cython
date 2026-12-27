"""
make_coverage_table adds up coverage and clonality one mm level at a time (CumulativeClons for
clonality), instead of starting over at every level. It must give exactly the table 1.6.3 gave:
CumulativeClons gives the values get_basewise_clons gives, in the same order, so means match.
"""

import numpy as np
import pandas as pd
import pytest
import scipy.stats
from collections import defaultdict

import inStrain.profile.snv_utilities

import inStrain.profile.profile_utilities as pu


def _levels(seed, length, mms, sorted_index=True):
    """A clonT-like dict: mm -> float32 Series over a random subset of positions"""
    rng = np.random.default_rng(seed)
    clonT = {}
    for i, mm in enumerate(mms):
        density = [0.9, 0.6, 0.0, 0.3, 0.05][i % 5] # one level is empty
        positions = np.flatnonzero(rng.random(length) < density)
        if not sorted_index:
            positions = rng.permutation(positions)
        values = (rng.random(len(positions)) * 0.9 + 0.05).astype('float32')
        clonT[mm] = pd.Series(values, index=positions, dtype='float32')
    return clonT


@pytest.mark.parametrize('sorted_index', [True, False])
def test_cumulative_clons_match_get_basewise_clons(sorted_index):
    mms = [0, 1, 2, 4, 5, 9, 12]
    clonT = _levels(1, 5000, mms, sorted_index=sorted_index)
    cumulative = pu.CumulativeClons(clonT)
    # Ask for levels clonT has, levels between them, and levels below and above all of them
    for MM in [-1, 0, 1, 2, 3, 4, 5, 6, 9, 12, 20]:
        expected = pu.get_basewise_clons(clonT, MM)
        actual = cumulative.upto(MM)
        assert actual.dtype == np.float64
        assert actual.tolist() == expected, MM
        if len(expected) > 0:
            assert np.mean(actual) == np.mean(expected)
            assert np.median(actual) == np.median(expected)


def test_cumulative_clons_empty():
    assert len(pu.CumulativeClons({}).upto(3)) == 0
    empty = {0: pd.Series(dtype='float32'), 2: pd.Series(dtype='float32')}
    assert len(pu.CumulativeClons(empty).upto(3)) == 0


def test_cumulative_clons_needs_increasing_mm():
    cumulative = pu.CumulativeClons(_levels(2, 100, [0, 1]))
    cumulative.upto(1)
    with pytest.raises(AssertionError):
        cumulative.upto(0)


# 1.6.3's make_coverage_table, verbatim but for the module prefixes
def _make_coverage_table_163(covT, clonT, clonTR, lengt, scaff, SNPTable, null_model,
                        min_freq=0.05, debug=False):
    '''
    Add information to the table
    Args:
        covT: list of coverage values
        lengt: length of scaffold
        scaff: name of scaffold
        Wdb: windows to process over (NOT YET SUPPORTED)
    '''
    table = defaultdict(list)
    for mm in sorted(list(covT.keys())):

        covs = pu.mm_counts_to_counts_shrunk(covT, mm, fill_zeros=int(lengt))

        if len(covs) == 0:
            covs = pd.Series([0]*lengt)

        nonzeros = np.count_nonzero(covs)

        # Get clonalities
        clons = pu.get_basewise_clons(clonT, mm)
        Rclons = pu.get_basewise_clons(clonTR, mm)

        counted_bases = len(clons)
        rarefied_bases = len(Rclons)
        SNS_count, SNV_count, div_site_count, con_snps, pop_snps = \
                    inStrain.profile.snv_utilities.calc_snps(
                                        SNPTable, mm, null_model,
                                        min_freq=min_freq)

        assert len(covs) == lengt, [covs, lengt, mm]

        # fill in all coverage information
        table['scaffold'].append(scaff)
        table['length'].append(lengt)
        table['breadth'].append(nonzeros/lengt)
        table['coverage'].append(np.mean(covs))
        table['coverage_median'].append(int(np.median(covs)))
        table['coverage_std'].append(np.std(covs))
        table['coverage_SEM'].append(scipy.stats.sem(covs))

        if len(clons) > 0:
            mean_c = np.mean(clons)
            median_c = np.median(clons)
            table['nucl_diversity'].append(1-mean_c)
            table['nucl_diversity_median'].append(1-median_c)
        else:
            table['nucl_diversity'].append(np.nan)
            table['nucl_diversity_median'].append(np.nan)

        if len(Rclons) > 0:
            mean_c = np.mean(Rclons)
            median_c = np.median(Rclons)
            table['nucl_diversity_rarefied'].append(1-mean_c)
            table['nucl_diversity_rarefied_median'].append(1-median_c)
        else:
            table['nucl_diversity_rarefied'].append(np.nan)
            table['nucl_diversity_rarefied_median'].append(np.nan)

        table['breadth_minCov'].append(counted_bases / lengt)
        table['breadth_rarefied'].append(rarefied_bases / lengt)
        table['breadth_expected'].append(pu.estimate_breadth(table['coverage'][-1]))

        table['divergent_site_count'].append(div_site_count) # divergent_sites

        table['SNS_count'].append(SNS_count) # SNS_count
        table['SNV_count'].append(SNV_count)

        table['consensus_divergent_sites'].append(con_snps)
        table['population_divergent_sites'].append(pop_snps)

        if counted_bases == 0:
            table['conANI_reference'].append(0)
            table['popANI_reference'].append(0)
        else:
            table['conANI_reference'].append((counted_bases - con_snps)/ counted_bases)
            table['popANI_reference'].append((counted_bases - pop_snps)/ counted_bases)

        table['mm'].append(mm)

    return pd.DataFrame(table)


def test_coverage_table_unchanged():
    length = 4000
    mms = [0, 1, 2, 3, 5, 8]
    rng = np.random.default_rng(3)
    covT = {}
    for mm in mms:
        cov = pd.Series(rng.poisson(3, length), dtype='int32')
        covT[mm] = cov[cov > 0]
    # clonT and clonTR don't need the same levels as covT
    clonT = _levels(4, length, [0, 1, 3, 5, 8])
    clonTR = _levels(5, length, [1, 2, 6])
    SNPTable = pd.DataFrame({'position': [10, 10, 50, 70], 'mm': [0, 2, 1, 5],
                             'allele_count': [1, 2, 2, 1],
                             'class': ['SNS', 'con_SNV', 'pop_SNV', 'SNS']})

    actual = pu.make_coverage_table(covT, clonT, clonTR, length, 's', SNPTable, None)
    expected = _make_coverage_table_163(covT, clonT, clonTR, length, 's', SNPTable, None)
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
