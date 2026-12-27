"""
Equivalence tests for the columnar read filtering in filter_reads.

The columnar functions are checked against verbatim copies of the per-read dict implementation
they replaced (the `_reference_*` functions below), run on the bundled test BAMs.
"""

import functools
import json
import logging
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import pysam
import pytest
from numba import jit

import inStrain.filter_reads
import inStrain.logUtils
import inStrain.SNVprofile

from tests.test_utils import BTO

PAIRING_FILTERS = ['paired_only', 'non_discordant', 'all_reads']


# ---------------------------------------------------------------------------------------------
# Reference implementations (copied from inStrain 1.6.3 before the columnar change)
# ---------------------------------------------------------------------------------------------

v2o = {'min_read_ani':0, 'max_insert':1, 'min_insert':2, 'min_mapq':3}

def _reference_load_paired_reads(bam, scaffolds, **kwargs):
    # get_paired_reads_multi with one process and fewer scaffolds than ReadGroupSize
    # visits the scaffolds in this order
    with pysam.AlignmentFile(bam) as samfile:
        scaff2pair2info = {s: _reference_get_paired_reads(samfile, s)[0] for s in scaffolds}

    detailed_report = kwargs.get('detailed_mapping_info', False)
    priority_reads_loc = kwargs.get('priority_reads', None)
    tallys = {}
    if detailed_report:
        dRR = _reference_make_detailed_mapping_info(scaff2pair2info)
    priority_reads = inStrain.filter_reads.load_priority_reads(priority_reads_loc)
    scaff2pair2info = _reference_paired_read_filter(scaff2pair2info, priority_reads_set=priority_reads, tallys=tallys, **kwargs)
    scaff2pair2infoF, RR = _reference_filter_scaff2pair2info(scaff2pair2info, tallys,
                                                priority_reads_set=priority_reads,
                                                **kwargs)
    if detailed_report:
        return scaff2pair2infoF, RR, dRR
    else:
        return scaff2pair2infoF, RR

def _reference_filter_scaff2pair2info(scaff2pair2info, tallys={}, priority_reads_set=set(), **kwargs):
    '''
    Filter scaff2pair2info and generate a read report
    '''
    # Set up priority reads
    assert type(kwargs.get('priority_reads', 'none')) != type(set())
    priority_reads = priority_reads_set
    assert type(priority_reads) == type(set()), type(priority_reads)

    #item2order, to make it easier to read
    i2o = {'nm':0, 'insert_distance':1, 'mapq':2, 'length':3, 'reads':4, 'start':5, 'stop':6}

    # Calculate max insert
    max_insert_relative = kwargs.get('max_insert_relative', 3)
    median_insert = np.median([value[i2o['insert_distance']] for scaff, pair2info \
                    in scaff2pair2info.items() for pair, value in pair2info.items()\
                    if value[i2o['reads']] == 2])
    max_insert = median_insert * max_insert_relative

    # Get filter values
    values = {}
    values['min_mapq'] = kwargs.get('min_mapq', 2)
    values['max_insert'] = max_insert
    values['min_insert'] = kwargs.get('min_insert', 50)
    values['min_read_ani'] = kwargs.get('min_read_ani', 0.97)
    values['pairing_filter'] = kwargs.get('pairing_filter', 'paired_only')

    # Set up the filtered dictionary
    scaff2pair2mm = {}

    # Make tallys for individual scaffolds
    table = defaultdict(list)

    for scaff, pair2info in scaff2pair2info.items():
        # Do the tallys
        if scaff not in tallys:
            tallys[scaff] = defaultdict(int)

        # Initialize some columns
        for c in ["pass_pairing_filter", "pass_min_read_ani", "pass_max_insert",
                    "pass_min_insert", "pass_min_mapq", "filtered_pairs",
                    "filtered_singletons", "filtered_priority_reads"]:
            tallys[scaff][c] = 0

        scaff2pair2mm[scaff] = {}
        for pair, info in pair2info.items():
            _reference_update_tallys(tallys, pair, info, values, scaff, scaff2pair2mm, priority_reads)

        # Make into a table
        table['scaffold'].append(scaff)
        for key, value in tallys[scaff].items():
            table[key].append(value)


        if len(pair2info.keys()) > 0:
            # Do the means
            for i, att in enumerate(['mistmaches', 'insert_distance', 'mapq_score', 'pair_length']):
                table['mean_' + att].append(np.mean([info[i] for pair, info in pair2info.items()]))
            table['mean_PID'].append(np.mean([(1 - (float(info[i2o['nm']]) /
                                                    float(info[i2o['length']]))) for pair, info in pair2info.items()]))

            # Do a the medians
            table['median_insert'].append(np.median([info[i2o['insert_distance']] for pair, info in pair2info.items()]))
        else:
            for att in ['mistmaches', 'insert_distance', 'mapq_score', 'pair_length']:
                table['mean_' + att].append(np.nan)
            table['mean_PID'].append(np.nan)
            table['median_insert'].append(np.nan)

    try:
        Adb = pd.DataFrame(table)
    except:
        for k, v in table.items():
            print(k, len(v))
        assert False

    # Make tallys for all scaffolds
    table = defaultdict(list)
    table['scaffold'].append('all_scaffolds')

    CAdb = Adb[Adb['pass_pairing_filter'] > 0]
    total_reads = CAdb['pass_pairing_filter'].sum()

    for c in list(Adb.columns):
        if c == 'scaffold':
            pass
        elif c.startswith('mean_'):
            table[c].append(sum([v * m for v, m in zip(CAdb[c],
                                                       CAdb['pass_pairing_filter'])])/total_reads)
        elif c.startswith('median_'):
            table[c].append(sum([v * m for v, m in zip(CAdb[c],
                                                       CAdb['pass_pairing_filter'])])/total_reads)
        else:
            table[c].append(int(CAdb[c].sum()))
    adb = pd.DataFrame(table)

    # Concat
    Rdb = pd.concat([adb, Adb]).reset_index(drop=True)

    return  scaff2pair2mm, Rdb

def _reference_update_tallys(tallys, pair, info, values, scaffold, scaff2pair2mm, priority_reads):
    '''
    The meat of filter_scaff2pair2info
    '''
    i2o = {'nm':0, 'insert_distance':1, 'mapq':2, 'length':3, 'reads':4, 'start':5, 'stop':6}
    # Evaluate this pair
    tallys[scaffold]['pass_pairing_filter'] += 1
    f_results = _reference_evaluate_pair(info, np.zeros(4), values['min_read_ani'], values['min_mapq'], values['min_insert'],
                              values['max_insert'])

    # Tally the results for what filteres passed
    for name, index in v2o.items():
         tallys[scaffold]['pass_' + name] += f_results[index]

    # Tally the results for if the whole pair passed
    if f_results.sum() == 4:
        tallys[scaffold]['filtered_pairs'] += 1
        scaff2pair2mm[scaffold][pair] = info[0]

        if info[i2o['reads']] == 1:
            tallys[scaffold]['filtered_singletons'] += 1

        if pair in priority_reads:
            tallys[scaffold]['filtered_priority_reads'] += 1

@jit(nopython=True)
def _reference_evaluate_pair(info, f_results, min_read_ani, min_mapq, min_insert, max_insert):
    '''
    Return a list of the filters that this pair passes and fails

    Argumnets:
        info: np array listing info about this pair in the i2o order
        values: dictionary listing the filters to use when evaluting this pair

    Returns:
        f_resilts: np array listing which filters pass (1) and fail (0) in v2o order

    i2o = {'nm':0, 'insert_distance':1, 'mapq':2, 'length':3, 'reads':4, 'start':5, 'stop':6}
    v2o = {'min_read_ani':0, 'max_insert':1, 'min_insert':2, 'min_mapq':3}
    '''
    # Initialize results for this pair
    #f_results = np.zeros(4)

    # Handle PID
    PID = 1 - (float(info[0]) / float(info[3]))
    if PID > min_read_ani:
        f_results[0] = 1

    # Handle mapQ
    if info[2] > min_mapq:
        f_results[3] = 1

    # If this is a pair check insert distance:
    if ((info[4] == 2) & (info[1] != -1)):
        if info[1] > min_insert:
            f_results[2] = 1
        if info[1] < max_insert:
            f_results[1] = 1

    # Otherwise give those a pass
    else:
        f_results[1] = 1
        f_results[2] = 1

    return f_results

def _reference_paired_read_filter(scaff2pair2info, priority_reads_set=set(), tallys=None, **kwargs):
    '''
    Filter scaff2pair2info to keep / remove paired / unpaired reads
    '''
    assert type(kwargs.get('priority_reads', 'none')) != type(set())
    priority_reads = priority_reads_set
    pairing_filter = kwargs.get('pairing_filter', 'paired_only')
    scaff2pair2infoF = {}
    pair2scaffold = {}
    assert type(priority_reads) == type(set()), type(priority_reads)

    for scaff, p2i in scaff2pair2info.items():
        # Initilize this scaffold
        scaff2pair2infoF[scaff] = {}
        if tallys is not None:
            tallys[scaff] = defaultdict(int)
            for v in ['unfiltered_reads', 'unfiltered_pairs', 'unfiltered_singletons',
                      'unfiltered_priority_reads']:
                tallys[scaff][v] = 0

        for p, i in p2i.items():
            # Update tallys; info[4] = number of reads
            if tallys is not None:
                tallys[scaff]['unfiltered_reads'] += i[4]
                if i[4] == 2:
                    tallys[scaff]['unfiltered_pairs'] += 1
                if i[4] == 1:
                    tallys[scaff]['unfiltered_singletons'] += 1
                if p in priority_reads:
                    tallys[scaff]['unfiltered_priority_reads'] += 1

            # Determine if it's going to make it into the final set
            if pairing_filter == 'paired_only':
                if ((i[4] == 2) | (p in priority_reads)):
                    scaff2pair2infoF[scaff][p] = i

            elif pairing_filter == 'non_discordant':
                # Add it if it's not already in there
                if ((p not in pair2scaffold) | (p in priority_reads)):
                    scaff2pair2infoF[scaff][p] = i
                    pair2scaffold[p] = scaff

                # If it is already in there, that means its concordant, so delete it
                else:
                    del scaff2pair2infoF[pair2scaffold[p]][p]

            elif pairing_filter == 'all_reads':
                if p in pair2scaffold:
                    # Average the pairs
                    mi = _reference_merge_info(i, scaff2pair2infoF[pair2scaffold[p]][p])
                    scaff2pair2infoF[scaff][p] = mi
                    scaff2pair2infoF[pair2scaffold[p]][p] = mi

                else:
                    pair2scaffold[p] = scaff
                    scaff2pair2infoF[scaff][p] = i

            else:
                logging.error("Do not know paired read filter \"{0}\"; crashing now".format(pairing_filter))
                raise Exception

    return scaff2pair2infoF

def _reference_merge_info(i1, i2):
    #{'nm':0, 'insert_distance':1, 'mapq':2, 'length':3, 'reads':4, 'start':5, 'stop':6}
    return np.array([i1[0] + i2[0],
            -2,
            max([i1[2] + i2[2]]),
            i1[3] + i2[3],
            i1[4] + i2[4],
            -1,
            -1], dtype="int64")

def _reference_make_detailed_mapping_info(scaff2pair2info, pairTOinfo=None, version=2):
    '''
    Make a detailed pandas dataframe from pair2info
    '''
    if pairTOinfo is None:
        pairTOinfo = dict()
    if version == 2:
        i2o = {'mm':0, 'insert_dist':1, 'mapq':2, 'length':3, 'reads':4,
                'start':5, 'stop':6}
    elif version == 1:
        i2o = {'mm':0, 'insert_dist':1, 'mapq':2, 'length':3,}

    keepers = pairTOinfo.keys()
    report_keepers =  (len(keepers) > 0)

    table = defaultdict(list)
    for scaff, pair2info in scaff2pair2info.items():
        for pair, array in pair2info.items():
            table['read_pair'].append(pair)
            table['scaffold'].append(scaff)
            if report_keepers:
                table['pass_filters'].append(pair in keepers)

            for item, location in i2o.items():
                table[item].append(array[location])

    return pd.DataFrame(table)

def _reference_get_paired_reads(samfile, scaff):
    '''
    Filter reads from a .bam file

    Rhis gets all reads and lets you filter out pairs (or not) later.

    Returns:
        pair2info: dictionary of read pair -> (mismatches, insert distance (-1 if number of reads is not 2), mapq score (highest), combined length, number of reads,
                                                reference_position_0, reference_position_1 (only used for small things))
    '''
    log_message = inStrain.logUtils.get_worker_log('GetPairedReads', scaff, 'start')

    # item2order, to make things more readable
    i2o = {'nm':0, 'insert_distance':1, 'mapq':2, 'length':3, 'reads':4, 'start':5, 'stop':6}

    # Initialize
    pair2info = {} # Information on pairs

    try:
        iter = samfile.fetch(scaff)
    except ValueError:
        t = time.strftime('%m-%d %H:%M')
        log_message = "\n{1} DEBUG FAILURE FilterReads {0} is not in .bam file\n".format(scaff, t)
        return {}, log_message

    for read in iter:
        # get_blocks() gives the same first / last aligned position as get_reference_positions()
        # without building a list of every position
        blocks = read.get_blocks()

        # Dont use unmapped reads
        if blocks == []:
            continue
        first_pos = blocks[0][0]
        last_pos = blocks[-1][1] - 1

        # Add a read the first time you see it
        if read.query_name not in pair2info:
            pair2info[read.query_name] = np.array([read.get_tag('NM'),
                                            -1,
                                            read.mapping_quality,
                                            read.infer_query_length(),
                                            1,
                                            first_pos,
                                            last_pos], dtype="int64")

        # If we've seen this read's pair before
        elif read.query_name in pair2info:
            # Adjust the number of mismatches
            pair2info[read.query_name][i2o['nm']] = int(pair2info[read.query_name][i2o['nm']]) + int(read.get_tag('NM'))

            # Adjust the number of reads
            pair2info[read.query_name][i2o['reads']] += 1

            # Adjust the combined length
            pair2info[read.query_name][i2o['length']] += read.infer_query_length()

            # Adjust the mapQ
            pair2info[read.query_name][i2o['mapq']] = max(pair2info[read.query_name][i2o['mapq']], read.mapping_quality)

            # If the number of reads is 2, calculate insert size
            if pair2info[read.query_name][i2o['reads']] == 2:
                if last_pos > pair2info[read.query_name][i2o['start']]:
                    pair2info[read.query_name][i2o['insert_distance']] = last_pos - pair2info[read.query_name][i2o['start']]
                else:
                    pair2info[read.query_name][i2o['insert_distance']] = pair2info[read.query_name][i2o['stop']] - first_pos

            # Otherwise get rid of insert distance
            else:
                pair2info[read.query_name][i2o['insert_distance']] = -1

            # Get rid of start and stop; not needed anymore
            pair2info[read.query_name][i2o['start']] = 0
            pair2info[read.query_name][i2o['stop']] = 0

    log_message += inStrain.logUtils.get_worker_log('GetPairedReads', scaff, 'end')

    return pair2info, log_message


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------

def _bams(BTO):
    # (bam, fasta) pairs; liver.bam has reads mapped to more than two scaffolds
    return [(BTO.bam1, BTO.fasta), (BTO.highcov_bam, BTO.highcov_fasta), (BTO.numbam, BTO.numfasta),
            (BTO.bbsam, BTO.bbfasta), (BTO.small_bam, BTO.small_fasta)]


def _scaffolds(fasta):
    return list(inStrain.filter_reads.load_fasta(fasta)[0]['scaffold'].unique())


def _reference_from_columnar_order(bam, scaff2reads):
    """The reference per-read dicts, with scaffolds in the same order as a columnar result"""
    with pysam.AlignmentFile(bam) as samfile:
        return {s: _reference_get_paired_reads(samfile, s)[0] for s in scaff2reads}


@functools.lru_cache(maxsize=None)
def _collected_reads(bam, fasta):
    """Columnar reads and the reference dicts, collected once per BAM (the filters don't change them)"""
    scaff2reads = inStrain.filter_reads.get_paired_reads_multi(bam, _scaffolds(fasta), processes=1)
    return scaff2reads, _reference_from_columnar_order(bam, scaff2reads)


def _assert_same_reads(scaff2reads, scaff2pair2info):
    """Columnar (names, info) equal the per-read dicts, in scaffold and read order"""
    assert list(scaff2reads.keys()) == list(scaff2pair2info.keys())
    for scaff, (names, info) in scaff2reads.items():
        expected = scaff2pair2info[scaff]
        assert names.astype(str).tolist() == list(expected.keys()), scaff
        assert info.shape == (len(expected), 7), scaff
        if len(expected) > 0:
            assert np.array_equal(info, np.array(list(expected.values()))), scaff


def _assert_same_Rdic(actual, expected):
    """Same scaffolds, reads, order and value types (they are written to JSON)"""
    assert list(actual.keys()) == list(expected.keys())
    for scaff in expected:
        assert list(actual[scaff].items()) == list(expected[scaff].items()), scaff
        assert [type(v) for v in actual[scaff].values()] == [type(v) for v in expected[scaff].values()], scaff
    helper = inStrain.SNVprofile._json_helper
    assert json.dumps(actual, default=helper) == json.dumps(expected, default=helper)


def _raises_or_returns(function, *args, **kwargs):
    try:
        return function(*args, **kwargs), None
    except KeyError as e:
        return None, e


# ---------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------

def test_get_paired_reads_matches_reference(BTO):
    """Per-scaffold names / info arrays hold the same reads, in order, as the per-read dicts"""
    for bam, fasta in _bams(BTO):
        with pysam.AlignmentFile(bam) as samfile:
            for scaffold in _scaffolds(fasta) + ['not_a_scaffold_in_the_bam']:
                expected, _ = _reference_get_paired_reads(samfile, scaffold)
                (names, info), _ = inStrain.filter_reads.get_paired_reads(samfile, scaffold)
                assert info.dtype == np.int32
                _assert_same_reads({scaffold: (names, info)}, {scaffold: expected})


@pytest.mark.parametrize('processes', [1, 3])
def test_get_paired_reads_multi_matches_reference(BTO, processes):
    for bam, fasta in _bams(BTO):
        scaff2reads = inStrain.filter_reads.get_paired_reads_multi(bam, _scaffolds(fasta), processes=processes)
        assert set(scaff2reads.keys()) == set(_scaffolds(fasta))
        _assert_same_reads(scaff2reads, _reference_from_columnar_order(bam, scaff2reads))


@pytest.mark.parametrize('pairing_filter', PAIRING_FILTERS)
@pytest.mark.parametrize('priority', [None, 'list', 'fastq'])
@pytest.mark.parametrize('filter_kwargs', [{}, {'min_read_ani': 0.9, 'min_mapq': 0, 'min_insert': 100,
                                                'max_insert_relative': 2}])
def test_filter_steps_match_reference(BTO, pairing_filter, priority, filter_kwargs):
    """paired_read_filter, filter_scaff2pair2info and make_detailed_mapping_info, step by step"""
    priority_loc = {None: None, 'list': BTO.readloc2, 'fastq': BTO.readloc}[priority]
    priority_reads = inStrain.filter_reads.load_priority_reads(priority_loc)
    kwargs = dict(filter_kwargs, pairing_filter=pairing_filter)
    for bam, fasta in _bams(BTO):
        scaff2reads, scaff2pair2info = _collected_reads(bam, fasta)

        pd.testing.assert_frame_equal(inStrain.filter_reads.make_detailed_mapping_info(scaff2reads),
                                      _reference_make_detailed_mapping_info(scaff2pair2info), check_exact=True)

        expected_tallys, actual_tallys = {}, {}
        expected, e_error = _raises_or_returns(_reference_paired_read_filter, scaff2pair2info,
                                               priority_reads_set=priority_reads, tallys=expected_tallys, **kwargs)
        actual, a_error = _raises_or_returns(inStrain.filter_reads.paired_read_filter, scaff2reads,
                                             priority_reads_set=priority_reads, tallys=actual_tallys, **kwargs)
        assert (e_error is None) == (a_error is None), (e_error, a_error)
        if e_error is not None:
            # 1.6.3 crashes on a read on more than two scaffolds with non_discordant
            assert pairing_filter == 'non_discordant'
            assert e_error.args == a_error.args
            continue
        _assert_same_reads(actual, expected)

        expected_Rdic, expected_RR = _reference_filter_scaff2pair2info(expected, expected_tallys,
                                                                       priority_reads_set=priority_reads, **kwargs)
        actual_Rdic, actual_RR = inStrain.filter_reads.filter_scaff2pair2info(actual, actual_tallys,
                                                                              priority_reads_set=priority_reads, **kwargs)
        _assert_same_Rdic(actual_Rdic, expected_Rdic)
        pd.testing.assert_frame_equal(actual_RR, expected_RR, check_exact=True)
        assert {s: dict(t) for s, t in actual_tallys.items()} == {s: dict(t) for s, t in expected_tallys.items()}


def _synthetic_reads(seed):
    """Reads on up to five scaffolds each, fewer with higher seeds; the test BAMs have none on more than two"""
    rng = np.random.default_rng(seed)
    pool = ['read_{0}'.format(i) for i in range(40 + 20 * seed)]
    scaff2reads = {}
    for s in range(6):
        names = list(rng.choice(pool, size=rng.integers(0, 25), replace=False))
        info = np.zeros((len(names), 7), dtype=np.int32)
        info[:, 0] = rng.integers(0, 8, len(names))
        info[:, 4] = rng.integers(1, 3, len(names))
        info[:, 1] = np.where(info[:, 4] == 2, rng.integers(20, 600, len(names)), -1)
        info[:, 2] = rng.integers(0, 45, len(names))
        info[:, 3] = rng.integers(60, 300, len(names))
        info[:, 5] = np.where(info[:, 4] == 1, rng.integers(0, 5000, len(names)), 0)
        info[:, 6] = np.where(info[:, 4] == 1, info[:, 5] + 150, 0)
        scaff2reads['scaffold_{0}'.format(s)] = (np.array(names, dtype=np.bytes_), info)
    scaff2pair2info = {s: {n: row.astype(np.int64) for n, row in zip(names.astype(str).tolist(), info)}
                       for s, (names, info) in scaff2reads.items()}
    return scaff2reads, scaff2pair2info


@pytest.mark.parametrize('seed', range(20))
@pytest.mark.parametrize('pairing_filter', PAIRING_FILTERS)
@pytest.mark.parametrize('priority', [False, True])
def test_reads_on_several_scaffolds_match_reference(seed, pairing_filter, priority):
    """Three- and four-way merges (all_reads) and 1.6.3's KeyError (non_discordant)"""
    scaff2reads, scaff2pair2info = _synthetic_reads(seed)
    priority_reads = {'read_{0}'.format(i) for i in range(0, 40, 3)} if priority else set()
    kwargs = {'pairing_filter': pairing_filter}

    expected_tallys, actual_tallys = {}, {}
    expected, e_error = _raises_or_returns(_reference_paired_read_filter, scaff2pair2info,
                                           priority_reads_set=priority_reads, tallys=expected_tallys, **kwargs)
    actual, a_error = _raises_or_returns(inStrain.filter_reads.paired_read_filter, scaff2reads,
                                         priority_reads_set=priority_reads, tallys=actual_tallys, **kwargs)
    assert (e_error is None) == (a_error is None), (e_error, a_error)
    if e_error is not None:
        assert e_error.args == a_error.args
        return
    _assert_same_reads(actual, expected)

    expected_Rdic, expected_RR = _reference_filter_scaff2pair2info(expected, expected_tallys,
                                                                   priority_reads_set=priority_reads, **kwargs)
    actual_Rdic, actual_RR = inStrain.filter_reads.filter_scaff2pair2info(actual, actual_tallys,
                                                                          priority_reads_set=priority_reads, **kwargs)
    _assert_same_Rdic(actual_Rdic, expected_Rdic)
    pd.testing.assert_frame_equal(actual_RR, expected_RR, check_exact=True)


def test_input_is_not_modified(BTO):
    """The filters can be run more than once on the same reads (test_filter_reads does)"""
    scaff2reads = inStrain.filter_reads.get_paired_reads_multi(BTO.bam1, _scaffolds(BTO.fasta), processes=1)
    before = {s: (names.copy(), info.copy()) for s, (names, info) in scaff2reads.items()}
    for pairing_filter in PAIRING_FILTERS:
        filtered = inStrain.filter_reads.paired_read_filter(scaff2reads, pairing_filter=pairing_filter)
        inStrain.filter_reads.filter_scaff2pair2info(filtered, {}, pairing_filter=pairing_filter)
    for s, (names, info) in scaff2reads.items():
        assert np.array_equal(names, before[s][0]) and np.array_equal(info, before[s][1])


@pytest.mark.parametrize('pairing_filter', PAIRING_FILTERS)
@pytest.mark.parametrize('priority', [False, True])
@pytest.mark.parametrize('detailed', [False, True])
def test_load_paired_reads_matches_reference(BTO, pairing_filter, priority, detailed):
    """End to end, one process (scaffolds are then returned in input order)"""
    kwargs = {'pairing_filter': pairing_filter, 'processes': 1, 'detailed_mapping_info': detailed}
    if priority:
        kwargs['priority_reads'] = BTO.readloc2
    scaffolds = _scaffolds(BTO.fasta)
    expected = _reference_load_paired_reads(BTO.bam1, scaffolds, **kwargs)
    actual = inStrain.filter_reads.load_paired_reads(BTO.bam1, scaffolds, **kwargs)
    assert len(actual) == len(expected)
    _assert_same_Rdic(actual[0], expected[0])
    pd.testing.assert_frame_equal(actual[1], expected[1], check_exact=True)
    if detailed:
        pd.testing.assert_frame_equal(actual[2], expected[2], check_exact=True)


@pytest.mark.parametrize('pairing_filter', PAIRING_FILTERS)
def test_load_paired_reads_multiprocess_matches_reference(BTO, pairing_filter):
    """
    End to end, several processes

    Scaffolds come back in the order workers finish (in 1.6.3 too), which changes row order and
    the last bits of the all_scaffolds means; compare scaffold rows by name
    """
    kwargs = {'pairing_filter': pairing_filter, 'processes': 3, 'priority_reads': BTO.readloc2,
              'detailed_mapping_info': True}
    scaffolds = _scaffolds(BTO.fasta)
    e_Rdic, e_RR, e_dRR = _reference_load_paired_reads(BTO.bam1, scaffolds, **kwargs)
    a_Rdic, a_RR, a_dRR = inStrain.filter_reads.load_paired_reads(BTO.bam1, scaffolds, **kwargs)

    assert a_Rdic == e_Rdic
    for s in e_Rdic:
        assert list(a_Rdic[s].items()) == list(e_Rdic[s].items()), s

    by_scaffold = lambda db: db.iloc[1:].set_index('scaffold').sort_index()
    pd.testing.assert_frame_equal(by_scaffold(a_RR), by_scaffold(e_RR), check_exact=True)
    pd.testing.assert_frame_equal(a_RR.iloc[:1], e_RR.iloc[:1], check_exact=False, rtol=1e-12)

    by_read = lambda db: db.sort_values(['scaffold', 'read_pair']).reset_index(drop=True)
    pd.testing.assert_frame_equal(by_read(a_dRR), by_read(e_dRR), check_exact=True)
