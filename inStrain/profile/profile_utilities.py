# Import packages
import os
import gc
import sys
import time
import zlib
import pysam
import scipy
import psutil
import random
import logging
import itertools
import resource
import traceback
import numpy as np
import pandas as pd
from tqdm import tqdm
import multiprocessing
import concurrent.futures
from subprocess import call
from concurrent import futures
from collections import defaultdict
from numba import jit

import inStrain.profile.linkage
import inStrain.profile._pileup
import inStrain.SNVprofile
import inStrain.readComparer
import inStrain.logUtils
import inStrain.GeneProfile
import inStrain.controller

from inStrain import __version__

'''
The following are globals used during processing
'''
P2C = {'A':0, 'C':1, 'T':2, 'G':3} # base -> position
C2P = {0:'A', 1:'C', 2:'T', 3:'G'} # position -> base
# Any fixed value; makes rarefied clonality reproducible between runs
RAREFY_SEED = 1712
# get_query_sequences() lower-cases bases of reverse-strand reads
P2C_STRANDED = {**P2C, **{b.lower(): i for b, i in P2C.items()}}

def profile_worker(task_queue, result_queue, null_model, bam, worker_args, read_table):
    '''
    A worker that profiles splits and merges scaffolds, for multi-processing

    Runs tasks from task_queue (see run_profile_task) and puts each result on result_queue,
    until it gets None

    Args:
        task_queue: A queue of tasks to grab
        result_queue: A queue to put results
        null_model: Used for SNP profiling (needs to be pre-generated)
        bam: Location of .bam file
        worker_args: Profile arguments, shared by every split
        read_table: ReadLevelTable of the filtered read pairs
    '''
    # Apply patch
    inStrain.controller.patch_mp_connection_bpo_17560()

    # Initilize the .bam file
    samfile = pysam.AlignmentFile(bam)

    while True:
        task = task_queue.get(True)
        if task is None:
            return
        result_queue.put(run_profile_task(task, samfile, null_model, worker_args, read_table))

_task_numbers = itertools.count(1)

def run_profile_task(task, samfile, null_model, worker_args, read_table):
    '''
    Run one task of BamProfileController

    Args:
        task: ('split', [profile_command]) to profile splits, or ('merge', [ScaffoldSplitObject])
            to merge scaffolds whose splits are all done. A profile_command whose .merge is a
            ScaffoldSplitObject is its scaffold's only split, and is merged right away
        samfile: A pre-initialized pysam.AlignmentFile

    Returns:
        (splits, Sprofiles, log): splits is a list of (scaffold, split_number, SplitObject or None
        if profiling failed) for the splits still to merge; Sprofiles is a list of merged
        scaffold_profile (or None if merging failed)
    '''
    kind, cmds = task
    group_name = "{0}_{1}".format(os.getpid(), next(_task_numbers))
    worker_type = 'SplitProfile' if kind == 'split' else 'MergeProfile'
    group_log = inStrain.logUtils.get_group_log(worker_type, group_name, 'start')

    splits = []
    Sprofiles = []
    LOG = ''
    if kind == 'merge':
        for Sprofile in cmds:
            Sprofiles.append(merge_scaffold(Sprofile, null_model))

    else:
        for cmd in cmds:
            Split = profile_split_command(cmd, samfile, null_model, worker_args, read_table)
            # This is an error
            if type(Split) == type('string'):
                LOG += Split
                Split = None
            else:
                LOG += getattr(Split, 'log', '') + '\n'

            if cmd.merge is None:
                splits.append((cmd.scaffold, cmd.split_number, Split))
            else:
                Sprofiles.append(merge_scaffold(cmd.merge.update_splits(0, Split), null_model))

    group_log += inStrain.logUtils.get_group_log(worker_type, group_name, 'end')
    LOG += group_log + '\n'
    return splits, Sprofiles, LOG

def profile_split_command(cmd, samfile, null_model, worker_args, read_table):
    '''
    Profile the split of a profile_command; return a log message instead if that fails

    This is really based around the method "profile_split"
    '''
    try:
        return profile_split(samfile, cmd.scaffold, cmd.start,
                        cmd.end, cmd.split_number, cmd.sequence,
                        read_table.scaffold(cmd.scaffold),
                        null_model, bam_name=cmd.samfile, **worker_args)
    except Exception as e:
        print(e)
        traceback.print_exc()

        t = time.strftime('%m-%d %H:%M')
        return "\n{1} DEBUG FAILURE SplitException {0} {2}\n"\
                        .format(cmd.scaffold, t, cmd.split_number)

def merge_scaffold(Sprofile, null_model):
    '''
    Merge the splits of a ScaffoldSplitObject and profile its genes

    Returns:
        scaffold_profile, or None if the merge failed
    '''
    Sprofile.null_model = null_model
    Sprofile = Sprofile.merge()

    if Sprofile is not None:
        if Sprofile.profile_genes:
            try:
                Sprofile.run_profile_genes()
            except Exception as e:
                t = time.strftime('%m-%d %H:%M')
                Sprofile.merge_log += "\n{1} DEBUG FAILURE GeneException {0}".format(str(Sprofile.scaffold), t)

                error_code = f"\n{str(e)}\n{str(traceback.format_exc())}"
                Sprofile.merge_log += error_code
    return Sprofile


def profile_split(samfile, scaffold, start, end, split_number,
                    seq, R2M, null_model, **kwargs):
    '''
    The heart of inStrain split profiling

    Args:
        samfile: A pre-initialized pysam.AlignmentFile
        scaffold: The name of the scaffold to profile
        start: Where to start profiling the scaffold (inclusive 0-based)
        end: Where to end profiling the scaffold (inclusive 0-based)
        split_number: Int representation of the split number
        seq: The sequence of the scaffold
        R2M: A dictionary of read -> number of mismatches, a set of reads, or a
            read_table.ScaffoldReads
        null_model: An initialized null_model

    Returns:
        Sprofile: A SplitObject()
    '''
    # Log
    unit = "{0}.{1}".format(scaffold, split_number)
    log_message = inStrain.logUtils.get_worker_log('SplitProfile', unit, 'start')

    # For testing purposes
    if ((scaffold == 'FailureScaffoldHeaderTesting') & (split_number == 1) & (kwargs.get('debug', False))):
        assert False

    # Get kwargs
    min_cov = int(kwargs.get('min_cov', 5))
    min_covR = int(kwargs.get('rarefied_coverage', 5))
    min_freq = float(kwargs.get('min_freq', .05))
    min_snp = int(kwargs.get('min_snp', 10))
    store_everything = kwargs.get('store_everything', False)

    # Set up the .bam iterator
    try:
        iter = samfile.pileup(scaffold, truncate=True, max_depth=100000,
                                stepper='nofilter', compute_baq=True,
                                ignore_orphans=True, ignore_overlaps=True,
                                min_base_quality=30, start=start, stop=end+1)
    except ValueError:
        logging.error("scaffold {0} is not in the .bam file {1}!".format(scaffold, samfile))
        return None, log_message

    # Initialize
    mLen = len(seq) # Length of sequence
    covT = {} # Dictionary of mm -> positional coverage along the genome
    clonT = {} # Diciontary of mm -> clonality
    clonTR = {} # Diciontary of mm -> rarefied clonality
    p2c = {} # dictionary of position -> cryptic SNPs
    read_to_snvs = defaultdict(_dlist) # Dictionary of mm -> read variant -> count
    snv2mm2counts = {} # dictionary of position to mm to counts for SNP positions
    Stable = defaultdict(list) # Holds SNP information
    if store_everything:
        pileup_counts = np.zeros(shape=(mLen, 4), dtype=int) # Holds all pileup counts - alexcc 5/9/2019
    else:
        pileup_counts = None

    # Seeded per split, so rarefied values don't depend on how splits are scheduled
    rng = np.random.default_rng([RAREFY_SEED, zlib.crc32(scaffold.encode()), start])

    # Do per-site processing on all these objects
    process_bam_sites(scaffold, seq, iter, covT, clonT, clonTR, p2c,
                      read_to_snvs, snv2mm2counts, Stable, pileup_counts,
                      mLen, null_model, R2M, rng, start=start, **kwargs)

    # Shrink these dictionaries into index pandas Series
    covT = shrink_basewise(covT, 'coverage', start=start, len=mLen)
    clonT = shrink_basewise(clonT, 'clonality', start=start, len=mLen)
    clonTR = shrink_basewise(clonTR, 'clonality', start=start, len=mLen)

    # Make the SNP table
    SNPTable = inStrain.profile.snv_utilities.generate_snp_table(Stable, scaffold, p2c)
    if len(SNPTable) > 0:
        SNPTable['position'] = SNPTable['position'] + start

    # Make linkage network and calculate linkage
    mm_to_position_graph = inStrain.profile.linkage.calc_mm_SNV_linkage_network(read_to_snvs, scaff=scaffold)
    LDdb = inStrain.profile.linkage.calculate_ld(mm_to_position_graph, min_snp, snv2mm2counts=snv2mm2counts, scaffold=scaffold)
    if len(LDdb) > 0:
        for p in ['position_A', 'position_B']:
            LDdb[p] = LDdb[p] + start

    # Make a Scaffold profile to return
    Sprofile = SplitObject()
    Sprofile.scaffold = scaffold
    Sprofile.split_number = split_number
    Sprofile.bam = kwargs.get('bam_name')
    Sprofile.length = mLen
    Sprofile.raw_snp_table = SNPTable
    Sprofile.raw_linkage_table = LDdb
    Sprofile.covT = covT
    Sprofile.clonT = clonT
    Sprofile.clonTR = clonTR
    Sprofile.min_freq = min_freq

    # store extra things if required
    if store_everything:
        for att in ['read_to_snvs', 'mm_to_position_graph', 'pileup_counts']:
            setattr(Sprofile, att, eval(att))

    # Return
    log_message += inStrain.logUtils.get_worker_log('SplitProfile', unit, 'end')
    Sprofile.log = log_message

    return Sprofile

def process_bam_sites(scaffold, seq, iter, covT, clonT, clonTR, p2c,
                        read_to_snvs, snv2mm2counts, Stable, pileup_counts,
                        mLen, null_model, R2M, rng, start=0, **kwargs):
    '''
    Iterate through the iterator and fill in the information

    The per-column work runs in the compiled inStrain.profile._pileup module

    Args:
        scaffold: Name of the scaffold
        seq: Sequence of the scaffold
        iter: The "samfile.pileup" object
        covT, clonT, clonTR, p2c, read_to_snvs, snv2mm2counts, Stable, pileup_counts: Pre-initialized arrays
        mLen: Lnegth of sequence
        R2M: A dictionary of read -> number of mismatches
        null_model: An initialized null_model
        rng: numpy Generator used for rarefied clonality
    '''
    inStrain.profile._pileup.process_bam_sites(scaffold, seq, iter, covT, clonT, clonTR, p2c,
                                               read_to_snvs, snv2mm2counts, Stable, pileup_counts,
                                               mLen, null_model, R2M, rng, start=start, **kwargs)

def get_base_counts_mm(pileupcolumn, R2M):
    '''
    From a pileupcolumn object, return a dictionary of readMismatches ->
        list with the counts of [A, C, T, G]

    Uses pysam's bulk column accessors: going through pileupcolumn.pileups builds a Python
    object per read and re-decodes the read's whole sequence at every column it covers
    '''
    table = defaultdict(_4zeros)
    is_set = type(R2M) == type({})
    for name, base in zip(pileupcolumn.get_query_names(), pileupcolumn.get_query_sequences()):
        if base == '': # deletion or reference skip
            continue
        if is_set:
            mm = R2M.get(name)
            if mm is None:
                continue
        elif name in R2M:
            mm = 0
        else:
            continue

        # The mm level is recorded even for an N (or other non-A/C/T/G) base, as it always has been
        counts = table[mm]
        i = P2C_STRANDED.get(base)
        if i is not None:
            counts[i] += 1
    return table

def mm_counts_to_counts(MMcounts, maxMM=100):
    '''
    Take mm counts and return just counts
    '''
    counts = None
    for mm, count in [(mm, count) for mm, count in MMcounts.items() if mm <= maxMM]:
        if counts is None:
            counts = count
        else:
            counts = np.add(counts, count)

    if counts is None:
        return np.zeros(4, dtype=int)

    else:
        return counts

def cumulative_mm_counts(MMcounts):
    '''
    Return [(mm, counts of reads with <= mm mismatches), ...] in increasing mm order

    Equivalent to calling mm_counts_to_counts(MMcounts, mm) for every mm, in one pass
    '''
    result = []
    counts = None
    for mm in sorted(MMcounts.keys()):
        counts = MMcounts[mm] if counts is None else np.add(counts, MMcounts[mm])
        result.append((mm, counts))
    return result

# def mm_counts_to_counts(MMcounts, maxMM=100):
#     '''
#     Take mm counts and return just counts
#     '''
#     counts = np.zeros(4, dtype=int)
#
#     mms = np.array(list(MMcounts.keys()), dtype='int32')
#     covs = np.array(list(MMcounts.values()))
#
#     return _mm_counts_to_counts_fast(mms, covs, counts, maxMM)
#
# @jit(nopython=True)
# def _mm_counts_to_counts_fast(mms, covs, counts, maxMM):
#     '''
#     Fast implementation
#     '''
#     i = 0
#     for mm in mms:
#         if mm <= maxMM:
#             counts = np.add(counts, covs[i])
#         i += 1
#     return counts

def shrink_basewise(mm2array, name, start=0, len=0):
    NAME2TYPE = {'coverage':'int32', 'clonality':'float32', 'snpCounted':'bool'}

    mm2bases = {}
    for mm in list(mm2array.keys()):
        if start != 0:
            db = pd.Series(mm2array[mm], index=pd.RangeIndex(start=start, stop=start+len), dtype=NAME2TYPE[name]).dropna()
        else:
            db = pd.Series(mm2array[mm], dtype=NAME2TYPE[name]).dropna()
        db = db[db > 0]
        mm2bases[mm] = db
        del mm2array[mm]

    return mm2bases

def merge_basewise(mm2array_list):
    NAME2TYPE = {'coverage':'int32', 'clonality':'float32', 'snpCounted':'bool'}

    mm2bases = {}

    mms = set()
    for mm2bases in mm2array_list:
        mms = mms.union(set(mm2bases.keys()))

    for mm in mms:
        mm2bases[mm] = pd.concat([mm2array[mm] for mm2array in mm2array_list if mm in mm2array], verify_integrity=True)
    return mm2bases

def merge_special(vals, thing):
    #TODO ['read_to_snvs', 'mm_to_position_graph', 'pileup_counts']
    return True

def make_coverage_table(covT, clonT, clonTR, lengt, scaff, SNPTable, null_model,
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
    cumulative_clons = CumulativeClons(clonT)
    cumulative_Rclons = CumulativeClons(clonTR)
    # Coverage from reads with <= mm mismatches, added up one level at a time. This is what
    # mm_counts_to_counts_shrunk(covT, mm, fill_zeros=lengt) gives; counts add up exactly as floats
    cumulative_covs = np.zeros(int(lengt), dtype=np.float64)
    for mm in sorted(list(covT.keys())):

        cumulative_covs[np.asarray(covT[mm].index, dtype=np.int64)] += covT[mm].values
        covs = pd.Series(cumulative_covs.copy(), index=np.arange(int(lengt)))

        nonzeros = np.count_nonzero(covs)

        # Get clonalities
        clons = cumulative_clons.upto(mm)
        Rclons = cumulative_Rclons.upto(mm)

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
        table['breadth_expected'].append(estimate_breadth(table['coverage'][-1]))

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

def mm_counts_to_counts_shrunk(MMcounts, maxMM=100, fill_zeros=False):
    '''
    Converts shunken mm-level items (e.g. covT) to a 1-d array

    Arguments:
        MMcounts: covT or similar object for a single scaffold
        maxMM: The maximum mm level to be allowed into the final array
        fill_zeros: If an int, fill 0s to make the array this length

    Returns:
        A 1-d array of counts

    '''
    if fill_zeros:
        counts = pd.Series(index=np.arange(fill_zeros), dtype='float64')
    else:
        counts = pd.Series(dtype='float64')

    for mm, count in [(mm, count) for mm, count in MMcounts.items() if mm <= maxMM]:
        counts = counts.add(count, fill_value=0)

    if fill_zeros:
        counts = counts.fillna(0)

    return counts

def get_basewise_clons(clonT, MM, fill_zeros=False):
    p2c = {}
    mms = sorted([int(mm) for mm in list(clonT.keys()) if int(mm) <= int(MM)])
    for mm in mms:
        p2c.update(clonT[mm].to_dict())

    counts = list(p2c.values())

    if fill_zeros:
        counts = counts.append(pd.Series(np.zeros(fill_zeros - len(counts))))

    return counts

class CumulativeClons:
    '''
    Gives get_basewise_clons(clonT, MM) for increasing MM, without starting over each time

    get_basewise_clons rebuilds a dict from every level <= MM, so calling it for each mm
    costs (number of levels)^2 dict passes over the scaffold. This keeps the merged values
    and moves on to the next levels only. The values come out in the order
    get_basewise_clons gives (by first appearance, lowest mm first, each level in index
    order), as float64, so np.mean over them gives exactly the same result.
    '''
    def __init__(self, clonT):
        self.levels = sorted(clonT.items(), key=lambda item: int(item[0]))
        size = max((int(s.index.max()) + 1 for _, s in self.levels if len(s) > 0), default=0)
        self.seen = np.zeros(size, dtype=bool)
        self.values = np.empty(size, dtype=np.float64)
        self.order = [] # Positions first seen at each level taken in so far
        self.next_level = 0
        self.last_MM = None
        self.clons = np.empty(0, dtype=np.float64)

    def upto(self, MM):
        '''
        The clonality at each position from the highest mm level <= MM that has it
        '''
        MM = int(MM)
        assert self.last_MM is None or MM >= self.last_MM, (MM, self.last_MM)
        self.last_MM = MM

        added = False
        while self.next_level < len(self.levels) and int(self.levels[self.next_level][0]) <= MM:
            s = self.levels[self.next_level][1]
            positions = np.asarray(s.index, dtype=np.int64)
            self.order.append(positions[~self.seen[positions]])
            self.seen[positions] = True
            self.values[positions] = s.values
            self.next_level += 1
            added = True

        if added:
            self.clons = self.values[np.concatenate(self.order)]
        return self.clons

def estimate_breadth(coverage):
    '''
    Estimate breadth based on coverage

    Based on the function breadth = -1.000 * e^(0.883 * coverage) + 1.000
    '''
    import numpy as np
    return (-1) * np.exp(-1 * ((0.883) * coverage)) + 1

def _clonT_to_table(clonT):
    '''
    Based on the new clonT

    You want this to have "clonality, mm, and position"

    Called by SNVProfile
    '''
    dbs = []
    for mm, d in clonT.items():
        db = d.to_frame(name='clonality')#pd.DataFrame(d, columns=['clonality'])
        db['mm'] = mm
        db = db.reset_index()
        db = db.rename(columns={'index':'position'})
        dbs.append(db)

    if len(dbs) > 0:
        return pd.concat(dbs)

    else:
        return pd.DataFrame()

def _make_snp_table(Stable):
    '''
    Called by class scaffold_profile().make_cumulative_tables().
    Run on raw_snp_table.
    Very unclear what it actually does
    '''
    if Stable is not False:
        try:
            Sdb = pd.DataFrame(Stable)
            Sdb['scaffold'] = Sdb['scaffold'].astype('category')
            Sdb['con_base'] = Sdb['con_base'].astype('category')
        except KeyError:
            #logging.info("No SNPs detected!")
            Sdb = pd.DataFrame()
    else:
        Sdb = pd.DataFrame()

    return Sdb

def _parse_Sdb(sdb):
    '''
    Add some information to sdb
    '''
    if len(sdb) == 0:
        return sdb

    sdb['var_freq'] = [[a,c,t,g][['A','C','T','G'].index(v)]/s for a,c,t,g,v,s in zip(\
                        sdb['A'], sdb['C'], sdb['T'], sdb['G'], sdb['var_base'], sdb['position_coverage'])]
    sdb['con_freq'] = [[a,c,t,g][['A','C','T','G'].index(v)]/s for a,c,t,g,v,s in zip(\
                        sdb['A'], sdb['C'], sdb['T'], sdb['G'], sdb['con_base'], sdb['position_coverage'])]
    sdb['ref_freq'] = [[a,c,t,g][['A','C','T','G'].index(v)]/s if v in ['A','C','T','G'] else np.nan for a,c,t,g,v,s in zip(\
                        sdb['A'], sdb['C'], sdb['T'], sdb['G'], sdb['ref_base'], sdb['position_coverage'])]

    return sdb

def gen_snv_profile(Sprofiles, ISP_loc=None, **kwargs):
    '''
    Take a bunch of scaffold profiles and make an SNVprofile
    '''
    if ISP_loc == None:
        location = kwargs.get('output', False)
    else:
        location = ISP_loc
        
    store_everything = kwargs.get('store_everything', False)

    # Merge things
    scaffold_list = []
    bam_list = []

    raw_snp_dbs = []
    raw_link_dbs = []

    cumu_scaff_dbs = []
    cumu_snv_dbs = []

    scaffold_2_mm_2_read_2_snvs = {}

    gene_level_results = defaultdict(list)

    for Sprof in Sprofiles:

        scaffold_list.append(Sprof.scaffold)
        bam_list.append(Sprof.bam)

        raw_snp_dbs.append(Sprof.raw_snp_table)
        raw_link_dbs.append(Sprof.raw_linkage_table)

        cumu_scaff_dbs.append(Sprof.cumulative_scaffold_table)
        cumu_snv_dbs.append(Sprof.cumulative_snv_table)

        if hasattr(Sprof, 'mm_reads_to_snvs'):
            scaffold_2_mm_2_read_2_snvs[Sprof.scaffold] = Sprof.mm_reads_to_snvs

        if hasattr(Sprof, 'gene_results'):
            for i, name in enumerate(['coverage', 'clonality', 'SNP_density', 'SNP_mutation_types']):
                gene_level_results[name].append(Sprof.gene_results[i])

    # Make some dataframes
    raw_snp_table = pd.concat(raw_snp_dbs).reset_index(drop=True)
    if len(raw_snp_table) > 0:
        for col in ['A', 'C', 'G', 'T', 'mm', 'position']:
            raw_snp_table[col] = raw_snp_table[col].astype(int)
            raw_snp_table['scaffold'] = raw_snp_table['scaffold'].astype('category')
            raw_snp_table['con_base'] = raw_snp_table['con_base'].astype('category')


    # Make the profile
    Sprofile = inStrain.SNVprofile.SNVprofile(location)

    # Add some things
    Sprofile.store('object_type', 'profile', 'value', 'Type of SNVprofile (profile or compare)')
    Sprofile.store('bam_loc', bam_list[0], 'value', 'Location of .bam file')
    Sprofile.store('scaffold_list', scaffold_list, 'list', '1d list of scaffolds that were profiled')
    Sprofile.store('raw_linkage_table', pd.concat(raw_link_dbs).reset_index(drop=True),
                    'pandas', 'Raw table of linkage information')
    Sprofile.store('raw_snp_table', raw_snp_table,
                    'pandas', 'Contains raw SNP information on a mm level')
    Sprofile.store('cumulative_scaffold_table', pd.concat(cumu_scaff_dbs).reset_index(drop=True),
                    'pandas', 'Cumulative coverage on mm level. Formerly scaffoldTable.csv')
    Sprofile.store('cumulative_snv_table', pd.concat(cumu_snv_dbs).reset_index(drop=True),
                    'pandas', 'Cumulative SNP on mm level. Formerly snpLocations.pickle')

    if scaffold_2_mm_2_read_2_snvs is not {}:
        Sprofile.store('scaffold_2_mm_2_read_2_snvs', scaffold_2_mm_2_read_2_snvs,
                        'pickle', 'crazy nonsense needed for linkage')

    if len(gene_level_results['coverage']) > 0:
        Sprofile.store('genes_coverage', pd.concat(gene_level_results['coverage']).reset_index(drop=True),
                 'pandas', 'Coverage of individual genes')
        Sprofile.store('genes_clonality', pd.concat(gene_level_results['clonality']).reset_index(drop=True),
                 'pandas', 'Clonality of individual genes')
        Sprofile.store('genes_SNP_count', pd.concat(gene_level_results['SNP_density']).reset_index(drop=True),
                 'pandas', 'SNP density and counts of individual genes')
        Sprofile.store('SNP_mutation_types', pd.concat(gene_level_results['SNP_mutation_types']).reset_index(drop=True),
                 'pandas', 'The mutation types of SNPs')

    # Store extra things
    att2descr = {'covT':'Scaffold -> mm -> position based coverage',
                 #'snpsCounted':"Scaffold -> mm -> position based True/False on if a SNPs is there",
                 'clonT':"Scaffold -> mm -> position based clonality",
                 'clonTR':"Scaffold -> mm -> rarefied position based clonality",
                 'read_to_snvs':'?',
                 'mm_to_position_graph':'?'}
    #for att in ['covT', 'snpsCounted', 'clonT', 'read_to_snvs', 'mm_to_position_graph']:
    for att in ['covT', 'clonT', 'clonTR', 'read_to_snvs', 'mm_to_position_graph']:
        if hasattr(Sprofiles[0], att):
            thing = {S.scaffold:getattr(S, att) for S in Sprofiles}
            Sprofile.store(att, thing, 'special', att2descr[att])

    if store_everything:
        counts_table = list() #alexcc 5/9/2019
        for Sprof in Sprofiles:
            counts_table.append(Sprof.pileup_counts) #add pileup counts to list
        counts_table = np.array(counts_table)
        Sprofile.store('counts_table', counts_table, 'numpy', '1d numpy array of 2D counts tables for each scaffold')

    return Sprofile

class ScaffoldSplitObject():
    '''
    This is a temporary object that holds all of the splits in a scaffold, and can eventually merge them into a scaffold_profile
    '''
    def __init__(self, number_splits):
        '''
        Initialize based on the number of expected splits to calculate
        '''
        self.number_splits = int(number_splits)
        self.split_dict = {i:None for i in range(number_splits)}
        assert self.number_splits == len(self.split_dict.keys())

    def ready(self):
        '''
        Return True if all splits are calculated
        '''
        calced = sum([True if v is not None else False for n, v in self.split_dict.items()])
        return calced == self.number_splits

    def print_status(self):
        '''
        Print a status report
        '''
        calced = sum([True if v is not None else False for n, v in self.split_dict.items()])
        print("{0} splits; {1} done".format(self.number_splits, calced))

    def update_splits(self, number, obj):
        '''
        Return a copy of the object with the split_dict updated
        '''
        self.split_dict[number] = obj
        return self

    def merge(self):
        '''
        Merge the split dict in order to make a scaffold profile
        '''
        log_message = inStrain.logUtils.get_worker_log('MergeProfile', self.scaffold, 'start')

        try:
            if self.number_splits == 1:
                Sprofile = self.split_dict[0].merge_single_profile(self)
                log_message += inStrain.logUtils.get_worker_log('MergeProfile', self.scaffold, 'end')
                Sprofile.merge_log = log_message
                return Sprofile

            else:
                Sprofile = scaffold_profile()
                Sprofile.null_model = self.null_model
                # Handle gene stuff
                for att in ['profile_genes', 'gene_database', 'gene2sequence']:
                    if hasattr(self, att):
                        setattr(Sprofile, att, getattr(self, att))

                # Handle value objects
                for att in ['scaffold', 'bam', 'min_freq']:
                    vals = set([getattr(Split, att) for num, Split in self.split_dict.items()])
                    assert len(vals) == 1, vals
                    setattr(Sprofile, att, list(vals)[0])

                # Handle sum objects
                for att in ['length']:
                    vals = [getattr(Split, att) for num, Split in self.split_dict.items()]
                    setattr(Sprofile, att, sum(vals))

                # Handle dataframes
                for att in ['raw_snp_table', 'raw_linkage_table']:
                    val = pd.concat([getattr(Split, att) for num, Split in self.split_dict.items()]).reset_index(drop=True)
                    setattr(Sprofile, att, val)

                # Handle series
                for att in ['covT', 'clonT', 'clonTR']:
                    vals = [getattr(Split, att) for num, Split in self.split_dict.items()]
                    setattr(Sprofile, att, merge_basewise(vals))

                # Handle extra things
                for att in ['read_to_snvs', 'mm_to_position_graph', 'pileup_counts']:
                    if hasattr(self.split_dict[0], att):
                        vals = [getattr(Split, att) for num, Split in self.split_dict.items()]
                        setattr(Sprofile, att, merge_special(vals, att))

                Sprofile.make_cumulative_tables()

                log_message += inStrain.logUtils.get_worker_log('MergeProfile', self.scaffold, 'end')
                Sprofile.merge_log = log_message

                return Sprofile
        except:
            traceback.print_exc()

            t = time.strftime('%m-%d %H:%M')
            log_message = "\n{1} DEBUG FAILURE MergeError {0}\n"\
                            .format(self.scaffold, t)
            print(log_message)

            return None

    def delete_self(self):
        '''
        Delete everything to free up RAM
        '''
        pass


class SplitObject():
    '''
    Holds the profile of an individual split
    '''
    def __init__(self):
        pass

    def merge_single_profile(self, ScaffoldSplitObject):
        '''
        Convert self into scaffold_profile object
        '''
        Sprofile = scaffold_profile()
        Sprofile.scaffold = self.scaffold
        Sprofile.null_model = ScaffoldSplitObject.null_model
        Sprofile.bam = self.bam
        Sprofile.length = self.length
        Sprofile.raw_snp_table = self.raw_snp_table
        Sprofile.raw_linkage_table = self.raw_linkage_table
        Sprofile.covT = self.covT
        Sprofile.clonT = self.clonT
        Sprofile.clonTR = self.clonTR
        Sprofile.min_freq = self.min_freq

        for att in ['read_to_snvs', 'mm_to_position_graph', 'pileup_counts'] + ['profile_genes', 'gene_database', 'gene2sequence']:
            if hasattr(self, att):
                setattr(Sprofile, att, getattr(self, att))

        for att in ['profile_genes', 'gene_database', 'gene2sequence']:
            if hasattr(ScaffoldSplitObject, att):
                setattr(Sprofile, att, getattr(ScaffoldSplitObject, att))

        # Make cummulative tables
        Sprofile.make_cumulative_tables()

        # Return
        return Sprofile

class scaffold_profile():
    '''
    This is a temporary object that represents the profile of a single scaffold
    '''
    def __init__(self, **kwargs):
        '''
        initialize
        '''
        self.version = __version__

    def make_cumulative_tables(self):
        '''
        Make cumulative tables (still raw-looking)
        This is all on the scaffold level
        '''
        if (self.raw_snp_table is not None):
            self.cumulative_snv_table = _make_snp_table(self.raw_snp_table)
            self.cumulative_snv_table = _parse_Sdb(self.cumulative_snv_table)

        self.cumulative_scaffold_table = make_coverage_table(self.covT, self.clonT,
                            self.clonTR, self.length, self.scaffold, self.raw_snp_table,
                            self.null_model, min_freq=self.min_freq)

    def run_profile_genes(self):
        """
        Run gene-level profile
        """
        if hasattr(self, 'gene_database'):

            scaffold = self.scaffold
            Gdb = self.gene_database
            covT = self.covT
            clonT = self.clonT
            gene2sequence = self.gene2sequence
            cumulative_snv_table = self.cumulative_snv_table

            self.gene_results = inStrain.GeneProfile.profile_genes_from_profile(scaffold, Gdb, covT, clonT, cumulative_snv_table, gene2sequence)

def _dlist():
    return defaultdict(list)

def _4zeros():
    return np.zeros(4, dtype=int)
