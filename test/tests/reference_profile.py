"""
Pure-Python profiling loop that the compiled kernel (inStrain.profile._pileup) replaced.

Kept only as a test oracle: test_pileup_kernel.py checks the kernel gives identical results.
Copied from inStrain/profile/{profile_utilities,snv_utilities,linkage}.py.
"""

import numpy as np

import inStrain.profile.profile_utilities
import inStrain.profile.snv_utilities
from inStrain.profile.profile_utilities import get_base_counts_mm
from inStrain.profile.snv_utilities import call_snv_site, calc_snp_class, calculate_clonality, \
    calculate_rarefied_clonality, P2C, C2P


def process_bam_sites(scaffold, seq, iter, covT, clonT, clonTR, p2c,
                        read_to_snvs, snv2mm2counts, Stable, pileup_counts,
                        mLen, null_model, R2M, rng, start=0, **kwargs):
    '''
    Iterate through the iterator and fill in the information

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
    # Get kwargs
    min_cov = int(kwargs.get('min_cov', 5))
    min_covR = int(kwargs.get('rarefied_coverage', 5))
    min_freq = float(kwargs.get('min_freq', .05))
    min_snp = int(kwargs.get('min_snp', 10))
    store_everything = kwargs.get('store_everything', False)

    for pileupcolumn in iter:
        # NOTE! If you have paired reads in a pileup column, only one will come back starting in pysam v0.15 (which is usually the intended functionality) - M.O. 3.19.19

        TruePosition =  pileupcolumn.pos
        RelPosition = pileupcolumn.pos - start

        # Get basic base counts
        MMcounts = get_base_counts_mm(pileupcolumn, R2M)
        update_covT(covT, MMcounts, RelPosition, mLen)

        # Call SNPs
        snp, bases, total_counts = update_snp_table(
                                    Stable, clonT, clonTR, MMcounts, p2c,
                                    RelPosition, scaffold, mLen, seq[RelPosition],
                                    null_model, rng, min_cov=min_cov, min_covR=min_covR,
                                    min_freq=min_freq)

        # add the counts for this position to the numpy array alexcc
        if store_everything:
            pileup_counts[RelPosition] = total_counts

        # get linked reads
        if snp:
            update_linked_reads(read_to_snvs,
                                    pileupcolumn, MMcounts, RelPosition,
                                    bases, R2M, scaffold=scaffold)
            snv2mm2counts[RelPosition] = MMcounts

def update_covT(covT, MMcounts, position, mLen):
    '''
    Update covT at this position
    '''
    for mm, count in MMcounts.items():
        if mm not in covT:
            covT[mm] = np.zeros(mLen, dtype=int)
        covT[mm][position] = sum(count)

def update_snp_table(Stable, clonT, clonTR, MMcounts, p2c,\
        pos, scaff, mLen, ref_base, null_model, rng, min_cov=5, min_covR=50, min_freq=.05):
    '''
    Add information to SNP table. Update basesCounted and snpsCounted

    Also update clonality

    cryptic means that it's a SNP at lower mm levels, and then not again at higher levels

    6.10.18 - v0.4.1 - Notes

    What makes it into the Stable?
    *  There must be two bases that satisfy the following conditions:
        *  There are more than min_cov number of bases counted
        *  There are more than min_freq percent of reads at the variant base
        *  The number of variant bases is more than the null model for that coverage
    *  If those are satisfied twice, the base with the highest count is stored as the "var_base",
       and the the bases with the second highest is the "ref_base"

    What is anySNP?
    *  For at least one mm position, there was a SNP called

    What is bases?
    *  A set of bases that are the var_base or ref_base at least once

    What are the things that are being missed?
    *  The case where theres only one base that meets the chriteria above, but its
       different from the reference base
    *  The case where >2 variant bases are present

    What is SNP table used for?
    *  Looking for specific variant positions; performing dn/ds analysis
    *  Establishing linkage patterns

    What to do about SNPs that are fixed opposite of reference?
    *  Create a "allele_count" column (formerly morphia); 2 means there are 2 bases; 1 means theres 1
        (and its opposite of reference); 3/4 means there multiple, though only
        two will be logged
        *  Right now only 2+ are being shown; so it will be easy to filter others out
    *  Throw in a check for if there's only one bases that fits that chriteria,
       is it not the reference base?
    *  Add "ref_base" back into the table to make it easier to compare SNP tables

    '''
    anySNP = False
    bases = set()
    ret_counts = None
    for mm, counts in inStrain.profile.profile_utilities.cumulative_mm_counts(MMcounts):
        ret_counts = counts
        snp, morphia = call_snv_site(counts, ref_base, null_model, min_cov=min_cov, min_freq=min_freq) # Call SNP

        # Update clonality
        if mm not in clonT:
            clonT[mm] = np.full(mLen, fill_value=np.nan, dtype="float32")
        if sum(counts) >= min_cov:
            clonT[mm][pos] = calculate_clonality(counts)

        # Update rarefied clonality
        if mm not in clonTR:
            clonTR[mm] = np.full(mLen, fill_value=np.nan, dtype="float32")
        if sum(counts) >= min_covR:
            clonTR[mm][pos] = calculate_rarefied_clonality(counts, rarefied_coverage=min_covR, rng=rng)

        if not snp: # means base was not counted
            continue

        elif snp != -1: # means this is a SNP

           # calculate var_base
           counts_temp = list(counts)
           counts_temp[P2C[snp]] = 0
           var_base = C2P[list(counts_temp).index(sorted(counts_temp)[-1])] # this fixes the var_base = ref_base error when there's a tie - alexcc 5/8/2019

           SNP_class = calc_snp_class(snp, ref_base, var_base, counts,
                                        morphia, null_model, min_cov=min_cov,
                                        min_freq=min_freq)

           Stable['scaffold'].append(scaff)
           Stable['position'].append(pos)
           Stable['ref_base'].append(ref_base)
           for b, c in zip(['A', 'C', 'T', 'G'], counts):
               Stable[b].append(c)
           Stable['con_base'].append(snp)
           Stable['var_base'].append(var_base)
           Stable['mm'].append(mm)
           Stable['allele_count'].append(morphia)
           Stable['class'].append(SNP_class)

           if morphia >= 2:
               anySNP = True
               bases.add(snp)
               bases.add(var_base)
               ret_counts = counts

           elif (morphia == 1) & (anySNP == True):
               p2c[pos] = True

        # if it's now not a SNP, but it was in the past, mark it cryptic
        elif (snp == -1) & (anySNP == True):
            p2c[pos] = True

    if ret_counts is None:
        ret_counts = np.zeros(4, dtype=int)

    return anySNP, bases, ret_counts

def update_linked_reads(read_to_snvs, pileupcolumn, MMcounts, position,
                        bases, R2M, min_freq=0.05, scaffold=False):
    '''
    Find and update linked reads

    try:
        table[R2M[pileupread.alignment.query_name]]\
        [P2C[pileupread.alignment.query_sequence[pileupread.query_position]]] += 1
    '''

    position = str(position)
    is_dict = type(R2M) == type({})

    # Get reads to snvs (bulk accessors; see get_base_counts_mm)
    for read_name, val in zip(pileupcolumn.get_query_names(), pileupcolumn.get_query_sequences()):
        if val == '' or read_name not in R2M: # deletion, reference skip, or filtered read
            continue
        mm = R2M[read_name] if is_dict else 0

        # Reverse-strand bases come back lower-case
        val = val.upper()
        if val in bases:
            # this read is of a variant position
            read_to_snvs[mm][read_name].append(position + ":" + val)
