'''
This has utilities related to SNVs and SNSs
'''

import os
import logging

import numpy as np
import pandas as pd
import scipy.stats

import inStrain
import inStrain.profile.profile_utilities

# Module logger; unlike logging.info() etc. this doesn't set up a default handler if called before inStrain's logger
logger = logging.getLogger(__name__)

P2C = {'A':0, 'C':1, 'T':2, 'G':3} # base -> position
C2P = {0:'A', 1:'C', 2:'T', 3:'G'} # position -> base

def generate_snp_model(model_file, fdr=1e-6, legacy_thresholds=False):
    '''
    The model_file contains the columns "coverage", "probability of X coverage base by random chance"

    The model that it returns has the properties:
        model[position_coverage] = the minimum number of alternate bases to be legit
        model[-1] = use this value if coverage is not in dictionary

    The data columns of model_file hold the number of alternate bases (k = 1, 2, 3, ...),
    so column k lives at index k - 1. Enumerating from 1 stores the read count itself
    rather than its column index; storing the index made the returned thresholds one
    read lower than intended, so the realized false-positive rate was that of the
    preceding column rather than fdr.

    legacy_thresholds: reproduce the previous (one-read-lower) thresholds, for
        re-analysing data processed with earlier versions.
    '''
    f = open(model_file)
    model = {}
    for line in f.readlines():
        if 'coverage' in line:
            continue
        counts = line.split()[1:]
        coverage = line.split()[0]
        for k, count in enumerate(counts, start=1):
            if float(count) < fdr:
                model[int(coverage)] = k - 1 if legacy_thresholds else k
                break

    model[-1] = max(model.values())

    return model

def generate_error_rate_model(error_rate, fdr=1e-6, max_coverage=10000):
    '''
    Calculate a null model for SNV calling from a per-base substitution error rate

    Sequencing errors are assumed to occur at rate error_rate and to be split evenly among the
    three alternate bases. At each coverage the threshold is the smallest number of reads k such
    that the chance of any one alternate base reaching k reads by error alone is below fdr.

    Returns a model in the same format as generate_snp_model. With error_rate=0.001 (Q30) the
    thresholds are within one read of the simulated table in NullModel.txt.
    '''
    if not (0 < error_rate < 0.75):
        raise ValueError(f"error_rate must be between 0 and 0.75, not {error_rate}")

    coverages = np.arange(1, max_coverage + 1)
    ks = scipy.stats.binom.isf(fdr / 3, coverages, error_rate / 3) + 1

    model = {int(c): int(k) for c, k in zip(coverages, ks)}
    model[-1] = max(model.values())
    return model

def load_null_model(**kwargs):
    '''
    Load the null model for SNV calling based on the program arguments

    kwargs:
        fdr: false discovery rate (default 1e-6)
        min_base_quality: minimum base quality used when counting bases (default 30)
        error_rate: per-base substitution error rate. If not set, it is calculated from min_base_quality
        legacy_snv_thresholds: reproduce the (one-read-lower) thresholds of inStrain <1.12

    With the default settings (Q30, no error_rate) the simulated table in NullModel.txt is used, so
    results match previous versions. Otherwise a model is calculated from the error rate.
    '''
    fdr = float(kwargs.get('fdr', 1e-6))
    min_base_quality = kwargs.get('min_base_quality', 30)
    min_base_quality = 30 if min_base_quality is None else int(min_base_quality)
    error_rate = kwargs.get('error_rate', None)
    legacy = kwargs.get('legacy_snv_thresholds', False)

    if (error_rate is None) and (min_base_quality == 30):
        null_loc = os.path.join(os.path.dirname(inStrain.__file__), 'helper_files', 'NullModel.txt')
        model = generate_snp_model(null_loc, fdr=fdr, legacy_thresholds=legacy)
        logger.debug(f"Using the simulated Q30 null model (fdr={fdr}, legacy_snv_thresholds={legacy})")
        return model

    if error_rate is None:
        error_rate = 10 ** (-min_base_quality / 10)
    if legacy:
        logger.warning("--legacy_snv_thresholds only applies to the default Q30 null model; ignoring it")

    model = generate_error_rate_model(float(error_rate), fdr=fdr)
    logger.info(f"Using a null model for SNV calling calculated from an error rate of {error_rate:.4g} (fdr={fdr})")
    return model

def call_snv_site(counts, ref_base, model_to_use, min_cov=5, min_freq=0.05):
    '''
    Determines whether a site has a variant based on its nucleotide count frequencies.

    Returns one of the following and the "morphia" (number of bases present in the reads):
        Base if SNP
        -1 if not SNP
        None if unCounted

    A base is considered present in the reads if:
    *  There are more than min_cov number of bases counted
    *  There are more than min_freq percent of reads at the variant base
    *  The number of variant bases is more than the null model for that coverage

    The morphia is the number of bases present in the reads. Things are returned as SNPs if:
    *  Morphia >= 2
    *  Morphia == 1, and the base present is not the genome reference base
    *  Morphia == 0 (this is a special case meaning no bases are really present)
    '''
    # Make sure you have the coverage
    total = sum(counts)
    if total < min_cov:
        return None, 0

    # Count how many bases are there
    i = 0
    for c in counts:
        if total in model_to_use:
            min_bases = model_to_use[total]
        else:
            min_bases = model_to_use[-1]

        if c >= min_bases and float(c) / total >= min_freq:
            i += 1

    # If there are 2, say that
    if i > 1:
        return C2P[np.argmax(counts)], i

    # If theres only 1, see if its the reference base
    elif (i == 1) & (C2P[np.argmax(counts)] != ref_base):
        return C2P[np.argmax(counts)], i

    # That means this is a super polymorphic position with no dominant bases
    elif i == 0:
        return C2P[np.argmax(counts)], i

    # This means its just not a SNP; one dominant reference base
    else:
        return -1, i

def calc_snp_class(con_base, ref_base, var_base, counts, allele_count, null_model, min_cov=5, min_freq=0.05):
    '''
    Return the class of SNP this is
    '''
    if ref_base not in ['A', 'C', 'T', 'G']:
        return 'AmbiguousReference'

    if allele_count == 0:
        return 'DivergentSite'

    elif allele_count == 1:
        assert con_base != ref_base
        return 'SNS'

    else:
        if ref_base == con_base:
            return 'SNV'

        else:
            if ref_base == var_base:
                return 'con_SNV'

            if inStrain.readComparer.is_present(counts[P2C[ref_base]], sum(counts), null_model, float(min_freq)):
                return 'con_SNV'

            return 'pop_SNV'

def calculate_clonality(counts):
    '''
    Calculates the probability that two reads have the same allele at a position (per site nucleotide diversity)
    '''
    s = sum(counts)
    prob = (float(counts[0]) / s) * (float(counts[0]) / s) + (float(counts[1]) / s) * (float(counts[1]) / s) + (float(counts[2]) / s) * (float(counts[2]) / s) + (float(counts[3]) / s) * (float(counts[3]) / s)
    return prob

def calculate_rarefied_clonality(counts, rarefied_coverage=50, *, rng):
    '''
    Calculates the probability that two reads have the same allele at a position (per site nucleotide diversity)
    after subsampling to rarefied_coverage reads

    rng: numpy Generator to draw the subsample from; pass a seeded one for reproducible results
    '''
    # Figure out the probability distribution
    s = sum(counts)
    p = [counts[i]/s for i in [0,1,2,3]]

    # One multinomial draw has the same distribution as counting rarefied_coverage categorical draws
    rcounts = rng.multinomial(rarefied_coverage, p)

    return calculate_clonality(rcounts)

def calc_snps(Odb, mm, null_model, min_freq=0.05):
    '''
    Calculate the number of reference SNPs, bi-allelic SNPs, multi-allelic SNPs (>2), total SNPs, consensus_SNPs, and poplation_SNPs

    Vocabulary:

    SNS_count = (number of substitutions) (allele_count = 1 and ref != con)
    SNV_count = number of SNVs (allele_count > 1)

    con_snps = con != ref and allele count > 0
    pop_snps = confusing
    '''
    if len(Odb) == 0:
        return [0, 0, 0, 0, 0]

    db = Odb[Odb['mm'] <= mm].sort_values('mm').drop_duplicates(subset=['position'], keep='last')

    SNS_count = len(db[(db['allele_count'] == 1)])
    SNV_count = len(db[db['allele_count'] > 1])

    con_snps = len(db[db['class'].isin(['SNS', 'con_SNV', 'pop_SNV'])])
    pop_snps = len(db[db['class'].isin(['SNS', 'pop_SNV'])])

    return [SNS_count, SNV_count, len(db), con_snps, pop_snps]

def generate_snp_table(Stable, scaffold, p2c):
    '''
    Make a dataframe and parse it a little bit
    '''
    SNPTable = pd.DataFrame(Stable)
    if len(SNPTable) > 0:
        SNPTable['scaffold'] = scaffold

        # Add cryptic SNPs
        SNPTable['cryptic'] = SNPTable['position'].map(p2c)
        SNPTable['cryptic'] = SNPTable['cryptic'].fillna(False).astype(bool)

        # Calc base coverage
        SNPTable['position_coverage'] = [sum([a,c,t,g]) for a,c,t,g in zip(SNPTable['A'],SNPTable['C'],SNPTable['T'],SNPTable['G'])]

    del Stable
    return SNPTable
