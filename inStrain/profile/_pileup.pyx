# cython: language_level=3, boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
"""
Compiled per-column loop of `inStrain profile`

process_bam_sites() walks a pysam pileup over one split and fills the same covT / clonT / clonTR /
SNV / linkage structures as the pure-Python loop it replaced, with identical results. pysam's
iterator still does the pileup, so mate-overlap handling, the base-quality filter, and max_depth
are unchanged; only the per-read work moves to C.

Each read's mismatch level is looked up once, when htslib adds the read to the pileup (a
"constructor" callback), instead of once per column the read covers.
"""

cimport cython
import ctypes
from collections import defaultdict

import numpy as np

from cpython.unicode cimport PyUnicode_DecodeUTF8
from cpython.pycapsule cimport PyCapsule_GetPointer
from libc.stdint cimport int64_t, uint8_t, uint32_t
from libc.stdlib cimport malloc, realloc, free
from libc.string cimport memset, memcmp, strlen
from libc.math cimport NAN

from pysam.libchtslib cimport (bam1_t, bam_pileup1_t, bam_mplp_t,
                               bam_get_qname, bam_get_seq, bam_get_qual, bam_seqi)
from pysam.libcalignmentfile cimport IteratorColumnRegion
from numpy.random cimport bitgen_t
from numpy.random.c_distributions cimport random_multinomial, binomial_t

import pysam.libchtslib
import inStrain.profile.read_table
import inStrain.profile.snv_utilities
import inStrain.profile.profile_utilities

# Base order used throughout inStrain
C2P = ('A', 'C', 'T', 'G')
cdef const char *C2P_CHARS = b"ACTG"

# htslib 4-bit base code -> index into A, C, T, G (-1 = anything else, e.g. N)
cdef int NT16_TO_BASE[16]
NT16_TO_BASE[:] = [-1, 0, 1, -1, 3, -1, -1, -1, 2, -1, -1, -1, -1, -1, -1, -1]
cdef enum:
    N_CODE = 15

# ---------------------------------------------------------------------------------------------
# Per-read mismatch level, assigned when a read enters the pileup
# ---------------------------------------------------------------------------------------------

# Declared here rather than cimported: pysam < 0.23 declares it as a named union, which doesn't
# match htslib's typedef of an anonymous union and fails to compile
cdef extern from "htslib/sam.h":
    ctypedef union pileup_cd "bam_pileup_cd":
        void *p
        int64_t i
        double f

ctypedef int (*plp_constructor_f)(void *data, const bam1_t *b, pileup_cd *cd) noexcept
ctypedef void (*mplp_set_constructor_f)(bam_mplp_t iter, plp_constructor_f func) noexcept

# bam_mplp_constructor is the only htslib function needed that isn't a header macro. Resolve it
# from the htslib pysam has already loaded instead of linking against pysam's extension modules.
cdef mplp_set_constructor_f _set_constructor = <mplp_set_constructor_f><size_t>ctypes.cast(
    ctypes.CDLL(pysam.libchtslib.__file__).bam_mplp_constructor, ctypes.c_void_p).value


cdef inline int _cmp_padded(const char *q, size_t q_len, const char *e, size_t width) noexcept:
    """Compare a read name with a zero-padded table entry, in numpy's "S" sort order"""
    cdef size_t n = q_len if q_len < width else width
    cdef int r = memcmp(q, e, n)
    if r != 0:
        return r
    if q_len == width:
        return 0
    if q_len > width:
        return 1
    return 0 if e[q_len] == 0 else -1


cdef class _ReadLevels:
    """read name -> dense mm-level index, for the split being profiled"""
    cdef object r2m
    cdef bint is_dict
    cdef bint is_table
    cdef bint table_from_sets
    cdef const uint8_t[:, ::1] table_names
    cdef const int64_t[::1] table_mms
    cdef size_t table_width
    cdef int64_t table_size
    cdef dict index_of_mm
    cdef list mms           # dense index -> mm value, as stored in R2M
    cdef object error

    def __cinit__(self, r2m):
        self.r2m = r2m
        self.is_dict = type(r2m) == type({})
        self.is_table = isinstance(r2m, inStrain.profile.read_table.ScaffoldReads)
        self.index_of_mm = {}
        self.mms = []
        self.error = None
        if self.is_table:
            self.table_from_sets = r2m.from_sets
            self.table_size = len(r2m.names)
            self.table_width = r2m.names.dtype.itemsize
            if self.table_size > 0:
                self.table_names = r2m.names.view(np.uint8).reshape(self.table_size, self.table_width)
                self.table_mms = r2m.mms

    cdef object table_lookup(self, const char *qname):
        """mm level of a read in a ScaffoldReads table, or None"""
        cdef size_t q_len = strlen(qname)
        cdef int64_t lo = 0, hi = self.table_size, mid
        cdef int r
        if q_len > self.table_width:
            return None
        while lo < hi:
            mid = (lo + hi) >> 1
            r = _cmp_padded(qname, q_len, <const char *>&self.table_names[mid, 0], self.table_width)
            if r == 0:
                return 0 if self.table_from_sets else np.int64(self.table_mms[mid])
            if r < 0:
                hi = mid
            else:
                lo = mid + 1
        return None

    cdef int64_t level(self, const bam1_t *b):
        cdef const char *qname = bam_get_qname(<bam1_t *>b)
        if self.is_table:
            mm = self.table_lookup(qname)
            if mm is None:
                return -1
            return self.dense_index(mm)

        name = PyUnicode_DecodeUTF8(qname, strlen(qname), NULL)
        if self.is_dict:
            mm = self.r2m.get(name)
            if mm is None:
                return -1
        elif name in self.r2m:
            mm = 0
        else:
            return -1
        return self.dense_index(mm)

    cdef int64_t dense_index(self, mm):
        index = self.index_of_mm.get(mm)
        if index is None:
            index = len(self.mms)
            self.index_of_mm[mm] = index
            self.mms.append(mm)
        return index


# The pileup callback has no slot for our own data, so the active lookup lives here for the
# duration of one process_bam_sites() call (profiling is single-threaded per process)
cdef _ReadLevels _active_levels = None

cdef int _assign_level(void *data, const bam1_t *b, pileup_cd *cd) noexcept with gil:
    if _active_levels is None:
        cd.i = -1
        return 0
    try:
        cd.i = _active_levels.level(b)
    except BaseException as e:
        _active_levels.error = e
        cd.i = -1
    return 0


# ---------------------------------------------------------------------------------------------
# Growable per-level state
# ---------------------------------------------------------------------------------------------

cdef struct LevelState:
    int64_t capacity
    int64_t *counts         # [capacity * 4] base counts at the current column
    int64_t *mm_values      # [capacity] mm value of each level
    uint8_t *touched        # [capacity] seen at the current column
    int64_t **cov           # [capacity] covT array data (NULL until created)
    float **clon
    float **clonR


cdef int _grow(LevelState *s, int64_t needed) except -1:
    cdef int64_t old = s.capacity
    cdef int64_t new = old if old > 0 else 8
    cdef int64_t i
    if needed <= old:
        return 0
    while new < needed:
        new *= 2
    s.counts = <int64_t *>realloc(s.counts, new * 4 * sizeof(int64_t))
    s.mm_values = <int64_t *>realloc(s.mm_values, new * sizeof(int64_t))
    s.touched = <uint8_t *>realloc(s.touched, new * sizeof(uint8_t))
    s.cov = <int64_t **>realloc(s.cov, new * sizeof(int64_t *))
    s.clon = <float **>realloc(s.clon, new * sizeof(float *))
    s.clonR = <float **>realloc(s.clonR, new * sizeof(float *))
    if s.counts == NULL or s.mm_values == NULL or s.touched == NULL or s.cov == NULL or s.clon == NULL or s.clonR == NULL:
        raise MemoryError()
    memset(&s.counts[old * 4], 0, (new - old) * 4 * sizeof(int64_t))
    memset(&s.touched[old], 0, (new - old) * sizeof(uint8_t))
    for i in range(old, new):
        s.cov[i] = NULL
        s.clon[i] = NULL
        s.clonR[i] = NULL
    s.capacity = new
    return 0


cdef void _free(LevelState *s) noexcept:
    free(s.counts)
    free(s.mm_values)
    free(s.touched)
    free(s.cov)
    free(s.clon)
    free(s.clonR)


# ---------------------------------------------------------------------------------------------
# SNV calling (C ports of snv_utilities.call_snv_site / calculate_clonality)
# ---------------------------------------------------------------------------------------------

cdef inline int _argmax4(const int64_t *c) noexcept:
    cdef int i, best = 0
    for i in range(1, 4):
        if c[i] > c[best]:
            best = i
    return best


cdef inline int _call_snv_site(const int64_t *c, int64_t total, char ref_base, const int64_t *thresholds,
                               int64_t n_thresholds, int64_t fallback, int64_t min_cov, double min_freq,
                               int *morphia) noexcept:
    """
    Returns -2 if the site isn't counted (call_snv_site's None), -1 if it isn't a SNV,
    otherwise the index of the consensus base. morphia gets the number of bases present.
    """
    cdef int i, present = 0, top
    cdef int64_t min_bases
    morphia[0] = 0
    if total < min_cov:
        return -2

    min_bases = thresholds[total] if total < n_thresholds else fallback
    for i in range(4):
        if c[i] >= min_bases and <double>c[i] / <double>total >= min_freq:
            present += 1
    morphia[0] = present

    top = _argmax4(c)
    if present > 1:
        return top
    elif present == 1 and C2P_CHARS[top] != ref_base:
        return top
    elif present == 0:
        return top
    return -1


cdef inline double _clonality(const int64_t *c) noexcept:
    cdef double s = <double>(c[0] + c[1] + c[2] + c[3])
    return ((<double>c[0] / s) * (<double>c[0] / s) + (<double>c[1] / s) * (<double>c[1] / s)
            + (<double>c[2] / s) * (<double>c[2] / s) + (<double>c[3] / s) * (<double>c[3] / s))


cdef inline double _rarefied_clonality(const int64_t *c, int64_t total, int64_t rarefied_coverage,
                                       bitgen_t *bitgen, binomial_t *binomial) noexcept:
    """Same draw as Generator.multinomial(rarefied_coverage, counts / total)"""
    cdef double p[4]
    cdef int64_t rc[4]
    cdef int i
    for i in range(4):
        p[i] = <double>c[i] / <double>total
        # random_multinomial stops once every read is assigned; later categories must read 0
        rc[i] = 0
    random_multinomial(bitgen, rarefied_coverage, rc, p, 4, binomial)
    return _clonality(rc)


@cython.wraparound(True)
def _null_model_thresholds(null_model):
    """null_model dict -> (array of thresholds by coverage, fallback for larger coverages)"""
    fallback = null_model[-1]
    size = max(k for k in null_model if k >= 0) + 1
    thresholds = np.full(size, fallback, dtype=np.int64)
    for coverage, threshold in null_model.items():
        if coverage >= 0:
            thresholds[coverage] = threshold
    return thresholds, fallback


# ---------------------------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------------------------

def process_bam_sites(scaffold, seq, IteratorColumnRegion iterator, dict covT, dict clonT, dict clonTR,
                      dict p2c, read_to_snvs, dict snv2mm2counts, Stable, pileup_counts, int64_t mLen,
                      null_model, R2M, rng, int64_t start=0, **kwargs):
    '''
    Iterate through the pileup and fill in the per-split profile; see profile_utilities.process_bam_sites
    '''
    global _active_levels

    cdef int64_t min_cov = int(kwargs.get('min_cov', 5))
    cdef int64_t min_covR = int(kwargs.get('rarefied_coverage', 5))
    cdef double min_freq = float(kwargs.get('min_freq', .05))
    cdef bint store_everything = kwargs.get('store_everything', False)

    cdef bytes ref_bytes = str(seq).encode('ascii')
    cdef const char *ref = ref_bytes
    if len(ref_bytes) != mLen:
        raise ValueError(f"sequence length {len(ref_bytes)} != split length {mLen}")

    thresholds_arr, fallback_obj = _null_model_thresholds(null_model)
    cdef int64_t[::1] thresholds = thresholds_arr
    cdef int64_t n_thresholds = thresholds.shape[0]
    cdef int64_t fallback = fallback_obj

    cdef object bit_generator = rng.bit_generator
    cdef bitgen_t *bitgen = <bitgen_t *>PyCapsule_GetPointer(bit_generator.capsule, "BitGenerator")
    cdef binomial_t binomial
    memset(&binomial, 0, sizeof(binomial_t))

    cdef _ReadLevels levels = _ReadLevels(R2M)
    cdef list mms = levels.mms
    cdef LevelState state
    memset(&state, 0, sizeof(LevelState))

    cdef int64_t[::1] cov_view
    cdef float[::1] clon_view
    cdef int64_t[::1] pileup_view

    cdef int ret, n, x, k, j, b, base_index, call, morphia, var_index, n_touched
    cdef int64_t n_levels = 0
    cdef int64_t lvl, rel, total, q, tmp
    cdef int64_t cum[4]
    cdef int64_t var_counts[4]
    cdef int64_t *touched_order = NULL
    cdef int64_t touched_capacity = 0
    cdef const bam_pileup1_t *p
    cdef bint any_snp
    cdef uint32_t min_base_quality = iterator.min_base_quality

    _set_constructor(iterator.pileup_iter, _assign_level)
    _active_levels = levels
    try:
        with bit_generator.lock:
            while True:
                ret = iterator.cnext()
                if ret < 0:
                    raise ValueError("error during iteration")
                if ret == 0:
                    break
                if levels.error is not None:
                    raise levels.error
                if iterator.truncate:
                    if iterator.start > iterator.pos:
                        continue
                    if iterator.pos >= iterator.stop:
                        break

                n = iterator.n_plp
                rel = iterator.pos - start
                if rel < 0 or rel >= mLen:
                    raise IndexError(f"position {iterator.pos} is outside the split")

                # Make sure per-level arrays cover every level assigned so far
                if n_levels < len(mms):
                    _grow(&state, len(mms))
                    for k in range(n_levels, len(mms)):
                        state.mm_values[k] = mms[k]
                    n_levels = len(mms)
                if touched_capacity < state.capacity:
                    touched_order = <int64_t *>realloc(touched_order, state.capacity * sizeof(int64_t))
                    if touched_order == NULL:
                        raise MemoryError()
                    touched_capacity = state.capacity

                # Count bases per mm level; levels are recorded in first-seen order
                n_touched = 0
                for x in range(n):
                    p = &iterator.plp[x]
                    q = bam_get_qual(p.b)[p.qpos] if p.qpos < p.b.core.l_qseq else 0
                    if q < min_base_quality:
                        continue
                    if p.is_del or p.is_refskip:
                        continue
                    lvl = p.cd.i
                    if lvl < 0:
                        continue
                    if not state.touched[lvl]:
                        state.touched[lvl] = 1
                        touched_order[n_touched] = lvl
                        n_touched += 1
                    # The level is recorded even for an N base, as it always has been
                    b = bam_seqi(bam_get_seq(p.b), p.qpos) if p.qpos < p.b.core.l_qseq else N_CODE
                    base_index = NT16_TO_BASE[b]
                    if base_index >= 0:
                        state.counts[lvl * 4 + base_index] += 1

                # Coverage per level (covT keys are created in first-seen order)
                for k in range(n_touched):
                    lvl = touched_order[k]
                    if state.cov[lvl] == NULL:
                        arr = np.zeros(mLen, dtype=int)
                        covT[mms[lvl]] = arr
                        cov_view = arr
                        state.cov[lvl] = &cov_view[0]
                    state.cov[lvl][rel] = (state.counts[lvl * 4] + state.counts[lvl * 4 + 1]
                                           + state.counts[lvl * 4 + 2] + state.counts[lvl * 4 + 3])

                # Sort levels by mm value for the cumulative pass (few levels; insertion sort)
                for k in range(1, n_touched):
                    tmp = touched_order[k]
                    j = k - 1
                    while j >= 0 and state.mm_values[touched_order[j]] > state.mm_values[tmp]:
                        touched_order[j + 1] = touched_order[j]
                        j -= 1
                    touched_order[j + 1] = tmp

                # SNV calling on cumulative counts (reads with <= mm mismatches)
                any_snp = False
                snv_bases = set()
                cum[0] = cum[1] = cum[2] = cum[3] = 0
                for k in range(n_touched):
                    lvl = touched_order[k]
                    for j in range(4):
                        cum[j] += state.counts[lvl * 4 + j]
                    total = cum[0] + cum[1] + cum[2] + cum[3]
                    mm = mms[lvl]

                    if state.clon[lvl] == NULL:
                        arr = np.full(mLen, fill_value=np.nan, dtype="float32")
                        clonT[mm] = arr
                        clon_view = arr
                        state.clon[lvl] = &clon_view[0]
                    if state.clonR[lvl] == NULL:
                        arr = np.full(mLen, fill_value=np.nan, dtype="float32")
                        clonTR[mm] = arr
                        clon_view = arr
                        state.clonR[lvl] = &clon_view[0]

                    call = _call_snv_site(cum, total, ref[rel], &thresholds[0], n_thresholds, fallback,
                                          min_cov, min_freq, &morphia)

                    if total >= min_cov:
                        state.clon[lvl][rel] = <float>_clonality(cum)
                    if total >= min_covR:
                        if total == 0:
                            raise ValueError("rarefied_coverage must be at least 1")
                        state.clonR[lvl][rel] = <float>_rarefied_clonality(cum, total, min_covR, bitgen, &binomial)

                    if call == -2: # not counted
                        continue
                    elif call != -1: # SNV
                        # Variant base: most common base other than the consensus (first one on ties)
                        for j in range(4):
                            var_counts[j] = cum[j]
                        var_counts[call] = 0
                        var_index = _argmax4(var_counts)
                        _record_snv(Stable, scaffold, rel, chr(ref[rel]), cum, C2P[call], C2P[var_index],
                                    mm, morphia, null_model, min_cov, min_freq)

                        if morphia >= 2:
                            any_snp = True
                            snv_bases.add(C2P[call])
                            snv_bases.add(C2P[var_index])
                        elif morphia == 1 and any_snp:
                            p2c[rel] = True

                    # if it's now not a SNP, but it was in the past, mark it cryptic
                    elif any_snp:
                        p2c[rel] = True

                if store_everything:
                    pileup_view = pileup_counts[rel]
                    for j in range(4):
                        pileup_view[j] = cum[j]

                if any_snp:
                    _record_linked_reads(read_to_snvs, snv2mm2counts, iterator.plp, n, rel, snv_bases,
                                         min_base_quality, &state, mms)

                # Reset this column's counts
                for k in range(n_touched):
                    lvl = touched_order[k]
                    state.touched[lvl] = 0
                    for j in range(4):
                        state.counts[lvl * 4 + j] = 0
    finally:
        _active_levels = None
        free(touched_order)
        _free(&state)


cdef _record_snv(Stable, scaffold, int64_t pos, ref_base, const int64_t *c, con_base, var_base,
                 mm, int morphia, null_model, int64_t min_cov, double min_freq):
    counts = np.array([c[0], c[1], c[2], c[3]], dtype=int)
    SNP_class = inStrain.profile.snv_utilities.calc_snp_class(con_base, ref_base, var_base, counts,
                                                               morphia, null_model, min_cov=min_cov,
                                                               min_freq=min_freq)
    Stable['scaffold'].append(scaffold)
    Stable['position'].append(pos)
    Stable['ref_base'].append(ref_base)
    for b, count in zip(['A', 'C', 'T', 'G'], counts):
        Stable[b].append(count)
    Stable['con_base'].append(con_base)
    Stable['var_base'].append(var_base)
    Stable['mm'].append(mm)
    Stable['allele_count'].append(morphia)
    Stable['class'].append(SNP_class)


cdef _record_linked_reads(read_to_snvs, dict snv2mm2counts, const bam_pileup1_t *plp, int n, int64_t rel,
                          set snv_bases, uint32_t min_base_quality, LevelState *state, list mms):
    """Reads carrying a SNV base at this column, and the column's per-level counts, for linkage"""
    cdef int x, j, b, base_index
    cdef int64_t q, lvl
    cdef const bam_pileup1_t *p
    cdef const char *qname

    # Per-level counts at this column, in the order levels were first seen
    MMcounts = defaultdict(inStrain.profile.profile_utilities._4zeros)
    for x in range(n):
        p = &plp[x]
        q = bam_get_qual(p.b)[p.qpos] if p.qpos < p.b.core.l_qseq else 0
        if q < min_base_quality or p.is_del or p.is_refskip or p.cd.i < 0:
            continue
        mm = mms[p.cd.i]
        if mm not in MMcounts:
            MMcounts[mm] = np.array([state.counts[p.cd.i * 4 + j] for j in range(4)], dtype=int)

        b = bam_seqi(bam_get_seq(p.b), p.qpos) if p.qpos < p.b.core.l_qseq else N_CODE
        base_index = NT16_TO_BASE[b]
        if base_index < 0:
            continue
        base = C2P[base_index]
        if base in snv_bases:
            qname = bam_get_qname(p.b)
            read_name = PyUnicode_DecodeUTF8(qname, strlen(qname), NULL)
            read_to_snvs[mm][read_name].append(str(rel) + ":" + base)

    snv2mm2counts[rel] = MMcounts
