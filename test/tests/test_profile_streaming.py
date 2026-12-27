"""
Profiling with one process and with several must give the same tables, row order included:
scaffolds are merged as their splits finish, then put back in profiling order.
"""

import importlib
import logging

import pandas as pd

import inStrain
import inStrain.argumentParser
import inStrain.controller
import inStrain.SNVprofile

from tests.test_utils import BTO

# Linkage's normalized values are random draws, unseeded as in upstream 1.6.3
UNSEEDED = ['r2_normalized', 'd_prime_normalized']
TABLES = ['cumulative_scaffold_table', 'cumulative_snv_table', 'raw_snp_table', 'raw_linkage_table',
          'genes_table', 'genes_coverage', 'genes_clonality', 'genes_SNP_count', 'SNP_mutation_types']


def _profile(BTO, name, processes):
    importlib.reload(logging)
    base = BTO.test_dir + name
    # Small windows, so scaffolds have several splits to merge
    cmd = "inStrain profile {0} {1} -o {2} -g {3} -p {4} --window_length 3000 --skip_genome_wide " \
          "--skip_plot_generation".format(BTO.bam1, BTO.fasta, base, BTO.genes, processes)
    inStrain.controller.Controller().main(inStrain.argumentParser.parse_args(cmd.split(' ')[1:]))
    return inStrain.SNVprofile.SNVprofile(base)


def test_profile_same_with_one_or_many_processes(BTO):
    single = _profile(BTO, 'p1', 1)
    multi = _profile(BTO, 'p3', 3)

    scaffolds = single.get('cumulative_scaffold_table')['scaffold'].unique()
    assert len(scaffolds) > 1

    for table in TABLES:
        a = single.get(table)
        b = multi.get(table)
        assert a is not None and len(a) > 0, table
        a = a.drop(columns=[c for c in UNSEEDED if c in a.columns])
        b = b.drop(columns=[c for c in UNSEEDED if c in b.columns])
        pd.testing.assert_frame_equal(a, b, obj=table)

    for name in ['covT', 'clonT', 'clonTR']:
        a = single.get(name)
        b = multi.get(name)
        assert list(a.keys()) == list(b.keys()), name
        for scaff in a:
            assert list(a[scaff].keys()) == list(b[scaff].keys()), (name, scaff)
            for mm in a[scaff]:
                pd.testing.assert_series_equal(a[scaff][mm], b[scaff][mm], obj=(name, scaff, mm))
