# Testing the Cython profile kernel on inStrain 1.6.3

This branch (`refactor/profile-performance-1.6.3`) is upstream inStrain **1.6.3**, the same code
PyPI and Bioconda ship as 1.6.3 (upstream commit `f270795`), with the `profile` speedups applied:

- The per-position loop of `profile` (base counts, SNV calling, clonality, linkage reads)
  moved from Python into a compiled Cython module, `inStrain/profile/_pileup.pyx`.
- Read pairing, gene-level metrics and `compare` overlap counting were sped up in Python.
- `profile` uses less memory:
  - read pairs are collected and filtered as per-scaffold arrays;
  - workers share the filtered reads through a memory-mapped table (a temporary
    `read_levels_*` folder in the `.IS` folder, removed when profiling ends) instead of each
    command carrying its scaffold's reads;
  - scaffolds are merged as soon as their splits finish, without a Manager process, and tables
    come out in the same order at any `-p`;
  - profile arguments and sequences are sent once per worker, not copied per command.

If a profile worker dies (for example, killed for running out of memory), `profile` now
exits with an error instead of waiting forever.

Results are 1.6.3's. SNV thresholds, gene SNV counts (SNV = exactly 2 alleles), and the stored
compare overlaps (sets) all keep 1.6.3's behavior, not later versions'. The one intended
difference is that rarefied nucleotide diversity (`nucl_diversity_rarefied*`, `clonTR`) now
comes from a fixed seed. It is the same on every run, and differs from upstream's draws only
by sampling noise.

Because the module is compiled, installing needs a C compiler and a build step.

## 1. Environment

1.6.3 needs an old stack: Python 3.8, **biopython 1.74** (1.6.3 imports
`Bio.codonalign.codonalphabet`, removed in 1.78), numba, and pandas ≤ 2.0. Use the versions
Bioconda resolves for `instrain=1.6.3` today, so this branch and upstream 1.6.3 run on the
same stack:

| Package | Version |
|---|---|
| python | 3.8.20 |
| numpy | 1.24.4 |
| pandas | 2.0.3 |
| pysam | 0.22.1 |
| biopython | 1.74 |
| numba | 0.58.1 |
| cython | 3.0.11 (build only) |

Checked on Linux x86_64 (build) and Linux aarch64 (build + tests). macOS is untested.

### Linux x86_64

```bash
git clone -b refactor/profile-performance-1.6.3 https://github.com/0x60/inStrain-cython.git
cd inStrain-cython

mamba create -n instrain-cython-163 -c conda-forge -c bioconda \
  python=3.8.20 numpy=1.24.4 pandas=2.0.3 pysam=0.22.1 biopython=1.74 numba=0.58.1 \
  scipy=1.10.1 h5py=3.11.0 networkx=3.1 lmfit=1.3.2 matplotlib-base=3.7.3 seaborn=0.13.2 \
  drep=4.0.7 samtools prodigal pytest psutil tqdm scikit-learn \
  cython=3.0.11 setuptools compilers
mamba activate instrain-cython-163

pip install --no-build-isolation -e .
```

### Linux aarch64 (and anywhere conda has no biopython 1.74)

Bioconda/conda-forge have no aarch64 build of biopython 1.74. Leave it out of the
`mamba create` line above, then compile it with pip before installing inStrain:

```bash
pip install --no-binary biopython biopython==1.74
pip install --no-build-isolation -e .
```

### Notes

- `--no-build-isolation` is required. It builds the kernel against the numpy and pysam in *this*
  environment. Without it, pip tries to build in an empty sandbox and fails with
  `ModuleNotFoundError: No module named 'numpy'`.
- Use the editable install (`-e`). It compiles `_pileup.*.so` into the source tree, which is also
  what the test suite imports.

### Check the install

```bash
python -c "import inStrain.profile._pileup as k, pysam; print(k.__file__, pysam.__version__)"
inStrain -h | head -3     # ...::: inStrain v1.6.3 :::...
```

## 2. Run the test suite

1.6.3's tests mix `import tests.test_utils` and `from test_utils import ...`, and find
`bin/inStrain` relative to the working directory. Run them from `test/`, with `test/tests` on
the path:

```bash
cd test
PYTHONPATH=tests python -m pytest -p no:cacheprovider -q -rfEs tests
cd .. && git checkout -- test/test_data   # the tests rewrite a few files in test_data; discard them
```

Expected in the environment above: `23 failed, 256 passed, 1 skipped`.

The 23 failures are upstream 1.6.3's own. Upstream 1.6.3 fails exactly these 23 in the same
environment; it's too old for pandas 2 / numpy 1.24, and the 3 `quick_profile` tests need
`coverm`:

```
test_auxiliary_scripts.py::test_rarefaction_curve_0
test_compare.py::test_compare_19                test_compare.py::test_compare_21
test_genes.py::test_genes_1
test_plotting.py::test_plotting_1 .. _4         test_plotting.py::test_plot_10_squareform
test_polymorpher.py::test_polymorpher_integrated_0 .. _3
test_polymorpher.py::test_polymorpher_log
test_polymorpher.py::test_polymorpher_unit_0    test_polymorpher.py::test_polymorpher_unit_2
test_polymorpher.py::test_polymorpher_unit_3
test_profile.py::test_profile_0                 test_profile.py::test_profile_4
test_profile.py::test_profile_11
test_quick_profile.py::test_quick_profile_0 .. _2
```

Anything else failing is a regression. Tests specific to this branch, which should all pass:

- `tests/test_pileup_kernel.py` checks that the compiled kernel gives the same tables as the
  original Python loop, kept as an oracle in `tests/reference_profile.py`.
- `tests/test_hot_loops.py` checks the Python-level changes against verbatim copies of the
  1.6.3 code they replaced.
- `tests/test_filter_columnar.py` checks the array-based read filtering against verbatim copies
  of the 1.6.3 filter code, for every pairing filter, with and without priority reads.
- `tests/test_read_table.py` checks that the shared read table answers every lookup as the
  read dictionary does, in Python and in the kernel.
- `tests/test_profile_streaming.py` checks that `-p 1` and `-p 3` give identical tables, row
  order included.
- `tests/test_coverage_table.py` checks the cumulative coverage and clonality in
  `make_coverage_table` against a verbatim copy of the 1.6.3 function, exact to the last bit.

`test_profile_17` was changed to stop counting the runtime report's "Longest running unit"
lines, which name whichever unit happened to be slowest and made it fail at random.

Upstream bug to know about: `test_profile_0` / `_4` fail because 1.6.3 can't store
`--store_everything` pileup counts with numpy ≥ 1.24
(`ValueError: setting an array element with a sequence`). Upstream fixed this after 1.6.3.

## 3. Compare against upstream 1.6.3 on your own data

Install upstream 1.6.3 in a **separate** environment, since both provide the `inStrain` command:

```bash
mamba create -n instrain-163 -c conda-forge -c bioconda instrain=1.6.3      # Linux x86_64
# elsewhere: the same environment as section 1 without cython, then
#   pip install --no-binary biopython biopython==1.74 && pip install --no-deps inStrain==1.6.3
```

Run the same command in both environments, with the same `-p`, and time each run:

```bash
# in instrain-163
/usr/bin/time -v inStrain profile sample.bam contigs.fa -o upstream/sample.IS -p 8 -g genes.fna -s genomes.stb
# in instrain-cython-163
/usr/bin/time -v inStrain profile sample.bam contigs.fa -o cython/sample.IS   -p 8 -g genes.fna -s genomes.stb
```

On macOS, use `/usr/bin/time -l` instead of `-v`. Wall time and maximum resident set size are
the numbers to compare. `--run_statistics` also writes a per-stage timing report.

Then diff the two outputs. Run it in either environment; it only needs pandas, numpy and h5py:

```bash
python auxiliary_scripts/compare_profile_outputs.py upstream/sample.IS cython/sample.IS
```

- Each table and `.hd5` file is reported as `OK` or `DIFF`. The script exits 1 if any
  deterministic value differs.
- Random (rarefied) columns can't match upstream. Only their means are printed, marked
  `check` when more than 5% apart; on a handful of scaffolds, sampling noise alone can exceed
  that. To see how large that noise is, run upstream twice and compare those two outputs.
- Two runs of this branch can be compared with `--rarefied-exact`. Rarefied diversity will
  match exactly; linkage `r2_normalized` / `d_prime_normalized` are still unseeded, as in
  upstream, so they will differ.

## 4. Rebuilding

Re-run `pip install --no-build-isolation -e .` after any of these:

- you edit `inStrain/profile/_pileup.pyx`;
- you upgrade or downgrade **pysam** or **numpy**. The kernel is compiled against their C
  headers, and a stale build can fail at import or misbehave.

`git status` will show the generated `inStrain/profile/_pileup.c` and `_pileup.*.so` as
untracked. That's expected; don't commit them.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `biopython <=1.74 ... does not exist` from mamba | No conda build for your platform: compile it with pip (section 1, aarch64) |
| `ModuleNotFoundError: No module named 'Bio.codonalign.codonalphabet'` | biopython is too new; 1.6.3 needs 1.74 |
| `ModuleNotFoundError: No module named 'numpy'` during `pip install` | Add `--no-build-isolation`, and install numpy, pysam, cython and setuptools first |
| `ModuleNotFoundError: No module named 'inStrain.profile._pileup'` | The kernel isn't built: re-run the install, from the repo root |
| `ModuleNotFoundError: No module named 'test_utils'` | Run the tests as in section 2 (from `test/`, with `PYTHONPATH=tests`) |
| `ImportError` / undefined symbol from `_pileup` after an upgrade | pysam or numpy changed since the build: rebuild (section 4) |
| `error: command 'gcc' failed` / `cc: not found` | Install a C compiler, or add `compilers` to the conda env |
