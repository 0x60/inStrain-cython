# Testing the Cython profile kernel locally

This branch (`refactor/profile-performance`) speeds up `inStrain profile` without changing
its results:

- The per-position loop of `profile` (base counts, SNV calling, clonality, linkage reads)
  moved from Python into a compiled Cython module, `inStrain/profile/_pileup.pyx`.
- Read pairing, gene-level metrics and `compare` overlap counting were sped up in Python.

All deterministic outputs match upstream inStrain 1.12.2. The one intended difference is that
rarefied nucleotide diversity (`nucl_diversity_rarefied*`, `clonTR`) now comes from a fixed
seed, so it is the same on every run. It still differs from upstream's draws by normal
sampling noise.

Because the module is compiled, installing now needs a C compiler and a build step.

## 1. Prerequisites

- **C compiler.** macOS: `xcode-select --install`. Debian/Ubuntu: `sudo apt install build-essential`.
  On a cluster without one, add `compilers` to the conda install below.
- **Python 3.9+** with `setuptools`, `cython>=3`, `numpy` and `pysam` installed *before* inStrain.
  Checked on macOS arm64 (virtualenv: Python 3.12, Cython 3.3, numpy 2.5, pysam 0.24) and on Linux
  aarch64 (Option A below: Python 3.11, numpy 2.4, pysam 0.24 from bioconda).
- **External programs** (for the test suite and for gene/genome profiling): `samtools`, `prodigal`.
  `coverm` is only needed by the 4 `quick_profile` tests.

## 2. Install

### Option A: conda / mamba (recommended on Linux and HPC)

```bash
git clone -b refactor/profile-performance https://github.com/0x60/inStrain-cython.git
cd inStrain-cython

# samtools, prodigal, sambamba, coverm and python 3.11, as in upstream CI
mamba env create -n instrain-cython -f test/environment.yml
mamba activate instrain-cython
mamba install -c conda-forge -c bioconda cython numpy pysam setuptools   # add `compilers` if needed

pip install --no-build-isolation -e .
```

### Option B: virtualenv

```bash
git clone -b refactor/profile-performance https://github.com/0x60/inStrain-cython.git
cd inStrain-cython

python3 -m venv .venv && . .venv/bin/activate
pip install --upgrade pip
pip install setuptools cython numpy pysam

pip install --no-build-isolation -e .
# samtools and prodigal from your package manager, e.g. `brew install samtools prodigal`
```

`--no-build-isolation` is required. It builds the kernel against the numpy and pysam in *this*
environment. Without it, pip tries to build in an empty sandbox and fails with
`ModuleNotFoundError: No module named 'numpy'`.

Use the editable install (`-e`) for testing. It compiles `_pileup.*.so` into the source tree,
which is also what the test suite imports.

### Check the install

```bash
python -c "import inStrain.profile._pileup as k; print(k.__file__)"
inStrain -h | head -3
```

## 3. Run the test suite

```bash
pip install pytest pytest-timeout
pytest -p no:cacheprovider --timeout 900 -rfEs test/tests
git checkout -- test/test_data   # the tests rewrite a few files in test_data; discard them
```

Expected, with the Option A environment: `136 passed, 3 skipped`. The skips are marked
"only run as-needed" or "not functional" upstream.

Without `coverm` (e.g. Option B), the 4 `test_quick_profile_*` tests fail with `FileNotFoundError`.
Without `sambamba`, one more test is skipped. Both come from the environment, not this branch.

Tests specific to this branch:

- `test/tests/test_pileup_kernel.py` checks that the compiled kernel gives the same tables as
  the original Python loop, kept as an oracle in `test/tests/reference_profile.py`.
- `test/tests/test_hot_loops.py` checks the Python-level changes against copies of the code
  they replaced.

## 4. Compare against upstream on your own data

Install upstream inStrain in a **separate** environment, since both provide the `inStrain`
command:

```bash
mamba create -n instrain-upstream -c conda-forge -c bioconda instrain=1.12.2
# or: python3 -m venv ~/instrain-upstream && ~/instrain-upstream/bin/pip install inStrain==1.12.2
```

Run the same command in both environments, with the same `-p`, and time each run:

```bash
# in instrain-upstream
/usr/bin/time -v inStrain profile sample.bam contigs.fa -o upstream/sample.IS -p 8 -g genes.fna -s genomes.stb
# in instrain-cython
/usr/bin/time -v inStrain profile sample.bam contigs.fa -o cython/sample.IS   -p 8 -g genes.fna -s genomes.stb
```

On macOS, use `/usr/bin/time -l` instead of `-v`. Wall time and maximum resident set size are
the numbers to compare. `inStrain ... --run_statistics` also writes a per-stage timing report.

Then diff the two outputs. This works from either environment, since it only needs
pandas, numpy and h5py:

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

## 5. Rebuilding

Re-run `pip install --no-build-isolation -e .` after any of these:

- you edit `inStrain/profile/_pileup.pyx`;
- you upgrade or downgrade **pysam** or **numpy**. The kernel is compiled against their C
  headers, and a stale build can fail at import or misbehave.

`git status` will show the generated `inStrain/profile/_pileup.c` and `_pileup.*.so` as
untracked. That's expected; don't commit them.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'numpy'` during `pip install` | Add `--no-build-isolation`, and install numpy, pysam, cython and setuptools first |
| `ModuleNotFoundError: No module named 'inStrain.profile._pileup'` | The kernel isn't built: re-run the install, from the repo root |
| `ImportError` / undefined symbol from `_pileup` after an upgrade | pysam or numpy changed since the build: rebuild (section 5) |
| `error: command 'gcc' failed` / `cc: not found` | Install a C compiler (section 1) |
| `library not found for -lnpyrandom` | Your numpy lacks its static C libraries (rare; some distro packages). Use numpy from pip or conda-forge |
