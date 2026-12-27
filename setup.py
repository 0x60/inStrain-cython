#!/usr/bin/env python

import os

import numpy as np
import pysam
from Cython.Build import cythonize
from setuptools import Extension, setup, find_packages

from inStrain._version import __version__

# Static libraries numpy ships for C use of numpy.random (Generator-compatible multinomial draws)
NUMPY_RANDOM_LIBS = [os.path.join(os.path.dirname(np.random.__file__), 'lib'),
                     os.path.join(np.get_include(), '..', 'lib')]

pileup_kernel = Extension(
    'inStrain.profile._pileup',
    sources=['inStrain/profile/_pileup.pyx'],
    include_dirs=pysam.get_include() + [np.get_include()],
    define_macros=pysam.get_defines(),
    library_dirs=NUMPY_RANDOM_LIBS,
    libraries=['npyrandom', 'npymath'],
)

setup(name='inStrain',
      version=__version__,
      description='Calculation of strain-level metrics',
      url='https://github.com/MrOlm/inStrain',
      author='Matt Olm and Alex Crits-Christoph',
      author_email='mattolm@berkeley.edu',
      license='MIT',
      package_data={'inStrain': ['helper_files/NullModel.txt']},
      #packages=['inStrain'],
      packages=find_packages(),
      ext_modules=cythonize([pileup_kernel]),
      scripts=['bin/inStrain'],
      python_requires='>=3.4.0',
      install_requires=[
          'numpy',
          'pandas>=0.25,!=1.1.3',
          'seaborn',
          'matplotlib',
          'biopython<=1.74',
          'scikit-learn',
          'pytest',
          'tqdm',
          'pysam>=0.15', # This sets a requirement for python 3.7 for now, but so be it. pysam v0.9 (which works on python 3.8) has a broken iterator (has no stop)
          'networkx',
          'h5py',
          'psutil',
          'lmfit',
          'numba'
      ],
      zip_safe=False)
