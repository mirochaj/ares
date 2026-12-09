#!/usr/bin/env python
"""
Description: Installs ARES.
"""

from setuptools import setup, find_packages
from pathlib import Path

setup(
    name='ares',
    version='0.1',
    description='Accelerated Reionization Era Simulations',
    author='Jordan Mirocha',
    author_email='mirochaj@gmail.com',
    url='https://github.com/mirochaj/ares',

    packages=find_packages(
        include=['ares', 'ares.*']
    ),

    package_data={'ares.data': [str(p.relative_to('ares/data')) for p in Path('ares/data/resources').rglob('*') if p.is_file()]},
    entry_points={'console_scripts': ['ares-download-data=ares.data.download:main']},

    python_requires='>=3.12',

    install_requires=[
        'numpy>=2.0',
        'scipy>=1.15',
        'matplotlib',
        'h5py>=3',
        'camb',
        'hmf',
        'mpmath',
        'progressbar2',
    ],

    extras_require={
        'mpi': [
            'mpi4py',
            'dill',
        ],
        'parallel': [
            'pymp-pypi',
        ],
        'inference': [
            'distpy @ git+https://github.com/daba9359/distpy.git@David_Update',
            'emcee==2.2.1',
        ],
        'survey': [
            'pandas',
        ],
        'halo': [
            'hankel',
        ],
    },
)
