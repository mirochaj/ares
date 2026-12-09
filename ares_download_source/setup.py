#!/usr/bin/env python
"""
Description: Installs ARES.
"""

from setuptools import setup, find_packages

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
