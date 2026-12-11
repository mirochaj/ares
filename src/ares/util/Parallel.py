"""

Parallel.py

Author: Jordan Mirocha
Affiliation: Caltech
Created on: Fri Dec 11 09:40:12 2026

Description: Import mpi4py only when launched by an MPI launcher, since
importing mpi4py.MPI initializes MPI, which takes ~1 s. Override with
ARES_MPI=1 (force) or ARES_MPI=0 (never).

"""

import os

# Open MPI, MPICH/Intel MPI (Hydra), PMIx
_MPI_ENV_VARS = ('OMPI_COMM_WORLD_SIZE', 'PMI_SIZE', 'PMI_RANK',
    'PMIX_RANK', 'MPI_LOCALNRANKS')

def _launched_with_mpi():
    flag = os.environ.get('ARES_MPI')
    if flag is not None:
        return flag.strip().lower() not in ('', '0', 'false', 'no')
    return any(k in os.environ for k in _MPI_ENV_VARS)

MPI = None
rank = 0
size = 1

if _launched_with_mpi():
    try:
        from mpi4py import MPI
        rank = MPI.COMM_WORLD.rank
        size = MPI.COMM_WORLD.size
    except ImportError:
        MPI = None