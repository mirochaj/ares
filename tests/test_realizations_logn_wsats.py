"""

test_realizations_logn_wsats.py

Author: Jordan Mirocha
Affiliation: Caltech
Created on: Tue Nov 24 11:25:08 2026

Description:

"""

import os
import ares
import pytest
import numpy as np
from astropy.io import fits

pytestmark = pytest.mark.slow

# Will be slow, need to first try to figure out speed-up
def test(tmp_path):
    
    pars = ares.util.ParameterBundle('mirocha2025:smhm_univ')
    pars['interpolate_cosmology_in_z'] = True

    fov = 3
    pix = 3
    dlogm = None
    logmlim = 11., 15.
    logmmin_sats = 10
    zlim = (0.01, 1)
    channels = np.array([[1, 1.05]])
    clobber = True
    Lbox = 256
    dims = 128

    rlz = ares.realizations.LogNormal(model_name='approx_sats', base_dir=tmp_path, 
        Lbox=Lbox, dims=dims, zmin=zlim[0], zmax=zlim[1], seed_rho=15, 
        seed_halo_mass=18, seed_halo_pos=14, seed_halo_occ=12, randomise_in_cell=1, mem_concious=0,
        seed_pa=4, seed_nsers=52, seed_sats=11, seed_lum=192, seed_profile=20, **pars)

    rlz.generate_cats(fov=fov, channels=['parents', 'Mh'], logmlim=logmlim, logmmin_sats=logmmin_sats, dlogm=dlogm,
        clobber=clobber, include_pops=[0, '2a', '3a'], verbose=False, use_pbar=True)
    rlz.generate_cats(fov=fov, channels=channels, logmlim=logmlim, 
        logmmin_sats=logmmin_sats, dlogm=dlogm,
        clobber=clobber, include_pops=[0, '2a', '3a'], 
        verbose=False, use_pbar=True)
    rlz.generate_cats(fov=fov, channels=['rvir', 'nsats'], logmlim=logmlim, logmmin_sats=logmmin_sats, dlogm=dlogm,
        clobber=clobber, include_pops=[0], verbose=False, use_pbar=True)
    
    sim_dir = f'{tmp_path}/fov_3.0/box_256/dim_128/approx_sats/zmin_0.010/zmax_1.000/m_11.00_15.00'
    ##
    # Need to circumvent convenience routines usually handled in private repo
    # and load catalogs by hand.
    ginfo = {}
    for field in ['mh', 'z', 'ra', 'dec', 'parents', 'rvir', 'nsats']:
        for popid in [0, '2a', '3a']:
            
            if (popid in [0,1]) and field == 'parents':
                continue
            if (popid not in [0,1] and field in ['rvir', 'nsats']):
                continue

            hdulist = fits.open(f'{sim_dir}/cat_{field}_pop_{popid}.fits')
            ginfo[(popid, field)] = np.array(hdulist[1].data, dtype=float)
    
    ##
    # Not doing any checks yet, just running things.

if __name__ == '__main__':
    if os.environ.get('RUNNER_TEMP') is not None:
        tmp_dir = os.environ.get('RUNNER_TEMP')
    else:
        if not os.path.exists('_tmp_ares_data'):
            os.mkdir('_tmp_ares_data')
        tmp_dir = '_tmp_ares_data'

    test(tmp_dir)
