"""

test_realizations_logn_v_hmod.py

Author: Jordan Mirocha
Affiliation: Caltech
Created on: Tue Nov 24 11:25:15 2026

Description:

"""

import os
import ares
import pytest
import numpy as np
import powerbox as pbox
from astropy.io import fits
from ares.physics.Constants import sqdeg_per_std, c

pytestmark = pytest.mark.slow

# Will be slow, need to first try to figure out speed-up
@pytest.mark.parametrize('include_scatter', [0, 1])
@pytest.mark.parametrize('include_pops', [[0], [0,1]], ids=['1pop', '2pop'])
def test(tmp_path, include_scatter, include_pops):
    
    logmlim = (11, 13)
    dlogm = None
    zlim = (0.2, 1.)
    # Sticking with ell>1e3 to avoid sample variance effects
    ell = np.array([3e3, 1e4, 1e5])
    channels = np.array([[1., 1.05]])

    pars = ares.util.ParameterBundle('mirocha2025:smhm_univ')
    pars.update(ares.util.ParameterBundle('mirocha2025:no_lines'))

    for popid in include_pops:
        pars[f'pop_Mmin{{{popid}}}'] = 10**logmlim[0]
        pars[f'pop_Mmax{{{popid}}}'] = 10**logmlim[1]
        pars[f'pop_zdead{{{popid}}}'] = zlim[0]
        pars[f'pop_zform{{{popid}}}'] = zlim[1]
    
        # Simplifications to remove random aspects of mock sky
        if not include_scatter:
            pars[f'pop_scatter_sfh{{{popid}}}'] = 0
    
    if len(include_pops) == 1:
        pars['pop_focc{0}'] = 1

    # Default mock sky has no biasinc scheme so turn biasing
    # off in the halo model too
    pars['halo_bias'] = False

    # Quiet time
    pars['progress_bar'] = False
    pars['verbose'] = False

    sim = ares.simulations.Simulation(**pars)

    # Compute intensity autos, galaxy autos, and intensity/galaxy cross.
    ps_hmod_II = sim.get_ebl_ps(ell, np.array([channels[0]]), masking_criteria=None, 
        pops=include_pops)
    ps_hmod_gg = sim.get_galaxy_ps(ell, np.array([zlim]), selection_criteria=None, 
        pops=include_pops)
    ps_hmod_gI = sim.get_ebl_x_galaxies(ell, np.array([channels[0]]), np.array([zlim]), 
        selection_criteria=None, masking_criteria=None, 
        pops=include_pops)
    
    ##
    # Now, we'll create a mock sky and compare to the halo model results
    fov = 5.
    pix = 3.

    # Note: will need to change these if the redshift range is changed
    Lbox = 256
    dims = 128
    
    # Create lognormal realization class
    rlz = ares.realizations.LogNormal(model_name='smhm_univ_sfg_cen', base_dir=tmp_path, 
        Lbox=Lbox, dims=dims, zmin=zlim[0], zmax=zlim[1],
        seed_rho=1049, seed_halo_mass=1942, 
        seed_halo_pos=9591, seed_halo_occ=5920, 
        seed_lum=3193, interpolate_cosmology_in_z=True, lightcone_corr=1,
        **pars)
    
    rlz.generate_cats(fov, channels=['Mh'], logmlim=logmlim, dlogm=dlogm,
        clobber=1, verbose=0, include_pops=include_pops)

    rlz.generate_cats(fov, channels=[channels[0]], logmlim=logmlim, dlogm=dlogm,
        clobber=1, verbose=0, include_pops=include_pops, cat_units='MJy')
    
    sim_dir = f'{tmp_path}/fov_5.0/box_256/dim_128/smhm_univ_sfg_cen/zmin_0.200/zmax_1.000/m_11.00_13.00'
    ##
    # Need to circumvent convenience routines usually handled in private repo
    # and load catalogs by hand.
    ginfo = {}
    for field in ['mh', 'z', 'ra', 'dec']:
        for popid in include_pops:
            hdulist = fits.open(f'{sim_dir}/cat_{field}_pop_{popid}.fits')
            ginfo[(popid, field)] = np.array(hdulist[1].data, dtype=float)
    
    ##
    # Check hmf in a few z slices
    zc = 0.15, 0.35, 0.55, 0.75, 0.95
    dz = 0.05

    # Histogram mock halos in these mass bins
    mass_bins = np.arange(8, 15.2, 0.1)
    mass_bins_c = mass_bins[0:-1] + 0.5 * np.diff(mass_bins)[0]

    # Will need to convert mock HMF to dn/dlnm
    dlog10m = np.diff(mass_bins)[0]
    dlnm = np.diff(np.log(10**mass_bins))[0]
    dlog10m_dlnm = dlog10m / dlnm

    nhalo_tot = 0
    for popid in include_pops:
        for zcen in zc:
    
            if zcen < zlim[0]:
                continue
        
            if zcen > zlim[1]:
                continue
    
            zlo, zhi = zcen - dz * 0.5, zcen + dz * 0.5
            iz = rlz.sim.pops[popid].get_zindex(zcen)
            dz = zhi-zlo
    
            ##
            # Note! Must hit with occupation fraction. Mock catalogs are only generated
            # for occupied halos. We've set focc = 1 at the parameter file level, so 
            # it shouldn't matter here, but in general if we change that this will matter.
            dndlnm = rlz.sim.pops[popid].halos.tab_dndlnm[iz,:] \
                * rlz.sim.pops[popid].tab_focc[iz,:]
    
            ##
            # Now, compute HMF from mock catalog
            okz = np.logical_and(ginfo[(popid,'z')] >= zlo, ginfo[(popid,'z')] < zhi)
            h, be = np.histogram(np.log10(ginfo[(popid,'mh')][okz==1]), bins=mass_bins)   
    
            # Compute equivalent volume of the target redshift slice
            vol = rlz.sim.cosm.ProjectedVolume(zcen, fov, dz=dz)
    
            # Convert to lnM bins
            dndlnm_box = (h / vol) * dlog10m_dlnm / dlog10m
    
            err = np.abs(dndlnm_box - np.interp(10**mass_bins_c, 
                rlz.sim.pops[0].halos.tab_M, dndlnm)) / dndlnm_box
            
            # Quite generous. Depends on the width of the zbin,
            # FoV, etc. Worth revisiting but for now, seems OK.
            # Only do comparison in mass bins with > 500 halos.
            ok = h > 1000
            assert np.all(err[ok] < 2e-1), \
                f"Error on hmf (popid={popid}) at z=({zlo:.2f}, {zhi:.2f}): {err[ok]}"

        ##
        # Total number of halos
        nhalo = rlz.sim.pops[popid].halos.get_halo_number_counts(
            zlim, logmlim, focc=sim.pops[popid].tab_focc)
        nhalo_mock = ginfo[(popid,'mh')].size / float(fov)**2
        assert np.allclose(nhalo, nhalo_mock, rtol=1e-1), \
            f"Error on total number of halos (popid={popid}): {nhalo_mock:.2e} (mock) v. {nhalo:.2e} (direct)"

        nhalo_tot += nhalo
        
        ##
        # Redshift distribution of halo number
        dz = 0.05
        zbins = np.arange(zlim[0], zlim[1]+dz, dz)
        zbins_c = zbins[0:-1] + 0.5 * dz
        h, b_e = np.histogram(ginfo[(popid,'z')], bins=zbins)
        b_c = b_e[0:-1] + 0.5 * np.diff(b_e)[0]
        dndz_mock = h / fov**2 / np.diff(b_e)
    
        vol = np.array([rlz.sim.cosm.ProjectedVolume(_z_, 1., dz=sim.pops[0].halos.tab_dz[i]) \
                    for i, _z_ in enumerate(sim.pops[0].halos.tab_z)])
        _dndz = sim.num_by_pop_z[popid,0,:] * vol / sim.pops[popid].halos.tab_dz
        dndz = np.interp(b_c, sim.pops[popid].halos.tab_z, _dndz)
    
        # Quite generous for an integral quantity, perhaps revisit.
        err = np.abs(dndz - dndz_mock) / dndz
        good = err < 2e-1
        # Pretty generous -- sometimes ~20% error at low-z end.
        assert np.all(good), \
            f"Error on dn/dz at z={zbins_c[~good]} err={err[~good]}"
    
    ##
    # Check galaxy counts?


    ##
    # The rest of the checks require a mock map, so generate one
    rlz.generate_maps(fov, pix, np.array([channels[0]]), 
        logmlim=logmlim, dlogm=dlogm,
        dlam=1., clobber=1, verbose=0, include_pops=include_pops)
    
    # Load it in
    img = None
    for popid in include_pops:

        hdulist = fits.open(f'{sim_dir}/map_pix_3.0_1.000_1.050_um_pop_{popid}_prof_delt.fits')
        _img = hdulist[0].data
        hdr = hdulist[0].header

        if img is None:
            img = _img.copy()
        else:
            img += _img

    # Recall that we elected MJy/sr as our map_units. 
    # Let's convert to nW/m^2/sr to compare to the halo model (default units are SI)
    # 10^17 nW/m^2/Hz per Jy
    img_si = img * 1e6 * 1e-17      # MJy -> 10^6 Jy -> 10^-26 W/m^2 -> 10^-17 nW / m^2
    
    # Get frequency of channel (convert from microns to cm)
    nu = c / (hdr['CENTRWV'] * 1e-4)
    
    # Compute power spectrum: give FOV in radians and set a=b=1 to get ell modes out
    ps_mock_II, ell_mock = pbox.get_power((img_si - img_si.mean()) * nu, 
        fov * np.pi / 180., 
        ignore_zero_mode=True, log_bins=1, bins=20, a=1, b=1, 
        dimensionless=False, remove_shotnoise=0)

    ##
    # Check intensity autos
    # Compare at ells from halo model, which are sufficiently small scales
    # to avoid sample variance effects
    err_II = np.abs(ps_hmod_II[:,0] - np.interp(ell, ell_mock, ps_mock_II)) \
        /  ps_hmod_II[:,0]
    assert np.all(err_II < 2e-1), \
        f"Error in intensity autos: {err_II} (ell={ell})"
    
    
    ##
    # Need to make a galaxy overdensity image
    ra_e = dec_e = np.arange(-fov * 0.5 * 3600, fov * 0.5 * 3600 + pix, pix)

    ra_all = []
    dec_all = []
    for popid in include_pops:
        ra_all.extend(ginfo[(popid, 'ra')])
        dec_all.extend(ginfo[(popid, 'dec')])

    ra_all = np.array(ra_all)
    dec_all = np.array(dec_all)

    _img_d, _xe_, _ye_ = np.histogram2d(ra_all * 3600, 
        dec_all * 3600, bins=(ra_e, dec_e))

    img_d = (_img_d - _img_d.mean()) / _img_d.mean()

    ##
    # Check galaxy autos
    ps_mock_gg, ell_mock = pbox.get_power(img_d, fov * np.pi / 180., 
        ignore_zero_mode=True, log_bins=1, bins=20, a=1, b=1, 
        dimensionless=False, remove_shotnoise=0)

    err_gg = np.abs(ps_hmod_gg[:,0] - np.interp(ell, ell_mock, ps_mock_gg)) \
        /  ps_hmod_gg[:,0]
    assert np.all(err_gg < 2e-1), \
        f"Error in galaxy autos: {err_gg} (ell={ell})"
    
    ##
    # Check shot power 
    C_gg_shot = (1 / (nhalo_tot * sqdeg_per_std))
    assert np.allclose(ps_mock_gg[-1], C_gg_shot, rtol=1e-1), \
        f"Issue with galaxy-galaxy shot level: {C_gg_shot:.2e} (analytic) v {ps_mock_gg[-1]:.2e} (mock)"
    assert np.allclose(ps_hmod_gg[-1,0], C_gg_shot, rtol=1e-1), \
        f"Issue with galaxy-galaxy shot level: {C_gg_shot:.2e} (analytic) v {ps_hmod_gg[-1,0]:.2e} (halo model)"
    
    ## 
    # Check crosses
    ps_mock_gI, ell_mock = pbox.get_power((img_si - img_si.mean()) * nu, 
        fov * np.pi / 180., deltax2=img_d,
        ignore_zero_mode=True, log_bins=1, bins=20, a=1, b=1,
        dimensionless=False, remove_shotnoise=0)
    
    err_gI = np.abs(ps_hmod_gI[:,0,0] - np.interp(ell, ell_mock, ps_mock_gI)) \
        /  ps_hmod_gI[:,0,0]
    assert np.all(err_gI < 2e-1), \
        f"Error in galaxy/EBL cross: {err_gI} (ell={ell})"
    

    ##

if __name__ == '__main__':
    if os.environ.get('RUNNER_TEMP') is not None:
        tmp_dir = os.environ.get('RUNNER_TEMP')
    else:
        if not os.path.exists('_tmp_ares_data'):
            os.mkdir('_tmp_ares_data')
        tmp_dir = '_tmp_ares_data'

    test(tmp_dir, include_scatter=0)
    test(tmp_dir, include_scatter=1)
