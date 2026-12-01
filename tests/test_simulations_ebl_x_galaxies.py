"""

test_simulations_ebl_x_galaxies.py

Author: Jordan Mirocha
Affiliation: Caltech
Created on: Fri Nov 20 12:59:30 2026

Description:

"""

import ares
import pytest
import numpy as np

pytestmark = pytest.mark.slow

def test():

    pars = ares.util.ParameterBundle('mirocha2025:smhm_univ')
    pars['progress_bar'] = False
    sim = ares.simulations.Simulation(**pars)

    kwargs = {}
    ell_modes = np.array([1e4])
    channels = np.array([[1, 1.05], [2., 2.05]])
    zbins = np.array([[0.1, 0.2], [0.2, 0.3], [0.3, 0.4]])
    selection = {'mag': [('sdss_z', 19.5)]}
    mask = {'mag': [('sdss_z', 16)]}

    ptot = sim.get_ebl_x_galaxies(ell_modes,
        waves=channels, 
        zbins=zbins,
        selection_criteria=selection, 
        masking_criteria=mask,
        cache_ipop_mtx=None,
        **kwargs)
    
    ##
    # Check that all crosses are positive
    assert np.all(ptot > 0), "Got some crosses == 0!"

    ##
    # Check shape
    assert np.all(ptot.shape == (len(ell_modes), len(channels), len(zbins)))

    # Check that sum over populations recovers total.
    assert np.allclose(sim.xs_by_pop.sum(axis=(0, 1)), ptot, rtol=1e-6)

    ##
    # Get the crossword: shape = (3, num pops, num pops)
    # where the first axis corresponds to the shot, 1-h, and 2-h terms.
    crossword = ares.util.Misc.get_hmod_elements(sim, fluctuation_type=1)

    # Just grab 1 mode, 1 wavelength, 1 z bin
    # First three dims are (term, pop, pop)
    p_1m1w1z = sim.xs_by_term[:,:,:,0,0,0]
    # Make binary
    p_1m1w1z_bin = np.array(p_1m1w1z != 0, dtype=int)

    bad = np.argwhere(crossword != p_1m1w1z_bin)

    assert np.all(crossword == p_1m1w1z_bin), \
       f"Issue with galaxy/EBL cross-correlation crossword! bad elements = {bad}"

    ##
    # Check that we can use the cache and add IHL and get
    # (a) the same result excluding IHL and (b) boosted
    # power on large scales with IHL.
    ptot_cache = sim.get_ebl_x_galaxies(ell_modes,
        waves=channels, 
        zbins=zbins,
        selection_criteria=selection, 
        masking_criteria=mask,
        cache_ipop_mtx=((ell_modes, channels, zbins), sim.xs_by_z),
        **kwargs)
    
    assert np.allclose(ptot_cache, ptot)

    ihl = ares.util.ParameterBundle('mirocha2025:ihl_fid')
    ihl.num = 4
    pars_wihl = pars.copy()
    pars_wihl.update(ihl)
    sim_wihl = ares.simulations.Simulation(**pars_wihl)
    ptot_wihl = sim_wihl.get_ebl_x_galaxies(ell_modes,
        waves=channels, 
        zbins=zbins,
        selection_criteria=selection, 
        masking_criteria=mask,
        cache_ipop_mtx=((ell_modes, channels, zbins), sim.xs_by_z),
        **kwargs)
    
    assert np.all(ptot_wihl >= ptot), \
        "Adding IHL can only boost cross power"

    
    ##
    # Could check that we can recover ptot from Limber integrals

    ##
    # Check that we get the same answer by summing result
    # in two bins (n-weighte) as we do doing one z bin in 
    # one shot

    # (pops, waves, zbins, 2) : last dim is (volume dens, surface dens)
    n = sim.num_by_pop[:,0,:,1].sum(axis=0)

    ptot_1z_a = np.sum(n * ptot[0,0,:]) / np.sum(n)

    ptot_1z_b = sim.get_ebl_x_galaxies(ell_modes,
        waves=channels, 
        zbins=np.array([[zbins.min(), zbins.max()]]),
        selection_criteria=selection, 
        masking_criteria=mask,
        cache_ipop_mtx=None,
        **kwargs)
    
    print(ptot_1z_a, ptot_1z_b[0,0,0])
    
    assert np.allclose(ptot_1z_a, ptot_1z_b[0,0,0], rtol=1e-3), \
        "Fails reconstruction of C_ell in broad bin from sum of narrow bins!"
    

    ##
    # Check for consistency with gg and II by imposing
    # toy model where n=1, b=1, focc=1, and L(m) is constant
    #pars_toy = ares.util.ParameterBundle('mirocha2025:basic_settings')
    #p_focc1 = ares.util.ParameterBundle('mirocha2025:centrals_sf')
    #p_focc1.num = 0
    #pars_toy.update(p_focc1)
    #pars_toy['pop_focc{0}'] = 1
    #pars_toy['pop_fstar{0}'] = 0.1
    #pars_toy['pop_sfr{0}'] = 1.
    #pars_toy['halo_bias'] = False
    #pars_toy.update(ares.util.ParameterBundle('mirocha2025:no_sed_modeling'))
#
    #pars_toy['progress_bar'] = False
#
    ## Slightly harder part: use a flat spectrum
    #pars_toy['pop_sed{0}'] = 'pl'
    #pars_toy['pop_alpha{0}'] = 0
    #sim_toy = ares.simulations.Simulation(**pars_toy)
#
    #ptot = sim_toy.get_ebl_x_galaxies(ell_modes,
    #    waves=channels, 
    #    zbins=zbins,
    #    selection_criteria=selection, 
    #    masking_criteria=mask,
    #    cache_ipop_mtx=None,
    #    **kwargs)



if __name__ == '__main__':
    test()