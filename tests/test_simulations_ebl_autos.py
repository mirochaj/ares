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
    mask = {'mag': [('sdss_z', 16)]}

    ptot = sim.get_ebl_ps(ell_modes,
        waves=channels, 
        masking_criteria=mask,
        **kwargs)
    
    ##
    # Check shape
    assert np.all(ptot.shape == (len(ell_modes), len(channels)))

    # Check that sum over populations recovers total.
    assert np.allclose(sim.ps_by_pop.sum(axis=(0, 1)), ptot, rtol=1e-6)

    ##
    # Get the crossword: shape = (3, num pops, num pops)
    # where the first axis corresponds to the shot, 1-h, and 2-h terms.
    crossword = ares.util.Misc.get_hmod_elements(sim, fluctuation_type=0)

    # Just grab 1 mode, 1 wavelength
    # First three dims are (term, pop, pop)
    p_1m1w1z = sim.ps_by_term[:,:,:,0,0]
    # Make binary
    p_1m1w1z_bin = np.array(p_1m1w1z != 0, dtype=int)

    bad = np.argwhere(crossword != p_1m1w1z_bin)

    assert np.all(crossword == p_1m1w1z_bin), \
       f"Issue with EBL auto crossword! bad elements = {bad}"

    # Terms must sum to the per-population totals.
    assert np.allclose(sim.ps_by_term.sum(axis=0), sim.ps_by_pop, rtol=1e-6)

    ##
    # Population split test
    pars_sfc = ares.util.ParameterBundle('mirocha2025:basic_settings')
    p_focc1 = ares.util.ParameterBundle('mirocha2025:centrals_sf')
    p_focc1.num = 0
    pars_sfc.update(p_focc1)
    pars_sfc['pop_focc{0}'] = 1
    pars_sfc['progress_bar'] = False
    sed_mods = ares.util.ParameterBundle('mirocha2025:sed_modeling_univ')
    pars_sfc['pop_lum_tab{0}'] = sed_mods['pop_lum_tab{0}']
    sim = ares.simulations.Simulation(**pars_sfc)

    ptot_sfc = sim.get_ebl_ps(ell_modes,
        waves=np.array([channels[0]]), 
        masking_criteria=mask,
        **kwargs)
    
    # Run again in two-pop form with focc=0.5
    pars_split = pars_sfc.copy()
    p_focc1b = ares.util.ParameterBundle('mirocha2025:centrals_sf')
    p_focc1b.num = 1
    pars_split.update(p_focc1b)
    pars_split['pop_focc{0}'] = 0.5
    pars_split['pop_focc{1}'] = 0.5
    pars_split['pop_lum_tab{1}'] = sed_mods['pop_lum_tab{0}']

    sim = ares.simulations.Simulation(**pars_split)
    ptot_split = sim.get_ebl_ps(ell_modes,
        waves=np.array([channels[0]]), 
        masking_criteria=mask,
        **kwargs)
    
    assert np.allclose(ptot_split, ptot_sfc), \
        "Issue with pop-split autos summing to full result!"

    ##
    # Same idea but with different mass ranges
    pars_split_M = pars_split.copy()
    pars_split_M['pop_focc{0}'] = 1
    pars_split_M['pop_focc{1}'] = 1
    pars_split_M['pop_Mmax{0}'] = 1e11
    pars_split_M['pop_Mmin{1}'] = 1e11
    
    sim = ares.simulations.Simulation(**pars_split_M)
    ptot_split_M = sim.get_ebl_ps(ell_modes,
        waves=np.array([channels[0]]), 
        masking_criteria=mask,
        **kwargs)
    
    assert np.allclose(ptot_split_M, ptot_sfc), \
        "Issue with mass-split autos summing to full result!"


    


if __name__ == '__main__':
    test()