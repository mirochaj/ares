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
    # Do a few modes mostly so we can check values in absolute sense
    # at a few points.
    ell_modes = np.array([1e3, 1e4, 1e5])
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
    # Check D_ell values since we (roughly) know them from F25+
    known_ell = [1e3, 1e4, 1e5]
    known_Dell = [(1, 10), (10, 100), (1e3, np.inf)]
    for i, _ell_ in enumerate(known_ell):
        # Keeping interpolation here in case user changes `ell_modes` above
        pred_Cell = np.interp(_ell_, ell_modes, ptot[:,0]) # use 1um
        pred_Dell = _ell_ * (_ell_ + 1) * pred_Cell / 2. / np.pi

        assert known_Dell[i][0] <= pred_Dell <= known_Dell[i][1], \
            f"Error with EBL autos at ell={_ell_:.0f}: not in expected range!"
        
    ##
    # Check that we can use the cache and add IHL and get
    # (a) the same result excluding IHL and (b) boosted
    # power on large scales with IHL.
    ptot_cache = sim.get_ebl_ps(ell_modes,
        waves=channels, 
        masking_criteria=mask,
        cache_ipop_mtx=((ell_modes, channels), sim.ps_by_z),
        **kwargs)
    
    assert np.allclose(ptot_cache, ptot)

    ihl = ares.util.ParameterBundle('mirocha2025:ihl_fid')
    ihl.num = 4
    pars_wihl = pars.copy()
    pars_wihl.update(ihl)
    sim_wihl = ares.simulations.Simulation(**pars_wihl)
    ptot_wihl = sim_wihl.get_ebl_ps(ell_modes,
        waves=channels, 
        masking_criteria=mask,
        cache_ipop_mtx=((ell_modes, channels), sim.ps_by_z),
        **kwargs)
    
    assert np.all(ptot_wihl >= ptot), \
        "Adding IHL can only boost auto power"
    
    
    ##
    # From here on, don't need to run all the modes.
    # Just focus on ell=1e3 and slice through 0 for ptot 
    ell_modes = np.array([ell_modes[0]])

    ##
    # Check internal cross: just cross both channels with first channel.
    ptot_x = sim.get_ebl_ps(ell_modes,
        waves=channels, waves2=np.array([channels[0]]*len(channels)),
        masking_criteria=mask,
        **kwargs)
    
    # We should recover the auto when wave2==wave1
    assert np.allclose(ptot_x[0,0], ptot[0,0]), \
        "Auto not recovered by internal cross when wave2=wave1!"
    # Internal cross should be in the same kind of ballpark as the auto.
    assert np.allclose(ptot_x[0,1], ptot[0,1], rtol=2), \
        "Internal cross between 1 and 2 microns more than 2x different than auto!"
    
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

    ##
    # Check zero scatter vs. very very small scatter.
    pars_zero_scat = pars_sfc.copy()
    pars_zero_scat['pop_scatter_sfh{0}'] = 0
    pars_small_scat = pars_sfc.copy()
    pars_small_scat['pop_scatter_sfh{0}'] = 1e-4

    sim_z = ares.simulations.Simulation(**pars_zero_scat)
    sim_s = ares.simulations.Simulation(**pars_small_scat)
    ptot_z = sim_z.get_ebl_ps(ell_modes,
        waves=np.array([channels[0]]), 
        masking_criteria=mask,
        **kwargs)
    ptot_s = sim_s.get_ebl_ps(ell_modes,
        waves=np.array([channels[0]]), 
        masking_criteria=mask,
        **kwargs)
    
    assert np.allclose(ptot_z, ptot_s), \
        "Issue with scatter!"

    


if __name__ == '__main__':
    test()