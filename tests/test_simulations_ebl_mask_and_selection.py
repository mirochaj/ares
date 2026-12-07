"""

test_simulations_ebl_mask_and_selection.py

Author: Jordan Mirocha
Affiliation: Caltech
Created on: Tue Dec  1 11:58:01 2026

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
    ell_modes = np.array([1e3, 1e4, 1e5])
    channels = np.array([[1.0, 1.1]])
    zbins = np.array([[0., 0.25]])

    # First, just mask out bright galaxies and select
    # down to r=19.5 a la BGS (except just use z band).
    ptot = sim.get_ebl_x_galaxies(ell_modes,
        waves=channels, 
        zbins=zbins,
        selection_criteria={'mag': [('sdss_z', 19.5)]}, 
        masking_criteria={'mag': [('sdss_z', 16)]},
        cache_ipop_mtx=None,
        **kwargs)
    
    assert np.all(ptot > 0)

    # First, just mask out bright galaxies and select
    # down to r=19.5 a la BGS (except just use z band).
    ptot_b = sim.get_ebl_x_galaxies(ell_modes,
        waves=channels, 
        zbins=zbins,
        selection_criteria={'mag': [((0.91, 'um'), 19.5)]}, 
        masking_criteria={'mag': [((0.91, 'um'), 16)]},
        cache_ipop_mtx=None,
        **kwargs)
    
    assert np.allclose(ptot, ptot_b, rtol=1e-1), \
        "Masking at monochromatic wavelength inconsistent with band!"
    
    # Check that instead of passing in 
    # selection we could pass a tophat mask
    ptot_2 = sim.get_ebl_x_galaxies(ell_modes,
        waves=channels, 
        zbins=zbins,
        selection_criteria={'mag': [('sdss_z', 19.5)]}, 
        masking_criteria={'mag': [('sdss_z', (-np.inf, 16))]},
        cache_ipop_mtx=None,
        **kwargs)
    assert np.all(ptot_2 > 0)

    assert np.allclose(ptot, ptot_2), \
        "Issue with providing (effective) tophat mask (-infty, 16)!"
    
    ##
    # Now, let's check some non-standard trickery.
    # Let's provide multiple mag cuts to create
    # a map that only knows about galaxies in a 
    # limited mag range.
    ptot_3 = sim.get_ebl_x_galaxies(ell_modes,
        waves=channels, 
        zbins=zbins,
        selection_criteria={'mag': [('sdss_z', 19.5)]}, 
        masking_criteria={'mag': [('sdss_z', (-np.inf, 16)), ('sdss_z', (19.5, np.inf))]},
        cache_ipop_mtx=None,
        **kwargs)
    
    assert np.all(ptot_3 > 0)
    
    # Less light means weaker cross on all scales
    assert np.all(ptot_3 < ptot), \
        "Issue with (actual) tophat mask (<16, >19.5)!"
    
    # Try a different tophat
    ptot_4 = sim.get_ebl_x_galaxies(ell_modes,
        waves=channels, 
        zbins=zbins,
        selection_criteria={'mag': [('sdss_z', 19.5)]}, 
        masking_criteria={'mag': [('sdss_z', (-np.inf, 16)), ('sdss_z', (22, np.inf))]},
        cache_ipop_mtx=None,
        **kwargs)
    
    assert np.all(ptot_4 < ptot), \
        "Issue with (actual) tophat mask (16, 19.5)!"
    
    # Including more light in the map should increase the power
    assert np.all(ptot_4 > ptot_3), \
        "Issue with (actual) tophat mask (<16, >22)!"
    
    ##
    # Test selection_symmetric and masking_symmetric options
    # Recall that masking is symmetric by default (masked sources removed from catalog)
    # but selection is not (sources in the catalog are kept in the map)
    # Asymmetric selection means:
    #       +1: only sources in the catalog are kept in the map
    #       -1: only sources not in the catalog are kept in the map
    ptot_3b = sim.get_ebl_x_galaxies(ell_modes,
        waves=channels, 
        zbins=zbins,
        selection_criteria={'mag': [('sdss_z', (16, 19.5))]}, 
        masking_criteria=None,
        selection_symmetric=1,
        cache_ipop_mtx=None,
        **kwargs)

    assert np.allclose(ptot_3, ptot_3b), "Symmetric selection broken!"

    ptot_5 = sim.get_ebl_x_galaxies(ell_modes,
        waves=channels, zbins=zbins,
        selection_criteria={'mag': [('sdss_z', (16, 19.5))]},
        masking_criteria={'mag': [('sdss_z', 16)]})

    assert np.allclose(ptot_5, ptot), \
        "Tophat selection (16, 19.5) + mask <16 should match selection <19.5 + mask <16!"
    

    ##
    # Check effect on counts
    magbins = np.arange(15, 30, 0.5)
    cts_1 = sim.get_galaxy_number_counts(
        (8000, 1e4), magbins, zmin=0.05, zmax=0.5, zbin=0.05,
        selection_criteria=None, units='Ang',
        masking_criteria=None, method='window',
        volume_density=0, pops=[0])
    cts_2 = sim.get_galaxy_number_counts(
        (8000, 1e4), magbins, zmin=0.05, zmax=0.5, zbin=0.005,
        selection_criteria=None, units='Ang',
        masking_criteria=None, method='lf',
        volume_density=0, pops=[0])
    
    n1, n2 = cts_1[0], cts_2[0]
    assert np.allclose(cts_1[0], cts_2[0], rtol=5e-2), \
        "Number counts from window and LF methods disagree by > 5%!"

if __name__ == '__main__':
    test()