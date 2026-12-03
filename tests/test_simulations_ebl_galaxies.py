"""

test_simulations_ebl_galaxies.py

Author: Jordan Mirocha
Affiliation: Caltech
Created on: Sun Nov 29 05:26:30 2026

Description: Just test the galaxies within EBL models,
since it's different than most other models we do.

"""

import ares
import pytest
import numpy as np

def test():

    pars = ares.util.ParameterBundle('mirocha2025:smhm_univ')
    pars['progress_bar'] = False
    sim = ares.simulations.Simulation(**pars)

    ##
    # The main thing we want to start with here is get_lum_eff
    pop = sim.pops[0]
    Mh = pop.halos.tab_M
    z = 0.1
    dndlnm = pop.halos.tab_dndlnm[np.argmin(np.abs(z - pop.halos.tab_z))]

    lum = pop.get_lum(z=z, x=5e3, units_out='erg/s/hz')

    # To test the analytic solutions, create a simple
    # selection function that is purely binary (which trips
    # the analytic solver) and then a kludged version of it
    # where 0->tiny number in order to use brute_force
    fsel = np.zeros_like(lum)
    fsel[np.logical_and(Mh >= 1e10, Mh < 1e12)] = 1
    
    fsel_num = fsel.copy()
    fsel_num[np.logical_and(fsel == 0, Mh < 1e10)] = 1e-12
    fsel_num[np.logical_and(fsel == 0, Mh > 1e12)] = 2e-12

    for n in (1, 2):
        lum_eff_anl = pop.get_lum_eff(z, lum, fsel=fsel, moment=n)
        lum_eff_num = pop.get_lum_eff(z, lum, fsel=fsel_num, moment=n)

        ok = lum_eff_anl > 1e-2 * lum_eff_anl.max()

        assert np.allclose(lum_eff_anl[ok], 
            lum_eff_num[ok], rtol=1e-2, 
            equal_nan=1), \
            f"moment={n}: mismatch {lum_eff_anl/lum_eff_num - 1:.2e}"
        
        # Integrated over the HMF, as in the PS kernels.
        I_anl = np.trapezoid(dndlnm * lum_eff_anl, x=np.log(Mh))
        I_num = np.trapezoid(dndlnm * lum_eff_num, x=np.log(Mh))
        assert abs(I_num / I_anl - 1) < 1e-2, \
            f"moment={n}: integrated mismatch {I_num/I_anl - 1:.2e}"
        
    ##
    # Check that window / selection / masking work they way they should
    zsel = {'z': (0.05, 0.25)}
    
    # Route A: select m < 19.5, mask m < 16
    wA = sim.get_catalog_window(
        selection_criteria={'mag': [('sdss_z', 19.5)], 'z': (0.05, 0.25)},
        masking_criteria={'mag': [('sdss_z', 16)]})
    
    # Route B: select 16 < m < 19.5 directly
    wB = sim.get_catalog_window({'mag': [('sdss_z', (16, 19.5))], 'z': (0.05, 0.25)})
    
    # Route C: select m < 19.5, mask everything outside (16, 19.5)
    wC = sim.get_catalog_window(
        selection_criteria={'mag': [('sdss_z', 19.5)], 'z': (0.05, 0.25)},
        masking_criteria={'mag': [('sdss_z', (-np.inf, 16)), ('sdss_z', (19.5, np.inf))]})

    assert np.any(wB[...,0] > 0), "Empty catalog window!"
    assert np.allclose(wA, wB, atol=1e-10), "select+mask != tophat selection"
    assert np.allclose(wC, wB, atol=1e-10), "select+two-sided mask != tophat selection"
    
        
    ##
    # Test some spectroscopic samples?
    for sample in ['bgs', 'lrg', 'elg']:
        fsel_0 = sim.pops[0].get_galaxy_subsample(
            selection_criteria={'named': [f'desi_{sample}']})
        fsel_1 = sim.pops[1].get_galaxy_subsample(
            selection_criteria={'named': [f'desi_{sample}']})

        dndzdV_0 = sim.pops[0].get_num_from_fsel(fsel_0, volume_density=1, zbin=None)
        dndzdV_1 = sim.pops[1].get_num_from_fsel(fsel_1, volume_density=1, zbin=None)
        dndzdOm_0 = sim.pops[0].get_num_from_fsel(fsel_0, volume_density=0, zbin=None)
        dndzdOm_1 = sim.pops[1].get_num_from_fsel(fsel_1, volume_density=0, zbin=None)

        # Check that samples span the right redshift range.
        if sample == 'bgs':
            zok = sim.pops[0].halos.tab_z <= 0.5
            assert np.all(dndzdV_0[~zok] == 0), \
                "Non-zero BGS counts at z > 0.5! (pop=0)"
            assert np.all(dndzdV_1[~zok] == 0), \
                "Non-zero BGS counts at z > 0.5! (pop=1)"
        elif sample == 'lrg':
            zok = np.logical_and(sim.pops[0].halos.tab_z > 0.4, 
                                 sim.pops[0].halos.tab_z < 1)
            assert np.all(dndzdV_0[~zok] == 0), \
                "Non-zero LRG counts at z < 0.4 or z > 1! (pop=0)"
            assert np.all(dndzdV_1[~zok] == 0), \
                "Non-zero LRG counts at z < 0.4 or z > 1! (pop=1)"
        elif sample == 'elg':
            zok = sim.pops[0].halos.tab_z <= 1.6
            assert np.all(dndzdV_0[~zok] == 0), \
                "Non-zero ELG counts at z > 1.6! (pop=0)"
            assert np.all(dndzdV_1[~zok] == 0), \
                "Non-zero ELG counts at z > 1.6! (pop=1)"
        else:
            raise NotImplemented('Only know DESI samples for now!')
        
        ##
        # Check that numbers are in the right ballpark?
        if sample == 'bgs':
            dndzdOm = sim.pops[0].get_num_from_fsel(fsel_0, volume_density=0, zbin=(0, 0.5)) \
                    + sim.pops[1].get_num_from_fsel(fsel_1, volume_density=0, zbin=(0, 0.5))

            assert 100 <= dndzdOm <= 1e3, \
                "Failing very rough BGS number counts check!"
    

if __name__ == '__main__':
    test()