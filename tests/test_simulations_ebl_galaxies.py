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
    

if __name__ == '__main__':
    test()