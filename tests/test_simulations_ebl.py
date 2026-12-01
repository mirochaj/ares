"""

test_simulations_ebl.py

Author: Jordan Mirocha
Affiliation: JPL / Caltech
Created on: Sun Apr  9 15:30:19 PDT 2023

Description:

"""

import ares
import itertools
import numpy as np

def test():
    zroughly = 0.5

    pars = ares.util.ParameterBundle('mirocha2025:basic_settings')
    pars.update(ares.util.ParameterBundle('mirocha2025:centrals_sf'))
    pars['progress_bar'] = False
    pop = ares.populations.GalaxyPopulation(**pars)

    iz = np.argmin(np.abs(zroughly - pop.halos.tab_z))
    z = pop.halos.tab_z[iz]

    P2h = pop.get_ps_2h(z=z, k=10, wave1=1600., wave2=1600)
    Pshot = pop.get_ps_sh(z=z, k=10, wave1=1600., wave2=1600)

    assert P2h < Pshot

    Pshot2 = pop.get_ps_sh(z=z, k=50, wave1=1600., wave2=1600)
    assert Pshot == Pshot2

    # Check multi-pop cases where we swap pop and pop2
    pars2 = ares.util.ParameterBundle('mirocha2025:smhm_univ')
    pars2['progress_bar'] = False
    sim2 = ares.simulations.Simulation(**pars2)
    
    pops = sim2.pops 
    
    M = pops[0].halos.tab_M
    # Different non-trivial windows: layer 0 = counts, layer 1 = hard window
    fA = np.zeros((M.size, 2)); fA[(M >= 1e10) & (M < 1e12)] = [0.7, 1]
    fB = np.zeros((M.size, 2)); fB[M >= 1e11] = [0.4, 1]
    w1, w2 = 1600., 3000.

    nonzero = set()
    for i, j in itertools.combinations_with_replacement(range(len(pops)), 2):
        for k in (0.1, 50.):
            for isnum in (0, 1):
                for func in ('get_ps_sh', 'get_ps_1h', 'get_ps_2h'):
                    kw = dict(isnum1=isnum, isnum2=isnum)
                    p_ij = getattr(pops[i], func)(z, k, w1, w2, pop2=pops[j],
                        fsel1=fA, fsel2=fB, **kw)
                    p_ji = getattr(pops[j], func)(z, k, w2, w1, pop2=pops[i],
                        fsel1=fB, fsel2=fA, **kw)
                    assert np.isclose(p_ij, p_ji, rtol=1e-10, atol=0), \
                        f"{func} not swap-symmetric for pops ({i},{j}), k={k}, isnum={isnum}: {p_ij} vs {p_ji}"
                    if p_ij != 0:
                        nonzero.add((func, i, j, isnum))

    # Make sure the interesting terms weren't all trivially zero
    assert ('get_ps_1h', 0, 2, 0) in nonzero       # cen x sat 1h, II
    assert ('get_ps_1h', 2, 3, 0) in nonzero       # sat x sat 1h, II
    assert ('get_ps_1h', 0, 2, 1) in nonzero       # cen x sat 1h, gg
    assert ('get_ps_2h', 0, 1, 1) in nonzero       # cen x cen 2h, gg
    

    


if __name__ == '__main__':
    test()
