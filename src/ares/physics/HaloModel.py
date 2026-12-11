# Thanks, Jason Sun, for most of this!

import os
import re
import time
import pickle
from types import FunctionType, MethodType

import numpy as np
import scipy.special as sp
from scipy.integrate import quad
from scipy.special import lambertw
from functools import cached_property
from ..util.Parallel import MPI, rank, size
from scipy.integrate import cumulative_trapezoid

from ..data import ARES
from ..util.ProgressBar import ProgressBar
from .HaloMassFunction import HaloMassFunction
from .Constants import rho_cgs, c, cm_per_mpc
from ..util.Math import get_cf_from_ps_tab, get_cf_from_ps_func

try:
    import h5py
except ImportError:
    pass

four_pi = 4 * np.pi

class HaloModel(HaloMassFunction):

    def get_concentration(self, z, Mh):
        """
        Get halo concentration from named concentration-mass-relation (CMR).

        Parameters
        ----------
        z : int, float
            Redshift
        Mh : int, float, numpy.ndarray
            Halo mass [Msun].
        return_Rs : bool
            If True, return a tuple containing (concentration, Rvir / c),
            otherwise just returns concentration.

        """
        if self.pf['halo_cmr'] == 'duffy':
            return self._get_cmr_duffy(z, Mh)
        elif self.pf['halo_cmr'] == 'zehavi':
            return self._get_cmr_zehavi(z, Mh)
        else:
            raise NotImplemented('help!')

    def _get_cmr_duffy(self, z, Mh):
        """
        Concentration-mass relation from Duffy et al. (2008).

        .. note :: This is from Table 1, row 4, which is for z=0-2.
        """
        c = 6.71 * (Mh / (2e12)) ** -0.091 * (1 + z) ** -0.44
        return c

    def _get_cmr_zehavi(self, z, Mh):
        c = ((m / 1.5e13) ** -0.13) * 9.0 / (1 + z)
        return c

    def get_Rvir_from_Mh(self, Mh):
        return (3. * Mh / (4. * np.pi * self.pf['halo_delta'] \
            * self.cosm.mean_density0)) ** (1. / 3.)

    def _dc_nfw(self, c):
        return c** 3. / (4. * np.pi) / (np.log(1 + c) - c / (1 + c))

    def get_nfw_radius_from_cdf(self, u, con):
        """
        Invert the enclosed-mass CDF of an NFW profile truncated at rvir.

        Parameters
        ----------
        u : np.ndarray
            Uniform deviates in [0, 1).
        con : np.ndarray
            Halo concentration(s), same shape as `u` (or broadcastable).

        Returns
        -------
        r / rvir, distributed like the mass inside rvir.
        """
        # M(<r) / M(<rvir) = m(x) / m(c),  m(x) = ln(1+x) - x/(1+x),  x = r/r_s
        mc = np.log1p(con) - con / (1. + con)

        # Solve m(x) = u m(c): with y = 1 + x, ln(y) + 1/y = 1 + u m(c), so
        # y = -1 / W0(-exp(-1 - u m(c)))
        y = -1. / lambertw(-np.exp(-1. - u * mc), k=0).real

        return (y - 1.) / con
    
    def get_rho_nfw(self, z, Mh, r, truncate=True):

        con = self.get_concentration(z, Mh)
        rvir = self.get_Rvir_from_Mh(Mh)
        r_s = rvir / con

        x = r / r_s
        rn = x / con

        small_sc = rn <= 1 if truncate else True

        if np.iterable(x):
            result = np.zeros_like(x)
            result[small_sc==1] = (self._dc_nfw(con) \
                / (con * r_s)**3 / (x * (1 + x)**2))[rn <= 1]

            return result
        else:
            if small_sc:
                return self._dc_nfw(con) / (con * r_s) ** 3 / (x * (1 + x) ** 2)
            else:
                return 0.0

    def get_u_nfw(self, z, Mh, k):
        """
        Normalized Fourier Transform of an NFW profile.

        ..note:: This is Equation 81 from Cooray & Sheth (2002).

        Parameters
        ----------
        z : int, float
            Redshift
        Mh : int, float, numpy.ndarray
            Halo mass [Msun].
        k : int, float
            Wavenumber

        """
        con = self.get_concentration(z, Mh)
        rvir = self.get_Rvir_from_Mh(Mh)
        r_s = rvir / con

        K = k * r_s

        asi, ac = sp.sici((1 + con) * K)
        bs, bc = sp.sici(K)

        # The extra factor of np.log(1 + c) - c / (1 + c)) comes in because
        # there's really a normalization factor of 4 pi rho_s r_s^3 / m,
        # and m = 4 pi rho_s r_s^3 * the log term
        norm = 1. / (np.log(1 + con) - con / (1 + con))

        return norm * (np.sin(K) * (asi - bs) - np.sin(con * K) / ((1 + con) * K) \
            + np.cos(K) * (ac - bc))

    @property
    def tab_u_nfw(self):
        if not hasattr(self, '_tab_u_nfw'):
            fn = os.path.join(
                ARES, "halos", self.tab_prefix_prof() + ".hdf5"
            )

            if os.path.exists(fn):
                with h5py.File(fn, 'r') as f:
                    # This try/except is for backward compatibility. 
                    # Used to only allow nfw, now there are more
                    # options, always saved to their own file with `tab_u`
                    # name.
                    try:
                        self._tab_u_nfw = np.array(f[('tab_u_nfw')])
                    except KeyError:
                        self._tab_u_nfw = np.array(f[('tab_u')])

                if self.pf['verbose'] and rank == 0:
                    print(f"# Loaded {fn}.")
            else:
                self._tab_u_nfw = None
                if self.pf['verbose'] and rank == 0:
                    print(f"# Did not find {fn}. Will generate u_nfw on the fly.")

        return self._tab_u_nfw
    
    def get_tab_u_einasto(self, halo_dt=None, halo_tmin=None, 
        halo_dz=None, halo_dlogM=None, halo_dlnk=None):
        """
        Docstring for get_tab_u_einasto
        
        :param self: Description
        :param halo_dt: Description
        :param halo_tmin: Description
        :param halo_dz: Description
        :param halo_dlogM: Description
        :param halo_dlnk: Description
        """

        if not hasattr(self, '_tab_u_einasto'):
            
            fn = os.path.join(
                ARES, "halos", 
                self.tab_prefix_prof('einasto', halo_dt=halo_dt, halo_tmin=halo_tmin,
                    halo_dz=halo_dz, halo_dlogM=halo_dlogM, halo_dlnk=halo_dlnk)
                + ".hdf5"
            )

            if os.path.exists(fn):
                with h5py.File(fn, 'r') as f:
                    self._tab_u_einasto = np.array(f[('tab_u')])
                    self._tab_u_einasto_z = np.array(f[('tab_z')])
                    self._tab_u_einasto_k = np.array(f[('tab_k')])
                    self._tab_u_einasto_m = np.array(f[('tab_M')]) # Mstell
                    self._tab_u_einasto_n = np.array(f[('tab_nsers')])

                if self.pf['verbose'] and rank == 0:
                    print(f"# Loaded {fn}.")
            else:
                self._tab_u_einasto = None
                if self.pf['verbose'] and rank == 0:
                    print(f"# Did not find {fn}. Will generate u_nfw on the fly.")

        return self._tab_u_einasto
    
    @property
    def tab_Sigma_nfw(self):
        if not hasattr(self, '_tab_Sigma_nfw'):

            fn = f"{ARES}/halos/{self.tab_prefix_surf()}.hdf5"

            # Don't ever load the file, just keeping this here to 
            # show how we might do this in the future for a 
            # different profile
            if False:#os.path.exists(fn):
                with h5py.File(fn, 'r') as f:
                    self._tab_Sigma_nfw = np.array(f[('tab_Sigma_nfw')])
                    self._tab_Sigma_nfw_cdf = np.array(f[('tab_Sigma_nfw_cdf')])

                if self.pf['verbose'] and rank == 0:
                    print(f"# Loaded {fn}.")
            else:
                # No table on disk: the projected (untruncated) NFW profile
                # is analytic, so just compute it (takes ~1 s).
                self._tab_Sigma_nfw, self._tab_Sigma_nfw_cdf = \
                    self._get_tab_Sigma_nfw_analytic()
                
        return self._tab_Sigma_nfw
    
    @property
    def tab_Sigma_nfw_cdf(self):
        if not hasattr(self, '_tab_Sigma_nfw_cdf'):
            poke = self.tab_Sigma_nfw
        return self._tab_Sigma_nfw_cdf

    def get_u_isl(self, z, Mh, k, rmax=1e2):
        """
        Normalized Fourier transform of an r^-2 profile.

        Parameters
        ----------
        z : int, float
            Redshift
        Mh : int, float, numpy.ndarray
            Halo mass [Msun].
        k : int, float
            Wavenumber
        rmax : int, float
            Effective horizon. Distance a photon can travel between
            Ly-beta and Ly-alpha.

        """

        asi, aco = sp.sici(rmax * k)

        return asi / rmax / k

    def get_u_isl_exp(self, z, Mh, k, rmax=1e2, rstar=10):
        return np.arctan(rstar * k) / rstar / k

    def get_u_exp(self, z, Mh, k, b=1):

        rvir = self.get_Rvir_from_Mh(Mh)
        
        A = (1 + b * rvir) * np.cos(k * rvir) + k * rvir * np.sin(k * rvir)
        B = (1 + b * rvir) * np.sin(k * rvir) - k * rvir * np.cos(k * rvir)

        top = b**3 * (2 * b * k - np.exp(-b * rvir) \
                   * (2 * b * k * A + (b**2 - k**2) * B)) 
        bot = k * (b**2 + k**2)**2 * (2 - np.exp(-b * rvir) \
                * (b**2 * rvir**2 + 2 * b * rvir + 2))

        return top / bot
    
    def get_u_einasto(self, z, Mh, k, n=2, r_s=None):
        # Hack at half-light radius for now
        if r_s is None:
            r_s = self.get_Rvir_from_Mh(Mh) / 10.
            
        b = sp.gammaincinv(2. * n, 0.5)
        rho = lambda zz, MM, r: np.exp(-b * ((r / r_s)**(1. / n) - 1))

        # Integrate rho over r
        return self.get_u_general(z, Mh, k, rho, use_leggauss=1, use_clenshaw_curtis=0)
        
    def get_u_general(self, z, Mh, k, rho, use_clenshaw_curtis=0, use_leggauss=0):
        """
        Compute arbitrary Fourier-transformed profile by brute force.

        Parameters
        ----------
        z : int, float
        Mh : int, float
        k : int, float, np.ndarray
        rho : function
            Must take three arguments: (z, Mh, r), in that order. The normalization
            doesn't matter -- we'll normalize by the total mass here automatically.
        use_clenshaw_curtis : bool
            For highly-oscillatory integrals, set this to True to use a more
            sophisticated integrator (through scipt.integrate's quad routine, using
            `weights='sin'` keyword argument). Note that this can fail in cases 
            where the integrand isn't all that wiggly.
        use_leggauss : bool
            This seems to generally be more robust than Clenshaw-Curtis. It 
            essentially breaks the integrand into pieces one wiggle wide. 
        
        Returns
        -------
        u(k), i.e., the Fourier-transformed profile. 
        
        """
        rvir = self.get_Rvir_from_Mh(Mh)

        if type(k) != np.ndarray:
            k = np.array([k])

        result = np.zeros_like(k)
        for i, _k_ in enumerate(k):
            integ = lambda r: (4 * np.pi * r**2 / (_k_ * r)) * (rho(z, Mh, r) / Mh)
            if use_leggauss:
                result[i] = self._get_osc_integral(_k_, rvir, integ, order=100)
            elif use_clenshaw_curtis:
                result[i] = quad(integ, 0, rvir, weight='sin', wvar=_k_, 
                    epsabs=0, epsrel=1e-12, limit=1000, maxp1=1000)[0]
            else:
                result[i] = quad(lambda r: integ(r) * np.sin(_k_ * r), 0, rvir, 
                    epsabs=0, epsrel=1e-12, limit=1000, maxp1=1000)[0]
                
        norm = quad(lambda r: 4 * np.pi * r**2 * rho(z, Mh, r) / Mh, 0, rvir)[0]

        return result.squeeze() / norm
    
    def _get_osc_integral(self, k, R, gofr, order=10):
        """Integrate some function g(r) * sin(k * r) dr from 0 to R. """

        edges = np.arange(0, R, np.pi/max(k, np.pi/R))
        edges = np.append(edges, R)
        x, w = np.polynomial.legendre.leggauss(order)
        total = 0.0
        for a, b in zip(edges[:-1], edges[1:]):
            r = 0.5*(b-a)*x + 0.5*(b+a)
            total += 0.5*(b-a) * np.sum(w * gofr(r) * np.sin(k*r))
        return total

    def get_u_cgm_rahmati(self, z, Mh, k):
        rstar = 0.0025
        return np.arctan((rstar * k) ** 0.75) / (rstar * k) ** 0.75

    def get_u_cgm_steidel(self, z, Mh, k):
        rstar = 0.2
        return np.arctan((rstar * k) ** 0.85) / (rstar * k) ** 0.85

    def FluxProfile(self, r, m, z, lc=False):
        raise NotImplemented('need to fix this')
        return m * self.ModulationFactor(z, r=r, lc=lc) / (4. * np.pi * r**2)

    #@RadialProfile.setter
    #def RadialProfile(self, value):
    #    pass

    def FluxProfileFT(self, k, m, z, lc=False):
        raise NotImplemented('need to fix this')
        _numerator = lambda r: 4. * np.pi * r**2 * np.sin(k * r) / (k * r) \
            * self.FluxProfile(r, m, z, lc=lc)
        _denominator = lambda r: 4. * np.pi * r**2 *\
            self.FluxProfile(r, m, z, lc=lc)
        _r_LW = 97.39 * self.ScalingFactor(z)
        temp = quad(_numerator, 0., _r_LW)[0] / quad(_denominator, 0., _r_LW)[0]
        return temp

    def ScalingFactor(self, z):
        return (self.cosm.h70 / 0.7)**-1 \
            * (self.cosm.omega_m_0 / 0.27)**-0.5 * ((1. + z) / 21.)**-0.5

    def ModulationFactor(self, z0, z=None, r=None, lc=False):
        """
        Return the modulation factor as a function of redshift or comoving distance
        - Reference: Ahn et al. 2009
        :param z0: source redshift
        :param z: the redshift (whose LW intensity is) of interest
        :param r: the distance from the source in cMpc
        :lc: True or False, including the light cone effect
        :return:
        """
        if z != None and r == None:
            r_comov = self.cosm.get_dist_los_comoving(z0, z)
        elif z == None and r != None:
            r_comov = r
        else:
            raise ValueError('Must specify either "z" or "r".')
        alpha = self.ScalingFactor(z0)
        _a = 0.167
        r_star = c * _a * self.cosm.HubbleTime(z0) * (1.+z0) / cm_per_mpc
        ans = np.maximum(1.7 * np.exp(-(r_comov / 116.29 / alpha)**0.68) - 0.7, 0.0)
        if lc == True:
            ans *= np.exp(-r/r_star)
        return ans

    def _get_ps_integrals(self, k, iz, prof1, prof2, lum1, lum2, mmin1, mmin2,
        focc1, focc2, term, mmax1=np.inf, mmax2=np.inf, weight_by_mass=True):
        """
        Compute integrals over profile, weighted by bias, dndm, etc.,
        needed for halo model.

        .. note :: This is really just a wrapper around _integrate_over_prof,
            that handles the fact that `k` can be a number or an array.

        """

        if type(k) == np.ndarray:
            integ1 = []; integ2 = []
            for _k in k:
                _integ1, _integ2 = self._integrate_over_prof(_k, iz,
                    prof1, prof2, lum1, lum2, mmin1, mmin2, focc1, focc2, 
                    term, mmax1, mmax2, weight_by_mass=weight_by_mass)
                integ1.append(_integ1)
                integ2.append(_integ2)

            integ1 = np.array(integ1)
            integ2 = np.array(integ2)
        else:
            integ1, integ2 = self._integrate_over_prof(k, iz,
                prof1, prof2, lum1, lum2, mmin1, mmin2, focc1, focc2, 
                term, mmax1, mmax2, weight_by_mass=weight_by_mass)

        return integ1, integ2

    def _integrate_over_prof(self, k, iz, prof1, prof2, lum1, lum2, mmin1,
        mmin2, focc1, focc2, term, mmax1, mmax2, weight_by_mass=True):
        """
        Compute integrals over profile, weighted by bias, dndm, etc.,
        needed for halo model.
        """

        if type(prof1) in [FunctionType, MethodType]:
            p1 = np.abs([prof1(self.tab_z[iz], M, k) for M in self.tab_M])
        else:
            p1 = np.abs([np.interp(k, self.tab_k, prof1[iz,iM,:]) \
                for iM in np.arange(self.tab_M.size)])

        if type(prof2) in [FunctionType, MethodType]:
            p2 = np.abs([prof2(self.tab_z[iz], M, k) for M in self.tab_M])
        else:
            p2 = np.abs([np.interp(k, self.tab_k, prof2[iz,iM,:]) \
                for iM in np.arange(self.tab_M.size)])

        bias = self.tab_bias[iz]
        rho_bar = self.cosm.mean_density0 # [Msun/cMpc^3]
        dndlnm = self.tab_dndlnm[iz]

        # If no lum provided, assumes we're doing matter field
        if weight_by_mass:
            weight = self.tab_M / rho_bar
        else:
            weight = 1.

        if (mmin1 is None) and (mmax1 is None) and (lum1 is None):
            fcoll1 = 1.

            # Small halo correction. Make use of Cooray & Sheth Eq. 71
            _integrand = dndlnm * weight * bias
            corr1 = 1. - np.trapezoid(_integrand, x=np.log(self.tab_M))
        elif lum1 is not None:
            corr1 = 0.0
            fcoll1 = 1.
        else:
            if mmin1 is None:
                mmin1 = 0
            fcoll1 = self.tab_fcoll[iz,np.argmin(np.abs(mmin1-self.tab_M))]
            if np.isfinite(mmax1):
                fcoll1 -= self.tab_fcoll[iz,np.argmin(np.abs(mmax1-self.tab_M))]

            corr1 = 0.0

        if (mmin2 is None) and (mmax2 is None) and (lum2 is None):
            fcoll2 = 1.#self.mgtm[iz,0] / rho_bar
            _integrand = dndlnm * weight * bias
            corr2 = 1. - np.trapezoid(_integrand, x=np.log(self.tab_M))
        elif lum2 is not None:
            corr2 = 0.0
            fcoll2 = 1.
        else:
            if mmin2 is None:
                mmin2 = 0
            fcoll2 = self.tab_fcoll[iz,np.argmin(np.abs(mmin2-self.tab_M))]
            if np.isfinite(mmax2):
                fcoll2 -= self.tab_fcoll[iz,np.argmin(np.abs(mmax2-self.tab_M))]

            corr2 = 0.0

        ok = self.tab_fcoll[iz] > 0

        if mmin1 is None:
            mmin1 = 0
        if mmin2 is None:
            mmin2 = 0

        ok1 = np.logical_and(self.tab_M >= mmin1, self.tab_M < mmax1)
        ok2 = np.logical_and(self.tab_M >= mmin2, self.tab_M < mmax2)

        # If luminosities passed, then we must cancel out a factor of halo
        # mass that generally normalizes the integrand.
        if lum1 is None:
            weight1 = self.tab_M
            norm1 = rho_bar / fcoll1
        else:
            weight1 = lum1
            norm1 = 1.

        if lum2 is None:
            weight2 = self.tab_M
            norm2 = rho_bar * fcoll2
        else:
            weight2 = lum2
            norm2 = 1.

        ##
        # Are we doing the 1-h or 2-h term?
        if term == 1:
            integrand = dndlnm * focc1 * weight1 * weight2 \
                * p1 * p2 / norm1 / norm2

            result = np.trapezoid(integrand[ok==1], x=np.log(self.tab_M[ok==1]))

            return result, None

        elif term == 2:
            integrand1 = dndlnm * focc1 * weight1 * p1 * bias / norm1
            
            integral1 = np.trapezoid(integrand1[ok*ok1==1], x=np.log(self.tab_M[ok*ok1==1]),
                axis=0)

            integrand2 = dndlnm * focc2 * weight2 * p2 * bias / norm2
            integral2 = np.trapezoid(integrand2[ok*ok2==1], 
                x=np.log(self.tab_M[ok*ok2==1]), axis=0)
            corr2 = 0

            return integral1 + corr1, integral2 + corr2

        else:
            raise NotImplemented('dunno man')

    def _prep_for_ps(self, z, k, prof1, prof2, ztol):
        """
        Basic prep: fill prof1=None or prof2=None with defaults, determine
        the index of the requested redshift in our lookup tables.
        """

        iz = np.argmin(np.abs(z - self.tab_z))

        if abs(self.tab_z[iz] - z) > ztol:
            raise ValueError('Requested z={} not in grid (ztol={}).'.format(z,
                ztol))

        if prof1 is None:
            prof1 = self.get_u_nfw
        if prof2 is None:
            prof2 = prof1

        if k is None:
            k = self.tab_k_lin

        return iz, k, prof1, prof2

    def _get_ps_lin(self, k, iz):
        """
        Return linear matter power spectrum for requested wavenumber `k`.

        .. note :: Assumes we already know the index of the redshift of interest
            in our lookup tables, `iz`.

        """
        if k is None:
            k = self.tab_k_lin
            ps_lin = self.tab_ps_lin[iz]
        else:
            # Logs of the tables, computed once (re-done if the tables
            # are replaced).
            key = (id(self.tab_k_lin), id(self.tab_ps_lin))
            if getattr(self, '_log_ps_lin_key', None) != key:
                self._log_tab_k_lin = np.log(self.tab_k_lin)
                self._log_tab_ps_lin = np.log(self.tab_ps_lin)
                self._log_ps_lin_key = key

            ps_lin = np.exp(np.interp(np.log(k), self._log_tab_k_lin,
                self._log_tab_ps_lin[iz]))

        return ps_lin

    def get_ps_1h(self, z, k=None, prof1=None, prof2=None, lum1=None, lum2=None,
        mmin1=None, mmin2=None, focc1=1, focc2=1, mmax1=np.inf, mmax2=np.inf, ztol=1e-3):
        """
        Compute 1-halo term of power spectrum.
        """

        iz, k, prof1, prof2 = self._prep_for_ps(z, k, prof1, prof2, ztol)

        integ1, none = self._get_ps_integrals(k, iz, prof1, prof2,
            lum1, lum2, mmin1, mmin2, focc1, focc2, 1, mmax1, mmax2)

        return integ1

    def get_ps_2h(self, z, k=None, prof1=None, prof2=None, lum1=None, lum2=None,
        mmin1=None, mmin2=None, mmax1=np.inf, mmax2=np.inf, 
        focc1=1, focc2=1, weight_by_mass=True, ztol=1e-3):
        """
        Get 2-halo term of power spectrum.
        """

        iz, k, prof1, prof2 = self._prep_for_ps(z, k, prof1, prof2, ztol)

        ps_lin = self._get_ps_lin(k, iz)

        # Cannot return unmodified P_lin unless no L's or Mmin's passed!
        if self.pf['halo_ps_linear']:
            if (lum1 is None) and (lum2 is None) and (mmin1 is None) and (mmin2 is None):
                return ps_lin

        integ1, integ2 = self._get_ps_integrals(k, iz, prof1, prof2,
            lum1, lum2, mmin1, mmin2, focc1, focc2, 2, mmax1, mmax2,
            weight_by_mass=weight_by_mass)

        ps = integ1 * integ2 * ps_lin

        return ps

    def get_ps_shot(self, z, k=None, lum1=None, lum2=None, mmin1=None, mmin2=None,
        mmax1=np.inf, mmax2=np.inf, focc1=1, focc2=1, ztol=1e-3, 
        weight_by_mass=1):
        """
        Compute the shot noise term quickly.
        """

        iz, _k_, _prof1_, _prof2_ = self._prep_for_ps(z, k, None, None, ztol)

        # Identify contributing halos
        if mmin1 is None:
            mmin1 = 0

        ok = np.logical_and(self.tab_M >= mmin1, self.tab_M < mmax1)

        if (lum1 is None) and weight_by_mass:
            rho = self.cosm.mean_density0 #* self.tab_fcoll[iz,0]

        if lum1 is None:
            lum1 = self.tab_M / rho if weight_by_mass else 1
        if lum2 is None:
            lum2 = self.tab_M / rho if weight_by_mass else 1

        dndlnm = self.tab_dndlnm[iz]
        integrand = dndlnm * focc1 * lum1 * lum2
        shot = np.trapezoid(integrand[ok==1], x=np.log(self.tab_M[ok==1]), axis=0)

        return shot

    def get_ps_mm(self, z, k=None, prof1=None, prof2=None, lum1=None, lum2=None,
        mmin1=None, mmin2=None, ztol=1e-3):
        """
        Return total power spectrum as sum of 1h and 2h terms.
        """

        if self.pf['halo_ps_linear']:
            ps_1h = 0
        else:
            ps_1h = self.get_ps_1h(z, k, prof1, prof2, lum1, lum2, mmin1, mmin2, ztol)

        ps_2h = self.get_ps_2h(z, k, prof1, prof2, lum1, lum2, mmin1, mmin2, ztol)

        return ps_1h + ps_2h

    def get_ps_obs(self, scale, wave_obs1, wave_obs2=None, include_shot=True,
        include_1h=True, include_2h=True, scale_units='arcsec', use_pb=True,
        time_res=1, raw=False, nebular_only=False, prof=None):
        """
        Compute the angular power spectrum of some population.

        .. note :: This function uses the Limber (1953) approximation.

        Parameters
        ----------
        scale : int, float, np.ndarray
            Angular scale [scale_units]
        wave_obs : int, float, tuple
            Observed wavelength of interest [microns]. If tuple, will
            assume elements define the edges of a spectral channel.
        scale_units : str
            So far, allowed to be 'arcsec' or 'arcmin'.
        time_res : int
            Can degrade native time or redshift resolution by this
            factor to speed-up integral. Do so at your own peril. By
            default, will sample time/redshift integrand at native
            resolution (set by `hmf_dz` or `hmf_dt`).

        """

        _zarr = self.halos.tab_z
        _zok  = np.logical_and(_zarr > self.zdead, _zarr <= self.zform)
        zarr  = self.halos.tab_z[_zok==1]

        # Degrade native time resolution by factor of `time_res`
        if time_res != 1:
            zarr = zarr[::time_res]

        dtdz = self.cosm.dtdz(zarr)

        if wave_obs2 is None:
            wave_obs2 = wave_obs1

        name = '{:.2f} micron'.format(np.mean(wave_obs1)) if np.all(wave_obs1 == wave_obs2) \
            else '({:.2f} x {:.2f}) microns'.format(np.mean(wave_obs1),
            np.mean(wave_obs2))

        ##
        # Loop over scales of interest if given an array.
        if type(scale) is np.ndarray:

            assert type(scale[0]) in numeric_types

            ps = np.zeros_like(scale)

            pb = ProgressBar(scale.shape[0],
                use=use_pb and self.pf['progress_bar'],
                name=f'p(k,{name})')
            pb.start()

            for h, _scale_ in enumerate(scale):

                integrand = np.zeros_like(zarr)
                for i, z in enumerate(zarr):
                    if z < self.zdead:
                        continue
                    if z > self.zform:
                        continue

                    integrand[i] = self._get_ps_obs(z, _scale_,
                        wave_obs1, wave_obs2,
                        include_shot=include_shot,
                        include_1h=include_1h, include_2h=include_2h,
                        scale_units=scale_units, raw=raw,
                        nebular_only=nebular_only, prof=prof)

                ps[h] = np.trapezoid(integrand * zarr, x=np.log(zarr))

                pb.update(h)

            pb.finish()

        # Otherwise, just compute PS at a single k.
        else:

            integrand = np.zeros_like(zarr)
            for i, z in enumerate(zarr):
                integrand[i] = self._get_ps_obs(z, scale, wave_obs1, wave_obs2,
                    include_shot=include_shot, include_2h=include_2h,
                    scale_units=scale_units, raw=raw,
                    nebular_only=nebular_only, prof=prof)

            ps = np.trapezoid(integrand * zarr, x=np.log(zarr))

        ##
        # Extra factor of nu^2 to eliminate Hz^{-1} units for
        # monochromatic PS
        assert type(wave_obs1) == type(wave_obs2)

        if type(wave_obs1) in numeric_types:
            ps = ps * (c / (wave_obs1 * 1e-4)) * (c / (wave_obs2 * 1e-4))
        else:
            nu1 = c / (np.array(wave_obs1) * 1e-4)
            nu2 = c / (np.array(wave_obs2) * 1e-4)
            dnu1 = -np.diff(nu1)
            dnu2 = -np.diff(nu2)

            ps = ps * np.mean(nu1) * np.mean(nu2) / dnu1 / dnu2

        return ps

    def _get_ps_obs(self, z, scale, wave_obs1, wave_obs2, include_shot=True,
        include_1h=True, include_2h=True, scale_units='arcsec', raw=False,
        nebular_only=False, prof=None):
        """
        Compute integrand of angular power spectrum integral.
        """

        if wave_obs2 is None:
            wave_obs2 = wave_obs1

        ##
        # Convert to Angstroms in rest frame. Determine emissivity.
        # Note: the units of the emisssivity will be different if `wave_obs`
        # is a tuple vs. a number. In the former case, it will simply
        # be in erg/s/cMpc^3, while in the latter, it will carry an extra
        # factor of Hz^-1.
        if type(wave_obs1) in [int, float, np.float64]:
            is_band_int = False

            # Get rest wavelength in Angstroms
            wave1 = wave_obs1 * 1e4 / (1. + z)
            # Convert to photon energy since that what we work with internally
            E1 = h_p * c / (wave1 * 1e-8) / erg_per_ev
            nu1 = c / (wave1 * 1e-8)

            # [enu] = erg/s/cm^3/Hz
            #enu1 = self.get_emissivity(z, E=E1) * ev_per_hz
            # Not clear about * nu at the end
        else:
            is_band_int = True

            # Get rest wavelengths
            wave1 = tuple(np.array(wave_obs1) * 1e4 / (1. + z))

            # Convert to photon energies since that what we work with internally
            E11 = h_p * c / (wave1[0] * 1e-8) / erg_per_ev
            E21 = h_p * c / (wave1[1] * 1e-8) / erg_per_ev

            # [enu] = erg/s/cm^3
            #enu1 = self.get_emissivity(z, band=(E21, E11), units='eV')

        if type(wave_obs2) in [int, float, np.float64]:
            is_band_int = False

            # Get rest wavelength in Angstroms
            wave2 = wave_obs2 * 1e4 / (1. + z)
            # Convert to photon energy since that what we work with internally
            E2 = h_p * c / (wave2 * 1e-8) / erg_per_ev
            nu2 = c / (wave2 * 1e-8)

            # [enu] = erg/s/cm^3/Hz
            #enu2 = self.get_emissivity(z, E=E2) * ev_per_hz
            # Not clear about * nu at the end
        else:
            is_band_int = True

            # Get rest wavelengths
            wave2 = tuple(np.array(wave_obs2) * 1e4 / (1. + z))

            # Convert to photon energies since that what we work with internally
            E12 = h_p * c / (wave2[0] * 1e-8) / erg_per_ev
            E22 = h_p * c / (wave2[1] * 1e-8) / erg_per_ev

            # [enu] = erg/s/cm^3
            #enu2 = self.get_emissivity(z, band=(E21, E11), units='eV')

        # Need angular diameter distance and H(z) for all that follows
        d = self.cosm.get_dist_los_comoving(0., z)            # [cm]
        Hofz = self.cosm.HubbleParameter(z)                   # [s^-1]

        ##
        # Must retrieve redshift-dependent k given fixed angular scale.
        if scale_units.lower() in ['arcsec', 'arcmin', 'deg']:
            rad = scale * (np.pi / 180.)

            # Convert to degrees retroactively
            if scale_units == 'arcsec':
                rad /= 3600.
            elif scale_units == 'arcmin':
                rad /= 60.
            elif scale_units.startswith('deg'):
                pass
            else:
                raise NotImplemented('Unrecognized scale_units={}'.format(
                    scale_units
                ))

            q = 2. * np.pi / rad
            k = q / (d / cm_per_mpc)
        elif scale_units.lower() in ['l', 'ell']:
            k = scale / (d / cm_per_mpc)
        else:
            raise NotImplemented('Unrecognized scale_units={}'.format(
                scale_units))

        ##
        # First: compute 3-D power spectrum
        if include_2h:
            ps3d = self.get_ps_2h(z, k, wave1=wave1, wave2=wave2, raw=False,
                nebular_only=False)
        else:
            ps3d = np.zeros_like(k)

        if include_shot:
            ps_shot = self.get_ps_shot(z, k, wave1=wave1, wave2=wave2,
                raw=self.pf['pop_1h_nebular_only'],
                nebular_only=False)
            ps3d += ps_shot

        if include_1h:
            ps_1h = self.get_ps_1h(z, k, wave1=wave1, wave2=wave2,
                raw=not self.pf['pop_1h_nebular_only'],
                nebular_only=self.pf['pop_1h_nebular_only'],
                prof=prof)
            ps3d += ps_1h

        # Compute "cross-terms" in 1-halo contribution from central--satellite
        # pairs.
        if include_1h and self.is_satellite_pop:
            assert self.pf['pop_centrals_id'] is not None, \
                "Must provide ID number of central population!"

        # The 3-d PS should have units of luminosity^2 * cMpc^-3.
        # Yes, that's cMpc^-3, a factor of volume^2 different than what
        # we're used to (e.g., matter power spectrum).

        # Must convert length units from cMpc (inherited from HMF)
        # to cgs.
        # Right now, ps3d \propto n^2 Plin(k)
        # [ps3d] = (erg/s)^2 (cMpc)^-6 right now
        # Hence the (ps3d / cm_per_mpc) factors below to get in cgs units.

        ##
        # Angular scales in arcsec, arcmin, or deg
        if scale_units.lower() in ['arcsec', 'arcmin', 'deg']:

            # e.g., Kashlinsky et al. 2018 Eq. 1, 3
            # Note: no emissivities here.
            dfdz = c * self.cosm.dtdz(z) / 4. / np.pi / (1. + z)
            delsq = (k / cm_per_mpc)**2 * (ps3d / cm_per_mpc**3) * Hofz \
                / 2. / np.pi / c

            if is_band_int:
                integrand = 2. * np.pi * dfdz**2 * delsq / q**2
            else:
                integrand = 2. * np.pi * dfdz**2 * delsq / q**2

        # Spherical harmonics
        elif scale_units.lower() in ['l', 'ell']:
            # Fernandez+ (2010) Eq. A9 or 37
            if is_band_int:
                # [ps3d] = cm^3
                integrand = c * (ps3d / cm_per_mpc**3) / Hofz / d**2 \
                    / (1. + z)**4 / (4. * np.pi)**2
            # Fernandez+ (2010) Eq. A10
            else:
                integrand = c * (ps3d / cm_per_mpc**3) / Hofz / d**2 \
                    / (1. + z)**2 / (4. * np.pi)**2
        else:
            raise NotImplemented('scale_units={} not implemented.'.format(scale_units))

        return integrand

    def get_cf_mm(self, z, R=None, load=True, ztol=1e-2):
        """
        Compute the correlation function of the matter power spectrum.

        Parameters
        ----------
        z : int, float
            Redshift of interest.
        R : int, float, np.ndarray
            Scale(s) of interest. If not supplied, will default to self.tab_R.

        Returns
        -------
        Tuple containing (R, CF). If `R` is not supplied by user, will default
        to 1 / self.tab_k.

        """

        ##
        # Load from table if one exists.
        ##
        if self.pf['halo_ps_load'] and load and (not self.pf['halo_ps_linear']):
            iz = np.argmin(np.abs(z - self.tab_z))

            assert abs(z - self.tab_z[iz]) < ztol, \
                'Supplied redshift (%g) not in table!' % z

            if R is not None:
                if len(R) == len(self.tab_R):
                    if np.allclose(R, self.tab_R):
                        return self.tab_cf_mm[iz]
                    else:
                        return np.interp(R, self.tab_R, self.tab_cf_mm[iz])

        ##
        # Otherwise, compute PS then inverse transform to obtain CF.
        ##
        if self.pf['use_mcfit']:
            k = self.tab_k_lin if self.pf['halo_ps_linear'] else self.tab_k
            Pofk = self.get_ps_mm(z, k)
            _R_, _cf_ = get_cf_from_ps_tab(k, Pofk)

            if R is not None:
                cf = np.interp(R, _R_, _cf_)
            else:
                R = _R_
                cf = _cf_

        else:
            if R is None:
                R = self.tab_R

            cf = get_cf_from_ps_func(R, lambda kk: self.get_ps_mm(z, kk))

        return R, cf

    @property
    def tab_k(self):
        """
        k-vector constructed from hps parameters.
        """
        if not hasattr(self, '_tab_k'):
            dlogk = self.pf['halo_dlnk']
            kmi, kma = self.pf['halo_lnk_min'], self.pf['halo_lnk_max']
            logk = np.arange(kmi, kma+dlogk, dlogk)
            self._tab_k = np.exp(logk)

        return self._tab_k

    @tab_k.setter
    def tab_k(self, value):
        self._tab_k = value

    @property
    def tab_R(self):
        """
        R-vector constructed from mps parameters.
        """
        if not hasattr(self, '_tab_R'):
            dlogR = self.pf['halo_dlnR']
            Rmi, Rma = self.pf['halo_lnR_min'], self.pf['halo_lnR_max']
            logR = np.arange(Rmi, Rma+dlogR, dlogR)
            self._tab_R = np.exp(logR)

        return self._tab_R

    #@property
    #def tab_z_ps(self):
    #    """
    #    Redshift array -- different than HMF redshifts!
    #    """
    #    if not hasattr(self, '_tab_z_ps'):
    #        zmin = self.pf['halo_zmin']
    #        zmax = self.pf['halo_zmax']
    #        dz = self.pf['halo_dz']

    #        Nz = int(round(((zmax - zmin) / dz) + 1, 1))
    #        self._tab_z_ps = np.linspace(zmin, zmax, Nz)

    #    return self._tab_z_ps

    #@tab_z_ps.setter
    #def tab_z_ps(self, value):
    #    self._tab_z_ps = value

    @tab_R.setter
    def tab_R(self, value):
        self._tab_R = value

        print('Setting R attribute. Should verify it matches PS.')

    def __getattr__(self, name):

        if hasattr(HaloMassFunction, name):
            return HaloMassFunction.__dict__[name].__get__(self, HaloMassFunction)

        if (name[0] == '_'):
            raise AttributeError('This will get caught. Don\'t worry! {}'.format(name))

        if name not in self.__dict__.keys():
            if self.pf['halo_mf_load']:
                self._load_hmf()
            else:
                # Can generate on the fly!
                if name == 'tab_MAR':
                    self.generate_mar()
                else:
                    self.generate_hmf(save_MAR=False)

            if name not in self.__dict__.keys():
                self._load_ps()

        return self.__dict__[name]

    def _load_ps(self, suffix='hdf5'):
        """ Load table from HDF5 or binary. """

        if self.pf['halo_ps_linear']:
            self._tab_ps_mm = np.zeros((self.tab_z.size, self.tab_k.size))
            self._tab_cf_mm = np.zeros((self.tab_z.size, self.tab_R.size))
            for i, _z_ in enumerate(self.tab_z):
                iz = np.argmin(np.abs(_z_ - self.tab_z))
                self._tab_ps_mm[i,:] = self._get_ps_lin(self.tab_k, iz)
                R, cf = get_cf_from_ps_tab(self.tab_k, self._tab_ps_mm[i,:])
                self._tab_cf_mm[i,:] = np.interp(np.log(self.tab_R), np.log(R), 
                    cf)

            return

        fn = f"{self.tab_prefix_ps()}.{suffix}"
        fn = os.path.join(ARES, "halos", fn)

        if re.search('.hdf5', fn) or re.search('.h5', fn):
            f = h5py.File(fn, 'r')
            self.tab_z = f['tab_z_ps'].value
            self.tab_R = f['tab_R'].value
            self.tab_k = f['tab_k'].value
            self.tab_ps_mm = f['tab_ps_mm'].value
            self.tab_cf_mm = f['tab_cf_mm'].value
            f.close()
        elif re.search('.pkl', fn):
            f = open(fn, 'rb')
            self.tab_z = pickle.load(f)
            self.tab_R = pickle.load(f)
            self.tab_k = pickle.load(f)
            self.tab_ps_mm = pickle.load(f)
            self.tab_cf_mm = pickle.load(f)
            f.close()
        else:
            raise IOError('Unrecognized format for halo_table.')

    def tab_prefix_prof(self, prof=None, halo_dt=None, halo_tmin=None, 
        halo_tmax=None, halo_dz=None, halo_dlogM=None, halo_dlnk=None):
        """
        Docstring for tab_prefix_prof
        
        :param self: Description
        :param prof: Description
        :param halo_dt: Description
        :param halo_tmin: Description
        :param halo_dz: Description
        :param halo_dlogM: Description
        :param halo_dlnk: Description
        """
        hmf_pref = self.tab_prefix_hmf(with_size=True, halo_dt=halo_dt,
            halo_tmin=halo_tmin, halo_tmax=halo_tmax, halo_dz=halo_dz,
            halo_dlogM=halo_dlogM)

        if halo_dlnk is None:
            halo_dlnk = self.pf['halo_dlnk']

        kmi, kma = self.pf['halo_lnk_min'], self.pf['halo_lnk_max']

        Mz_info = hmf_pref[hmf_pref.find('logM'):].replace('.hdf5', '')

        if prof in [None, 'nfw']:
            return 'halo_prof_{}_{}_{}_lnk_{:.1f}-{:.1f}_dlnk_{:.3f}'.format(
                self.pf['halo_profile'],
                self.pf['halo_cmr'],
                Mz_info, kmi, kma, halo_dlnk
            )
        else:
            return 'gal_prof_{}_{}_lnk_{:.1f}-{:.1f}_dlnk_{:.3f}'.format(
                'einasto', Mz_info, kmi, kma, halo_dlnk
            
            )
                
    def tab_prefix_surf(self):
        M1, M2 = self.pf['halo_logMmin'], self.pf['halo_logMmax']

        zstr = self.get_table_zstr()

        Rall = self.tab_R_nfw
        Rmi, Rma = np.log10(self.tab_R_nfw.min()), np.log10(self.tab_R_nfw.max())
        dlogR = np.diff(np.log10(self.tab_R_nfw))[0]

        logMsize = (self.pf['halo_logMmax'] - self.pf['halo_logMmin']) \
            / self.pf['halo_dlogM']

        Rsize = (Rma - Rmi) / dlogR

        assert logMsize % 1 == 0
        logMsize = int(logMsize)
        assert Rsize % 1 == 0
        Rsize = int(round(Rsize, 1))

        return 'halo_surf_%s_logM_%i_%i-%i_%s_logR_%.1f-%.1f_dlnR_%.3f' \
            % (self.pf['halo_cmr'],
                logMsize, M1, M2, zstr, Rmi, Rma, dlogR)

    def tab_prefix_ps(self, with_size=True):
        """
        What should we name this table?

        Convention:
        ps_FIT_logM_nM_logMmin_logMmax_z_nz_

        Read:
        halo mass function using FIT form of the mass function
        using nM mass points between logMmin and logMmax
        using nz redshift points between zmin and zmax

        """

        M1, M2 = self.pf['halo_logMmin'], self.pf['halo_logMmax']
        z1, z2 = self.pf['halo_zmin'], self.pf['halo_zmax']

        dlogk = self.pf['halo_dlnk']
        kmi, kma = self.pf['halo_lnk_min'], self.pf['halo_lnk_max']
        #logk = np.arange(kmi, kma+dlogk, dlogk)
        #karr = np.exp(logk)

        dlogR = self.pf['halo_dlnR']
        Rmi, Rma = self.pf['halo_lnR_min'], self.pf['halo_lnR_max']
        #logR = np.arange(np.log(Rmi), np.log(Rma)+dlogR, dlogR)
        #Rarr = np.exp(logR)


        if with_size:
            logMsize = (self.pf['halo_logMmax'] - self.pf['halo_logMmin']) \
                / self.pf['halo_dlogM']
            zsize = ((self.pf['halo_zmax'] - self.pf['halo_zmin']) \
                / self.pf['halo_dz']) + 1

            assert logMsize % 1 == 0
            logMsize = int(logMsize)
            assert zsize % 1 == 0
            zsize = int(round(zsize, 1))

            # Should probably save NFW information etc. too
            return 'halo_ps_%s_logM_%s_%i-%i_z_%s_%i-%i_lnR_%.1f-%.1f_dlnR_%.3f_lnk_%.1f-%.1f_dlnk_%.3f' \
                % (self.pf['halo_mf'], logMsize, M1, M2, zsize, z1, z2,
                   Rmi, Rma, dlogR, kmi, kma, dlogk)
        else:
            raise NotImplementedError('help')

    def tab_prefix_ps_check(self, with_size=True):
        """
        A version of the prefix to be used only for checkpointing.

        This just means take the full prefix and hack out the bit with the
        redshift interval.
        """

        prefix = self.tab_prefix_ps(with_size)

        iz = prefix.find('_z_')
        iR = prefix.find('_lnR_')

        return prefix[0:iz] + prefix[iR:]

    @property
    def tab_ps_mm(self):
        if not hasattr(self, '_tab_ps_mm'):
            self._load_ps()
        return self._tab_ps_mm

    @tab_ps_mm.setter
    def tab_ps_mm(self, value):
        self._tab_ps_mm = value

    @property
    def tab_cf_mm(self):
        if not hasattr(self, '_tab_cf_mm'):
            ps = self.tab_ps_mm
        return self._tab_cf_mm

    @tab_cf_mm.setter
    def tab_cf_mm(self, value):
        self._tab_cf_mm = value

    def TabulatePS(self, clobber=False, checkpoint=True, **ftkwargs):
        """
        Tabulate the matter power spectrum as a function of redshift and k.
        """

        pb = ProgressBar(len(self.tab_z), 'ps_dd(z)')
        pb.start()

        # Lists to store any checkpoints that are found
        _z = []
        _ps = []
        _cf = []
        if checkpoint:
            if (not os.path.exists('tmp')):
                os.mkdir('tmp')

            pref = self.tab_prefix_ps_check(True)
            fn = 'tmp/{}.{}.pkl'.format(pref, str(rank).zfill(3))

            if os.path.exists(fn) and (not clobber):

                # Should delete if clobber == True?

                if rank == 0:
                    print("Checkpoints for this model found in tmp/.")
                    print("Re-run with clobber=True to overwrite.")

                f = open(fn, 'rb')
                while True:

                    try:
                        tmp = pickle.load(f)
                    except EOFError:
                        break

                    _z.append(tmp[0])
                    _ps.append(tmp[1])
                    _cf.append(tmp[2])

                f.close()

                if _z != []:
                    print("Processor {} loaded checkpoints for z={}".format(rank, _z))

            elif os.path.exists(fn):
                os.remove(fn)

        # Must collect checkpoints so we don't re-run something another
        # processor did!
        if size > 1 and _z != []:
            _zdone = MPI.COMM_WORLD.reduce(_z, root=0)
            zdone = MPI.COMM_WORLD.bcast(_zdone, root=0)
            _zdone_by = MPI.COMM_WORLD.reduce([rank] * len(_z), root=0)
            zdone_by = MPI.COMM_WORLD.bcast(_zdone_by, root=0)
        else:
            zdone = []
            zdone_by = []

        # Figure out what redshift still need to be done by somebody
        assignments = []
        for k, z in enumerate(self.tab_z):
            if z in zdone:
                continue

            assignments.append(z)

        # Split up the work among processors
        my_assignments = []
        for k, z in enumerate(assignments):
            if k % size != rank:
                continue

            my_assignments.append(z)

        if size > 1:
            if len(assignments) % size != 0:
                print("WARNING: Uneven load: {} redshifts and {} processors!".format(len(assignments), size))

        tab_ps_mm = np.zeros((len(self.tab_z), len(self.tab_k)))
        tab_cf_mm = np.zeros((len(self.tab_z), len(self.tab_R)))
        for i, z in enumerate(self.tab_z):

            # Done but not by me!
            if (z in zdone) and (z not in _z):
                continue

            if z not in my_assignments:
                continue

            ##
            # Calculate from scratch
            ##
            print("Processor {} generating z={} PS...".format(rank, z))

            # Must interpolate back to fine grid (uniformly sampled
            # real-space scales) to do FFT and obtain correlation function
            tab_ps_mm[i] = self.get_ps_mm(z, self.tab_k)

            pb.update(i)

            print("Processor {} generating z={} CF...".format(rank, z))

            # Compute correlation function at native resolution to save time
            # later.
            _R_, tab_cf_mm[i] = self.get_cf_mm(z)

            pb.update(i)

            if not checkpoint:
                continue

            with open(fn, 'ab') as f:
                pickle.dump((z, tab_ps_mm[i], tab_cf_mm[i]), f)
                #print("Processor {} wrote checkpoint for z={}".format(rank, z))

        pb.finish()

        # Grab checkpoints before writing to disk
        for i, z in enumerate(self.tab_z):

            # Done but not by me! If not for this, Allreduce would sum
            # solutions from different processors.
            if (z in zdone) and (z not in _z):
                continue

            # Two processors did the same redshift (backward compatibility)
            if zdone.count(z) > 1:
                done_by = []
                for ii, zz in enumerate(zdone):
                    if zz != z:
                        continue
                    done_by.append(zdone_by[ii])

                if rank != done_by[0]:
                    continue

            ##
            # Load checkpoint, if one exists.
            ##
            if z in _z:

                j = _z.index(z)
                tab_ps_mm[i] = _ps[j]
                tab_cf_mm[i] = _cf[j]


        # Collect results!
        if size > 1:
            tmp1 = np.zeros_like(tab_ps_mm)
            nothing = MPI.COMM_WORLD.Allreduce(tab_ps_mm, tmp1)
            self.tab_ps_mm = tmp1

            tmp2 = np.zeros_like(tab_cf_mm)
            nothing = MPI.COMM_WORLD.Allreduce(tab_cf_mm, tmp2)
            self.tab_cf_mm = tmp2

        else:
            self.tab_ps_mm = tab_ps_mm
            self.tab_cf_mm = tab_cf_mm

        # Done!

    def generate_ps(self, fn=None, clobber=True, destination=None, format='hdf5',
        checkpoint=True, **ftkwargs):
        """
        Save matter power spectrum table to HDF5 or binary (via pickle).

        Parameters
        ----------
        fn : str (optional)
            Name of file to save results to. If None, will use
            self.tab_prefix_ps and value of format parameter to make one up.
        clobber : bool
            Overwrite pre-existing files of the same name?
        destination : str
            Path to directory (other than CWD) to save table.
        format : str
            Format of output. Can be 'hdf5' or 'pkl'

        """

        if destination is None:
            destination = '.'

        # Determine filename
        if fn is None:
            fn = '%s/%s.%s' % (destination, self.tab_prefix_ps(True), format)
        else:
            if format not in fn:
                print("Suffix of provided filename does not match chosen format.")
                print("Will go with format indicated by filename suffix.")

        if os.path.exists(fn):
            if clobber:
                os.system('rm -f %s' % fn)
            else:
                raise IOError('File %s exists! Set clobber=True or remove manually.' % fn)

        # Do this first! (Otherwise parallel runs will be garbage)
        self.TabulatePS(clobber=clobber, checkpoint=checkpoint, **ftkwargs)

        if rank > 0:
            return

        self._write_ps(fn, clobber, format)

    def _write_ps(self, fn, clobber, format=format):

        try:
            import hmf
            hmf_v = hmf.__version__
        except AttributeError:
            hmf_v = 'unknown'

        if os.path.exists(fn):
            if clobber:
                os.system('rm -f %s' % fn)
            else:
                raise IOError('File %s exists! Set clobber=True or remove manually.' % fn)

        if format == 'hdf5':
            f = h5py.File(fn, 'w')
            f.create_dataset('tab_z_ps', data=self.tab_z)
            f.create_dataset('tab_R', data=self.tab_R)
            f.create_dataset('tab_k', data=self.tab_k)
            f.create_dataset('tab_ps_mm', data=self.tab_ps_mm)
            f.create_dataset('tab_cf_mm', data=self.tab_cf_mm)

            f.close()
        # Otherwise, pickle it!
        else:
            f = open(fn, 'wb')
            pickle.dump(self.tab_z, f)
            pickle.dump(self.tab_R, f)
            pickle.dump(self.tab_k, f)
            pickle.dump(self.tab_ps_mm, f)
            pickle.dump(self.tab_cf_mm, f)
            pickle.dump(dict(('hmf-version', hmf_v)))
            f.close()

        print('Wrote %s.' % fn)
        return

    def generate_halo_prof(self, prof=None, format='hdf5', clobber=False, checkpoint=True,
        destination=None, msr=None, smhm=None, **kwargs):
        """
        Generate a lookup table for Fourier-tranformed halo profiles.
        """

        assert format == 'hdf5'

        if (destination is None):
            destination = '.'

        fn = f'{destination}/{self.tab_prefix_prof(prof)}.{format}'

        if rank == 0:
            print(f"# Will save to {fn}.")

        if prof in [None, 'nfw']:
            if prof is None:
                prof = 'nfw'
            is_nfw = True
            shape = (self.tab_z.size, self.tab_M.size, self.tab_k.size)
        else:
            is_nfw = False
            assert prof == 'einasto'
            assert msr is not None, "Must provide `msr` for Einasto profile!"
            self.tab_nsers = np.arange(2, 6, 2)
            shape = (self.tab_z.size, self.tab_M.size, self.tab_k.size, self.tab_nsers.size, 2)

        self._tab_uofk = np.zeros(shape)

        if self._tab_uofk.nbytes / 1e9 > 8:
            print(f"WARNING: Size of profile table projected to be >8 GB! {self._tab_uofk.nbytes / 1e9:.2f} G")

        pb = ProgressBar(len(self.tab_z), 'u(z|k,M)', use=rank==0)
        pb.start()

        MM, kk = np.meshgrid(self.tab_M, self.tab_k, indexing='ij')

        for i, z in enumerate(self.tab_z):
            if i % size != rank:
                continue
            
            fn_z = fn.replace('.hdf5', f'_checkpt_{i}.pkl')
            if os.path.exists(fn_z):
                with open(fn_z, 'rb') as f:
                    self._tab_uofk[i] = pickle.load(f)
                print(f"! Loaded checkpoint {fn_z}.")
                pb.update(min(i+size, len(self.tab_z)))
                continue
            
            if is_nfw:
                self._tab_uofk[i,:,:] = self.get_u_nfw(z, MM, kk)
            else:    
                r_sfg = msr[0](z, smhm[0](z=z, Mh=self.tab_M) * self.tab_M) / 1e3
                r_qg = msr[1](z, smhm[1](z=z, Mh=self.tab_M) * self.tab_M) / 1e3
                            
                for nn, n in enumerate(self.tab_nsers):    
                    for mm, M in enumerate(self.tab_M):
                        for k, _kk_ in enumerate(self.tab_k):

                            # Note:
                            # For Einasto, the halo mass is only used 
                            # to determine Rvir (and truncate the integral)
                            #

                            # Eventually need to be more general
                            # but for now just looking for speed-up.
                            if nn == 0:
                                self._tab_uofk[i,mm,k,nn,0] = self.get_u_einasto(
                                    z, M, _kk_, n=n, r_s=r_sfg[mm]
                                )
                            elif nn == 1:
                                self._tab_uofk[i,mm,k,nn,1] = self.get_u_einasto(
                                    z, M, _kk_, n=n, r_s=r_qg[mm]
                                )
   
            ##
            # Update progress bar and write checkpoint
            pb.update(min(i+size, len(self.tab_z)))

            with open(fn_z, 'wb') as f:
                pickle.dump(self._tab_uofk[i], f)
            print(f"! Wrote checkpoint {fn_z}.")

        pb.finish()

        if size > 1:

            tmp = np.zeros(shape)
            nothing = MPI.COMM_WORLD.Allreduce(self._tab_uofk, tmp)
            self._tab_uofk = tmp

            # So only root processor writes to disk
            if rank > 0:
                return

        with h5py.File(fn, 'w') as f:
            f.create_dataset('tab_u', data=self._tab_uofk)
            f.create_dataset('tab_k', data=self.tab_k)
            f.create_dataset('tab_M', data=self.tab_M)
            f.create_dataset('tab_z', data=self.tab_z)
            if not is_nfw:
                f.create_dataset('tab_nsers', data=self.tab_nsers)

        if rank == 0:
            print(f"# Wrote {fn}.")

        if prof in [None, 'nfw']:
            self._tab_u_nfw = self._tab_uofk
        elif prof == 'einasto':
            self._tab_u_einasto = self._tab_uofk
        else:
            raise NotImplementedError('Unrecognized u(k) profile={prof}!')

        return
    
    @cached_property
    def tab_R_nfw(self):
        """
        Array of radii (comoving Mpc) over which we tabulate NFW profiles.
        """

        Rmi, Rma = -3, 1.
        dlogR = 0.25
        R = 10**np.arange(Rmi, Rma+dlogR, dlogR)
        return R

    @staticmethod
    def _get_F_nfw_proj(X):
        """
        Shape of the projected NFW profile, Sigma(R) = 2 rho_s r_s F(R / r_s),
        for an untruncated profile (e.g., Bartelmann 1996; Wright & Brainerd
        2000).
        """
        X = np.asarray(X, dtype=float)
        F = np.full(X.shape, 1. / 3.)
        lo = X < 1 - 1e-6
        hi = X > 1 + 1e-6
        xl = X[lo]
        F[lo] = (1. - 2. / np.sqrt(1. - xl**2)
            * np.arctanh(np.sqrt((1. - xl) / (1. + xl)))) / (xl**2 - 1.)
        xh = X[hi]
        F[hi] = (1. - 2. / np.sqrt(xh**2 - 1.)
            * np.arctan(np.sqrt((xh - 1.) / (xh + 1.)))) / (xh**2 - 1.)
        return F

    def _get_tab_Sigma_nfw_analytic(self):
        """
        Same tables as generate_halo_surface_dens (Sigma(z, M, R) and its
        normalized cumulative integral over R), but from the analytic
        projection of an untruncated NFW profile, for all (z, M, R) at once.
        """
        R = self.tab_R_nfw
        rvir = self.get_Rvir_from_Mh(self.tab_M)
        Sig = np.zeros((self.tab_z.size, self.tab_M.size, R.size))
        for i, z in enumerate(self.tab_z):
            con = self.get_concentration(z, self.tab_M)
            r_s = rvir / con
            rho_s = self._dc_nfw(con) / (con * r_s)**3
            Sig[i] = 2 * (rho_s * r_s)[:,None] \
                * self._get_F_nfw_proj(R[None,:] / r_s[:,None])
        cdf = cumulative_trapezoid(Sig, x=R, initial=0, axis=-1) \
            / np.trapezoid(Sig, x=R, axis=-1)[...,None]
        return Sig, cdf

    def get_halo_surface_dens(self, z, Mh, R):
        model_nfw = lambda MM, rr: self.get_rho_nfw(z, Mh=MM, r=rr,
            truncate=False)

        # Tabulate surface density as a function of displacement
        # and halo mass

        rho = lambda rr: model_nfw(Mh, rr)
        Sigma = lambda R: 2 * \
            quad(lambda rr: rr * rho(rr) / np.sqrt(rr**2 - R**2),
            R, np.inf)[0]

        tab_sigma_nfw = np.zeros(R.size)
        for jj, _R_ in enumerate(R):
            tab_sigma_nfw[jj] = Sigma(_R_)

        return tab_sigma_nfw

    def generate_halo_surface_dens(self, format='hdf5', clobber=False,
        checkpoint=True, destination=None, **kwargs):
        """
        Generate a lookup table for halo surface density.
        """

        assert format == 'hdf5'

        if destination is None:
            destination = '.'

        fn = f'{destination}/{self.tab_prefix_surf()}.{format}'
        if rank == 0:
            print(f"# Will save to {fn}.")

        # Radii that we tabulate over
        R = self.tab_R_nfw

        shape = (self.tab_z.size, self.tab_M.size, R.size)
        self._tab_sigma_nfw = np.zeros(shape)
        self._tab_sigma_nfw_cdf = np.zeros(shape)
        if self._tab_sigma_nfw.nbytes / 1e9 > 8:
            print(f"WARNING: Size of profile table projected to be >8 GB!")

        pb = ProgressBar(len(self.tab_z), 'Sigma(z|M,R)', use=rank==0)
        pb.start()

        for i, z in enumerate(self.tab_z):
            if i % size != rank:
                continue

            pb.update(i)

            model_nfw = lambda MM, rr: self.get_rho_nfw(z, Mh=MM, r=rr,
                truncate=False)

            # Tabulate surface density as a function of displacement
            # and halo mass

            dlogm = self.pf['halo_dlogM']

            for ii, _M_ in enumerate(self.tab_M):
                rho = lambda rr: model_nfw(_M_, rr)
                Sigma = lambda R: 2 * \
                    quad(lambda rr: rr * rho(rr) / np.sqrt(rr**2 - R**2),
                    R, np.inf)[0]
                for jj, _R_ in enumerate(R):
                    self._tab_sigma_nfw[i,ii,jj] = Sigma(_R_)
                
                self._tab_sigma_nfw_cdf[i,ii,:] = \
                    cumulative_trapezoid(self._tab_sigma_nfw[i,ii,:], x=R, initial=0) \
                    / np.trapezoid(self._tab_sigma_nfw[i,ii,:], x=R)
                
        pb.finish()

        if size > 1:

            tmp = np.zeros(shape)
            nothing = MPI.COMM_WORLD.Allreduce(self._tab_sigma_nfw, tmp)
            self._tab_sigma_nfw = tmp

            tmp2 = np.zeros(shape)
            nothing = MPI.COMM_WORLD.Allreduce(self._tab_sigma_nfw_cdf, tmp2)
            self._tab_sigma_nfw_cdf = tmp2

            # So only root processor writes to disk
            if rank > 0:
                return

        with h5py.File(fn, 'w') as f:
            f.create_dataset('tab_Sigma_nfw', data=self._tab_sigma_nfw)
            f.create_dataset('tab_Sigma_nfw_cdf', data=self._tab_sigma_nfw_cdf)
            f.create_dataset('tab_R', data=R)
            f.create_dataset('tab_M', data=self.tab_M)
            f.create_dataset('tab_z', data=self.tab_z)

        if rank == 0:
            print(f"# Wrote {fn}.")
