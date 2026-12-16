"""

GalaxyCohort.py

Author: Jordan Mirocha
Affiliation: UCLA
Created on: Wed Jan 13 09:49:00 PST 2016

Description:

"""

import os
import hashlib
import numbers
import itertools
import numpy as np
from ..data import ARES
import numdifftools as nd
from inspect import ismethod
from ..util import ProgressBar
from scipy.special import erf, erfc
from ..obs.Survey import Survey
from ..analysis import ModelSet
from scipy.optimize import fsolve
from functools import cached_property
from types import FunctionType, MethodType
from ..util.Parallel import MPI, rank, size
from ..util.Misc import numeric_types, get_band_edges, split_by_sign
from scipy.integrate import quad, simpson, cumulative_trapezoid, ode
from .GalaxyAggregate import GalaxyAggregate
from .Population import normalize_sed, complex_sfhs
from ..util.Stats import bin_c2e, bin_e2c, lognormal
from scipy.interpolate import RectBivariateSpline, LinearNDInterpolator
from ..util.Math import central_difference, interp1d_wrapper, \
    interp1d, smooth, integrate_with_subgrid_interp
from ..util.Units import get_ang_from_x, get_ev_from_x, \
    get_wave_or_equivalent, get_dwave_or_equivalent, wavelength_units
from ..physics.Constants import s_per_yr, g_per_msun, cm_per_mpc, G, m_p, \
    k_B, h_p, erg_per_ev, ev_per_hz, sigma_T, c, t_edd, cm_per_kpc, E_LL, E_LyA, \
    cm_per_pc, m_H, s_per_myr, Lsun

root2 = np.sqrt(2.)

try:
    import h5py
except ImportError:
    pass

try:
    from astropy.modeling.models import Sersic1D
except ImportError:
    pass
 

small_dz = 1e-8
ztol = 1e-2
tiny_phi = 1e-18
tiny_lum = 1e-30 # in any units we use, this is tiny
#_sed_tab_attributes = ['Nion', 'Nlw', 'rad_yield', 'L1600_per_sfr',
#    'L_per_sfr', 'sps-toy']

def _p_interval(lo, hi, sigma):
    """
    P(lo <= delta < hi) for delta ~ N(0, sigma^2). Zero for empty intervals.
    sigma = 0 gives the hard (mean-luminosity) window.
    """
    if sigma == 0:
        return ((lo <= 0) & (0 < hi)).astype(float)
    p = 0.5 * (erf(hi / sigma / root2) - erf(lo / sigma / root2))
    return np.where(hi > lo, p, 0.)

gauss = lambda x, args: args[0] * np.exp(-(x - args[1])**2 / 2. / args[2]**2)

class GalaxyCohort(GalaxyAggregate):
    """
    Create a GalaxyCohort instance.

    The defining feature of GalaxyCohort models is that galaxy properties can
    be functions of halo mass and/or redshift, providing a slight
    generalization over the GalaxyAggregate models.

    The most important parameter is `pop_sfr_model`.
    """
    #def _update_pq_registry(self, name, obj):
    #    if not hasattr(self, '_pq_registry'):
    #        self._pq_registry = {}

    #    if name in self._pq_registry:
    #        raise KeyError('{!s} already in registry!'.format(name))

    #    self._pq_registry[name] = obj

    #def __getattr__(self, name):
    #    """
    #    This gets called anytime we try to fetch an attribute that doesn't
    #    exist (yet). The only special case is really L1600_per_sfr, since
    #    that requires accessing a SynthesisModel.
    #    """

    #    # Indicates that this attribute is being accessed from within a
    #    # property. Don't want to override that behavior!
    #    # This is in general pretty dangerous but I don't have any better
    #    # ideas right now. It makes debugging hard but it's SO convenient...
    #    if (name[0] == '_'):
    #        if name.startswith('_tab'):
    #            return self.__getattribute__(name)

    #        raise AttributeError('Couldn\'t find attribute: {!s}'.format(name))

    #    # This is the name of the thing as it appears in the parameter file.
    #    full_name = 'pop_' + name

    #    # Now, possibly make an attribute
    #    try:
    #        is_php = self.pf[full_name][0:2] == 'pq'
    #    except (IndexError, TypeError):
    #        is_php = False

    #    # A few special cases
    #    _name = name
    #    if self.sed_tab and (name in _sed_tab_attributes):


    #        if name == 'rad_yield':
    #            _name = 'get_' + name
    #            att = self.src.__getattribute__(_name)
    #            val = att(self.src.Emin, self.src.Emax)
    #        else:
    #            att = self.src.__getattribute__(_name)
    #            val = att

    #        result = lambda **kwargs: val

    #    elif is_php:
    #        tmp = get_pq_pars(self.pf[full_name], self.pf)
    #        # Correct values that are strings:
    #        if self.sed_tab:
    #            pars = {}
    #            for par in tmp:
    #                if tmp[par] == 'from_sed':
    #                    pars[par] = self.src.__getattribute__(_name)
    #                else:
    #                    pars[par] = tmp[par]
    #        else:
    #            pars = tmp

    #        Mmin = lambda z: self.get_Mmin(z)
    #        #result = ParameterizedQuantity({'pop_Mmin': Mmin}, self.pf, **pars)
    #        result = ParameterizedQuantity(**pars)

    #        self._update_pq_registry(_name, result)

    #    elif type(self.pf[full_name]) in [int, float, np.int64, np.float64]:

    #        # Need to be careful here: has user-specified units!
    #        # We've assumed that this cannot be parameterized...
    #        # i.e., previous elif won't ever catch rad_yield
    #        if name == 'rad_yield':
    #            result = lambda **kwargs: normalize_sed(self)
    #        else:
    #            result = lambda **kwargs: self.pf[full_name]

    #    elif type(self.pf[full_name]) is FunctionType:
    #        result = lambda **kwargs: self.pf[full_name](**kwargs)
    #    else:
    #        raise TypeError('dunno how to handle: {!s}'.format(name))

    #    # Check to see if Z?
    #    setattr(self, name, result)

    #    return result

    def _get_src_by_Z(self, i):
        if not hasattr(self, '_src_by_Z'):
            self._src_by_Z = {}

        if i in self._src_by_Z:
            return self._src_by_Z[i]

        Zarr = np.sort(list(self.src.tab_metallicities))
        kw = self.src_kwargs[0].copy()
        kw['source_Z'] = Zarr[i]
        src = self._Source(cosm=self.cosm, **kw)
        self._src_by_Z[i] = src
        return src

    def _get_lum_all_Z(self, x=1600., band=None, window=1, raw=False,
        nebular_only=False, age=None, units='Angstrom', units_out='erg/s/A'):
        """
        Get the luminosity (per SFR) for all possible metallicities.

        Returns
        -------
        A function that takes in log10(metallicity) and returns
        log10(luminosity in erg/s/Hz/(Msun/yr)).
        """

        if not hasattr(self, '_cache_lum_all_Z'):
            self._cache_lum_all_Z = {}

        # Grab result from cache if it exists.
        #if (x, window, band, raw, nebular_only, age) in self._cache_lum_all_Z:
        #    L_of_Z_func = \
        #        self._cache_lum_all_Z[(x, window, band, raw, nebular_only, age)]

        #    return L_of_Z_func

        age_is_arr = type(age) == np.ndarray

        tmp = []
        Zarr = np.sort(list(self.src.tab_metallicities))
        for i, Z in enumerate(Zarr):
            src = self._get_src_by_Z(i)

            if age_is_arr:
                L_per_sfr = [src.get_lum_per_sfr(x=x, units=units, window=window,
                    band=band, raw=raw, nebular_only=nebular_only, age=_age,
                    units_out=units_out) for _age in age]
            else:
                L_per_sfr = src.get_lum_per_sfr(x=x, units=units, window=window,
                    band=band, raw=raw, nebular_only=nebular_only, age=age,
                    units_out=units_out)

            tmp.append(L_per_sfr)

        tmp = np.log10(tmp)

        # Interpolant
        if age_is_arr:
            def L_of_Z_func(logZ, logA):
                iZ = np.argmin(np.abs(logZ - np.log10(Zarr)))
                return np.interp(logA, np.log10(age), tmp[iZ,:])
        else:
            L_of_Z_func = interp1d_wrapper(np.log10(Zarr), tmp,
                self.pf['interp_Z'])

        #self._cache_lum_all_Z[(x, window, band, raw, nebular_only, age)] = \
        #    L_of_Z_func

        return L_of_Z_func

    def get_radiative_yield(self, z, Mh):
        """
        Returns the total output [in erg/s] in the band defined by
        `pop_EminNorm`, `pop_EmaxNorm`. Or, if this population's SED is from
        a stellar population synthesis model (or other lookup table), it
        is the total output in the energy range covered in that table.
        """

        if self.pf['pop_rad_yield'] is not None:
            pass

    def get_metallicity(self, z, Mh=None, gas_phase=False):
        """
        Get the metallicity of all halos in the model.

        ..note :: This is a derived quantity, which is why it's not accessible
            via `get_field`.

        Returns
        -------
        Metallicity of all halos in the model, Z.

        """

        if not self.pf['pop_enrichment']:
            return np.zeros_like(self.halos.tab_M)

        assert self.pf['pop_enrichment'] == 1, \
            "Only pop_enrichment=1 available for GalaxyCohort right now."

        fb = self.cosm.fbaryon
        fmr = self.pf['pop_mass_yield']
        fZy = fmr * self.pf['pop_metal_yield']

        if Mh is None:
            Mh = self.halos.tab_M

        if self.is_user_smhm:

            smhm = self.get_smhm(z=z, Mh=Mh)
            smhm = np.where((Mh >= self.get_Mmin(z)) & (Mh <= self.get_Mmax(z)), smhm, 0.)
            Ms = smhm * Mh

            if self.pf['pop_mzr'] is not None:
                func = self._get_function('pop_mzr')

                Zgas = func(z=z, Ms=np.log10(Ms))

                if gas_phase:
                    Z = Zgas
                else:
                    Z = 10**(Zgas - 12.) \
                        * self.cosm.X / self.pf['pop_fox']

            else:
                raise NotImplemented('this is probably a bad idea')
                MZ = Ms * fZy * (1. - self.get_metal_loss(z, Mh=Mh))

                # Cosmological gas mass minus stellar mass
                Mg0 = Mh * fb * (1. - smhm)

                Mg = Mg0 * (1. - self.get_mass_loss(z, Mh=Mh))

                Zstell = MZ / Mg

                if gas_phase:
                    Z = 12. + np.log10(self.pf['pop_fox'] * Zstell / self.cosm.X)
                else:
                    Z = Zstell

        else:

            Ms = self.get_field(z, 'Ms')
            MZ = Ms * fZy
            Mg = self.get_field(z, 'Mg')

            Z = MZ / Mg / self.pf['pop_fpoll']
            #Z[Mg==0] = 1e-3

            assert not gas_phase

        # Enforce metallicity floor
        #if not gas_phase:
        #    Z = np.maximum(Z, 1e-3)

        if Mh is None:
            return Z
        else:
            _Mh = self.get_field(z, 'Mh')
            return 10**np.interp(np.log10(Mh), np.log10(_Mh), np.log10(Z))

    def get_metal_loss(self, z, Mh=None):
        func = self._get_function('pop_metal_loss')
        return func(z=z, Mh=Mh)

    def get_mass_loss(self, z, Mh=None):
        func = self._get_function('pop_mass_loss')
        return func(z=z, Mh=Mh)

    def get_gas_mass(self, z, Mh=None):
        """
        Uses `pop_gas_fraction`, which is defined relative to cosmic baryon
        fraction, so a value of unity means a halo has Mgas = Mh * fbaryon.

        .. note :: This does not subtract off mass in stars, so Mgas+Mstell
            could in principle exceed fbaryon * Mh.

        """
        func = self._get_function('pop_gas_fraction')
        return func(z=z, Mh=Mh) * Mh * self.cosm.fbaryon

    def get_size(self, z, Ms=None):
        """
        Return the half-light radius in kpc for galaxy at redshift `z` with stellar mass `Ms`.
        """
        if Ms is None:
            Mh = self.halos.tab_M
            Ms = self.get_smhm(z=z, Mh=Mh) * Mh

        func = self._get_function('pop_msr')

        return func(z=z, Ms=Ms)
    
    def get_light_fraction_in_aperture(self, z, ap=2.):
        """
        Figure out how much light comes from central region of resolved source.

        .. note :: This requires `pop_msr` and `pop_profile_info`.

        Parameters
        ----------
        z : int, float 
            Redshift of interest.
        ap : int, float 
            Aperture [diameter in arcseconds].


        """
        Mh = self.halos.tab_M
        Ms = self.get_smhm(z=z, Mh=Mh) * Mh
        Rkpc = self.get_size(z=z, Ms=Ms)

        # Much faster to interpolate from table than generate angle/pMpc
        # on the fly. Interpolant automatically used if provided R is 1
        arcsec_per_pmpc = 60 * self.cosm.get_angle_from_length_proper(
            z, 1.
        )
        R_sec = arcsec_per_pmpc * Rkpc * 1e-3

        # `R_sec` is the angular size of each galaxy in the model in arcsec.
        # Note: the size is defined as the stellar half-light radius.

        # Sersic indices and position angles
        pop_s = 'sfg' if self.is_star_forming else 'qg'

        # First, identify redshift interval to use.
        zoptions = self.pf['pop_profile_info'][f'{pop_s}_z']
        z1, z2 = np.array(zoptions).T

        # Make sure `iz` gets redshift within appropriate window
        iz = np.argmin(np.abs(z - z1))
        if z < z1[iz]:
            iz -= 1

        # If provided redshift is > max redshift in profile_info, just use
        # highest available redshift.
        if z > z2.max():
            iz = -1

        key = zoptions[iz]

        # Axis ratios first
        ba_loc, ba_scale = self.pf['pop_profile_info'][f'{pop_s}_ba'][key]
        ellip_loc = 1 - ba_loc

        # Now Sersic indices
        n_loc, n_scale = self.pf['pop_profile_info'][f'{pop_s}_n'][key]

        ##
        # Have to do this in 2-D to be precise. 
        # Generate light profile
        #f_fib = []
        #for i in range(Ms.size):

        # VERY ROUGH FOR NOW 
        # Just assuming face-on, that the "full light radius" is 2x the half-light radius R_sec
        # pi * R_ap**2 / (pi * R_eff**2)
        frac = (ap / R_sec / 2.)**2

        return np.minimum(frac, 1.)

    def get_field(self, z, field):
        """
        Return results from SAM (all masses) at input redshift.

        .. note :: This is really similar to `get_mass`, the only
            difference is this routine uses the raw field names rather than,
            e.g., kind='stellar' for 'Mst', etc. It also doesn't do any
            interpolation onto a supplied Mh grid -- all returned values are
            their "raw" values straight out of the SAM.

        Parameters
        ----------
        z : int, float
            Redshift
        field : str
            For example, 'Mh', 'Mst', 'MZ', etc.

        Returns
        -------
        Array of field values for all halos at redshift `z`.

        """
        if self.is_user_smhm:
            if field == 'Mh':
                return self.halos.tab_M
            elif field == 'Ms':
                smhm = self.get_smhm(z=z, Mh=self.halos.tab_M)
                mste = self.halos.tab_M * smhm
                return mste
            else:
                raise NotImplementedError('help')
        else:
            zall, data = self.get_histories()
            iz = np.argmin(np.abs(z - zall))

            return data[field][:,iz]

    def get_photons_per_Msun(self, Emin, Emax):
        """
        Compute photon luminosity in band of interest per unit SFR for
        all halos.

        Returns
        -------
        In units of photons/Msun.

        """
        if not hasattr(self, '_N_per_Msun'):
            self._N_per_Msun = {}

        # If we've already figured it out, just return
        if (Emin, Emax) in self._N_per_Msun:
            return self._N_per_Msun[(Emin, Emax)]

        # Otherwise, calculate what it should be
        if (Emin, Emax) in [(E_LL, 24.6), (13.6, 24.6)]:
            # Should be based on energy at this point, not photon number
            self._N_per_Msun[(Emin, Emax)] = self.get_Nion(z=None, Mh=self.halos.tab_M) \
                * self.cosm.b_per_msun
        elif (Emin, Emax) == (10.2, 13.6):
            self._N_per_Msun[(Emin, Emax)] = self.get_Nlw(z=None, Mh=self.halos.tab_M) \
                * self.cosm.b_per_msun
        else:
            self._N_per_Msun[(Emin, Emax)] = self.get_Nlw(z=None, Mh=self.halos.tab_M) \
                * self.cosm.b_per_msun
            #s = 'Unrecognized band: ({0:.3g}, {1:.3g})'.format(Emin, Emax)
            #raise NotImplementedError(s)

        return self._N_per_Msun[(Emin, Emax)]

    @property
    def _func_nh(self):
        if not hasattr(self, '_func_nh_'):
            self._func_nh_ = \
                RectBivariateSpline(self.halos.tab_z, np.log(self.halos.tab_M),
                    self.halos.tab_dndm)
        return self._func_nh_

    @property
    def _tab_MAR_at_Mmin(self):
        if not hasattr(self, '_tab_MAR_at_Mmin_'):
            self._tab_MAR_at_Mmin_ = \
                np.array([self.get_mar(self.halos.tab_z[i], self._tab_Mmin[i]) \
                    for i in range(self.halos.tab_z.size)])

        return self._tab_MAR_at_Mmin_
    
    def _memo_zM(self, name, func, kwargs):
        """Cache func(z, tab_M) per scalar z."""
        if set(kwargs) != {'z', 'Mh'} or np.ndim(kwargs['z']) != 0 \
           or kwargs['Mh'] is not self.halos.tab_M:
            return func(**kwargs)
    
        cache = self.__dict__.setdefault('_memo_zM_', {})
    
        key = (name, float(kwargs['z']))
    
        if key not in cache:
            val = np.array(func(**kwargs) * np.ones_like(self.halos.tab_M))
            val.flags.writeable = False     # catch any in-place mutation by callers
            cache[key] = val

        return cache[key]

    def _get_luminosity_density(self, Emin=None, Emax=None):
        """
        Compute the luminosity density in some bandpass for all redshifts.

        This is the most general way of computing the luminosity density as it
        takes into account all (existing) Mh- and z-dependent quantities.

        Returns
        -------
        Interpolant for luminosity density in units of erg / s / (comoving cm)**3.
        """

        if not hasattr(self, '_rho_L'):
            self._rho_L = {}

        # If we've already figured it out, just return
        _Emin = round(Emin, 1)
        _Emax = round(Emax, 1)
        if (_Emin, _Emax) in self._rho_L:
            return self._rho_L[(_Emin, _Emax)]

        # If nothing is supplied, compute the "full" luminosity density
        if (Emin is None) and (Emax is None):
            Emin = self.pf['pop_EminNorm']
            Emax = self.pf['pop_EmaxNorm']
        # Make sure we don't emit in bands...where we shouldn't be emitting
        elif (Emin is not None) and (Emax is not None):
            if (Emin > self.pf['pop_Emax']):
                self._rho_L[(Emin, Emax)] = lambda z: 0.0
                return self._rho_L[(Emin, Emax)]
            if (Emax < self.pf['pop_Emin']):
                self._rho_L[(Emin, Emax)] = lambda z: 0.0
                return self._rho_L[(Emin, Emax)]
        else:
            raise ValueError('help!')

        need_sam = False
        use_yield_per_sfr = True

        # For all halos. Reduce to a function of redshift only by passing
        # in the array of halo masses stored in 'halos' attribute.
        if Emax <= self.pf['pop_Emin_xray']:
            N_per_Msun = self.get_photons_per_Msun(Emin=Emin, Emax=Emax)

            # Also need energy per photon in this case
            erg_per_phot = self.src.erg_per_phot(Emin, Emax)

            # Get an array for fesc

            if Emin in [13.6, E_LL]:
                # Doesn't matter what Emax is
                fesc = lambda **kwargs: self.get_fesc_UV(**kwargs)
            elif (Emin, Emax) in [(10.2, 13.6), (E_LyA, E_LL)]:
                fesc = lambda **kwargs: self.get_fesc_LW(**kwargs)
            else:
                use_yield_per_sfr = False
                fesc = lambda **kwargs: 1.0
                #return None

            yield_per_sfr = lambda **kwargs: fesc(**kwargs) \
                * N_per_Msun * erg_per_phot

            # For de-bugging purposes
            #if not hasattr(self, '_yield_by_band'):
            #    self._yield_by_band = {}
            #    self._fesc_by_band = {}

            #if (Emin, Emax) not in self._yield_by_band:
            #    self._yield_by_band[(Emin, Emax)] = yield_per_sfr
            #    self._fesc_by_band[(Emin, Emax)] = fesc

        else:
            # X-rays separate because we never have lookup table.
            # could change in the future.

            try:
                if self.rad_yield.func_var not in ['z', 'Mh']:
                    need_sam = True
            except AttributeError:
                pass

            if need_sam:
                sam_data = self.histories
                sam_z = self.histories['z']
            else:
                pass

            yield_per_sfr = lambda **kwargs: self.get_radiative_yield(**kwargs) \
                * s_per_yr

        ##
        # Now that we have yield/SFR, go through and determine SFR over
        # entire halo population to determine full luminosity density.
        ok = ~self._tab_sfr_mask
        tab = np.zeros(self.halos.tab_z.size)
        for i, z in enumerate(self.halos.tab_z):
            if z > self.zform:
                continue

            # Must grab stuff vs. Mh and interpolate to self.halos.tab_M
            # They are guaranteed to have the same redshifts.
            if need_sam:

                kw = {'z': z, 'Mh': self.halos.tab_M}
                if self.is_sfe_constant:
                    for key in sam_data.keys():
                        if key == 'Mh':
                            continue

                        kw[key] = np.interp(self.halos.tab_M,
                            sam_data['Mh'][-1::-1], sam_data[key][-1::-1])
                else:
                    raise NotImplemented('help')

            else:
                kw = {'z': z, 'Mh': self.halos.tab_M}


            if use_yield_per_sfr:
                integrand = self.tab_sfr[i] * self.halos.tab_dndlnm[i] \
                    * self.tab_focc[i] * yield_per_sfr(**kw) * ok[i]
            else:
                print("is this ever called")
                # [erg/s]
                lum_v_Mh = self.get_lum(z, band=(Emin, Emax),
                    band_units='eV')

                integrand = lum_v_Mh * self.halos.tab_dndlnm[i] \
                    * self.tab_focc[i] * ok[i]


            _tot = np.zarr(integrand, x=np.log(self.halos.tab_M))
            _cumtot = cumulative_trapezoid(integrand, x=np.log(self.halos.tab_M),
                initial=0.0)

            _tmp = _tot - \
                np.interp(np.log(self._tab_Mmin[i]), np.log(self.halos.tab_M),
                    _cumtot)

            tab[i] = _tmp

        tab *= 1. / s_per_yr #/ cm_per_mpc**3

        self._rho_L[(_Emin, _Emax)] = interp1d(self.halos.tab_z, tab,
            kind=self.pf['pop_interp_sfrd'])

        return self._rho_L[(_Emin, _Emax)]

    #def rho_N(self, z, Emin, Emax):
    #    return self._get_photon_density(z, Emin, Emax)

    def _get_photon_density(self, z, Emin, Emax):
        """
        Compute the photon luminosity density in some bandpass at some redshift.

        Returns
        -------
        Luminosity density in units of photons / s / cMpc**3.
        """

        if not hasattr(self, '_rho_N'):
            self._rho_N = {}

        # If we've already figured it out, just return
        if (Emin, Emax) in self._rho_N:
            return self._rho_N[(Emin, Emax)](z)

        tab = np.ones_like(self.halos.tab_z)

        # For all halos
        N_per_Msun = self.get_photons_per_Msun(Emin=Emin, Emax=Emax)

        if abs(Emin - E_LL) < 0.1:
            fesc = self.get_fesc(z=z, Mh=self.halos.tab_M)
        elif (abs(Emin - E_LyA) < 0.1 and abs(Emax - E_LL) < 0.1):
            fesc = self.get_fesc_LW(z=z, Mh=self.halos.tab_M)
        else:
            raise NotImplementedError('help!')

        ok = ~self._tab_sfr_mask
        for i, z in enumerate(self.halos.tab_z):
            integrand = self.tab_sfr[i] * self.halos.tab_dndlnm[i] \
                * self.tab_focc[i] * N_per_Msun * fesc * ok[i]

            tot = np.zarr(integrand, x=np.log(self.halos.tab_M))
            cumtot = cumulative_trapezoid(integrand, x=np.log(self.halos.tab_M),
                initial=0.0)

            tab[i] = tot - \
                np.interp(np.log(self._tab_Mmin[i]), np.log(self.halos.tab_M), cumtot)

        tab *= 1. / s_per_yr #/ cm_per_mpc**3

        self._rho_N[(Emin, Emax)] = interp1d(self.halos.tab_z, tab,
            kind=self.pf['pop_interp_sfrd'])

        return self._rho_N[(Emin, Emax)](z)

    @property
    def _get_focc(self):
        if not hasattr(self, '_get_focc_'):
            raise AttributeError("Must set _get_focc_ by hand.")
        return self._get_focc_

    @_get_focc.setter
    def _get_focc(self, value):
        self._get_focc_ = value

    def get_focc(self, z, Mh):
        """
        Get occupation fraction.
        """

        if hasattr(self, '_get_focc_'):
            return self._memo_zM('focc', self._get_focc, dict(z=z, Mh=Mh))

        func = self._get_function('pop_focc')
        result = func(z=z, Mh=Mh)

        return result


    @property
    def _get_fsurv(self):
        if not hasattr(self, '_get_fsurv_'):
            raise AttributeError("Must set _get_fsurv by hand.")
        return self._get_fsurv_

    @_get_fsurv.setter
    def _get_fsurv(self, value):
        self._get_fsurv_ = value

    def get_fsurv(self, z, Mh):
        """
        Get survival fraction.
        """

        if hasattr(self, '_get_fsurv_'):
            return self._get_fsurv(z=z, Mh=Mh)

        func = self._get_function('pop_fsurv')
        result = func(z=z, Mh=Mh)
        return result

    def get_fshock(self, **kwargs):
        """
        Get survival fraction.
        """
        func = self._get_function('pop_fshock')
        result = func(**kwargs)
        return result

    def get_sfrd(self, z):
        """
        Compute star-formation rate density (SFRD) at redshift `z`.

        .. note :: We could speed this up someday if we only 
            need the SFRD at a few redshifts by not calling
            tab_sfrd_total, and re-organizing so we can compute
            one z at a time if we want.    
        """

        if not hasattr(self, '_func_sfrd'):
            func = interp1d(self.halos.tab_z, self.tab_sfrd_total,
                kind=self.pf['pop_interp_sfrd'])
        
            self._func_sfrd = func

        return self._func_sfrd(z)

    def get_freturn(self, t):
        """
        t in Myr. This is from Behroozi+ 2013.
        """
        return 0.05 * np.log(1. + t / 1.4)

    def get_smd(self, z, mass_return=False, single_z=False):
        """
        Compute stellar mass density (SMD) at redshift `z`.

        Returns
        -------
        Stellar mass density in Msun/cMpc^3.

        """

        if not hasattr(self, '_func_smd'):
            self._func_smd = {}

        if mass_return not in self._func_smd:
            if self.is_quiescent:
                assert self.pf['pop_sfr_model'] == 'smhm-func'
                Mh = self.halos.tab_M
                self._tab_smd = np.zeros_like(self.halos.tab_z)
                for i, _z in enumerate(self.halos.tab_z):
                    smhm = self.get_smhm(z=_z, Mh=Mh)
                    smhm = np.where((Mh >= self.get_Mmin(_z)) & (Mh <= self.get_Mmax(_z)), smhm, 0.)

                    if self.is_central_pop:
                        integ = smhm * self.halos.tab_M \
                            * self.halos.tab_dndlnm[i] * self.tab_focc[i]

                    else:
                        fsurv = self.tab_fsurv[i,:]
                        focc  = self.tab_focc[i,:]

                        #  Need to sum up all subhalos over central population
                        dndlnm_c = self.halos.tab_dndlnm[i,:]

                        #
                        dndlnm_sat = np.zeros_like(self.halos.tab_M)
                        for j, Msat in enumerate(self.halos.tab_M):

                            # Opposite of what we usually do. Integrating over
                            # central halo abundance at fixed subhalo mass.

                            # focc independent of central galaxy
                            dndlnm = dndlnm_c * self.halos.tab_dndlnm_sub[:,j] \
                                * focc[j] * fsurv[j]

                            dndlnm_sat[j] = np.trapezoid(dndlnm, dx=self.halos.dlnm)

                        integ = smhm * self.halos.tab_M * dndlnm_sat

                    self._tab_smd[i] = np.trapezoid(integ, dx=self.halos.dlnm)

            elif mass_return:
                tasc = self.halos.tab_t[-1::-1]
                zasc = self.halos.tab_z[-1::-1]

                if single_z:
                    iz = np.argmin(np.abs(z - zasc))
                    
                    smd_of_z = self.get_sfrd(zasc[0:iz]) \
                        * (1 - self.get_freturn(tasc[iz] - tasc[0:iz]))

                    return np.trapezoid(smd_of_z, x=tasc[0:iz] * 1e6)
                

                # `zasc` is redshift in ascending time order
                smd_ret = []
                for i, _t_ in enumerate(tasc):

                    # Re-compute integrand accounting for f_return
                    smd_of_z = [self.get_sfrd(zasc[k]) \
                        * (1 - self.get_freturn(tasc[i] - tasc[k])) \
                            for k, _z_ in enumerate(zasc[0:i])]

                    smd_ret.append(np.trapezoid(smd_of_z, x=tasc[0:i] * 1e6))

                self._tab_smd = np.array(smd_ret)[-1::-1]
            else:
                dtdz = np.array([self.cosm.dtdz(z) / s_per_yr \
                    for z in self.halos.tab_z])
                self._tab_smd = cumulative_trapezoid(self.tab_sfrd_total[-1::-1] * dtdz[-1::-1],
                    dx=np.abs(np.diff(self.halos.tab_z[-1::-1])), initial=0.)[-1::-1]

            #self._func_smd = interp1d(self.halos.tab_z, self._tab_smd,
            #    kind=self.pf['pop_interp_sfrd'], left=0, right=0)
            self._func_smd[mass_return] = \
                lambda zz: 10**np.interp(zz, self.halos.tab_z,
                    np.log10(self._tab_smd))

        return self._func_smd[mass_return](z)

    def get_mar(self, z, Mh):
        MAR = np.maximum(self.halos.get_mass_accretion_rate(z, Mh), 0.)
        eta = self.eta(z, Mh)
        return eta * MAR

    @property
    def eta(self):
        if not hasattr(self, '_eta'):
            if np.all(self._tab_eta == 1):
                self._eta = lambda z, Mh=None: 1.
            elif self._tab_eta.ndim == 1:
                self._eta = lambda z, Mh=None: np.interp(z, self.halos.tab_z, self._tab_eta)
            else:
                _eta = RectBivariateSpline(self.halos.tab_z,
                    np.log10(self.halos.tab_M), self._tab_eta)
                self._eta = lambda z, Mh: _eta(z, np.log10(Mh)).squeeze()

        return self._eta

    @property
    def _tab_eta(self):
        """
        Correction factor for MAR.
        """

        # Prepare to compute eta
        if not hasattr(self, '_tab_eta_'):

            if self.pf['pop_MAR_corr'] == 'integral':

                _rhs = np.zeros_like(self.halos.tab_z)
                _lhs = np.zeros_like(self.halos.tab_z)
                _tab_eta_ = np.ones_like(self.halos.tab_z)

                for i, z in enumerate(self.halos.tab_z):

                    # eta = rhs / lhs

                    Mmin = self._tab_Mmin[i]

                    # My Eq. 3
                    rhs = self.cosm.rho_cdm_z0 * self.dfcolldt(z)
                    rhs *= (s_per_yr / g_per_msun) * cm_per_mpc**3

                    # Accretion onto all halos (of mass M) at this redshift
                    # This is *matter*, not *baryons*
                    MAR = self.halos.tab_MAR[i]

                    # Find Mmin in self.halos.tab_M
                    j1 = np.argmin(np.abs(Mmin - self.halos.tab_M))
                    if Mmin > self.halos.tab_M[j1]:
                        j1 -= 1

                    integ = self.halos.tab_dndlnm[i] * MAR

                    p0 = simpson(integ[j1-1:], x=np.log(self.halos.tab_M)[j1-1:])
                    p1 = simpson(integ[j1:], x=np.log(self.halos.tab_M)[j1:])
                    p2 = simpson(integ[j1+1:], x=np.log(self.halos.tab_M)[j1+1:])
                    p3 = simpson(integ[j1+2:], x=np.log(self.halos.tab_M)[j1+2:])

                    interp = interp1d(np.log(self.halos.tab_M)[j1-1:j1+3], [p0,p1,p2,p3],
                        kind=self.pf['pop_interp_MAR'])

                    lhs = interp(np.log(Mmin))

                    _lhs[i] = lhs
                    _rhs[i] = rhs

                    _tab_eta_[i] = rhs / lhs

                # Re-shape to be (z, Mh)
                self._tab_eta_ = np.reshape(np.tile(_tab_eta_, self.halos.tab_M.size),
                    (self.halos.tab_z.size, self.halos.tab_M.size))

                ok = np.isfinite(self._tab_eta)
                self._tab_eta[~ok] = 0

            elif self.pf['pop_MAR_corr'] == 'slope':

                # In this case, we have the same shape as _tab_MAR
                self._tab_eta_ = np.ones_like(self.halos.tab_MAR)

                # Compute power-law slope as function of mass at all redshifts.
                # Prevent dramatic deviations from this slope, and instead
                # extrapolate from high-mass end downward.
                logM = np.log(self.halos.tab_M)
                logMAR = np.log(self.halos.tab_MAR)

                alpha = np.diff(logMAR, axis=1) / np.diff(logM)
                self._tab_alpha = alpha

                Ms = self.halos.tab_M.size - 1

                # Figure out where alpha < 0, use slope well above this
                # juncture to extrapolate.
                negative = np.zeros_like(self.halos.tab_z)
                for i in range(self.halos.tab_z.size):
                    huge = np.argwhere(alpha[i,:-5] > 2.)
                    if not np.any(huge):
                        continue

                    ilt0 = int(huge[-1,0])

                    # Extrapolate
                    _Msafe = min(self.halos.tab_M[ilt0] * 10, 1e13)
                    iM = np.argmin(np.abs(_Msafe - self.halos.tab_M))
                    Msafe = self.halos.tab_M[iM]

                    new = self.halos.tab_MAR[i,iM] \
                        * (self.halos.tab_M / Msafe)**alpha[i,iM]

                    # Only apply extrapolation at low mass
                    self._tab_eta_[i,0:iM] = \
                        new[0:iM] / self.halos.tab_MAR[i,0:iM]


            else:
                self._tab_eta_ = np.ones_like(self.halos.tab_dndm)

        return self._tab_eta_

    def get_ssfr_obs(self, z):
        Ms = self.get_mass(**kwargs)
        sfr = self.get_sfr(**kwargs)

        if not (self.is_biased_mass or self.is_biased_sfr):
            return sfr / Ms

        if 'Mh' in kwargs:
            assert np.allclose(kwargs['Mh'], self.halos.tab_M)

        offset = self.get_ssfr_sys(z=z)

        return 10**(np.log10(sfr / Ms) + offset)

    def get_ssfr_sys(self, **kwargs):
        """
        Return the log10(systematic offset) between observed and true specific
        star formation rates. This is uniquely determined by the combination
        of biases on stellar masses and star formation rates.
        """

        if not (self.is_biased_mass or self.is_biased_sfr):
            return 0.0

        if self.pf['pop_sys_method'] == 'b13':
            return self.pf['pop_sys_sfr_now'] \
                * np.exp(-(kwargs['z'] - 2)**2 / 2.)

        # General case
        dMst = self.get_mstell_sys(**kwargs)
        dsfr = self.get_sfr_sys(**kwargs)

        return dsfr - dMst

    def get_mstell_sys(self, **kwargs):
        """
        Return the log10(systematic offset) between observed and true stellar
        masses.
        """

        if not self.is_biased_mass:
            return 0.0

        a = 1. / (1. + kwargs['z'])

        return self.pf['pop_sys_mstell_now'] + self.pf['pop_sys_mstell_a'] * (1. - a)

    def get_mstell_obs(self, **kwargs):
        """
        Return the "observed" stellar mass for all galaxies vs. halo mass.

        The observed mass may be different from the true mass for
        empirically calibrated models, if we allowed for nuisance parameters
        that characterize potential errors in measured stellar masses. The
        offset itself can be retrieved via the `get_mstell_sys` method above.

        The error is defined as:

            error = log10 Observed mass - log10 True mass

        i.e., the true mass is the log10 Observed mass - this error.

        """

        Ms = self.get_mstell(**kwargs)

        if not self.is_biased_mass:
            return Ms

        #if 'Mh' in kwargs:
        #    assert np.allclose(kwargs['Mh'], self.halos.tab_M)

        offset = self.get_mstell_sys(**kwargs)

        return 10**(np.log10(Ms) + offset)

    def get_mstell(self, **kwargs):
        """
        Return stellar mass over all halo masses at z=`z`.
        """

        #Mh = self.halos.tab_M
        #if 'Mh' in kwargs:
        #    assert np.allclose(kwargs['Mh'], Mh)

        mstell = self.get_smhm(**kwargs) * kwargs['Mh']
        return mstell

    def get_sfr_sys(self, **kwargs):
        """
        Return the systematic error in observed star formation rates.

        The error is defined as:

            error = log10 Observed SFR - log10 True SFR

        i.e., the true SFR is the log10 Observed SFR - this error.

        """

        if not self.is_biased_sfr:
            return 0

        # B13 approach: add on top of mass systematic, which means
        # the `pop_sys_sfr_now` actually controls the sSFR.
        if self.pf['pop_sys_method'] == 'b13':
            return self.get_mstell_sys(**kwargs) \
                + self.pf['pop_sys_sfr_now'] * np.exp(-(kwargs['z'] - 2)**2 / 2.)
        else:
            a = 1. / (1. + kwargs['z'])
            return self.pf['pop_sys_sfr_now'] + self.pf['pop_sys_sfr_a'] * (1. - a)


    def get_sfr_obs(self, **kwargs):
        """
        Return the "observed" SFR for all galaxies vs. halo mass.

        The "observed" SFR may be different from the true SFR for
        empirically calibrated models, if we allowed for nuisance parameters
        that characterize potential errors in measured SFRs.
        """

        sfr = self.get_sfr(**kwargs)

        if not self.is_biased_sfr:
            return sfr

        offset = self.get_sfr_sys(**kwargs)

        Mh = kwargs.get('Mh')
        if (Mh is not None) and (Mh is not self.halos.tab_M):
            assert np.allclose(Mh, self.halos.tab_M)
        
        return 10**(np.log10(sfr) + offset)

    def get_ms_offset(self, **kwargs):
        linkee = getattr(self, '_sfr_linkee', None)
        if (linkee is not None) and linkee.is_quiescent:
            return linkee.get_ms_offset(**kwargs)

        if 'Mh' in kwargs:
            ones = np.ones_like(kwargs['Mh'])
        else:
            ones = 1

        if self.is_star_forming:
            return ones
        
        if self.pf['pop_ms_offset'] is None:
            if self.is_quiescent and self.pf['pop_sfr_below_ms'] is not None:
                # Eventually deprecate this
                factor = ones \
                    / self.pf['pop_sfr_below_ms']
            else:
                factor = ones

            return factor

        func = self._get_function('pop_ms_offset')
        return func(**kwargs)

    def get_sfr(self, **kwargs):
        """
        Get star formation rate at redshift `z` in a halo of mass `Mh`,
        both supplied as keyword arguments.

        Parameters
        ----------
        z : int, float
            Redshift of interest.
        Mh : optional float, np.ndarray
            Halo masses [Msun]. If not suplied, we'll look to see if user
            supplied halo catalog of the form (M, x, y, z) in `pop_halos`.
            Otherwise, will default to `self.halos.tab_M`.

        P.S. When you plot this, don't freak out if the slope changes at Mmin.
        It's because all masses below this (and above Mmax) are just set to
        zero, so it looks like a slope change for line plots since it's
        trying to connect to a point at SFR=Mh=0.

        """

        if hasattr(self, '_get_sfr'):
            linkee = getattr(self, '_sfr_linkee', None)
            if (linkee is not None) and linkee.is_quiescent:
                # Linked pop has already applied its own MS offset; don't
                # apply a second one (e.g., quiescent satellites -> centrals).
                factor = 1.
            else:
                factor = self.get_ms_offset(**kwargs)

            sfr = self._memo_zM('sfr', self._get_sfr, kwargs)

            return sfr * factor

        z = kwargs['z']

        if 'Mh' in kwargs:
            Mh = kwargs['Mh']
        else:
            Mh = None

        # User may have supplied a function for SFR(z, Mh) directly.
        if self.pf['pop_sfr'] is not None:
            func = self._get_function('pop_sfr')

            if Mh is None:
                Mh = self.halos.tab_M

            return func(z=z, Mh=Mh)

        if self.is_quiescent and self.pf['pop_sfr_below_ms'] is None:
            return np.zeros_like(Mh) if Mh is not None else \
                np.zeros_like(self.halos.tab_M)

        # If Mh is None, it triggers use of tab_sfr, which spans all
        # halo masses in self.halos.tab_M

        # User may have supplied halo catalog, in which case we'll interpolate
        # onto self.halos.tab_M momentarily.
        if Mh is None:
            k = np.argmin(np.abs(z - self.halos.tab_z))
            if abs(z - self.halos.tab_z[k]) < ztol:
                return self.tab_sfr[k] #* ~self._tab_sfr_mask[k]
            else:
                Mh = self.halos.tab_M

        # Create interpolant to be self-consistent
        # with _tab_sfr. Note that this is slower than it needs to be
        # in cases where we just want to know the SFR at a few redshifts
        # and/or halo masses. But, we're rarely doing such things.
        if not hasattr(self, '_spline_sfr'):
            log10sfr = np.log10(self.tab_sfr)# * ~self._tab_sfr_mask)
            # Filter zeros since we're going log10
            log10sfr[np.isinf(log10sfr)] = -90.
            log10sfr[np.isnan(log10sfr)] = -90.

            _spline_sfr = RectBivariateSpline(self.halos.tab_z,
                np.log10(self.halos.tab_M), 10**log10sfr)

            #func = lambda z, log10M: 10**_spline_sfr(z, log10M).squeeze()

            def func(zz, log10M):
                sfr = _spline_sfr(zz, log10M).squeeze()

                M = 10**log10M

                # Check for ndim == 0 is for fringe case where
                # there's a single halo.
                if type(sfr) == np.ndarray:

                    if sfr.ndim == 0:
                        sfr = np.array([float(sfr)])

                    sfr[M < self.Mmin(zz)] = 0.0
                    sfr[M > self.get_Mmax(zz)] = 0.0
                else:
                    if M < self.Mmin(z):
                        return 0.0
                    if M > self.get_Mmax(z):
                        return 0.0

                return sfr

            self._spline_sfr = func


        # Actually evaluate SFR
        sfr = self._spline_sfr(z, np.log10(Mh))

        if self.is_quiescent and self.pf['pop_sfr_below_ms'] is not None:
            print(f'Rescaling sfr!')
            sfr *= self.pf['pop_sfr_below_ms']

        return sfr

        #return self.cosm.fbar_over_fcdm * self.get_MAR(z, Mh) * self.eta(z) \
        #    * self.SFE(z=z, Mh=Mh)

    def get_zindex(self, z):
        """
        Get index such that user-supplied `z` will lie in range given by:
            (self.halos.tab_z[iz], self.halos.tab_z[iz+1])

        """

        tab_z = self.halos.tab_z
        if z < tab_z[0]:
            raise ValueError(f"z={z} < tabulated range! zmin={self.halos.tab_z.min():.4f}")
        if z > tab_z[-1]:
            raise ValueError(f"z={z} > tabulated range! zmax={self.halos.tab_z.max():.4f}")

        # Largest iz with tab_z[iz] <= z (same as nearest index, minus one
        # if z is below it), without scanning the whole grid.
        return int(np.searchsorted(tab_z, z, side='right')) - 1
    
    def _can_use_emissivity_multi(self):
        """
        Can `get_tab_emissivity` use `_get_emissivity_multi`, i.e., compute
        the emissivity at all photon energies at once. Only for tabulated
        SEDs without SFR scatter, which is what we use most.
        """
        return (not self.is_emissivity_scalable) \
            and (self.pf['pop_scatter_sfr'] == 0) \
            and (self.pf['pop_lum_tab'] is not None) \
            and self.pf['pop_star_formation'] \
            and (self.pf['pop_lum_func'] is None) \
            and (self.pf['pop_halos'] is None) \
            and (self.pf['pop_lum_per_sfr'] is None) \
            and (not self.pf['pop_lum_per_mass']) \
            and (self.is_central_pop or self.is_satellite_pop)

    def _get_lum_mono_multi(self, z, waves, bands=None):
        """
        Same as looping `get_lum(z, x=wave, units='Ang', units_out='erg/s/Hz',
        total_sat=True)` over all `waves` [Angstroms], but with halo
        properties, table look-ups, and transmission done once for all
        wavelengths. Only valid when `_can_use_emissivity_multi`, and for `z`
        on the halo redshift grid (as in get_emissivity).

        If `bands` (shape (waves.size, 2), rest-frame edges in Angstroms) is
        supplied, returns the band-averaged luminosity instead, i.e., the same
        as `get_lum(..., band=bands[j])` for each j.

        Returns array of shape (tab_M.size, waves.size).
        """
        units = 'Ang'
        tab_M = self.halos.tab_M
        iz = self.get_zindex(z)
        lum = np.zeros((tab_M.size, waves.size))

        ##
        # Enforce Emin and Emax (as in get_lum)
        if bands is None:
            x_eV = get_wave_or_equivalent(waves, units, 'eV')
            keep = ~np.logical_or(x_eV < self.pf['pop_Emin'],
                                  x_eV > self.pf['pop_Emax'])
        else:
            bands = np.asarray(bands, dtype=float)
            x_eV = get_wave_or_equivalent(bands, units, 'eV')
            keep = ~np.logical_or(np.all(x_eV < self.pf['pop_Emin'], axis=1),
                                  np.all(x_eV > self.pf['pop_Emax'], axis=1))
        
        if not np.any(keep):
            return lum

        ik = np.flatnonzero(keep)
        w = waves[keep]
        bk = None if bands is None else bands[keep]
        _b = (lambda i: None) if bands is None else (lambda i: bands[i])

        ##
        # As in _get_lum_stellar_pop (use_tabs=True)
        sfr = self.tab_sfr[iz,:]

        Lline = np.array([self._get_lum_lines_per_sfr(z, x=waves[i],
            band=_b(i), units=units, units_out='erg/s/Hz') for i in ik],
            dtype=float)
        Lh = sfr[:,None] * Lline[None,:]

        if self.pf['pop_lum_per_sfr_off_wave'] != 0:
            Ms_obs = self.get_mstell_obs(z=z, Mh=tab_M)
            if bands is None:
                Lh_c = self._get_lum_from_tab_multi(z, Ms_obs, waves=w,
                    units=units)
            else:
                Lh_c = self._get_lum_from_tab_multi(z, Ms_obs, bands=bk,
                    units=units)

            fesc = np.ones_like(Lh_c)
            for j, i in enumerate(ik):
                fesc[:,j] = self.get_fesc(z, Mh=tab_M, x=waves[i],
                    band=_b(i), units=units)

            Lh = Lh_c * fesc + Lh

        ok = np.logical_and(tab_M >= self.get_Mmin(z), tab_M < self.get_Mmax(z))
        Lh[~ok,:] = 0

        ##
        # Transmission (as in get_lum, which zeroes a wavelength if T == 0
        # for all halos).
        # (with bands, get_transmission is evaluated at the band centre).
        if bands is None:
            T = self._get_transmission_multi(z, waves=w, units=units,
                use_tabs=True) * np.ones_like(Lh)
        else:
            T = self._get_transmission_multi(z, bands=bk, units=units,
                use_tabs=True) * np.ones_like(Lh)
            
        allzero = np.all(T == 0, axis=0)
        Lh = Lh * T
        Lh[:,allzero] = 0

        ##
        # Satellites: sum over subhalos (as in get_lum_sat_tot, with no
        # selection window), for all wavelengths at once.
        if self.is_satellite_pop:
            focc = self.tab_focc[iz,:]
            fsurv = self.tab_fsurv[iz,:]
            ok_s = np.logical_and(tab_M >= self.get_Mmin(z),
                                  tab_M < self.get_Mmax(z))
            idx = np.flatnonzero(ok_s)
            if idx.size == 0:
                Lh = np.zeros_like(Lh)
            else:
                # get_lum_eff(z, Lh, fsel=None, moment=1), for 2-D Lh.
                okL = np.logical_and((tab_M >= self.get_Mmin(z))[:,None],
                    Lh > tiny_lum)
                Leff = np.where(okL, Lh, 0.) \
                    * np.exp(0.5 * self.pf['pop_scatter_sfh']**2)
                s = slice(idx[0], idx[-1] + 1)
                wt = self._get_trapz_w(np.log(tab_M[s])) * focc[s] * fsurv[s]
                Lh = self.halos.tab_dndlnm_sub[:,s] @ (Leff[s] * wt[:,None])

        ##
        # Band-integrated -> band-averaged (per Hz), last, as in get_lum.
        if bands is not None:
            Lh = Lh / get_dwave_or_equivalent(bk, units, 'erg/s/Hz')[:,0]

        lum[:,ik] = Lh

        return lum

    def _get_rhoL_tab_multi(self, iz, waves, bands=None):
        """
        Luminosity density [erg/s/Hz/cMpc^3] at halo redshift
        self.halos.tab_z[iz], for all `waves` [Angstroms] (band-averaged over
        `bands`, if supplied). These are the two terms (rhoL1, rhoL2)
        interpolated between in get_emissivity. Cached, since neighboring
        redshifts in get_tab_emissivity share them.
        """
        if not hasattr(self, '_cache_rhoL_multi'):
            self._cache_rhoL_multi = {}

        key = (int(iz), waves.size, hash(np.asarray(waves, dtype=float).tobytes()),
            None if bands is None else
            hash(np.ascontiguousarray(bands, dtype=float).tobytes()))
        if key in self._cache_rhoL_multi:
            return self._cache_rhoL_multi[key]

        z = self.halos.tab_z[iz]

        boost = 1. if self.is_satellite_pop \
            else np.exp(0.5 * self.pf['pop_scatter_sfh']**2)
        fo = 1. if self.is_satellite_pop else self.tab_focc[iz,:]

        L = self._get_lum_mono_multi(z, waves, bands=bands)
        ok = np.logical_and(self.halos.tab_M >= self.get_Mmin(z),
            self.halos.tab_M < self.get_Mmax(z))

        # Shape (waves, Mh) so the trapezoid sums run along contiguous memory,
        # same as the 1-D version in get_emissivity.
        integ = np.ascontiguousarray((L * (self.halos.tab_dndlnm[iz,:] * fo)[:,None]).T)
        rhoL = boost * np.trapezoid(integ[:,ok==1], dx=self.halos.dlnm, axis=-1)

        self._cache_rhoL_multi[key] = rhoL
        return rhoL

    def _get_emissivity_multi(self, z, waves, bands=None):
        """
        Same as looping `get_emissivity(z, x=wave, units='Ang',
        units_out='erg/s/Hz')` over all `waves` [Angstroms] (or, if `bands`
+        is supplied, `band=bands[j]`, i.e., band-averaged). Only valid when
        `_can_use_emissivity_multi`.

        Returns array of shape (waves.size,), in erg/s/Hz/cMpc^3.
        """
        waves = np.asarray(waves, dtype=float)

        on = self.on(z)
        if not np.any(on):
            return np.zeros(waves.size)

        iz = self.get_zindex(z)
        z1 = self.halos.tab_z[iz]
        z2 = self.halos.tab_z[iz+1]

        rhoL1 = self._get_rhoL_tab_multi(iz, waves, bands=bands)
        rhoL2 = self._get_rhoL_tab_multi(iz+1, waves, bands=bands)

        # Same special cases as get_emissivity, in the same order.
        both0 = (rhoL1 == 0) & (rhoL2 == 0)
        one0 = ((rhoL1 == 0) | (rhoL2 == 0)) & ~both0
        bothneg = (rhoL1 < 0) & (rhoL2 < 0) & ~both0 & ~one0
        oneneg = ((rhoL1 < 0) | (rhoL2 < 0)) & ~both0 & ~one0 & ~bothneg
        regular = ~(both0 | one0 | bothneg | oneneg)

        if np.any(bothneg):
            print(f"! PROBLEM: both emissivities < 0 at z={z}! Setting to 0.")
        if np.any(oneneg):
            print(f"! WARNING: We've got a negative emissivity at z={z}. Using positive one.")

        rhoL = np.zeros(waves.size)
        rhoL[one0] = 0.5 * np.maximum(rhoL1[one0], rhoL2[one0])
        rhoL[oneneg] = np.maximum(rhoL1[oneneg], rhoL2[oneneg])

        r1, r2 = rhoL1[regular], rhoL2[regular]
        log10rhoL = np.log10(r1) + (z - z1) * np.log10(r2 / r1) / (z2 - z1)
        rhoL[regular] = 10**log10rhoL

        return rhoL

    def get_emissivity(self, z, x=None, band=None, units='eV',
        units_out='erg/s/A'):
        """
        Compute the emissivity of this population as a function of redshift
        and rest-frame photon energy [eV].

        Parameters
        ----------
        z : int, float

        Returns
        -------
        Emissivity in units of erg / s / cMpc**3 [/ eV]

        """

        on = self.on(z)
        if not np.any(on):
            return z * on

        # Use GalaxyAggregate's Emissivity function
        if self.is_emissivity_scalable:
            # The advantage here is that the SFRD only has to be calculated
            # once, and the radiation field strength can just be determined
            # by scaling the SFRD.

            rhoL = super(GalaxyCohort, self).get_emissivity(z, x=x,
                band=band, units=units, units_out=units_out)

            if x is not None:
                return rhoL * self.src.get_spectrum(x, units=units) * on
            else:
                return rhoL * on
        else:
            iz = self.get_zindex(z)
            z1 = self.halos.tab_z[iz]
            z2 = self.halos.tab_z[iz+1]

            ##
            # Handle case with scatter separately.
            if self.pf['pop_scatter_sfr'] == 0:
                # Satellites: get_lum_sat_tot (total_sat=True) already applies
                # exp(sigma^2/2) per subhalo via get_lum_eff; don't apply it twice.
                boost = 1. if self.is_satellite_pop \
                    else np.exp(0.5 * self.pf['pop_scatter_sfh']**2)
                L1 = self.get_lum(z1, x=x, band=band, units=units,
                    units_out=units_out, total_sat=True)
                L2 = self.get_lum(z2, x=x, band=band, units=units,
                    units_out=units_out, total_sat=True)

                ok1 = np.logical_and(self.halos.tab_M >= self.get_Mmin(z1),
                    self.halos.tab_M < self.get_Mmax(z1))
                ok2 = np.logical_and(self.halos.tab_M >= self.get_Mmin(z2),
                    self.halos.tab_M < self.get_Mmax(z2))

                #integ1 = L1 * self.halos.tab_dndlnm[iz,:] \
                #    * self.tab_focc[iz,:]
                #integ2 = L2 * self.halos.tab_dndlnm[iz+1,:] \
                #    * self.tab_focc[iz+1,:]

                # Satellites: focc/fsurv already applied per subhalo in
                # get_lum_sat_tot (total_sat=True); don't apply again on Mcen.
                fo1 = 1. if self.is_satellite_pop else self.tab_focc[iz,:]
                fo2 = 1. if self.is_satellite_pop else self.tab_focc[iz+1,:]
                integ1 = L1 * self.halos.tab_dndlnm[iz,:] * fo1
                integ2 = L2 * self.halos.tab_dndlnm[iz+1,:] * fo2

                rhoL1 = boost * np.trapezoid(integ1[ok1==1], dx=self.halos.dlnm)
                rhoL2 = boost * np.trapezoid(integ2[ok2==1], dx=self.halos.dlnm)

            else:
                assert units_out.lower().startswith('erg/s/hz'), \
                    "Sorry: only how to do this with erg/s/hz units right now."

                ##
                # Just use get_lf.
                # This is forced to be in units of 'erg/s/Hz' internally.
                # The `use_logL=False` setting means the LF returned 
                # will be dn/dL, and the `bins` will 
                # be L (as opposed to dn/dlog10L and log10L, with `use_logL=True`)
                bins1, phi1 = self.get_lf(z1, x=x, use_mags=False, units=units,
                    use_logL=False, band=band)
                
                # kwargs used in get_number_counts
                #mags, phi = self.get_lf(z, bins, x=_x_,
                #units=units, window=_w_, band=_band,
                #use_mags=True, absolute=absolute, cam=cam, filters=filters,
                #dlam=dlam, selection_criteria=selection_criteria)
                
                if np.all(phi1[phi1.mask==0] == 0):
                    rhoL1 = 0
                else:
                    # One factor of bins1 to get integrated luminosity, one from integrating over logL
                    rhoL1 = np.trapezoid(phi1 * bins1**2, x=np.log(bins1))

                if z == z1:
                    return rhoL1

                bins2, phi2 = self.get_lf(z2, x=x, use_mags=False, units=units,
                    use_logL=False, band=band)

                if np.all(phi2[phi2.mask==0] == 0):
                    rhoL2 = 0
                else:
                    rhoL2 = np.trapezoid(phi2 * bins2**2, x=np.log(bins2))

                if z == z2:
                    return rhoL2
                
            ##
            # Don't try to interpolate if everybody's zero
            if rhoL1 == rhoL2 == 0:
                return 0

            # If somebody's still positive, take half.
            if (rhoL1 == 0) or (rhoL2 == 0):
                return 0.5 * max(rhoL1, rhoL2)

            if (rhoL1 < 0) and (rhoL2 < 0):
                print(f"! PROBLEM: both emissivities < 0 at z={z}! Setting to 0.")
                return 0.0

            if (rhoL1 < 0) or (rhoL2 < 0):
                print(f"! WARNING: We've got a negative emissivity at z={z}, band={band}. Using positive one.")
                return max(rhoL1, rhoL2)

            ##
            # Interpolate to input z
            log10rhoL = np.log10(rhoL1) \
                + (z - z1) * np.log10(rhoL2 / rhoL1) / (z2 - z1)

            # Need to be a little careful here.
            rhoL = 10**log10rhoL

            return rhoL

    def get_mass(self, z, Mh=None, kind='halo'):
        """
        Return the mass in some galaxy 'phase' for a given halo at redshift `z`.

        .. note :: By default, if Mh is not supplied we'll take it to be the
            halo masses at which the HMF is tabulated, self.halos.tab_M. In
            general, our halos are NOT at these masses, since they are evolved
            in time according to their MAR, SFE, etc. As a result, Mh=None
            necessarily results in interpolation of different galaxy masses
            onto the Mh values in self.halos.tab_M.

        Parameters
        ----------
        z : int, float
            Redshift
        Mh : int, float
            Halo mass [Msun]
        kind : str
            Phase of interest, e.g., 'stellar', 'metal', 'gas'.

        Returns
        -------
        Mass in Msun of desired galaxy phase.

        """
        zall, data = self.get_histories()
        iz = np.argmin(np.abs(z - zall))

        if kind in ['halo']:
            return data['Mh'][:,iz]

        if self.pf['pop_halos'] is not None:
            Mh, x, y, z = self.pf['pop_halos'](z=z).T
        elif Mh is None:
            Mh = self.halos.tab_M

        if kind in ['stellar', 'stars']:
            return np.interp(Mh, data['Mh'][:,iz], data['Ms'][:,iz])
        elif kind in ['stellar_cumulative', 'stars_cumulative']:
            return np.interp(Mh, data['Mh'][:,iz], data['Ms'][:,iz])
        elif kind in ['metal', 'metals']:
            return np.interp(Mh, data['Mh'][:,iz], data['MZ'][:,iz])
        elif kind in ['gas']:
            return np.interp(Mh, data['Mh'][:,iz], data['Mg'][:,iz])
        else:
            raise NotImplementedError('Unrecognized mass kind={}.'.format(kind))

    def get_smf(self, z, bins=None, units='dex', use_tabs=True):
        return self.get_mf(z, bins=bins, units=units, mass='stellar',
            use_tabs=use_tabs)

    def get_mf(self, z, bins=None, units='dex', mass='stellar', use_tabs=True):
        """
        Return stellar mass function, dn/dlog10(Mstell).

        Parameters
        ----------
        z : int, float
            Redshift.
        bins : list, np.ndarray
            Array of log10(stellar mass / Msun) centers.

        Returns
        -------
        Tuple containing (bin centers, stellar mass function).
        """

        if bins is None:
            bin = 0.1
            bin_c = np.arange(6., 13.+bin, bin)
        else:
            dx = np.diff(bins)
            assert np.allclose(np.diff(dx), 0)
            bin = dx[0]
            bin_c = bins

        bin_e = bin_c2e(bin_c)

        Mmin = self.get_Mmin(z)
        Mmax = self.get_Mmax(z)

        ok = np.logical_and(self.halos.tab_M > Mmin,
                            self.halos.tab_M < Mmax)

        ##
        # Can access directly for SMHM-based parameterization.
        if self.is_user_smhm:
            iz = np.argmin(np.abs(z - self.halos.tab_z))

            logMh = np.log10(self.halos.tab_M)
            logMh_e = bin_c2e(logMh)

            if mass == 'stellar':

                if use_tabs:
                    fstar = self.tab_fstar[iz,:] if hasattr(self, '_tab_fstar_') \
                        else self._memo_zM(
                            'fstar', 
                            self.get_sfe, 
                            dict(z=self.halos.tab_z[iz], Mh=self.halos.tab_M)
                            )
                else:
                    fstar = self.get_sfe(z=z, Mh=self.halos.tab_M)

                Ms_c = fstar * self.halos.tab_M
                logMc = np.log10(Ms_c)

                fstar_e = self.get_sfe(z=z, Mh=10**logMh_e)
                Ms_e = fstar_e * 10**logMh_e
                logMs_e = np.log10(Ms_e)

                dlog10mdlog10M = np.diff(logMh_e) / np.diff(logMs_e)

            elif mass == 'gas':
                Mg_c = self.get_gas_mass(z=z, Mh=self.halos.tab_M)
                Mg_e = self.get_gas_mass(z=z, Mh=10**logMh_e)

                dlog10mdlog10M = np.diff(logMh_e) / np.diff(np.log10(Mg_e))

                logMc = np.log10(Mg_c)
            else:
                raise NotImplementedError('help')

            # Get central abundance
            dndlnm = self.halos.tab_dndlnm[iz,:]

            # Centrals are relatively easy, just be careful about scatter 
            if self.is_central_pop:
                if use_tabs:
                    focc = self.tab_focc[iz,:] if hasattr(self, '_tab_focc_') \
                        else self._memo_zM(
                            'focc', self.get_focc, 
                            dict(z=self.halos.tab_z[iz], Mh=self.halos.tab_M)
                        )
                    dndlnm = dndlnm * focc
                else:
                    dndlnm = dndlnm * self.get_focc(z=z, Mh=self.halos.tab_M)

                ##
                # More complicated if we have scatter
                if (self.pf['pop_scatter_sfh'] > 0) or \
                   (self.pf['pop_scatter_smhm'] > 0):

                    if (self.pf['pop_scatter_sfh'] > 0):
                        sigma = self.pf['pop_scatter_sfh']
                    else:
                        sigma = self.pf['pop_scatter_smhm']

                    mu = np.log(Ms_c[ok==1])

                    # This is dn/dln(Mstell): rows are halos in [Mmin, Mmax]
                    # (mean ln stellar mass mu), columns are the requested
                    # stellar masses, so no interpolation is needed after.
                    pdf = lognormal(bin_c[None,:] * np.log(10.), mu[:,None],
                        sigma)
                    
                    # The PDF is per ln(Mstell); multiply by ln(10) so the
                    # result is dn/dlog10(Mstell).
                    integrand = (dndlnm[ok==1,None] * np.log(10.)) \
                        * dlog10mdlog10M[ok==1,None] * pdf
                    
                    # Integrate over halo mass (or <M_stell>) axis; phi_tot
                    # is already evaluated at bin_c.
                    phi_tot = np.trapezoid(integrand, x=mu, axis=0)

                    # Only guard against underflow to exactly 0 (which
                    # would make log10(phi) = -inf downstream).
                    return bin_c, np.where(phi_tot > 0, phi_tot, tiny_phi)
                    
                else:
                    pdf = 1
                    sigma = 0
            ##
            # Extra step if we're dealing with satellites
            else:
                if use_tabs:
                    fsurv = self.tab_fsurv[iz,:]
                    #focc  = self.tab_focc[iz,:]
                    focc = self.tab_focc[iz,:] if hasattr(self, '_tab_focc_') \
                        else self._memo_zM(
                            'focc', self.get_focc, 
                            dict(z=self.halos.tab_z[iz], Mh=self.halos.tab_M)
                        )

                else:
                    fsurv = self.get_fsurv(z=z, Mh=self.halos.tab_M)
                    if type(fsurv) in numeric_types:
                        fsurv = np.ones_like(self.halos.tab_M) * fsurv

                    focc = self.get_focc(z=z, Mh=self.halos.tab_M)

                #  Need to sum up all subhalos over central population
                #dndlog10m_c = self.halos.tab_dndlnm[iz,:] #* np.log(10.)

                if (self.pf['pop_scatter_sfh'] > 0) or \
                   (self.pf['pop_scatter_smhm'] > 0):

                    if (self.pf['pop_scatter_sfh'] > 0):
                        sigma = self.pf['pop_scatter_sfh']
                    else:
                        sigma = self.pf['pop_scatter_smhm']

                    # Ms_c is really Ms_sat if we're a satellite pop.
                    mu = np.log(Ms_c[ok==1])
                    
                    # Rows: subhalos in [Mmin, Mmax]; columns: requested
                    # stellar masses (see note in central branch).
                    pdf = lognormal(bin_c[None,:] * np.log(10.), mu[:,None],
                        sigma)
                else:
                    sigma = 0
                    pdf = 1.

                # First, get the total number of satellites as a function
                # of subhalo mass
                # Opposite of what we usually do. Integrating over central
                # halo abundance at fixed subhalo mass, for all subhalo
                # masses at once. focc and fsurv depend only on the
                # subhalo mass, so they come outside the integral.
                # Recall that dndlnm_sub dims are (central mass, sat mass)
                # Integrating over central HMF, still dn/dlnm here hence
                # use of `dx`. Leaves dn_sat/dlog10Mstell
                n_sub = np.trapezoid(dndlnm[ok==1,None]
                    * self.halos.tab_dndlnm_sub[ok==1,:],
                    dx=self.halos.dlnm, axis=0)

                in_range = np.logical_and(self.halos.tab_M >= Mmin,
                                          self.halos.tab_M <= Mmax)
                dndlnm_sat = np.where(in_range, focc * fsurv * n_sub, 0.)

                ##
                # OK, we now know the number of subhalos globally as a
                # function of subhalo mass
                if sigma > 0:
                    # Get integrand as dn/dlog10(Mstell)
                    integrand = (dndlnm_sat * np.log(10)) * dlog10mdlog10M
                    # Integrate over halo mass axis
                    phi_tot = np.trapezoid(integrand[ok==1,None] * pdf,
                        x=mu, axis=0)
                    return bin_c, np.where(phi_tot > 0, phi_tot, tiny_phi)
                else:
                    #
                    dndlnm = dndlnm_sat

            ##
            # Convert to [per mass unit] of our choosing.
            phi = (dndlnm * np.log(10.)) * dlog10mdlog10M

            if bins is not None:
                return bin_c, np.interp(bin_c, logMc[ok==1], phi[ok==1],
                    left=tiny_phi, right=tiny_phi)
            else:
                return logMc, phi

        ##
        # Otherwise, we integrate trajectories.
        zall, traj_all = self.get_histories()
        iz = np.argmin(np.abs(z - zall))
        Ms = traj_all['Ms'][:,iz]
        Mh = traj_all['Mh'][:,iz]
        nh = traj_all['nh'][:,iz]

        phi, _bins = np.histogram(Ms, bins=10**bin_e, weights=nh)

        if units == 'dex':
            # Convert to dex**-1 units
            phi /= bin
        else:
            raise NotImplemented('help')

        if bins is None:
            return 10**bin_c, phi
        else:
            return bins, phi

    def get_surface_density(self, z, maglim=None, dz=1., dtheta=1., x=1600.,
        units='Angstroms', window=1):
        """
        Get the cumulative surface density of galaxies in a given redshift chunk.

        Parameters
        ----------
        z : int, float
            Redshift of galaxy population.
        maglim : int, float
            Apparent AB magnitude defining cut.
        dz : int, float
            Thickness of redshift chunk.
        dtheta : int, float
            Angle of field of view. Default: 1 deg^2.

        Returns
        -------
        Observed magnitudes, then, projected surface density of galaxies in
        `dz` thick shell, in units of cumulative number of galaxies per
        square degree. Will return as function of apparent AB magnitude, or
        if `maglim` is supplied, just the number density brighter than that
        cut.

        """

        # These are intrinsic (i.e., not dust-corrected) absolute magnitudes
        bins = np.arange(0, 40, 0.1)
        mags, phi = self.get_lf(z, bins, x=x, units=units, window=window,
            use_mags=True, absolute=False)

        # Compute the volume of the shell we're looking at
        vol = self.cosm.ProjectedVolume(z, angle=dtheta, dz=dz)

        Ngal = phi * vol

        # Cumulative surface density of galaxies *brighter than* Mobs
        # [and optionally brighter ]
        cgal = cumulative_trapezoid(Ngal, x=mags, initial=Ngal[0])

        if maglim is not None:
            return np.interp(maglim, mags, cgal)
        else:
            return mags, cgal

    def get_pdf_mstell(self, z, log10M=None, sigma=None):
        if not hasattr(self, '_cache_pdf_mstell'):
            self._cache_pdf_mstell = {}

        if z in self._cache_pdf_mstell.keys():
            return self._cache_pdf_mstell[z]

        if log10M is None:
            lnM = np.log(10**np.log10(self.get_mstell_obs(z=z, Mh=self.halos.tab_M)))
        else:
            lnM = np.log(10**log10M)

        if sigma is None:
            sigma = self.pf['pop_scatter_smhm']

        pdf = lognormal(lnM[None,:], lnM[:,None], sigma)

        self._cache_pdf_mstell[z] = pdf

        return pdf

    def get_main_sequence(self, z, bin=None, use_tabs=True, bins=None):
        """
        Return mean SFR of galaxies in log10(stellar mass / Msun) bin(s).
    
        This routine exists to handle the non-trivial case when we have scatter
        in SFR and/or Mstell in a given halo mass bin. It integrates over the
        PDF(s) of these quantities weighted by the abundance of galaxies in
        each bin.
    
        Parameters
        ----------
        z : int, float
            Redshift.
        bin : tuple, optional
            (lo, hi) edges of a single log10(Mstell) bin. Returns a scalar.
            Kept for backward compatibility.
        bins : array_like, optional
            Edges of many bins, shape (N, 2): bins[i] = (lo_i, hi_i).
            Returns an array of shape (N,). All per-redshift quantities
            (SFR, Mstell, focc, abundances) are computed once and shared
            across bins, which is much faster than N calls with `bin`.
        use_tabs : bool
            If True, read focc at the nearest tabulated redshift (as before).
    
        Returns
        -------
        Mean (observed) SFR [Msun/yr] in each (observed) stellar mass bin.
        Bins containing no galaxies return 0.
    
        """
    
        ##
        # Parse input: exactly one of `bin` or `bins`.
        if (bin is None) == (bins is None):
            raise ValueError("Provide exactly one of `bin` or `bins`.")
    
        if bins is None:
            return self.get_main_sequence(z, use_tabs=use_tabs,
                bins=np.atleast_2d(np.asarray(bin, dtype=float)))[0]
    
        bins = np.atleast_2d(np.asarray(bins, dtype=float))
        if (bins.ndim != 2) or (bins.shape[1] != 2):
            raise ValueError(f"`bins` must have shape (N, 2), got {bins.shape}.")
    
        lo, hi = bins[:,0], bins[:,1]
    
        ##
        # Per-redshift quantities: computed ONCE for all bins.
        iz = self.get_zindex(z)
        dndlnm = self.halos.tab_dndlnm[iz]
    
        Mh = self.halos.tab_M
        log10Mh = self.halos.tab_log10M
    
        # Mean relations (observed SFR and stellar mass vs. halo mass)
        sfr = self.get_sfr_obs(z=z, Mh=Mh)
        Ms = self.get_mstell_obs(z=z, Mh=Mh)
    
        # Occupation fraction.
        if use_tabs:
            if hasattr(self, '_tab_focc_'):
                focc = self.tab_focc[iz,:]
            else:
                focc = self.tab_focc[iz,:] if hasattr(self, '_tab_focc_') \
                else self._memo_zM(
                    'focc', self.get_focc, 
                    dict(z=self.halos.tab_z[iz], Mh=self.halos.tab_M)
                )
        else:
            # As before: raw focc at exact z (no clipping / Mmin, Mmax cuts)
            focc = self.get_focc(z=z, Mh=Mh) * np.ones_like(Mh)
    
        logMs = np.log(Ms)
        log10Ms = np.log10(Ms)
    
        # Scatter
        if self.pf['pop_scatter_sfh'] > 0:
            assert self.pf['pop_scatter_sfr'] == self.pf['pop_scatter_smhm'] == 0,\
                "SFH scatter OR (SFR and SMHM scatter) allowed, not both!"
            sigma_m = sigma_sfr = self.pf['pop_scatter_sfh']
        else:
            sigma_m = self.pf['pop_scatter_smhm']
            sigma_sfr = self.pf['pop_scatter_sfr']
    
        # No scatter: just read off the mean relation at bin centers.
        if sigma_m == sigma_sfr == 0:
            binc = 0.5 * (lo + hi)
            return np.interp(binc, log10Ms, sfr)
    
        log10Mmin = np.log10(self.get_Mmin(z))
        log10Mmax = np.log10(self.get_Mmax(z))
    
        # Halos included in the integrals (note: strict upper bound, as before)
        ok_m = np.logical_and(log10Mh >= log10Mmin, log10Mh < log10Mmax)
    
        ##
        # Fraction of halos at each Mh that land in each stellar mass bin,
        # assuming a log-normal PDF of Mstell at fixed Mh.
        # Layout is (N_bins, N_halos): integrals reduce over the last axis.
        # Agrees with the one-bin-at-a-time version to ~1e-15 (rounding).
        # Only halos in [Mmin, Mmax] (inclusive, as before), and skip elements
        # more than 5 sigma from the bin (they'd contribute ~0 anyway).
        in_range = (log10Mh >= log10Mmin) & (log10Mh <= log10Mmax)
        use = in_range[None,:] \
            & (log10Ms[None,:] >= (lo[:,None] - 5 * sigma_m)) \
            & (log10Ms[None,:] <= (hi[:,None] + 5 * sigma_m))
    
        with np.errstate(invalid='ignore', over='ignore'):
            x_hi = (np.log(10**hi)[:,None] - logMs[None,:]) / sigma_m / root2
            x_lo = (np.log(10**lo)[:,None] - logMs[None,:]) / sigma_m / root2
            f_in_bin = np.where(use, 0.5 * (erf(x_hi) - erf(x_lo)), 0.)
    
        # Mean SFR given the median relation and log-normal scatter in SFR.
        sfr_med = sfr * np.exp(0.5 * sigma_sfr**2)
    
        ##
        # Integrate over halo mass for all bins at once.
        f_ok = f_in_bin[:,ok_m==1]
        x = np.log(Mh[ok_m==1])
    
        # Number of galaxies in each bin
        ntot = np.trapezoid(f_ok * focc[ok_m==1] * dndlnm[ok_m==1], 
            x=x, axis=-1)
    
        # SFR-weighted
        num = np.trapezoid(sfr_med[ok_m==1] * f_ok * focc[ok_m==1] * dndlnm[ok_m==1],
            x=x, axis=-1)
    
        # Bins with no galaxies (very low or very high mass) return 0
        # rather than dividing by zero.
        mainseq = np.zeros_like(ntot)
        nz = ntot != 0
        mainseq[nz] = num[nz] / ntot[nz]
    
        return mainseq
    
    def get_sfr_mean(self, z, Mh):
        if (self.pf['pop_scatter_sfh'] > 0):
            sigma = self.pf['pop_scatter_sfh']
        elif (self.pf['pop_scatter_sfr'] > 0):
            sigma = self.pf['pop_scatter_sfr']
        else:
            sigma = 0

        return self.get_sfr(z=z, Mh=Mh) * np.exp(0.5 * sigma**2)

    def get_mstell_mean(self, z, Mh):
        if (self.pf['pop_scatter_sfh'] > 0):
            sigma = self.pf['pop_scatter_sfh']
        elif (self.pf['pop_scatter_smhm'] > 0):
            sigma = self.pf['pop_scatter_smhm']
        else:
            sigma = 0

        return self.get_smhm(z=z, Mh=Mh) * Mh * np.exp(0.5 * sigma**2)
    
    def get_number_counts_from_window(self, bins, cam_filt, zmin=0, zmax=10,
        selection_criteria=None, masking_criteria=None, volume_density=False):
        """
        Differential number counts in apparent-magnitude bins in the band
        `cam_filt` (e.g., 'sdss_z' or ((lo, hi), 'Angstrom'), observed frame).

        Each bin is treated as one more interval in the shared lognormal
        scatter variable, so the counting band, selection, and masking are
        combined exactly, in any combination of bands.

        .. note :: Counts are *bin-averaged*, i.e., N(bin) / dmag, rather
            than dN/dm evaluated at bin centers.

        Returns
        -------
        Counts per mag per deg^2 (volume_density=False), or the z-integrated
        number density per mag [cMpc^-3 x dz] (volume_density=True).
        """
        sel = {} if selection_criteria is None else dict(selection_criteria)
        msk = {} if masking_criteria is None else masking_criteria
        self._check_window_criteria(sel, msk)

        if not self.is_cataloged:
            return np.zeros(len(bins))

        edges = bin_c2e(bins)
        dmag = edges[1] - edges[0]

        zlo = max(zmin, self.zdead, self.pf['final_redshift'])
        zhi = min(zmax, self.zform)
        if 'z' in sel:
            zlo = max(zlo, sel['z'][0])
            zhi = min(zhi, sel['z'][1])

        # Keep one grid point past each end for integrate_with_subgrid_interp
        tab_z, tab_M = self.halos.tab_z, self.halos.tab_M
        izlo = max(np.searchsorted(tab_z, zlo) - 1, 0)
        izhi = min(np.searchsorted(tab_z, zhi) + 1, tab_z.size)

        counts = np.zeros(len(bins))
        fsel = np.zeros((tab_z.size, tab_M.size, 4))
        for b in range(len(bins)):
            fsel[...] = 0
            for iz in range(izlo, izhi):
                z = tab_z[iz]
                if z <= 0:
                    continue   # apparent magnitudes undefined at z = 0
                lum_hi = self.magsys.get_lum_from_mag_app(z, edges[b])
                lum_lo = self.magsys.get_lum_from_mag_app(z, edges[b+1])
                extra = self._get_lum_bounds(self._get_cut_lum(z, cam_filt),
                    lum_lo, lum_hi)
                fsel[iz] = self._get_window_z(z, sel, msk, extra=extra)
                bad = np.logical_or(tab_M > self.get_Mmax(z),
                                    tab_M < self.get_Mmin(z))
                fsel[iz,bad,:] = 0

            counts[b] = self.get_num_from_fsel(fsel, zbin=(zlo, zhi),
                volume_density=volume_density)

        return counts / dmag
    
    def get_number_counts(self, bins, zmin=0, zmax=10, x=1600., band=None,
        units='Angstroms', window=1, absolute=False, cam=None, filters=None,
        dlam=20, zbin=0.1, volume_density=False, selection_criteria=None):
        """
        Compute the *differential* surface density of galaxies.

        This is basically `get_surface_density` integrated over redshift
        but left in "per magnitude bin" units.

        Parameters
        ----------
        bins : np.ndarray
            Magnitude bins in which to report counts [AB].
        zmin :
        x : int, float
            If no `cam` or `filters` provided, this is the *observed*
            wavelength of interest (in `units`). By default, monochromatic,
            but user can supply a `window` as well.
        volume_density : bool
            If True, returned number density is per deg^2, if False, is in 
            per cMpc^3 units.

        Returns
        -------
        Number counts per mag per deg^2 (or cMpc^-3 if volume_density=True)
        in provided `bins`.

        """

        #assert units.lower().startswith('ang')

        dmag = np.diff(bins)

        assert np.allclose(np.diff(dmag), 0), \
            "Magnitude bins must be uniformly spaced!"
        dmag = dmag[0]

        # Make sure final bin edge lands on zmax
        # Number of bins; tolerate float rounding but not a non-integer count.
        nbins = (zmax - zmin) / zbin
        assert (round(nbins) >= 1) and np.isclose(nbins, round(nbins), rtol=0, atol=1e-6), \
            f"`zbin` must evenly divide (zmax - zmin)! (zmin={zmin}, zmax={zmax}, zbin={zbin})"
        zedges = np.linspace(zmin, zmax, round(nbins) + 1)
        dz = zedges[1] - zedges[0]
        
        zcen = bin_e2c(zedges)
        counts = np.zeros_like(bins)

        units_are_wave = units.lower() in wavelength_units

        for z in zcen:
            # Should deprecate this : x is always rest frame 
            # internally except this one particular application.
            # Should just use band.

            if (x is not None) and (cam is None) and (band is None):
                _x_ = x / (1. + z) if units_are_wave else x * (1. + z)
                _w_ = int(window / (1. + z)) if units_are_wave else int(window * (1. + z))
                if _w_ % 2 == 0:
                    _w_ += 1
                _band = None
            else:
                _w_ = None
                _x_ = None
                _band = tuple(np.array(band) / (1. + z) if units_are_wave \
                    else np.array(band) * (1. + z))

            # use get_band_rest_from_camfilt
            #x, band, units, cam, filt, mag_lo, mag_hi = \
            #    self.get_band_rest_from_camfilt(z, cam_filt, cut)

            mags, phi = self.get_lf(z, bins, x=_x_,
                units=units, units_out='erg/s/hz', window=_w_, band=_band, use_logL=0,
                use_mags=True, absolute=absolute, cam=cam, filters=filters,
                dlam=dlam, selection_criteria=selection_criteria)

            if np.all(np.isinf(phi)):
                continue
            
            if volume_density:
                vol = 1.
            else:    
                vol = self.cosm.ProjectedVolume(z, angle=1., dz=dz)

            ##
            # Increment counts
            counts += phi * vol

        # get_lf already has the mag^-1 units! No need to divide by dmag
        return counts

    @property
    def is_uvlf_parametric(self):
        if not hasattr(self, '_is_uvlf_parametric'):
            self._is_uvlf_parametric = self.pf['pop_uvlf'] is not None
        return self._is_uvlf_parametric

    def _get_lf_mags_at_bins(self, z, bins, x=1600., band=None, use_tabs=True,
        units='Angstroms', window=1, absolute=True, cam=None, filters=None,
        dlam=20):
        """
        LF dn/dM at the requested magnitudes, computed directly (no fine
        luminosity grid, no interpolation onto `bins`).
        """
        bins = np.asarray(bins, dtype=float)
        bins_abs = bins if absolute else self.get_mags_abs(z, bins)

        # Luminosities at the requested magnitudes, in ascending order
        # (as _get_lf_lum requires).
        L = self.magsys.get_lum_from_mag_abs(bins_abs)
        order = np.argsort(L)

        lum, phi_of_L = self._get_lf_lum(z, larr=L[order], x=x, units=units,
            units_out='erg/s/hz', band=band, window=window, use_tabs=use_tabs,
            cam=cam, filters=filters, dlam=dlam)

        # No sources at all: _get_lf_lum returns its own (masked) grid.
        if np.size(lum) != L.size:
            return bins, np.zeros_like(bins)

        # dn/dlnL -> dn/dM, exactly: M = -2.5 log10 L + const.
        phi = np.ma.filled(phi_of_L, 0.) * 0.4 * np.log(10.)

        # Floor bins the model can't reach (lognormal tail underflow) at
        # tiny_phi, so log10(phi) stays finite in fits. If no bin is above
        # tiny_phi, return zeros (callers treat an all-zero LF specially).
        if np.any(phi > tiny_phi):
            phi = np.where(phi > tiny_phi, phi, tiny_phi)
        else:
            phi = np.zeros_like(phi)

        out = np.empty_like(phi)
        out[order] = phi
        return bins, out
    
    def _get_lf_mags(self, z, bins=None, x=1600., band=None, use_tabs=True,
        units='Angstroms', window=1, absolute=True, cam=None, filters=None,
        dlam=20, mag_cen=None, selection_criteria=None):

        if self.is_uvlf_parametric:
            assert absolute
            func = self._get_function('pop_uvlf')
            return bins, func(z=z, MUV=bins)
        
        # Fast path: evaluate the LF directly at the requested magnitudes.
        has_scatter = (self.pf['pop_scatter_sfh'] > 0) \
            or (self.pf['pop_scatter_sfr'] > 0)
        if (bins is not None) and (mag_cen is None) \
            and has_scatter and (selection_criteria is None):
            return self._get_lf_mags_at_bins(z, bins, x=x, band=band,
                use_tabs=use_tabs, units=units, window=window,
                absolute=absolute, cam=cam, filters=filters, dlam=dlam)

        ##
        # Otherwise, standard approach.
        ##

        Lh, phi_of_L = self._get_lf_lum(z,
            x=x, units=units, units_out='erg/s/hz', band=band, window=window,
            use_tabs=use_tabs, cam=cam, filters=filters, dlam=dlam,
            mag_cen=mag_cen, selection_criteria=selection_criteria)
                        
        MAB = self.magsys.get_mag_abs_from_lum(Lh)

        phi_of_M = phi_of_L[1:] * np.abs(np.diff(np.log(Lh)) / np.diff(MAB))
        
        x_phi = MAB[1:]
        phi = phi_of_M

        ok = np.logical_and(np.array(phi.mask == False, dtype=bool), 
                            np.array(phi > tiny_phi, dtype=bool))
        
        ok = np.logical_and(ok, Lh[1:] > tiny_lum)
        
        if (ok.sum() == 0) or np.all(phi.mask == True):
            return bins, np.zeros_like(bins)

        # Potentially grab absolute magnitudes if `bins` is apparent.
        if not absolute:
            bins_abs = self.get_mags_abs(z, bins)
        else:
            bins_abs = bins

        ##
        # Need to pre-process LF to handle potential double-valued-ness.
        # Note that there are real reasons this can happen, e.g., complex
        # Mh-dependencies in dust. However, small numerical issues can 
        # masquerade as double-valuedness, so we need to be careful. A 
        # previous implementation aimed at dealing with this problem 
        # was sometimes fooled. 

        # We flip here since luminosities are in ascending order (via Mh)
        # so magnitudes will naturally be in descending order.
        xx, yy = x_phi[ok==1][-1::-1], phi[ok==1][-1::-1]

        dx = np.diff(xx)

        # If no doublevaluedness, we're done.
        if np.all(dx > 0):
            phi_of_x = np.interp(bins_abs, xx, yy, left=0, right=0)
        # Otherwise, we have some pre-processing to do
        else:
            # This occasionally still happens in the scatter=0 limit
            # for halos so massive they don't matter.
            
            _x_, _dx_ = split_by_sign(xx, dx)
            _y_, _dx_ = split_by_sign(yy, dx)
            nchunks = len(_x_)

            phi_of_x = np.zeros_like(bins_abs)

            for i in range(nchunks):
                if np.all(_dx_[i] > 0):
                    
                    tmp = 10**np.interp(bins_abs, _x_[i], np.log10(_y_[i]), 
                        left=-np.inf, right=-np.inf)
                else:               
                    tmp = 10**np.interp(bins_abs, _x_[i][-1::-1], np.log10(_y_[i][-1::-1]), 
                        left=-np.inf, right=-np.inf)
                
                phi_of_x += tmp

        return bins, phi_of_x

    def get_uvlf(self, z, bins, use_mags=True, wave=1600., window=1.,
        absolute=True):
        return self.get_lf(z, bins, use_mags=use_mags, wave=wave,
            window=window, absolute=absolute)

    def get_lf(self, z, bins=None, use_tabs=True, window=1.,
        use_mags=True, use_logL=True, x=1600., units='Angstrom', units_out='erg/s/hz', 
        absolute=True, raw=False, nebular_only=False, band=None, cam=None,
        filters=None, dlam=20, presets=None, mag_cen=None,
        selection_criteria=None):
        """
        Reconstructed luminosity function.

        ..note:: This is number density per [abcissa].

        Parameters
        ----------
        z : int, float
            Redshift. Will interpolate between values in halos.tab_z if
            necessary.
        bins : bool
            Bin (centers) at which to compute LF.
        use_mags : bool
            If True, will return luminosity function vs. AB magnitudes,
            otherwise will use luminosities. Assumes that the user-supplied
            `bins` are AB magnitudes as well.
        absolute : bool
            If True and use_mags==True, returns LF at absolute AB magnitudes,
            otherwise will use apparent mags.
        x : int, float
            Wavelength (or photon energy or w/e) of interest. Whether it's a
            wavelength or not is determined by `units` parameter, 'Angstroms'
            by default.
        window : int
            Can compute galaxy luminosities averaged over some `window`, often
            50-100 Angstroms

        Returns
        -------
        Number density in # cMpc^-3 mag^-1.

        """

        ##
        # Special treatment: user provided halo catalog
        if self.pf['pop_halos'] is not None:

            assert self.pf['pop_volume'] is not None

            if use_mags:
                _x_, x = self.get_mags(z=z, x=x, units=units, band=band, window=window,
                    absolute=absolute, raw=raw, nebular_only=nebular_only,
                    cam=cam, filters=filters, dlam=dlam,
                    presets=presets)
            else:
                x = self.get_lum(z=z, x=x, units=units, band=band, window=window,
                    raw=raw, nebular_only=nebular_only, units_out=units_out)

            phi, b_e = np.histogram(x, bins=bin_c2e(bins))
            return bins, phi / self.pf['pop_volume']
        
        ##
        # Standard treatment: just need to know if user wants mags or L
        if use_mags:
            # This is essentially calling _get_lf_lum under the hood
            # and converting to magnitudes.
            _x_, phi_of_x = self._get_lf_mags(z, bins=bins, x=x,
                use_tabs=use_tabs, units=units, band=band,
                window=window, absolute=absolute,
                cam=cam, filters=filters, dlam=dlam, mag_cen=mag_cen,
                selection_criteria=selection_criteria)
        else:
            # By default, we compute dn/dlnL.
            _lum_, dndlnL = self._get_lf_lum(z, x=x,
                use_tabs=use_tabs, 
                units=units, units_out=units_out,
                window=window, raw=raw, nebular_only=nebular_only, band=band,
                mag_cen=mag_cen, selection_criteria=selection_criteria)
                        
            # phi is dn/dlnL. Default is to return log10(L), but might need to convert to dn/dL
            # if user provides use_logL=False.
            # Recall dndlog10x = dndlnx / np.log(10.)
            if use_logL:
                _x_ = np.log10(_lum_)
                phi = dndlnL * np.log(10.)
            else:
                _x_ = _lum_
                dndL = dndlnL / _lum_
                phi = dndL
            
            ok = _x_.mask==0

            bins_was_None = False
            if bins is None:
                bins_was_None = True
                bins = _x_ 
            
            if not np.any(ok):
                if bins_was_None:
                    phi_of_x = tiny_phi * np.ones_like(_x_)
                    phi_of_x = np.ma.array(phi_of_x, mask=np.ones_like(_x_))
                else:
                    phi_of_x = tiny_phi * np.ones_like(bins)
                    phi_of_x = np.ma.array(phi_of_x, mask=np.ones_like(bins))
            
            elif bins_was_None:
                phi_of_x = np.ma.array(phi, mask=ok==0)
            else:
                xgt0 = np.logical_and(_x_ > 0, ok==1)
                phi_of_x = np.interp(bins, _x_[xgt0==1], phi[xgt0==1], 
                    left=0, right=0)
                phi_of_x = np.ma.array(phi_of_x)

        ##
        # Might need to apply dust correction if using empirical approach.
        if self.is_dusty and self.dust.is_irxb:
            # In this case, the modeled magnitudes are dust-uncorrected, i.e.,
            # reflective of the intrinsic luminosity of sources.
            # So, we need to compute the attenuation expected at our
            # observed magnitudes, `bins`.
            wave = get_ang_from_x(x, units=units)
            AUV = self.dust.get_attenuation(wave, MUV=bins, z=z)

            # Dust-reddened magnitudes
            Mdr = bins + AUV

            # Now we need to interpolate back onto given mag bins
            # to recover observed LF.
            phi_of_x = np.exp(np.interp(bins, Mdr, np.log(phi_of_x),
                left=-np.inf, right=-np.inf))

            assert absolute, "Need to generalize if absolute==False"

        ##
        # Done
        return bins, phi_of_x

    def get_uvlf(self, z, bins):
        """
        Wrapper around `get_lf` to return what people usually mean by
        the UVLF, i.e., rest-UV = 1600 Angstrom, absolute AB magnitudes.
        """
        return self.get_lf(z, bins, use_mags=True, x=1600, units='Angstroms',
            absolute=True)

    def get_bias(self, z, limit, wave=1600., cut_in_mass=False, absolute=False,
        cut_in_flux=False, intensity_weight=False):
        """
        Compute linear bias of galaxies brighter than (or more massive than)
        some cut-off.

        Parameters
        ----------
        z : int, float
            Redshift of interest.
        limit : int, float
            This parameter controls either the limiting magnitude or the
            limiting halo mass, depending on the value of `cut_in_mass`.
            By default, our approach is to use apparent magnitudes in order to
            connect to observations more explicitly. For example, `limit=26.5`
            is a Roman-like magnitude cut on the galaxy population.
        cut_in_mass : bool
            If True, then `limit` is assumed to be a halo mass in Msun.
        absolute : bool
            Whether `limit` magnitudes are absolute or apparent AB mags.
        cut_in_flux : bool
            Not currently implement. Might be useful for comparing with
            specroscopic surveys which often report sensitivities as a
            limiting line luminosity in [erg/s/cm^2].

        Returns
        -------

        """
        iz = np.argmin(np.abs(z - self.halos.tab_z))

        tab_M = self.halos.tab_M
        tab_b = self.halos.tab_bias[iz,:]
        tab_n = self.halos.tab_dndm[iz,:]
        tab_f = self.tab_focc[iz,:]

        if cut_in_flux:
            raise NotImplemented('help')
        elif cut_in_mass:
            if type(limit) in [list, tuple, np.ndarray]:
                lo, hi = limit
                ok = np.logical_and(tab_M >= lo, tab_M < hi)
            else:
                ok = tab_M >= limit
        else:
            _filt, mags = self.get_mags(z, x=wave, absolute=absolute)
            if type(limit) in [list, tuple, np.ndarray]:
                lo, hi = limit
                ok = np.logical_and(mags >= lo, mags < hi)
            else:
                ok = np.logical_and(mags < limit, np.isfinite(mags))

        # Can add weighting by luminosity
        if intensity_weight:
            L = self.get_lum(z, x=wave, units_out='erg/s/Hz')
        else:
            L = np.ones_like(tab_M)

        integ_top = tab_b[ok==1] * tab_n[ok==1] * tab_f[ok==1] * L[ok==1]
        integ_bot = tab_n[ok==1] * tab_f[ok==1] * L[ok==1]

        b = np.trapezoid(integ_top * tab_M[ok==1], x=np.log(tab_M[ok==1])) \
          / np.trapezoid(integ_bot * tab_M[ok==1], x=np.log(tab_M[ok==1]))

        return b

    def _cache_L(self, z, x, band, window, units, units_out, raw, nebular_only,
        age, include_dust_transmission, include_igm_transmission, total_sat,
        use_tabs):
        if not hasattr(self, '_cache_L_'):
            self._cache_L_ = {}

        kwtup = z, x, band, window, units, units_out, raw, nebular_only, age, \
            include_dust_transmission, include_igm_transmission, total_sat
        if kwtup in self._cache_L_:
            return self._cache_L_[kwtup]

        return None

    def _can_use_spec_tab(self, Mh, band, total_sat):
        """
        Can `get_spec` compute all wavelengths at once (via `_get_spec_tab`)?
        Only for the tabulated-SED case.
        """
        return (self.pf['pop_lum_tab'] is not None) \
            and self.pf['pop_star_formation'] \
            and (self.pf['pop_lum_func'] is None) \
            and (self.pf['pop_halos'] is None) \
            and (self.pf['pop_lum_per_sfr'] is None) \
            and (not self.pf['pop_lum_per_mass']) \
            and isinstance(Mh, np.ndarray) and (Mh.ndim == 1) \
            and isinstance(band, np.ndarray) and (band.ndim == 2) \
            and (self.is_central_pop or (not total_sat))
    
    def _get_spec_tab(self, z, waves, band, Mh, use_tabs=False,
        units_out='erg/s/Hz', include_dust_transmission=True,
        include_igm_transmission=True):
        """
        Same as looping `get_lum(z, band=band[i], Mh=Mh, ...)` over all
        `waves`, but with the halo-property, table, and transmission work
        done once for all wavelengths. Only valid when `_can_use_spec_tab`.

        Returns array of shape (Mh.size, waves.size).
        """
        units = 'Angstroms'
        tab_M = self.halos.tab_M
        nw = len(waves)
        lum = np.zeros((Mh.size, nw))

        ##
        # Enforce Emin and Emax (as in get_lum)
        x_eV = get_wave_or_equivalent(band, units, 'eV')
        keep = ~np.logical_or(np.all(x_eV < self.pf['pop_Emin'], axis=1),
                              np.all(x_eV > self.pf['pop_Emax'], axis=1))
        if not np.any(keep):
            return lum

        ik = np.flatnonzero(keep)
        bands = band[keep]

        ##
        # Halo properties needed at all wavelengths.
        if use_tabs:
            iz = self.get_zindex(z)
            sfr = self.tab_sfr[iz,:]
        else:
            sfr = self.get_sfr(z=z, Mh=tab_M)

        # Lines (scalar per wavelength, in erg/s/Hz/(Msun/yr)) These don't
        # depend on z, so cache them per wavelength grid.
        if not hasattr(self, '_lline_cache'):
            self._lline_cache = {}
        lkey = (units, np.asarray(band)[ik].tobytes())
        if lkey not in self._lline_cache:
            if self.pf['pop_lum_per_sfr_at_wave'] is None:
                self._lline_cache[lkey] = np.zeros(ik.size)
            else:
                self._lline_cache[lkey] = np.array([self._get_lum_lines_per_sfr(
                    z, x=waves[i],
                    band=band[i], units=units, units_out='erg/s/Hz') for i in ik],
                    dtype=float
                    )

        Lline = self._lline_cache[lkey]       
        Lh_l = sfr[:,None] * Lline[None,:]

        if self.pf['pop_lum_per_sfr_off_wave'] == 0:
            Lh = Lh_l * 1.
        else:
            Ms_obs = self.get_mstell_obs(z=z, Mh=tab_M)
            Lh_c = self._get_lum_from_tab_multi(z, Ms_obs, bands, units=units)

            fesc = np.ones_like(Lh_c)
            if self.pf['pop_fesc'] != 1:
                if not hasattr(self, '_fesc_bname_cache'):
                    self._fesc_bname_cache = {}
                key = (units, np.asarray(band)[ik].tobytes())
                if key not in self._fesc_bname_cache:
                    self._fesc_bname_cache[key] = np.array(
                        [self.src.get_band_name(x=waves[i], band=band[i],
                        units=units) for i in ik])
                
                bname = self._fesc_bname_cache[key]
                for name, func in (('LyC', self.get_fesc_UV),
                    ('LW', self.get_fesc_LW)):
                    sel = bname == name
                    if np.any(sel):
                        f = np.asarray(func(z, tab_M), dtype=float)
                        fesc[:,sel] = f[:,None] if f.ndim else f

            Lh = Lh_c * fesc + Lh_l

        dnu = get_dwave_or_equivalent(bands, units, units_out)
        if isinstance(dnu, np.ndarray):
            Lh = Lh / dnu[:,0][None,:]
        else:
            Lh = Lh / dnu

        ok = np.logical_and(tab_M >= self.get_Mmin(z), tab_M < self.get_Mmax(z))
        Lh[~ok,:] = 0

        ##
        # Transmission, shape (tab_M.size, num kept waves)
        T = self._get_transmission_multi(z, bands, units=units,
            use_tabs=use_tabs,
            include_dust_transmission=include_dust_transmission,
            include_igm_transmission=include_igm_transmission)
        T = T * np.ones_like(Lh)

        ##
        # Map onto `Mh`. Same as _get_lum_stellar_pop: log-interpolate over
        # halos with L > 0. If Mh is tab_M and L > 0 over a contiguous range
        # (the usual case), that's just Lh itself (to machine precision).
        same_M = (Mh.size == tab_M.size) and np.array_equal(Mh, tab_M)
        pos = Lh > 0
        cnt = pos.sum(axis=0)
        first = np.argmax(pos, axis=0)
        last = Lh.shape[0] - 1 - np.argmax(pos[::-1], axis=0)
        contig = np.logical_or(cnt == 0, last - first + 1 == cnt)

        if same_M:
            Lm = Lh.copy()
            Tm = T
        else:
            Lm = np.zeros((Mh.size, Lh.shape[1]))
            Tm = np.zeros((Mh.size, Lh.shape[1]))

        logM = np.log10(tab_M)
        logMh = np.log10(Mh)
        for j in range(Lh.shape[1]):
            if not same_M:
                Tm[:,j] = np.interp(logMh, logM, T[:,j])
            if same_M and contig[j]:
                continue
            if cnt[j] == 0:
                Lm[:,j] = 0
                continue
            p = pos[:,j]
            Lm[:,j] = 10**np.interp(logMh, logM[p], np.log10(Lh[p,j]),
                left=-np.inf, right=-np.inf)

        ##
        # Apply transmission (get_lum zeroes a wavelength if T == 0 everywhere)
        allzero = np.all(T == 0, axis=0)
        Lm = Lm * Tm
        Lm[:,allzero] = 0

        lum[:,ik] = Lm

        return lum

    def _get_lum_from_tab_multi(self, z, Ms, bands=None, units='Angstroms',
        waves=None):
        """
        Vectorized version of `_get_lum_from_tab` for many bands at once (or, if
        `waves` is supplied instead, many wavelengths) at once. Only uses the
        (at most two) table redshifts we need.

        Returns array of shape (Ms.size, len(bands)).
        """

        assert (bands is None) != (waves is None), \
            "Must provide one of `bands` or `waves`!"
        
        ltab = self.tab_lum # (redshift, mass, wave)
        ltab_z = self._tab_lum_z
        ltab_M = self._tab_lum_Ms # actually log10(stellar mass)
        ltab_w = self._tab_lum_waves

        if waves is None:
            _band = get_ang_from_x(bands, units=units)
            wave = np.mean(_band, axis=1)
        else:
            wave = np.atleast_1d(get_ang_from_x(waves, units=units))
        nb = wave.size

        # Bracket redshift range (same logic as _get_lum_from_tab)
        ilo = np.argmin(np.abs(z - ltab_z))
        if (ilo == 0) and (z < ltab_z[ilo]):
            rows = [0]
        elif ilo == len(ltab_z) - 1:
            rows = [len(ltab_z) - 1]
        else:
            if ltab_z[ilo] > z:
                ilo -= 1
            rows = [ilo, ilo+1]

        sub = ltab[rows]
        freqs = c * 1e8 / ltab_w

        # Nearest tabulated wavelength, same as np.argmin(np.abs(w - ltab_w))
        # in _get_lum_from_tab (ties go to the lower index), but via
        # searchsorted when ltab_w is sorted.
        def _nearest(w):
            if np.all(np.diff(ltab_w) > 0):
                hi_ = np.clip(np.searchsorted(ltab_w, w), 1, ltab_w.size-1)
                lo_ = hi_ - 1
                return np.where(np.abs(w - ltab_w[lo_]) <= np.abs(w - ltab_w[hi_]),
                    lo_, hi_)
            return np.argmin(np.abs(w[:,None] - ltab_w[None,:]), axis=1)
        
        lum = np.zeros((len(rows), ltab_M.size, nb))
        if waves is not None:
            lum[...] = sub[:,:,_nearest(wave)]
        else:
            iw1 = _nearest(np.min(_band, axis=1))
            iw2 = _nearest(np.max(_band, axis=1))

            # Trapezoid segments over the wavelength range spanned by all
            # bands (identical to those np.trapezoid forms), then sum
            # segments [iw1, iw2) for each band at once. reduceat sums each
            # band's segments directly, so narrow bands don't suffer the
            # cancellation a cumulative-sum difference would.
            w0 = iw1.min()
            w1 = iw2.max() + 1
            y = sub[:,:,w0:w1]
            d = np.diff(-freqs[w0:w1])
            segs = np.zeros(y.shape[:-1] + (w1 - w0,))
            segs[...,:-1] = d * (y[...,1:] + y[...,:-1]) / 2.0
            idx = np.empty(2 * nb, dtype=int)
            idx[0::2] = iw1 - w0
            idx[1::2] = iw2 - w0
            lum[...] = np.add.reduceat(segs, idx, axis=-1)[...,0::2]

            # Bands narrower than the table spacing (as in _get_lum_from_tab)
            same = iw1 == iw2
            if np.any(same):
                # Table is per Hz, so multiply by the band width in Hz.
                # (recall that _band is in Ang)
                lum[:,:,same] = sub[:,:,iw1[same]] * c * 1e8 \
                    *np.abs(1. / _band[same,0] - 1. / _band[same,1])

        # Interpolate in log10(Ms), reproducing np.interp(left=0, right=0)
        # for all bands at once.
        xq = np.log10(Ms)
        xp = ltab_M
        jj = np.clip(np.searchsorted(xp, xq, side='right') - 1, 0, xp.size-2)
        dx = (xq - xp[jj])[:,None]
        lo = xq < xp[0]
        hi = xq > xp[-1]
        at_end = xq == xp[-1]

        kl = []
        for r in range(len(rows)):
            fp = lum[r]
            slope = (fp[jj+1] - fp[jj]) / (xp[jj+1] - xp[jj])[:,None]
            k = slope * dx + fp[jj]
            k[at_end] = fp[-1]
            k[lo] = 0
            k[hi] = 0
            kl.append(k)

        if len(rows) == 1:
            kludge = kl[0]
        else:
            m = (kl[1] - kl[0]) / (ltab_z[ilo+1] - ltab_z[ilo])
            kludge = kl[0] + m * (z - ltab_z[ilo])

        out = np.logical_or(wave > ltab_w.max(), wave < ltab_w.min())
        kludge[:,out] = 0

        return kludge

    def _get_transmission_multi(self, z, bands=None, units='Angstroms',
        use_tabs=True, include_dust_transmission=True, waves=None,
        include_igm_transmission=True):
        """
        Same as `get_transmission` evaluated for each element of `bands` (or
        `waves`, if supplied instead), but computing galaxy properties
        (e.g., Av) only once.

        Returns array of shape (tab_M.size, len(bands)) [or broadcastable].
        """
        if waves is None:
            waves = np.mean(get_ang_from_x(bands, units=units), axis=1)
        else:
            waves = np.atleast_1d(get_ang_from_x(waves, units=units))

        owaves = waves * 1e-4 * (1. + z)

        if not (include_dust_transmission or include_igm_transmission):
            return np.ones((1, waves.size))

        if self.is_dusty and include_dust_transmission and (not self.dust.is_irxb):
            if self.pf['pop_dust_template'] is not None:
                if use_tabs:
                    iz = self.get_zindex(z)
                    Av = self.tab_Av[iz,:]
                else:
                    Ms = self.get_mstell(z=z, Mh=self.halos.tab_M)
                    sfr = self.get_sfr(z=z, Mh=self.halos.tab_M)
                    Av = self.get_Av(z=z, Ms=Ms, SFR=sfr, Mh=self.halos.tab_M)
                Sd = None
            elif self.pf['pop_dust_yield'] is not None:
                Av = None
                Sd = self.get_dust_surface_density(z, Mh=self.halos.tab_M)

            # C00 templates loop over wavelength internally anyway; for
            # anything else, loop here to be safe (e.g., template extensions).
            if self.dust.is_template and self.dust.method.startswith('C00'):
                Tdust = self.dust.get_transmission(waves, Av=Av, Sd=Sd, z=z)
            else:
                Tdust = np.array([self.dust.get_transmission(w,
                    Av=Av, Sd=Sd, z=z).squeeze() for w in waves]).T
            if Tdust.ndim == 1:
                Tdust = Tdust[None,:]
        else:
            Tdust = np.ones((1, waves.size))

        if include_igm_transmission:
            Tigm = self.igm.get_transmission(z, owaves)[None,:]
        else:
            Tigm = 1

        return Tdust * Tigm

    def get_spec(self, z, waves, Mh=None, use_tabs=False,
        band=None, window=1, units_out='erg/s/Hz', load=True, raw=False,
        nebular_only=False, include_dust_transmission=True,
        include_igm_transmission=True, total_sat=False):
        """
        Compute the rest-frame SED for all galaxies at given redshift.

        .. note :: Really just a wrapper around `get_lum`.

        Parameters
        ----------
        z : int, float
            Redshift of interest
        waves : np.ndarray
            Array of rest-wavelengths at which to generate SED [Angstroms].


        """

        if (self.pf['pop_sfr_model'] in ['smhm-func', 'sfr-func', 'sfe-func']) \
            or self.pf['pop_sfr_model'].startswith('link'):

            if Mh is None:
                Mh = self.halos.tab_M

            if band is None:
                band = [None] * len(waves)
                dlam = dfreq = np.ones_like(waves)
            else:
                assert band.shape[0] == len(waves)
                dlam = np.abs(np.diff(band, axis=1))
                dfreq = np.abs(np.diff(c * 1e8 / band, axis=1))
            
            # If we're using tabulated SEDs, we can do all the wavelengths
            # in one shot.
            if self._can_use_spec_tab(Mh, band, total_sat):
                return self._get_spec_tab(z, waves, band, Mh=Mh,
                    use_tabs=use_tabs, units_out=units_out,
                    include_dust_transmission=include_dust_transmission,
                    include_igm_transmission=include_igm_transmission)

            # Otherwise we've got a loop over waves
            lum = np.zeros((Mh.size, waves.size))
            for i, wave in enumerate(waves):
                lum[:,i] = self.get_lum(z, x=wave, units='Angstroms',
                    band=band[i], window=window, Mh=Mh, use_tabs=use_tabs,
                    units_out=units_out, load=False, raw=raw,
                    nebular_only=nebular_only,
                    include_dust_transmission=include_dust_transmission,
                    include_igm_transmission=include_igm_transmission,
                    total_sat=total_sat)

                # This is handled in get_lum now
                #if '/ang' in units_out.lower():
                #    lum[:,i] /= dlam[i]
                #else:
                #    lum[:,i] /= dfreq[i]

            return lum
        else:
            raise NotImplementedError('help')

    def get_spec_obs(self, z, waves=None, units_out='erg/s/Hz', Mh=None,
        window=1, band=None, include_dust_transmission=True, use_tabs=False,
        include_igm_transmission=True, total_sat=False):
        """
        Return the spectra of all objects in the observer frame at z=0.

        Parameters
        ----------
        z : int, float
            Redshift of interest.
        waves : np.ndarray
            Wavelengths at which to generate spectra [Angstroms].
        units_out : str
            Controls whether fluxes returned are per Angstrom or per Hz.

        Returns
        -------
        Tuple containing:
            (observed wavelengths [microns], observed fluxes [units_out])

        The fluxes array is (num galaxies, num wavelengths) in shape.

        """
        if waves is None:
            waves = self.src.tab_waves_c
            dwdn = self.src.tab_dwdn
        else:
            dwdn = waves**2 / (c * 1e8)

        spec = self.get_spec(z, waves=waves, units_out='erg/s/Hz',
            Mh=Mh, window=window, band=band, use_tabs=use_tabs,
            include_dust_transmission=include_dust_transmission,
            include_igm_transmission=include_igm_transmission,
            total_sat=total_sat)
        dL = self.cosm.get_luminosity_distance(z)

        # Flux at Earth in erg/s/cm^2/Hz
        f = spec / (4. * np.pi * dL**2)

        # Correct for redshifting and change in units.
        if 'hz' in units_out.lower():
            f *= (1. + z)
        else:
            f /= dwdn
            f /= (1. + z)

        owaves = waves * (1. + z) / 1e4

        return owaves, f

    @property
    def tab_sed(self):
        if not hasattr(self, '_tab_sed'):
            fn = self.pf['pop_sed_table']

            if os.path.exists(fn):
                with h5py.File(fn, 'r') as f:
                    waves = np.array(f[('waves')])
                    seds = np.array(f[('seds')])
                    z = np.array(f[('z')])
                    t = np.array(f[('t')])

                print(f"# Loaded {fn}.")
            else:
                seds = None

            seds[np.isinf(seds)] = 0

            self._tab_sed = seds

        return self._tab_sed

    def generate_sed_tables(self, use_pbar=True):
        """
        Generate a lookup table of SEDs for every halo at every redshift.
        """

        tab = self.tab_sed
        if tab is not None:
            return tab

        deg = 1
        tarr = self.halos.tab_t[::deg]
        zarr = self.halos.tab_z[::deg]
        Marr = self.halos.tab_M[::deg]
        waves = self.src.tab_waves_c

        tab = np.zeros((tarr.size, Marr.size, waves.size))

        if not os.path.exists('checkpoints'):
            os.mkdir('checkpoints')

        pb = ProgressBar(tarr.size * Marr.size, name='seds',
            use=self.pf['progress_bar'] and use_pbar)
        pb.start()

        for i, t in enumerate(tarr):
            z = zarr[i]

            if z > self.zform:
                continue
            if z < self.zdead:
                continue

            smhm = self.get_smhm(z=z, Mh=Marr)
            Ms = Marr * smhm
            sfr = self.get_sfr(z, Mh=Marr)

            #tau_prev = 1e3
            for j, Mh in enumerate(Marr):

                fn = f'checkpoints/z_{z:.4f}_log10M_{np.log10(Mh):.4f}.txt'

                k = i * len(Marr) + j
                pb.update(k)

                if k % size != rank:
                    continue

                if os.path.exists(fn):
                    spec = np.loadtxt(fn, unpack=True)
                    tab[i,j,:] = spec
                    continue

                # Actually, maybe not...well, this won't happen unless
                # a halo never forms stars.
                if sfr[j] == 0:
                    continue

                if (Mh > self.get_Mmax(z)) or (Mh < self.get_Mmin(z)):
                    continue

                #kw = self.src.get_kwargs(t, mass=Ms[j], sfr=sfr[j],
                #    tau_guess=tau_prev)

                #sfh = self.src.get_sfr(tasc[0:i], **kw)

                tab[i,j,:] = self.src.get_spec(z, t=t, mass=Ms[j],
                    sfr=sfr[j], waves=waves, use_pbar=False)

                np.savetxt(fn, tab[i,j,:].T)

                #if 'tau' in kw:
                #    tau_prev = min(1e3, kw['tau'])

        pb.finish()

        fn = 'sed_table.hdf5'
        with h5py.File(fn, 'w') as f:
            f.create_dataset('waves', data=waves)
            f.create_dataset('seds', data=tab)
            f.create_dataset('z', data=zarr)
            f.create_dataset('t', data=tarr)

            # Should save some parameters too.

        print(f"Wrote {fn}.")

        return tab

    @property
    def tab_sfh_kwargs(self):
        """
        Build a table of parameters that define the SFH of galaxies in halos
        with mass Mh at all z.
        """

        if not hasattr(self, '_tab_sfh_kwargs'):
            axes_names, axes_vals = self.src.get_sfh_axes()

            deg = self.src.pf['source_sfh_degrade']
            tarr = self.halos.tab_t[::deg]
            zarr = self.halos.tab_z[::deg]
            Marr = self.halos.tab_M[::deg]

            tab = -np.inf * np.ones((self.halos.tab_t[::deg].size,
                self.halos.tab_M[::deg].size, len(axes_names)))

            for i, t in enumerate(tarr):
                z = zarr[i]

                if z > self.zform:
                    continue
                if z < self.zdead:
                    continue

                smhm = self.get_smhm(z=z, Mh=Marr)
                Ms = Marr * smhm
                sfr = self.get_sfr(z, Mh=Marr)

                tau_prev = 1e3
                for j, Mh in enumerate(Marr):
                    if sfr[j] == 0:
                        continue

                    if (Mh > self.get_Mmax(z)) or (Mh < self.get_Mmin(z)):
                        continue

                    kw = self.src.get_kwargs(t, mass=Ms[j], sfr=sfr[j],
                        tau_guess=tau_prev)

                    if 'tau' in kw:
                        tau_prev = min(1e3, kw['tau'])

                    for k in range(len(axes_names)):
                        tab[i,j,k] = kw[axes_names[k]]

                        # Check that kwargs are within model grid space
                        ok = axes_vals[k].min() <= kw[axes_names[k]] \
                            <= axes_vals[k].max()

                        if ok:
                            continue

                        #print(f"# WARNING: for z={z}, Mh={Mh:.2e}:")
                        #print(f"#   SFH parameter {axes_names[k]}={kw[axes_names[k]]} outside grid.")

            self._tab_sfh_kwargs = tab

        return self._tab_sfh_kwargs

    @property
    def tab_sfh_kwargs_native(self):
        """
        Build a table of parameters that define the SFH of galaxies in halos
        with mass Mh at all z.
        """

        if not hasattr(self, '_tab_sfh_kwargs_native'):
            axes_names, axes_vals = self.src.get_sfh_axes()

            deg = self.src.pf['source_sfh_degrade']

            if deg in [1, None]:
                self._tab_sfh_kwargs_native = self.tab_sfh_kwargs
                return self._tab_sfh_kwargs_native

            tarr = self.halos.tab_t[::deg]
            Marr = self.halos.tab_M[::deg]

            self._tab_sfh_kwargs_native = np.zeros((self.halos.tab_t.size,
                self.halos.tab_M.size, len(axes_names)))

            tab = self.tab_sfh_kwargs
            tasc = tarr[-1::-1]
            tab_asc = tab[-1::-1,:,:]

            for k in range(len(axes_names)):

                xx, yy = np.meshgrid(tasc, Marr, indexing='ij')
                pts = np.column_stack((xx.ravel(), yy.ravel()))
                interp = LinearNDInterpolator(np.log10(pts),
                    np.log10(tab[:,:,k].ravel()))
                for j, t in enumerate(self.halos.tab_t):
                    self._tab_sfh_kwargs_native[j,:,k] = \
                        10**interp(np.log10(t), np.log10(self.halos.tab_M))

        return self._tab_sfh_kwargs_native

    def get_transmission(self, z, x, units='Angstroms', band=None,
        use_tabs=True,
        include_dust_transmission=True, include_igm_transmission=True):
        """
        Convenience routine that wraps self.dust.get_transmission and
        self.igm.get_transmission, and does all the galaxy-property-finding
        for us. For example, for dust transmission need to know dust surface
        density or Av; this routine fetches that first.
        """

        waves = get_ang_from_x(x if band is None else band, units=units)
        if band is not None:
            waves = np.mean(waves)

        owaves = waves * 1e-4 * (1. + z)

        if not (include_dust_transmission or include_igm_transmission):
            return np.ones_like(waves)

        if self.is_dusty and include_dust_transmission and (not self.dust.is_irxb):
            if self.pf['pop_dust_template'] is not None:
                if use_tabs:
                    iz = self.get_zindex(z)
                    smhm = self.tab_fstar[iz,:]
                    Ms = self.get_mstell(z=z, Mh=self.halos.tab_M)
                    sfr = self.get_sfr(z=z, Mh=self.halos.tab_M)
                    Av = self.tab_Av[iz,:]
                else:
                    Ms = self.get_mstell(z=z, Mh=self.halos.tab_M)
                    sfr = self.get_sfr(z=z, Mh=self.halos.tab_M)
                    Av = self.get_Av(z=z, Ms=Ms, SFR=sfr, Mh=self.halos.tab_M)

                #Av = self.get_Av(z=z, Ms=Ms)
                Sd = None
            elif self.pf['pop_dust_yield'] is not None:
                Av = None
                Sd = self.get_dust_surface_density(z, Mh=self.halos.tab_M)

            Tdust = self.dust.get_transmission(waves,
                Av=Av, Sd=Sd, z=z).squeeze()
        else:
            Tdust = np.ones_like(waves)

        if include_igm_transmission:
            Tigm = self.igm.get_transmission(z, owaves)
        else:
            Tigm = 1

        return Tdust * Tigm

    def get_lum_sat_tot(self, z, Lsat, use_tabs=True, selection_criteria=None):
        """
        Given the luminosity of satellites as a function of subhalo mass `Lsat`,
        with elements corresponding to self.halos.tab_M, compute the total
        luminosity of *centrals*, i.e., integrate over the subhalo MF for
        each central.
        """

        ##
        # Apply selection function
        ##
        # Selection window at this z (None -> no window).
        if (selection_criteria is None) or (not self.is_cataloged):
            fsel = None
        elif isinstance(selection_criteria, np.ndarray):
            fsel = self._get_fsel(selection_criteria, z=z)
        else:
            fsel = self.get_window(selection_criteria, z=z)

        # Occupation and survival vs. subhalo mass at this redshift.
        if use_tabs:
            iz = self.get_zindex(z)
            fsurv = self.tab_fsurv[iz,:]
            focc = self.tab_focc[iz,:]
        else:
            focc = self.get_focc(z=z, Mh=self.halos.tab_M)
            if type(focc) in numeric_types:
                focc = np.ones_like(self.halos.tab_M) * focc
            fsurv = self.get_fsurv(z=z, Mh=self.halos.tab_M)
            if type(fsurv) in numeric_types:
                fsurv = np.ones_like(self.halos.tab_M) * fsurv

        ok_s = np.logical_and(
            self.halos.tab_M >= self.get_Mmin(z),
            self.halos.tab_M < self.get_Mmax(z)
        )

        #
        Lsat = self.get_lum_eff(z, Lsat, fsel)

        # Integrate over subhalo mass dimension. Written as a matrix-vector
        # product (trapezoid weights folded into the vector) rather than
        # integrating a 2-D (Mh_cen, Mh_sat) array.
        # ok_s is a contiguous mass range, so use a slice (a view) rather
        # than a boolean index (which copies the (Mh_cen, Mh_sat) table).
        idx = np.flatnonzero(ok_s)
        if idx.size == 0:
            return np.zeros_like(self.halos.tab_M)
        s = slice(idx[0], idx[-1] + 1)
        w = self._get_trapz_w(np.log(self.halos.tab_M[s]))
        Lh = self.halos.tab_dndlnm_sub[:,s] @ (Lsat[s] * focc[s] * fsurv[s] * w)
        return Lh

    @cached_property
    def _tab_norm_lines(self):
        self._tab_norm_lines_ = np.zeros(len(self.pf['pop_lum_per_sfr_at_wave']))
        for i, line_info in enumerate(self.pf['pop_lum_per_sfr_at_wave']):

            if len(line_info) == 2:
                _wave_, _lum_ = line_info
                _width_ = None
                self._tab_norm_lines_[i] = 1
                continue

            _wave_, _lum_, _width_ = line_info

            gint = quad(lambda xx: gauss(xx, [1, _wave_, _width_]),
                _wave_-5*_width_, _wave_+5*_width_)[0]

            self._tab_norm_lines_[i] = _lum_ / gint

        return self._tab_norm_lines_

    def _get_lum_lines_per_sfr(self, z, x, band, units, units_out):
        """
        If the user has provided scaling relationships between line luminosity
        and SFR, here we'll assign those luminosities at the appropriate
        wavelength.
        """

        if self.pf['pop_lum_per_sfr_at_wave'] is None:
            return 0

        ##
        # Add by-hand line emission [optional]
        # Just be careful not to double count.
        L_lines = 0.0

        # Convert `band` to Angstroms regardless of input.
        if band is not None:
            band = get_ang_from_x(band, units=units)

            if band[0] > band[1]:
                band = band[::-1]

            wave = np.mean(get_ang_from_x(band, units=units))
        # Save deal for `x`
        elif x is not None:
            wave = get_ang_from_x(x, units=units)

        R = 1 if self.pf['pop_sed_degrade'] is None \
            else self.pf['pop_sed_degrade']

        # Loop over provided emission lines, determine if any lie in the
        # requested wavelength range.
        for i, line_info in enumerate(self.pf['pop_lum_per_sfr_at_wave']):
            
            if len(line_info) == 2:
                _wave_, _lum_ = line_info
                _width_ = None
            else:
                _wave_, _lum_, _width_ = line_info

            if _width_ is not None:
                # Need to figure out fraction of total emission that's
                # emitted in the supplied band.
                A = self._tab_norm_lines[i]

                if (x is not None):
                    conv = 1. / (c * 1e8 / wave**2) if 'hz' in units_out.lower() \
                        else 1.
                    # This will be in erg/s/SFR/Ang given _tab_norm_lines
                    # integral over wavelength, so we have to convert to
                    # erg/s/SFR/Hz
                    L_lines += gauss(wave, [A, _wave_, _width_]) * conv
                else:
                    # Integrate the Gaussian over the band analytically
                    s2 = np.sqrt(2.) * _width_
                    L_lines += A * _width_ * np.sqrt(np.pi / 2.) \
                        * (erf((band[1] - _wave_) / s2)
                         - erf((band[0] - _wave_) / s2))

            elif (band is not None):
                # units_out is irrelevant in this case because we're integrating
                # over `band`
                if (band[0] <= _wave_ <= band[1]):
                    L_lines += _lum_
                else:
                    continue
            elif (x is not None) and (abs(wave - _wave_) < 0.5 * R):
                #raise NotImplementedError('should deprecate this')
                # If lines are delta functions,
                if units_out == 'erg/s':
                    L_lines += _lum_
                elif 'erg/s/A' in units_out:
                    L_lines += _lum_ / R
                else:
                    # Line luminosities are provided in erg/s/(Msun/yr)
                    # If we assume delta functions, implicitly then
                    # they are in per Angstrom units.
                    # dnu/dlam = -c/wave**2
                    # [dnu/dlam] = Hz / cm
                    L_lines += _lum_ / (c * 1e8 / wave**2)
            else:
                continue

        return L_lines

    def _get_lum_stellar_pop(self, z, x=1600, use_tabs=True,
        band=None, window=1, units='Angstrom',
        units_out='erg/s/A', load=True, raw=False, nebular_only=False, Mh=None,
        total_sat=True, separate_lines=False, selection_criteria=None):
        """
        Determine the luminosity of stellar population(s) for all halos.
        """

        ##

        ##
        # Determine fesc [will apply in a minute]
        fesc = None
        if (band is not None):
            if isinstance(band, str):
                assert band.lower().startswith('bol')
                fesc = 1
        
        if fesc is None:
            fesc = self.get_fesc(z, Mh=self.halos.tab_M, x=x, band=band,
                units=units)

        # Generally need to know stellar masses and SFRs, just do it now.
        try:
            if use_tabs:
                iz = self.get_zindex(z)
                sfr = self.tab_sfr[iz,:]
                Ms = self.tab_fstar[iz,:] * self.halos.tab_M
                #sfr = 10**(np.log10(self.tab_sfr[iz,:]) \
                #    + self.get_sfr_sys(z=z, Mh=None))
                #Ms = 10**(np.log10(self.tab_fstar[iz,:] * self.halos.tab_M) \
                #   + self.get_mstell_sys(z=z, Mh=None))
            else:
                sfr = self.get_sfr(z=z, Mh=self.halos.tab_M)
                Ms = self.get_mstell(z=z, Mh=self.halos.tab_M)
                #sfr = self.get_sfr_obs(z=z, Mh=self.halos.tab_M)

        except Exception as e:
            print(e)
            Ms = None
            raise Exception('help')

        ##
        # Manual override: if user supplies L/SFR directly.
        kludge = 1.
        if self.pf['pop_lum_per_sfr'] is not None:
            wave = get_ang_from_x(x, units=units)
            if wave not in [1500,1600]:
                raise ValueError(f"Should only use pop_lum_per_sfr for rest UV! Attempted {wave} Angstrom.")

            assert self.pf['pop_calib_lum'] is None, \
                "# Be careful: if setting `pop_lum_per_sfr`, should leave `pop_calib_lum`=None."

            # Assumed to be erg/s/Hz/(Msun/yr)
            lum_per_sfr = self.pf['pop_lum_per_sfr']

            ##
            # Could in principle convert user-supplied units 
            # to something else, just don't right now.
            if units_out.lower() == 'erg/s/hz':
                pass
            else:
                raise ValueError(f'unknown units={units_out}')

            Lh = sfr * lum_per_sfr

            return Lh
        ##
        # This is a hack to model BH populations.
        # We can use the get_fstar machinery to represent BH 
        # masses rather than stellar masses, and just scale
        # the luminosity with BH mass.
        elif self.pf['pop_lum_per_mass']:
            # Assumed to be erg/s/Msun bolometric
            # ~10^38 erg/s/(solar mass)
            lum_per_mass = self.pf['pop_lum_per_mass']

            Lbol = Ms * lum_per_mass

            if (band is not None):
                if isinstance(band, str):
                    assert band.lower().startswith('bol')
                    return Lbol

                # Need to introduce SED modulation here
                E = get_ev_from_x(band, units=units)

                # Need to tell get_spectrum to integrate
                Lh = self.src.get_spectrum(E, integrate_over_band=1) * Lbol
                # This will return 1 if units_out doesn't have a Hz^-1 or equivalent in it
                dnu = get_dwave_or_equivalent(band, units, units_out)
                
                if units_out.lower() == 'erg/s/hz':
                    Lh = Lh / dnu
                elif units_out.lower().startswith('erg/s/a'):
                    wave = get_ang_from_x(x, units=units)
                    Lh = (Lh / dnu) * c * 1e8 / wave**2
                else:
                    raise ValueError(f'unknown units={units_out}')
                    
            else:
                E = get_ev_from_x(x, units=units)
                Lh = self.src.get_spectrum(E) * Lbol
        
                if units_out.lower() == 'erg/s/hz':
                    Lh *= ev_per_hz
                elif units_out.lower().startswith('erg/s/a'):
                    wave = get_ang_from_x(x, units=units)
                    Lh = Lh * ev_per_hz * c * 1e8 / wave**2
                else:
                    raise ValueError(f'unknown units={units_out}')
                    
            ok = np.logical_and(self.halos.tab_M >= self.get_Mmin(z),
                                self.halos.tab_M < self.get_Mmax(z))
            
            Lh[~ok] = 0

            if Mh is None:
                return Lh
            else:
                return 10**np.interp(np.log10(Mh), np.log10(self.halos.tab_M[ok==1]),
                        np.log10(Lh[ok==1]), left=-np.inf, right=-np.inf)
            
        # or lookup table, in which case we need to interpolate
        elif self.pf['pop_lum_tab'] is not None:

            if band is None:
                assert '/hz' in units_out.lower()

            Lh_l = self._get_lum_lines_per_sfr(z, x=x, band=band, units=units,
                units_out='erg/s/Hz') * sfr

            if self.pf['pop_lum_per_sfr_off_wave'] == 0:
                assert not separate_lines, \
                    f"Should use `separate_lines` OR `pop_lum_per_sfr_off_wave`, not both"
                Lh = Lh_l * 1.
            else:
                # Need to interpolate in redshift, stellar mass, wavelength
                Ms_obs = self.get_mstell_obs(z=z, Mh=self.halos.tab_M)
                Lh_c = self._get_lum_from_tab(z, Ms=Ms_obs, x=x, band=band, units=units)
                Lh = Lh_c * fesc + Lh_l

            if (not self.is_central_pop) and total_sat:
                Lh = self.get_lum_sat_tot(z, Lh, use_tabs=use_tabs,
                    selection_criteria=selection_criteria)

                if separate_lines:
                    Lh_l = self.get_lum_sat_tot(z, Lh_l, use_tabs=use_tabs,
                        selection_criteria=selection_criteria)

            # This stuff should go in _get_lum_from_tab
            if (band is not None):
                # If `band` was provided we've already integrated out the Hz^-1 or Ang^-1
                # Need to put it back in IF units_out still has Hz^-1 or Ang^-1 in it
                # (get_dwave_or_equivalent will return 1 if units_out doesn't end 
                # with /hz or /ang).
                dnu = get_dwave_or_equivalent(band, units, units_out)
                Lh = Lh / dnu
            elif units_out.lower() == 'erg/s/hz':
                pass
            elif units_out.lower().startswith('erg/s/a'):
                wave = get_ang_from_x(x, units=units)
                Lh = Lh * c * 1e8 / (np.mean(wave))**2

                if separate_lines:
                    Lh_l = Lh_l * c * 1e8 / (np.mean(wave))**2
            else:
                raise NotImplementedError(f'Problem with units_out={units_out}')

            ok = np.logical_and(self.halos.tab_M >= self.get_Mmin(z), 
                                self.halos.tab_M < self.get_Mmax(z))
            
            #if (self.pf['pop_scatter_sfh'] == 0) or (not self.pf['pop_mask_use_adv']):
            #    ok *= self.halos.tab_M < self.get_Mmax(z)

            Lh[~ok] = 0
            Lh_l[~ok] = 0

            if Mh is None:
                return (Lh, Lh_l) if separate_lines else Lh
            elif type(Mh) in numeric_types:
                iM = np.argmin(np.abs(self.halos.tab_M - Mh))
                return (Lh[iM], Lh_l[iM]) if separate_lines else Lh[iM]
            else:
                ok = Lh > 0
                if np.any(ok):
                    Ltot = 10**np.interp(np.log10(Mh), np.log10(self.halos.tab_M[ok==1]),
                        np.log10(Lh[ok==1]), left=-np.inf, right=-np.inf)
                else:
                    Ltot = np.zeros_like(Mh)
                if separate_lines:
                    ok = Lh_l > 0
                    if np.any(ok):
                        Ll = 10**np.interp(np.log10(Mh), np.log10(self.halos.tab_M[ok==1]),
                            np.log10(Lh_l[ok==1]), left=-np.inf, right=-np.inf)
                    else:
                        Ll = np.zeros_like(Mh)

                    return Ltot, Ll
                else:
                    return Ltot

        ##
        # If we made it this far we're not using a user-supplied function,
        # or table to generate the spectrum of objects. It must be 
        # some canned functional form (e.g., 'pl', 'mcd') or stellar
        # population synthesis model.

        ##
        # Loop over components (most often just one) and determine L
        Lh = np.zeros_like(self.halos.tab_M, dtype=np.float64)
        ok = np.logical_and(self.halos.tab_M >= self.get_Mmin(z),
                            self.halos.tab_M <  self.get_Mmax(z))
        
        for i, src in enumerate(self.srcs):

            ##
            # Check for non-stellar stellar sources first (ugh! Think: HMXBs)
            if src.pf['source_rad_yield'] != 'from_sed':

                # rad_yield is erg/s/(Msun/yr)
                # get_spectrum is normalized such that an integral from
                # source_EminNorm to source_EmaxNorm (in eV) -> 1
                if band is None:
                    L_sfr = src.pf['source_rad_yield'] \
                        * src.get_spectrum(x, units=units) * ev_per_hz                    
                else:
                    xev = get_wave_or_equivalent(band, units, 'ev')
                    L_sfr = quad(lambda xx: src.get_spectrum(xx, units='eV'), 
                        min(xev), max(xev))[0] * src.pf['source_rad_yield']
                                    
                ##
                # get_spectrum is a normalized SED per eV
                if units_out.lower() == 'erg/s/hz':
                    pass
                elif units_out.lower() == 'erg/s/ev' and band is None:
                    L_sfr /= ev_per_hz
                else:
                    raise ValueError(f'unknown units={units_out}')

                _Lh_ = sfr * L_sfr
                _Lh_[~ok] = 0
                Lh += _Lh_
                continue
            
            ##
            # If we're here we're dealing with a constant SFH or SSP
            Zfe = src.pf['source_Z']
            age_def = self.pf['pop_age_definition']

            ##
            # First, determine age for all halos (if necessary).
            # Currently, only applies to SSP sources or sources with complex SFHs
            #if (src.is_ssp or self.is_sed_multicomponent):
            #assert isinstance(age, numbers.Number) or (age is None), \
            #    f"Age must be constant or None for now! source_age={age}"

            # Enforce maximum of a Hubble time
            t_H = self.cosm.t_of_z(z) / s_per_myr

            age_is_num = isinstance(src.pf['source_age'], numbers.Number)

            if (age_def in [None, 'mixed']) and age_is_num and src.pf['source_age'] >= 1:
                age = src.pf['source_age']
                age_def = None
            elif isinstance(self.pf['pop_age_definition'], numbers.Number):
                # e.g., half-mass time
                age = age_def * Ms / sfr / 1e6
            elif (not age_is_num) and src.pf['source_age'].lower() == 'hubble':
                age = np.array([t_H] * len(Ms))
            else:
                raise NotImplemented('help')

            if isinstance(age, numbers.Number):
                if age > t_H:
                    age = t_H
            else:
                age[age > t_H] = t_H


            age_is_arr = type(age) == np.ndarray

            ##
            # Next, determine metallicity across population (if necessary)
            if self.is_metallicity_constant or isinstance(Zfe, numbers.Number):
                Z = Zfe * np.ones_like(self.halos.tab_M)
                f_L_sfr = None
            else:
                Z = self.get_metallicity(z, Mh=self.halos.tab_M)

                f_L_sfr = self._get_lum_all_Z(x=x, band=band,
                    units=units, window=window, raw=raw,
                    nebular_only=nebular_only, age=age, units_out=units_out)

            ##
            # Now, get luminosity per SFR or mass, potentially over age and Z.
            if age_def is not None:
                # This means we have allowed an age gradient of some kind.
                L_sfr = np.array([src.get_lum_per_sfr(x=x,
                    window=window, band=band, units=units, raw=raw,
                    nebular_only=nebular_only, age=_age_,
                    units_out=units_out) for _age_ in age])                
            else:
                # This means we've got uniform age, handled under the hood
                # in the `src` object.
                if f_L_sfr is None:
                    L_sfr = src.get_lum_per_sfr(x=x, window=window,
                        band=band, units=units, units_out=units_out,
                        raw=raw, nebular_only=nebular_only)
                else:
                    if age_is_arr:
                        L_sfr = 10**f_L_sfr(np.log10(Z), np.log10(age))
                    else:
                        L_sfr = 10**f_L_sfr(np.log10(Z))

            ##
            # Apply fesc
            L_sfr *= fesc

            ##
            # Special treatment for SSPs
            if src.is_ssp:

                if self.is_central_pop or \
                  (self.is_satellite_pop and (not total_sat)) or self.is_diffuse:

                    # Not for SSPs, L per SFR is really L per Mstell.
                    _Lh_ = Ms * L_sfr

                    # To model IHL, scale central luminosity.
                    if self.pf['pop_ihl'] is not None:
                        fihl = self.get_ihl(z=z, Mh=self.halos.tab_M)

                        # We're definining f_ihl = M_ihl / (M_ihl + M_cen)
                        # so f_ihl * M_cen = M_ihl * (1 - f_ihl)
                        # and M_ihl = M_cen * f_ihl / (1 - f_ihl)
                        if self.pf['pop_ihl_definition'] == 1:
                            ihl_lfrac = (fihl / (1. - fihl))
                            _Lh_ *= ihl_lfrac
                        elif self.pf['pop_ihl_definition'] == 2:
                            _Lh_ *= fihl
                        else:
                            raise NotImplementedError('Only know ihl_definition=1,2!')

                        if (self.pf['pop_ihl_suppression'] is not None):
                            #fsupp = self.tab_fmask_ihl[iz,:]
                            fsupp = self.get_ihl_suppression(z=z,
                                Mh=self.halos.tab_M)
                            _Lh_ *= (1 - fsupp)

                else:
                    Ls = Ms * L_sfr
                    _Lh_= self.get_lum_sat_tot(z, Ls, use_tabs=use_tabs)

            else:
                # Just the product of SFR and L
                if self.is_central_pop or \
                  (self.is_satellite_pop and (not total_sat)):
                    _Lh_ = sfr * L_sfr
                else:
                    # In this case, we want the total luminosity of satellites
                    # as a function of (central) halo mass. This is a
                    # quantity relevant for, e.g., 1-h and 2-h contributions
                    # to EBL fluctuations.

                    # Satellite luminosity vs. subhalo mass at this redshift.
                    Ls = sfr * L_sfr
                    _Lh_= self.get_lum_sat_tot(z, Ls, use_tabs=use_tabs)

            _Lh_[~ok] = 0
            ##
            Lh += _Lh_

        ##
        # Final correction to units.
        # Note that units_out correction has happened already, this is just
        # dealing with `band`.
        if band is not None:
            Lh = Lh / get_dwave_or_equivalent(band, units, units_out)
        
        ##
        # Done
        if Mh is None:
            return Lh
        else:
            Lh = 10**np.interp(np.log10(Mh), np.log10(self.halos.tab_M),
                np.log10(Lh))

            return Lh

    def _get_lum_from_tab(self, z, Ms, x=1600, band=None, window=1,
        units='Ang'):
        """
        Returns the luminosity of galaxies from a lookup table.

        We should converge on a more robust approach here, but for now, there
        are a few assumptions. First, the SED of galaxies is tabulated as
        a function of redshift and log10(stellar mass). Second, the units
        of the spectra are erg/s/Hz. Third, the wavelengths are in Angstroms.

        Parameters
        ----------

        """

        # Grab table elements
        ltab = self.tab_lum # (redshift, mass)
        ltab_z = self._tab_lum_z
        ltab_M = self._tab_lum_Ms # actually log10(stellar mass)
        ltab_w = self._tab_lum_waves

        # Bracket redshift range
        ilo = np.argmin(np.abs(z - ltab_z))
        if (ilo == 0) and (z < ltab_z[ilo]):
            rows = slice(0, 1)                # below the table: lowest-z row
        elif ilo == len(ltab_z) - 1:
            rows = slice(ilo, ilo+1)          # above the table: highest-z row
        else:
            if ltab_z[ilo] > z:
                ilo -= 1
            rows = slice(ilo, ilo+2)          # two rows bracketing z

        ##
        # Use correction for mean of band [if provided] or exact wavelength
        if band is not None:
            _band = get_ang_from_x(band, units=units)
            wave = np.mean(_band)

            iw1 = np.argmin(np.abs(min(_band) - ltab_w))
            iw2 = np.argmin(np.abs(max(_band) - ltab_w))
            freqs = c * 1e8 / ltab_w

            # Would be nice to use integrate_with_subgrid_interp
            # but haven't generalized beyond 1-D
            if iw1 == iw2:
                lum = ltab[rows,:,iw1] * c * 1e8 \
                    * abs(1. / _band[0] - 1. / _band[1])
            else:
                # Only integrate the redshift rows we actually need (ilo,ilo+1)
                lum = np.trapezoid(ltab[rows,:,iw1:iw2+1], x=-freqs[iw1:iw2+1],
                    axis=-1)
                        
        elif x is not None:
            wave = get_ang_from_x(x, units=units)
            iw = np.argmin(np.abs(wave - ltab_w))
            lum = ltab[rows,:,iw]
        else:
            pass

        if wave > self._tab_lum_waves.max():
            return np.zeros_like(Ms)
        elif wave < self._tab_lum_waves.min():
            return np.zeros_like(Ms)

        # `lum` now has 1 row (z outside tabulated range: just use the
        # nearest edge) or 2 rows (bracketing z), so index relative to that.
        kludge1 = np.interp(np.log10(Ms), ltab_M, lum[0,:],
            left=0, right=0)
        if lum.shape[0] == 1:
            kludge = kludge1
        else:
            kludge2 = np.interp(np.log10(Ms), ltab_M, lum[1,:],
                left=0, right=0)
            
            m = (kludge2 - kludge1) / (ltab_z[ilo+1] - ltab_z[ilo])

            # Interpolate in redshift
            kludge = kludge1 + m * (z - ltab_z[ilo])

        # Not a kludge in this case, just luminosity
        return kludge
    def _get_lum_hm(self, z, wave, total_sat=False, fsel=None):
        """
        Cached call to `get_lum` for the halo model terms (get_ps_sh,
        get_ps_1h, get_ps_2h via get_ps_kernel). The same luminosities get
        requested many times, e.g., once per population pair and once per
        term, so we hold onto them here.

        Parameters
        ----------
        z : int, float
            Redshift.
        wave : int, float, tuple
            Rest wavelength [Angstroms] or band (2-tuple, Angstroms).
        total_sat : bool
            Passed to `get_lum`.
        fsel : np.ndarray
            Selection window at this `z` (see _get_fsel). Only matters if
            `total_sat` is True, in which case it's passed to `get_lum` as
            `selection_criteria`.

        Returns
        -------
        Luminosity [erg/s/Hz] for all halos in self.halos.tab_M. This is a
        (read-only) array shared with the cache, so don't modify in place.

        """
        if not hasattr(self, '_cache_lum_hm'):
            self._cache_lum_hm = {}

        # Selection window only matters for total satellite luminosity.
        if total_sat and (fsel is not None):
            _fsel = np.ascontiguousarray(fsel)
            fkey = (_fsel.shape, hashlib.blake2b(_fsel.tobytes(),
                digest_size=16).digest())
        else:
            fsel = fkey = None

        wkey = None if wave is None else tuple(np.atleast_1d(wave).tolist())
        key = (float(z), wkey, bool(total_sat), fkey)

        if key not in self._cache_lum_hm:
            band = wave if type(wave) not in numeric_types else None
            L = self.get_lum(z, x=wave, band=band, units='Angstrom',
                units_out='erg/s/Hz', total_sat=total_sat,
                selection_criteria=fsel)
            L = np.array(L, dtype=float)
            L.flags.writeable = False
            self._cache_lum_hm[key] = L

        return self._cache_lum_hm[key]

    def get_lum(self, z, x=1600, band=None, window=1, cam=None, filt=None, 
        units='Angstrom', units_out='erg/s/A', 
        use_tabs=True, load=True, raw=False, nebular_only=False,
        age=None, Mh=None, include_dust_transmission=True,
        include_igm_transmission=True, total_sat=False, separate_lines=False,
        selection_criteria=None):
        """
        Return the luminosity of all halos at given redshift `z`.

        Parameters
        ----------
        z : int, float
            Redshift of interest.
        x : int, float
            Wavelength or photon energy or photon frequency, set by `units`.
            Assumed to be in rest frame, not observer frame.
        window : int, float
            If provided, the luminosity will be computed after averaging 
            over a +/- 0.5 * window range.
        band : tuple, np.ndarray
            If provided, the luminosity will be computed within this observed
            band, rather than at monochromatic wavelength/energy/frequency `x`.
            Kind of like `window` except we provided the observed band
            directly. Abides by `units` keyword as well. 
            Note: will override `x` if both are provided!
        units : str
            Tells us what the units of input `x` or `band` are.
        units_out : str
            Tells us what the units of the output should be. This is generally
            'erg/s/hz' or 'erg/s/ang'. However, if `band` is provided, the 
            output 
        total_sat : bool
            For NON-central populations, this parameter controls whether the
            returned luminosity is the total luminosity of satellites as a
            function of central halo mass (total_sat=True) or the luminosity
            of satellites as a function of sub-halo mass. The former is used
            to compute 1-h and 2-h terms in power spectra, while the latter is
            needed for shot noise.

        Returns
        -------
        Array of luminosities corresponding to halos in model.

        """

        #kwtup = z, x, band, window, units, units_out, raw, nebular_only, age, \
        #    include_dust_transmission, include_igm_transmission, total_sat, use_tabs

        ##
        # First, can compute luminosity from photometry in some bands.
        # The method `get_mags` effectively calls this routine recursively.
        if (cam is not None):
            assert filt is not None, \
                "Must provide `filt` if `cam` is provided!"

            # get_mags already does this for us
            _x_, mags = self.get_mags(z, absolute=0, x=None, band=None,
                cam=cam, filters=[filt])
            
            assert mags.shape[1] == 1, \
                "Must provide one filter at a time for now! (see `filt`)"

            # This should be erg/s/Hz
            L = self.magsys.get_lum_from_mag_app(z, mags[:,0])

            if units_out.lower() == 'erg/s/hz':
                pass
            else:
                msg = 'Only allow erg/s/hz output for photometry right now!'
                msg += ' Easy fix, just need to do it.'
                raise NotImplemented(msg)
            
            return L
        
        ##
        # If we made it here, we're computing luminosities at given
        # input `x` or `band`. A few checks to begin, including 
        # whether the user input some halo masses of interest 
        # and whether `x` and/or `band` obey this population's 
        # allowed emission range.


        # If user-supplied halos from simulation, retrieve 'em
        if self.pf['pop_halos'] is not None:
            _Mh, _x, _y, _z = self.pf['pop_halos'](z=z).T

            if Mh is not None:
                assert Mh.size == _Mh.size, \
                    "If pop_halos is not None, should not supply `Mh`!"

            Mh = _Mh

        # Otherwise check if there's cached luminosities.
        #if (Mh is None) and self.pf['pop_use_lum_cache'] and load:
        #    cached_result = self._cache_L(*kwtup)
#
        #    if (cached_result is not None):
        #        print('using cache')
        #        return cached_result

        is_bol = (band is not None) and isinstance(band, str) and band.lower().startswith('bol')
        if is_bol and (x is not None):
            raise ValueError("To avoid confusion, if providing band='bol' please set x=None")
        
        ##
        # Enforce Emin and Emax
        if (x is not None) or ((band is not None) and not is_bol):
            x_eV = get_wave_or_equivalent(x if band is None else band, units, 'eV')
            if np.all(x_eV < self.pf['pop_Emin']) or np.all(x_eV > self.pf['pop_Emax']):
                ret = np.zeros_like(self.halos.tab_M) if Mh is None else 0
                if separate_lines:
                    return ret, ret
                else:
                    return ret

        ##
        # Now we're getting into different options for modeling luminosity.

        # Satellites: dust depends on each satellite's own (subhalo) mass, so
        # apply it per satellite and only then sum over subhalos.
        tot_sats = total_sat and self.is_satellite_pop and (Mh is None)


        ##
        # Have options for stars or BHs
        if self.pf['pop_lum_func'] is not None:
            Lh = self.pf['pop_lum_func'](z=z, 
                Mh=self.halos.tab_M if Mh is None else Mh, 
                x=x, units=units, 
                units_out=units_out, band=band, pf=self.pf)
            # Assume user has done all the legwork? Could later 
            # use same dust as host galaxies.
            include_dust_transmission = False
        ##
        # Most often we're modeling stars
        elif self.pf['pop_star_formation']:
            L = self._get_lum_stellar_pop(z, x=x, use_tabs=use_tabs,
                band=band, window=window,
                units=units, units_out=units_out, load=load, raw=raw,
                nebular_only=nebular_only, Mh=Mh, 
                total_sat=False if tot_sats else total_sat,
                separate_lines=separate_lines, selection_criteria=selection_criteria)
            if separate_lines:
                Lh, Lh_l = L
            else:
                Lh = L
        elif self.pf['pop_bh_formation']:
            raise NotImplementedError('Probably should deprecate this.')
            # In this case, luminosity just proportional to BH mass.
            zarr, data = self.get_histories()

            iz = np.argmin(np.abs(zarr - z))

            # Interpolate Mbh onto halo mass grid so we can use abundances.
            Mbh = np.exp(np.interp(np.log(self.halos.tab_M),
                np.log(data['Mh'][:,iz]),
                np.log(data['Mbh'][:,iz])))

            # Bolometric luminosity: Eddington
            ledd = 4 * np.pi * G * m_p * c / sigma_T
            Lbol = ledd * Mbh * g_per_msun
            Lbol[np.isnan(Lbol)]= 0.0

            # Need to do bolometric correction.
            E = h_p * c / (wave * 1e-8) / erg_per_ev
            I_E = self.src.get_spectrum(E)

            Lh = Lbol * I_E * ev_per_hz

            # Don't need to do trajectories unless we're letting
            # BHs grow via accretion, i.e., scaling laws can just get
            # painted on.
        else:
            raise NotImplemented('help')

        ##
        # Final step apply dust reddening [optional]
        if is_bol:
            T = 1
        else:
            T = self.get_transmission(z, x, units=units, band=band,
                use_tabs=use_tabs,
                include_dust_transmission=include_dust_transmission,
                include_igm_transmission=include_igm_transmission)
            
        if (type(T) in numeric_types) or (T.size == 1):
            T = T * np.ones_like(Lh)

        if np.all(T == 1):
            pass
        elif np.all(T == 0):
            return np.zeros_like(Lh)
        elif Mh is None:
            Lh = Lh * T
            if separate_lines:
                Lh_l = Lh_l * T
        else:
            _T_ = np.interp(np.log10(Mh), np.log10(self.halos.tab_M), T)
            Lh *= _T_
            if separate_lines:
                Lh_l *= _T_
        
        # Now that dust has been applied, we can go ahead and 
        # sum up the light from satellites.
        if tot_sats:
            Lh = self.get_lum_sat_tot(z, Lh, use_tabs=use_tabs,
                selection_criteria=selection_criteria)
            if separate_lines:
                Lh_l = self.get_lum_sat_tot(z, Lh_l, use_tabs=use_tabs,
                    selection_criteria=selection_criteria)

        if not hasattr(self, '_cache_L_'):
            self._cache_L_ = {}

        #if (Mh is None) and self.pf['pop_use_lum_cache']:
        #    self._cache_L_[kwtup] = Lh

        if separate_lines:
            return Lh, Lh_l
        else:
            return Lh

    @property
    def _get_Av(self):
        if not hasattr(self, '_get_Av_'):
            raise AttributeError("Must set __get_Av_ by hand.")
        return self._get_Av_

    @_get_Av.setter
    def _get_Av(self, value):
        self._get_Av_ = value

    def get_Av(self, z, Ms=None, SFR=None, Mh=None):
        """
        Get visual extinction.
        """

        if hasattr(self, '_get_Av_'):
            return self._get_Av_(z=z, Ms=Ms, SFR=SFR, Mh=Mh)

        func = self._get_function('pop_Av')

        return func(z=z, Ms=Ms, SFR=SFR, Mh=Mh)

    @cached_property
    def tab_Av(self):
        arr = np.zeros((self.halos.tab_z.size, self.halos.tab_M.size))
        for i, z in enumerate(self.halos.tab_z):
            Ms = self.get_mstell(z=z, Mh=self.halos.tab_M)
            sfr = self.get_sfr(z=z, Mh=self.halos.tab_M)
            arr[i,:] = self.get_Av(z, Ms=Ms, SFR=sfr, Mh=self.halos.tab_M)

        return arr

    #@cached_property
    #def tab_fmask_ihl(self):
    #    self._tab_fmask_ihl = np.zeros((self.halos.tab_z.size, self.halos.tab_M.size))
    #    for i, z, in enumerate(self.halos.tab_z):
    #        self._tab_fmask_ihl[i,:] = self.get_ihl_suppression(z=z,
    #            Mh=self.halos.tab_M)
    #    return self._tab_fmask_ihl

    @property
    def tab_fmask_for_ihl(self):
        return self._tab_fmask_for_ihl
    
    @tab_fmask_for_ihl.setter
    def tab_fmask_for_ihl(self, value):
        self._tab_fmask_for_ihl = value

    def get_ihl_suppression(self, z, Mh):
        """
        This function returns the fraction of IHL emission lost to masking.
        """

        if self.pf['pop_ihl_suppression'] in [None, 0, False]:
            return np.zeros_like(Mh)
        
        # Mask out 100% of IHL if central is masked
        elif self.pf['pop_ihl_suppression'] == 1:
            iz = self.get_zindex(z)

            if self.tab_fmask_for_ihl.ndim == 2:
                fsupp = self.tab_fmask_for_ihl[iz,:] > 0
            else:
                fsupp = self.tab_fmask_for_ihl > 0

            return fsupp
        elif self.pf['pop_ihl_suppression'] == 2:
            iz = self.get_zindex(z)

            if self.tab_fmask_for_ihl.ndim == 2:
                fsupp = self.tab_fmask_for_ihl[iz,:] > 0
            else:
                fsupp = self.tab_fmask_for_ihl > 0

            return fsupp * self.pf['pop_ihl_mask_fsat']

        elif self.pf['pop_ihl_suppression'] == 3:
            ##
            # In the future, may want to use central_id to automatically 
            # get 

            # Need scaling factor that hits R_eff (size of central in arcsec)
            # as well as pixel scale

            pix = self.pf['pop_ihl_mask_pix']
            assert pix is not None

            xreff = self.pf["pop_ihl_mask_xreff"]
            assert xreff is not None

            iz = self.get_zindex(z)
            Mh = self.halos.tab_M

            r_s_gal = xreff * self.pf['pop_msr'](z, self.get_fstar(z=z, Mh=Mh) * Mh) / 1e3
            r_s_pix = self.cosm.get_length_comoving_from_angle(z, pix / 60.) # already in Mpc

            # Mask a region at least the size of the pixel scale, e.g.,
            # in case where galaxy is unresolved
            r_s = np.maximum(r_s_gal, r_s_pix)

            R = self.halos.tab_R_nfw
            fsupp = np.zeros_like(self.halos.tab_M)
            for k, mcen in enumerate(self.halos.tab_M):
                tab_sigma_nfw_cdf = self.halos.tab_Sigma_nfw_cdf[iz,k,:]
                fsupp[k] = np.interp(np.log10(r_s[k]), np.log10(R), tab_sigma_nfw_cdf)

            ##
            # Need to only hit IHL of masked centrals with suppression factor
            fsupp[self.tab_fmask_for_ihl[iz,:] == 0] = 0

            return fsupp

        else:
            raise NotImplemented('help')


    def get_ihl_suppression_OLD(self, z, Mh, central_mask=None):
        """
        This function returns the fraction of IHL emission lost to masking.
        """

        # Option #1: suppression due to random loss of pixels from
        # masking foreground/background galaxies. Probably shouldn't do this...
        # Mkk will take care of this effect in practice, no?
        if self.pf['pop_ihl_suppression'] is not None:

            n_per_deg, pix = self.pf['pop_ihl_suppression']

            pix_per_deg = 3600.**2 / pix**2

            fmask = np.ones_like(Mh) * n_per_deg / pix_per_deg
            return np.minimum(1, fmask)

        # Option #2: loss of pixels would contribute to IHL but have
        # subhalos in them that have been masked out.
        elif (self.pf['pop_ihl_mask'] is not None):

            # Need to figure out how many satellites are brighter than mag
            # cut as a function of Mh.

            # The value of this parameter is a list of two-element tuples,
            # each element containing:
            # (1) the occupation fraction, i.e., the fraction of (sub)halos that
            # host a satellite, and (2) the fraction of those satellites bright
            # enough to be masked out. It's a list because we can have
            # different kinds of satellites.
            # All of these quantities are (self.halos.tab_z, self.halos.tab_M)

            # To determine IHL suppression, we're going to compute the total
            # projected area that's masked out, i.e., the integral over the
            # number of sources * their projected size. For now we'll ignore
            # the fact that we're probably masking out more "core IHL" since
            # massive subhalos are likely centrally concentrated.
            # We're also hard-coding a reasonable size in pixels for now.

            iz = self.get_zindex(z)

            # Shape of dndlnm_sub (centrals, satellites)
            dndlnm_sub = self.halos.tab_dndlnm_sub[:,:] #/ self.halos.tab_M[:,None]

            num_mask = np.zeros_like(self.halos.tab_M)
            for (focc, fmask) in self.pf['pop_ihl_mask']:

                # Need to integrate number of subhalos per central that will
                # be masked.
                ok = self.halos.tab_M >= self.get_Mmin(z)
                for j, Mc in enumerate(self.halos.tab_M):
                    if not ok[j]:
                        continue

                    _num = np.trapezoid(
                        dndlnm_sub[j,ok==1] * focc[iz,ok==1] * fmask[iz,ok==1],
                        x=np.log(self.halos.tab_M[ok==1]))

                    num_mask += _num


            # First, we compute the Virial radius of all halos and convert that
            # to number of pixels.
            # Then, we compute the suppression factor as the mask pixel density
            # divided by the number of pixels for each source.

            # [kpc -> Mpc]
            Rvir_mpc = self.halos.get_Rvir(z, M=self.halos.tab_M) / 1e3

            # Convert Rvir to angle, convert from arcmin to arcsec
            Rvir_ang = [self.cosm.get_angle_from_length_comoving(z, RR) * 60 \
                for RR in Rvir_mpc]

            # Area of central halos vs. mass in arcsec**2
            area_per_halo = 4 * np.pi * np.array(Rvir_ang)**2

            # Assume for now that subhalos are all the same size
            # (measured in pixels for now)
            area_per_subh = self.pf['pop_ihl_mask_pix']**2

            #
            _flost = num_mask * area_per_subh / area_per_halo
            flost = np.minimum(_flost, 1)

            # Ultimately, we're returning the fraction of IHL lost to masking.
            return flost

        else:
            return np.zeros_like(Mh)

    def get_ihl(self, z, Mh):
        func = self._get_function('pop_ihl')
        return func(z=z, Mh=Mh)
    
    def get_age(self, z, Mh):
        func = self._get_function('pop_age')
        return func(z=z, Mh=Mh)

    def get_Nion(self, z, Mh):
        func = self._get_function('pop_Nion')
        return func(z=z, Mh=Mh)

    def get_dust_yield(self, z, Mh):
        """
        Return fraction of metals locked up in dust grains.
        """

        func = self._get_function('pop_dust_yield')
        result = func(z=z, Mh=Mh)
        return result

    def get_dust_scale(self, z, Mh):
        """
        Return dust scale length in kiloparsecs.
        """

        func = self._get_function('pop_dust_scale')
        result = func(z=z, Mh=Mh)
        return result

    def get_dust_scatter(self, z, Mh):
        """
        Return dust scale length in kiloparsecs.
        """

        func = self._get_function('pop_dust_scatter')
        result = func(z=z, Mh=Mh)
        return result

    def get_dust_fcov(self, z, Mh):
        """
        Return dust scale length in kiloparsecs.
        """

        func = self._get_function('pop_dust_fcov')
        result = func(z=z, Mh=Mh)
        return result

    def get_dust_surface_density(self, z, Mh):
        fb = self.cosm.fbaryon
        fmr = self.pf['pop_mass_yield']
        fZy = fmr * self.pf['pop_metal_yield']
        fd = self.get_dust_yield(z=z, Mh=Mh)
        if self.is_user_smhm:
            smhm = self.get_smhm(z=z, Mh=Mh)
            smhm = np.where((Mh >= self.get_Mmin(z)) & (Mh <= self.get_Mmax(z)), smhm, 0.)
            Ms = smhm * Mh
        else:
            raise NotImplemented('help')
        Md = fd * fZy * Ms
        Rd = self.get_dust_scale(z=z, Mh=Mh)
        # Assumes spherical symmetry, uniform dust density
        Sd = 3. * Md * g_per_msun \
            / 4. / np.pi / (Rd * cm_per_kpc)**2

        return Sd
    
    def get_beta_approx(self, z, x1, x2, magbins, units='Ang', window=1,
        sigma=None, fill_empty=True):
        """
        Computes a UV slope ("beta") from two points, averaged over all
        galaxies in each magnitude bin. Includes lognormal scatter in L
        (consistent with get_lf), f_occ, and unevenly spaced bins; see
        get_beta_terms for details.

        Parameters
        ----------
        z : int, float
            Redshift
        x1, x2 : int, float
            Wavelengths to use to estimate beta
        magbins : np.ndarray
            Array of 1600A magnitude bin *centers* (at least two). Bin edges
            are taken halfway between neighbouring centres, so a fine grid
            gives a smooth curve for plotting.
        sigma : float, None
            Scatter in ln(L). If None, use pop_scatter_sfh (or, if zero,
            pop_scatter_sfr).
        fill_empty : bool
            Bins containing no galaxies (only possible without scatter, or
            far outside the model's range): if True, use the beta of the
            halo whose mean M1600 is closest to the bin centre; otherwise NaN.

        .. note :: This is for a single population. To combine centrals and
            satellites, sum get_beta_terms' num and den over populations.

        Returns
        -------
        Array of beta values, one per bin in `magbins`.
        """
        num, den, Mh_mags, Mh_beta = self.get_beta_terms(z, x1, x2, magbins,
            units=units, window=window, sigma=sigma)

        magbins = np.asarray(magbins, dtype=float)
        beta_out = np.full(magbins.size, np.nan)
        good = den > 0
        beta_out[good] = num[good] / den[good]

        if fill_empty and Mh_mags.size > 0:
            for j in np.where(~good)[0]:
                beta_out[j] = Mh_beta[np.argmin(np.abs(Mh_mags - magbins[j]))]

        return beta_out

    def get_beta_terms(self, z, x1, x2, mags, units='Ang', window=11,
        sigma=None):
        """
        Pieces of the abundance-weighted mean UV slope in magnitude bins,
        including lognormal scatter in L (consistent with get_lf).

            num_j = int dlnMh n(Mh) P_j(Mh) beta(Mh)
            den_j = int dlnMh n(Mh) P_j(Mh)

        where P_j(Mh) is the fraction of galaxies in halos of mass Mh whose
        M1600 falls in bin j. Bin edges sit halfway between the (possibly
        unevenly spaced) centres `mags`. Scatter that rescales L at all
        wavelengths (SFH/SFR scatter) leaves beta(Mh) unchanged and only
        moves galaxies between bins: sigma_M = 2.5 / ln(10) * sigma_ln.

        Returns num, den so populations (centrals + satellites) can be
        summed before dividing.
        """
        lam1 = get_ang_from_x(x1, units=units)
        lam2 = get_ang_from_x(x2, units=units)
        L1 = self.get_lum(z=z, x=x1, units=units, window=window,
            use_tabs=False, units_out='erg/s/ang')
        L2 = self.get_lum(z=z, x=x2, units=units, window=window,
            use_tabs=False, units_out='erg/s/ang')
        with np.errstate(all='ignore'):
            beta = np.log(L2 / L1) / np.log(lam2 / lam1)
        _x_, M1600 = self.get_mags(z=z, x=1600, units='Ang', window=101,
            use_tabs=False)

        if sigma is None:
            if self.pf['pop_scatter_sfh'] > 0:
                sigma = self.pf['pop_scatter_sfh']
            else:
                sigma = self.pf['pop_scatter_sfr']

        sigma_M = 2.5 * sigma / np.log(10.)

        # Galaxies per dlnMh, as in get_lf
        iz = self.get_zindex(z)
        M = self.halos.tab_M
        focc = self.get_focc(z=z, Mh=M) * np.ones_like(M)
        ok = np.logical_and(M >= self.get_Mmin(z), M < self.get_Mmax(z))

        if self.is_central_pop:
            n = np.where(ok, self.halos.tab_dndlnm[iz] * focc, 0.)
        else:
            fsurv = self.get_fsurv(z=z, Mh=M) * np.ones_like(M)
            n_sub = np.trapezoid(self.halos.tab_dndlnm[iz,ok==1,None]
                * self.halos.tab_dndlnm_sub[ok==1,:],
                dx=self.halos.dlnm, axis=0)
            n = np.where(M >= self.get_Mmin(z), focc * fsurv * n_sub, 0.)

        # Bin edges halfway between centres
        mags = np.asarray(mags, dtype=float)
        assert mags.size > 1, "Need at least two magnitude bins."

        mid = 0.5 * (mags[1:] + mags[:-1])
        lo = np.concatenate(([2 * mags[0] - mid[0]], mid))
        hi = np.concatenate((mid, [2 * mags[-1] - mid[-1]]))

        live = np.isfinite(M1600) & np.isfinite(beta) & (n > 0)
        if not np.any(live):
            return np.zeros_like(mags), np.zeros_like(mags), \
                M1600[live], beta[live]

        Mb = M1600[live,None]
        if sigma_M > 0:
            # Fraction of a Gaussian (in M) between lo and hi. Use erfc on
            # whichever side is the tail, so far-tail values don't cancel
            # to zero.
            s2 = np.sqrt(2.) * sigma_M
            xlo = (lo[None,:] - Mb) / s2
            xhi = (hi[None,:] - Mb) / s2
            P = 0.5 * np.where(xlo > 0, erfc(xlo) - erfc(xhi),
                erfc(-xhi) - erfc(-xlo))
        else:
            P = ((Mb >= lo[None,:]) & (Mb < hi[None,:])).astype(float)

        lnM = self.halos.tab_lnM[live]
        w = n[live,None] * P
        den = np.trapezoid(w, x=lnM, axis=0)
        num = np.trapezoid(w * beta[live,None], x=lnM, axis=0)

        return num, den, M1600[live], beta[live]


    def get_beta_c94(self, z):
        pass

    def get_mags(self, z, absolute=True, x=1600, use_tabs=True, band=None,
        units='Angstrom', window=1, cam=None, filters=None, dlam=20,
        presets=None, method=None, Mh=None,
        load=True, raw=False, nebular_only=False, apply_dustcorr=False,
        restricted_range=None, total_sat=False):
        """
        Return magnitudes corresponding to halos in model at redshift `z`.

        .. note :: Assumes AB magnitudes, either absolute or apparent
            depending on value of `absolute` keyword argument.

        """

        use_filters = (cam is not None) or (presets is not None)

        ##
        # If no cam, filters, or presets supplied, will return magnitudes
        # at input wavelength `x`. Otherwise, will first generate spectra
        # using `get_spec_obs` over wavelength range needed to span wavelength
        # range covered by requested photometry.

        if (not use_filters):
            L = self.get_lum(z, x=x, band=band, use_tabs=use_tabs, units=units,
                window=window, units_out='erg/s/Hz', load=load, raw=raw,
                nebular_only=nebular_only, Mh=Mh, total_sat=total_sat)

            mags = self.magsys.get_mag_abs_from_lum(L)
            xout = x
        else:
            waves = self.phot.get_required_spectral_range(z, cam=cam,
                filters=filters, dlam=dlam,
                restricted_range=restricted_range)

            bands = get_band_edges(waves)

            # Need to define series of bands. This is to avoid losing emission
            # lines if we just sample the interval at a discrete series of
            # wavelengths.

            owaves, flux = self.get_spec_obs(z, waves, units_out='erg/s/Hz',
                Mh=Mh, total_sat=total_sat, band=bands)

            # This is always apparent magnitudes
            filt, xfilt, dxfilt, mags = self.phot.get_photometry(flux, owaves,
                cam=cam, filters=filters)

            mags = self.get_mags_abs(z, mags)

            # In this case, return filter names, central wavlengths, and FWHM
            xout = filt, xfilt, dxfilt

        # Take geometric mean or anything?
        if (x is not None) or (band is not None):
            wave = get_ang_from_x(x if band is None else band, units=units)
        else:
            wave = None
            assert method != 'closest'
            # only used if method='closest'

        mags = self.phot.get_avg_mags(mags, xout, method=method, wave=wave, z=z)

        ##
        # Potentially convert to apparent magnitudes.
        if absolute:
            return xout, mags
        else:
            if apply_dustcorr:
                raise NotImplemented('help!')

            return xout, self.get_mags_app(z, mags)

    @cached_property
    def tab_lum(self):
        if self.pf['pop_lum_tab'] is None:
            return None

        # Read from file
        if self.pf['pop_lum_tab_prefix'] is None:
            fn = self.pf['pop_lum_tab']
            assert type(fn) is str
        else:
            fn = f"{self.pf['pop_lum_tab_prefix']}_sedtab"
            T0 = self.pf['pop_lum_tab_T0']
            alpha = self.pf['pop_lum_tab_T0_alpha']
            if self.is_star_forming:
                fn += f'pop_{self.is_quiescent}_mzr_{0:.0f}_obs'
                fn += f'_T0_12_{T0:.1f}_alpha_{alpha:.2f}.hdf5'

            else:
                bb = self.pf['pop_sfr_below_ms{1}']
                fn += f'pop_{self.is_quiescent}_bb_{bb:.0f}_obs'
                fn += f'_T0_12_{T0:.1f}_alpha_{alpha:.2f}.hdf5'

        with h5py.File(fn, 'r') as f:
            self._tab_lum_z = np.array(f[('z')])
            self._tab_lum_Ms = np.array(f[('Ms')])
            self._tab_lum_waves = np.array(f[('waves')])
            self._tab_lum = np.array(f[('lum')])

        # Just means not done. Set to zero.
        self._tab_lum[np.isinf(self._tab_lum)] = 0

        if self.pf['verbose']:
            print(f"# Loaded {fn}.")

        return self._tab_lum

    @cached_property
    def tab_lum_corr(self):
        if self.pf['pop_lum_corr'] is None:
            return None

        # Read from file
        assert type(self.pf['pop_lum_corr']) == str

        with h5py.File(self.pf['pop_lum_corr'], 'r') as f:
            self._tab_lum_corr_z = np.array(f[('z')])
            self._tab_lum_corr_Ms = np.array(f[('Ms')])
            self._tab_lum_corr_waves = np.array(f[('waves')])
            self._tab_lum_corr = np.array(f[('corr')])

        if self.pf['verbose']:
            print(f"# Loaded {self.pf['pop_lum_corr']}.")

        return self._tab_lum_corr

    def get_Mmax_from_maglim(self, z, x, mlim, mtol=0.05):
        """
        Map some limiting (apparent AB) magnitude at given wavelength onto a
        corresponding halo mass.

        Parameters
        ----------
        z : int, float
            Redshift of object.
        x : int, float
            Observed wavelength [microns].
        mlim : int, float
            Apparent AB magnitude of interest.

        Returns
        -------
        Halo mass in Msun.
        """
        if isinstance(x, numbers.Number):
            lam_r = x * 1e4 / (1. + z)
            _x_, mags = self.get_mags(z, absolute=False, x=lam_r, window=51,
                units='Angstrom')
        else:
            raise NotImplemented('help')

        ok = np.isfinite(mags)
        if ok.sum() == 0:
            return mags, self.halos.tab_M.max()

        Mh_lim = 10**np.interp(mlim, mags[ok==1][-1::-1],
            np.log10(self.halos.tab_M[ok==1])[-1::-1],
            left=np.log10(self.halos.tab_M.max()),
            right=np.log10(self.halos.tab_M.min()))

        return mags, Mh_lim

    def get_mags_tab(self, wave):

        mags = np.inf * np.ones_like(self.halos.tab_dndm)
        for i, z in enumerate(self.halos.tab_z):
            # last argument doesn't matter here.
            mags[i,:], Mhlim = self.get_Mmax_from_maglim(z, wave, 15)

        return mags

    def get_lum_cut_from_mag_cut(self, z, selection_criteria):
        assert 'mag' in selection_criteria.keys(), \
            "Must provide 'mag' cut only!"

        for h, selection in enumerate(selection_criteria['mag']):
            cam_filt, cut = selection
            if type(cut) in numeric_types:
                mag_lo = -np.inf
                mag_hi = cut
            else:
                mag_lo, mag_hi = cut

            # Convert the masking depth to luminosity at this redshift.
            lum_hi = self.magsys.get_lum_from_mag_app(z, mag_lo) \
                if np.isfinite(mag_lo) else np.inf
            lum_lo = self.magsys.get_lum_from_mag_app(z, mag_hi) \
                if np.isfinite(mag_hi) else 0
            
        return lum_lo, lum_hi

    def get_band_rest_from_camfilt(self, z, cam_filt, cut):
        """
        Parse some input selection criteria into more readily usable numbers.

        Parameters
        ----------
        z : int, float
            Redshift of interest, just used to convert wavelengths to 
            rest frame.
        cam_filt : tuple, string
            
        """
        if type(cut) in numeric_types:
            mag_lo = -np.inf
            mag_hi = cut
        else:
            mag_lo, mag_hi = cut
        
        if type(cam_filt) == str:
            cam, filt = cam_filt.split('_')   
            x = None
            band = None 
            units = None
        else:
            cam = filt = None
            x, units = cam_filt
            if type(x) in [tuple, list, np.ndarray]:
                band = x[0] / (1 + z), x[1] / (1 + z)
                x = None
            else:
                band = None
                x = x / (1. + z)

        return x, band, units, cam, filt, mag_lo, mag_hi
    
    def _get_cut_lum(self, z, cam_filt):
        """
        Median luminosity [erg/s/Hz] of every halo in the band of a cut.
        Cached per (z, band): many cuts and magnitude bins share a band.
        """
        if not hasattr(self, '_cut_lum_cache'):
            self._cut_lum_cache = {}
        kband = cam_filt if isinstance(cam_filt, str) else \
            (tuple(np.atleast_1d(cam_filt[0]).tolist()), cam_filt[1])
        key = (float(z), kband)
        if key not in self._cut_lum_cache:
            x, band, units, cam, filt, _, _ = \
                self.get_band_rest_from_camfilt(z, cam_filt, np.inf)
            self._cut_lum_cache[key] = self.get_lum(z, x=x, units=units,
                band=band, cam=cam, filt=filt, units_out='erg/s/Hz',
                total_sat=False)
        return self._cut_lum_cache[key]

    def _get_lum_bounds(self, Lh, lum_lo, lum_hi):
        """
        Interval(s) [lo, hi) in delta = ln L - ln Lh for luminosity limits
        [lum_lo, lum_hi). Limits may be scalars, or 1-D arrays giving one
        interval per element (e.g., magnitude bins): shape (nM,) or (nb, nM).
        lum_lo = 0 / lum_hi = inf are open ends.
        """
        lum_lo = np.asarray(lum_lo, dtype=float)
        lum_hi = np.asarray(lum_hi, dtype=float)
        shape = lum_lo.shape + Lh.shape
        lit = Lh > tiny_lum
        mu = np.log(np.where(lit, Lh, 1.))
        with np.errstate(divide='ignore'):
            lo = np.broadcast_to(np.log(lum_lo)[...,None] - mu, shape).copy()
            hi = np.broadcast_to(np.log(lum_hi)[...,None] - mu, shape).copy()
        # Dark halos (L ~ 0): always below any bright limit, and fail any
        # finite faint limit.
        dark = np.broadcast_to(~lit, shape)
        hi[dark] = np.inf
        lo[dark & np.broadcast_to((lum_lo > 0)[...,None], shape)] = np.inf
        return lo, hi

    def _get_cut_bounds(self, z, selection):
        """Single magnitude cut -> interval in delta, shape (nM,)."""
        cam_filt, cut = selection
        mag_lo, mag_hi = (-np.inf, cut) if type(cut) in numeric_types else cut
        lum_hi = self.magsys.get_lum_from_mag_app(z, mag_lo) \
            if np.isfinite(mag_lo) else np.inf
        lum_lo = self.magsys.get_lum_from_mag_app(z, mag_hi) \
            if np.isfinite(mag_hi) else 0.
        return self._get_lum_bounds(self._get_cut_lum(z, cam_filt),
            lum_lo, lum_hi)

    def _check_window_criteria(self, sel, msk):
        for crit in (sel, msk):
            other = set(crit) - {'mag', 'z', 'named'}
            if other:
                raise NotImplementedError(
                    f"Catalog windows only support 'mag'/'z' cuts, got {other}")
        assert 'z' not in msk, "Redshift cuts in masks not supported."

    def _get_window_layers(self):
        """(sigma, shift) per layer: P, hard, L-weighted, L^2-weighted."""
        s = self.pf['pop_scatter_sfh']
        return ((s, 0.), (0., 0.), (s, s**2), (s, 2. * s**2))
    
    def _get_window_z(self, z, sel, msk, extra=None):
        """
        Catalog probability at one redshift: layer 0 with scatter, layer 1
        hard. `extra` = (lo, hi) of shape (nb, nM) intersects one more
        interval with the selection for each of nb cases (e.g., magnitude
        bins), giving shape (nb, nM, 2); otherwise (nM, 2).
        """
        nM = self.halos.tab_M.size
        s_lo = np.full(nM, -np.inf)
        s_hi = np.full(nM, np.inf)
        s_gate = np.ones(nM)
        for cut in sel.get('mag', []):
            lo, hi = self._get_cut_bounds(z, cut)
            s_lo = np.maximum(s_lo, lo)
            s_hi = np.minimum(s_hi, hi)
        for name in sel.get('named', []):
            g, lo, hi = self._get_named_cut(z, name)
            s_gate = s_gate * g
            s_lo = np.maximum(s_lo, lo)
            s_hi = np.minimum(s_hi, hi)
        if extra is not None:
            s_lo = np.maximum(s_lo, extra[0])
            s_hi = np.minimum(s_hi, extra[1])

        #m_bounds = [self._get_cut_bounds(z, cut) for cut in msk.get('mag', [])]
        # Mask terms (gate, lo, hi); gates don't depend on delta.
        one = np.ones(nM)
        m_terms = [(one,) + tuple(self._get_cut_bounds(z, cut))
            for cut in msk.get('mag', [])]
        m_terms += [self._get_named_cut(z, n) for n in msk.get('named', [])]
        layers = self._get_window_layers()

        out = np.zeros(s_lo.shape + (len(layers),))
        #for r in range(len(m_bounds) + 1):
        #    for A in itertools.combinations(m_bounds, r):
        #        lo, hi = s_lo, s_hi
        #        for (a_lo, a_hi) in A:
        for r in range(len(m_terms) + 1):
            for A in itertools.combinations(m_terms, r):
                lo, hi, g = s_lo, s_hi, s_gate
                for (a_g, a_lo, a_hi) in A:
                    g = g * a_g
                    lo = np.maximum(lo, a_lo)
                    hi = np.minimum(hi, a_hi)
                for l, (sig, sh) in enumerate(layers):
                    out[..., l] += (-1)**r * g * _p_interval(lo - sh, hi - sh, sig)
        return np.clip(out, 0, 1)
    
    def get_window(self, selection_criteria=None, masking_criteria=None, z=None):
        """
        W = S AND NOT (K1 OR ...), exact with scatter (see _get_window_z).
        Shape (nz, nM, 4). Only 'mag' cuts (+ a 'z' range in S).
        """

        
        sel = {} if selection_criteria is None else selection_criteria
        msk = {} if masking_criteria is None else masking_criteria
        self._check_window_criteria(sel, msk)

        out = np.zeros((self.halos.tab_z.size, self.halos.tab_M.size, 4))
        zlo = max(self.zdead, self.pf['final_redshift'])
        zhi = self.zform * 1.

        if z is not None:
            _z_ = self.halos.tab_z[self.get_zindex(z)]
            if zlo <= _z_ < zhi:
                return self._get_window_z(_z_, sel, msk)
            return np.zeros((self.halos.tab_M.size, 4))
        
        if 'z' in sel:
            zlo = max(zlo, sel['z'][0])
            zhi = min(zhi, sel['z'][1])

        for iz, z in enumerate(self.halos.tab_z):
            if zlo <= z < zhi:
                out[iz] = self._get_window_z(z, sel, msk)
        return out
    
    get_catalog_window = get_window

    def _get_cut_mag(self, z, cam_filt):
        """Median apparent AB mag of every halo in a band (+inf if dark)."""
        L = self._get_cut_lum(z, cam_filt)
        with np.errstate(divide='ignore'):
            return self.magsys.get_mag_app_from_lum(z, L)

    def _get_named_cut(self, z, name):
        """
        Named sample as (gate, lo, hi), each (nM,). `gate` (0/1) holds the
        colour and redshift conditions, which don't depend on delta (scatter
        is the same in all bands); [lo, hi) is what's left, a magnitude
        condition, as an interval in delta. A cut m < m_thr is
        delta > (m_med - m_thr) / dmag.
        """
        nM = self.halos.tab_M.size
        dmag = 2.5 / np.log(10.)
        gate = np.ones(nM)
        lo = np.full(nM, -np.inf)
        hi = np.full(nM, np.inf)
        name = name.lower()

        if name == 'desi_bgs':
            if z >= 0.5:
                return 0. * gate, lo, hi
            lo, hi = self._get_cut_bounds(z, ('sdss_r', (-np.inf, 19.5)))

        elif name == 'desi_lrg':
            if (z < 0.4) or (z > 1.1):
                return 0. * gate, lo, hi
            g, r, mz, W1 = [self._get_cut_mag(z, b)
                for b in ('sdss_g', 'sdss_r', 'sdss_z', 'wise_W1')]
            with np.errstate(invalid='ignore'):
                is_gal = mz - W1 > 0.8 * (r - mz) - 0.6
                is_red = (g - W1 > 2.97) | (r - W1 > 1.8)
                # Remaining (1d) cuts are on W1 at fixed colour c = r - W1:
                #   c > 1.83 (W1 - 17.13)         -> W1 < 17.13 + c / 1.83
                #   (c > W1 - 16.31) or (c > 3.4) -> W1 < 16.31 + c, unless c > 3.4
                c = r - W1
                W1_thr = 17.13 + c / 1.83
                W1_thr = np.where(c > 3.4, W1_thr,
                    np.minimum(W1_thr, 16.31 + c))
                lo = (W1 - W1_thr) / dmag
            gate = (is_gal & is_red).astype(float)
            lo = np.where(np.isnan(lo), np.inf, lo)   # dark halos

        elif name.startswith('desi_elg'):
            if z > 1.6:
                return 0. * gate, lo, hi
            g, r, mz = [self._get_cut_mag(z, b)
                for b in ('sdss_g', 'sdss_r', 'sdss_z')]
            with np.errstate(invalid='ignore'):
                gr, rz = g - r, r - mz
                is_elg = (gr < 0.5 * rz + 0.1) & (rz > 0.15)
                is_lop = gr < -1.2 * rz + 1.3
                is_vlo = (gr > -1.2 * rz + 1.3) & (gr < -1.2 * rz + 1.6)
            if name.endswith('lop'):
                is_elg &= is_lop
            elif name.endswith('vlo'):
                is_elg &= is_vlo
            else:
                is_elg &= (is_lop | is_vlo)
            gate = is_elg.astype(float)

        else:
            raise NotImplementedError(f"Unknown named selection '{name}'")

        return gate, lo, hi
    
    def _get_fsel(self, fsel, z=None):
        """
        This secret routine just makes sure that the selection function has
        the right shape for subsequent operations. From the ares.simulations 
        level, `fsel` will be generated over the full (z, Mh) range -- here, 
        we just take a redshift slice if `z` is not None, or return as-is for
        cases where `fsel` is just a number.
        """
        if z is None:
            ones = np.ones(list(self.halos.tab_dndm.shape) + [2])
        else:
            ones = np.ones(list(self.halos.tab_M.shape) + [2])

        if fsel is None:
            return ones
            
        elif type(fsel) in numeric_types:
            _fsel = fsel * ones
        elif fsel.ndim == 3:
            assert fsel.shape[0] == self.halos.tab_z.size, \
                "Shape of `fsel` is wrong!"
            if z is None:
                _fsel = fsel
            else:
                iz = self.get_zindex(z)
                _fsel = fsel[iz,:,:]
        else:
            _fsel = fsel

        return _fsel
    
    def get_num_from_fsel(self, fsel, z=None, volume_density=True, zbin=None):
        """
        Given a selection function `fsel` compute the number density of 
        galaxies.

        Parameters
        ----------
        fsel : int, float, np.ndarray
            If just a number, it's probably unity, in which case the result
            is just the f_occ-weighted HMF.
            If an array, can be 1-D array (over halo mass), in which case 
            the more general solution with mass-dependent selection will be
            obtained. A 2-D array indicates the user wants the result 
            over the full (z, M) space.
        z : int, float, None
            If provided, indicates a calculation at a single z. If `fsel`
            is provided as a 2-D array we'll first hack out the slice
            appropriate for the input redshift.
        volume_density : bool
            If True, the result is in units of number of galaxies / cMpc^3.
            If False, we convert to number of galaxies / deg^2 / dz.

        Returns
        -------
        Number density of galaxies in units determined by `volume_density` 
        parameter. If volume_density=False, the units are number/deg^2/dz,
        otherwise number/cMpc^3/dz.
            
        """

        if not self.is_cataloged:
            if (zbin is not None) or (z is not None):
                return 0
            else:
                return np.zeros_like(self.halos.tab_z)
                
        ##
        # Limiting case: galaxy density at a single redshift.
        if (z is not None):
            assert zbin is None, "Provide `z` or `zbin`, not both!"

            iz = self.get_zindex(z)
            
            _fsel = self._get_fsel(fsel, z=z)

            if self.is_central_pop:
                num = np.trapezoid(self.halos.tab_dndlnm[iz,:] 
                    * self.tab_focc[iz,:] * _fsel[:,0], 
                    x=self.halos.tab_lnM)
            else:
                
                focc = self.tab_focc[iz]
                fsurv = self.tab_fsurv[iz]

                # Integral over central mass, as a vector-matrix product.
                dndlnm = ((self.halos.tab_dndlnm[iz] * self._tab_trapz_w_lnm)
                    @ self.halos.tab_dndlnm_sub) * focc * fsurv * _fsel[:,0]
                num = np.trapezoid(dndlnm, dx=self.halos.dlnm)
            
            if volume_density:
                return num 
            else:
                return num * self.cosm.ProjectedVolume(z, angle=1., dz=1)
        
        ##
        # General case: compute n(z)
        tab_M = self.halos.tab_M
        dz = self.halos.tab_dz

        if fsel is None:
            fsel = np.ones((self.halos.tab_z.size, self.halos.tab_M.size, 2))
        elif type(fsel) in numeric_types:
            fsel = fsel * np.ones((self.halos.tab_z.size, self.halos.tab_M.size, 4))
        else:
            assert fsel.shape[:2] == (self.halos.tab_z.size, self.halos.tab_M.size) \
                and fsel.shape[-1] >= 2, f"Shape of `fsel` is wrong: {fsel.shape}"
            
        num = np.zeros_like(self.halos.tab_z)
        for i, _z_ in enumerate(self.halos.tab_z):
            if np.all(fsel[i,:,0] == 0):
                continue

            if volume_density:
                dVdOmega = 1. #/ dz[i]
            else:
                dVdOmega = self.cosm.ProjectedVolume(_z_, angle=1., dz=dz[i]) / dz[i]
            
            focc = self.tab_focc[i,:]

            if self.is_central_pop:
                dndlnm = self.halos.tab_dndlnm[i,:]
                num[i] = np.trapezoid(fsel[i,:,0] * focc * dndlnm, 
                    x=np.log(tab_M)) * dVdOmega
            else:
                focc = self.tab_focc[i]
                fsurv = self.tab_fsurv[i,:]
                # Integral over central mass, as a vector-matrix product.
                dndlnm = ((self.halos.tab_dndlnm[i] * self._tab_trapz_w_lnm)
                    @ self.halos.tab_dndlnm_sub) * focc * fsurv * fsel[i,:,0]
                
                num[i] = np.trapezoid(dndlnm, dx=self.halos.dlnm) * dVdOmega
                    
        if zbin is not None:
            zlo, zhi = zbin
            zlo = max(max(zlo, self.pf['final_redshift']), self.zdead)
            zhi = min(min(zhi, self.pf['initial_redshift']), self.zform)

            # num will already be zero outside the zbin?
            # Not necessarily -- this is a way of adding a redshift selection
            # in post, e.g., you could do the mag selection once and then 
            # scan through redshift bins to determine counts in those bins.
            return integrate_with_subgrid_interp(self.halos.tab_z, num,
                zlo, zhi)
            #return np.trapezoid(num, x=self.halos.tab_z)
        else:
            return num
    
    @cached_property
    def _tab_trapz_w_lnm(self):
        """
        Trapezoid-rule weights on the (uniform) ln(Mh) grid, so that
        np.trapezoid(y, dx=self.halos.dlnm) == np.dot(w, y) (to rounding).
        """
        w = np.full(self.halos.tab_M.size, self.halos.dlnm)
        w[0] *= 0.5
        w[-1] *= 0.5
        return w

    @staticmethod
    def _get_trapz_w(x):
        """
        Trapezoid-rule weights for arbitrary abscissae `x`, so that
        np.trapezoid(y, x=x) == np.dot(w, y) (to rounding).
        """
        w = np.zeros_like(x, dtype=float)
        if x.size < 2:
            return w
        dx = np.diff(x)
        w[:-1] += 0.5 * dx
        w[1:] += 0.5 * dx
        return w

    def _get_fsel_winterp(self, z, selection_criteria, Lh, Lh_orig=None):
        """
        All this routine is doing is doing the usual call to 
        get_galaxy_subsample but then optionally using a different 
        luminosity axis `Lh` (instead of `Lh_orig`) to make the cuts.

        This is only used when getting LFs.
        """
        ##
        # Apply selection function
        if selection_criteria is None:
            return np.ones((Lh.size, 2))
        
        if not self.is_cataloged:
            return np.ones((Lh.size, 2))
        
        # [P, hard] at this z, per halo mass.
        _fsel = self.get_window(selection_criteria, z=z)[:, :2]
        
        if np.all(_fsel == 0):
            return np.zeros((Lh.size, 2))
        
        if (Lh_orig is None):
            assert Lh.size == _fsel.shape[0]
            return _fsel
                
        fsel = np.zeros((Lh.size, 2))
        igt0 = np.argwhere(_fsel[:,0] > 0) # right now equivalent to == 1 here 
        
        ##
        # Assign fsel chunk by chunk
        # This is more robust than previous approach just using min/max igt0 values
        # to identify block of selectable galaxies.
        _x_, _y_ = split_by_sign(Lh_orig, igt0 - 1)
        _fsel0_, _y_ = split_by_sign(_fsel[:,0], igt0 - 1)
        _fsel1_, _y_ = split_by_sign(_fsel[:,1], igt0 - 1)

        for i in range(len(_x_)):
            # This means fsel == 0
            if np.all(_y_[i] < 0):
                continue
            
            ok = np.logical_and(Lh >= _x_[i].min(), Lh < _x_[i].max())

            if not np.any(ok):
                continue

            ##
            # Further need to flip axes based on _x_ rising or falling?
            # split_by_sign again?
            dx = np.diff(_x_[i])
            _xx_, _dx_ = split_by_sign(_x_[i][0:-1], dx)
            _yy0_, _dx_ = split_by_sign(_fsel0_[i][0:-1], dx)
            _yy1_, _dx_ = split_by_sign(_fsel1_[i][0:-1], dx)

            ##
            # Interpolate?
            for j in range(len(_xx_)):
                ok2 = np.logical_and(Lh >= _xx_[j].min(), Lh < _xx_[j].max())
                if not np.any(ok2):
                    continue

                if np.all(np.diff(_xx_[j]) < 0):
                    fsel[ok2==1,0] = np.interp(Lh[ok2==1], _xx_[j][-1::-1], _yy0_[j][-1::-1])
                    fsel[ok2==1,1] = np.interp(Lh[ok2==1], _xx_[j][-1::-1], _yy1_[j][-1::-1])
                else:
                    fsel[ok2==1,0] = np.interp(Lh[ok2==1], _xx_[j], _yy0_[j])
                    fsel[ok2==1,1] = np.interp(Lh[ok2==1], _xx_[j], _yy1_[j])
        
        # Also, just binary selection now
        return fsel

    def _get_lf_lum(self, z, larr=None, x=1600., window=1, raw=False,
        nebular_only=False, band=None, units='Angstroms', units_out='erg/s/hz',
        cam=None, filters=None, dlam=20, use_tabs=True, mag_cen=None,
        selection_criteria=None):
        """
        Compute the luminosity function at redshift z, dn/dlnL.

        Parameters
        ----------
        z : int, float
            Redshift of interest.
        x : int, float
            Wavelength or photon energy, in `units`.
        window : int
            The width of a box car smoothing kernel applied to galaxy spectra
            before computing final luminosity, i.e., the final luminosities
            correspond to x +/- window/2.
        use_tabs : bool
            If True, will read key quantities from pre-computed lookup tables
            that span the full redshift and halo mass range. If False, will
            generate from scratch. The latter is much faster if only interested
            in a few redshifts.

        Returns
        -------
        Number of galaxies per unit log(luminosity) per unit volume.

        """

        #if not hasattr(self, '_phi_of_L'):
        #    self._phi_of_L = {}
        #else:
        #    if (z, x, band, window, cam, filters, dlam) in self._phi_of_L:
        #        return self._phi_of_L[(z, x, band, window, cam, filters, dlam)]

        # Recall: this is always the *median* luminosity vs. Mh
        # If scatter is provided, will handle below.
        Lh = self.get_lum(z, x=x, use_tabs=use_tabs, window=window,
            cam=cam, filt=filters,
            raw=raw, nebular_only=nebular_only, band=band, units=units,
            units_out=units_out, total_sat=self.is_central_pop)
        
        ok = np.logical_and(self.halos.tab_M >= self.get_Mmin(z),
            self.halos.tab_M < self.get_Mmax(z))
        
        mask = np.logical_not(ok)

        #if self.pf['pop_halos'] is None:
        #    Mh = self.halos.tab_M
        #else:
        #    Mh, _x, _y, _z = self.pf['pop_halos'](z=z).T

        #fobsc = (1. - self.get_fobsc(z=z, Mh=Mh))
        # Means obscuration refers to fractional dimming of individual
        # objects
        #if self.pf['pop_fobsc_by'] == 'lum':
        #    Lh *= fobsc

        ##
        # Continue with standard approach.
        iz = self.get_zindex(z)

        if abs(z - self.halos.tab_z[iz]) < ztol:
            dndm = self.halos.tab_dndm[iz,:]
            if use_tabs:
                focc = self.tab_focc[iz,:]
            else:
                focc = self.get_focc(z=z, Mh=self.halos.tab_M)

            if self.is_central_pop:
                dndm = dndm * focc
        else:
            # The HMF table doesn't depend on galaxy parameters; reuse the
            # interpolant cached by the caller (e.g., get_cache) if present.
            if self.pf['halo_mf_interp'] is not None:
                dndm_func = self.pf['halo_mf_interp']
            else:
                dndm_func = interp1d(self.halos.tab_z,
                    self.halos.tab_dndm[:,:],
                    axis=0, kind=self.pf['pop_interp_lf'])

            dndm = dndm_func(z)
            focc = self.get_focc(z=z, Mh=self.halos.tab_M)

            if self.is_central_pop:
                dndm = dndm * focc

        # In this case, obscuration means fraction of objects you don't see
        # in the UV.
        if self.pf['pop_fobsc_by'] == 'num':
            dndm *= fobsc

        ##
        # New (11/18/2025). If drawing luminosities from a lookup table, we
        # need to beware of potential interpolation problems.
        # The easiest solution to this problem is to smooth the Lh(Mh) 
        # function before differencing to avoid numerical noise.
        if self.pf['pop_lum_tab'] is not None:
            poke = self.tab_lum

            # Reminder: already in log10
            dlogMstell = np.diff(self._tab_lum_Ms)[0]
            
            # This is a bit hand-wavvy -- comparing stellar v halo masses -- 
            # but we just need to get in the right ballpark.
            smooth_factor = int(dlogMstell // self.pf['halo_dlogM'])
            
            if smooth_factor % 2 == 0:
                smooth_factor += 5
            else:
                smooth_factor += 4
            
            Lh = smooth(Lh, smooth_factor)

        # May need to interpolate back onto this axis if selection_criteria
        # provided
        Lh_orig = Lh.copy()

        # Is this necessary? 
        _ok = np.logical_and(ok, Lh>0)

        ##
        # Figure out dM/dlogL factor.
        # Add a ghost zone to the low-L end of Lh.
        # Should we just compute L at bin edges in the future?
        with np.errstate(divide='ignore', invalid='ignore'):
            dL = np.diff(Lh)
            dL_wpad = np.concatenate(([dL.min()], dL))
            lnL = np.log(Lh)
            dlnL = np.diff(lnL)
            dlog10L = np.diff(np.log10(Lh))
            dmdlnL = np.diff(self.halos.tab_M_e) \
                    / np.concatenate(([dlnL.min()], np.abs(dlnL)))
            
            dMh_dlog10L = np.diff(self.halos.tab_M_e) \
                    / np.concatenate(([dlog10L.min()], np.abs(dlog10L)))
            dMh_dlog10L[np.isnan(dMh_dlog10L)] = 0
        
        ##
        # Central pops first
        if self.is_central_pop:
            if (self.pf['pop_scatter_sfh'] > 0) or (self.pf['pop_scatter_sfr'] > 0):
                
                dndlnL = np.abs(dndm * dmdlnL)

                if (self.pf['pop_scatter_sfh'] > 0):
                    sigma = self.pf['pop_scatter_sfh']
                else:
                    sigma = self.pf['pop_scatter_sfr']

                # Integrate over halo mass (or really, <Lh>) axis

                # If there aren't any sources, return nulled arrays.
                # (this can happen, e.g., in drop-out bands at high z)
                if not np.any(_ok):
                    mask = np.ones_like(_ok)

                    lum = np.ma.array(Lh, mask=mask)
                    phi = np.ma.array(dndlnL, mask=mask, fill_value=-np.inf)

                    return lum, phi

                # Be careful: `Lh` may be double-valued, which messes up 
                # integration and interpolation, hence the check for 
                # monotonicity here and the more careful integration-in-pieces
                # below if non-monotonic behavior is detected.
                if np.all(dL > 0) and (larr is None):
                    # This is the selection function on (maybe) new `Lh` grid 
                    #fsel = self._get_fsel_winterp(z, selection_criteria, Lh, None)[:,1]

                    xx = mu = np.log(Lh)
                    xx[Lh==0] = 0
                    mu[Lh==0] = 0
    
                    # Log-normal distribution of luminosity at given
                    # halo mass, need to integrate over.
                    # Arguments are just: x, mu, sigma
                    # Only rows (halos) with _ok==1 contribute to the
                    # integral, so don't bother building the others.
                    pdf = lognormal(xx[None,:], mu[_ok==1,None], sigma)

                    phi_tot = np.trapezoid(
                        dndlnL[_ok==1,None] * pdf, #* fsel[_ok==1,None],
                        x=lnL[_ok==1], axis=0)
                else:
                    ##
                    # In this case, we use new grid for second axis.
                    if larr is None:
                        # These are going to be numbers ~20-50 
                        # in general, but occasionally (when mcmc'ing in a
                        # dark corner of parameter space we may get nonsense,
                        # hence the check below).
                        lmin = np.log10(Lh[_ok==1].min()) - 6 * sigma / np.log(10)
                        lmax = np.log10(Lh[_ok==1].max()) + 6 * sigma / np.log(10)
                        
                        if not np.isfinite(lmax):
                            if not np.isfinite(lmin):
                                #raise ValueError('inf lmax and lmin!')
                                lmax = 50
                                print('only non-zero luminosities are inf', _ok.sum(), Lh[_ok==1].min(), Lh[_ok==1].max())
                                mask = np.ones_like(Lh)
                                lum = np.ma.array(Lh, mask=mask)
                                phi = np.ma.array(tiny_phi * np.ones_like(Lh), mask=mask)
                                return lum, phi
                
                            else:
                                lmax = lmin + 30
                        if not np.isfinite(lmin):
                            lmin = lmax - 30
                            
                        larr = 10**np.arange(lmin, lmax, 0.01)

                    # So, in general, the PDF array will not be square.
                    mu = np.log(Lh)
                    xx = np.log(larr)
                    mu[Lh==0] = 0
                    xx[larr==0] = 0
                    pdf = lognormal(xx[None,:], mu[:,None], sigma)

                    # Split apart the pieces by whether luminosity is increasing or decreasing
                    _lnL_, _dL_ = split_by_sign(lnL, dL_wpad)
                    _phi_, _dL_ = split_by_sign(dndlnL, dL_wpad)
                    _ok_, _dL_ = split_by_sign(_ok, dL_wpad)
                    _pdf_, _dL_ = split_by_sign(pdf, dL_wpad)

                    # This is the selection function on (maybe) new `Lh` grid 
                    #fsel = self._get_fsel_winterp(z, selection_criteria, Lh, None)[:,1]

                    #if type(fsel) != np.ndarray:
                    #    fsel = fsel * np.ones(Lh.size)

                    #_fsel_, _dL_ = split_by_sign(fsel, dL_wpad)

                    nchunks = len(_dL_)

                    # The first axis has the original `Lh` dims, while
                    # the second axis is set by `larr`.

                    phi_tot = np.zeros_like(larr)
                    for i in range(nchunks):
                        if not np.any(_ok_[i]==1):
                            continue

                        #print('hey there', i, _pdf_[i].shape, _phi_[i].shape, _lnL_[i].shape)
                        
                        if np.all(_dL_[i] > 0):
                            phi_tot += np.trapezoid(
                                _phi_[i][_ok_[i]==1,None] * _pdf_[i][_ok_[i]==1,:],
                                    x=_lnL_[i][_ok_[i]==1], axis=0)
                        else:    
                            phi_tot += np.trapezoid(
                                _phi_[i][_ok_[i]==1][-1::-1,None] * _pdf_[i][_ok_[i]==1,:][-1::-1,:],
                                    x=_lnL_[i][_ok_[i]==1][-1::-1], axis=0)
                                                                            
                    # Override `Lh`, refashion mask
                    Lh = larr.copy()
                    mask = np.zeros_like(larr)
                
                ##
                # Convert to masked arrays
                phi_tot = np.where(phi_tot > 0, phi_tot, tiny_phi)
                lum = np.ma.array(Lh, mask=mask)
                phi = np.ma.array(phi_tot, mask=mask, fill_value=-np.inf)

                if not np.all(np.diff(lum) > 0):
                    mask = np.ones_like(Lh)
                    lum = np.ma.array(Lh, mask=mask)
                    phi = np.ma.array(tiny_phi * np.ones_like(Lh), mask=mask)
                    return lum, phi
                
                # This is the selection function on (maybe) new `Lh` grid 
                fsel = self._get_fsel_winterp(z, selection_criteria, Lh, Lh_orig)[:,1]

                # Remember: phi is dn/dlnL
                return lum, phi * fsel
            
        ##
        # Extra step if we're dealing with satellites
        else:

            if use_tabs:
                fsurv = self.tab_fsurv[iz,:]
            else:
                fsurv = self.get_fsurv(z=z, Mh=self.halos.tab_M)
                if type(fsurv) in numeric_types:
                    fsurv = np.ones_like(self.halos.tab_M) * fsurv

            # Recall that at this point, Lh is the luminosity as a function
            # of subhalo mass. Need to sum up all subhalos over central
            # population
            # OR: if mag_cen is not None, we are computing the LF of satellites
            # for centrals of a given magnitude (at same wavelength or band)
            
            ##
            # First, integral over central halo abundance
            if mag_cen is None:
                # Opposite of what we usually do. Integrating over central
                # halo abundance at fixed subhalo mass, for all subhalo
                # masses at once. focc, fsurv, and dM/dlnL depend only on
                # the subhalo mass, so they come outside the integral, as
                # does the 1/Msat that converts dn/dlnm_sub -> dn/dm_sub.
                # Shape of tab_dndlnm_sub is (centrals, satellites).
                n_sub = np.trapezoid(self.halos.tab_dndlnm[iz,ok==1,None]
                    * self.halos.tab_dndlnm_sub[ok==1,:],
                    dx=self.halos.dlnm, axis=0) / self.halos.tab_M

                dndlnL_sat = np.where(self.halos.tab_M >= self.get_Mmin(z=z),
                    focc * fsurv * dmdlnL * n_sub, 0.)

            else:
                # Shape of dndlnm_sub (centrals, satellites)
                dndm_sub = self.halos.tab_dndlnm_sub[:,:] / self.halos.tab_M
                i_cen = mag_cen
                dndlnL_sat = focc * fsurv * dndm_sub[i_cen] * dmdlnL

            ##
            # Now, deal with scatter
            if (self.pf['pop_scatter_sfh'] > 0) or (self.pf['pop_scatter_sfr'] > 0):
                if (self.pf['pop_scatter_sfh'] > 0):
                    sigma = self.pf['pop_scatter_sfh']
                else:
                    sigma = self.pf['pop_scatter_sfr']

                if not np.any(_ok):
                    mask = np.ones_like(_ok)

                    lum = np.ma.array(Lh, mask=mask)
                    phi = np.ma.array(dndlnL_sat, mask=mask, fill_value=-np.inf)

                    return lum, phi

                if np.all(dL > 0) and (larr is None):
                    xx = mu = np.log(Lh)

                    # This is the selection function on (maybe) new `Lh` grid 
                    #fsel = self._get_fsel_winterp(z, selection_criteria, Lh, None)

    
                    # Log-normal distribution of luminosity at given
                    # halo mass, need to integrate over.
                    # Arguments are just: x, mu, sigma
                    # Only rows (halos) with _ok==1 contribute to the
                    # integral, so don't bother building the others.
                    pdf = lognormal(xx[None,:], mu[_ok==1,None], sigma)

                    ##
                    # OK, we now know the number of subhalos globally as a
                    # function of subhalo mass

                    # Integrate over halo mass axis
                    phi_tot = np.trapezoid(dndlnL_sat[_ok==1,None] * pdf,
                        x=np.log(Lh[_ok==1]), axis=0)
    
                    mask = np.logical_not(ok)
    
                else:##
                    # In this case, we use new grid for second axis.
                    if larr is None:
                        lmin = np.log10(Lh[_ok==1].min()) - 6 * sigma / np.log(10)
                        lmax = np.log10(Lh[_ok==1].max()) + 6 * sigma / np.log(10)
                        
                        if not np.isfinite(lmax):
                            if not np.isfinite(lmin):
                                #raise ValueError('inf lmax and lmin!')
                                lmax = 50
                                print('only non-zero luminosities are inf', _ok.sum(), Lh[_ok==1].min(), Lh[_ok==1].max())
                                lum = np.ma.array(Lh, mask=mask)
                                phi = np.ma.array(tiny_phi * np.ones_like(Lh), mask=mask)
                                return lum, phi
                            else:
                                lmax = lmin + 30
                        if not np.isfinite(lmin):
                            lmin = lmax - 30

                        larr = 10**np.arange(lmin, lmax, 0.01)

                    # So, in general, the PDF array will not be square.
                    mu = np.log(Lh)
                    xx = np.log(larr)
                    mu[Lh==0] = 0
                    xx[larr==0] = 0
                    pdf = lognormal(xx[None,:], mu[:,None], sigma)

                    # Split apart the pieces by whether luminosity is increasing or decreasing
                    _lnL_, _dL_ = split_by_sign(lnL, dL_wpad)
                    _phi_, _dL_ = split_by_sign(dndlnL_sat, dL_wpad)
                    _ok_, _dL_ = split_by_sign(_ok, dL_wpad)
                    _pdf_, _dL_ = split_by_sign(pdf, dL_wpad)

                    # This is the selection function on (maybe) new `Lh` grid 
                    #fsel = self._get_fsel_winterp(z, selection_criteria, Lh, None)

                    #if type(fsel) != np.ndarray:
                    #    fsel = fsel * np.ones(Lh.size)

                    #_fsel_, _dL_ = split_by_sign(fsel, dL_wpad)

                    nchunks = len(_dL_)

                    phi_tot = np.zeros_like(larr)

                    for i in range(nchunks):
                        if not np.any(_ok_[i]==1):
                            continue
                        
                        if np.all(_dL_[i] > 0):
                            phi_tot += np.trapezoid(_phi_[i][_ok_[i]==1,None] * _pdf_[i][_ok_[i]==1,:],
                                x=_lnL_[i][_ok_[i]==1], axis=0)
                        else:
                            phi_tot += np.trapezoid(_phi_[i][_ok_[i]==1][-1::-1,None] * _pdf_[i][_ok_[i]==1][-1::-1,:],
                                x=_lnL_[i][_ok_[i]==1][-1::-1,None], axis=0)
                            
                    # Override `Lh`
                    Lh = larr.copy()
                    mask = np.zeros_like(larr)

                # Convert to masked arrays and be done
                phi_tot = np.where(phi_tot > 0, phi_tot, tiny_phi)
                lum = np.ma.array(Lh, mask=mask)
                phi = np.ma.array(phi_tot, mask=mask, fill_value=-np.inf)

                fsel = self._get_fsel_winterp(z, selection_criteria, Lh, Lh_orig)[:,1]
                phi *= fsel

                #assert np.all(np.diff(lum) > 0), f"problem with `lum` for pop={self.id_num}"
                if not np.all(np.diff(lum) > 0):
                    print('not all luminosities are ascending (sats)', lum)
                    mask = np.ones_like(Lh)
                    lum = np.ma.array(Lh, mask=mask)
                    phi = np.ma.array(tiny_phi * np.ones_like(Lh), mask=mask)
                    return lum, phi
                
                # Already in dn/dlog10(Mstell,sat)
                return lum, phi
            else:
                ##
                # Replace dndm
                dndm = dndlnL_sat / dmdlnL

        ##
        # If we made it here, there's no scatter. Life is a bit easier.
        # Still could be centrals or satellites but that's encoded in `dndm`.

        fsel = self._get_fsel_winterp(z, selection_criteria, Lh, None)[:,0]
        
        
        # Used to assert all dL > 0, but sometimes for very massive (and
        # mega-rare halos) we get negative values. This will get fixed 
        # in post.
        #assert np.all(dL >= 0), \
        #    "Need to revisit double-valued-ness problem in sigma=0 limit!" 

        phi_of_L = dndm * dmdlnL * fsel

        # Halos with L = 0 have no place on a log-L axis (ln L = -inf, so
        # dM/dlnL is NaN). Mask them as the scatter branches do (via _ok).
        mask = np.logical_not(_ok)
        phi_of_L = np.where(_ok, phi_of_L, 0.)
        
        lum = np.ma.array(Lh, mask=mask)
        phi = np.ma.array(phi_of_L, mask=mask, fill_value=tiny_phi)
        return lum, phi
        #self._phi_of_L[(z, x, window, cam, filters, dlam)] = lum, phi

        #return self._phi_of_L[(z, x, window, cam, filters, dlam)]

    def get_mag_lim(self, z, absolute=True, x=1600, band=None, units='Ang',
        window=1, load=True, raw=False, nebular_only=False, apply_dustcorr=False):
        """
        Compute the magnitude corresponding to the minimum mass threshold.
        """

        _x_, mags = self.get_mags(z, absolute=absolute, x=x, units=units, band=band,
            window=window, load=load, raw=raw,
            nebular_only=nebular_only, apply_dustcorr=apply_dustcorr)

        Mmin = self.get_Mmin(z)

        ok = np.isfinite(mags)
        return np.interp(Mmin, self.halos.tab_M[ok==1], mags[ok==1])

    def get_Mmax(self, z):
        # Doesn't have a setter because of how we do things in Composite.
        # Long story.
        return np.interp(z, self.halos.tab_z, self._tab_Mmax)

    @property
    def tab_Matom(self):
        if not hasattr(self, '_tab_Matom'):
            Mvir = lambda z: self.halos.VirialMass(z, 1e4, mu=self.pf['mu'])
            self._tab_Matom = np.array([Mvir(z) for z in self.halos.tab_z])
        return self._tab_Matom

    def get_Mmin(self, z):
        """
        Return minimum halo mass for given redshift `z`.

        .. note :: First makes interpolant over tabulated Mmin(z) grid, then
            calls that function on subsequent calls.

        """
        if not hasattr(self, '_func_Mmin'):
            self._func_Mmin = lambda z: \
                np.interp(z, self.halos.tab_z, self._tab_Mmin)

        return self._func_Mmin(z)

    @property
    def Mmin(self):
        if not hasattr(self, '_Mmin'):
            self._Mmin = lambda z: \
                np.interp(z, self.halos.tab_z, self._tab_Mmin)

        return self._Mmin

    @Mmin.setter
    def Mmin(self, value):
        if ismethod(value):
            self._Mmin = value
        else:
            self._tab_Mmin = value
            self._Mmin = lambda z: np.interp(z, self.halos.tab_z, self._tab_Mmin)

    def Mmax(self, z):
        # Doesn't have a setter because of how we do things in Composite.
        # Long story.
        return np.interp(z, self.halos.tab_z, self._tab_Mmax)

    @property
    def _tab_logMmin(self):
        if not hasattr(self, '_tab_logMmin_'):
            self._tab_logMmin_ = np.log(self._tab_Mmin)
        return self._tab_logMmin_

    @property
    def _tab_logMmax(self):
        if not hasattr(self, '_tab_logMmax_'):
            self._tab_logMmax_ = np.log(self._tab_Mmax)
        return self._tab_logMmax_

    @property
    def _loaded_guesses(self):
        if not hasattr(self, '_loaded_guesses_'):
            self._loaded_guesses_ = False
        return self._loaded_guesses_

    @_loaded_guesses.setter
    def _loaded_guesses(self, value):
        self._loaded_guesses_ = value

    @property
    def _tab_Mmin(self):
        if not hasattr(self, '_tab_Mmin_'):

            # First, compute threshold mass vs. redshift
            if self.pf['feedback_LW_guesses'] is not None and (not self._loaded_guesses):
                guess = self._guess_Mmin()
                if guess is not None:
                    self._tab_Mmin = guess
                    return self._tab_Mmin_

            if self.pf['pop_Mmin'] is not None:
                if ismethod(self.pf['pop_Mmin']) or \
                   (type(self.pf['pop_Mmin']) == FunctionType):
                    self._tab_Mmin_ = \
                        np.array(map(self.pf['pop_Mmin'], self.halos.tab_z))
                elif type(self.pf['pop_Mmin']) is np.ndarray:
                    self._tab_Mmin_ = self.pf['pop_Mmin']
                    assert self._tab_Mmin.size == self.halos.tab_z.size
                elif type(self.pf['pop_Mmin']) is str:
                    if self.pf['pop_Mmin'] == 'jeans':
                        self._tab_Mmin_ = \
                            np.array(map(self.cosm.JeansMass, self.halos.tab_z))
                    elif self.pf['pop_Mmin'] == 'filtering':
                        self._tab_Mmin_ = \
                            np.array(map(self.halos.FilteringMass, self.halos.tab_z))
                    else:
                        raise NotImplemented('help')
                else:
                    self._tab_Mmin_ = self.pf['pop_Mmin'] \
                        * np.ones_like(self.halos.tab_z)

            else:
                self._tab_Mmin_ = self.halos.VirialMass(
                    self.halos.tab_z, self.pf['pop_Tmin'], mu=self.pf['mu'])

            self._tab_Mmin_ = self._apply_lim(self._tab_Mmin_, 'min')

        return self._tab_Mmin_

    @_tab_Mmin.setter
    def _tab_Mmin(self, value):
        if ismethod(value):
            self._func_Mmin = value
            self._tab_Mmin_ = np.array([value(z) for z in self.halos.tab_z],
                dtype=float)
        elif type(value) in [int, float, np.float64]:
            self._tab_Mmin_ = value * np.ones_like(self.halos.tab_z)
        else:
            self._tab_Mmin_ = value

        self._tab_Mmin_ = self._apply_lim(self._tab_Mmin_, s='min')

    @property
    def _spline_ngtm(self):
        if not hasattr(self, '_spline_ngtm_'):
            # Need to setup spline for n(>M)
            log10_ngtm = np.log10(self.halos.tab_ngtm)
            not_ok = np.isinf(log10_ngtm)
            ok = np.logical_not(not_ok)

            log10_ngtm[ok==0] = -40.

            _spl = RectBivariateSpline(self.halos.tab_z,
               np.log10(self.halos.tab_M), log10_ngtm)
            self._spline_ngtm_  = \
                lambda z, log10M: 10**_spl(z, log10M).squeeze()

        return self._spline_ngtm_

    @property
    def _tab_n_Mmin(self):
        """
        Number of objects in each Mmin bin. Only use this for setting
        up Ensemble objects?
        """
        if not hasattr(self, '_tab_n_Mmin_'):

            # Interpolate halo abundances onto Mmin axis.
            ngtm_Mmin = np.array([self._spline_ngtm(self.halos.tab_z[i],
                np.log10(self._tab_Mmin)[i]) \
                    for i in range(self.halos.tab_z.size)])

            # Number of halos in this Mmin bin is just the difference
            # in N(M>Mmin) between two redshift steps.
            # Remember, though, that ngtm_Mmin is in *descending* order
            # since it rises with redshift, hence the minus sign.
            n_new = np.concatenate((-np.diff(ngtm_Mmin), [0.0]))

            self._tab_n_Mmin_ = n_new

        return self._tab_n_Mmin_

    @property
    def _tab_Mmin_floor(self):
        if not hasattr(self, '_tab_Mmin_floor_'):
            self._tab_Mmin_floor_ = self.halos.Mmin_floor(self.halos.tab_z)
        return self._tab_Mmin_floor_

    def _apply_lim(self, arr, s='min', zarr=None):
        """
        Adjust Mmin or Mmax so that Mmax > Mmin and/or obeys user-defined
        floor and ceiling.
        """
        out = None

        if zarr is None:
            zarr = self.halos.tab_z

        # Might need these if Mmin is being set dynamically
        if self.pf['pop_M{!s}_ceil'.format(s)] is not None:
            out = np.minimum(arr, self.pf['pop_M{!s}_ceil'.format(s)])
        if self.pf['pop_M{!s}_floor'.format(s)] is not None:
            out = np.maximum(arr, self.pf['pop_M{!s}_floor'.format(s)])
        if self.pf['pop_T{!s}_ceil'.format(s)] is not None:
            _f = lambda z: self.halos.VirialMass(z,
                self.pf['pop_T{!s}_ceil'.format(s)], mu=self.pf['mu'])
            _MofT = np.array(list(map(_f, zarr)))
            out = np.minimum(arr, _MofT)
        if self.pf['pop_T{!s}_floor'.format(s)] is not None:
            _f = lambda z: self.halos.VirialMass(z,
                self.pf['pop_T{!s}_floor'.format(s)], mu=self.pf['mu'])
            _MofT = np.array(list(map(_f, zarr)))
            out = np.maximum(arr, _MofT)

        if out is None:
            out = arr.copy()

        # Impose a physically-motivated floor to Mmin as a last resort,
        # by default this will be the Tegmark+ limit.
        if s == 'min':
            out = np.maximum(out, self._tab_Mmin_floor)

        return out

    @property
    def _done_setting_Mmax(self):
        if not hasattr(self, '_done_setting_Mmax_'):
            self._done_setting_Mmax_ = False
        return self._done_setting_Mmax_

    @property
    def _tab_Mmax(self):
        if not hasattr(self, '_tab_Mmax_'):

            # First, compute threshold mass vs. redshift
            t_limit = self.pf['pop_time_limit']
            m_limit = self.pf['pop_mass_limit']
            a_limit = self.pf['pop_abun_limit']
            e_limit = self.pf['pop_bind_limit']
            T_limit = self.pf['pop_temp_limit']

            if t_limit == 0:
                t_limit = None
            if e_limit == 0:
                e_limit = None

            if (t_limit is not None) or (m_limit is not None) or \
               (e_limit is not None) or (T_limit is not None) or \
               (a_limit is not None):

                M0x = self.pf['pop_initial_Mh']
                if (M0x == 0) or (M0x == 1):
                    zform, zfin, Mfin, raw = self.MassAfter()
                    new_data = self._sort_sam(self.zform,
                        zform, raw, sort_by='form')

                    self.tmp_data = new_data

                else:
                    zform, zfin, Mfin, raw = self.MassAfter(M0=M0x)
                    new_data = self._sort_sam(self.zform,
                        zform, raw, sort_by='form')

                # This is the redshift at which the first star-forming halo,
                # formed at (zi, M0), transitions to PopII.
                zmax = max(zfin)

                # This is the mass trajectory of a halo that forms at
                # initial_redshift with initial mass pop_initial_Mh
                # (in units of Mmin, defaults to 1).
                Moft_zi = lambda z: np.interp(z, zform, new_data['Mh'])

                # For each redshift, determine Mmax.
                Mmax = np.zeros_like(self.halos.tab_z)
                for i, z in enumerate(self.halos.tab_z):

                    # If we've specified a maximum initial mass halo, and
                    # we're at a redshift before that halo hits its limit.
                    # Or, we're using a time-limited model.
                    if ((M0x > 0) and (z > zmax)):
                        Mmax[i] = Moft_zi(z)
                    else:
                        Mmax[i] = 10**np.interp(z, zfin, np.log10(Mfin))

                self._tab_Mmax_ = Mmax

            elif self.pf['pop_Mmax'] is not None:
                if type(self.pf['pop_Mmax']) == FunctionType:
                    self._tab_Mmax_ = np.array(list(map(self.pf['pop_Mmax'], self.halos.tab_z)))

                elif type(self.pf['pop_Mmax']) == tuple:
                    extra = self.pf['pop_Mmax'][0]
                    assert self.pf['pop_Mmax'][1] == 'Mmin'

                    if type(extra) is FunctionType:
                        self._tab_Mmax_ = np.array(list(map(extra, self.halos.tab_z))) \
                            * self._tab_Mmin
                    else:
                        self._tab_Mmax_ = extra * self._tab_Mmin
                else:
                    self._tab_Mmax_ = self.pf['pop_Mmax'] * np.ones_like(self.halos.tab_z)

            elif self.pf['pop_Tmax'] is not None:
                Mvir = lambda z: self.halos.VirialMass(z, self.pf['pop_Tmax'],
                    mu=self.pf['mu'])
                self._tab_Mmax_ = np.array(list(map(Mvir, self.halos.tab_z)))

            else:
                # A suitably large number for (I think) any purpose
                self._tab_Mmax_ = 1e18 * np.ones_like(self.halos.tab_z)

            self._tab_Mmax_ = self._apply_lim(self._tab_Mmax_, s='max')
            self._tab_Mmax_ = np.maximum(self._tab_Mmax_, self._tab_Mmin)

        return self._tab_Mmax_

    @_tab_Mmax.setter
    def _tab_Mmax(self, value):
        if type(value) in [int, float, np.float64]:
            self._tab_Mmax_ = value * np.ones_like(self.halos.tab_z)
        else:
            self._tab_Mmax_ = value

    @property
    def _tab_sfr_mask(self):
        if not hasattr(self, '_tab_sfr_mask_'):
            # Mmin is like tab_z, make it like (z, M)
            # M is like tab_M, make it like (z, M)
            Mmin = np.array([self._tab_Mmin] * self.halos.tab_M.size).T
            Mmax = np.array([self._tab_Mmax] * self.halos.tab_M.size).T
            M = np.reshape(np.tile(self.halos.tab_M, self.halos.tab_z.size),
                    (self.halos.tab_z.size, self.halos.tab_M.size))

            mask = np.zeros((self.halos.tab_z.size, self.halos.tab_M.size),
                dtype=bool)
            mask[M < Mmin] = True
            mask[M > Mmax] = True
            mask[self.halos.tab_z > self.zform] = True
            mask[self.halos.tab_z < self.zdead] = True
            self._tab_sfr_mask_ = mask
        return self._tab_sfr_mask_

    def _ngtm_from_ham(self, z):
        if not hasattr(self, '_ngtm_from_ham_'):
            self._ngtm_from_ham_ = {}

        if z in self._ngtm_from_ham_:
            return self._ngtm_from_ham_[z]

        # Compute n(>m) from discrete set of halos.
        hist = self.pf['pop_histories']
        iz = np.argmin(np.abs(hist['z'] - z))
        _Mh_ = hist['Mh'][:,iz]
        nh = hist['nh'][:,iz]

        # Make ngtm so it looks like it came from self.halos
        self._ngtm_from_ham_[z] = np.zeros_like(self.halos.tab_M)
        for iM, _M_ in enumerate(self.halos.tab_M):
            self._ngtm_from_ham_[z][iM] = np.sum(nh[_Mh_ > _M_])

        return self._ngtm_from_ham_[z]

    def get_AUV(self, z, MUV):
        """
        Return extinction in rest-UV at redshift `z` for absolute magnitude(s)
        `MUV`.

        .. note :: Just a wrapper around `self.dust.AUV`, which is using
            empirical dust corrections.

        """
        return self.dust.get_attenuation(z, MUV)

    def run_abundance_match(self, z, Mh, uvlf=None, x=1600., units='Angstroms'):
        """
        These are the star-formation efficiencies derived from abundance
        matching.
        """

        if self.pf['pop_ham_z'] is not None:
            z_ham = self.pf['pop_ham_z']

            if hasattr(self, '_ham_results'):

                _Mh, _fstar = self._ham_results

                if not _Mh.size == Mh.size:
                    fstar = np.exp(np.interp(np.log(Mh), np.log(_Mh),
                        np.log(_fstar)))
                else:
                    fstar = _fstar

                # Enforce minimum mass
                fstar[Mh < self.get_Mmin(z)] = 0.0

                return fstar
        else:
            z_ham = z

        mags_obs = np.arange(self.pf['pop_mag_min'],
            self.pf['pop_mag_max']+self.pf['pop_mag_bin'], self.pf['pop_mag_bin'])

        # Poke PQ
        if uvlf is None:
            assert self.pf['pop_sfr_model'] in ['uvlf', 'ham']
            def uvlf(z, mag):
                _x_, _phi_ = self.get_lf(z, mags_obs)

                return np.interp(mag, _x_, _phi_)

        else:
            assert type(uvlf) is FunctionType, "Must supply `uvlf` as function!"

        mags = []
        for mag in mags_obs:
            mags.append(mag-self.get_AUV(z_ham, mag))

        # Mass function
        if self.pf['pop_histories'] is not None:
            iz = np.argmin(np.abs(self.pf['pop_histories']['z'] - z_ham))
            ngtm = self._ngtm_from_ham(z_ham)
        else:
            iz = np.argmin(np.abs(z_ham - self.halos.tab_z))
            ngtm = self.halos.tab_ngtm[iz]

        # Use dust-corrected magnitudes here
        LUV_dc = np.array([self.magsys.MAB_to_L(mag) for mag in mags])

        #assert self.pf['pop_lum_per_sfr'] is not None
        if self.pf['pop_lum_per_sfr'] is not None:
            L_per_sfr = self.pf['pop_lum_per_sfr']
        else:
            L_per_sfr = self.src.get_lum_per_sfr(x=x, units=units,
                units_out='erg/s/Hz')

        # Loop over luminosities and perform abundance match
        mh_of_mag = []
        fstar_tab = []
        for j, _mag_ in enumerate(mags_obs):

            # Number of galaxies with MUV <= _mag_
            int_phiM = quad(lambda xx: uvlf(z=z_ham, mag=xx), -np.inf,
                _mag_)[0]

            # Number density of halos at masses > M
            ngtM_spl = interp1d(np.log10(self.halos.tab_M),
                np.log10(ngtm), kind='linear', bounds_error=False)

            def to_min(logMh):
                int_nMh = 10**(ngtM_spl(logMh))[0]

                return abs(int_phiM - int_nMh)

            _Mh_ = 10**fsolve(to_min, 10., factor=0.001,
                maxfev=10000)[0]

            if self.pf['pop_histories'] is not None:
                # Compute mean MAR for halos in this bin?
                _Mh_hist = np.log10(self.pf['pop_histories']['Mh'][:,iz])
                ok = np.logical_and(_Mh_hist >= np.log10(_Mh_)-0.05,
                                    _Mh_hist <  np.log10(_Mh_)+0.05)
                MAR = np.mean(self.pf['pop_histories']['MAR_acc'][:,iz])
            else:
                MAR = 10**np.interp(np.log10(_Mh_), np.log10(self.halos.tab_M),
                    np.log10(self.halos.tab_MAR[iz,:]))

            MAR *= self.cosm.fbar_over_fcdm

            print('hi', j, _mag_, LUV_dc[j], int_phiM, ngtm)

            _fstar_ = LUV_dc[j] / L_per_sfr / MAR

            mh_of_mag.append(_Mh_)
            fstar_tab.append(_fstar_)

        ##
        # Interpolate results onto provided Mh
        fstar = 10**np.interp(np.log10(Mh), np.log10(mh_of_mag[-1::-1]),
            np.log10(fstar_tab[-1::-1]))

        # In this case, cache
        if self.pf['pop_ham_z'] is not None:
            self._ham_results = Mh, fstar

        # Enforce minimum mass
        fstar[Mh < self.get_Mmin(z)] = 0.0

        return fstar

    def get_ssfr(self, z, Ms):
        """
        Compute specific star formation rate.
        """

        if self.is_user_smhm:
            if self.pf['pop_ssfr'] is not None:
                func = self._get_function('pop_ssfr')
                return func(z=z, Ms=Ms)
            else:
                _Ms = self.get_fstar(z=z, Mh=self.halos.tab_M) \
                    * self.halos.tab_M
                Mh = np.interp(Ms, _Ms, self.halos.tab_M,
                    right=self.halos.tab_M.max())

                return self.get_sfr(z=z, Mh=Mh) / Ms
        else:
            raise NotImplemented('help')

    @property
    def tab_ssfr(self):
        """
        Table of specific star formation rate as a function of redshift and
        *stellar* mass.
        """

        if not hasattr(self, '_tab_ssfr_'):
            assert self.pf['pop_sfr_model'] == 'smhm-func'

            Ms = self.tab_fstar * self.halos.tab_M

            if self.pf['pop_ssfr'] is not None:
                # User-supplied sSFR(z, Ms): keep the per-redshift loop.
                ssfr = np.zeros((self.halos.tab_z.size, self.halos.tab_M.size))
                for i, z in enumerate(self.halos.tab_z):
                    ssfr[i,:] = self.get_ssfr(z=z, Ms=Ms[i])
            else:
                # get_ssfr maps Ms back to Mh by interpolating on the same
                # fstar(Mh) * Mh relation. Where that relation is strictly
                # increasing, the interpolation returns the halo mass grid
                # exactly, so the whole table is one 2-D SFR call.
                yy, xx = self._tab_Mz
                ssfr = self.get_sfr(z=xx, Mh=yy) * np.ones_like(yy) / Ms

                # Rows where Ms(Mh) isn't strictly increasing: do it the
                # original way.
                mono = np.all(np.diff(Ms, axis=1) > 0, axis=1)
                for i in np.flatnonzero(~mono):
                    z = self.halos.tab_z[i]
                    fstar = self.get_fstar(z=z, Mh=self.halos.tab_M)
                    ssfr[i,:] = self.get_ssfr(z=z, Ms=fstar * self.halos.tab_M)

            self._tab_ssfr_ = ssfr

        return self._tab_ssfr_

    @property
    def tab_sfr(self):
        """
        SFR tabulated as a function of redshift and halo mass.

            ..note:: Units are Msun/yr.

        This does NOT set the SFR to zero in halos with M < Mmin or M > Mmax!
        Doing so screws up spline fitting in SFR...but if we don't need the
        SFR function for anything...shouldn't we just do it?

        """
        if not hasattr(self, '_tab_sfr_'):

            if self.pf['pop_sfr_model'] == 'sfr-func':
                self._tab_sfr_ = \
                    np.zeros((self.halos.tab_z.size, self.halos.tab_M.size))

                for i, z in enumerate(self.halos.tab_z):

                    if z > self.zform:
                        continue

                    if z < self.zdead:
                        continue

                    # Should be a little careful here: need to go one or two
                    # steps past edge to avoid interpolation problems in SFRD.

                    # SF fueld by accretion onto halos already above threshold
                    #if self.pf['pop_sfr_above_threshold']:

                    if self.pf['pop_sfr_model'] == 'sfr-func':
                        self._tab_sfr_[i] = self.get_sfr(z=z, Mh=self.halos.tab_M)
                    else:
                        raise ValueError('shouldnt happen.')
            elif self.pf['pop_sfr_model'] == 'sfr-tab':
                self._tab_sfr_ = self.pf['pop_sfr']
                assert self._tab_sfr_.shape == \
                    (self.halos.tab_z.size, self.halos.tab_M.size)
            elif self.pf['pop_sfr_model'] == '21cmfast':
                Mb = self.cosm.fbar_over_fcdm * self.halos.tab_M
                fst = self.tab_fstar
                tstar = self.pf['pop_tstar']
                H = self.cosm.HubbleParameter(self.halos.tab_z) * s_per_yr
                self._tab_sfr_ = np.array([Mb * fst[i] * H[i] / tstar \
                    for i in range(H.size)])
            elif self.pf['pop_sfr_model'] == 'smhm-func':
                Ms = self.tab_fstar * self.halos.tab_M
                self._tab_sfr_ = self.tab_ssfr * Ms
            elif self.is_quiescent:
                self._tab_sfr_ = \
                    np.zeros((self.halos.tab_z.size, self.halos.tab_M.size))
            else:
                self._tab_sfr_ = self._tab_eta \
                    * self.cosm.fbar_over_fcdm \
                    * self.halos.tab_MAR * self.tab_fstar

            #self._tab_sfr_mask_ = np.zeros_like(self._tab_sfr_, dtype=bool)

            # Why am I getting a NaN?
            isnan = np.isnan(self._tab_sfr_)

            if isnan.sum() > 1 and self.pf['debug']:
                # Find bounds in redshift and mass?
                i_nan = np.argwhere(isnan==1)
                x, y = i_nan.T
                i_zlo = np.argmin(x)
                i_zhi = np.argmax(x)
                i_Mlo = np.argmin(y)
                i_Mhi = np.argmax(y)

                zlo = self.halos.tab_z[i_zlo]
                zhi = self.halos.tab_z[i_zhi]
                Mlo = self.halos.tab_M[i_Mlo]
                Mhi = self.halos.tab_M[i_Mhi]

                print("WARNING: {} Nans detected in _tab_sfr_".format(isnan.sum()))
                print("WARNING: Found in range {}<=z<={} and {}<=Mh<={}".format(zlo,
                    zhi, Mlo, Mhi))
                print("Note: pop_sfr_model={}".format(self.pf['pop_sfr_model']))

            self._tab_sfr_[isnan] = 0.
            self._tab_sfr_ *= ~self._tab_sfr_mask

        return self._tab_sfr_

    def get_nh_active(self, z):
        """
        Compute number of active halos at given redshift `z`.
        """
        if not hasattr(self, '_nactive'):
            self._func_nactive = interp1d(self.halos.tab_z, self.tab_nh_active,
                kind=self.pf['pop_interp_sfrd'])
        return self._func_nactive(z)

    @property
    def tab_nh_active(self):
        if not hasattr(self, '_tab_nh_active_'):
            self._tab_nh_active_ = np.ones_like(self.halos.tab_z)

            lnM = np.log(self.halos.tab_M)

            # Loop from high-z to low-z
            for k, z in enumerate(self.halos.tab_z[-1::-1]):

                i = self.halos.tab_z.size - k - 1

                #if not self.pf['pop_sfr_above_threshold']:
                #    break

                if z > self.zform:
                    continue

                integrand = self.halos.tab_dndlnm[i] * self.tab_focc[k,:]

                # Mmin and Mmax will never be exactly on Mh grid points
                # so we interpolate to more precisely determine SFRD.

                c1 = self.halos.tab_M >= self._tab_Mmin[i]
                c2 = self.halos.tab_M <= self._tab_Mmax[i]
                ok = np.logical_and(c1, c2)

                if self._tab_Mmin[i] == self._tab_Mmax[i]:
                    self._tab_nh_active_[i] = 0

                    # We 'break' here because once Mmax = Mmin, PopIII
                    # should be gone forever.

                    if z < self.zform:#self.pf['initial_redshift']:
                        break
                    else:
                        continue

                # This can happen if Mmin and Mmax are within the same mass bin,
                # or if they straddle a single mass bin. Need to be a bit careful.
                if ok.sum() in [0, 1]:
                    i1 = np.argmin(np.abs(self.halos.tab_M - self._tab_Mmin[i]))
                    if self.halos.tab_M[i1] > self._tab_Mmin[i]:
                        i1 -= 1
                    i2 = i1 + 1

                    # Trapezoid here we come
                    b = self._tab_logMmax[i] - self._tab_logMmin[i]

                    M1 = self._tab_logMmin[i]
                    M2 = self._tab_logMmax[i]
                    y1 = np.interp(M1, [np.log(self.halos.tab_M[i1]), np.log(self.halos.tab_M[i2])],
                        [integrand[i1], integrand[i2]])
                    y2 = np.interp(M2, [np.log(self.halos.tab_M[i1]), np.log(self.halos.tab_M[i2])],
                        [integrand[i1], integrand[i2]])

                    h = abs(y2 - y1)

                    self._tab_nh_active_[i] = 0.5 * b * (y1 + y2)

                    continue

                # Otherwise, do the normal thing.
                #if ok.sum() == 1:
                #    iok = [np.argwhere(ok).squeeze()]
                #else:
                iok = np.argwhere(ok).squeeze()

                Mlo1 = min(iok)
                Mhi1 = max(iok)
                Mlo2 = Mlo1 - 1
                Mhi2 = Mhi1 + 1

                # This happens if Mmin and Mmax straddle a mass bin
                if ok.sum() == 1:
                    raise ValueError('help')
                    b = np.log(self.halos.tab_M[Mlo1+1]) - np.log(self.halos.tab_M[Mlo1])
                    #h = abs(integrand[Mlo1+1] - integrand[Mlo1])
                    #b = self.halos.lnM[Mlo1] - self.self.halos.lnM[Mlo1+1]

                    M1 = self._tab_logMmin[i]
                    M2 = self._tab_logMmax[i]
                    y1 = np.interp(M1, [np.log(self.halos.tab_M[i1]), np.log(self.halos.tab_M[i2])],
                        [integrand[i1], integrand[i2]])
                    y2 = np.interp(M2, [np.log(self.halos.tab_M[i1]), np.log(self.halos.tab_M[i2])],
                        [integrand[i1], integrand[i2]])

                    h = abs(y2 - y1)

                    tot = 0.5 * b * h
                else:
                    # This is essentially an integral from Mlo1 to Mhi1
                    tot = np.trapezoid(integrand[ok], x=np.log(self.halos.tab_M[ok]))
                integ_lo = np.trapezoid(integrand[Mlo2:Mhi1+1],
                    x=np.log(self.halos.tab_M[Mlo2:Mhi1+1]))

                # Interpolating over lower integral bound
                sfrd_lo = np.interp(self._tab_logMmin[i],
                    [np.log(self.halos.tab_M[Mlo2]), np.log(self.halos.tab_M[Mlo1])],
                    [integ_lo, tot]) - tot

                if Mhi2 >= self.halos.tab_M.size:
                    sfrd_hi = 0.0
                else:
                    integ_hi = np.trapezoid(integrand[Mlo1:Mhi2+1],
                        x=np.log(self.halos.tab_M[Mlo1:Mhi2+1]))
                    sfrd_hi = np.interp(self._tab_logMmax[i],
                        [np.log(self.halos.tab_M[Mhi1]), np.log(self.halos.tab_M[Mhi2])],
                        [tot, integ_hi]) - tot

                self._tab_nh_active_[i] = tot + sfrd_lo + sfrd_hi

            self._tab_nh_active_ *= 1. / cm_per_mpc**3

        return self._tab_nh_active_

    @property
    def tab_sfrd_total(self):
        """
        SFRD as a function of redshift.

            ..note:: Units are Msun/yr/cMpc^3.

        """

        if not hasattr(self, '_tab_sfrd_total_'):
            tab_z = self.halos.tab_z
            lnM = np.log(self.halos.tab_M)

            live = (tab_z <= self.zform) & (tab_z > self.zdead)

            if self.is_central_pop:
                integ = (self.tab_sfr * self.halos.tab_dndlnm
                    * self.tab_focc)[live]
                kw = dict(x=lnM)
            else:
                # Subhalos per subhalo mass, summed over central halos, for
                # all redshifts at once. tab_dndlnm_sub is (central, sat).
                # This is trapezoid(dndlnm_c[:,None] * sub, dx, axis=0) for
                # each redshift, written as a matrix product.
                sub = self.halos.tab_dndlnm_sub
                dndlnm_c = (self.halos.tab_dndm * self.halos.tab_M)[live]
                n_sub = self.halos.dlnm * (dndlnm_c @ sub
                    - 0.5 * (dndlnm_c[:,:1] * sub[0] + dndlnm_c[:,-1:] * sub[-1]))

                integ = (self.tab_sfr * self.tab_focc * self.tab_fsurv)[live] \
                    * n_sub
                kw = dict(dx=self.halos.dlnm)

            # SFRD above each halo mass, for every live redshift.
            tot = np.trapezoid(integ, axis=1, **kw)
            cumtot = cumulative_trapezoid(integ, axis=1, initial=0.0, **kw)
            above = tot[:,None] - cumtot

            lnMmin = np.log(self._tab_Mmin[live])
            lnMmax = np.log(self._tab_Mmax[live])

            self._tab_sfrd_total_ = np.zeros_like(tab_z)
            self._tab_sfrd_total_[live] = [
                np.interp(lo, lnM, row) - np.interp(hi, lnM, row)
                for lo, hi, row in zip(lnMmin, lnMmax, above)]

        return self._tab_sfrd_total_

    def get_sfrd_in_mag_range(self, z, lo=None, hi=-17, absolute=True, x=1600,
        band=None, units='Angstrom', window=1, load=True, raw=False, nebular_only=False,
        apply_dustcorr=False):
        """
        Return SFRD integrated above some limiting magnitude.

        .. note :: Relatively crude at this stage. No interpolation, just
            using nearest grid points in (z, Mh) space.

        Parameters
        ----------
        z : int, float
            Redshift.
        lo, hi : int, float
            Magnitude cuts of interest.
        absolute : bool
            If True, interpret `mag` as an absolute AB magnitude.

        Returns
        -------
        SFRD in units of Msun/yr/cMpc^3.
        """

        _x_, mags = self.get_mags(z, absolute=absolute, x=x, band=band, units=units,
            window=window, load=load, raw=raw,
            nebular_only=nebular_only, use_tabs=False)

        #Mh = self.get_mass(z, kind='halo')
        Mh = self.halos.tab_M

        if hi is not None:
            Mlo = Mh[np.argmin(np.abs(mags - hi))]
        else:
            Mlo = 0

        if lo is not None:
            Mhi = Mh[np.argmin(np.abs(mags - lo))]
        else:
            Mhi = None

        return self.get_sfrd_in_mass_range(z, Mlo=Mlo, Mhi=Mhi)

    def get_sfrd_in_sfr_range(self, z, lo=None, hi=None):
        """
        Return SFRD integrated above some limiting SFR.

        .. note :: Relatively crude at this stage. No interpolation, just
            using nearest grid points in (z, Mh) space.

        Parameters
        ----------
        z : int, float
            Redshift.
        lo, hi : int, float
            Magnitude cuts of interest.

        Returns
        -------
        SFRD in units of Msun/yr/cMpc^3.
        """

        Mh = self.halos.tab_M
        sfr = self.get_sfr(z=z, Mh=Mh)

        if hi is not None:
            Mhi = Mh[np.argmin(np.abs(sfr - hi))]
        else:
            Mhi = None

        if lo is not None:
            Mlo = Mh[np.argmin(np.abs(sfr - lo))]
        else:
            Mlo = 0

        return self.get_sfrd_in_mass_range(z, Mlo=Mlo, Mhi=Mhi)

    def get_sfrd_in_mass_range(self, z, Mlo, Mhi=None):
        """
        Compute SFRD within given halo mass range, [Mlo, Mhi], each in Msun.

        .. note :: Relatively crude at this stage. No interpolation, just
            using nearest grid points in (z, Mh) space.

        Returns
        -------
        SFRD in units of Msun/yr/cMpc^3.
        """

        # Check for exact match
        iz = np.argmin(np.abs(z - self.halos.tab_z))
        if abs(self.halos.tab_z[iz] - z) < ztol:
            exact_match = True
        else:
            exact_match = False

        ok = ~self._tab_sfr_mask

        if self.is_central_pop:
            integrand = ok * self.tab_sfr * self.halos.tab_dndlnm * self.tab_focc

            if not exact_match and self.halos.tab_z[iz] > z:
                iz -= 1

            ilo = np.argmin(np.abs(self.halos.tab_M - Mlo))
            if Mhi is None:
                ihi = self.halos.tab_M.size
            else:
                ihi = np.argmin(np.abs(self.halos.tab_M - Mhi))

            zlo = self.halos.tab_z[iz]
            zhi = self.halos.tab_z[iz+1]

            _sfrd_lo = np.trapezoid(integrand[iz,ilo:ihi+1],
                x=np.log(self.halos.tab_M[ilo:ihi+1]))

            if not exact_match:
                _sfrd_hi = np.trapezoid(integrand[iz+1,ilo:ihi+1],
                    x=np.log(self.halos.tab_M[ilo:ihi+1]))

                _sfrd = np.interp(z, [zlo, zhi], [_sfrd_lo, _sfrd_hi])
            else:
                _sfrd = _sfrd_lo
        else:
            if not exact_match and self.halos.tab_z[iz] > z:
                iz = max(0, iz - 1)
                zint = iz, iz+1
            else:
                zint = iz,

            _sfrd_ = []
            for _iz in zint:
                fsurv = self.tab_fsurv[_iz,:]
                focc  = self.tab_focc[_iz,:]

                #  Need to sum up all subhalos over central population
                dndlnm_cen = self.halos.tab_dndm[_iz,:] * self.halos.tab_M

                # Generate total SFR from all satellites for each central
                sfr_sat = np.zeros_like(self.halos.tab_M)
                for j, Mc in enumerate(self.halos.tab_M):

                    # focc independent of central galaxy
                    dndlnm = self.halos.tab_dndlnm_sub[j,:] \
                        * focc * fsurv

                    # SFR contains mass cut off
                    sfr_sat[j] = np.trapezoid(dndlnm * self.tab_sfr[_iz,:],
                        x=np.log(self.halos.tab_M))

                _sfrd_.append(np.trapezoid(dndlnm_cen * sfr_sat,
                    x=np.log(self.halos.tab_M)))

            # Interpolate maybe
            if len(zint) > 1:
                _sfrd = np.interp(z, self.halos.tab_z[zint[0]:zint[0]+2],
                    _sfrd_)
            else:
                _sfrd = _sfrd_[0]

        return _sfrd

    @property
    def tab_focc(self):
        if not hasattr(self, '_tab_focc_'):
            yy, xx = self._tab_Mz
            focc = self.get_focc(z=xx, Mh=yy)

            if type(focc) in [int, float, np.float64]:
                self._tab_focc_ = focc * np.ones_like(self.halos.tab_dndm)
            else:
                self._tab_focc_ = focc

            if self.pf['pop_Mmax'] is not None:
                self._tab_focc_[yy > self.pf['pop_Mmax']] = 0
            if self.pf['pop_Mmin'] is not None:
                self._tab_focc_[yy < self.pf['pop_Mmin']] = 0

            self._tab_focc_ = np.minimum(self._tab_focc_, 1)
            self._tab_focc_ = np.maximum(self._tab_focc_, 0)

        return self._tab_focc_

    @property
    def tab_fsurv(self):
        if not hasattr(self, '_tab_fsurv_'):
            yy, xx = self._tab_Mz
            fsurv = self.get_fsurv(z=xx, Mh=yy)

            if type(fsurv) in [int, float, np.float64]:
                self._tab_fsurv_ = fsurv * np.ones_like(self.halos.tab_dndm)
            else:
                self._tab_fsurv_ = fsurv

            #if self.pf['pop_fsurv_inv']:
            #    self._tab_fsurv_ = 1. - self._tab_fsurv_

        return self._tab_fsurv_

    #@tab_fsurv.setter
    #def tab_fsurv(self, value):
    #    if self.pf['pop_fsurv_inv']:
    #        self._tab_fsurv_ = 1 - value
    #    else:
    #        self._tab_fsurv_ = value

    def get_smhm(self, **kwargs):
        if self.pf['pop_sfr_model'] in ['smhm-func']:
            return self.get_fstar(**kwargs)
        else:
            return -np.inf

    def get_sfe(self, **kwargs):
        """ Just a wrapper around `get_fstar`. """
        return self.get_fstar(**kwargs)

    def get_fstar(self, **kwargs):
        """
        Compute star formation efficiency (SFE).

        .. note :: Takes keyword arguments only (see below).

        Parameters
        ----------
        z : int, float
            Redshift
        Mh : int, float, np.ndarray
            Halo mass(es) in Msun.

        Returns
        -------
        Star formation efficiency (dimensionless) as a function of halo mass.

        """

        #if hasattr(self, '_get_fstar'):
        #    return self._get_fstar(**kwargs)
        
        if hasattr(self, '_get_fstar'):
            return self._memo_zM('fstar', self._get_fstar, kwargs)

        if self.pf['pop_sfr_model'] in ['uvlf', 'ham']:
            if type(kwargs['z']) == np.ndarray:

                if hasattr(self, '_sfe_ham'):
                    return self._sfe_ham(kwargs['z'], kwargs['Mh'])

                #
                z = np.unique(kwargs['z'])
                Mh = kwargs['Mh']

                if Mh.ndim == 2:
                    fstar = np.zeros_like(Mh)
                else:
                    fstar = np.zeros((z.size, Mh.size))

                pb = ProgressBar(z.size, use=self.pf['progress_bar'],
                    name='ham')
                pb.start()
                for iz, _z_ in enumerate(z):
                    if Mh.ndim == 1:
                        fstar[iz,:] = self.run_abundance_match(z=_z_, Mh=Mh)
                    else:
                        fstar[:,iz] = self.run_abundance_match(z=_z_,
                            Mh=Mh[:,iz])

                    pb.update(iz)

                pb.finish()

                return fstar
            else:
                return self.run_abundance_match(z=kwargs['z'],
                    Mh=kwargs['Mh'])
        else:
            if not self.pf['pop_star_formation']:
                self._get_fstar = lambda **kwargs: 0.0
                return self._get_fstar(**kwargs)


            ##
            # Some models based on mass-loading factor, convert to fstar
            if self.pf['pop_mlf'] is not None:
                _func = self._get_function('pop_mlf')

                func = lambda **kwargs: self.get_fshock(**kwargs) \
                    / ((1. / self.pf['pop_fstar_max'] + _func(**kwargs)))
            ##
            # fstar itself, easy.
            elif self.pf['pop_fstar'] is not None:
                func = self._get_function('pop_fstar')
            else:
                raise ValueError('Unrecognized data type for pop_fstar!')

            # Boost factor is to do metallicity dependent effects without
            # having to adjust fstar parameters
            if self.pf['pop_calib_lum'] is not None:
                assert self.pf['pop_ssp'] == False
                wave = self.pf['pop_calib_wave']
                boost = self.pf['pop_calib_lum'] \
                    / self.src.get_lum_per_sfr(x=wave, units='Angstrom')
            else:
                boost = 1.

            _func_ = lambda **kwargs: func(**kwargs) * boost
            self._get_fstar = _func_

            return self._get_fstar(**kwargs)

    #@cached_property
    #def tab_yield_per_sfr(self):
    #    # Need this to avoid inheritance issue with GalaxyAggregate
    #    #if not hasattr(self, '_yield_per_sfr'):

    #    #if type(self.rad_yield) is FunctionType:
    #    #    self._yield_per_sfr = self.rad_yield()
    #    #else:
    #    #    self._yield_per_sfr = self.rad_yield

    #

    #    return self._yield_per_sfr


    @property
    def _tab_Mz(self):
        if not hasattr(self, '_tab_Mz_'):
            yy, xx = np.meshgrid(self.halos.tab_M, self.halos.tab_z)
            self._tab_Mz_ = yy, xx
        return self._tab_Mz_

    @property
    def tab_fstar(self):
        if not hasattr(self, '_tab_fstar_'):
            yy, xx = self._tab_Mz
            # Should be like tab_dndm
            if self.is_uvlf_parametric:
                self._tab_fstar_ = np.zeros_like(yy)
                for i, _z_ in enumerate(self.halos.tab_z):
                    self._tab_fstar_[i] = self.get_sfe(z=_z_, Mh=self.halos.tab_M)
            else:
                self._tab_fstar_ = self.get_sfe(z=xx, Mh=yy) * np.ones_like(yy)

        return self._tab_fstar_

    def _SAM(self, z, y):
        if self.pf['pop_sam_nz'] == 1:
            return self._SAM_1z(z, y)
        elif self.pf['pop_sam_nz'] == 2:
            return self._SAM_2z(z, y)
        else:
            raise NotImplementedError('No SAM with nz={}'.format(\
                self.pf['pop_sam_nz']))

    def _SAM_jac(self, z, y): # pragma: no cover
        if self.pf['pop_sam_nz'] == 1:
            return self._SAM_1z_jac(z, y)
        elif self.pf['pop_sam_nz'] == 2:
            return self._SAM_2z_jac(z, y)
        else:
            raise NotImplementedError('No SAM with nz={}'.format(\
                self.pf['pop_sam_nz']))

    def _SAM_1z(self, z, y):
        """
        Simple semi-analytic model for the components of galaxies.

        Really just the right-hand sides of a set of ODEs describing the
        rate of change in the halo mass, stellar mass, and metal mass.
        Other elements can be added quite easily.

        All terms have units of per year. The last equation is simply
        the evolution of time wrt redshift.

        Parameters
        ----------
        z : int, float
            current redshift
        y : array
            halo mass, gas mass, stellar mass, gas-phase metallicity

        Returns
        -------
        An updated array of y-values.

        """

        Mh, Mg, Mst, MZ, cMst, Mbh = y

        kw = {'z':z, 'Mh': Mh, 'Ms': Mst, 'Mg': Mg, 'MZ': MZ,
            'cMst': cMst, 'Mbh': Mbh}

        # Assume that MZ, Mg, and Mstell acquired *not* by smooth inflow
        # is same fraction of accreted mass as fractions in this halo
        # right now

        fb = self.cosm.fbar_over_fcdm

        # Convert from s/dz to yr/dz
        dtdz_s = -self.cosm.dtdz(z)
        dtdz = dtdz_s / s_per_yr

        # Splitting up the inflow. P = pristine.
        # Units = Msun / yr -> Msun / dz
        #if self.pf['pop_sfr_model'] in ['sfe-func']:
        PIR = fb * self.get_mar(z, Mh) * dtdz
        #NPIR = fb * self.get_MDR(z, Mh) * dtdz
        MGR = np.atleast_1d(self.MGR(z, Mh))
        #else:
        #    PIR = NPIR = MGR = 0.0

        # Measured relative to baryonic inflow
        Mb = fb * Mh
        Zfrac = self.pf['pop_acc_frac_metals'] * (MZ / Mb)
        Sfrac = self.pf['pop_acc_frac_stellar'] * (Mst / Mb)
        Gfrac = self.pf['pop_acc_frac_gas'] * (Mg / Mb)

        # Need SFR per dz
        if not self.pf['pop_star_formation']:
            fstar = SFR = 0.0
        elif self.pf['pop_sfr'] is None:
            fstar = self.get_sfe(**kw)
            SFR = PIR * fstar
        else:
            fstar = 1e-10
            SFR = self.get_sfr(**kw) * dtdz

        # "Quiet" mass growth
        #fsmooth = self.fsmooth(**kw)

        # Eq. 1: halo mass.
        y1p = MGR * dtdz

        # Eq. 2: gas mass
        if self.pf['pop_sfr'] is None:
            y2p = PIR * (1. - SFR/PIR) #+ NPIR * Gfrac
        else:
            y2p = PIR * (1. - fstar) #+ NPIR * Gfrac

        # Add option of parameterized stifling of gas supply, and
        # ejection of gas.

        if self._done_setting_Mmax:
            Mmax = self.get_Mmax(z)
        else:
            Mmax = np.inf

        # Eq. 3: stellar mass
        Mmin = self.get_Mmin(z)
        if (Mh < Mmin) or (Mh > Mmax):
            y3p = SFR = np.array([0.0])
        else:
            y3p = SFR * (1. - self.pf['pop_mass_yield']) #+ NPIR * Sfrac

        # Eq. 4: metal mass -- constant return per unit star formation for now
        if self.pf['pop_enrichment']:
            y4p = self.pf['pop_mass_yield'] * self.pf['pop_metal_yield'] * SFR \
                * (1. - self.pf['pop_mass_loss']) #\
                #+ NPIR * Zfrac
        else:
            y4p = np.array([0.0])

        if (Mh < Mmin) or (Mh > Mmax):
            y5p = np.array([0.0])
        else:
            y5p = SFR #+ NPIR * Sfrac

        # BH accretion rate
        if self.pf['pop_bh_formation']:
            if self.pf['pop_bh_facc'] is not None:
                y6p = self.pf['pop_bh_facc'] * PIR
            else:

                eta = self.pf['pop_eta']
                fduty = self.pf['pop_fduty']
                if Mbh > 0:
                    y6p = Mbh * dtdz_s * fduty * (1. - eta) / eta / t_edd
                else:
                    y6p = np.array([0.0])

        else:
            y6p = np.array([0.0])

        # Stuff to add: parameterize metal yield, metal escape, star formation
        # from reservoir? How to deal with Mmin(z)? Initial conditions (from PopIII)?

        #print(y1p, y2p, y3p, y4p, y5p, y6p)
        results = [y1p, y2p, y3p, y4p, y5p, y6p]

        return np.array(results)

    def _SAM_1z_jac(self, z, y): # pragma: no cover
        """
        Jacobian for _SAM_1z
        """

        print('jac!', z, y)

        Mh, Mg, Mst, MZ, cMst, Mbh = y

        kw = {'z':z, 'Mh': Mh, 'Ms': Mst, 'Mg': Mg, 'MZ': MZ,
            'cMst': cMst, 'Mbh': Mbh}

        # Assume that MZ, Mg, and Mstell acquired *not* by smooth inflow
        # is same fraction of accreted mass as fractions in this halo
        # right now

        fb = self.cosm.fbar_over_fcdm

        # Convert from s/dz to yr/dz
        dtdz_s = -self.cosm.dtdz(z)
        dtdz = dtdz_s / s_per_yr

        # Splitting up the inflow. P = pristine.
        # Units = Msun / yr -> Msun / dz
        #if self.pf['pop_sfr_model'] in ['sfe-func']:
        PIR = fb * self.get_mar(z, Mh) * dtdz
        #NPIR = fb * self.get_MDR(z, Mh) * dtdz
        #else:
        #    PIR = NPIR = 0.0 # unused

        # Measured relative to baryonic inflow
        Mb = fb * Mh
        Zfrac = self.pf['pop_acc_frac_metals'] * (MZ / Mb)
        Sfrac = self.pf['pop_acc_frac_stellar'] * (Mst / Mb)
        Gfrac = self.pf['pop_acc_frac_gas'] * (Mg / Mb)

        # Need SFR per dz
        #if not self.pf['pop_star_formation']:
        #    fstar = SFR = 0.0
        #elif self.pf['pop_sfr'] is None:
        #    fstar = lambda _Mh: self.SFE(z=kw['z'], Mh=_Mh)
        #    SFR = lambda _Mh: PIR(_Mh) * fstar(_Mh)
        #else:
        #    fstar = 1e-10
        #    SFR = lambda _Mh: self.sfr(z=kw['z'], Mh=_Mh) * dtdz

        # Need SFR per dz
        if not self.pf['pop_star_formation']:
            fstar = SFR = 0.0
        elif self.pf['pop_sfr'] is None:
            fstar = self.get_sfe(**kw)
            SFR = PIR * fstar
        else:
            fstar = 1e-10
            SFR = self.get_sfr(**kw) * dtdz

        # "Quiet" mass growth
        #fsmooth = self.fsmooth(**kw)

        # Eq. 1: halo mass.
        _y1p = lambda _Mh: self.MGR(z, _Mh) * dtdz
        y1p = nd.Derivative(_y1p)(Mh)

        # Eq. 2: gas mass
        if self.pf['pop_sfr'] is None:
            y2p = PIR * (1. - SFR/PIR) #+ NPIR * Gfrac
        else:
            y2p = PIR * (1. - fstar) #+ NPIR * Gfrac

        #_yp = lambda _Mh: self.MGR(z, _Mh) * dtdz
        #y2p = derivative(_yp2, Mh)

        # Add option of parameterized stifling of gas supply, and
        # ejection of gas.

        if self._done_setting_Mmax:
            Mmax = self.get_Mmax(z)
        else:
            Mmax = np.inf

        # Eq. 3: stellar mass
        Mmin = self.get_Mmin(z)
        if (Mh < Mmin) or (Mh > Mmax):
            y3p = SFR = 0.
        else:
            y3p = SFR * (1. - self.pf['pop_mass_yield']) + NPIR * Sfrac

        # Eq. 4: metal mass -- constant return per unit star formation for now
        y4p = self.pf['pop_mass_yield'] * self.pf['pop_metal_yield'] * SFR \
            * (1. - self.pf['pop_mass_loss']) \
            + NPIR * Zfrac

        if (Mh < Mmin) or (Mh > Mmax):
            y5p = 0.
        else:
            y5p = SFR + NPIR * Sfrac

        # Add BHs
        if self.pf['pop_bh_formation']:
            if self.pf['pop_bh_facc'] is not None:
                y6p = self.pf['pop_bh_facc'] * PIR
            else:

                C = dtdz_s * 4.0 * np.pi * G * m_p / sigma_T / c

                if self.pf['pop_bh_seed_mass'] is not None:
                    Mseed = self.pf['pop_bh_seed_mass']
                elif self.pf['pop_bh_seed_eff'] is not None:
                    Mseed = self.pf['pop_bh_seed_eff'] * Mg
                else:
                    Mseed = self.pf['pop_bh_seed_ratio'] * Mmin

                # Form new BHs
                if (Mh >= Mmin) and (Mbh == 0.0):
                    y6p = Mseed * C
                elif Mbh > 0:
                    # Eddington-limited growth. Remember Mbh is really
                    # just the accreted mass so we need to add in the seed mass.
                    y6p = C * (Mbh + Mseed)
                else:
                    y6p = 0.0

        else:
            y6p = 0.0

        # Remember that we're building a matrix. Columns:
        # [Mh, Mg, Mst, MZ, cMst, Mbh]
        # First, for testing, just do diagonal elements.
        results = [y1p, 0.0, 0.0, 0.0, 0.0, 0.0]

        return np.diag(results)

    def _SAM_2z(self, z, y): # pragma: no cover
        raise NotImplemented('Super not done with this!')

        Mh, Mg_cgm, Mg_ism_c, Mg_ism_h, Mst, MZ_ism, MZ_cgm = y

        kw = {'z':z, 'Mh': Mh, 'Ms': Mst, 'Mg': Mg}

        #
        fstar = self.get_sfe(**kw)
        tstar = 1e7 * s_per_yr

        Mdot_h = -1. * self.get_mar(z, Mh) * self.cosm.dtdz(z) / s_per_yr

        # Need cooling curve here eventually.
        Z_cgm = MZ_cgm / Mg_cgm
        Mdot_precip = 0. # Mg_cgm

        # Eq. 1: halo mass.
        y1p = Mh_dot

        # Eq. 2: CGM mass
        # Pristine inflow + gas injected from galaxy winds / SN
        # - precipitation rate - losses from halo
        y2p = y1p * self.pf['pop_fstall']

        # Eq. 3: Hot ISM gas mass
        # Winds and SN, gas precipitated from CGM?
        y3p = y1p * (1. - self.pf['pop_fstall'])

        # Eq. 4: Cold ISM gas mass
        # Pristine inflow + hot ISM cooled off - star formation
        y4p = y1p * (1. - self.pf['pop_fstall'])

        # Eq. 5: Star formation
        Mmin = self.get_Mmin(z)
        if Mh < Mmin:
            y5p = 0.
        else:
            y5p = fstar * (self.cosm.fbar_over_fcdm * y1p * (1. - self.pf['pop_fstall']) \
                + (self.pf['pop_fstar_rec'] / fstar) * Mg_ism_c / tstar)

        # Eq. 4: metal mass -- constant return per unit star formation for now
        # Could make a PHP pretty easily.
        y6p = self.pf['pop_metal_yield'] * y3p * (1. - self.pf['pop_mass_loss'])

        results = [y1p, y2p, y3p, y4p]

        return np.array(results)

    def get_duration(self, zend=6.):
        """
        Calculate the duration of this population, i.e., time it takes to get
        from formation redshift to Mmax.
        """

        zform, zfin, Mfin, raw = self.MassAfter(M0=self.pf['pop_initial_Mh'])

        duration = []
        for i, zf in enumerate(zfin):
            duration.append(self.cosm.LookbackTime(zf, zform[i]) / s_per_yr / 1e6)

        duration = np.array(duration)

        # This is not quite what Rick typically plots -- his final masses are
        # those at z=6, and many of those halos will have been forming PopII
        # stars for awhile.

        # So, compute the final halo mass, including time spent after Mh > Mmax.
        Mend = []
        for i, z in enumerate(zform):

            new_data = self._sort_sam(z, zform, raw, sort_by='form')

            Mend.append(np.interp(zend, zform, new_data['Mh']))

        return zform, zfin, Mfin, duration#, np.array(Mend)

    def MassAfter(self, M0=0):
        """
        Compute the final mass of a halos that begin at Mmin and grow for dt.

        Parameters
        ----------
        dt : int, float
            Growth time [years]

        Returns
        -------
        Array of formation redshifts, final redshifts, and final masses.

        """

        # This loops over a bunch of formation redshifts
        # and computes the trajectories for all SAM fields.
        zarr, data = self.get_histories(M0=M0)

        # At this moment, all data is in order of ascending redshift
        # Each element in `data` is 2-D: (zform, zarr)

        # Figure out the final mass (after `dt`) of halos formed at each
        # formation redshift, and the redshift at which they reach that mass
        Mfin = []
        zfin = []
        for k, z in enumerate(zarr):

            # z here is the formation redshift
            new_data = self._sort_sam(z, zarr, data, sort_by='form')

            # Redshift when whatever transition-triggering event was reached
            zmax = new_data['zmax']
            zfin.append(zmax)

            # Interpolate in mass trajectory to find maximum mass
            # more precisely. Reminder: already interpolated to
            # find 'zmax' in call to _ScalingRelations
            Mmax = np.interp(zmax, zarr, new_data['Mh'])

            # We just want the final mass (before dt killed SAM)
            Mfin.append(Mmax)

        Mfin = self._apply_lim(Mfin, 'max', zarr)

        zfin = np.array(zfin)

        # Check for double-valued-ness
        # Just kludge and take largest value.

        zrev = zfin[-1::-1]
        for i, z in enumerate(zrev):
            if i == 0:
                continue

            if z == self.zdead:#self.pf['final_redshift']:
                break

        Nz = len(zfin)

        zfin[0:Nz-i] = self.zdead#self.pf['final_redshift']
        Mfin[0:Nz-i] = max(Mfin)


        return zarr, zfin, np.array(Mfin), data

    def _sort_sam(self, z, zarr, data, sort_by='obs'):
        """
        Take results of a SAM and grab data for a single formation redshift.

        Parameters
        ----------
        z : int, float
            Redshift of interest
        zarr : np.ndarray
            Array of all redshifts used in SAM.
        data : dict


        Returns
        -------
        Dictionary containing trajectories
        """

        # First grab all elements with the right redshift.
        tmp = {}
        k = np.argmin(np.abs(z - zarr))
        for key in data.keys():
            if data[key].ndim == 2:
                if sort_by == 'form':
                    tmp[key] = data[key][k]
                else:
                    tmp[key] = data[key][:,k]
            else:
                tmp[key] = data[key][k]

        # Next, make sure they are in order of increasing halo mass
        if sort_by == 'form':
            new_data = tmp
        else:
            new_data = {}
            sorter = np.argsort(tmp['Mh'])
            for key in tmp.keys():
                if data[key].ndim == 2:
                    new_data[key] = tmp[key][sorter]
                else:
                    new_data[key] = tmp[key]

        return new_data

    @property
    def _trajectories(self):
        if not hasattr(self, '_trajectories_'):
            raise AttributeError('Must set by hand or run `Trajectories`.')
        return self._trajectories_

    @_trajectories.setter
    def _trajectories(self, value):
        self._trajectories_ = value

    @property
    def histories(self):
        if not hasattr(self, '_histories'):
            if self.pf['pop_histories'] is not None:
                if type(self.pf['pop_histories']) == tuple:
                    func, kw = self.pf['pop_histories']
                    self._histories = func(**kw)
                elif type(self.pf['pop_histories']) == dict:
                    self._histories = self.pf['pop_histories']
                else:
                    raise NotImplemented('help!')
            else:
                self._histories = self.get_histories()[1]
        return self._histories

    def get_histories(self, M0=0):
        """
        In this case, the formation time of a halo matters.

        Returns
        -------
        Dictionary of quantities, each having shape (z, z).

        The first dimension corresponds to formation time, the second axis
        represents trajectories. So, e.g., to pick out all halo masses at a
        given observed redshift (say z=6) you would do:

            zarr, data = self.get_histories()
            k = np.argmin(np.abs(zarr - 6))
            Mh = data[:,k]

        A check on this

        """

        if hasattr(self, '_trajectories'):
            return self._trajectories

        if not self.is_sam:
            raise NotImplementedError('This is an HOD model! No such thing as history.')

        keys = ['Mh', 'Mg', 'Ms', 'MZ', 'cMs', 'Mbh', 'SFR', 'SFE', 'MAR',
            'Md', 'Sd', 'nh', 'Z', 't']

        zf = max(float(self.halos.tab_z.min()), self.zdead)
        zi = min(float(self.halos.tab_z.max()), self.zform)

        if self.pf['sam_dz'] is not None:
            assert self.pf['hmf_dt'] is None
            dz = self.pf['sam_dz']
            zfreq = int(round(self.pf['sam_dz'] / dz, 0))
        else:
            zfreq = 1
            dz = np.diff(self.halos.tab_z)

        # Potential precision issues if zf is really zf+1e-8 or something
        # Correct `zarr` if first element is really equal to zf within
        # machine precision.
        in_range = np.logical_and(self.halos.tab_z > zf+small_dz,
            self.halos.tab_z <= zi)
        zarr = self.halos.tab_z[in_range][::zfreq]

        zmax = []
        zform = []

        if self.pf['halo_hist_Mmax'] is not None:
            dMmin = self.pf['halo_hist_dlogM']

            M0_aug = 10**np.arange(0+dMmin, np.log10(self.pf['halo_hist_Mmax'])+dMmin,
                dMmin)

            results = {key:np.zeros(((zarr.size+M0_aug.size, zarr.size))) \
                for key in keys}
        else:
            results = {key:np.zeros([zarr.size]*2) for key in keys}

        for i, z in enumerate(zarr):

            #if z == zarr[0]:
            #    continue
            #if (i == 0) or (i == len(zarr) - 1):
            #    zmax.append(zarr[i])
            #    zform.append(z)
            #    continue

            # If M0 is 0, assume it's the minimum mass at this redshift.
            _zarr, _results = self.run_sam(z0=z, M0=M0)

            # Need to splice into the right elements of 2-D array.
            # SAM is run from zform to final_redshift, so only a subset
            # of elements in the 2-D table are filled.
            for key in keys:
                dat = _results[key].copy()
                k = np.argmin(abs(_zarr.min() - zarr))
                results[key][i,k:k+len(dat)] = dat.squeeze()

            zform.append(z)

            zmax.append(_results['zmax'])

        ##
        # Fill-in high-mass end?
        # Because we "launch" halos at Mmin(z), we may miss out on very
        # high-mass halos at late times if we set Tmin very small, and of
        # course we'll miss out on the early histories of small halos if
        # Tmin is large. So, fill in histories by incrementing above Mmin
        # at highest available redshsift.
        if self.pf['halo_hist_Mmax'] is not None:

            _z0 = zarr.max()
            i0 = zarr.size

            if self.pf['verbose']:
                print("# Augmenting suite of halos at z_form={:.2f}".format(_z0))
                print("# Will generate halos with M0 up to M0={:.1f}*Mmin".format(
                    M0_aug.max()))

            for i, _M0 in enumerate(M0_aug):
                # If M0 is 0, assume it's the minimum mass at this redshift.
                _zarr, _results = self.run_sam(z0=_z0, M0=_M0)

                # Need to splice into the right elements of 2-D array.
                # SAM is run from zform to final_redshift, so only a subset
                # of elements in the 2-D table are filled.
                for key in keys:
                    dat = _results[key].copy()
                    k = np.argmin(abs(_zarr.min() - zarr))
                    results[key][i0+i,k:k+len(dat)] = dat.squeeze()

                zform.append(z)
                zmax.append(_results['zmax'])

        ##
        # Array-ify results
        results['zmax'] = np.array(zmax)
        results['zform'] = np.array(zform)
        results['z'] = zarr

        self._trajectories = np.array(zform), results

        return np.array(zform), results

    def run_sam(self, z0=None, M0=0):
        """
        Evolve a halo from initial mass M0 at redshift z0 forward in time.

        .. note :: If M0 is not supplied, we'll assume it's Mmin(z0).

        Parameters
        ----------
        z0 : int, float
            Formation redshift.
        M0 : int, float
            Formation mass (total halo mass).

        Returns
        -------
        redshifts, halo mass, gas mass, stellar mass, metal mass

        """

        # jac=self._SAM_jac
        solver = ode(self._SAM).set_integrator('lsoda',
            nsteps=1e4, atol=self.pf['sam_atol'], rtol=self.pf['sam_rtol'],
            with_jacobian=False)

        # Criteria used to kill a population.
        has_e_limit = self.pf['pop_bind_limit'] is not None
        has_T_limit = self.pf['pop_temp_limit'] is not None
        has_t_limit = self.pf['pop_time_limit'] is not None
        has_m_limit = self.pf['pop_mass_limit'] is not None
        has_a_limit = self.pf['pop_abun_limit'] is not None

        has_t_ceil = self.pf['pop_time_ceil'] is not None

        if self.pf['pop_time_limit'] == 0:
            has_t_limit = False
        if self.pf['pop_bind_limit'] == 0:
            has_e_limit = False

        ##
        # Outputs have shape (z, z)
        ##
        n0 = 0.0

        # Our results don't depend on this, unless SFE depends on z
        if (z0 is None) and (M0 == 0):
            z0 = self.halos.tab_z.max()
            M0 = self._tab_Mmin[-1]
            raise NotImplemented('Is this used anymore?')
        elif (M0 <= 1):

            # If we're treating a continuum of halos.
            M0 = np.interp(z0, self.halos.tab_z, self._tab_Mmin)

            iz = np.argmin(np.abs(z0 - self.halos.tab_z))

            if np.allclose(z0, self.halos.tab_z[iz], rtol=1e-2):
                n0 = self._tab_n_Mmin[iz]
            else:
                print('hay problemas!', z0, self.halos.tab_z[iz])
        elif (M0 > 1):
            M0 = np.interp(z0, self.halos.tab_z, M0 * self._tab_Mmin)

            dM = self.pf['halo_hist_dlogM']

            # Set number density of these guys.
            _marr_ = np.arange(np.log10(M0) - 3 * dM, np.log10(M0) + 3 * dM,
                dM * 0.2)
            _ngtm = [self._spline_ngtm(z0, _m_) for _m_ in _marr_]
            func = interp1d(_marr_, _ngtm, kind='cubic')
            n0 = func(np.log10(M0)) - func(np.log10(M0) + dM)

        # Setup time-stepping
        zf = max(float(self.halos.tab_z.min()), self.zdead)

        in_range = np.logical_and(self.halos.tab_z > zf+small_dz,
            self.halos.tab_z <= z0)
        in_range2 = np.logical_and(self.halos.tab_z >= zf,
            self.halos.tab_z <= z0)
        if self.pf['sam_dz'] is not None:
            assert self.pf['hmf_dt'] is None
            dz = self.pf['sam_dz'] * np.ones_like(self.halos.tab_z)
            zfreq = int(round(self.pf['sam_dz'] / dz[0], 0))
        else:
            # Need to use different range to make sure we get at least one
            # element in `dz`
            dz = np.diff(self.halos.tab_z[in_range2])
            zfreq = 1

        zarr = self.halos.tab_z[in_range][::zfreq]
        Nz = zarr.size
        zrev = zarr[-1::-1]
        dzrev = dz[-1::-1]

        # Boundary conditions (pristine halo)
        Mg0 = self.cosm.fbar_over_fcdm * M0
        MZ0 = 0.0
        Mst0 = 0.0
        Mbh0 = 0.0
        seeded = False

        # Initial stellar mass -> 0, initial halo mass -> Mmin
        solver.set_initial_value(np.array([M0, Mg0, Mst0, MZ0, Mst0, Mbh0]), z0)

        # Only used occasionally
        zmax = None
        zmax_t = None
        zmax_m = None
        zmax_a = None
        zmax_T = None
        zmax_e = None

        # zmax really means the highest redshift where a certain
        # transition criterion is satisfied.

        Mh_t = []
        Mg_t = []
        Mst_t = []
        cMst_t = []
        Mbh_t = []
        sfr_t = []
        sfe_t = []
        mar_t = []
        nh_t = []
        metals = []
        lbtime = []
        Ehist = []
        redshifts = []
        for i in range(Nz):

            if dz.size == 0:
                break

            #if zarr[-1::-1][i] < zf:
            #    tmp = list(-99999 * np.ones_like(zarr[-1::-1][i:]))
            #    redshifts.extend(tmp)
            #    Mh_t.extend(tmp)
            #    Mg_t.extend(tmp)
            #    Mst_t.extend(tmp)
            #    metals.extend(tmp)
            #    cMst_t.extend(tmp)
            #    sfr_t.extend(tmp)
            #    mar_t.extend(tmp)
            #    nh_t.extend(tmp)
            #
            #    break

            # In descending order
            redshifts.append(zrev[i])
            Mh_t.append(solver.y[0])
            Mg_t.append(solver.y[1])
            Mst_t.append(solver.y[2])
            metals.append(solver.y[3])
            cMst_t.append(solver.y[4])
            sfr_t.append(self.get_sfr(z=redshifts[-1], Mh=Mh_t[-1]))
            nh_t.append(n0)

            if self.pf['pop_sfr_model'] in ['sfe-func']:
                mar_t.append(self.MGR(redshifts[-1], Mh_t[-1]))
            else:
                mar_t.append(0.0)

            Mmin = np.interp(redshifts[-1], self.halos.tab_z, self._tab_Mmin)

            if self.pf['pop_bh_seed_mass'] is not None:
                Mseed = self.pf['pop_bh_seed_mass']
            elif self.pf['pop_bh_seed_eff'] is not None:
                Mseed = self.pf['pop_bh_seed_eff'] * Mg
            else:
                Mseed = self.pf['pop_bh_seed_ratio'] * Mmin

            # Form new BHs
            if (Mh_t[-1] >= Mmin) and (not seeded):
                Mbh_t.append(Mseed)
                # Update solver position.
                pos = np.array([Mh_t[-1], Mg_t[-1], Mst_t[-1], metals[-1], cMst_t[-1], Mseed])
                solver.set_initial_value(pos, redshifts[-1])
                seeded = True
            elif (not seeded):
                Mbh_t.append(0.0)
            else:
                Mbh_t.append(solver.y[5])

            if 'sfe' in self.pf['pop_sfr_model']:
                sfe_t.append(self.get_sfe(z=redshifts[-1], Mh=Mh_t[-1]))

            z = zrev[i]

            lbtime_myr = self.cosm.LookbackTime(z, z0) \
                / s_per_yr / 1e6

            lbtime.append(lbtime_myr)

            # t_ceil is a trump card.
            # For example, in some cases the critical metallicity will never
            # be met due to high inflow rates.
            if has_t_limit or has_t_ceil:
                if has_t_limit:
                    tlim = self.time_limit(z=z, Mh=M0)
                elif has_t_ceil:
                    tlim = self.time_ceil(z=z, Mh=M0)

                if lbtime_myr >= tlim:
                    hit_dt = True

                    lbtime_myr_prev = self.cosm.LookbackTime(redshifts[-2], z0) \
                        / s_per_yr / 1e6

                    zmax_t = np.interp(tlim,
                        [lbtime_myr_prev, lbtime_myr], redshifts[-2:])

            if has_m_limit:
                Mnow = solver.y[2]

                if Mnow >= self.mass_limit(z=z, Mh=M0) and (zmax_m is None):
                    zmax_m = np.interp(self.mass_limit(z=z, Mh=M0), cMst_t[-2:],
                        redshifts[-2:])

            if has_a_limit and (zmax_a is None):

                # Subtract off metals accrued before crossing Eb limit?
                #if (zmax_e is not None) and self.pf['pop_lose_metals'] and i > 0:
                #    MZ_e = np.interp(zmax_e, redshifts[-1::-1], metals[-1::-1])
                #    Mg_e = np.interp(zmax_e, redshifts[-1::-1], Mg_t[-1::-1])
                #
                #    Zpre = (metals[-2] - MZ_e) / solver.y[1]
                #    Znow = (solver.y[3] - MZ_e) / solver.y[1]
                #elif self.pf['pop_lose_metals']:
                #    Zpre = Znow = 0.0
                #else:

                Znow = solver.y[3] / solver.y[1]
                if Znow >= self.abun_limit(z=z, Mh=M0) and i > 0:
                    Zpre = metals[-2] / Mg_t[-2]
                    Z_t = [Zpre, Znow]
                    zmax_a = np.interp(self.abun_limit(z=z, Mh=M0), Z_t,
                        redshifts[-2:])

            # These next two are different because the condition might
            # be satisfied *at the formation time*, which cannot (by definition)
            # occur for time or mass-limited sources.
            if has_T_limit:
                Mtemp = self.halos.VirialMass(z, self.pf['pop_temp_limit'])

                if solver.y[0] >= Mtemp:
                    zmax_T = np.interp(Mtemp, Mh_t[-2:], redshifts[-2:])

            if has_e_limit and (zmax_e is None):

                Eblim = self.pf['pop_bind_limit']
                Ebnow = self.halos.BindingEnergy(redshifts[-1], Mh_t[-1])
                Ehist.append(Ebnow)

                if (Ebnow >= Eblim):

                    # i == 0 means we satisfied this criterion at the
                    # formation redshift.
                    if i == 0:
                        zmax_e = z0
                    else:
                        zmax_e = np.interp(Eblim, Ehist[-2:], redshifts[-2:])

                    # Potentially require a halo to keep growing
                    # for pop_time_limit *after* crossing this barrier.
                    if has_t_limit and self.pf['pop_time_limit_delay']:
                        tlim = self.time_limit(z=z, Mh=M0)

                        lbtime_myr = self.cosm.LookbackTime(z, zmax_e) \
                            / s_per_yr / 1e6

                        if lbtime_myr >= tlim:
                            hit_dt = True

                            lbtime_myr_prev = self.cosm.LookbackTime(redshifts[-2], z0) \
                                / s_per_yr / 1e6

                            zmax_e = np.interp(tlim,
                                [lbtime_myr_prev, lbtime_myr], redshifts[-2:])

            # Once zmax is set, keep solving the rate equations but don't adjust
            # zmax.
            if zmax is None:

                # If binding energy or Virial temperature are a limiter
                if ((zmax_e is not None) and has_e_limit) or \
                   ((zmax_T is not None) and has_T_limit):

                    # Only transition if time/mass/Z is ALSO satisfied
                    if (self.pf['pop_limit_logic'] == 'and') and \
                       (has_t_limit or has_m_limit or has_a_limit):

                        if (zmax_t is not None):
                            zmax = zmax_t
                        if (zmax_m is not None):
                            zmax = zmax_m
                        if (zmax_a is not None):
                            zmax = zmax_a

                        # Take the *lowest* redshift.
                        if zmax is not None:
                            if has_e_limit:
                                zmax = min(zmax, zmax_e)
                            else:
                                zmax = min(zmax, zmax_T)

                    else:
                        zmax = zmax_e if has_e_limit else zmax_T

                # If no binding or temperature arguments, use time or mass
                if not (has_e_limit or has_T_limit):
                    if (zmax_t is not None):
                        zmax = zmax_t
                    if (zmax_m is not None):
                        zmax = zmax_m
                    if (zmax_a is not None):
                        zmax = zmax_a

                # play the trump card
                if has_t_ceil and (not has_t_limit):
                    zmax = max(zmax, zmax_t)

            #print(i, Nz, zarr[-1::-1][i], solver.t, dz[-1::-1][i], solver.t - dz[-1::-1][i])
            solver.integrate(solver.t-dzrev[i])

        if zmax is None:
            zmax = self.zdead

        # Everything will be returned in order of ascending redshift,
        # which will mean masses are (probably) declining from 0:-1
        z = np.array(redshifts)[-1::-1]
        Mh = np.array(Mh_t)[-1::-1]
        Mg = np.array(Mg_t)[-1::-1]
        Ms = np.array(Mst_t)[-1::-1]
        MZ = np.array(metals)[-1::-1]

        if self.pf['pop_dust_yield'] is not None:
            Md = self.get_dust_yield(z=z, Mh=Mh) * MZ
            Rd = self.get_dust_scale(z=z, Mh=Mh)
            # Assumes spherical symmetry, uniform dust density
            Sd = 3. * Md * g_per_msun / 4. / np.pi / (Rd * cm_per_kpc)**2
        else:
            Md = Rd = Sd = np.zeros_like(Mh)

        #f self.pf['pop_dust_yield'] > 0:
        #   tau = self.get_dust_absorption_coeff(wave=1600.)
        #lse:
        #   tau = None

        cMs = np.array(cMst_t)[-1::-1]
        Mbh = np.array(Mbh_t)[-1::-1]
        SFR = np.array(sfr_t)[-1::-1]
        SFE = np.array(sfe_t)[-1::-1]
        MAR = np.array(mar_t)[-1::-1]
        nh = np.array(nh_t)[-1::-1]
        tlb = np.array(lbtime)[-1::-1]

        # Derived
        results = {'Mh': Mh, 'Mg': Mg, 'Ms': Ms, 'MZ': MZ, 'Md': Md, 'cMs': cMs,
            'Mbh': Mbh, 'SFR': SFR, 'SFE': SFE, 'MAR': MAR, 'nh': nh,
            'Sd': Sd, 'zmax': zmax, 't': tlb}
        results['Z'] = self.pf['pop_metal_retention'] \
            * (results['MZ'] / results['Mg'])

        for key in results:
            results[key] = np.maximum(results[key], 0.0)

        return z, results

    def get_luminosity_density(self, z, x=None, band=None):
        """
        Return the integrated luminosity density in the (Emin, Emax) band.

        Parameters
        ----------
        z : int, flot
            Redshift of interest.

        Returns
        -------
        Luminosity density in erg / s / c-cm**3.

        """

        return self.get_emissivity(z, x=x, band=band)

    def get_photon_density(self, z, Emin=None, Emax=None):
        """
        Return the photon luminosity density in the (Emin, Emax) band.

        Parameters
        ----------
        z : int, flot
            Redshift of interest.

        Returns
        -------
        Photon luminosity density in photons / s / c-cm**3.

        """

        # erg / s / cm**3
        if self.is_emissivity_scalable:
            rhoL = self.get_emissivity(z, E=None, Emin=Emin, Emax=Emax)
            erg_per_phot = self._get_energy_per_photon(Emin, Emax) * erg_per_ev

            return rhoL / erg_per_phot
        else:
            return self._get_photon_density(z, Emin, Emax)

    def get_zeta(self, z):
        """
        Compute the ionizing efficiency.

        .. note :: This only ever gets used to calculate the bubble size
            distribution using the excursion set approach. There, it really only
            gets used to translate halo masses to bubble masses.

        Parameters
        ----------
        z: int, float
            Redshift of interest.

        Returns
        -------
        Tuple containing (halo masses, zeta for each halo).

        """

        Mh = self.halos.tab_M
        Mst_c = self.get_mass(z, kind='stellar_cumulative') # tab_M by default
        fstar = Mst_c / Mh

        const = self.cosm.b_per_g * m_H / self.cosm.fbaryon
        zeta = const * fstar * self.src.get_Nion() * self.get_fesc_UV(z=z, Mh=Mh)

        return Mh, zeta

    def _profile_delta(self, z, M, k):
        """
        Delta-function profile for the delta component of power spectrum (discrete galaxies)
        """
        return 1. * k**0

    def _cache_ps_2h(self, z, k, wave1, wave2, raw, nebular_only):
        if not hasattr(self, '_cache_ps_2h_'):
            self._cache_ps_2h_ = {}

        if (z, wave1, wave2, raw, nebular_only) in self._cache_ps_2h_:

            _k_, _ps_ = self._cache_ps_2h_[(z, wave1, wave2, raw, nebular_only)]

            print("# Note: interpolating cached power spectrum at z={}".format(z))
            ps = np.exp(np.interp(np.log(k), np.log(_k_), np.log(_ps_)))

            return ps

        return None

    def _cache_ps_1h(self, z, k, wave1, wave2, raw, nebular_only, prof):
        if not hasattr(self, '_cache_ps_1h_'):
            self._cache_ps_1h_ = {}

        if (z, wave1, wave2, raw, nebular_only, prof) in self._cache_ps_1h_:

            _k_, _ps_ = self._cache_ps_1h_[(z, wave1, wave2, raw, nebular_only, prof)]

            print("# Note: interpolating cached power spectrum at z={}".format(z))
            ps = np.exp(np.interp(np.log(k), np.log(_k_), np.log(_ps_)))

            return ps
        
    def get_prof(self, z, k, prof=None):
        """
        Set up a function for Fourier-transformed profile.

        Parameters
        ----------
        prof : None, str
            If provided, currently must be one of the following:
                'nfw', 'isl', 'isl_exp', 'exp', or 'delta'

            If not provided here, but the self.pf['pop_prof_1h'] is not None,
            the latter will be used.

        Returns
        -------
        A function of z, Mh, and k.

        """
        # Defer to user-supplied parameter if given
        if prof is None:
            if self.pf['pop_prof_1h'] is not None:
                prof = self.pf['pop_prof_1h']
            else:
                # Usual defaults
                prof = 'delta' if self.is_central_pop else 'nfw'

        if prof == 'nfw':
            # Try to load lookup table.
            prof = self.halos.tab_u_nfw
            if prof is None:
                prof = self.halos.get_u_nfw
        elif prof == 'delta':
            # Unity for all (Mh, k).
            shape = self.halos.tab_M.shape + np.shape(k)
            return np.ones(shape)
        elif prof == 'einasto':
            # Lookup table below is evaluated one k at a time.
            if np.ndim(k) > 0:
                return np.stack([self.get_prof(z, _k_, prof=prof) for _k_ in k],
                    axis=-1)
            
            prof = self.halos.get_tab_u_einasto(halo_dt=self.pf['pop_prof_dt'],
                halo_tmin=self.pf['pop_prof_tmin'], halo_dz=self.pf['pop_prof_dz'],
                halo_dlogM=self.pf['pop_prof_dlogM'], halo_dlnk=self.pf['pop_prof_dlnk'])
            
            if prof is None:
                # Grab stellar half-light radius and convert to Mpc before passing
                # into get_u_einasto (where we use R50/Rvir_mpc)
                r_s = lambda zz, mm: self.pf['pop_msr'](z, self.get_fstar(z=zz, Mh=mm) * mm) / 1e3
                n_s = 2 if self.is_star_forming else 4
                prof = lambda zz, mm, kk: self.halos.get_u_einasto(zz, mm, kk, n=n_s, r_s=r_s(zz,mm))
            # Revert to delta function at high z
            elif z > self.halos._tab_u_einasto_z.max():
                prof = self._profile_delta
            else:
                iz = np.argmin(np.abs(z - self.halos._tab_u_einasto_z))
                i_ns = 0 if self.is_star_forming else 1
                i_k = np.argmin(np.abs(k - self.halos._tab_u_einasto_k))

                # Interpolate masses on halos.tab_M grid to the einasto M grid.
                logm = np.log10(self.halos._tab_u_einasto_m)

                uofk = np.interp(np.log10(self.halos.tab_M), logm,
                    prof[iz,:,i_k,i_ns,i_ns])
                    
                return uofk

        elif prof == 'isl':
            prof = lambda zz, mm, kk: self.halos.get_u_isl(zz, mm, kk)
        elif prof == 'isl_exp':
            prof = lambda zz, mm, kk: self.halos.get_u_isl_exp(zz, mm, kk)
        elif prof == 'exp':
            prof = lambda zz, mm, kk: self.halos.get_u_exp(zz, mm, kk)
        elif prof == 'cgm_rahmati':
            prof = lambda zz, mm, kk: self.halos.get_u_cgm_rahmati(zz, mm, kk)
        elif prof == 'cgm_steidel':
            prof = lambda zz, mm, kk: self.halos.get_u_cgm_steidel(zz, mm, kk)
        else:
            raise NotImplementedError('Unrecognized `prof` option: {}'.format(
                prof
            ))
        
        if type(prof) in [FunctionType, MethodType]:
            uofk = np.abs([prof(z, M, k) for M in self.halos.tab_M])
        else:
            # Linear interpolation in k of the (Mh, k) table at this z, done
            # for all halo masses (and all `k`) at once. Same arithmetic as
            # np.interp, including clamping beyond the table edges.
            iz = self.get_zindex(z)
            tab_k = self.halos.tab_k
            tab = prof[iz]
            kk = np.atleast_1d(np.asarray(k, dtype=float))

            j = np.clip(np.searchsorted(tab_k, kk, side='right') - 1, 0,
                tab_k.size - 2)
            slope = (tab[:,j+1] - tab[:,j]) / (tab_k[j+1] - tab_k[j])
            uofk = slope * (kk - tab_k[j]) + tab[:,j]
            uofk = np.where(kk <= tab_k[0], tab[:,:1], uofk)
            uofk = np.where(kk >= tab_k[-1], tab[:,-1:], uofk)
            uofk = np.abs(uofk)

            if np.ndim(k) == 0:
                uofk = uofk[:,0]
            
        return uofk
    
    def get_lum_eff(self, z, lum, fsel=None, moment=1):
        """
        <L^n 1_W> at fixed halo mass, for lognormal scatter about the median
        `lum`. `fsel` is None (no window), a 4-layer window row (nM, 4) from
        get_window / Simulation.get_*_window (exact for any window), or a
        legacy hard window (nM,) or (nM, 2) (single interval only).
        """
        n = moment
        sigma = self.pf['pop_scatter_sfh']
        ok = np.logical_and(self.halos.tab_M >= self.get_Mmin(z),
                            lum > tiny_lum)
        full = np.where(ok, lum**n, 0.) * np.exp(0.5 * n**2 * sigma**2)

        if fsel is None:
            return full

        fsel = np.asarray(fsel)
        if fsel.ndim == 2 and fsel.shape[-1] == 4:
            return full * fsel[:, {0: 0, 1: 2, 2: 3}[n]]

        # Legacy path (2-layer arrays from get_galaxy_subsample/get_masks).
        hard = fsel[:, 1] if fsel.ndim == 2 else fsel
        return self._get_lum_eff_legacy(z, lum, hard, moment)
    
    def _get_lum_eff_legacy(self, z, lum, fsel=None, moment=1):
        """
        Compute the *effective* luminosity of halos as a function of
        halo mass. Here, effective means: averaged over the PDF of
        luminosity fluctuations (at fixed Mh, z) and weighting by 
        the selection function.

        .. note :: At the moment this is used within the halo model
            integrals, but nowhere else. Viewing on its own can be a 
            useful sanity check.
        
        Parameters
        ----------
        z : int, float
            Redshift
        lum : np.ndarray
            Array of median luminosities (computed via get_lum).
        fsel : np.ndarray
            Selection function. Should not include the effects of 
            scatter yet!
        moment : int
            Moment of the luminosity PDF to return. The first 
            moment (moment=1) yield <L * fsel> while moment=2
            returns <L^2 * fsel>. Use moment=2 for shot power.


        Returns
        -------
        Array of effective luminosities with same shape as self.halos.tab_M.
        Will have units of `lum`**moment.
        """
        n = moment
        sigma = self.pf['pop_scatter_sfh']

        if (sigma == 0) and \
            (fsel is None or np.all(fsel == 1)):
            return lum**n
        
        ok = np.logical_and(self.halos.tab_M >= self.get_Mmin(z),
                                    lum > tiny_lum)
        
        if fsel is None:
            fsel = np.ones_like(self.halos.tab_M)

        # Only luminosity thresholds should clip the scatter. Edges of the
        # populated mass range (lum == 0 outside it, and zeroed in
        # Simulation.get_galaxy_subsample) are cuts in halo mass, not L.
        # So only look at the window where lum > 0.
        f_ok = fsel[ok]
        l_ok = lum[ok]

        # If just zeros and ones, selection function is a tophat
        # or heaviside function, which opens up possibility of
        # analytic integrals.
        if (not np.any(ok)) or np.all(f_ok == 0):
            return np.zeros_like(self.halos.tab_M)
        elif np.all(f_ok == 1):
            # (lum == 0 outside `ok`, so this is zero there)
            return np.where(ok, lum**n, 0) * np.exp(0.5 * n**2 * sigma**2)

        is_tophat_cut = np.unique(f_ok).size <= 2
        
        # If selection function doesn't hit any galaxies at this
        # redshift, the effective luminosity is just the luminosity
        # and we're done.
        # (remember, no weighting over HMF here: just accounting 
        # for scattering out of selection window).
        if is_tophat_cut:

            loc = np.flatnonzero(np.diff(f_ok) != 0)
            assert loc.size <= 2, \
                "If is_tophat_cut, should only have two pts with non-zero derivative in fsel!"

            lum_lo, lum_hi = tiny_lum, np.inf
            for l in loc:
                if f_ok[l+1] > f_ok[l]:   # 0 -> 1: lower edge
                    lum_lo = np.sqrt(l_ok[l] * l_ok[l+1])
                else:                     # 1 -> 0: upper edge
                    lum_hi = np.sqrt(l_ok[l] * l_ok[l+1])

        ##  
        # avoid NaN
        # Make a copy rather than changing in place, just in case
        # cache is every used again (changing in place has downstream
        # effect of modifying behavior of any L>0 checks)
        _lum = lum.copy()
        _lum[ok==0] = tiny_lum
        #lum[ok==0] = tiny_lum
        
        mu = np.log(_lum)
        
        if sigma > 0:

            # Note that for a simple mag cut (tophat, heaviside) we
            # can do this analytically.
            if is_tophat_cut:
                lum_eff = 0.5 *np.exp(n * mu + 0.5 * n**2 * sigma**2) * (
                    erfc((mu + n * sigma**2 - np.log(lum_hi)) / sigma / root2) \
                  - erfc((mu + n * sigma**2 - np.log(lum_lo)) / sigma / root2)
                )
            else:
                # I used to do some numpy voodoo like fsel[None,:] * lum[None,:]
                # time lognormal and then integrate along the second axis 
                # but it wasn't working so I'm just putting in a loop for now.    
                lum_eff = np.zeros_like(self.halos.tab_M)
                for i, MM in enumerate(self.halos.tab_M):
                    Lxpdf = fsel * _lum**n * lognormal(
                            np.log(_lum),
                            np.log(_lum[i]), 
                            sigma, return_dndx=0
                        )
                    lum_eff[i] = np.trapezoid(Lxpdf, x=np.log(_lum))

        else:
            lum_eff = fsel * _lum**n

        ##
        # Done
        return lum_eff
    
    def get_ps_kernel(self, z, k, term, wave=None, wave2=None, isnum=0, 
        fsel=1, selection_criteria=None):
        """
        Compute the "power spectrum kernel," i.e., the piece of the 
        power spectrum integrand that is often shared between shot,
        1-h, and 2-h terms, but receive different weightings when 
        being integrated to obtain the full shot, 1-h, and 2-h terms.
        """

        islum = not isnum

        iz = self.get_zindex(z)    
        _fsel = self._get_fsel(fsel, z=z)

        focc = self.tab_focc[iz,:]

        # Will be updated below when necessary
        total_sat = False
        
        if self.is_central_pop or self.is_diffuse:
            dndlnm = self.halos.tab_dndlnm[iz] * focc 
            if isnum or self.is_diffuse:
                dndlnm = dndlnm * _fsel[:,0]
        else:

            fsurv = self.tab_fsurv[iz,:]

            # Recall that `tab_dndlnm_sub` is 2-D (Mh_cen, Mh_sat)
            # Hence the use of None in slices below.
            # Recall that `tab_dndlnm_sub` is 2-D (Mh_cen, Mh_sat), i.e.,
            # the satellite abundance per central is
            #   dndlnm_cen[:,None] * tab_dndlnm_sub * (focc * fsurv)[None,:]
            # Integrals over either axis are done below as matrix-vector
            # products, rather than building this 2-D array.
            
            # Implicit here is that satellite properties are independent
            # of central properties. In the future, may add an additional focc
            # factor for centrals to account for this (will need parent central ID)
            
            # Depending on whether we're doing shot or 2-h we need different dn/dlnm. 
            # For shot noise, we're just integrating up the number of satellites 
            # so really do want the total abundance as a function of satellite mass.
            # For 2-h, we want the number of satellites vs. *central* mass, 
            # because get_ps_2h is going to perform a bias-weighted integral,
            # where the bias is vs. central mass.

            # On 1-h and 2-h scales we're only sensitive to the integrated
            # luminosity of satellites (for islum=True, isnum handled below)
            if islum and (term >= 1):
                total_sat = True
                dndlnm = self.halos.tab_dndlnm[iz]
            # In the shot regime (for intensity field), we need the
            # number of satellites and their individual luminosities.
            # Same deal for the galaxy overdensity field.
            elif (term == 0):
                # Integrating along first axis (central Mh) yields the
                # number of satellites as a function of Mh,sat globally.
                dndlnm = ((self.halos.tab_dndlnm[iz] * self._tab_trapz_w_lnm)
                    @ self.halos.tab_dndlnm_sub) * focc * fsurv
                
                if isnum:
                    dndlnm = dndlnm * _fsel[:,0]

            # In all other cases, we need to know the number of satellites
            # as a function of *central* halo mass (e.g., 2-h galaxy field
            # is the integral over (number of sats / cen) * b_cen).
            else:
                # This should only happen for galaxy overdensity field
                # for 1-h and 2-h terms.
                
                # Integrating along the second axis (satellite Mh) yields the
                # number of satellites in each central halo Mh,cen bin globally.
                dndlnm = self.halos.tab_dndlnm[iz] * (self.halos.tab_dndlnm_sub
                    @ (focc * fsurv * _fsel[:,0] * self._tab_trapz_w_lnm))
                
                # Maybe this is right for 1-h, but not 2-h?
                # 2-h is tricky because we still want the number of satellites
                # vs. central halo mass (to get bias weighting right) but
                # for the intensity piece, L_eff will be wrong.
                # For 2-h intensity, we just want central galaxy abundance
                # and total_sat=True
                
            
            # Need to impose minimum mass of central halos? dndlnm isn't
            # being hit with selection function.
            
        # Usually the kernel just applies to one population
        # but the cross-shot regime is a special case
        # handled in get_ps_sh and so won't be considered below.
        # Note that 1-h intensity autos will still be handled by this 
        # routine.
        
        ##
        # Kernels are different for galaxy field...
        if isnum:

            if not self.is_cataloged:
                return np.zeros_like(self.halos.tab_M)

            if term == 0:
                f = dndlnm * 1.
            elif term == 1:
                raise NotImplemented('help')
            elif term == 2:
                f = dndlnm * 1.
            else:
                raise ValueError('Must pass `term` = 0, 1, or 2!')
        
        # ... and intensity field.
        else:
            
            lum1 = self._get_lum_hm(z, wave, total_sat=total_sat, fsel=_fsel)
            lum2 = lum1 if wave2 is None else \
                self._get_lum_hm(z, wave2, total_sat=total_sat, fsel=_fsel)
            
            if term == 0:
                f = dndlnm * self.get_lum_eff(z, np.sqrt(lum1 * lum2), 
                        _fsel, moment=2)
            elif term == 1:
                uofk = self.get_prof(z, k)
                lum12 = lum1 * lum2 if total_sat else \
                    self.get_lum_eff(z, np.sqrt(lum1 * lum2), _fsel, moment=2)
                # uofk is (Mh,) for scalar k, (Mh, k) for array k
                f = dndlnm * lum12
                f = (f[:,None] if np.ndim(uofk) == 2 else f) * uofk**2
            elif term == 2:
                # Note that for 2-h term, get_ps_kernel will get called
                # separately twice, one for each wave
                # Also note that for satellites the get_lum_eff has 
                # effectively already been called, hence the if/else here.
                f = dndlnm * (lum1 if total_sat else
                              self.get_lum_eff(z, lum1, _fsel, moment=1))
            else:
                raise ValueError('Must pass `term` = 0, 1, or 2!')
        
        ##
        # Done
        return f

    def get_ps_sh(self, z, k, wave1, wave2, isnum1=0, isnum2=0, 
        fsel1=1, fsel2=1, fsel12=None, pop2=None):
        """
        Compute the shot power in 3-D.
        """

        if not self.pf['pop_include_shot']:
            return 0
        
        # If 1-h on for central, it means we're doing resolved profiles
        # and so need to avoid double-counting shot level
        if self.is_central_pop and self.pf['pop_include_1h']:
            return 0.0
        
        # No inter-pop cross-shot terms [exclusion issue]
        # except if the second population is really the same
        # as the first, just different wavelength (for example)
        if pop2 is not None:
            if not pop2.pf['pop_include_shot']:
                return 0
            if self.id_num != pop2.id_num_actual:
                return 0

        # galaxy autos
        if isnum1 and isnum2:
            # Adding shot noise in post for autos at the moment
            return 0
            #f = self.get_ps_kernel(z, k, term=0, 
            #    isnum=isnum1, fsel=np.minimum(fsel1, fsel2))
        # intensity autos or intensity cross
        elif isnum1 + isnum2 == 0:
            # Note: can still have two relevant masks.
            # Should we take the minimum?
            f = self.get_ps_kernel(z, k, term=0, wave=wave1, wave2=wave2,
                isnum=isnum1, fsel=fsel12 if fsel12 is not None else np.minimum(fsel1, fsel2))
        ##
        # Cross-shot is a special case. Don't call get_ps_kernel
        # just do everything here.
        elif isnum1 + isnum2 == 1:
            assert isnum1, "Must set galaxy field to first population."

            if not self.is_cataloged:
                return 0
            # No shot contribution from diffuse emission
            if not pop2.is_cataloged:
                return 0
            
            iz = self.get_zindex(z)
            _fsel1 = self._get_fsel(fsel1, z=z)
            _fsel2 = pop2._get_fsel(fsel2, z=z)

            # joint selection        
            if fsel12 is None:
                _fsel_j = _fsel1 * _fsel2
            else:
                _fsel_j = self._get_fsel(fsel12, z=z)

            # Don't think we need is_diffuse here anymore
            if self.is_central_pop:
                dndlnm = self.halos.tab_dndlnm[iz] * self.tab_focc[iz]

                lum_m = pop2._get_lum_hm(z, wave2)
            
                # We could also have passed fsel into the `get_lum` call
                # if we wanted to. Both would yield an effective luminosity
                # properly weighted over the PDF of L(M) and abundance.
                lum = pop2.get_lum_eff(z, lum_m, _fsel_j)

                f = dndlnm * lum
            else:
                # We have to do satellites separately since we cannot separate
                # the integral to obtain <N> and L_eff.
                focc = self.tab_focc[iz]
                fsurv = self.tab_fsurv[iz]

                # Latent assumption here is that satellites are
                # agnostic about their central -- eventually could
                # add another focc factor
                lum_m = pop2._get_lum_hm(z, wave2)
                lum = pop2.get_lum_eff(z, lum_m, _fsel_j[:,1])

                # Here we're integrating over the m_sat dimension, leaving
                # behind f = the luminosity-weighted number of satellites
                # as a function of central halo mass.
                f = self.halos.tab_dndlnm[iz] * (self.halos.tab_dndlnm_sub
                    @ (focc * fsurv * lum * self._tab_trapz_w_lnm))
                
                # Note here that we should integrate over Mmin->infnty
                # for centrals: doesn't matter if central is selected or
                # not, just need satellites. 
                #print('hello', np.any(f[self.halos.tab_M < self.get_Mmin(z)] > 0))

        else:
            raise NotImplementedError(f'unknown case isnum1={isnum1} isnum2={isnum2}')
        
        ##
        # Just need to integrate over mass and we're done.
        return np.trapezoid(f, x=self.halos.tab_lnM)
    
    def get_ps_1h(self, z, k, wave1, wave2, isnum1=0, 
        fsel1=1, isnum2=None, fsel2=None, pop2=None, fsel12=None):
        """
        Compute the 1-halo power spectrum in 3-D.
        """

        # Diffuse sources are not cataloged and so do not contribute
        # to the "g" part of galaxy x intensity cross correlations.
        if isnum1 and (not self.is_cataloged):
            return 0.0
        
        # 1-h from single population.
        # Note that for galaxy/intensity crosses pop2 is always provided
        # so this block will never be executed.
        if pop2 is None:
            if not self.pf['pop_include_1h']:
                return 0.0
                
            f = self.get_ps_kernel(z, k, term=1, wave=wave1, 
                isnum=isnum1, fsel=fsel1)

        # 1-h inter-pop term is a special case. Don't call get_ps_kernel
        # just do everything here.
        else:
            #if not pop2.pf['pop_include_1h']:
            #    return 0.0
            #
            ## It's OK for centrals to be involved here, except if 
            ## they are different source populations.
            ## (note that IHL will have is_central_pop=False)
            ##if self.is_central_pop and (pop2.is_central_pop and not pop2.pf['pop_include_1h']):
            #if (self.is_central_pop and pop2.is_central_pop) and (self.id_num != pop2.id_num_actual):
            #    return 0

            if self.is_central_pop and pop2.is_central_pop:
                if (self.id_num != pop2.id_num_actual) \
                    or (not pop2.pf['pop_include_1h']):
                    return 0.0
            else:
                # Central's pop_include_1h refers to its self-pairing only,
                # so let satellites / IHL control inter-pop 1-h.
                for _p_ in (self, pop2):
                    if (not _p_.is_central_pop) and (not _p_.pf['pop_include_1h']):
                        return 0.0

            iz = self.get_zindex(z)
            _fsel1 = self._get_fsel(fsel1, z=z)
            _fsel2 = pop2._get_fsel(fsel2, z=z)

            # Same object on both sides (central x central, same pop; the gate
            # above guarantees it): one joint window, applied once via get_lum_eff.
            same_object = self.is_central_pop and pop2.is_central_pop
            if same_object:
                assert self.id_num == pop2.id_num_actual
            
            _fsel_j = _fsel1 * _fsel2 if fsel12 is None \
                else self._get_fsel(fsel12, z=z)
            _w1 = _fsel_j if same_object else _fsel1
            _w2 = _fsel_j if same_object else _fsel2

            ##
            # Always start with the (central) DM halo abundance
            dndlnm = self.halos.tab_dndlnm[iz].copy()

            # For centrals, modulate by occupation fraction and selection
            #if (self.is_central_pop or self.is_diffuse):
            #    # FYI, if self.is_diffuse==True, _fsel1 will be unity
            #    dndlnm *= self.tab_focc[iz] * _fsel1[:,0]
            #    # Don't hit diffuse emission with mask for now.
            #    if masking_symmetric and (not self.is_diffuse):
            #        dndlnm *= _fsel2[:,0]

            # Note: no IHL case for `self` -- no contribution
            # to galaxy field.
            if self.is_central_pop:
                # Recall that IHL is not is_central_pop
                dndlnm *= self.tab_focc[iz] 
                if isnum1 and (not same_object or isnum2):
                    dndlnm *= _fsel1[:,0]
            elif pop2.is_central_pop:
                # Recall that IHL is not is_central_pop
                dndlnm *= pop2.tab_focc[iz] 
                if isnum2:
                    dndlnm *= _fsel2[:,0]

            if self.is_central_pop:
            
                ##
                # Now, need to assign lum1 (or if isnum, <N>)
                # For centrals, 
                if isnum1:
                    # `lum1` really galaxy occupation number
                    lum1 = 1.
                else:
                    # At some point, wasn't clear if this would ever
                    # be called, but it is definitely called 
                    # for intensity autos where
                    # wave2 != wave1 (and so pop2 is not None).
                    # When wave1=wave2, pop2 is None and we call
                    # get_ps_kernel in the near the top of this method
                    lum1_m = self._get_lum_hm(z, wave1)
                    lum1 = self.get_lum_eff(z, lum1_m, _w1)
            else:
                # Satellites per central: integrals over Mh,sat of
                # tab_dndlnm_sub * focc * fsurv * (stuff), done as
                # matrix-vector products.
                w_sat = self.tab_focc[iz] * self.tab_fsurv[iz] \
                    * self._tab_trapz_w_lnm
                           
                # Doesn't matter if central is selected!
                # Hence a single _fsel1 factor (not _fsel1^2)
                
                if isnum1:
                    # Latent assumption here is that satellites are
                    # agnostic about their central -- eventually could
                    # add another focc factor.
                    # We integrate along Mh,sat
                    lum1 = self.halos.tab_dndlnm_sub @ (w_sat * _fsel1[:,0])
                else:
                    lum1_m = self._get_lum_hm(z, wave1)
                    lum1_eff = self.get_lum_eff(z, lum1_m, _fsel1)

                    lum1 = self.halos.tab_dndlnm_sub @ (w_sat * lum1_eff)

            # This will be a delta function for centrals and NFW for sats,
            # generally, though we do now have options to model resolved
            # galaxy surface brightness profiles too ('einasto').
            uofk1 = self.get_prof(z, k)

            ##
            # On to the intensity piece of the cross.
            # Now we do have a diffuse treatment.
            if pop2.is_central_pop or pop2.is_diffuse:
                # If isnum2, we're doing galaxy/galaxy autos
                if isnum2:
                    assert not pop2.is_diffuse, "This shouldnt happen but checking anyways"
                    lum2 = 1.
                else:
                    lum2_m = pop2._get_lum_hm(z, wave2)
                    
                    # We only get 1-h contributions from halos whose corresponding
                    # `fsel1` values are > 0.
                    lum2 = pop2.get_lum_eff(z, lum2_m, _w2)
            else:
                w_sat = pop2.tab_focc[iz] * pop2.tab_fsurv[iz] \
                    * self._tab_trapz_w_lnm

                # If isnum2, we're doing galaxy/galaxy autos
                if isnum2:                    
                    
                    # Latent assumption here is that satellites are
                    # agnostic about their central -- eventually could
                    # add another focc factor.
                    # We integrate along Mh,sat
                    lum2 = self.halos.tab_dndlnm_sub @ (w_sat * _fsel2[:,0])
                # Otherwise, galaxy/EBL cross
                else:
                    
                    lum2_m = pop2._get_lum_hm(z, wave2)
                    
                    # See not in central/diffuse block above about 
                    # _fsel1 NOT hitting the intensity field.
                    lum2_eff = pop2.get_lum_eff(z, lum2_m, _fsel2)

                    lum2 = self.halos.tab_dndlnm_sub @ (w_sat * lum2_eff)

            uofk2 = pop2.get_prof(z, k)

            # Final product. Profiles are (Mh,) for scalar k, (Mh, k) for
            # array k, in which case other (Mh,) factors need a new axis.
            if np.ndim(uofk1) == 2 or np.ndim(uofk2) == 2:
                col = lambda a: a[:,None] if np.ndim(a) == 1 else a
                f = col(dndlnm * lum1) * uofk1 * col(lum2) * uofk2
            else:
                f = dndlnm * lum1 * uofk1 * lum2 * uofk2

        # Integrate over mass (first axis)
        return np.trapezoid(f, x=self.halos.tab_lnM, axis=0)
        
    def get_ps_2h(self, z, k, wave1, wave2, isnum1=0, isnum2=0, 
        fsel1=1, fsel2=1, pop2=None):
        """
        Compute the 2-halo power spectrum in 3-D.
        """

        if not self.pf['pop_include_2h']:
            return 0
        
        # If this is an "inter-population term," we have two integrals
        # to compute. Otherwise, just one.
        is_inter_pop = pop2 is not None

        if is_inter_pop and (not pop2.pf['pop_include_2h']):
            return 0

        #
        f1 = self.get_ps_kernel(z, k, term=2, wave=wave1, 
            isnum=isnum1, fsel=fsel1)
        
        iz = self.get_zindex(z)
        b_h = self.halos.tab_bias[iz]

        # Biases here carry luminosity units and so aren't 
        # the usual intensity-weighted bias factors that appear 
        # in papers (but that's OK).
        b_1 = np.trapezoid(b_h * f1, x=self.halos.tab_lnM)

        if is_inter_pop:
            f2 = pop2.get_ps_kernel(z, k, term=2, wave=wave2,
                isnum=isnum2, 
                fsel=fsel2)

            b_2 = np.trapezoid(b_h * f2, x=self.halos.tab_lnM)
            
        else:
            if (wave2 is None) or (np.allclose(wave1, wave2)):
                b_2 = b_1
            else:
                f2 = self.get_ps_kernel(z, k, term=2, wave=wave2,
                    isnum=isnum2, 
                    fsel=fsel1)

                b_2 = np.trapezoid(b_h * f2, x=self.halos.tab_lnM)

        # Retrieve matter power spectrum
        pmm = self.halos.get_ps_mm(z, k=k)

        return b_1 * b_2 * pmm

    def get_ps_3d(self, scale, wave_obs1, wave_obs2=None, fsel1=1, fsel2=1,
        include_shot=True, include_1h=True, include_2h=True, use_pb=True,
        raw=False, nebular_only=False, pop2=None, fsel12=None, separate_terms=False):
        """
        Compute the angular power spectrum of this galaxy population.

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
        """

        zarr = self.halos.tab_z
        
        zlo = max(self.zdead, self.pf['final_redshift'])
        zok  = np.logical_and(zarr > zlo, zarr <= self.zform)

        if wave_obs2 is None:
            wave_obs2 = wave_obs1
        
        w1 = np.mean(wave_obs1)
        w2 = np.mean(wave_obs2)

        if 0.01 <= w1 < 100:
            w1_n = f"{w1:.3f} micron"
        elif 0.01 <= get_wave_or_equivalent(w1, 'mic', 'keV') < 100:
            w1_n = f"{get_wave_or_equivalent(w1, 'mic', 'keV'):.3f} keV"
        else:
            w1_n = f"{get_wave_or_equivalent(w1, 'mic', 'ghz'):.3f} GHz"
            assert 0.01 <= get_wave_or_equivalent(w1, 'mic', 'ghz').mean() <= 1e2

        if 0.01 <= w2 < 100:
            w2_n = f"{w2:.3f} micron"
        elif 0.01 <= get_wave_or_equivalent(w2, 'mic', 'keV') < 100:
            w2_n = f"{get_wave_or_equivalent(wave_obs2, 'mic', 'keV').mean():.3f} keV"
        else:
            w2_n = f"{get_wave_or_equivalent(wave_obs2, 'mic', 'ghz').mean():.3f} GHz"
            assert 0.01 <= get_wave_or_equivalent(wave_obs2, 'mic', 'ghz').mean() <= 1e2

        name = w1_n if np.all(wave_obs1 == wave_obs2) \
            else f'{w1_n} x {w2_n}'

        if type(scale) != np.ndarray:
            scale = np.array([scale])

        assert type(scale[0]) in numeric_types

        ##
        # Loop over redshift, computing all scales at once: only the
        # profiles and matter PS depend on k, so z-dependent quantities
        # (luminosities, windows, satellite integrals) are computed once
        # per redshift rather than once per (scale, redshift).
        id2 = pop2.id_num if pop2 is not None else self.id_num
        
        pb = ProgressBar(zarr.size,
            use=use_pb and self.pf['progress_bar'],
            name=f'p(k,{name}; pop #{self.id_num} x pop#{id2})')
        pb.start()
        self._ps_obs_integrand = np.zeros((scale.size, zarr.size))
        if separate_terms:
            self._ps_obs_integrand_by_term = np.zeros((scale.size, zarr.size, 3))

        # Faster to compute distance to each redshift at the outset
        # and pass in as kwarg in successive calls.
        dist = self._get_dist_los_mpc(zarr, zok)

        for i, z in enumerate(zarr):
            if not zok[i]:
                continue
            result = self._get_ps_3d(z, scale,
                wave_obs1, wave_obs2, fsel1=fsel1, fsel2=fsel2,
                include_shot=include_shot,
                include_1h=include_1h, include_2h=include_2h,
                raw=raw, fsel12=fsel12,
                nebular_only=nebular_only, 
                pop2=pop2, separate_terms=separate_terms, d=dist[i])
                                    
            if separate_terms:
                # result is (3 terms, scales)
                self._ps_obs_integrand_by_term[:,i,:] = result.T
                self._ps_obs_integrand[:,i] = np.sum(result, axis=0)
            else:
                self._ps_obs_integrand[:,i] = result
 
            pb.update(i)
        pb.finish()

        if separate_terms:
            return self._ps_obs_integrand_by_term
        return self._ps_obs_integrand
    
    def _get_dist_los_mpc(self, zarr, zok):
        """
        Comoving distance [cMpc] to each redshift in `zarr` where `zok` is
        True (NaN elsewhere). Cached, since get_ps_3d and get_xs_3d need
        the same redshifts for every population pair and channel, and
        each distance is a numerical integral unless
        interpolate_cosmology_in_z=True.
        """
        zarr = np.asarray(zarr, dtype=float)
        zok = np.asarray(zok, dtype=bool)

        if not hasattr(self, '_cache_dist_los'):
            self._cache_dist_los = {}

        key = (zarr.tobytes(), zok.tobytes())
        if key not in self._cache_dist_los:
            dist = np.full(zarr.size, np.nan)
            dist[zok] = [self.cosm.get_dist_los_comoving(0., z)
                for z in zarr[zok]]
            dist /= cm_per_mpc
            dist.flags.writeable = False
            self._cache_dist_los[key] = dist

        return self._cache_dist_los[key]

    def _get_ps_3d(self, z, scale, wave_obs1, wave_obs2, 
        include_shot=True, include_1h=True, include_2h=True, raw=False,
        isnum1=0, isnum2=0, fsel1=1, fsel2=1, fsel12=None,
        nebular_only=False, pop2=None, selection_criteria=None, 
        separate_terms=False, d=None):
        """
        Compute integrand of angular power spectrum integral.

        `d` is the comoving distance to `z` [cMpc], if already known
        (see _get_dist_los_mpc).
        """

        ##
        # Convert to Angstroms in rest frame. Determine emissivity.
        # Note: the units of the emisssivity will be different if `wave_obs`
        # is a tuple vs. a number. In the former case, it will simply
        # be in erg/s/cMpc^3, while in the latter, it will carry an extra
        # factor of Hz^-1.
        if wave_obs1 is None:
            wave1 = None
        elif type(wave_obs1) in [int, float, np.float64]:
            # Get rest wavelength in Angstroms
            wave1 = wave_obs1 * 1e4 / (1. + z)
        else:
            # Get rest wavelengths
            wave1 = tuple(np.array(wave_obs1) * 1e4 / (1. + z))

        is_galaxy_auto = (isnum1 and isnum2)
        is_galaxy_cross = isnum1 + isnum2 == 1
        
        if is_galaxy_auto:
            wave2 = None
        elif type(wave_obs2) in [int, float, np.float64]:
            assert type(wave_obs2) == type(wave_obs1)
            # Get rest wavelength in Angstroms
            wave2 = wave_obs2 * 1e4 / (1. + z)
        else:
            assert type(wave_obs2) == type(wave_obs1)
            # Get rest wavelengths
            wave2 = tuple(np.array(wave_obs2) * 1e4 / (1. + z))
            
        ##
        # Need angular diameter distance and H(z) for all that follows
        if d is None:
            d = self.cosm.get_dist_los_comoving(0., z) / cm_per_mpc

        ##
        # Must retrieve redshift-dependent k given fixed angular scale.
        k = (scale + 0.5) / d
        
        ##
        # First: compute 3-D power spectrum
        # Note that ps3d here will have units of luminosity^2 * length^-3 
        # for autos and internal crosses because the matter PS yields a 
        # factor of volume, but then both bias factors carry inverse 
        # volume factors. For shot noise, the length^-3 comes directly
        # from integrating over the HMF.

        ps3d = 0.0
        if include_2h:
            ps_2h = self.get_ps_2h(z, k, wave1=wave1, wave2=wave2, #raw=False,
                #nebular_only=False, 
                isnum1=isnum1, isnum2=isnum2, 
                fsel1=fsel1, fsel2=fsel2,
                pop2=pop2)
            ps3d += ps_2h
        else:
            ps_2h = np.zeros_like(k)
        
        if include_shot:
            ps_shot = self.get_ps_sh(z, k, wave1=wave1, wave2=wave2,
                #raw=self.pf['pop_1h_nebular_only'], 
                isnum1=isnum1, isnum2=isnum2, 
                fsel1=fsel1, fsel2=fsel2,
                fsel12=fsel12,
                pop2=pop2)
            
            ps3d += ps_shot
        else:
            ps_shot = np.zeros_like(k)

        if include_1h:
            ps_1h = self.get_ps_1h(z, k, wave1=wave1, wave2=wave2,
                #raw=not self.pf['pop_1h_nebular_only'],
                #nebular_only=self.pf['pop_1h_nebular_only'],
                isnum1=isnum1, isnum2=isnum2, 
                fsel1=fsel1, fsel2=fsel2, fsel12=fsel12,
                pop2=pop2)
            
            ps3d += ps_1h
        else:
            ps_1h = np.zeros_like(k)

        ## 
        # Done. Terms are scalars or arrays (one element per `scale`), and
        # some terms are k-independent, so broadcast to a common shape.
        if separate_terms:
            return np.array(np.broadcast_arrays(ps_shot, ps_1h, ps_2h))
        return ps3d * np.ones_like(k)
    
    def get_xs_3d(self, scale, wave_obs, zg, scale_units='ell',
        isnum1=0, isnum2=1, 
        pop2=None, fsel1=None, fsel2=None, fsel12=None,
        use_pb=True, separate_terms=False, **kwargs):
        """
        Compute the cross-spectrum between EBL and target galaxy population.
        """

        assert isnum1 or isnum2, \
            "This routine is for cross-spectra and galaxy autos, yet isnum1=isnum2=0!"
        
        zlo = max(zg[0], max(self.zdead, self.pf['final_redshift']))
        zhi = min(zg[1], min(self.zform, self.pf['first_light_redshift']))

        zarr = self.halos.tab_z
        below = zarr[zarr <= zlo]
        above = zarr[zarr >= zhi]
        zlo_ext = below.max() if below.size else zarr.min()
        zhi_ext = above.min() if above.size else zarr.max()

        # Keep a buffer so integrate_with_subgrid_interp can do its thing
        zok  = np.logical_and(zarr >= zlo_ext, zarr <= zhi_ext)

        if wave_obs is None:
            name = 'gg'
        else:
            name = '{:.2f} micron x galaxies'.format(np.mean(wave_obs))

        id2 = pop2.id_num if pop2 is not None else self.id_num
        name += f", pop #{self.id_num} x pop #{id2}"

        if type(scale) in numeric_types:
            scales = np.array([scale])
        else:
            scales = scale

        xs_obs_integrand = np.zeros((scale.size, zarr.size))

        if separate_terms:
            xs_obs_integrand_by_term = np.zeros((scale.size, zarr.size, 3))

        pb = ProgressBar(zarr.size,
            use=use_pb and self.pf['progress_bar'],
            name=f'p(k,{name})')
        pb.start()

        dist = self._get_dist_los_mpc(zarr, zok)

        # Loop over redshift, computing all scales at once (see get_ps_3d).
        for i, z in enumerate(zarr):
 
            if zok[i] == 0:
                continue

            result = self._get_ps_3d(z, scales,
                wave_obs, wave_obs2=wave_obs, 
                isnum1=isnum1, isnum2=isnum2,
                fsel1=fsel1, fsel2=fsel2, pop2=pop2,
                separate_terms=separate_terms,
                fsel12=fsel12, d=dist[i],
                **kwargs)
            
            if separate_terms:
                # result is (3 terms, scales) for each z
                xs_obs_integrand_by_term[:,i,:] = result.T
                xs_obs_integrand[:,i] = np.sum(result, axis=0)
            else:
                xs_obs_integrand[:,i] = result

            if np.any(np.isnan(xs_obs_integrand[:,i])):
                raise ValueError("Got NaNs in our Limber integrand!")
             
            pb.update(i)
        pb.finish()

        if separate_terms:
            return xs_obs_integrand_by_term
        return xs_obs_integrand
                
    def _guess_Mmin(self):
        """
        Super non-general at the moment sorry.
        """

        fn = self.pf['feedback_LW_guesses']

        if fn is None:
            return None

        if type(fn) is str:
            anl = ModelSet(fn)
        elif isinstance(fn, ModelSet):
            anl = fn
        else:
            zarr, Mmin = fn

            if np.all(np.logical_or(np.isinf(Mmin), np.isnan(Mmin))):
                print("Provided Mmin guesses are all infinite or NaN.")
                return None

            return np.interp(self.halos.tab_z, zarr, Mmin)

        # HARD CODING FOR NOW
        blob_name = 'popIII_Mmin'
        Mmin = anl.ExtractData(blob_name)[blob_name]
        zarr = anl.get_ivars(blob_name)[0]

        ##
        # Remember: ModelSet will have {}'s and guesses_from will not.
        ##
        kw = {par: self.pf[par] \
            for par in self.pf['feedback_LW_guesses_from']}

        score = 0.0
        pid = self.pf['feedback_LW_sfrd_popid']
        for k, par in enumerate(self.pf['feedback_LW_guesses_from']):
            p_w_id = '%s{%i}' % (par, pid)

            if p_w_id not in anl.parameters:
                continue

            ind = list(anl.parameters).index(p_w_id)

            vals = anl.chain[:,ind]

            score += np.abs(np.log10(vals) - np.log10(kw[par]))

        best = np.argmin(score)

        return np.interp(self.halos.tab_z, zarr, Mmin[best])
