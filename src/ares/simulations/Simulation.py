import os
import copy
import pickle
import numpy as np
from ..util import ProgressBar
from ..util import ParameterFile
from ..util.Stats import bin_c2e
from .Global21cm import Global21cm
from types import FunctionType, NoneType
from ..util.Units import get_wave_or_equivalent
from .PowerSpectrum21cm import PowerSpectrum21cm
from ..util.Math import integrate_with_subgrid_interp
from ..physics.Constants import cm_per_mpc, c, s_per_yr, erg_per_ev, \
    erg_per_s_per_nW, h_p, cm_per_m, sqdeg_per_std

from ..util.Units import get_dwave_or_equivalent

class Simulation(object):
    def __init__(self, pf=None, pf_updates=None, **kwargs):
        """ Wrapper class designed to facilitate easy runs of any simulation. """

        if pf is None:
            assert kwargs is not None, \
                "Must provide parameters to initialize a Simulation!"

        self.kwargs = kwargs

        if pf is None:
            self.pf = ParameterFile(is_sim_level=True, **kwargs)
        else:
            self.pf = pf

            ##
            # This is a sneaky way to not have to re-initialize an
            # entire ParameterFile if we're running lots of models.
            # Just need to remember that `self.pf` does not contain
            # population-specific parameters, so much parse parameter
            # names here and inject into correct element of self.pf.pfs,
            # i.e., the individual ParameterFile for each population.
            if pf_updates is not None:
                for par in pf_updates:
                    ib = par.find('{')
                    if ib == -1:
                        if self.pf['verbose']:
                            print(f"# Ignoring par={par} in updates.")
                        continue

                    popid = int(par[ib+1:ib+2])
                    newname = par.strip(f"{{{popid}}}")
                    self.pf.pfs[popid][newname] = pf_updates[par]

    @property
    def sim_gs(self):
        if not hasattr(self, '_sim_gs'):
            self._sim_gs = Global21cm(pf=self.pf, **self.kwargs)
        return self._sim_gs

    @sim_gs.setter
    def sim_gs(self, value):
        """ Set global 21cm instance by hand. """
        self._sim_gs = value

    @property
    def sim_ps(self):
        if not hasattr(self, '_sim_ps'):
            self._sim_ps = PowerSpectrum21cm(pf=self.pf, **self.kwargs)
            self._sim_ps.gs = self.sim_gs
        return self._sim_ps

    #@ps.setter
    #def ps(self, value):
    #    """ Set power spectrum 21cm instance by hand. """
    #    self._ps = value

    @property
    def history(self):
        if not hasattr(self, '_history'):
            self._history = {}
        return self._history

    @property
    def mean_intensity(self):
        if not hasattr(self, '_mean_intensity'):
            self._mean_intensity = self.sim_gs.medium.field
        return self._mean_intensity

    @property
    def background_intensity(self):
        return self.mean_intensity

    def _cache_ebl(self, wave_units='mic', flux_units='SI', zlow=None, 
        compute_via_counts=False):
        if not hasattr(self, '_cache_ebl_'):
            self._cache_ebl_ = {}

        # Could be clever and convert units here.
        if (wave_units, flux_units, zlow, compute_via_counts) in self._cache_ebl_:
            _data = self._cache_ebl_[(wave_units, flux_units, zlow, compute_via_counts)]
            return _data

        return None

    def get_ebl_intensity(self, wave_units='mic', flux_units='SI', pops=None,
        zlow=None, bands=None, magbins=None, compute_via_counts=False, **kwargs):
        """
        Return the extragalactic background light (EBL) over all wavelengths.

        Parameters
        ----------
        wave_units : str
            Current options: 'eV', 'microns', 'Ang'
        flux_units : str
            Current options: 'cgs', 'SI'
        pops : list
            If supplied, should be a list of populations to be included, i.e.,
            their (integer) ID numbers (see `self.pops` attribute for list
            of objects).
        zlow : int, float
            If provided, will truncate integral over redshift so that the EBL
            includes only emission from sources at z >= zlow.
        bands : np.ndarray
            If provided, a 2-D array defining a series of band edges (in 
            microns). In this case, rather than integrating RTE to obtain 
            mean EBL intensity, we will first generate galaxy number counts 
            in these `bands`, and subsequently integrate to obtain the mean
            EBL intensity. This is a useful cross-check and should yield 
            consistent results with the `bands=None` solution.
        magbins : np.ndarray 
            If `bands` is not None, also need to decide on magnitude bins.
            These are bin centers in *apparent* AB mags.


        .. note :: 'SI' units means nW / m^2 / sr, 'cgs' means erg/s/Hz/sr.

        Returns
        -------
        Dictionary containing EBL for each source population, with the ID
        number used as a dictionary key. Each element is a tuple containing
        the (observed energies (or wavelengths) in `wave_units`,
        observed fluxes in `flux_units`).

        """

        cached_result = self._cache_ebl(wave_units, flux_units, zlow, compute_via_counts)
        if cached_result is not None:
            data = cached_result
        else:
            data = {}

        if (not self.background_intensity._run_complete) and (not compute_via_counts):
            self.background_intensity.run(include_pops=pops)

        for i in range(len(self.pops)):
            if i in data:
                continue

            if pops is not None:
                if i not in pops:
                    continue

            if zlow is not None:
                zf = zlow
            else:
                zf = self.pops[i].zdead
            
            if self.pops[i].pf['pop_mask'] is not None:
                print(f"! WARNING: pop_mask != None, non-standard for mean EBL runs!")
            #assert self.pops[i].pf['pop_mask'] is None, \
            #    "Turn off mask (via `pop_mask`) before computing mean EBL!"
            
            if compute_via_counts:
                assert bands is not None, "Must provide `bands`."
                assert bands.ndim == 2, "Must provide `bands` as 2-D array of band edges."
                assert magbins is not None, "Must provide `magbins`."

                magbins_e = bin_c2e(magbins)

                fbins = 10**((magbins + 48.60) / -2.5)
                
                ##
                # Loop over bands, integrate galaxy counts
                x = np.mean(bands, axis=1)
                flux = np.zeros(bands.shape[0])

                pb = ProgressBar(x.size, name=f'ebl(pop={i}|cts)', use=self.pf['progress_bar'])
                pb.start()
                for j, band in enumerate(bands):
                    pb.update(j)
                    
                    num = self.get_galaxy_number_counts(band, magbins, pops=i,
                        units=wave_units, **kwargs)
                    
                    # Cumulative flux [convert to nW m^-2 sr^-1 Hz^-1]
                    tot_Jy = np.trapezoid(num[i] * fbins, x=magbins) / 1e-23
                    
                    nu = c / (np.mean(band) * 1e-4)

                    flux[j] = tot_Jy * 1e-23 * nu * (1e2)**2 \
                        * sqdeg_per_std / erg_per_s_per_nW
                
                pb.finish()

                # In this case, x and flux are always in ascending wavelength

            else:
                # This already multiplies by nu when flux_units='si'
                _x, _flux = self.mean_intensity.get_spectrum(zf=zf, popids=i,
                    units=flux_units, xunits=wave_units)
                
                # Need to flip
                _x = _x[-1::-1]
                _flux = _flux[-1::-1]

                if bands is None:
                    x = _x
                    flux = _flux
                else:
                    x = bands.mean(axis=1)
                    flux = np.interp(x, _x, _flux)

            data[i] = x, flux

        # Cache
        # Can't cache: compute_via_counts may have provided zmin, zmax
        #self._cache_ebl_[(wave_units, flux_units, zlow, compute_via_counts)] = data

        return data

    def get_ebl_ps(self, scales, waves, 
        masking_criteria=None, waves2=None, 
        wave_units='mic', wave_units2=None,
        flux_units='SI', flux_units2=None, pops=None,
        include_inter_pop=True, cache_ipop_mtx=None, **kwargs):
        """
        Compute power spectrum of EBL at some observed wavelength(s).

        Parameters
        ----------
        scales : int, float, np.ndarray
            Ell modes of interest.
        waves : int, float, np.ndarray
            Wavelengths at which to compute power spectra in `wave_units`.
            Note that if 2-D, must have shape (number of bins, 2), in which
            case the power spectra will be computed in series of bandpasses.
        waves2 : int, float, np.ndarray

        pops : list, tuple
            If provided, sets the ID numbers of populations that will be
            included in the model. In other words, any population *not* included
            in this list will be skipped. By default, this is None and all
            source populations defined by the parameters (self.pf) are
            included.
        include_inter_pop : bool
            This flag determines whether "inter-population cross terms" are
            included in the calculation.
        cache_ipop_mtx : tuple
            If provided, the results of a previous run some "core group" of
            source populations that are also being run here. Allows us
            to simply read-in the results and move on to new source populations.
            Structure: ((ell modes, channels), ps_by_z from previous run)
        wave_units : str
            Current options: 'eV', 'microns', 'Ang'
        flux_units : str
            Current options: 'cgs', 'SI'

        Optional keyword arguments
        --------------------------
        The `get_ps_3d` methods within ares.populations objects take a
        number of optional arguments that control the output. These include:

        include_1h : bool
            If False, exclude 1-halo term from calculation [Default: True]
        include_2h : bool
            If False, exclude 2-halo term from calculation [Default: True]
        include_shot : bool
            If False, exclude shot noise term from calculation [Default: True]


        Returns
        -------
        Tuple containing (scales, 2 pi / scales or l*l(+1),
            waves, power spectra).

        Note that the power spectra are return as 2-D arrays with shape
        (len(scales), len(waves))

        """

        # Make sure we do mean background first in case LW feedback is on.
        #if not self.mean_intensity._run_complete:
        #    self.mean_intensity.run()

        # Make sure things are arrays
        if type(scales) != np.ndarray:
            scales = np.array([scales])
        if type(waves) != np.ndarray:
            waves = np.array([waves])

        if waves.ndim == 2:
            assert waves.shape[1] == 2, \
                "If `waves` is 2-D, must have shape (num waves, 2)."

        # Eventually might modify for cross-correlations
        # Could keep flux_units2 to correspond to waves2 or something.
        if flux_units.lower() == 'si':
            to_ps_units = cm_per_m**2 / erg_per_s_per_nW / cm_per_mpc**2
        elif flux_units.lower() == 'mjy':
            to_ps_units = 1e17 / cm_per_mpc**2
        elif flux_units.lower() == 'cgs':
            to_ps_units = 1 / cm_per_mpc**2
        else:
            raise NotImplemented('help')
        
        if flux_units2 is None:
            flux_units2 = flux_units
        
        if flux_units2.lower() == 'si':
            to_ps_units2 = cm_per_m**2 / erg_per_s_per_nW / cm_per_mpc**2
        elif flux_units2.lower() == 'mjy':
            to_ps_units2 = 1e17 / cm_per_mpc**2
        elif flux_units2.lower() == 'cgs':
            to_ps_units2 = 1 / cm_per_mpc**2
        else:
            raise NotImplemented('help')
        

        #if wave_units.lower().startswith('mic'):
        #    pass
#
        #else:
        #    raise NotImplemented('help')

        # Do some error-handling if waves is 2-D: means the user provided
        # bandpasses instead of a set of wavelengths.

        # If waves2 is None, it means we're doing autos.
        # In general, for each channel in `waves`, with index `k`,
        # we'll cross-correlate with the k'th element of waves2.
        # In principle 
        if waves2 is None:
            waves2 = waves
            is_autos = True
        else:
            is_autos = False

        if wave_units2 is None:
            wave_units2 = wave_units

        # Convert input units to microns, native unit for all fluctuation calculations
        xmic = get_wave_or_equivalent(waves, wave_units, 'mic')
        xmic2 = get_wave_or_equivalent(waves2, wave_units2, 'mic')

        zarr = self.halos.tab_z
        #ps = np.zeros((len(self.pops), len(scales), len(waves), len(zarr)))
        #px = np.zeros((len(self.pops), len(self.pops), len(scales), len(waves), len(zarr)))
        # Save contributing pieces

        # Save redshift chunks
        ps_z = np.zeros((len(self.pops), len(self.pops),
            len(scales), len(waves), zarr.size, 3))
        
        # Generate masks first
        #fmask = self.get_masks(masking_criteria, pops)
        # Map windows (exact NOT K, 4 layers), one per distinct mask.
        common_mask = type(masking_criteria) in [dict, NoneType]
        if not common_mask:
            assert len(masking_criteria) == len(waves), \
                "If providing list of masks must be one per channel!"
        Kk = (lambda k: masking_criteria) if common_mask else \
             (lambda k: masking_criteria[k])
        kc = lambda k: 0 if common_mask else k
        nwin = 1 if common_mask else len(waves)
        fmap = [self.get_map_window(None, Kk(k), pops=pops)
            for k in range(nwin)]

        ##
        # Loop over source populations and compute power spectrum.
        for i, pop in enumerate(self.pops):

            # Honor user-supplied list of populations to include
            if pops is not None:
                if i not in pops:
                    continue

            for j, popx in enumerate(self.pops):
                # Don't recompute terms we already have
                # (symmetry about diagonal for intensity autos with wave1=wave2
                # allows us to just record existing results and move on)
                if is_autos and (j > i):
                    # We'll fill these elements when we're all done.
                    continue

                # Honor user-supplied list of populations to include
                if pops is not None:
                    if j not in pops:
                        continue
                
                for k, wave in enumerate(waves):

                    # Try to load from cache [optional]
                    if (cache_ipop_mtx is not None) and include_inter_pop:
                        (_ell_, _chan_), _pz = cache_ipop_mtx
                        _npops = _pz.shape[0]
                        # If we're covered by the cache, use it
                        if (i < _npops) and (j < _npops):
                            # Assumes cache_ipop_mtx is in 
                            # same units as requested here!
                            # Could add check later.
                            #px[i,j,:,:] = _px[i,j,:,:] / to_ps_units
                            #ps_z[i,j,:,:,:] = _pz[i,j,:,:,:] / to_ps_units / to_ps_units2
                            #continue
                            # Find the right wavelength/zbin combo in the cache
                            # and enforce a perfect match.
                            
                            _k_ = np.argmin(np.abs(wave.mean() - _chan_.mean(axis=1)))
                            assert np.allclose(_chan_[_k_], wave, atol=1e-3), \
                                f"Mismatch in _chan_[k]={_chan_[k]} and wave={wave}!"

                            if not np.allclose(xmic2[k], xmic[k]):
                                raise NotImplemented('need to be careful with caching for internal cross')
                            
                            if (_ell_.size == scales.size) \
                                and np.allclose(_ell_, scales):
                                ps_z[i,j,:,k,:,:] = _pz[i,j,:,_k_,:] / to_ps_units / to_ps_units2
                            else:
                                for ll, _l_ in enumerate(scales):
                                    iell = np.argmin(np.abs(_l_ - _ell_))
                                    assert _ell_[iell] == _l_, \
                                        f"Closest cached scale is not a match! {scales[iell]} v {_l_}"
                                    ps_z[i,j,ll,k,:,:] = _pz[i,j,iell,_k_,:,:] / to_ps_units / to_ps_units2
                            continue

                    #if type(masking_criteria) in [dict, NoneType]:
                    #    fsel1 = 1-fmask[i]
                    #else:
                    #    fsel1 = 1-fmask[k][i]
#
                    if not (include_inter_pop) and (i != j):
                        continue
#
                    #if type(masking_criteria) in [dict, NoneType]:
                    #    fsel2 = 1-fmask[j]
                    #else:
                    #    fsel2 = 1-fmask[k][j]

                    W = fmap[kc(k)]
                    #self._set_ihl_masks(W, Kk(k))


                    ##
                    # Cross terms only from here on
                    ps_z[i,j,:,k,:,:] = pop.get_ps_3d(scales,
                        wave_obs1=xmic[k], wave_obs2=xmic2[k],
                        fsel1=W[i], fsel2=W[j], fsel12=W[i],
                        separate_terms=1,
                        pop2=popx, **kwargs)
                    

                ##
                # Clear out some memory -- u(k|M) tabs can be big.
                #if hasattr(pop.halos, '_tab_u_nfw'):
                #    del pop.halos._tab_u_nfw

        ##
        # For autos, need to fill in blank elements in the upper-half
        # of the pop-pop matrix that are just duplicates of the
        # lower half of the matrx.
        if is_autos:
            iu = np.triu_indices(len(self.pops), k=1)
            ps_z[iu] = ps_z[(iu[1], iu[0])]

        ##
        # Final step: integrate along redshift axis.
        ps, ps_by_pop = self.get_limber_integral(ps_z.sum(axis=-1), 
            waves=xmic, waves2=xmic2)

        ##
        # Modify PS units before return
        # The 3-D power spectra should always have units of volume [cMpc^3]
        # potentially times intensity or intensity squared for EBL/galaxy 
        # crosses and EBL autos.
        # We get another factor of cMpc^-1 from integrating along the LoS.
        ps_z *= to_ps_units * to_ps_units2
        ps *= to_ps_units * to_ps_units2
        ps_by_pop *= to_ps_units * to_ps_units2
        

        if pops is None:
            hist = self.history # poke
            self._history['ps_ebl'] = ps

        self.ps_by_pop = ps_by_pop
        self.ps_by_z = ps_z
        self.ps_by_term = self.get_ps_by_term(ps_z, 
            waves=xmic, waves2=xmic2)

        return ps
    
    def get_galaxy_subsample(self, selection_criteria, pops=None,
        return_fraction=True, is_mask=0, logic='and'):
        """
        Subject model galaxies to cuts in redshift, magnitude, and/or color.

        .. note :: This is used both for masking and for sample selection. Note 
            that if selection_criteria is None, we return ones (all galaxies are 
            selected). 

        Parameters
        ----------
        selection_criteria : dict

        Returns
        -------
        A 3-D array with dimensions corresponding to (population, z, Mh).
        Each element is the fraction of halos that satisfy the selection criteria.

        """
        
        # For a mask, our default is to NOT mask, so we initialize the f_sel
        # array to zeros
        if is_mask:
            f_sel = np.zeros((len(self.pops), self.halos.tab_z.size, 
                self.halos.tab_M.size, 2))
        # For selection, we initialize to 1 (default to selecting all galaxies).
        else:    
            f_sel = np.ones((len(self.pops), self.halos.tab_z.size, 
                self.halos.tab_M.size, 2))
                        
        if selection_criteria is None:
            return f_sel
        
        for i, pop in enumerate(self.pops):
            if pops is not None:
                if i not in pops:
                    continue

            # IHL detector
            if (not pop.is_cataloged):

                # Check for masking according to central properties
                if pop.pf['pop_ihl_suppression'] in [0, False, None]:
                    continue

                # Otherwise, doing something tricky.
                # Need to pass mask of centrals into IHL population.
                if pop.pf['pop_ihl_suppression'] == 1:
                    pop.tab_fmask_for_ihl = f_sel[0,:,:,1]
                elif pop.pf['pop_ihl_suppression'] == 2:
                    pop.tab_fmask_for_ihl = f_sel[2,:,:,1]
                elif pop.pf['pop_ihl_suppression'] == 3:
                    pop.tab_fmask_for_ihl = f_sel[0,:,:,1]
                else:
                    raise NotImplementedError('help')

                continue

            f_sel[i,:,:,:] = pop.get_galaxy_subsample(
                selection_criteria=selection_criteria, 
                return_fraction=return_fraction, logic=logic)
            
            ##
            # Need to make sure we mask out / de-select galaxies in 
            # halos outside our modeled range. 
            for j, z in enumerate(self.halos.tab_z):
                bad = np.logical_or(self.halos.tab_M > pop.get_Mmax(z),
                                    self.halos.tab_M < pop.get_Mmin(z))
                if is_mask:
                    f_sel[i,j,bad==1,0] = 1
                    f_sel[i,j,bad==1,1] = 1
                else:
                    f_sel[i,j,bad==1,0] = 0
                    f_sel[i,j,bad==1,1] = 0


        ##
        # Subtle thing: need to pre-emptively take union of
        # masks for different sources that are really the same, e.g.,
        # a HMXB population that is a different ARES source pop (by ID number)
        # but live in the same galaxies as population 0 (star-forming galaxies).
        for i, pop in enumerate(self.pops):
            if pops is not None:
                if i not in pops:
                    continue

            if pop.id_num_actual == i:
                continue
            
            if self.pf['verbose']:
                print(f"! Taking union masks for pop={pop.id_num_actual} and pop={i}.")
                
            f_sel[i,:,:,:] *= f_sel[pop.id_num_actual,:,:,:]
            f_sel[pop.id_num_actual,:,:,:] *= f_sel[i,:,:,:]

        return f_sel
    
    def get_masks(self, masking_criteria, pops=None, mask_logic='or'):
        """
        Take a set of masking criteria and compute the fraction of galaxies
        masked in every (z, Mh) bin.

        Parameters
        ----------
        masking_criteria : dict, list
            Generally our masks are supplied via, e.g., {'mag': [('sdss_z', 22)]}, 
            which means mask out galaxies brighter than 22nd magnitude (AB) in the
            SDSS z-band. Note that this criterion is in a list -- you can in principle
            provide more mag cuts that will be applied using `mask_logic`.

            If you provide a list instead, each element must be a dictionary as 
            above. Use of a list implies that a different mask is used for each
            spectral band, so the list should have the same length as the number
            of bands.

        Returns
        -------
        If `masking_criteria` is a dictionary (same mask for all bands), the output
        is an array of shape (number of populations, num redshifts, num halo masses), 
        where each element is the fraction of galaxies satisfying the masking 
        criteria. If `masking_criteria` is a list, the output will have an additional
        zeroth axis corresponding to the number of channels.

        """
        ##
        # Need to determine fraction of halos that are masked
        if masking_criteria is None:
            print(f"! WARNING: did you mean not to provide a mask?")
            fmask = np.zeros((len(self.pops), 
                len(self.halos.tab_z), len(self.halos.tab_M), 2))
        else:
            if type(masking_criteria) == dict:
                fmask = self.get_galaxy_subsample(selection_criteria=masking_criteria, 
                    pops=pops, 
                    is_mask=1, logic=mask_logic)
            else:
                fmask = []
                for mask in masking_criteria:
                    fmask.append(self.get_galaxy_subsample(selection_criteria=mask, 
                        pops=pops, 
                        is_mask=1, logic=mask_logic))

        self._fmask = np.array(fmask)
        return self._fmask
    
    def get_ebl_xcorr(self, scales, waves, zbins, 
        selection_criteria, masking_criteria, 
        selection_symmetric=False, masking_symmetric=True,
        wave_units='mic', flux_units='SI', pops=None,
        cache_ipop_mtx=None, **kwargs):
        """ Wrapper around get_ebl_x_galaxies. """
        return self.get_ebl_x_galaxies(scales, waves, zbins, 
            selection_criteria, masking_criteria, 
            selection_symmetric=selection_symmetric, 
            masking_symmetric=masking_symmetric,
            wave_units=wave_units, flux_units=flux_units, pops=pops,
            cache_ipop_mtx=cache_ipop_mtx, **kwargs)

    def get_ebl_x_galaxies(self, scales, waves, zbins, 
        selection_criteria, masking_criteria, 
        selection_symmetric=False, masking_symmetric=True,
        wave_units='mic', flux_units='SI', pops=None,
        cache_ipop_mtx=None, **kwargs):
        """
        Compute cross spectrum between EBL and galaxy population.

        Parameters
        ----------
        scales : int, float, np.ndarray
            Ell modes of interest.
        waves : int, float, np.ndarray
            Wavelengths at which to compute power spectra in `wave_units`.
            Note that if 2-D, must have shape (number of bins, 2), in which
            case the power spectra will be computed in series of bandpasses.
        selection_criteria : dict
            A dictionary defining the magnitude and/or color and/or redshift
            cuts used to select galaxies. At the moment, this is just a
            magnitude cut provided as, e.g.,
            > selection_criteria={'mag': [('sdss_z', 22)], 'z': (0, 1)}
            Note that you can also pass in an np.ndarray which is the output
            of a previous call of the form 
            > self.get_galaxy_subsample(selection_criteria)
        masking_criteria : dict
            Like `selection_criteria`, but defines the properties of galaxies
            to be masked out. Can also pass an array if you have already
            mapped the criteria into an array via `get_masks`.
        selection_symmetric : bool
            If True, galaxies that satisfy the selection criteria are
            also nulled in the map. By default, this is False because this
            is not really possible in real life without modeling or a-priori
            knowledge of source properties. 
        masking_symmetric : bool
            If True, galaxies that satisfy the masking criteria will also
            be removed from the target galaxy catalog. If False, ONLY 
            galaxies that abide by the selection criteria will be included
            in the cross-correlation with no regard for the mask.
        pops : list, tuple
            If provided, sets the ID numbers of populations that will be
            included in the model. In other words, any population *not* included
            in this list will be skipped. By default, this is None and all
            source populations defined by the parameters (self.pf) are
            included.
        include_inter_pop : bool
            This flag determines whether "inter-population cross terms" are
            included in the calculation.
        wave_units : str
            Current options: 'eV', 'microns', 'Ang'
        flux_units : str
            Current options: 'cgs', 'SI'

        Returns
        -------
        Tuple containing (scales, 2 pi / scales or l*l(+1),
            waves, power spectra).

        Note that the power spectra are returned as 3-D arrays with shape
        (number of populations, number of ell modes, number of wavelengths).

        """

        # Make sure things are arrays
        if type(scales) != np.ndarray:
            scales = np.array([scales])
        if type(waves) != np.ndarray:
            waves = np.array([waves])
        if type(zbins) != np.ndarray:
            zbins = np.array(zbins)
        if pops is None:
            pops = [i for i in range(len(self.pops))]
        
        assert zbins.ndim == 2, "Must provide 2-D array of redshift bin edges!"

        # Do some error-handling if waves is 2-D: means the user provided
        # bandpasses instead of a set of wavelengths.
        if waves.ndim == 2:
            assert waves.shape[1] == 2, \
                "If `waves` is 2-D, must have shape (num waves, 2)."

        if wave_units.lower().startswith('mic'):
            pass
        else:
            raise NotImplemented('help')
        
        if flux_units.lower() == 'si':
            to_ps_units = cm_per_m**2 / erg_per_s_per_nW / cm_per_mpc**2
        elif flux_units.lower() == 'mjy':
            to_ps_units = 1e17 / cm_per_mpc**2
        elif flux_units.lower() == 'cgs':
            to_ps_units = 1. / cm_per_mpc**2
        else:
            raise NotImplemented('help')

        ps = np.zeros((len(scales), len(waves), len(zbins)))
        
        # Save contributing pieces

        # [optonal] Save redshift chunks
        zarr = self.halos.tab_z
        ps_z = np.zeros((len(self.pops), len(self.pops),
            len(scales), len(waves), len(zbins), zarr.size, 3))

        # Read-in or generate selection function and mask from scratch.
        
        if (type(masking_criteria) == np.ndarray) or (type(selection_criteria) == np.ndarray):
            raise NotImplementedError('Please pass dicts for *_criteria')
        
        common_mask = type(masking_criteria) in [dict, NoneType]
        if not common_mask:
            assert len(masking_criteria) == len(waves), \
                "If providing list of masks must be one per channel!"

        below = zarr[zarr <= np.min(zbins)]
        above = zarr[zarr >= np.max(zbins)]
        zlo_ext = below.max() if below.size else zarr.min()
        zhi_ext = above.min() if above.size else zarr.max()

        _sel = {} if selection_criteria is None else dict(selection_criteria)
        if 'z' in _sel:
            raise ValueError("Already provided `z` in selection_criteria!")
        _sel['z'] = (zlo_ext, np.nextafter(zhi_ext, np.inf))

        #
        Kk = (lambda k: masking_criteria) if common_mask else \
             (lambda k: masking_criteria[k])
        nwin = 1 if common_mask else len(waves)
        fgal_allz = [self.get_catalog_window(_sel, Kk(k), pops=pops,
            masking_symmetric=masking_symmetric) for k in range(nwin)]
        fmap_allz = [self.get_map_window(_sel, Kk(k), pops=pops,
            selection_symmetric=selection_symmetric) for k in range(nwin)]
        fjnt_allz = [self.get_joint_window(_sel, Kk(k), pops=pops,
            selection_symmetric=selection_symmetric,
            masking_symmetric=masking_symmetric) for k in range(nwin)]
        
        #if common_mask:
        #    fgal_allz = [self.get_catalog_window(_sel, masking_criteria,
        #        pops=pops, masking_symmetric=masking_symmetric)]
        #else:
        #    fgal_allz = [self.get_catalog_window(_sel, m, pops=pops,
        #        masking_symmetric=masking_symmetric) for m in masking_criteria]
        
        kc = lambda k: 0 if common_mask else k   # channel -> window index

        # Get full z-dependent number density
        num_pz = np.zeros((len(self.pops), len(waves), len(zarr)))

        ##
        # Loop over source populations and compute number density
        for i, pop in enumerate(self.pops):
            if pops is not None:
                if i not in pops:
                    continue
                
            #if common_mask:
            #    num_i = self.pops[i].get_num_from_fsel(
            #        fsel_allz[i] * (1 - fmask[i]) if masking_symmetric \
            #        else fsel_allz[i] 
            #    )
            #    for k in range(len(waves)):
            #        num_pz[i,k,:] = num_i.copy()
            #else:
            #    for k in range(len(waves)):
            #        num_pz[i,k,:] = self.pops[i].get_num_from_fsel(
            #            fsel_allz[i] * (1 - fmask[k,i]) if masking_symmetric \
            #            else fsel_allz[i]
            #        )

            for k in range(len(waves)):
                if common_mask and k > 0:
                    num_pz[i,k,:] = num_pz[i,0,:]
                    continue
                num_pz[i,k,:] = self.pops[i].get_num_from_fsel(
                    fgal_allz[kc(k)][i])

        ##
        # Now get Limber integrand for each zbin/channel pair.
        num_p = np.zeros((len(self.pops), len(waves), len(zbins), 2))
        for h, zbin in enumerate(zbins):

            zlo, zhi = zbin
            zlo = max(zlo, self.pf['final_redshift'])
            zhi = min(zhi, self.pf['initial_redshift'])

            ##
            # Need to determine fraction of halos that are selected 
            # Can we just modify fsel_allz?
            # Apply this redshift bin onto existing selection function
            # (which will be z-dep through mag cut and any overarching z cut
            # but won't know about this particular z bin).
            below = zarr[zarr <= zbin[0]]
            above = zarr[zarr >= zbin[1]]
            zlo_ext = below.max() if below.size else zarr.min()
            zhi_ext = above.min() if above.size else zarr.max()
            
            zkeep = np.logical_and(zarr >= zlo_ext, zarr <= zhi_ext)
            #fgal = [f * zkeep[None,:,None,None] for f in fgal_allz]
            fgal = [f * zkeep[None,:,None,None] for f in fgal_allz]
            fjnt = [f * zkeep[None,:,None,None] for f in fjnt_allz]


            if all(np.all(f[:,:,:,0] == 0) for f in fgal):
                if self.pf['verbose']:
                     print(f"! No galaxies found satisfying selection!")
                     print(f"! z={zbin}, selection:", selection_criteria)
                continue
            else:
                if self.pf['verbose']:
                    print(f"! Generating crosses in z={zlo:.3f}-{zhi:.3f}...")
            
            for i, pop in enumerate(self.pops):

                # Honor user-supplied list of populations to include
                if pops is not None:
                    if i not in pops:
                        continue

                for j, popx in enumerate(self.pops):

                    # Honor user-supplied list of populations to include
                    if pops is not None:
                        if j not in pops:
                            continue

                    for k, wave in enumerate(waves):
                        
                        if j == 0:
                            num_p[i,k,h,0] = self.pops[i].get_num_from_fsel(
                                fgal[kc(k)][i], zbin=(zlo, zhi))
                            num_p[i,k,h,1] = self.pops[i].get_num_from_fsel(
                                fgal[kc(k)][i], zbin=(zlo, zhi), 
                                volume_density=False)

                        # Try to load from cache [optional]
                        if (cache_ipop_mtx is not None):
                            (_ell_, _chan_, _zbins_), _pz = cache_ipop_mtx

                            _npops = _pz.shape[0]
                            # If we're covered by the cache, use it
                            if (i < _npops) and (j < _npops):

                                # Find the right wavelength/zbin combo in the cache
                                # and enforce a perfect match.
                                _h_ = np.argmin(np.abs(np.mean(zbin) - np.mean(_zbins_, axis=1)))
                                assert np.allclose(_zbins_[_h_], zbin, atol=1e-3)

                                _k_ = np.argmin(np.abs(wave.mean() - _chan_.mean(axis=1)))
                                assert np.allclose(_chan_[_k_], wave, atol=1e-3)
                                
                                if (_ell_.size == scales.size) \
                                    and np.allclose(_ell_, scales):
                                    ps_z[i,j,:,k,h,:] = _pz[i,j,:,_k_,_h_,:] / to_ps_units
                                else:
                                    for ll, _l_ in enumerate(scales):
                                        iell = np.argmin(np.abs(_l_ - _ell_))
                                        assert _ell_[iell] == _l_, \
                                            f"Closest cached scale is not a match! {scales[iell]} v {_l_}"
                                        ps_z[i,j,ll,k,h,:] = _pz[i,j,iell,_k_,_h_,:] / to_ps_units

                                continue

                        # masking_symmetric: a pop-i galaxy bright enough to be
                        # masked is removed from the catalog. Fold pop i's *own*
                        # mask into the galaxy window here (same as num_p above),
                        # so get_ps_* never needs pop j's mask on the galaxy side.
                        # fsel_g = fsel1 * fsel1b if masking_symmetric else fsel1
                        # fsel_g = fgal[kc(k)][i]

                        # Intensity window: pop j's unmasked sources, optionally
                        # restricted to pop j's (un)targeted sources.
                        #if selection_symmetric == 1:
                        #    fsel_I = fsel[j] * fsel2
                        #elif selection_symmetric == -1:
                        #    fsel_I = (1 - fsel[j]) * fsel2
                        #else:
                        #    fsel_I = fsel2

                        # (pops, pops, scales, waves, zbin, zall, terms)
                        ps_z[i,j,:,k,h,:,:] = pop.get_xs_3d(scales,
                            wave_obs=wave, zg=zbin, 
                            isnum1=1, isnum2=0,
                            #fsel1=fsel_g, fsel2=fsel_I,
                            fsel1=fgal[kc(k)][i], fsel2=fmap_allz[kc(k)][j],
                            fsel12=fjnt[kc(k)][i],
                            pop2=popx, 
                            separate_terms=1,
                            **kwargs)
                        
        ##
        # Final step: integrate along redshift axis.
        # Leave shot term out of this.
        ps, ps_by_pop = self.get_limber_integral(ps_z[:,:,:,:,:,:,0:].sum(axis=-1),
            waves=waves, zbins=zbins, num=num_pz)
        
        # Just cross-shot here
        ps_sh_I, ps_by_pop_sh_I = self.get_limber_integral(ps_z[:,:,:,:,:,:,0],
            waves=waves, zbins=zbins, num=num_pz)

        # Modify units
        ps_z *= to_ps_units
        ps *= to_ps_units
        ps_by_pop *= to_ps_units

        # Need dummy slice for ell axis
        #ps += ps_sh_I * to_ps_units #\
            #* (1.  / num_p[:,:,:,1].sum(axis=0)[None,:,:] / sqdeg_per_std)
        
        self.num_by_pop = num_p
        self.num_by_pop_z = num_pz

        self.xs_by_pop = ps_by_pop
        self.xs_by_z = ps_z
        self.xs_by_term = self.get_ps_by_term(ps_z, waves=waves, zbins=zbins,
                                              num_pz=num_pz)
        
        self.fsel_by_pop = fgal_allz
        self.fmask_by_pop = fmap_allz

        #if pops is None:
        #    hist = self.history # poke
        #    self._history['ps_nirb_x_gal'] = scales, scales_inv, waves, ps

        return ps
    
    def get_ps_by_term(self, ps, waves, zbins=None, num_pz=None, waves2=None,
        by_pop=1):
        assert ps.shape[-1] == 3

        # Keep a version integrated along z but still sorted by population
        ps_by_term = []
        for i in range(3):
            _ps_, _ps_by_pop_ = self.get_limber_integral(ps[...,i],
                waves=waves, waves2=waves2, zbins=zbins, num=num_pz)
            ps_by_term.append(_ps_by_pop_ if by_pop else _ps_)

        return np.array(ps_by_term)
    
    def get_stack(self, channels, pops=None):
        """
        Compute the mean spectrum of galaxies in selection.
        
        :param self: Description
        """
        zarr = self.pops[0].halos.tab_z
        dz = self.pops[0].halos.tab_dz

        num_by_z = np.zeros_like(zarr)
        flux_by_z = np.zeros_like(zarr)

        ##
        # Need a few things
        
        d = np.array([self.cosm.get_dist_los_comoving(0., z) for z in zarr])
        #d = np.array([sim.cosm.get_luminosity_distance(z) for z in zarr])
        nu = c / (channels[0].mean() * 1e-4)
        
        vol = np.zeros_like(zarr)

        for i, z in enumerate(zarr):
        
            # Volume in this shell [cMpc^3 / deg^2]
            vol[i] = self.cosm.ProjectedVolume(z, angle=1., dz=dz[i])
        
            # Rest wavelength 
            lam_rest = channels[0]/(1.+z)
        
            lum = self.pops[0].get_lum(z, band=tuple(lam_rest), units='microns', units_out='erg/s/hz')
            flux = lum / (1 + z) / 4 / np.pi / d[i]**2
        
            ok = lum > 0
        
            if not np.any(ok):
                continue
            
            focc = sim.pops[0].tab_focc[i]
            num_by_z[i] = np.trapezoid(sim.pops[0].halos.tab_dndlnm[i,ok==1] * focc[ok==1] * vol[i] * sqdeg_per_std, 
                x=sim.pops[0].halos.tab_lnM[ok==1])
            
            flux_by_z[i] = np.trapezoid(sim.pops[0].halos.tab_dndlnm[i,ok==1] * focc[ok==1] * vol[i] * sqdeg_per_std * flux[ok==1], 
                x=sim.pops[0].halos.tab_lnM[ok==1])


            # Converting from erg/s/cm^2 to nW / m^2
            flux_norm = nu * 1e4 / erg_per_s_per_nW
            
            numtot = integrate_with_subgrid_interp(zarr, num_by_z / dz, zlim[0], zlim[1]) 
            stack = integrate_with_subgrid_interp(zarr, flux_norm * flux_by_z / dz, zlim[0], zlim[1]) / numtot
            fluxtot = integrate_with_subgrid_interp(zarr, flux_norm * flux_by_z / dz, zlim[0], zlim[1])

            return stack
        
    def get_galaxy_ps(self, scales, zbins, selection_criteria, 
        masking_criteria=None, wave_units='mic', flux_units='SI', pops=None,
        include_inter_pop=True, **kwargs):
        """
        Compute auto spectrum of galaxies.

        Parameters
        ----------
        scales : int, float, np.ndarray
            Ell modes of interest.
        galaxy_prop : dict
            A dictionary defining the magnitude and/or color and/or redshift
            cuts used to select galaxies. At the moment, this is just a
            magnitude cut provided as galaxy_prop={'mag': (cam, filter, cut)}
        pops : list, tuple
            If provided, sets the ID numbers of populations that will be
            included in the model. In other words, any population *not* included
            in this list will be skipped. By default, this is None and all
            source populations defined by the parameters (self.pf) are
            included.
        include_inter_pop : bool
            This flag determines whether "inter-population cross terms" are
            included in the calculation.
        wave_units : str
            Current options: 'eV', 'microns', 'Ang'
        flux_units : str
            Current options: 'cgs', 'SI'

        Returns
        -------
        Tuple containing (scales, 2 pi / scales or l*l(+1),
            waves, power spectra).

        Note that the power spectra are returned as 3-D arrays with shape
        (number of populations, number of ell modes, number of wavelengths).

        """

        # Make sure things are arrays
        if type(scales) != np.ndarray:
            scales = np.array([scales])

        if type(zbins) != np.ndarray:
            zbins = np.array(zbins)
        
        assert zbins.ndim == 2

        zarr = self.pops[0].halos.tab_z
        Hofz = np.array([self.cosm.HubbleParameter(z) for z in zarr])
        ps_z = np.zeros((len(self.pops), len(self.pops), len(scales), len(zbins), len(zarr)))
        ps = np.zeros((len(scales), len(zbins)))
        
        # Save contributing pieces

        # [optonal] Save redshift chunks
        #ps_z = np.zeros((len(self.pops), len(self.pops),
        #    len(scales), len(waves), self.pops[0].halos.tab_z.size))

        # Get full z-dependent number density

        num_pz = np.zeros((len(self.pops), len(zarr), 2))
        fsel_allz = self.get_catalog_window(
            selection_criteria=selection_criteria,
            masking_criteria=masking_criteria, 
            pops=pops)
        
        for i, pop in enumerate(self.pops):
            if pops is not None:
                if i not in pops:
                    continue

            # This is a volume density
            num_pz[i,:,0] = self.pops[i].get_num_from_fsel(fsel_allz[i])

            # This is per deg^2 / dz
            num_pz[i,:,1] = self.pops[i].get_num_from_fsel(fsel_allz[i], volume_density=0)
        
        # Track volume density (first axis) and surface density (second axis)
        num_p = np.zeros((len(self.pops), len(zbins), 2))

        # Loop over source populations and compute auto spectrum.
        for h, zbin in enumerate(zbins):

            zlo, zhi = zbin
            zlo = max(zlo, self.pf['final_redshift'])
            zhi = min(zhi, self.pf['initial_redshift'])

            below = zarr[zarr <= zlo]
            above = zarr[zarr >= zhi]
            zlo_ext = below.max() if below.size else zarr.min()
            zhi_ext = above.min() if above.size else zarr.max()

            #galaxy_prop = {'z': (zlo_ext, np.nextafter(zhi_ext, np.inf))}
            #if selection_criteria is not None:
            #    galaxy_prop.update(selection_criteria)
            #
            ###
            ## Need to determine fraction of halos that are selected 
            #fsel = self.get_galaxy_subsample(selection_criteria=galaxy_prop, pops=pops)

            # Restrict the catalog window to this z bin (plus one grid point
            # of buffer on each side for integrate_with_subgrid_interp).
            zkeep = np.logical_and(zarr >= zlo_ext, zarr <= zhi_ext)
            fsel = fsel_allz * zkeep[None,:,None,None]

            if np.all(fsel == 0):
                print(f"No galaxies found satisfying selection!")
                print(f"z=({zlo:.3f}, {zhi:.3f})", selection_criteria)
                continue

            for i, pop in enumerate(self.pops):

                # Honor user-supplied list of populations to include
                if pops is not None:
                    if i not in pops:
                        continue
                                
                num_p[i,h,0] = self.pops[i].get_num_from_fsel(
                    fsel[i], zbin=(zlo, zhi))
                num_p[i,h,1] = self.pops[i].get_num_from_fsel(
                    fsel[i], zbin=(zlo, zhi),
                    volume_density=0)
                
                for j, popx in enumerate(self.pops):
                    # Avoid double counting.
                    if (j > i):
                        break
                    
                    # Honor user-supplied list of populations to include
                    if pops is not None:
                        if j not in pops:
                            continue
                    
                    ps_z[i,j,:,h,:] = pop.get_xs_3d(scales,
                        wave_obs=None, zg=(zlo, zhi), 
                        isnum1=1, isnum2=1,
                        fsel1=fsel[i,:,:], fsel2=fsel[j,:,:],
                        pop2=popx, **kwargs)
                    
        ##
        # Need to backfill redundant elements
        iu = np.triu_indices(len(self.pops), k=1)
        ps_z[iu] = ps_z[(iu[1], iu[0])]

        ##
        #
        ps, ps_by_pop = self.get_limber_integral(ps_z, zbins=zbins, num=num_pz[:,:,0])
        
        ps += (1.  / num_p[:,:,1].sum(axis=0) / sqdeg_per_std)

        for k in range(len(self.pops)):
            if pops is not None:
                if k not in pops:
                    continue
            if not self.pops[k].is_cataloged:
                    continue

            ps_by_pop[k,k,:,:] += (1. / num_p[k,:,1] / sqdeg_per_std)

        self.gg_by_pop = ps_by_pop

        #if pops is None:
        #    hist = self.history # poke
        #    self._history['ps_nirb_x_gal'] = scales, scales_inv, waves, ps

        self.num_by_pop = num_p
        self.num_by_pop_z = num_pz

        return ps#.sum(axis=0).sum(axis=0)
    
    def get_limber_integral(self, ps3d, waves=None, zbins=None, num=None, 
        waves2=None, zlo=None, zhi=None):
        """
        Take a 3-D power spectrum (along lightcone) and perform integration
        along z axis, i.e., perform the Limber integral.

        .. note :: Used internally in the get_ps_* routines.

        Parameters
        ----------
        ps3d : np.ndarray
            3-D power spectrum
        num : np.ndarray
            Galaxy number densities in cMpc^-3. This has shape (number of pops, 
            number of native redshift bins [like halos.tab_z])
        waves, waves2 : tuple, list, np.ndarray
            Wavelengths in microns.

        """

        zarr = self.halos.tab_z
        dz = self.halos.tab_dz
        dzarr = self.halos.tab_dz
        
        d = np.array([self.cosm.get_dist_los_comoving(0., z) \
            for z in zarr]) / cm_per_mpc
        Hofz = np.array([self.cosm.HubbleParameter(z) \
            for z in zarr])
        
        dchi_dz = (c / cm_per_mpc / Hofz)
        dchi_dz_dsq = dchi_dz / d**2 

        is_galaxy_auto = waves is None
        is_ebl_auto = (waves is not None) and (zbins is None)
        is_galaxy_ebl_cross = (waves is not None) and (zbins is not None)

        if waves is not None:
            freqs_2d = c / (np.array(waves) * 1e-4)
            freqs = np.mean(freqs_2d, axis=1)

            if waves2 is not None:
                freqs_2d2 = c / (np.array(waves2) * 1e-4)
                freqs2 = np.mean(freqs_2d2, axis=1)
            else:
                freqs2 = freqs

        ##
        # Shape of ps3d:
        # EBL autos or internal cross: (pops, pops, scales, waves, zarr)
        # Galaxy/EBL crosses: (pops, pops, scales, waves, zbins, zarr)
        # Galaxy autos: (pops, pops, scales, zbins, zarr)

        #npops, npops, nell, nwaves, nzbins, nz = ps3d.shape
        assert ps3d.shape[-1] == zarr.size

        ps_2d = np.zeros((ps3d.shape[2:-1]))
        ps_2d_by_pop = np.zeros((ps3d.shape[0:-1]))

        ##
        # Dimensions of `ps3d` are different for different cases,
        # handle one by one for now. This could be condensed for
        # sure but probably at the expense of clarity.
        if is_ebl_auto:
            if zlo is None:
                zlo = self.pf['final_redshift']
            if zhi is None:
                zhi = self.pf['initial_redshift']

            # Loop over waves
            for j in range(ps3d.shape[3]):
                W_I_sq = freqs[j] * freqs2[j] \
                     / (4. * np.pi)**2 / (1 + zarr)**4
                
                # The None slicing here is to match the first axis of
                # `ps3d` aftering summing over populations, which is ell.
                limber_integ = dchi_dz_dsq[None,:] * W_I_sq[None,:] \
                    * ps3d.sum(axis=0).sum(axis=0)[:,j,:]
                
                # Loop over modes
                for k in range(ps3d.shape[2]):
                    ps_2d[k,j] = integrate_with_subgrid_interp(zarr, 
                        limber_integ[k,:], zlo, zhi)
                    
                    ##
                    # Store by population as well
                    for p1 in range(len(self.pops)):
                        for p2 in range(len(self.pops)):
                            limber_integ_bypop = dchi_dz_dsq * W_I_sq \
                                * ps3d[p1,p2,k,j,:]
                            
                            ps_2d_by_pop[p1,p2,k,j] = \
                                integrate_with_subgrid_interp(zarr, 
                                    limber_integ_bypop, zlo, zhi)

        elif is_galaxy_auto:
            
            # Loop over redshift bins
            for i in range(ps3d.shape[3]):
                zlo, zhi = zbins[i]
                zlo = max(zlo, self.pf['final_redshift'])
                zhi = min(zhi, self.pf['initial_redshift'])
        
                # N(z), though integral will be truncated to 
                # (zlo, zhi) interval below (don't worry)
                # Note: this is in units of cMpc^-3, 
                # summed over populations but not redshift.
                n_vs_zall = num[:,:].sum(axis=0)

                # Total number of galaxies in this particular redshift bin,
                # summed over source populations.
                n_in_zbin = integrate_with_subgrid_interp(zarr, 
                    n_vs_zall * d**2 * dchi_dz, zlo, zhi)
                        #num[:,:].sum(axis=0), zlo, zhi)
                
                # The n_in_zbin factor here will completely cancel with
                # ps3d (below) in the shot limit.
                # The (c/H) factor will get cancelled by dchi_dz_dsq,
                # which will leave only a factor of d**2.
                #W_g = 1. / n_in_zbin / ((c / cm_per_mpc) / Hofz)
                W_g = d**2 / n_in_zbin

                #print('hi', n_tot, W_g, dchi_dz, zlo, zhi)
                check_Wg = integrate_with_subgrid_interp(zarr, 
                    W_g * dchi_dz * n_vs_zall, zlo, zhi)
                
                # The None slicing here is to match the first axis of
                # `ps3d` which is ell.
                # Note: remaining unsliced dimensions of `ps3d` are
                # (ell modes, num redshifts [like halos.tab_z])
                limber_integ = dchi_dz_dsq[None,:] * W_g[None,:]**2 \
                    * ps3d.sum(axis=0).sum(axis=0)[:,i,:]
            
                for k in range(ps3d.shape[2]):
                    ps_2d[k,i] = integrate_with_subgrid_interp(zarr, 
                        limber_integ[k,:], zlo, zhi)
                    
                    ##
                    # Save by population too
                    #for p1 in range(len(self.pops)):
                    #    for p2 in range(len(self.pops)):
                    #        limber_integ_bypop = dchi_dz_dsq \
                    #                * W_g**2 \
                    #                * ps3d[p1,p2,k,i,:] / dz[None,:]
                    #        
                    #        if np.all(limber_integ_bypop == 0):
                    #            continue

                    #        ps_2d_by_pop[p1,p2,k,i] = \
                    #            integrate_with_subgrid_interp(zarr,
                    #                limber_integ_bypop, zlo, zhi)  

        # Galaxy/EBL cross correlation
        elif is_galaxy_ebl_cross:

            # Loop over redshift bins
            for i in range(ps3d.shape[4]):
                zlo, zhi = zbins[i]
                zlo = max(zlo, self.pf['final_redshift'])
                zhi = min(zhi, self.pf['initial_redshift'])
        
                # Loop over waves
                for j in range(ps3d.shape[3]):
                    # N(z), though integral will be truncated to 
                    # (zlo, zhi) interval below (don't worry)
                    # Note: this is in units of cMpc^-3, 
                    # Recall that this is summing over populations.
                    n_vs_zall = num[:,j,:].sum(axis=0)
                    
                    # Total number of galaxies in this particular redshift bin,
                    # summed over source populations.
                    n_in_zbin = integrate_with_subgrid_interp(zarr, 
                        n_vs_zall * d**2 * dchi_dz, zlo, zhi)
                            #num[:,j,:].sum(axis=0), zlo, zhi)
                    
                    #W_g = 1. / n_in_zbin / ((c / cm_per_mpc) / Hofz)
                    W_g = d**2 / n_in_zbin
                    W_I = freqs[j] / (4. * np.pi) / (1 + zarr)**2

                    # The None slicing here is to match the first axis of
                    # `ps3d` which is ell.
                    limber_integ = dchi_dz_dsq[None,:] * W_g[None,:] * W_I[None,:] \
                        * ps3d.sum(axis=0).sum(axis=0)[:,j,i,:]
                    
                    # This loop is over ell
                    for k in range(ps3d.shape[2]):
                        # The reason we use this integrator is to be 
                        # as accurate as possible when zbin edges 
                        # (provided by user) don't line up exactly 
                        # with the redshift points in our grid, which
                        # is essentially always since the z gridding 
                        # is not even (usually in fixed time or log[1+z])

                        #limb = np.ma.array(limber_integ[k], mask=n_vs_zall==0,
                        #    fill_value=0)
                        # Zero where there are no galaxies (e.g., outside a
                        # population's zdead/zform). Plain array, not masked:
                        # masked elements become NaN in the sub-grid interp.
                        limb = np.where(n_vs_zall > 0, limber_integ[k], 0.)
                        ps_2d[k,j,i] = integrate_with_subgrid_interp(zarr, 
                            limb, zlo, zhi)
                        
                        ##
                        # Save by population too
                        for p1 in range(len(self.pops)):
                            for p2 in range(len(self.pops)):
                                limber_integ_bypop = dchi_dz_dsq \
                                        * W_g * W_I \
                                        * ps3d[p1,p2,k,j,i,:]
                                
                                #limb = np.ma.array(limber_integ_bypop, 
                                #    mask=n_vs_zall==0, fill_value=0)
                                limb = np.where(n_vs_zall > 0,
                                    limber_integ_bypop, 0.)
                                ps_2d_by_pop[p1,p2,k,j,i] = \
                                    integrate_with_subgrid_interp(zarr,
                                        limb, zlo, zhi)                        
                                    
        ##
        # Done
        return ps_2d, ps_2d_by_pop
    
    def get_galaxy_number_counts(self, band, magbins, pops=None,
        units='Angstroms', dlam=10, 
        zmin=None, zmax=None, zbin=0.1, 
        selection_criteria=None, masking_criteria=None,
        volume_density=False, method='window'):
        """
        Compute the number of galaxies per square degree for each 
        source populations.

        Parameters
        ----------
        band : tuple
            Band edges in microns.
        magbins : np.ndarray
            Array of magnitude bin *centers*.
        """

        # Put band in terms that internal routines understand
        #x = np.mean(band) * 1e4
        #dx = (band[1] - band[0]) * 1e4
        #assert dx > 3 * dlam

        if pops is not None:
            if type(pops) not in [list, tuple]:
                pops = [pops]
        
        ##
        # Front-load selection function calculation
        #fsel = self.get_galaxy_subsample(selection_criteria, pops=pops)

        # Loop over populations and save results for each one separately
        num_by_pop = {}
        for i, pop in enumerate(self.pops):

            if pops is not None:
                if i not in pops:
                    num_by_pop[i] = 0
                    continue

            if not pop.is_cataloged:
                num_by_pop[i] = 0
                continue

            # Check zmin, zmax values 
            if zmin is None:
                _zmin = max(pop.zdead, pop.halos.tab_z.min())
            else:
                _zmin = zmin
            
            # Check zmin, zmax values 
            if zmax is None:
                _zmax = min(pop.zform, pop.halos.tab_z.max())
            else:
                _zmax = zmax

            # Farm out the real work to the `pop` object.
            if method == 'window':
                cam_filt = band if isinstance(band, str) \
                    else (tuple(band), units)
                num_pop = pop.get_number_counts_from_window(magbins,
                    cam_filt, zmin=_zmin, zmax=_zmax,
                    selection_criteria=selection_criteria,
                    masking_criteria=masking_criteria,
                    volume_density=volume_density)
            else:
                num_pop = pop.get_number_counts(magbins, 
                    x=None, band=band, units=units, window=None, dlam=dlam, 
                    zmin=_zmin, zmax=_zmax, zbin=zbin,
                    selection_criteria=selection_criteria,
                    #masking_criteria=masking_criteria,
                    volume_density=volume_density)
            
            num_by_pop[i] = num_pop.copy()
        
        return num_by_pop

    def _get_pop_windows(self, selection_criteria, masking_criteria, pops):
        """(npops, nz, nM, 4); all-ones for skipped / non-cataloged pops."""
        win = np.ones((len(self.pops), self.halos.tab_z.size,
            self.halos.tab_M.size, 4))
        
        # Hosts we need, even if only their linked pops were requested.
        need = set(range(len(self.pops))) if pops is None else set(pops)
        need |= {self.pops[i].id_num_actual for i in need}

        for i, pop in enumerate(self.pops):
            if (i not in need) or (not pop.is_cataloged):
                continue
            if pop.id_num_actual != i:
                continue # filled below
            win[i] = pop.get_window(selection_criteria, masking_criteria)

        #for i, pop in enumerate(self.pops):
        #    if i not in need:
        #        continue
        #    if not pop.is_cataloged:
        #        continue
        #    if pop.id_num_actual != i:
        #        continue # filled below
        #    try:
        #        win[i] = pop.get_window(selection_criteria, masking_criteria)
        #    except NotImplementedError:
        #        # named/color/Ms cuts: legacy min/max; layers 2,3 copied from
        #        # layer 0 (exact for delta-independent cuts, e.g. colours).
        #        f = pop.get_galaxy_subsample(selection_criteria=selection_criteria)
        #        if masking_criteria is not None:
        #            f = f * (1 - pop.get_galaxy_subsample(
        #                selection_criteria=masking_criteria, logic='or'))
        #        win[i] = np.concatenate([f, f[..., :1], f[..., :1]], axis=-1)
       
        for i, pop in enumerate(self.pops):
            if (i not in need) or (not pop.is_cataloged):
                continue
            if pop.id_num_actual != i:
                win[i] = win[pop.id_num_actual]
            for j, z in enumerate(self.halos.tab_z):
                bad = np.logical_or(self.halos.tab_M > pop.get_Mmax(z),
                                    self.halos.tab_M < pop.get_Mmin(z))
                win[i,j,bad,:] = 0

        return win

    @staticmethod
    def _merge_masks(*masks):
        cuts = []
        for m in masks:
            for c in ([] if m is None else m.get('mag', [])):
                if c not in cuts:
                    cuts.append(c)
        return {'mag': cuts} if cuts else None

    def get_catalog_window(self, selection_criteria=None, masking_criteria=None,
        pops=None, masking_symmetric=True):
        """Galaxies in the catalog: S AND NOT K (K only if masking_symmetric)."""
        return self._get_pop_windows(selection_criteria,
            masking_criteria if masking_symmetric else None, pops)

    def get_map_window(self, selection_criteria=None, masking_criteria=None,
        pops=None, selection_symmetric=0):
        """
        Sources left in the intensity map:
          0 -> NOT K;  +1 -> S AND NOT K;  -1 -> (NOT S) AND NOT K.
        The -1 case is exact by subtraction (every layer is linear in 1_W).
        """
        notK = self._get_pop_windows(None, masking_criteria, pops)
        if selection_symmetric == 0:
            return notK
        SnotK = self._get_pop_windows(selection_criteria, masking_criteria, pops)
        if selection_symmetric == 1:
            return SnotK
        if selection_symmetric == -1:
            return notK - SnotK
        raise ValueError("selection_symmetric must be 0, 1 or -1")

    def get_joint_window(self, selection_criteria=None, masking_criteria=None,
        pops=None, selection_symmetric=0, masking_symmetric=True,
        map_masking_criteria=None):
        """
        Same galaxy in the catalog AND in the map (cross-shot, same-object
        1-h): S AND NOT (K_cat OR K_map); empty if selection_symmetric == -1.
        `map_masking_criteria` defaults to `masking_criteria` (per-channel
        masks pass their own).
        """
        if selection_symmetric == -1:
            return np.zeros((len(self.pops), self.halos.tab_z.size,
                self.halos.tab_M.size, 4))
        K_map = masking_criteria if map_masking_criteria is None \
            else map_masking_criteria
        K = self._merge_masks(masking_criteria if masking_symmetric else None,
            K_map)
        return self.get_catalog_window(selection_criteria, K, pops=pops,
            masking_symmetric=True)

    @property
    def pops(self):
        return self.sim_gs.medium.field.pops

    #@property
    #def pops(self):
    #    if not hasattr(self, '_pops'):
    #        self._pops = CompositePopulation(pf=self.pf, cosm=self.cosm,
    #            **self._kwargs).pops

    #    return self._pops

    @property
    def grid(self):
        return self.sim_gs.medium.field.grid

    @property
    def hydr(self):
        if not hasattr(self, '_hydr'):
            if hasattr(self.grid, 'hydr'):
                self._hydr = self.grid.hydr
            else:
                self._hydr = Hydrogen(pf=self.pf, cosm=self.cosm, **self.pf)
        return self._hydr

    @property
    def cosm(self):
        if not hasattr(self, '_cosm'):
            if hasattr(self.grid, 'cosm'):
                self._cosm = self.grid.cosm
            else:
                self._cosm = Cosmology(pf=self.pf, **self.pf)

        return self._cosm

    @property
    def halos(self):
        if not hasattr(self, '_halos'):
            self._halos = self.pops[0].halos
        return self._halos

    def run(self):
        """
        Run everything we can.
        """
        pass

    def run_ebl(self):
        hist = self.mean_intensity.run()
        if not self.mean_intensity._run_complete:
            self.mean_intensity.run()

    def get_21cm_gs(self):
        if '21cm_gs' not in self.history:
            self.sim_gs.run()
            self.history['21cm_gs'] = self.sim_gs.history

        return self.sim_gs

    def get_21cm_ps(self, z=None, k=None):
        if '21cm_ps' not in self.history:
            # Allow user to specify (z, k) if they want
            self.sim_ps.run(z=z, k=k)#(z, k)
            self.history['21cm_ps'] = self.sim_ps.history

        return self.sim_ps
    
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
        
        top = np.zeros_like(self.halos.tab_M)
        bot = np.zeros_like(self.halos.tab_M)
        for i, pop in enumerate(self.pops):

            
            tab_f = pop.tab_focc[iz,:]

            if cut_in_flux:
                raise NotImplemented('help')
            elif cut_in_mass:
                if type(limit) in [list, tuple, np.ndarray]:
                    lo, hi = limit
                    ok = np.logical_and(tab_M >= lo, tab_M < hi)
                else:
                    ok = tab_M >= limit
            else:
                _filt, mags = pop.get_mags(z, x=wave, absolute=absolute)
                ok = np.logical_and(mags <= limit, np.isfinite(mags))
    
            # Can add weighting by luminosity
            if intensity_weight:
                L = pop.get_lum(z, x=wave, units_out='erg/s/Hz', total_sat=1)
            else:
                L = np.ones_like(tab_M)

            focc = tab_f if pop.is_central_pop else np.ones_like(tab_M)
    
            integ_top = tab_b[ok==1] * tab_n[ok==1] * focc[ok==1] * L[ok==1]
            integ_bot = tab_n[ok==1] * focc[ok==1] * L[ok==1]
    
            top[ok==1] += integ_top
            bot[ok==1] += integ_bot

        b = np.trapezoid(top[ok==1] * tab_M[ok==1], x=np.log(tab_M[ok==1])) \
          / np.trapezoid(bot[ok==1] * tab_M[ok==1], x=np.log(tab_M[ok==1]))

        return b        

    def save(self, prefix, suffix='pkl', clobber=False, fields=None):
        """
        Save results of calculation. Pickle parameter file dict.

        Notes
        -----
        1) will save files as prefix.history.suffix and prefix.parameters.pkl.
        2) ASCII files will fail if simulation had multiple populations.

        Parameters
        ----------
        prefix : str
            Prefix of save filename
        suffix : str
            Suffix of save filename. Can be hdf5 (or h5) or pkl.
            Anything else will be assumed to be ASCII format (e.g., .txt).
        clobber : bool
            Overwrite pre-existing files of same name?

        """

        self.sim_gs.save(prefix, clobber=clobber, fields=fields)

        fn = '%s.fluctuations.%s' % (prefix, suffix)

        if os.path.exists(fn):
            if clobber:
                os.remove(fn)
            else:
                raise IOError('%s exists! Set clobber=True to overwrite.' % fn)

        if suffix == 'pkl':
            f = open(fn, 'wb')
            pickle.dump(self.history._data, f)
            f.close()

            try:
                f = open('%s.blobs.%s' % (prefix, suffix), 'wb')
                pickle.dump(self.blobs, f)
                f.close()

                if self.pf['verbose']:
                    print('Wrote {}.blobs.{}'.format(prefix, suffix))
            except AttributeError:
                print('Error writing {}.blobs.{}'.format(prefix, suffix))

        elif suffix in ['hdf5', 'h5']:
            import h5py

            f = h5py.File(fn, 'w')
            for key in self.history:
                if fields is not None:
                    if key not in fields:
                        continue
                f.create_dataset(key, data=np.array(self.history[key]))
            f.close()

        # ASCII format
        else:
            f = open(fn, 'w')
            print >> f, "#",

            for key in self.history:
                if fields is not None:
                    if key not in fields:
                        continue
                print >> f, '%-18s' % key,

            print >> f, ''

            # Now, the data
            for i in range(len(self.history[key])):
                s = ''

                for key in self.history:
                    if fields is not None:
                        if key not in fields:
                            continue

                    s += '%-20.8e' % (self.history[key][i])

                if not s.strip():
                    continue

                print >> f, s

            f.close()

        if self.pf['verbose']:
            print('Wrote {}.fluctuations.{}'.format(prefix, suffix))

        #write_pf = True
        #if os.path.exists('%s.parameters.pkl' % prefix):
        #    if clobber:
        #        os.remove('%s.parameters.pkl' % prefix)
        #    else:
        #        write_pf = False
        #        print 'WARNING: %s.parameters.pkl exists! Set clobber=True to overwrite.' % prefix

        #if write_pf:
        #
        #    #pf = {}
        #    #for key in self.pf:
        #    #    if key in self.carryover_kwargs():
        #    #        continue
        #    #    pf[key] = self.pf[key]
        #
        #    if 'revision' not in self.pf:
        #        self.pf['revision'] = get_hg_rev()
        #
        #    # Save parameter file
        #    f = open('%s.parameters.pkl' % prefix, 'wb')
        #    pickle.dump(self.pf, f, -1)
        #    f.close()
        #
        #    if self.pf['verbose']:
        #        print 'Wrote %s.parameters.pkl' % prefix
        #
