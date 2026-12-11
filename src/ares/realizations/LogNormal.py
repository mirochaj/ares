"""

LogNormal.py

Author: Jordan Mirocha
Affiliation: Jet Propulsion Laboratory
Created on: Sat Dec  3 14:28:42 PST 2022

Description:

"""

import gc
import numpy as np
from ..util import ProgressBar
from .LightCone import LightCone
from collections import OrderedDict
from ..util.Misc import get_pop_info
from functools import cached_property
from scipy.interpolate import interp1d
from ..util.Stats import bin_c2e, bin_e2c
from ..physics.Constants import cm_per_mpc
from scipy.integrate import cumulative_trapezoid
from ..util.Math import integrate_with_subgrid_interp

try:
    import powerbox as pbox
except ImportError:
    pass

#try:
#    from numba import njit, prange
#
#    @njit
#    def _interp_linear(xx, x, y):
#        return np.interp(xx, x, y)
#
#    @njit
#    def _trapz(x, y):
#        return np.trapezoid(y, x=x)
#except ImportError:
#    pass


class LogNormal(LightCone): # pragma: no cover
    def __init__(self, model_name, Lbox=256, dims=128, zmin=0.05, zmax=2, verbose=True,
        seed_rho=None, seed_halo_mass=None, seed_halo_pos=None, seed_halo_occ=None,
        seed_rot=None, seed_trans=None, seed_profile=None, seed_sats=None,
        seed_lum=None,
        apply_rotations=False, apply_translations=False,
        bias_model=0, bias_params=None, bias_replacement=1, bias_within_bin=False,
        randomise_in_cell=True, base_dir='ares_mock', mem_concious=0,
        distribute_sats_spatially=True, profile_info=None,
        dz_max=0.01, lightcone_max_evol=np.inf, lightcone_corr=True, 
        logmmin_sats=10, cache_max_gb=2., **kwargs):
        """
        Initialize a galaxy population from log-normal density fields generated
        from the matter power spectrum.

        Parameters
        ----------
        Lbox : int, float
            Linear dimension of volume in Mpc/h.
        dims : int
            Number of grid points in each dimension, so total number of
            grid elements per co-eval cube is dims**3.
        zmin, zmax : int, float
            Defines domain size along line of sight, zmin <= z < zmax.
        dz_max : float
            Will sub-sample along the line of sight direction in `dz_max` sized
            redshift increments, e.g., when computing fluxes from sources.
        cache_max_gb : float
            Memory budget [GB] for in-memory caches of density fields, halo
            draws, and halo catalogs, which are re-used across populations,
            channels, and calls to generate_cats / generate_maps. Least
            recently used entries are evicted first. Set to 0 to disable.
            Forced to 0 if `mem_concious` is True.
        kwargs : dictionary
            Set of parameters that defines an ares.simulations.Simulation.

        """
        self.Lbox = Lbox
        self.dims = dims
        self.zmin = zmin # Remember: just used for file-naming! More precision in zlim
        self.zmax = zmax # Remember: just used for file-naming! More precision in zlim
        self.zlim = (zmin, zmax)
        self.dz_max = dz_max
        self.lightcone_max_evol = lightcone_max_evol
        self.lightcone_corr = lightcone_corr
        self.seed_rho = seed_rho
        self.seed_halo_mass = seed_halo_mass
        self.seed_halo_pos = seed_halo_pos
        self.seed_halo_occ = seed_halo_occ
        self.seed_rot = seed_rot
        self.seed_tra = seed_trans
        self.seed_profile = seed_profile
        self.profile_info = profile_info
        self.seed_sats = seed_sats
        self.seed_lum = seed_lum
        self.apply_rotations = apply_rotations
        self.apply_translations = apply_translations
        self.distribute_sats_spatially = distribute_sats_spatially

        # Only used for NbodySimLC models
        self.zlayers = None

        self.fxy = (0., 0.)
        self.bias_model = bias_model
        self.bias_params = bias_params
        self.bias_replacement = bias_replacement
        self.bias_within_bin = bias_within_bin
        self.randomise_in_cell = randomise_in_cell
        self.verbose = verbose
        self.kwargs = kwargs
        self.base_dir = base_dir
        self.model_name = model_name

        self.mem_concious = mem_concious
        self.cache_max_gb = 0. if mem_concious else cache_max_gb
        self._cache_lru = OrderedDict()
        self._cache_nbytes = 0

        if self.bias_model > 0:
            assert self.bias_params is not None, \
                "Must provide `bias_params=[a,b]` for `bias_model>0`!"

        ##
        # Adjust upper bound in zlim based on box size?
        # No, but do store separately the z limits that correspond
        # to edges of co-eval cubes.
        ze, zmid, Re = self.get_domain_info(zlim=(zmin, zmax), Lbox=self.Lbox)

        self.zlim_ex = np.min(ze), np.max(ze)
        #if verbose:
        #    print(f"# Overriding user-supplied zlim slightly to accommodate box size.")
        #    print(f"# Old zlim=({zmin:.3f},{zmax:.3f})")
        #    print(f"# New zlim=({self.zlim[0]:.3f},{self.zlim[1]:.3f})")
        #    print(f"# Number of co-eval layers: {zmid.size}")

        ##
        # Initialize caches here to avoid repeated hasattr calls
        self._cache_subhalo_cdf_ = {}
        self._cache_mgtm_ = {}

    ##
    # Simple LRU cache with a memory budget, shared by the density field,
    # halo draw, and halo catalog caches below. Cached arrays are made
    # read-only so that accidental in-place edits downstream raise errors
    # rather than silently corrupting the cache.
    @staticmethod
    def _nbytes(val):
        if isinstance(val, np.ndarray):
            return val.nbytes
        if isinstance(val, (tuple, list)):
            return sum(LogNormal._nbytes(v) for v in val)
        return 0

    @staticmethod
    def _freeze(val):
        if isinstance(val, np.ndarray):
            val.setflags(write=False)
        elif isinstance(val, (tuple, list)):
            for v in val:
                LogNormal._freeze(v)
        return val

    @property
    def _master_seeds(self):
        return (self.seed_rho, self.seed_halo_pos, self.seed_halo_occ,
            self.seed_halo_mass, self.seed_sats)

    def _can_cache_halos(self, occ=False, sats=False):
        # Unseeded runs draw new per-layer seeds on every call, so
        # nothing would be re-used (and re-use would change behavior).
        # Only check the seeds the cached quantity depends on.
        seeds = [self.seed_rho, self.seed_halo_pos, self.seed_halo_mass]
        if occ:
            seeds.append(self.seed_halo_occ)
        if sats:
            seeds.append(self.seed_sats)
        return all(s is not None for s in seeds)
    def _cache_get(self, key):
        if key not in self._cache_lru:
            return None
        self._cache_lru.move_to_end(key)
        return self._cache_lru[key]

    def _cache_put(self, key, val):
        nb = self._nbytes(val)
        limit = self.cache_max_gb * 1e9
        if (limit <= 0) or (nb > limit):
            return val
        self._cache_lru[key] = self._freeze(val)
        self._cache_nbytes += nb
        while self._cache_nbytes > limit:
            _, old = self._cache_lru.popitem(last=False)
            self._cache_nbytes -= self._nbytes(old)
        return val

    def clear_cache(self):
        """Drop all cached density fields, halo draws, and catalogs."""
        self._cache_lru = OrderedDict()
        self._cache_nbytes = 0
        gc.collect()

    def get_fov_from_L(self, z, Lbox):
        """
        Return FOV in degrees (single dimension) given redshift and Lbox in
        cMpc / h.
        """
        return (self.sim.cosm.get_angle_from_length_comoving(z, 1) / 60.) \
            * (Lbox / self.sim.cosm.h70)

    def get_L_from_fov(self, z, fov):
        """
        Get length scale corresponding to given field of view.

        .. note :: This is in co-moving Mpc, NOT cMpc / h!

        """
        ang_per_L = self.sim.cosm.get_angle_from_length_comoving(z, 1) / 60.

        return fov / ang_per_L

    def get_memory_estimate(self, zlim=None, logmlim=None, Lbox=None, dims=None):
        """
        Return rough estimate of memory needed vs. redshift in GB.

        .. note :: Assumes you need (x, y, z, mass) for each halo. Also, this
            is an estimate for the entire halo population -- the memory needed
            for a single population will be less if (for example) f_occ < 1.

        Returns
        -------
        Tuple containing (redshift bin centers, memory consumption at each z,
            cumulative memory consumption at z'<= z).

        """

        if Lbox is None:
            Lbox = self.Lbox

        if dims is None:
            dims = self.dims

        ze, zmid, Re = self.get_domain_info(zlim=zlim, Lbox=Lbox)
        mmin, mmax = 10**np.array(logmlim)

        #theta = [self.get_fov_from_L(_z_, Lbox=Lbox) for _z_ in zmid]

        mc = 0
        mem_z = [] # Memory for each redshift separately
        mem_c = [] # Cumulative
        for i, z in enumerate(zmid):
            iz = np.argmin(np.abs(self.halos.tab_z - z))
            ok = np.logical_and(self.halos.tab_M >= mmin,
                                self.halos.tab_M < mmax)

            m = self.halos.tab_M[ok==1]
            dndm = self.halos.tab_dndm[iz,ok==1]

            nall = cumulative_trapezoid(dndm * m, x=np.log(m), initial=0.0)
            nbar = np.trapezoid(dndm * m, x=np.log(m)) \
                 - np.exp(np.interp(np.log(mmin), np.log(m), np.log(nall)))

            # Memory to hold (x, y, z, m) for N halos
            N = nbar * (Lbox / self.sim.cosm.h70)**3
            mz = N * 8 * 4 # 4 is for (x, y, z, m)
            # Memory to hold density for dims**3 voxels
            mz += dims**3 * 8

            # Running tally over redshift
            mc += mz

            mem_z.append(mz)
            mem_c.append(mc)

        return zmid, np.array(mem_z) / 1e9, np.array(mem_c) / 1e9

    def get_nbar(self, z, ze, mmin, mmax=np.inf, fov=None, dz=None):
        """
        Return expected number density of halos at given z for given minimum
        mass.

        .. note :: This is the actual number density in cMpc^-3, not
            (cMpc / h)^-3!

        Parameters
        ----------
        z : int, float
            Redshift of interest.
        mmin : int, float
            Minimum mass threshold in solar masses.
        fov : int, float
            If not None, defines the field of view (single dimension) in deg.

        Returns
        -------
        If fov is None, returns the space density of objects in cMpc^-3. If
        fov is supplied, the returned value is the total number of objects
        in the volume defined by the field of view and dz interval.

        """

        #iz = np.argmin(np.abs(self.halos.tab_z - z))
        #ok = np.logical_and(self.halos.tab_M >= mmin,
        #                    self.halos.tab_M < mmax)
#
        #m = self.halos.tab_M
        #dndlnm = self.halos.tab_dndlnm[iz,:]
        #nbar = np.trapezoid(dndlnm[ok==1], x=np.log(m[ok==1]))

        nbar, mbar = self.get_mean_halo_density(z, ze, mmin, mmax)

        # Correct for FOV
        if (fov is not None) and (dz is not None):
            vol = self.get_survey_vol(z, fov, dz)
            nbar *= vol
        elif (fov is not None) or (dz is not None):
            raise ValueError("Must provide `fov` AND `dz` or neither!")

        return nbar
    
    def get_mean_halo_density(self, z, ze, mmin, mmax):
        """
        Generates two numbers (or fields): the expected halo number density and
        mass density.

        Parameters
        ----------
        z : int, float
            Central redshift in co-eval cube of interest.
        ze : tuple, list, np.ndarray
            Edges of a given co-eval cube along the redshift axis.
        mmin, mmax : float
            Bounds in halo mass to assume when generating halo population (Msun).

        Returns
        -------    
        Expected number density and mass density of halos in this co-eval cube.
    
        """

        ##
        # In this case, we need to iterate through redshifts and re-compute HMF in
        # each slice.
        if self.lightcone_corr:
            #zlayers = self.get_redshift_layers(zlim=self.zlim)
            #zmids = zlayers.mean(axis=1)
            #iz = np.argmin(np.abs(zmid - zmids))

            Lpix = self.Lbox / float(self.dims)
            zpix_e, zpix_c, zpix_Re = \
                self.sim.cosm.get_lightcone_boundaries(ze, Lpix)
             
            # Each co-eval chunk is just self.dims long
            # Need corresponding redshift in each 
            m = self.halos.tab_M
            ok = np.logical_and(self.halos.tab_M >= mmin,
                                self.halos.tab_M < mmax)
            
            nb1d = np.zeros(self.dims)
            mb1d = np.zeros(self.dims)
            for i, _z_ in enumerate(zpix_c):
                iz = np.argmin(np.abs(self.halos.tab_z - _z_))
                
                dndlnm = self.halos.tab_dndlnm[iz,:]
                #nb1d[i] = np.trapezoid(dndlnm[ok==1], x=np.log(m[ok==1]))
                #mb1d[i] = np.trapezoid(dndlnm[ok==1] * m[ok==1], x=np.log(m[ok==1]))
                nb1d[i] = integrate_with_subgrid_interp(np.log(m), dndlnm,
                    np.log(mmin), np.log(mmax))
                mb1d[i] = integrate_with_subgrid_interp(np.log(m), dndlnm * m,
                    np.log(mmin), np.log(mmax))                


            ##
            # Make nbar and mbar 3-D just because they are likely to be multiplied
            # by a 3-D array (like density field) outside this routine.
            gridlike = np.ones([self.dims]*3)
            nbar = nb1d[None,None,:] * gridlike
            mbar = mb1d[None,None,:] * gridlike

        # Otherwise, just use midpoint of co-eval cube
        else:
            iz = np.argmin(np.abs(self.halos.tab_z - z))
            #ok = np.logical_and(self.halos.tab_M >= mmin,
            #                    self.halos.tab_M < mmax)
    
            m = self.halos.tab_M
            dndlnm = self.halos.tab_dndlnm[iz,:]
            #nbar = np.trapezoid(dndlnm[ok==1], x=np.log(m[ok==1]))
            #mbar = np.trapezoid(dndlnm[ok==1] * m[ok==1], x=np.log(m[ok==1]))
            nbar = integrate_with_subgrid_interp(np.log(m), dndlnm,
                    np.log(mmin), np.log(mmax))
            mbar = integrate_with_subgrid_interp(np.log(m), dndlnm * m,
                np.log(mmin), np.log(mmax))

        # Done
        return nbar, mbar

    def get_survey_vol(self, z, fov, dz):
        print("This could be more precise")
        Lperp = self.get_L_from_fov(z, fov)
        Lpara = self._mf.cosmo.comoving_distance(z+0.5*dz).to_value() \
              - self._mf.cosmo.comoving_distance(z-0.5*dz).to_value()
        return Lperp**2 * Lpara

    def get_ps_mm(self, z, k):
        """
        Compute the matter power spectrum. Just read from HMF.
        """

        if not hasattr(self, '_cache_ps'):
            self._cache_ps = {}

        if z in self._cache_ps:
            return self._cache_ps[z](k)

        iz = np.argmin(np.abs(self.halos.tab_z - z))

        power = interp1d(self.halos.tab_k_lin,
            self.halos.tab_ps_lin[iz,:], kind='cubic')

        self._cache_ps[z] = power

        return power(k)

    def get_density_field(self, z, seed=None, ssrng=None):
        """
        This is a wrapper around `get_box` that will optionally perform a
        lightcone correction, i.e., account for the fact that for sufficiently
        large boxes there will be evolution in P(k) along the line of sight.
        """

        if (seed is None) and (ssrng is not None):
            ss, rng = ssrng
            seed = int(ss.generate_state(1)[0])

        # Only deterministic (seeded) fields can be re-used.
        if seed is None:
            return self._make_density_field(z, seed)

        key = ('delta_x', float(z), seed)
        rho = self._cache_get(key)
        if rho is None:
            rho = self._cache_put(key, self._make_density_field(z, seed))
        return rho

    def _make_density_field(self, z, seed):
        """
        Generate the density field for `get_density_field` (no caching).
        """
        if not self.lightcone_corr:
            return self.get_box(z=z, seed=seed).delta_x()

        ##
        # If operating within a larger calculation (probably the case),
        # we need to be more careful. First, check how much P(k) evolves
        # over a single co-eval cube, and then generate two realizations if
        # necessary to form an interpolant along the line of sight.
        # First, get full domain info
        ze, zmid, Re = self.get_domain_info(zlim=self.zlim, Lbox=self.Lbox)
        zlayers = self.get_redshift_layers(zlim=self.zlim)

        iz = np.argmin(np.abs(z - zmid))
        if z < zlayers[iz,0]:
            iz -= 1

        zlo, zhi = zlayers[iz,:]

        # Just use a large-scale mode
        kbig = 1e-3

        Plo = self.get_ps_mm(zlo, kbig)
        Phi = self.get_ps_mm(zhi, kbig)

        if np.abs(Plo - Phi) / Plo < self.lightcone_max_evol:
            return self.get_box(z=z, seed=seed).delta_x()

        ##
        box_lo = self.get_box(z=zlo, seed=seed).delta_x()
        box_hi = self.get_box(z=zhi, seed=seed).delta_x()

        # Need redshifts of each voxel along LoS.
        Lpix = self.Lbox / float(self.dims)
        zpix_e, zpix_c, zpix_Re = \
            self.sim.cosm.get_lightcone_boundaries((zlo, zhi), Lpix)

        # Need to replace z-axis: linear interpolation in redshift between
        # the two boxes, done for all LoS slices at once. Same operation
        # order as scipy's interp1d (slope * (x - x_lo) + y_lo) so results
        # are unchanged.
        zpix_c = np.asarray(zpix_c, dtype=float)
        if np.any(zpix_c < zlo) or np.any(zpix_c > zhi):
            raise ValueError(f"LoS pixel redshifts outside ({zlo}, {zhi})!")
        
        n = zpix_c.size
        new_box = np.zeros_like(box_lo)
        # Vectorized interpolation -- previous just had slow loop :(
        slope = (box_hi[:,:,:n] - box_lo[:,:,:n]) / (zhi - zlo)
        new_box[:,:,:n] = slope * (zpix_c - zlo)[None,None,:] \
            + box_lo[:,:,:n]

        return new_box
    
    def _get_voxel_positions(self, ivox, vshape):
        """
        Positions of voxel centers given flat (C-order) voxel indices.

        Equivalent to indexing the (dims**3, 3) array built from
        np.meshgrid(tab_xc, tab_xc, tab_xc, indexing='ij'), but only
        computes positions for the requested voxels.

        Parameters
        ----------
        ivox : int, np.ndarray
            Flat voxel indices.
        vshape : tuple
            Shape of the voxel grid.

        Returns
        -------
        Array of shape (3,) if `ivox` is a scalar, otherwise (len(ivox), 3),
        in Lbox / h [cMpc] units.
        """
        xc = self.tab_xc
        ijk = np.unravel_index(ivox, vshape)
        return np.stack([xc[ii] for ii in ijk], axis=-1)

    def get_box(self, z, seed=None):
        """
        Get a 3-D realization of a log-normal field at input redshift.

        Returns
        -------
        powerbox.powerbox.LogNormalPowerBox object, attribute `delta_x()` can
        be used to retrieve the box itself (in little delta).
        """

        if not hasattr(self, '_cache_box'):
            self._cache_box = {}

        if (z, seed) in self._cache_box:
            return self._cache_box[(z, seed)]

        power = lambda k: self.get_ps_mm(z, k)

        pb = pbox.LogNormalPowerBox(N=self.dims, dim=3, pk=power,
            boxlength=self.Lbox / self.sim.cosm.h70, seed=seed)

        # Only keep one box in memory at a time.
        if (len(self._cache_box.keys()) > 0) and (self.mem_concious):
            del self._cache_box
            gc.collect()

            self._cache_box = {}

        self._cache_box[(z, seed)] = pb
        #print('NOT CACHING BOX')

        return pb

    def get_halo_positions(self, z, N, delta_x, m=None, seed=None,
        bias_model=None):
        """
        Generate a set of halo positions.

        Parameters
        ----------
        z : int, float
            Redshift -- only used for bias_model > 0.
        N : int, float
            If bias_model == 0, this is the expected number of halos in the
            volume.
            If bias_model == 1, this is the actual number, i.e., assumes we
            have already done a Poisson draw given <N>.

            If we've using lightcone corrections, this will be a 3-D array 
            containing the expected number of halos in each voxel.
        delta_x : np.ndarray
            Halo (over-)density on a 3-D grid.
        m : np.ndarray
            Array of halo masses [Msun]

        Returns
        -------
        Array containing 3-D positions of halos, shape (number of halos, 3).
        In Lbox / h [cMpc] units.
        """

        # Voxel grid shape and total number of voxels. Positions of voxels
        # are computed only for those that host halos (see
        # `_get_voxel_positions`), rather than building a (dims**3, 3)
        # array of all voxel positions.
        vshape = (self.tab_xc.size, ) * 3
        nvox = int(np.prod(vshape))

        # This is sneaky don't worry about it
        if bias_model is not None:
            _bias_model_ = bias_model
        else:
            _bias_model_ = self.bias_model

        # This is the same thing that powerbox is doing in
        # `create_discrete_sample`, just trying to have a unified call
        # sequence for other options here.
        if _bias_model_ == 0:

            # Expected number of halos converted to expected number per cMpc^3
            n = N / (self.Lbox / self.sim.cosm.h70)**3

            # Expected number of halos in each cell, just scaling mean number
            # (over whole box) by 1+delta and voxel volume
            n_exp = n * (1. + delta_x) * (self.dx / self.sim.cosm.h70)**3

            # Actual number after Poisson draw
            n_act = np.random.default_rng(seed).poisson(n_exp)
            del n_exp

            # Repeat position of each occupied voxel N times, one for each
            # halo that lives there. Only occupied voxels are indexed, so
            # we avoid allocating a (dims**3,) index array.
            n_flat = n_act.ravel()
            iocc = np.flatnonzero(n_flat)
            ivox = np.repeat(iocc, n_flat[iocc])
            pos = self._get_voxel_positions(ivox, vshape)

        # In this case, we're increasing the probability that halos are drawn
        # from overdensities in a potentially halo mass dependent way.
        elif _bias_model_ >= 1:

            if len(m) == 0:
                return None

            n_act = m.size

            # np.random.choice(nvox, ...) draws the same flat voxel indices
            # as np.random.choice(np.arange(nvox), ...), without allocating
            # the index array.
            ivox = nvox
            delta_flat = delta_x.ravel()

            # Right now, alpha(m) = p0 * (m / 1e12)**p1
            if _bias_model_ == 1:
                p0, p1 = self.bias_params
            elif _bias_model_ == 2:
                # In this case, assume that the bias_params contains a grid 
                # of parameters that depend on redshift and mass.
                zgrid, mgrid, agrid = self.bias_params

                logmlim = np.log10([min(m), max(m)])

                # Interpolate or just NN? Just NN for now
                p1 = 0.0
                
                iz = np.argmin(np.abs(z - zgrid))
                iM = np.argmin(np.abs(logmlim[0] - mgrid))

                p0 = agrid[iz,iM]

                # Handle infs
                if not np.isfinite(p0):
                    print(f'Dealing with inf at iz={iz}, iM={iM}')
                    go_back_by = 1
                    while not np.isfinite(p0):
                        if (iM > go_back_by - 1) and np.isfinite(agrid[iz,iM-go_back_by]):
                            p0 = agrid[iz,iM-go_back_by]
                        elif (iz > go_back_by - 1) and np.isfinite(agrid[iz-go_back_by,iM]):
                            p0 = agrid[iz-go_back_by,iM]
                        elif (iM > go_back_by - 1) and (iz > go_back_by - 1):
                            p0 = agrid[iz-go_back_by,iM-go_back_by]
                        else:
                            go_back_by += 1

                        if go_back_by > 2:
                            raise StopIteration('This alpha(z,M) table seems very incomplete.')

                    # Extrapolate outside range or just use edges?
                    
                    print(f'Dealt with inf: p0={p0} for iz={iz} iM={iM} (go_back_by={go_back_by})')
                else:
                    # Interpolate in z?
                    p0 = np.interp(z, [zgrid[iz], zgrid[iz+1]], [agrid[iz,iM], agrid[iz+1,iM]])
                
            else:
                raise NotImplementedError(f'Unrecognized bias_model={_bias_model_}')

            # Offset just to be different from `seed`
            rng = np.random.default_rng(None if seed is None else seed + 941)

            if self.bias_within_bin:
                pbar = ProgressBar(m.size, name=f"pos(m)", use=True)
                pbar.start()

                alpha = p0 * (m / 1e12)**p1

                pos = np.zeros((m.size, 3))
                for h, _m_ in enumerate(m):
                    P_of_rho = (1+delta_flat)**alpha[h]
                    P_of_rho /= np.sum(P_of_rho)

                    # replace=True means a given voxel can house multiple halos.
                    # Might want to make this mass-dependent...
                    # This is slow mostly because our probability distribution is
                    # re-generated for each mass. Could achieve speed-up by
                    # doing this procedure in a few mass bins? In practice, we're
                    # generating mocks in narrow mass ranges (0.1-0.5 dex), so
                    # the mass range is already likely to be small.
                    i = rng.choice(ivox, p=P_of_rho,
                         replace=self.bias_replacement)

                    pos[h] = self._get_voxel_positions(i, vshape)

                    if h % 100 == 0:
                        pbar.update(h)

                pbar.finish()
            else:

                # Compute "biasing probability" for entire mass bin.
                lo, hi = m.min(), m.max()
                mbin = 10**np.mean(np.log10([lo, hi]))

                # This is the HALOGEN approach
                alpha = p0 * (mbin / 1e12)**p1

                P_of_rho = (1. + delta_flat)**alpha
                P_of_rho /= np.sum(P_of_rho)

                # Take a random draw with probability set by density.
                # `ivox` contains the flattened coordinates of each pixel
                # as does `P_of_rho`. Passing in `m.size` sets number of
                # draws.
                i = rng.choice(ivox, p=P_of_rho,
                     replace=self.bias_replacement, size=m.size)

                pos = self._get_voxel_positions(i, vshape)


        ##
        # This doesn't depend on biasing method, just add a little jitter
        # to positions of halos so they aren't all at voxel centers.
        if self.randomise_in_cell:
            shape = N, self.dims
            # Shift relative to bin centers
            # (positions are cMpc/h not cMpc)
            rng = np.random.default_rng(None if seed is None else seed + 1000)
            pos += rng.uniform(size=(np.sum(n_act), 3),
                low=-0.5*self.dx, high=0.5*self.dx)

        ##
        # Done
        return pos

    @property
    def _cache_subhalo_cdf(self):
        return self._cache_subhalo_cdf_

    @property
    def _cache_mgtm(self):
        return self._cache_mgtm_

    @cached_property
    def halos(self):
        pop0 = self.sim.pops[0]
        halos = pop0.halos
        # Returning the hidden attribute here means we'll skip hasattr's
        return pop0._halos

    def get_halo_masses(self, z, N, logmlim=(11, 15), seed=None,
        subhalos=False, Mc=None, iz=None, iM=None):
        """
        Draw halos from a model halo mass function.

        Parameters
        ----------
        z : int, float
            Redshift.
        N : int
            Number of halos to draw.
        mmin : float
            Minimum mass [Msun].
        mmax : float
            Maximum mass [Msun]
        subhalos : bool
            If True, draw from subhalo mass function. In this case, must
            also provide central halo mass via `Mc`.
        Mc : float
            Central halo mass [Msun]. Only applicable if `subhalos`=True.
        iz : int
            Index in redshift array.
        iM : int
            Index in halo mass array.

        """

        # Grab dn/dm and construct CDF to randomly sampled HMF.
        if (iz is None) and (iM is None):
            if subhalos:
                iz = None
                iM = np.argmin(np.abs(Mc - self.halos.tab_M))
            else:
                iz = np.argmin(np.abs(self.halos.tab_z - z))
                iM = None

        # We do some integrals over lnm below
        lnmlim = np.log(10**np.array(logmlim))

        ##
        # Different procedure for computing CDF for subhalos and centrals,
        # mostly due to need for more care with caching for subhalos.
        if subhalos:
            ##
            # In this case, the exact interval depends on the central
            # halo mass(es). So, we cache a lookup table first over
            # a grid of central masses and interpolate thereafter.
            # Otherwise, setting up a new CDF for every exact central
            # halo mass is needlessly slow and caching each one 
            # becomes heavy quickly.

            # Validated, trimmed CDF for this central mass bin
            # from a previous call (only depends on iM and logmlim[0]).
            key_prep = ('subhalos_prep', float(logmlim[0]), int(iM))

            if key_prep in self._cache_subhalo_cdf:
                logcdf, logm_s = self._cache_subhalo_cdf[key_prep]   
                r = np.random.default_rng(seed).random(N)
                mass = np.exp(np.interp(np.log(r), logcdf, logm_s,
                    left=lnmlim[0], right=lnmlim[1]))
                if np.any(np.log(mass) > lnmlim[1]):
                    raise ValueError("Sampled mass outside range!")
                return mass             
            
            key_sub = ('subhalos', float(logmlim[0]))
            if key_sub in self._cache_subhalo_cdf:
                logm, cdf_v_Mc = self._cache_subhalo_cdf[key_sub]

                # Figure out cdf for Mc
                # Going with nearest-neighbor for now -- should be plenty
                # good.
                cdf = cdf_v_Mc[iM]
            else:
                logm = self.halos.tab_lnM
                cdf_v_Mc = self._get_tab_subhalo_cdf(lnmlim[0])

                self._cache_subhalo_cdf[key_sub] = logm, cdf_v_Mc
                cdf = cdf_v_Mc[iM]

        else:
            key_id = (iz, iM, tuple(logmlim), subhalos)

            if key_id in self._cache_subhalo_cdf:
                logm, cdf = self._cache_subhalo_cdf[key_id]
            else:
                ##
                # OK, now we can proceed to actually sampling.
                
                # Compute CDF
                if key_id in self._cache_mgtm:
                    m, dndlnm, ntot = self._cache_mgtm[key_id]
                    lnm = np.log(m)
                else:
                    m = self.halos.tab_M
                    lnm = self.halos.tab_lnM
        
                    if subhalos:
                        assert Mc is not None, "Must provide `Mc` if subhalos=True!"
        
                        dndlnm = self.halos.tab_dndlnm_sub[iM]
        
                    else:
                        dndlnm = self.halos.tab_dndlnm[iz]
        
                    ntot = integrate_with_subgrid_interp(lnm, dndlnm, lnmlim[0], lnmlim[1])
                        
                    self._cache_mgtm[key_id] = m, dndlnm, ntot

                ##
                # Rough ok==1 and trapezoidal integration isn't good enough
                assert logmlim[1] - logmlim[0] > 0.01
                logm = np.arange(lnmlim[0], lnmlim[1], 0.01)
                if logm.size < 100:
                    logm = np.linspace(lnmlim[0], lnmlim[1], 100)
                cdf = np.array([integrate_with_subgrid_interp(lnm, dndlnm, logm[0], logm[j]) \
                    for j in range(logm.size)]) / ntot
                
                # First element often some tiny negative number but zero
                # to within machine precision. Just override.
                cdf[0] = 0
    
                self._cache_subhalo_cdf[key_id] = logm, cdf

        if np.any(cdf < 0):
            raise ValueError(f'negative cdf values ({len(cdf[cdf < 0])})')
        
        cdfdiff = np.diff(cdf)

        # The CDF should be monotonically rising. This is mostly a check to 
        # make sure nothing goofy has happened, but sometimes this wire is
        # tripped because of a number = 0 (within machine precision) 
        # but negative
        tiny_negative = np.logical_and(cdfdiff < 0, np.abs(cdfdiff) < 1e-12)
        cdfdiff[tiny_negative] = 0
        if np.any(cdfdiff < 0):
            print(cdf)
            print(np.diff(cdf))
            raise ValueError('Halo mass CDF should be strictly rising with M!')

        #if np.all(cdf == 0):


        # Assign halo masses according to HMF.
        r = np.random.default_rng(seed).random(N)

        # Should we shrink the range to remove (potentially) 
        # many zeros (on the left) and ones (on the right)?
        if np.any(cdf == 0):
            lo = np.argwhere(cdf == 0).max()
        else:
            lo = 0
        
        if np.any(cdf == 1):
            hi = np.argwhere(cdf == 1).min()
        else:
            hi = cdf.size - 1

        if subhalos:
            self._cache_subhalo_cdf[key_prep] = np.log(cdf[lo:hi]), logm[lo:hi]
        
        # We cap at `hi` rather than `hi+1` to avoid small numerical 
        # errors resulting in masses > lnmlim[1]
        mass = np.exp(np.interp(np.log(r), np.log(cdf[lo:hi]), logm[lo:hi], 
            left=lnmlim[0], right=lnmlim[1]))
        
        if np.any(np.log(mass) > lnmlim[1]):
            raise ValueError("Sampled mass outside range!")
        
        return mass

    def get_prof_params(self, num, seed):
        """
        Return arrays of Sersic indices, positions angles, and ellipticies.

        Parameters
        ----------
        num : int
            Number of galaxies to draw.
        seed : int
            Random seed. Should be determined in LightCone class using the
            get_seed_kwargs function for a given co-eval redshift layer.

        Returns
        -------
        Tuple with three elements: (sersic index, position angle [deg],
        ellipticity = 1 - b / a).
        """
        # Uniform for now.
        rng = np.random.default_rng(seed)

        # Sersic indices and position angles
        nsers = rng.random(size=num) * 5.9 + 0.3
        pa = rng.random(size=num) * 360

        # Ellipticity = 1 - b/a
        ellip = rng.random(size=num)

        return nsers, pa, ellip

    def get_catalog_halos(self, zlim=None, logmlim=(11,15), popid=0, verbose=True,
        satellites=False, logmmin_sats=10, layer_id=None, fov=None):
        """
        Get a halo catalog in (RA, DEC, redshift) coordinates.

        .. note :: This is a cached wrapper around `_make_catalog_halos` 
            (see there for details).

        Parameters
        ----------
        zlim : tuple
            Restrict redshift range to be between:

                zlim[0] <= z < zlim[1]

        logmlim : tuple
            Restrict halo mass range to be between:

                10**logmlim[0] <= Mh/Msun 10**logmlim[1]

        fov : int, float, None
            Field of view [deg]. Only used for satellites: if provided,
            satellites are only generated for centrals within the field (plus
            the largest satellite offset) and at z < self.zlim[1], since
            other satellites can't end up in catalogs or maps. Results for
            the remaining centrals are unchanged.

        Returns
        -------
        A tuple containing (ra, dec, redshift, halo mass).

        """

        if not satellites:
            fov = None

        if not self._can_cache_halos(occ=True, sats=satellites):
            return self._make_catalog_halos(zlim=zlim, logmlim=logmlim,
                popid=popid, verbose=verbose, satellites=satellites,
                logmmin_sats=logmmin_sats, layer_id=layer_id, fov=fov)

        _zlim = self.zlim if zlim is None else zlim
        if isinstance(layer_id, (int, np.integer)):
            layer_id = (layer_id, )

        # Random seeds depend on the mass chunk index, which depends on
        # the mass layers of the current run, so include those too.
        _lm_run = getattr(self, '_logmlim_run', None)
        key = ('catalog', tuple(float(v) for v in _zlim),
            tuple(float(v) for v in logmlim), str(popid), bool(satellites),
            float(logmmin_sats),
            None if layer_id is None else tuple(int(v) for v in layer_id),
            None if _lm_run is None else tuple(float(v) for v in _lm_run),
            getattr(self, '_dlogm_run', None),
            self.distribute_sats_spatially, self._master_seeds,
                None if fov is None else (float(fov), tuple(self.fxy),
                float(self.zlim[1])))

        cat = self._cache_get(key)
        if cat is None:
            cat = self._cache_put(key, self._make_catalog_halos(zlim=zlim,
                logmlim=logmlim, popid=popid, verbose=verbose,
                satellites=satellites, logmmin_sats=logmmin_sats,
                layer_id=layer_id, fov=fov))

        return tuple(None if v is None else v.copy() for v in cat)

    def _make_catalog_halos(self, zlim=None, logmlim=(11,15), popid=0,
        verbose=True, satellites=False, logmmin_sats=10, layer_id=None,
        fov=None):
        """
        Get a halo catalog in (RA, DEC, redshift) coordinates.

        .. note :: This is essentially a wrapper around `_get_catalog_from_coeval`,
             i.e., we're just figuring out how many layers are needed along the
             line of sight and re-generating the relevant cubes.
        """

        # ARES ID, parent ID [if applicable], ID str (user supplied; just -> str)
        pid, pid_par, pid_str = get_pop_info(popid)

        #if logmlim_sats is None:
        #    logmlim_sats = logmlim

        if zlim is None:
            zlim = self.zlim

        zmin, zmax = zlim
        mmin, mmax = 10**np.array(logmlim, dtype=float)

        # Version of Lbox in actual cMpc
        L = self.Lbox / self.sim.cosm.h70

        # First, get full domain info
        ze, zmid, Re = self.get_domain_info(zlim=self.zlim, Lbox=self.Lbox)
        Rc = bin_e2c(Re)
        dz = np.diff(ze)

        # Deterministically adjust the random seeds for the given mass range
        # and redshift range.
        #fmh = int(logmlim[0] + (logmlim[1] - logmlim[0]) / 0.1)

        # Figure out if we're getting the catalog of a single layer
        #layer_id = None
        #for i, Rlo in enumerate(zmid):
        #    zlo, zhi = ze[i:i+2]
#
        #    if (zlo == zlim[0]) and (zhi == zlim[1]):
        #        layer_id = i
        #        break

        if isinstance(layer_id, int):
            layer_id = (layer_id, )

        ##
        # Setup random seeds for random rotations and translations
        #np.random.seed(self.seed_rot)
        #r_rot = np.random.randint(0, high=4, size=(len(Re)-1)*3).reshape(
        #    len(Re)-1, 3
        #)
#
        #np.random.seed(self.seed_tra)
        #r_tra = np.random.rand(len(Re)-1, 3)

        ##
        # Print-out information about FOV
        # arcmin / Mpc -> deg / Mpc
        theta_zmin = self.sim.cosm.get_angle_from_length_comoving(zmin, 1) * L / 60.
        theta_zmax = self.sim.cosm.get_angle_from_length_comoving(zmax, 1) * L / 60.

        pbar = ProgressBar(Rc.size, name=f"lc(z>={zmin},z<{zmax})",
            use=layer_id is None)
        pbar.start()

        # Keep running tally of sources
        ct = 0
        # Track max_sources
        _hit_max_sources = False

        # Track parent halos of satellites
        parents = None

        #zlo = zmin * 1.
        for i, Rlo in enumerate(Re[0:-1]):
            pbar.update(i)

            zlo, zhi = ze[i:i+2]

            if layer_id is not None:
                iz = layer_id[0]

                if i != iz:
                    continue

            if (zhi <= zlim[0]) or (zlo >= zlim[1]):
                continue

            if _hit_max_sources:
                break

            seed_kwargs = self.get_seed_kwargs(i, logmlim)

            # Call rng by hand to generate new seed on each slice?

            # Contains (x, y, z, mass)
            # Note that x, y, z are in cMpc / h units, not actual cMpc.
            # The values thus run from 0 to Lbox.
            # Note: at this stage, always centrals.
            # Centrals of this layer (of the parent population, if this is
            # a satellite population) in (ra, dec, redshift, mass).
            cen = self._get_centrals_in_layer(zmid[i], zlo, zhi, logmlim,
                pid_par, seed_kwargs, verbose=verbose)

            if cen is None:
                ra = dec = red = mass = None
                continue

            _ra, _de, _red, _m = cen

            # Note that halos outside the specific FoV and redshift
            # range are filtered out at a higher level in LightCone.get_catalog

            ##
            # For satellites: one more step before moving to next layer.
            if satellites:
                # Only centrals whose satellites can end up in the field
                # (LightCone discards the rest): inside the FoV plus the
                # largest satellite offset, and at z < zmax.
                if fov is None:
                    cen_ok = None
                else:
                    if self.distribute_sats_spatially:
                        margin = self.halos.tab_R_nfw.max() \
                            / self.sim.cosm.get_length_comoving_from_angle(
                                _red, 60.)
                    else:
                        margin = 0.
                    cen_ok = np.logical_and(
                        np.abs(_ra - self.fxy[0]) < fov / 2. + margin,
                        np.abs(_de - self.fxy[1]) < fov / 2. + margin)
                    cen_ok = np.logical_and(cen_ok, _red < self.zlim[1])

                ra_s, dec_s, red_s, mass_s, par_id = \
                    self.get_catalog_subhalos(_ra, _de, _red, _m,
                        popid=popid, logmmin_sats=logmmin_sats, cen_ok=cen_ok,
                        # Modify the seed for sats by parent
                        seed=seed_kwargs['seed_sats'] // (pid_par + 1), 
                        layer_id=layer_id,
                        distribute_in_space=self.distribute_sats_spatially)
                
                # Replace info about central with satellite info
                _ra, _de, _red, _m = ra_s, dec_s, red_s, mass_s

            # Save results
            if ct == 0:
                ra = _ra.copy()
                dec = _de.copy()
                red = _red.copy()
                mass = _m.copy()

                if satellites:
                    parents = par_id.copy()

            else:
                ra = np.hstack((ra, _ra))
                dec = np.hstack((dec, _de))
                red = np.hstack((red, _red))
                mass = np.hstack((mass, _m))

                if satellites:
                    parents = np.hstack((parents, par_id))

            ct += 1

            del _ra, _de, _red, halos, _m, cen
            
            if satellites:
                del ra_s, dec_s, red_s, mass_s, par_id

            if self.mem_concious:
                gc.collect()

            ##
            # Done with this co-eval layer

        pbar.finish()

        #self._cache_cats[(zmin, zmax, mmin)] = ra, dec, red, mass
        return ra, dec, red, mass, parents
    
    def _get_centrals_in_layer(self, z, zlo, zhi, logmlim, pid_par,
        seed_kwargs, verbose=False):
        """
        Central halos of population `pid_par` in the co-eval layer spanning
        `zlo` <= z < `zhi`, after the occupation fraction cut, in lightcone
        coordinates.

        Satellite populations are built on the centrals of their parent
        population (e.g., '2a' and '3a' on pop 0), so cache these: otherwise
        the occupation cut and coordinate conversion are redone, with
        identical results, for the centrals and for each satellite
        population.

        Returns
        -------
        Tuple (ra, dec, redshift, mass), or None if the layer has no halos.
        Arrays may be shared with the cache (read-only), so copy before
        modifying them in place.
        """

        can_cache = self._can_cache_halos(occ=True)

        # Everything the result depends on: the layer, mass range, seeds
        # (as in get_halo_population), and the parent population, whose
        # occupation fraction we apply.
        key = ('centrals', int(pid_par), float(z), (float(zlo), float(zhi)),
            tuple(float(v) for v in logmlim),
            seed_kwargs['seed_mass'], seed_kwargs['seed_rho'],
            seed_kwargs['seed_pos'], seed_kwargs['seed_occ'],
            self.bias_model, self.randomise_in_cell)

        if can_cache and (key in self._cache_lru):
            cen = self._cache_get(key)
            # Empty tuple marks a layer without halos.
            return cen if len(cen) else None

        # Contains (x, y, z, mass)
        # Note that x, y, z are in cMpc / h units, not actual cMpc.
        # The values thus run from 0 to Lbox.
        halos = self.get_halo_population(z=z, ze=(zlo, zhi),
            logmlim=logmlim, verbose=verbose, popid=pid_par,
            seed_mass=seed_kwargs['seed_mass'],
            seed_rho=seed_kwargs['seed_rho'],
            seed_pos=seed_kwargs['seed_pos'],
            seed_occ=seed_kwargs['seed_occ'])

        if (halos[0] is None) or (halos[0].size == 0):
            cen = ()
        else:
            ##
            # Convert to (ra, dec, redshift) coordinates.
            # Note: the conversion from cMpc/h to cMpc occurs inside
            # _get_catalog_from_coeval here:
            _ra, _de, _red = self._get_catalog_from_coeval(halos, zlo=zlo,
                zhi=zhi)
            cen = (_ra, _de, _red, halos[-1])

        if can_cache:
            self._cache_put(key, cen)

        return cen if len(cen) else None
    
    def get_Nsats(self, Mh, logmmin_sats=10):
        """
        Figure out the expected number of satellites for central 
        halos of given Mh.
        """

        # First, grab a few things we need. This is 2-D (Mc, Msat)
        hmf_sub = self.halos.tab_dndlnm_sub

        assert logmmin_sats is not None, \
            "Must provide `logmmin_sats`!"

        if not hasattr(self, '_cache_Nsats'):
            self._cache_Nsats = {}

        # Interpolate using cache if one exists
        if logmmin_sats in self._cache_Nsats:
            return np.interp(np.log10(Mh), np.log10(self.halos.tab_M), 
                self._cache_Nsats[logmmin_sats])
        
        Nsats = np.zeros(self.halos.tab_M.size, dtype=float)
        mmin_sats = 10**logmmin_sats

        for i, _Mh_ in enumerate(self.halos.tab_M):

            # Shouldn't happen but worth a check
            if _Mh_ <= mmin_sats:
                continue
            
            # Integrate from minimum satellite halo mass up to
            # given _Mh_
            Nsats[i] = integrate_with_subgrid_interp(self.halos.tab_lnM, hmf_sub[i,:],
                np.log(mmin_sats), np.log(_Mh_))
            
        self._cache_Nsats[logmmin_sats] = Nsats
        return np.interp(np.log10(Mh), np.log10(self.halos.tab_M), Nsats) 

    def get_catalog_subhalos(self, ra_c, dec_c, red_c, mass_c, popid,
        logmmin_sats=10, seed=None, distribute_in_space=True, layer_id=None,
        cen_ok=None):
        """
        Get a catalog of satellite galaxies for input central catalog.

        Parameters
        ----------
        ra_c : np.ndarray
            Right ascension of all central halos [deg].
        dec_c : np.ndarray
            Declination of all central halos [deg].
        red_c : np.ndarray
            Redshifts of all central halos.
        mass_c : np.ndarray
            Masses of all central halos [Msun].
        pid_c : np.ndarray

        distribute_in_space : bool
            If True, will position subhalos randomly in proportion to the
            projected NFW density profile. If False, subhalos will be placed at
            the location of their parent central. This is really just an option
            implemented for sanity checks.

        """

        # ARES ID, parent ID [if applicable], ID str (user supplied; just -> str)
        pid, pid_par, pid_str = get_pop_info(popid)

        assert len(pid_str) == 2, \
            "Satellite IDs must be strings that indicate the parent, e.g., '2a', not just 2."

        ##
        # All we're going to do is randomly distribute satellites in
        # mass according to the subhalo mass function and in space
        # using an NFW profile. Everything is drawn as arrays from a single
        # random stream per (seed, layer, parent population).

        Nc = len(mass_c)
        mmin_sats = 10**logmmin_sats
 
        # Further split each array by the potential subhalo populations
        # we allow. 
        # Note that subhalos that share parents should draw
        # from the same seeds to make sure that occupation is 100% in total.
        seed_index = 0 if popid[1] == 'a' else 1
        layer = () if layer_id is None else \
            tuple(int(_i) for _i in np.atleast_1d(layer_id))
        rng = np.random.default_rng(np.random.SeedSequence(entropy=seed,
            spawn_key=layer + (seed_index,)))

        # Expected and actual number of subhalos for each central.
        # Drawn for all centrals (not just `cen_ok`) so that satellites of a
        # given central don't depend on the field of view.
        Nexp = self.get_Nsats(mass_c, logmmin_sats=logmmin_sats)
        Nexp[mass_c < mmin_sats] = 0
        nsat = rng.poisson(Nexp)

        # One uniform deviate each for mass, occupation, radius, polar and
        # azimuthal angle, for every satellite of every central.
        u = rng.random((5, nsat.sum()))

        # Index of parent for each satellite
        par = np.repeat(np.arange(Nc), nsat)

        # Discard satellites of centrals we don't need.
        if cen_ok is not None:
            keep = cen_ok[par]
            par = par[keep]
            u = u[:,keep]

        empty = np.array([], dtype=float)
        if par.size == 0:
            return empty, empty, empty, empty, np.array([], dtype=np.int64)

        u_m, u_occ, u_r, u_mu, u_th = u

        # Closest central mass bin, for subhalo mass CDFs
        iM = np.searchsorted(self.halos.tab_M_e, mass_c, side='right') - 1
 
        ##
        # Masses: inverse-CDF sampling of the subhalo MF, one central mass
        # bin at a time.
        iM_s = iM[par]
        lnMc = np.log(mass_c[par])
        lnm = np.empty(par.size)
        for k, sel in self._get_groups(iM_s):
            logcdf, logm_s = self._get_subhalo_cdf_prep(k, logmmin_sats)
            lnm[sel] = np.interp(np.log(u_m[sel]), logcdf, logm_s,
                left=np.log(mmin_sats), right=np.inf)
            
        # Beyond the last tabulated CDF point: mass of central
        lnm = np.where(np.isinf(lnm), lnMc, lnm)
        if np.any(lnm > lnMc):
            raise ValueError("Sampled mass outside range!")
     
        mass = np.exp(lnm)

        ##
        # Apply occupation fraction
        pid_focc = self.sim.pops[pid].pf['pop_focc']
        if pid_focc == 0:
            return empty, empty, empty, empty, np.array([], dtype=np.int64)
        elif pid_focc == 1:
            ok = np.ones(par.size, dtype=bool)
        else:
            focc = self.sim.pops[pid].get_focc(z=red_c[par], Mh=mass)
            if pid % 2 == 0:
                ok = u_occ < focc
            else:
                ok = u_occ >= 1 - focc

        par = par[ok]
        mass = mass[ok]
 
        ##
        # Now, do positions. 
        if distribute_in_space:
            mpc_per_deg = \
                self.sim.cosm.get_length_comoving_from_angle(red_c, 60.)
 
            # Host concentration and virial radius [cMpc] for each satellite
            Mc_s = mass_c[par]
            con = self.halos.get_concentration(red_c[par], Mc_s)
            rvir = self.halos.get_Rvir_from_Mh(Mc_s)

            # 3-D distance from host, distributed like the mass of an NFW
            # profile truncated at rvir.
            r_3d = rvir * self.halos.get_nfw_radius_from_cdf(u_r[ok], con)

            # Isotropic orientation: project onto the sky. mu = cos(polar
            # angle w.r.t. line of sight).
            mu = 2. * u_mu[ok] - 1.
            r_proj_deg = r_3d * np.sqrt(1. - mu**2) / mpc_per_deg[par]

            # Randomly choose an angle, convert to x and y displacements
            theta = u_th[ok] * 2 * np.pi
            x_deg = np.cos(theta) * r_proj_deg
            y_deg = np.sin(theta) * r_proj_deg
 
        else:
            x_deg = y_deg = 0

        ra = ra_c[par] + x_deg
        dec = dec_c[par] + y_deg
 
        ##
        # Make some dynamical argument to shift redshifts?
        # Someday, sure. For now, just put at same exact z as central.
        red = red_c[par]

        return ra, dec, red, mass, par.astype(np.int64)
    
    def _get_tab_subhalo_cdf(self, lnmmin):
        """
        CDF of subhalo masses, from exp(lnmmin) up to each tabulated mass,
        for all tabulated central masses. Shape (central mass, subhalo mass).

        Equivalent to integrate_with_subgrid_interp (trapezoid + linear
        correction at the lower bound) for each element, but done as one
        cumulative integral per row.
        """
        lnM = self.halos.tab_lnM
        Y = self.halos.tab_dndlnm_sub
        NM = lnM.size

        cdf = np.zeros((NM, NM))

        # First grid point at or above the lower limit
        j0 = np.searchsorted(lnM, lnmmin)
        if j0 >= NM:
            return cdf

        # Insert the lower limit as a grid point, linearly interpolating
        # the integrand there.
        if j0 > 0:
            w = (lnmmin - lnM[j0-1]) / (lnM[j0] - lnM[j0-1])
            y0 = Y[:,j0-1] + w * (Y[:,j0] - Y[:,j0-1])
            x0 = lnmmin
        else:
            y0, x0 = Y[:,0], lnM[0]

        xs = np.concatenate(([x0], lnM[j0:]))
        ys = np.concatenate((y0[:,None], Y[:,j0:]), axis=1)

        # Number of subhalos between exp(lnmmin) and each lnM[j], j >= j0
        cum = cumulative_trapezoid(ys, x=xs, axis=1, initial=0)[:,1:]

        # Normalize by total number up to the central mass, i.e., j = i.
        rows = np.arange(j0, NM)
        ntot = cum[rows,rows-j0]
        with np.errstate(divide='ignore', invalid='ignore'):
            cdf[j0:,j0:] = cum[j0:] / ntot[:,None]

        # Subhalos can't be more massive than their central
        cdf[np.arange(NM)[None,:] >= np.arange(NM)[:,None]] = 1
        cdf[:j0] = 0

        return cdf

    @staticmethod
    def _get_groups(keys):
        """
        Yield (key, indices) for each unique value in integer array `keys`.
        """
        order = np.argsort(keys, kind='stable')
        uniq, start = np.unique(keys[order], return_index=True)
        for k, sel in zip(uniq, np.split(order, start[1:])):
            yield k, sel

    def _get_subhalo_cdf_prep(self, iM, logmmin_sats):
        """
        Return (log CDF, log mass) used to sample subhalo masses for centrals
        in mass bin `iM`. Built (and cached) by `get_halo_masses`.
        """
        key_prep = ('subhalos_prep', float(logmmin_sats), int(iM))
        if key_prep not in self._cache_subhalo_cdf:
            self.get_halo_masses(None, 0,
                logmlim=(logmmin_sats, np.log10(self.halos.tab_M[iM])),
                subhalos=True, iM=iM)
        return self._cache_subhalo_cdf[key_prep]
    
    def _get_catalog_from_coeval(self, halos, zlo, zhi):
        """
        Make a catalog in lightcone coordinates (RA, DEC, redshift).

        .. note :: RA and DEC output in degrees.

        """

        # Right now, in [0, Lbox / h] units.
        xmpc, ympc, zmpc, mass = halos

        # Shift coordinates to +/- 0.5 * Lbox
        xmpc = (xmpc - 0.5 * self.Lbox) / self.sim.cosm.h70
        ympc = (ympc - 0.5 * self.Lbox) / self.sim.cosm.h70

        # Move the front edge of the box to redshift `zlo`
        # Will automatically use interpolation under the hood in `cosm`
        # if interpolate_cosmology_in_z=True.
        d0 = self.sim.cosm.get_dist_los_comoving(0, zlo) / cm_per_mpc

        # Translate LOS distances to redshifts.

        # Distance from z=0 to z
        dofz = self.sim.cosm._tab_dist_los_co / cm_per_mpc
        #
        angl = self.sim.cosm._tab_ang_from_co / 60.
        # Determine redshift by interpolating distance along z
        red = np.interp((zmpc / self.sim.cosm.h70) + d0, dofz,
            self.sim.cosm.tab_z)
        
        ##
        # Because this interpolation is not absolutely perfect,
        # a small fraction of galaxies at the edge of the domain
        # can effectively leak into the next co-eval cube. Hence
        # the kludgey next line, that makes sure numerical errors
        # in the redshift (at the 10^-6 or 10^-7 level! ugh) don't
        # cause problems downstream. Thanks, Mary, for finding this
        # diabolical bug.
        if np.any(red >= zhi):
            # dz=1e-6 will never matter for us
            red[red >= zhi] = zhi - 1e-6 
        
        # Conversion from physical to angular coordinates
        deg_per_mpc = np.interp((zmpc / self.sim.cosm.h70) + d0, dofz, angl)

        ra  = xmpc * deg_per_mpc
        dec = ympc * deg_per_mpc

        return ra, dec, red

    def _filter_by_focc(self, cat, z, seed_occ, popid):
        """
        Take a raw catalog of halos and thin according to occupation fraction.

        Parameters
        ----------
        cat : tuple
            Contains (x, y, redshift, mass), where x and y can be co-eval box
            coordinates or RA and DEC.
        z : int, float
            Redshift
        N :
        """

        _x, _y, _z, mass = cat
        N = len(mass)

        # ARES ID, parent ID [if applicable], ID str (user supplied; just -> str)
        pid, pid_par, pid_str = get_pop_info(popid)

        ##
        # Apply occupation fraction here?
        if self.sim.pops[pid].pf['pop_focc'] == 0:
            return None, None, None, None
        elif self.sim.pops[pid].pf['pop_focc'] == 1:
            focc = r = ok = None
        else:

            r = np.random.default_rng(seed_occ).random(N)
            focc = self.sim.pops[pid].get_focc(z=z, Mh=mass)
            
            ok = np.zeros(N, dtype=bool)
            if pid % 2 == 0:
                fsf = focc
                fq = 1 - fsf
                ok[r < fsf] = 1
            else:
                fq = focc
                fsf = 1 - fq
                ok[r >= fsf] = 1

            if ok.sum() == 0:
                del focc, ok, r
                return None, None, None, None

            # For satellites, positions are determined after this step
            # (_x, _y_, and _z will be None for satellites)
            if _x is None:
                pass
            else:
                _x = _x[ok==1]
                _y = _y[ok==1]
                _z = _z[ok==1]

            mass = mass[ok==1]

            # Don't really need to see this anymore.
            #if verbose:
            #    print(f"# Applied occupation fraction cut for pop #{popid} at z={z:.2f} in {np.log10(mmin):.1f}-{np.log10(mmax):.1f} mass range.")
            #    print(f"# [reduced number of halos by {100*(1-ok.sum()/float(ok.size)):.2f}%]")


        del focc, ok, r
        # Can cause huge slow-down.
        #if self.mem_concious:
        #    gc.collect()

        return _x, _y, _z, mass

    def get_halo_population(self, z, ze=None, seed_mass=None, seed_rho=None, 
        seed_pos=None, seed_occ=None, logmlim=(11, 15), randomise_in_cell=True, 
        popid=0, verbose=True, apply_focc=True, zsub=None):
        """
        Get a realization of a halo population.

        Parameters
        ----------
        z : int, float
            Redshift, will be used to identify co-eval cube.
        ze : tuple
            Contains edges of co-eval cube in redshift (front, back).
        seed_mass : int
            Random seed for halo masses.
        seed_rho : int
            Random seed for density field.
        seed_pos : int
            Random seed for halo positions.
        seed_occ : int
            Random seed for halo occupation.
        zsub :

        Returns
        -------
        Tuple containing (x, y, z, mass), where x, y, and z are halo positions
        in cMpc / h (between 0 and self.Lbox), and mass is in Msun.

        """

        if zsub is None:
            zsub = z

        # Unpack popid more [as of March 2025]
        # (id number in ARES, parent ID number [if satellite], name as str)
        pid, pid_par, pid_str = get_pop_info(popid)

        ##
        # The draw before the occupation fraction cut depends only on the
        # layer and its seeds, not on `popid` or the channel, so re-use it
        # across populations, channels, and generate_cats/generate_maps.
        key = ('halos', float(z),
            None if ze is None else tuple(float(v) for v in ze),
            float(zsub), tuple(float(v) for v in logmlim),
            seed_mass, seed_rho, seed_pos,
            self.bias_model, self.randomise_in_cell)

        can_cache = self._can_cache_halos()
        halos = self._cache_get(key) if can_cache else None
        if halos is None:
            halos = self._draw_halo_population(z, ze, zsub, logmlim,
                seed_mass=seed_mass, seed_rho=seed_rho, seed_pos=seed_pos)
            if can_cache:
                self._cache_put(key, halos)
        _x, _y, _z, mass = halos

        if _x is None:
            return None, None, None, None

        ##
        # Apply occupation fraction cut
        if apply_focc:
            # Notice: always use parent ID here! If we used popid
            # we'd get the satellite occupation, which can be
            # different than centrals! The satellite occupation is
            # handled in get_catalog_subhalos
            _x, _y, _z, mass = self._filter_by_focc((_x, _y, _z, mass),
                z, seed_occ, pid_par)

        ##
        # Sort by mass? Otherwise will essentially be in order of pixels as
        # determined by np.ravel. That's what we're going with.
        return _x, _y, _z, mass        
    
    def _draw_halo_population(self, z, ze, zsub, logmlim, seed_mass=None,
        seed_rho=None, seed_pos=None):
        """
        Draw halo positions and masses for `get_halo_population`, before
        the occupation fraction cut (no caching).

        Returns
        -------
        Tuple containing (x, y, z, mass), or four Nones if no halos.
        """

        mmin = 10**logmlim[0]
        mmax = 10**logmlim[1]

        rho = self.get_density_field(z=z, seed=seed_rho)

        # Get mean halo abundance in #/cMpc^3 [note: this is *not* (cMpc/h)^-3]
        nbar = self.get_nbar(zsub, ze, mmin=mmin, mmax=mmax)
        # Note this is a 3-D array already (dims, dims, dims)
        # Only variations along redshift axis.

        # Compute expected number of halos in volume
        h = self.sim.cosm.h70
        Nexp = nbar * (self.Lbox / h)**3

        # If halos are unbiased, perform Poisson draw for number of galaxies
        # in each voxel independently. Then, generate the appropriate number
        # of halo masses.
        if self.bias_model == 0:
            pos = self.get_halo_positions(zsub, Nexp, rho, seed=seed_pos)

            if pos is None:
                return None, None, None, None
            
            Nact = pos.shape[0]

            # Draw halo masses from HMF
            mass = self.get_halo_masses(zsub, Nact, 
                logmlim=logmlim,
                seed=seed_mass)

        # In this case, we need to know the masses of halos before we generate
        # their positions. So, take a Poisson draw to obtain the *total*
        # number of halos in the box, *then* generate their masses, *then*
        # generate their positions (which are effectivley mass-dependent).
        elif self.bias_model >= 1:
            # First generate positions the easy way just to force this method
            # to have the same number of halos
            pos = self.get_halo_positions(z, Nexp, rho, seed=seed_pos, bias_model=0)

            if pos is None:
                return None, None, None, None
            
            # Actual number is a Poisson draw
            Nact = pos.shape[0]#np.random.poisson(Nexp)

            # Draw halo masses from HMF

            mass = self.get_halo_masses(zsub, Nact, 
                logmlim=tuple(np.log10([mmin, mmax])),
                seed=seed_mass)

            pos = self.get_halo_positions(zsub, Nact, rho, m=mass,
                seed=seed_pos)
            
            if pos is None:
                return None, None, None, None
        else:
            raise NotImplemented('help')

        # `pos` is in [0, Lbox / h] domain in each dimension
        _x, _y, _z = pos.T
        N = _x.size

        if N == 0:
            return None, None, None, None

        # Should be within a few percent of <N> unless <N>

        Nerr = abs(Nexp - Nact)
        err = Nerr / Nexp

        # Recall that variance of Poissonian is the same as the mean, so just
        # do a quick check that the number smaller than 2x sqrt(mean). Note
        # that occassionally we might get a bigger difference here, hence the
        # warning instead of raising an exception.
        #if (Nerr > 2 * np.sqrt(Nexp)) and (err > 0.2) and self.verbose:
        #    print(f"# WARNING: Error in halo density is {err*100:.0f}% for m in [{np.log10(mmin):.1f},{np.log10(mmax):.1f}]")
        #    print(f"# (expected {Nexp:.2f} halos, got {Nact:.0f})")
        #    print("# Might be small box issue, but could be OK for massive halos.")

        if np.any(mass < mmin):
            raise ValueError(f"{np.sum(mass < mmin)}/{mass.size} masses < mmin! {mass} {mmin:.3e}")

        return _x, _y, _z, mass
