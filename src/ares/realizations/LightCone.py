"""

LightCone.py

Author: Jordan Mirocha
Affiliation: Jet Propulsion Laboratory
Created on: Sun Dec  4 13:00:50 PST 2022

Description:

"""

import os
import gc
import time
import hashlib
import warnings
import numpy as np
from pathlib import Path
from scipy.stats import truncnorm
from ..simulations import Simulation
from scipy.special import gammaincinv
from ..util.Stats import bin_e2c, bin_c2e
from ..util.ProgressBar import ProgressBar
from scipy.interpolate import RegularGridInterpolator
from ..util.Misc import numeric_types, get_hash, get_pop_info
from ..physics.Constants import sqdeg_per_std, cm_per_mpc, cm_per_m, \
    erg_per_s_per_nW, c, s_per_myr


try:
    import h5py
except ImportError:
    pass

try:
    from astropy.io import fits
except ImportError:
    pass

try:
    from astropy.modeling.models import Sersic2D
except ImportError:
    pass

try:
    import multiprocess
except ImportError:
    pass

#try:
#    from numba import njit, prange
#except ImportError:
#    pass

angles_90 = 90 * np.arange(4)

known_lines = \
{
 'lya': 1216,
 'ha': 6563,
 'oiii': 5007,
 'hb': 4861,
 'hg': 4340,
 'hd': 4102,
 'he': 3970,
 'oii': 3727,
 'paa': 1.87e4,
 'pah': 3.28e4,
}

tiny_flux = 1e-80

class LightCone(object): # pragma: no cover
    """
    This should be inherited by the other classes in this submodule.
    """

    def build_directory_structure(self, fov, logmlim=None, dryrun=False):
        """
        Setup file system!
        """

        # User-supplied prefix. Could just be `ares_mock`, or perhaps at some
        # point it signifies a major change to modeling code, etc.
        if dryrun:
            print(f"# Creating {self.base_dir}")
        elif not os.path.exists(f"{self.base_dir}"):
            os.mkdir(f"{self.base_dir}")

        # FOV
        if dryrun:
            print(f"# Creating {self.base_dir}/fov_{fov:.1f}")
        elif not os.path.exists(f"{self.base_dir}/fov_{fov:.1f}"):
            os.mkdir(f"{self.base_dir}/fov_{fov:.1f}")

        # pixel scale
        #if dryrun:
        #    print(f"# Creating {self.base_dir}/fov_{fov:.1f}/pix_{pix:.1f}")
        #elif not os.path.exists(f"{self.base_dir}/fov_{fov:.1f}/pix_{pix:.1f}"):
        #    os.mkdir(f"{self.base_dir}/fov_{fov:.1f}/pix_{pix:.1f}")

        sofar = f"{self.base_dir}/fov_{fov:.1f}"#/pix_{pix:.1f}"

        # Co-eval box size and grid zones
        if dryrun:
            print(f"# Creating {sofar}/box_{self.Lbox:.0f}")
        elif not os.path.exists(f"{sofar}/box_{self.Lbox:.0f}"):
            os.mkdir(f"{sofar}/box_{self.Lbox:.0f}")

        if dryrun:
            print(f"# Creating {sofar}/box_{self.Lbox:.0f}/dim_{self.dims:.0f}")
        elif not os.path.exists(f"{sofar}/box_{self.Lbox:.0f}/dim_{self.dims:.0f}"):
            os.mkdir(f"{sofar}/box_{self.Lbox:.0f}/dim_{self.dims:.0f}")

        sofar = f"{sofar}/box_{self.Lbox:.0f}/dim_{self.dims:.0f}"

        # Model name
        if dryrun:
            print(f"# Creating {sofar}/{self.model_name}")
        elif not os.path.exists(f"{sofar}/{self.model_name}"):
            os.mkdir(f"{sofar}/{self.model_name}")

        # Lower redshift bound
        if dryrun:
            print(f"# Creating {sofar}/{self.model_name}/zmin_{self.zmin:.3f}")
        elif not os.path.exists(f"{sofar}/{self.model_name}/zmin_{self.zmin:.3f}"):
            os.mkdir(f"{sofar}/{self.model_name}/zmin_{self.zmin:.3f}")

        sofar = f"{sofar}/{self.model_name}/zmin_{self.zmin:.3f}"


        # Directory for intermediate products?
        # Lightconing is deterministic, so given zmin and Lbox, we know
        # where the layers will be.
        if dryrun:
            print(f"# Creating {sofar}/checkpoints")
        elif not os.path.exists(f"{sofar}/checkpoints"):
            os.mkdir(f"{sofar}/checkpoints")

        chck = f"{sofar}/checkpoints"

        # For each redshift layer, make a new subdirectory in checkpoints
        # Add a README in checkpoints as well that indicates layer properties.
        layers = self.get_redshift_layers(self.zlim)
        fn_R = f"{chck}/README"

        if dryrun:
            print(f"# Creating {fn_R}")
            for i, (zlo, zhi) in enumerate(layers):
                print(f"# Creating {chck}/z_{zlo:.3f}_{zhi:.3f}/")
        else:
            with open(fn_R, 'w') as f:
                f.write('# co-eval layer number; z lower edge; z upper edge\n')
                for i, (zlo, zhi) in enumerate(layers):
                    f.write(f'{str(i).zfill(3)}; {zlo:.5f}; {zhi:.5f}\n')
                    if not os.path.exists(f"{chck}/z_{zlo:.3f}_{zhi:.3f}/"):
                        os.mkdir(f"{chck}/z_{zlo:.3f}_{zhi:.3f}/")

            # Copy README about co-eval cubes to zmax directory? i.e.,
            # lowest non-checkpoints directory?

        # Upper redshift bound
        if dryrun:
            print(f"# Creating {sofar}/zmax_{self.zlim[1]:.3f}")
        elif not os.path.exists(f"{sofar}/zmax_{self.zlim[1]:.3f}"):
            os.mkdir(f"{sofar}/zmax_{self.zlim[1]:.3f}")

        sofar = f"{sofar}/zmax_{self.zlim[1]:.3f}"

        # Mass range
        if logmlim is not None:
            mlo, mhi = logmlim
            if dryrun:
                print(f"# Creating {sofar}/m_{mlo:.2f}_{mhi:.2f}")
            elif not os.path.exists(f"{sofar}/m_{mlo:.2f}_{mhi:.2f}/"):
                os.mkdir(f"{sofar}/m_{mlo:.2f}_{mhi:.2f}")

    def get_max_fov(self, zlim):
        """
        Determine the biggest field-of-view we can produce (without repeated
        structures) given the input box size (self.Lbox).

        Parameters
        ----------
        zlim: tuple
            Redshift range of interest.

        Returns
        -------
        Maximal field of view [degrees] in linear dimension.
        """

        zlo, zhi = zlim

        # arcmin / Mpc -> deg / Mpc
        L = self.Lbox / self.sim.cosm.h70
        angl_per_Llo = self.sim.cosm.get_angle_from_length_comoving(zlo, L) / 60.
        angl_per_Lhi = self.sim.cosm.get_angle_from_length_comoving(zhi, L) / 60.

        return angl_per_Llo

    def get_max_timestep(self):
        """
        Based on the size of our box, return the time interval corresponding to
        the z-axis for each layer of our lightcone.
        """

        ze, zc, Re = self.get_domain_info()

        te = self.sim.cosm.t_of_z(ze) / s_per_myr

        return np.diff(te)

    def get_pixels(self, fov, pix=1, hdr=None):
        """
        For a given field of view and pixel scale get pixel centers and edges.

        .. note :: We assume the center of the image is at RA=DEC=0, so pixel
            coordinates span the domain [-1/2, -1/2] * FOV.

        Parameters
        ----------
        fov : int, float
            Field of view (assumed square) in degrees.
        pix : int, float
            Pixel scale in arcseconds.

        Returns
        -------
        Tuple containing the (RA pixel edges, RA pixel centers, DEC pixel
        edges, DEC pixel centers), all in degrees.
        """

        if type(fov) in numeric_types:
            fov = np.array([fov]*2)

        npixx = int(fov[0] * 3600 / pix)
        npixy = int(fov[1] * 3600 / pix)

        # Figure out the edges of the domain in RA and DEC (arcsec)
        ra0, ra1 = fov * 3600 * 0.5 * np.array([-1, 1])
        dec0, dec1 = fov * 3600 * 0.5 * np.array([-1, 1])

        # Pixel coordinates
        ra_e = np.arange(ra0, ra1 + pix, pix)
        ra_c = ra_e[0:-1] + 0.5 * pix
        dec_e = np.arange(dec0, dec1 + pix, pix)
        dec_c = dec_e[0:-1] + 0.5 * pix

        assert ra_c.size == npixx
        assert dec_c.size == npixy

        return ra_e / 3600., ra_c / 3600., dec_e / 3600., dec_c / 3600.

    @property
    def sim(self):
        if not hasattr(self, '_sim'):
            self._sim = Simulation(verbose=self.verbose, **self.kwargs)
            assert self._sim.pf['interpolate_cosmology_in_z']
        return self._sim

    @property
    def pops(self):
        if not hasattr(self, '_pops'):
            self._pops = self.sim.pops
        return self._pops

    @property
    def dx(self):
        if not hasattr(self, '_dx'):
            self._dx = self.Lbox / float(self.dims)
        return self._dx

    @property
    def tab_xe(self):
        """
        Edges of grid zones in Lbox / h [cMpc] units.
        """
        if not hasattr(self, '_xe'):
            self._xe = np.arange(0, self.Lbox+self.dx, self.dx)
        return self._xe

    @property
    def tab_xc(self):
        """
        Centers of grid zones in Lbox / h [cMpc] units.
        """
        return bin_e2c(self.tab_xe)

    @property
    def tab_z(self):
        if not hasattr(self, '_tab_z'):
            self._tab_z = np.arange(0.01, 20, 0.01)
        return self._tab_z

    @property
    def tab_dL(self):
        """
        Luminosity distance (for each self.tab_z) in cMpc.
        """
        if not hasattr(self, '_tab_dL'):
            self._tab_dL = np.array([self.sim.cosm.get_luminosity_distance(z) \
                for z in self.tab_z]) / cm_per_mpc
        return self._tab_dL

    @property
    def _cache_domain(self):
        if not hasattr(self, '_cache_domain_'):
            self._cache_domain_ = {}
        return self._cache_domain_

    def get_domain_info(self, zlim=None, Lbox=None):
        """
        Figure out how the domain will be gridded up along the line of sight.

        .. note:: Returned domain info will always correspond to an integer
            number of Lbox along the line of sight.

        Parameters
        ----------
        zlim : tuple
            Redshift range of interest, (lower boundary, upper boundary).
        Lbox : int, float
            Co-eval box size in cMpc / h. If not provided, we'll use the
            value in `self.Lbox`.

        Returns
        -------
        A tuple containing (layer edges in redshift, layer midpoints in redshift,
            layer edges in comoving Mpc [NOT cMpc / h, despite input `Lbox`
            being in cMpc/h!]).

        """

        if (zlim, Lbox) in self._cache_domain.keys():
            return self._cache_domain[(zlim, Lbox)]

        if self.zlayers is not None:
            dofz = [self.sim.cosm.get_dist_los_comoving(0, z) \
                for z in self.zlayers[:,0]]
            dofz.append(self.sim.cosm.get_dist_los_comoving(0, self.zlayers[-1,1]))
            Re = np.array(dofz) / cm_per_mpc
            return np.mean(self.zlayers, axis=1), self.zlayers, Re

        if Lbox is None:
            Lbox = self.Lbox

        if zlim is None:
            zlim = self.zlim

        ze, zmid, Re = self.sim.cosm.get_lightcone_boundaries(zlim, Lbox)

        self._cache_domain[(zlim, Lbox)] = ze, zmid, Re

        return ze, zmid, Re

    @property
    def _cache_zlayers(self):
        if not hasattr(self, '_cache_zlayers_'):
            self._cache_zlayers_ = {}
        return self._cache_zlayers_

    def get_redshift_layers(self, zlim):
        """
        Return the edges of each co-eval cube as positioned along the LoS.

        .. note :: Similar to output of `get_domain_info`, except redshift bins
            are reported as 2-D array (series of bin edge pairs).

        """

        if self.zlayers is not None:
            return self.zlayers
        if zlim in self._cache_zlayers.keys():
            return self._cache_zlayers[zlim]

        ze, zmid, Re = self.get_domain_info(zlim)

        layers = [(zlo, ze[i+1]) for i, zlo in enumerate(ze[0:-1])]

        self._cache_zlayers[zlim] = np.array(layers)

        return np.array(self._cache_zlayers[zlim])

    def get_mass_layers(self, logmlim, dlogm=None):
        """
        Return segments in log10(halo mass / Msun) space to run maps.

        .. note :: This is mostly for computational purposes, i.e., by dividing
            up the work in halo mass bins, we can limit memory consumption.

        Parameters
        ----------
        logmlim: tuple
            Boundaries of halo mass space we want to run, e.g., logmlim=(10,13)
            will simulate the halo mass range 10^10 - 10^13 Msun.
        dlogm : int, float, np.ndarray
            The log10 mass bin used to divide up the work. For example, if
            dlogm=0.5, we will generate maps or catalogs in mass layers 0.5 dex
            wide. You can also provide the bin edges explicitly if you'd like,
            which can be helpful if including very low mass halos (whose
            abundance grows rapidly). In this case, dlogm should be, e.g.,
            dlogm=np.ndarray([[10, 10.5], [10.5, 11], [11, 12], [12, 13]])

        """
        if dlogm is None:
            return np.array([logmlim])
        elif type(dlogm) in numeric_types:
            mbins = np.arange(logmlim[0], logmlim[1], dlogm)
            return np.array([(mbin, mbin+dlogm) for mbin in mbins])
        else:
            # In this case, dlogm is really a hand-picked series of
            # log10(mass) intervals
            return dlogm

    def get_zindex(self, z):
        """
        For a given redshift, return the index of the layer that contains it
        in the LoS direction.
        """
        zall = self.get_redshift_layers()
        zlo, zhi = np.array(zall).T
        iz = np.argmin(np.abs(z - zlo))
        if zlo[iz] > z:
            iz -= 1

        return iz
    
    def _get_chunk_id(self, zlim, logmlim):
        zall = self.get_redshift_layers(zlim=self.zlim)
        mall = self.get_mass_layers(self._logmlim_run, self._dlogm_run)

        zchunk = np.argmin(np.abs(zlim[0] - zall[:,0]))
        assert (zall[zchunk][0] == zlim[0]) and (zall[zchunk][1] == zlim[1])

        Mchunk = np.argmin(np.abs(logmlim[0] - mall[:,0]))
        assert (mall[Mchunk][0] == logmlim[0]) and (mall[Mchunk][1] == logmlim[1])

        return zchunk, Mchunk
    
    def _get_rng_for_chunk(self, seed, zlim=None, logmlim=None):
        """
        Docstring for _get_rng_for_chunk
        
        :param self: Description
        :param zlim: Description
        :param logmlim: Description
        :param iz: Description
        :param iM: Description
        :return: Description
        :rtype: Any
        """

        zall = self.get_redshift_layers(zlim=self.zlim)
        
        # If user provided integers instead of ranges, roll with it.
        if isinstance(zlim, (int, np.integer)):
            iz = zlim
            zlim = zall[iz]
        else:
            iz = None
        
        if isinstance(logmlim, (int, np.integer)):
            iM = logmlim
        else:
            iM = None

        if iz is None: 

            ##
            # Make sure `zlim` is in provided redshift layers.
            # This is mostly to prevent users from doing something they shouldn't.
            zchunk = np.argmin(np.abs(zlim[0] - zall[:,0]))

            assert (zall[zchunk][0] == zlim[0]) and (zall[zchunk][1] == zlim[1])
        else:
            zchunk = iz

        ##
        # Mass chunk is usually -- but not always -- needed.
        # For example, density field only needs redshift chunk.
        if (iM is None) and (logmlim is not None):
            mall = self.get_mass_layers(self._logmlim_run, self._dlogm_run)

            ##
            # Make sure `zlim` is in provided redshift layers.
            # This is mostly to prevent users from doing something they shouldn't.
            Mchunk = np.argmin(np.abs(logmlim[0] - mall[:,0]))

            assert (mall[Mchunk][0] == logmlim[0]) and (mall[Mchunk][1] == logmlim[1]), \
                f"Issue with mass chunk {mall[Mchunk]} vs. {logmlim}"

        else:
            Mchunk = iM

        if Mchunk is None:
            ss = np.random.SeedSequence(entropy=seed, spawn_key=(zchunk,))
        else:
            ss = np.random.SeedSequence(entropy=seed, spawn_key=(zchunk, Mchunk))

        return ss, np.random.default_rng(ss)
    
    def get_seed_kwargs(self, zlayer, logmlim):
        """
        Get a dictionary of random seeds determined deterministically
        for a given redshift and mass chunk.
        """

        seed_kw = {}
        seed_names = 'rho', 'pos', 'occ', 'mass', 'lum', 'sats', 'profile'
        seeds = [self.seed_rho, self.seed_halo_pos, self.seed_halo_occ, 
                 self.seed_halo_mass, self.seed_lum, self.seed_sats, 
                 self.seed_profile]
        for i, master_seed in enumerate(seeds):
            ss, rng = self._get_rng_for_chunk(master_seed, 
                zlim=zlayer, logmlim=logmlim if i > 0 else None)
            
            seed = int(ss.generate_state(1)[0])

            seed_kw[f"seed_{seed_names[i]}"] = seed

        return seed_kw

    def _get_flux_catalog(self, zlim, logmlim, red, Mh, channel, pid, seed=None, dlam=10):
        """
        Compute flux from catalog of sources in given redshift range.

        Parameters
        ----------
        zlim : tuple
            Redshift range in which to sum fluxes. This is probably the
            boundaries of a co-eval chunk.
        red : np.ndarray
            Redshifts of galaxies in catalog.
        Mh : np.ndarray
            Halo masses [Msun] of galaxies in catalog.
        channel : tuple
            Spectral channel edges in microns.
        seed : int, None
            Random seed used to generate luminosity scatter.

        Returns
        -------
        An array of fluxes corresponding to the halos in `red` and `Mh`, the
        units are erg/s/cm^2/Hz.

        """
        zlo, zhi = zlim
        zsub_lo = 1 * zlo

        # Non-finite seed -> fresh entropy, same as seed=None.
        if (seed is not None) and (not np.isfinite(seed)):
            seed = None
        rng = np.random.default_rng(seed)

        # Check for str channel, e.g., wise_W1, euclidf_J, sdss_r, etc.
        if (type(channel) == str) and channel.lower() in known_lines:
            is_line_emission = True
            is_photometry = False
            flux = np.zeros_like(Mh)
            found_gal = np.zeros_like(flux)
        elif type(channel) == str:
            is_photometry = True
            is_line_emission = False
            mags = np.zeros_like(Mh)
            cam, _filt_ = channel.split('_')

            if '-' in _filt_:
                lo, hi = _filt_.split('-')
                filt = (float(lo), float(hi))
            else:
                filt = _filt_

            found_gal = np.zeros_like(mags)
        else:
            is_photometry = is_line_emission = False
            flux = np.zeros_like(Mh)
            found_gal = np.zeros_like(flux)

        is_intensity = (not is_photometry)

        ##
        # Check that we're not wasting time generating
        # line flux catalogs for quiescent populations.
        if is_line_emission and not self.sim.pops[pid].is_src_neb:
            raise ValueError(f"Population {pid} is not a source of nebular line emission! Asked for {channel}")

        ##
        # Sub-cycle through redshift slabs
        while zsub_lo < zhi:

            zsub_hi = min(zsub_lo + self.dz_max, zhi)

            zsub_mid = np.mean([zsub_lo, zsub_hi])

            okzsub = np.logical_and(red >= zsub_lo, red < zsub_hi)
            
            found_gal[okzsub==1] += 1
    
            ##
            # Support for proper photometry...
            if is_photometry:
                # `waves_e` in Angstroms. These are in the rest frame.
                waves_e = self.sim.pops[pid].phot.get_required_spectral_range(
                    (zsub_lo, zsub_hi), 
                    cam=cam, filters=[filt], dlam=dlam
                )
                
                waves_c = bin_e2c(waves_e)

                owaves_e = waves_e * (1. + zsub_mid) / 1e4
                owaves = waves_c * (1. + zsub_mid) / 1e4

                _flux_ = np.zeros((okzsub.sum(), len(waves_c)))

                # Note that in this case we keep the fluxes in erg/s/Hz units 
                # since that's what our `get_photometry` routine assumes further below.
                for j, x in enumerate(waves_c):
                    band = waves_e[j], waves_e[j+1]
    
                    tmp = self.sim.pops[pid].get_lum(zsub_mid, x=x,
                        Mh=Mh[okzsub==1], units='Ang',
                        units_out='erg/s/hz', band=band)
                    
                    _flux_[:,j] = tmp 
                    
            ##
            # Line emission handled separately
            elif is_line_emission:
                _lumc_, _luml_ = self.sim.pops[pid].get_lum(zsub_mid, 
                    x=known_lines[channel.lower()],
                    Mh=Mh[okzsub==1], units='Ang',
                    units_out='erg/s/hz', separate_lines=True)
                
                _flux_ = _luml_

            # ...or tophat over some channel width
            else: 
                band = channel[0] * 1e4 / (1. + zsub_mid), \
                       channel[1] * 1e4 / (1. + zsub_mid)
                                    
                _flux_ = self.sim.pops[pid].get_lum(zsub_mid, x=None,
                    Mh=Mh[okzsub==1], units='Ang',
                    units_out='erg/s/hz', band=tuple(band))
                            
            ##
            # Add luminosity scatter here!
            sigma = self.sim.pops[pid].pf['pop_scatter_sfh']
            if sigma > 0:
                # One value for each halo
                lognoise = rng.normal(scale=sigma, size=_flux_.shape[0])

                if is_photometry:
                    _flux_ = _flux_ * np.exp(lognoise)[:,None]
                else:
                    _flux_ = _flux_ * np.exp(np.reshape(lognoise, _flux_.shape))
                    
            ##
            # Get geometric dilution factor
            d_corr = 1. / 4. / np.pi \
                / (np.interp(zsub_mid, self.tab_z, self.tab_dL) * cm_per_mpc)**2
            
            # Apply geometrical dilution, possibly do photometrization, then done
            if is_photometry:
                # Fluxes are in erg/s/Hz rest frame, hence (1+z) factor
                flux = _flux_ * d_corr

                _filt, _xfilt, _dxfilt, _mags_ = \
                    self.sim.pops[pid].phot.get_photometry(
                    flux, owaves, cam=cam, filters=[filt]
                    )
                           
                # Second dimension is number of filters, which is always one here.
                mags[okzsub==1] = _mags_[:,0].copy()
            elif is_line_emission:
                flux[okzsub==1] = _flux_ * d_corr
            else:
                # Fluxes are in erg/s/Ang [rest frame], hence (1+z)^-1 factor
                flux[okzsub==1] = _flux_ * d_corr

            # Move along
            zsub_lo += self.dz_max
        
        ##
        # Done with z sub-cycling

        ##
        # Make sure all galaxies are accounted for
        assert np.sum(found_gal) == found_gal.size

        if np.any(flux == 0) and is_intensity:
            print(f'! Found {sum(flux==0)} halos (out of {flux.size}) with zero flux.')
            # This can be OK for low-mass halos in models with really low SMHM,
            # basically we end up asking for luminosity off the low edge of
            # our lookup table.
            #print('hey', is_photometry, pid, Mh.shape, flux.shape, flux, zlim)
            smhm_0 = self.sim.pops[pid].get_smhm(z=zsub_mid, Mh=Mh[flux==0])

            # OK if these galaxies are outside our modeled range.
            out_of_bounds = np.logical_or(
                Mh[flux==0] * smhm_0 < 10**self.sim.pops[pid]._tab_lum_Ms.min(),
                Mh[flux==0] * smhm_0 > 10**self.sim.pops[pid]._tab_lum_Ms.max())

            print(f"! {sum(out_of_bounds==1)}/{sum(flux==0)} lie outside SED table bounds (pop={pid})")
            print(f"! In halo mass range: {Mh[flux==0].min():.2e}, {Mh[flux==0].max():.2e}")
            print(f"! In redshfit range: {red[flux==0].min():.4}, {red[flux==0].max():.4}")
            #print(np.sum(flux==0), out_of_bounds.shape, np.sum(out_of_bounds), smhm_0.shape, Mh[flux==0].shape)
            #print(self.sim.pops[pid]._tab_lum_Ms.min(), self.sim.pops[pid]._tab_lum_Ms.max())

            #min_0 = np.min(Mh[flux==0] * smhm_0)
            #max_0 = np.max(Mh[flux==0] * smhm_0)
            #print(np.log10(min_0), np.log10(max_0))
            
            
            #print('hey', smhm_0.size, Mh[flux==0].size)
            #print(np.log10(Mh[flux==0] * smhm_0)[np.logical_not(out_of_bounds)])
            #print(np.log10(Mh[flux==0])[np.logical_not(out_of_bounds)])

            #assert np.all(np.log10(Mh[flux==0] * smhm_0)[np.logical_not(out_of_bounds)] < 6), \
            #    f"Halos with zero flux in zlim={zlim}: Mh={np.log10(Mh[flux==0])[np.logical_not(out_of_bounds)]}, z={red[flux==0][np.logical_not(out_of_bounds)]}"
            
            flux[flux==0] = tiny_flux
            #assert np.all(out_of_bounds), \
            #    "Have some galaxies with zero flux that lie within SED lookup table bounds!"

        if is_photometry:
            return mags
        else:
            return flux

    def _get_size_catalog(self, zlim, logmlim, red, Mh, pid):
        """
        Return sizes and surface brightness profile info for a galaxy catalog.

        Parameters
        ----------
        zlim : tuple
            Redshift range in which to sum fluxes.
        red : np.ndarray
            Redshifts of galaxies in catalog.
        Mh : np.ndarray
            Halo masses [Msun] of galaxies in catalog.

        Returns
        -------
        A tuple containing the:
        - Half-light radii of galaxies (in arcseconds)
        - sersic indices
        - ellipcities
        - position angles

        """
        Ms = self.sim.pops[pid].get_smhm(z=red, Mh=Mh) * Mh
        Rkpc = self.pops[pid].get_size(z=red, Ms=Ms)

        # Much faster to interpolate from table than generate angle/pMpc
        # on the fly. Interpolant automatically used if provided R is 1
        arcsec_per_pmpc = np.array([60 * self.sim.cosm.get_angle_from_length_proper(
            zz, 1.
        ) for zz in red])
        
        R_sec = arcsec_per_pmpc * Rkpc * 1e-3

        zlo, zhi = zlim
        zall = self.get_redshift_layers(zlim=self.zlim)

        ##
        # Make sure `zlim` is in provided redshift layers.
        # This is mostly to prevent users from doing something they shouldn't.
        ilayer = np.argmin(np.abs(zlim[0] - zall[:,0]))

        seed_kw = self.get_seed_kwargs(ilayer, logmlim)

        # `R_sec` is the angular size of each galaxy in the model in arcsec.
        # Note: the size is defined as the stellar half-light radius.

        # Uniform for now.
        rng = np.random.default_rng(seed_kw['seed_profile'])

        # Sersic indices and position angles
        pop_s = 'sfg' if self.pops[pid].is_star_forming else 'qg'

        # First, identify redshift interval to use.
        zoptions = self.profile_info[f'{pop_s}_z']
        z1, z2 = np.array(zoptions).T

        # Make sure `iz` gets redshift within appropriate window
        iz = np.argmin(np.abs(zlo - z1))
        if zlo < z1[iz]:
            iz -= 1

        # If provided redshift is > max redshift in profile_info, just use
        # highest available redshift.
        if zlo > z2.max():
            iz = -1

        key = zoptions[iz]

        # Axis ratios first
        ba_loc, ba_scale = self.profile_info[f'{pop_s}_ba'][key]

        ba_trunc_lo = 0.1
        ba_trunc_hi = 1
        ba_t_lo = (ba_trunc_lo - ba_loc) / ba_scale
        ba_t_hi = (ba_trunc_hi - ba_loc) / ba_scale

        rv_ba = truncnorm(ba_t_lo, ba_t_hi, loc=ba_loc, scale=ba_scale)
        b_over_a = rv_ba.rvs(size=Rkpc.size, random_state=rng)

        # Now Sersic indices
        n_loc, n_scale = self.profile_info[f'{pop_s}_n'][key]

        n_trunc_lo = 0.2
        n_trunc_hi = 7
        n_t_lo = (n_trunc_lo - n_loc) / n_scale
        n_t_hi = (n_trunc_hi - n_loc) / n_scale

        rv_n = truncnorm(n_t_lo, n_t_hi, loc=n_loc, scale=n_scale)
        nsers = rv_n.rvs(size=Rkpc.size, random_state=rng)

        # Ellipticity = 1 - b/a
        ellip = 1 - b_over_a

        pa = rng.random(size=Rkpc.size) * 360

        return R_sec, nsers, ellip, pa

    def _get_postage_stamp_pix(self, R, psize):
        """
        Determine the pixel indices for a postage stamp image.

        Parameters
        ----------
        R : int, float
            Size of object in pixels.
        psize : int, float
            Size of postage stamp in units of `R`, which is probably a
            half-light radius or virial radius.

        Returns
        -------
        Essentially the results of a meshgrid call, with a third quantity
        that indicates the radius of the postage stamp in number of pixels.
        """

        if not hasattr(self, '_cache_pstamp_pix_'):
            self._cache_pstamp_pix_ = {}

        # Determine how big of a postage stamp image to make in
        # number of pixels (just scale R_eff by `psize`)
        # (Force to be odd)
        _r_ = np.ceil(psize * R)
        if _r_ % 2 == 0:
            _r_ += 1

        # Load from cache if possible. numpy's `meshgrid` can be slow.
        if _r_ in self._cache_pstamp_pix_:
            return self._cache_pstamp_pix_[_r_]

        # Pixel coordinates
        xy = np.arange(-_r_, _r_ + 1, 1, dtype=np.int64)
        xx, yy = np.meshgrid(xy, xy, indexing='ij')

        self._cache_pstamp_pix_[_r_] = xx, yy, _r_

        return xx, yy, _r_

    def _get_ihl_postage_stamp(self, _r_, Rarr, Rtab, Stab, iM):
        """
        Because the projected NFW profile is tabulated, we use this simple
        wrapper to first check if we've already interpolated to a postage
        stamp of size `_r_`

        Parameters
        ----------
        _r_ : int 
            Size of postage stamp (in pixels) in one dimension.
        Rarr : np.ndarray
            Radii at which we'll evaluate the IHL brightness.
        Rtab : np.ndarray
            Virial radii at which we have tabulated the surface brightness 
            profile for IHL (projected NFW).
        Stab : np.ndarray
            The tabulated surface brightness profile for IHL. Has dimensions of 
            (halos.tab_z, halos.tab_M, `Rtab`) natively, but we've already sliced
            in the first dimension so `Stab` is just (M, R).
        iM : int 
            Index for mass element for halo of interest.

        """
        if not hasattr(self, '_cache_ihl_pstamp_'):
            self._cache_ihl_pstamp_ = {}

        if (_r_, iM) in self._cache_ihl_pstamp_:
            return self._cache_ihl_pstamp_[(_r_, iM)]

        I = np.interp(np.log10(Rarr), np.log10(Rtab), Stab[iM,:])

        self._cache_ihl_pstamp_[(_r_, iM)] = I

        return I

    def _get_postage_stamp_slices(self, pstamp, buffer, i, j):
        nx, ny = pstamp.shape

        # OK, now we need to figure out how to slot this postage
        # stamp into the entire image. Mostly just tedium like
        # worrying about sources near the edge of the frame.

        # `i` and `j` refer to pixels in the full frame image
        # Here, we're figuring out the chunk of the full frame
        # into which we'll drop our postage stamp
        slcx = slice(max(i-(nx-1)//2, 0), i+(nx-1)//2 + 1)
        slcy = slice(max(j-(ny-1)//2, 0), j+(ny-1)//2 + 1)
        # i.e., this is where we're sticking the postage stamp
        # If we're unlucky and near the edge, we need to also
        # slice the `pstamp`.

        # If source spills off x-axis, adjust postage stamp
        # accordingly (i.e., remove a few columns)
        if (slcx.start == 0):
            xlo = abs(i-(nx-1)//2)
        else:
            xlo = 0
        if (slcx.stop > buffer.shape[0]):
            xhi = -(slcx.stop - buffer.shape[0])
        else:
            xhi = None

        if (slcy.start == 0):
            ylo = abs(j-(ny-1)//2)
        else:
            ylo = 0

        if (slcy.stop > buffer.shape[1]):
            yhi = -(slcy.stop - buffer.shape[1])
        else:
            yhi = None

        slcx2 = slice(xlo, xhi)
        slcy2 = slice(ylo, yhi)

        return slcx, slcy, slcx2, slcy2

    #@njit(parallel=True)
    def get_map(self, fov, pix, channel, logmlim, zlim, popid=0,
        include_galaxy_sizes=False, null_beyond_size=np.inf, size_cut=0.5, dlam=20.,
        use_pbar=True, verbose=False, wave_units='um',
        logmmin_sats=10, buffer=None, nthreads=None, batch_size=10,
        postage_stamp=5, **kwargs):
        """
        Get a map for a single channel, redshift layer, mass layer, and
        source population.

        .. note :: To get a 'full' map, containing contributions from multiple
            redshift and mass layers, and potentially populations, see the
            wrapper routine `generate_maps`.

        Parameters
        ----------
        fov : int, float
            Field of view (single dimension) in degrees.
        pix : int, float
            Pixel scale in arcseconds.
        channel : tuple, list, np.ndarray
            Edges of the spectral channel of interest [microns].
        zlim : tuple, list, np.ndarray
            Optional redshift range. If None, will include all objects in the
            catalog.
        postage_stamp : int, float
            If provided, and `include_galaxy_sizes==True`, this is the size of
            image (in units of R_eff) on which we'll create each galaxy's
            surface brightness profile, to then be slotted into the full image.

        Returns
        -------
        If `buffer` is None, will return a map in our internal erg/s/cm^2/Hz/sr. 
        If `buffer` is supplied, will increment that array, same units.
        Any conversion of units (using `map_units`) takes place *only* in the
        `generate_maps` routine.
        """

        pix_deg = pix / 3600.

        assert fov * 3600 / pix % 1 == 0, \
            "FOV must be integer number of pixels wide!"

        # In degrees
        if type(fov) in numeric_types:
            fov_2d = np.array([fov]*2)
        else:
            fov_2d = fov

        assert np.diff(fov_2d) == 0, "Only square FOVs allowed right now."

        zall = self.get_redshift_layers(zlim=self.zlim)

        ##
        # Make sure `zlim` is in provided redshift layers.
        # This is mostly to prevent users from doing something they shouldn't.
        #ilayer = np.argmin(np.abs(zlim[0] - zall[:,0]))

        #assert np.allclose(zlim, zall[ilayer])

        ilayer, mlayer = self._get_chunk_id(zlim, logmlim)

        self._logmmin_sats_run = logmmin_sats

        # Figure out the edges of the domain in RA and DEC (degrees)
        # Pixel coordinates
        ra_e, ra_c, dec_e, dec_c = self.get_pixels(fov, pix=pix)

        Npix = [ra_c.size, dec_c.size]

        # Unpack popid more [as of March 2025]
        # (id number in ARES, parent ID number [if satellite], name as str)
        pid, pid_par, pid_str = get_pop_info(popid)

        zlo, zhi = zlim
        zmid = np.mean([zlo, zhi])

        seed_kw = self.get_seed_kwargs(ilayer, logmlim)

        # Initialize empty map
        img = buffer

        ##
        # First, check for final catalogs (from `generate_cats`) with a layer
        # index from this realization, either in this channel (positions +
        # fluxes) or of halo mass (positions + Mh), so we don't need to
        # re-generate halos. Note: these are already restricted to the FoV
        # and z < zmax, and shifted by `self.fxy`. Satellites whose centrals
        # fall outside the FoV were removed by `generate_cats`, so we only
        # use the halo mass catalog for centrals (otherwise luminosity
        # draws would change).
        is_sat = self.sim.pops[pid].is_satellite_pop
        sats_ok = (not is_sat) or (getattr(self, 'seed_sats', None) is not None)

        flux = None
        Mh = None
        parents = None
        cat = None
        if sats_ok:
            cat = self._read_cat_layer_fields(fov, channel, popid, zlim,
                logmlim, wave_units=wave_units)
            if cat is not None:
                ra, dec, red, flux, flux_units = cat
                # Catalog in user's `cat_units`, convert back to internal cgs
                flux = flux / self.get_map_norm(flux_units)
                _mh = self.read_cat_layer(fov, 'mh', popid, zlim, logmlim,
                    wave_units=wave_units)
                if _mh is not None:
                    Mh = _mh[0]
                elif include_galaxy_sizes:
                    # Need Mh for sizes, fall back to halo catalog
                    cat = flux = None

        if (cat is None) and (not is_sat):
            cat = self._read_cat_layer_fields(fov, 'mh', popid, zlim,
                logmlim, wave_units=wave_units)
            if cat is not None:
                ra, dec, red, Mh, _ = cat

        if cat is None:
            # Run fresh if we didn't find anything
            ra, dec, red, Mh, parents = self.get_catalog_halos(
                zlim=(zlo, zhi), logmlim=logmlim, popid=popid, verbose=verbose,
                satellites=is_sat,
                logmmin_sats=logmmin_sats, layer_id=(ilayer, mlayer), fov=fov)

            # Could be empty layers for very massive halos and/or early times.
            if ra is None:
                return

            # Correct for field position. Always (0,0) for log-normal boxes,
            # may not be for halo catalogs from sims.
            ra -= self.fxy[0]
            dec -= self.fxy[1]
        
        # Could be empty layers for very massive halos and/or early times.
        if len(ra) == 0:
            return


        ##
        # Figure out which bin each galaxy is in.
        # Slightly faster than np.digitize
        ra_bin = np.searchsorted(ra_e, ra, side='right')
        dec_bin = np.searchsorted(dec_e, dec, side='right')
        mask_ra = np.logical_or(ra_bin == 0, ra_bin == Npix[0]+1)
        mask_de = np.logical_or(dec_bin == 0, dec_bin == Npix[1]+1)
        ra_ind = ra_bin - 1
        de_ind = dec_bin - 1

        # Mask out galaxies that aren't in our desired image plane.
        okp = np.logical_not(np.logical_or(mask_ra, mask_de))

        # Filter out galaxies outside specified redshift range.
        # [usually don't do this within layer, but hey, functionality there]
        # Also apply z < zmax, as in `generate_cats`, since the last layer
        # can extend beyond zmax (maps and catalogs then agree).
        if zlim is not None:
            okz = np.logical_and(red >= zlo, red < min(zhi, self.zlim[1]))
        else:
            okz = red < self.zlim[1]
        
        ok = np.logical_and(okp, okz)

        # May have empty layers, e.g., very massive halos and/or very
        # high redshifts.
        if not np.any(ok):
            return

        ##
        # Isolate OK entries.
        ra = ra[ok==1]
        dec = dec[ok==1]
        red = red[ok==1]
        ra_ind = ra_ind[ok==1]
        de_ind = de_ind[ok==1]
        if Mh is not None:
            Mh = Mh[ok==1]
        if flux is not None:
            flux = flux[ok==1]

        # Need to filter `parents` also
        if parents is not None:
            parents = parents[ok==1]
        
        # Shape of (ra, dec, red) is just (Ngalaxies)
        # Get flux from each object. Units = erg/s/cm^2/Hz.
        if flux is None:
            flux = self._get_flux_catalog((zlo, zhi), logmlim, red, Mh, channel, 
                pid, seed=seed_kw['seed_lum'])

        ##
        # Need some extra info to do more sophisticated modeling...
        ##
        arcmin_per_cmpc = self.sim.cosm.get_angle_from_length_comoving(zmid, 1)

        resolved_sources = False

        # Extended emission from IHL
        if self.sim.pops[pid].is_diffuse and include_galaxy_sizes:
            resolved_sources = True

            # Radii that we've tabulated the surface brightness over
            Rall = self.sim.pops[0].halos.tab_R_nfw
            # Virial radii for each halo at this redshift
            Rvir = self.sim.pops[0].halos.get_Rvir(zmid, Mh) / 1e3 # kpc->Mpc
            # Redshift index for slicing surface brightness table
            _iz = np.argmin(np.abs(zmid - self.sim.pops[pid].halos.tab_z))

            # Remaining dimensions (Mh [like halos.tab_M], `Rall`)
            Sall = self.sim.pops[pid].halos.tab_Sigma_nfw[_iz,:,:]
            Mall = self.sim.pops[pid].halos.tab_M

            # Virial radii of all sources in units of pixels
            R_pix = R_X = Rvir * arcmin_per_cmpc * 60 / pix

            # Pixel coordinates in RA and DEC
            if postage_stamp is None:
                rr, dd = np.meshgrid(ra_c / (arcmin_per_cmpc / 60),
                                dec_c / (arcmin_per_cmpc / 60),
                                indexing='ij')

        elif include_galaxy_sizes:  
            resolved_sources = True

            assert self.profile_info is not None, \
                "Must supply `profile_info` at initialization!"

            R_sec, nsers, ellip, pa = self._get_size_catalog(zlim, logmlim,
                red, Mh, pid)

            Rvir = self.sim.pops[0].halos.get_Rvir(zmid, Mh) / 1e3 # kpc->Mpc

            ##
            # Next, impose effective stopping criterion in size where we
            # stop painting on Sersic profiles and just dump all photons
            # in a single pixel.
            #

            # Will paint anything with a half-light radius greater than a pixel
            if size_cut == 0.5:
                R_X = R_sec
            # General option: paint anything with size, defined as the
            # radius containing `size_cut` fraction of the light, that
            # exceeds a pixel.
            elif size_cut == 1:
                R_X = np.inf # ensures detailed model for every galaxy
            else:
                # e.g., if size_cut == 0.9, we'll find the radius containing
                # 90% of the light for a given galaxy, and if that radius is
                # bigger than a pixel, we'll model its profile.
                rcut = [self.sim.pops[pid].get_sersic_r_containing_lightfrac(
                    size_cut, nsers[h]) for h in range(R_sec.size)]

                # `rcut` is in units of the half-light radius, so we need
                # to multiply by `R_sec` to obtain the size in arcseconds.
                R_X = np.array(rmax) * R_sec

            ##
            # R_X here is still in arcseconds, will get converted to pixels
            # below.

            # Size in degrees
            R_deg = R_sec / 3600.
            # Size in pixels (`pix_deg` is the pixel scale in degrees)
            R_pix = R_deg / pix_deg

            # R_X is the threshold size of an object we'll model in detail.
            # Units: pixels. (converting from arcseconds computed above)
            R_X /= (3600 * pix_deg)

            # All in degrees
            x0, y0 = ra, dec
            a, b = R_deg, R_deg

            # Pixel coordinates in RA and DEC
            if postage_stamp is None:
                rr, dd = np.meshgrid(ra_c / pix_deg, dec_c / pix_deg,
                    indexing='ij')

            ##
            # Shorthand for later
            x_0 = ra / pix_deg
            y_0 = dec / pix_deg
            theta = pa * np.pi / 180.

            b_n = gammaincinv(2. * nsers, 0.5)
            a, b = R_pix, (1 - ellip) * R_pix
            cos_theta, sin_theta = np.cos(theta), np.sin(theta)
            #

        ##
        # Accelerated approach if not doing resolved sources
        if (not resolved_sources):
            _flux_ = None
            _img_, _xe_, _ye_ = np.histogram2d(ra, dec, 
                bins=(ra_e, dec_e), weights=flux)

            # Recall that `img` is a buffer to be incremented
            img += _img_
        else:

            ##
            # Actually sum fluxes from all objects in image plane.
            for h in range(ra.size):
    
                # Where this galaxy lives in pixel coordinates
                i, j = ra_ind[h], de_ind[h]
    
                # Grab the flux
                _flux_ = flux[h]
    
                # HERE: account for fact that galaxies aren't point sources.
                # [optional]
                if self.sim.pops[pid].is_diffuse and include_galaxy_sizes \
                    and (R_X[h] >= 1):

                    # Interpolate between tabulated solutions.
                    iM = np.argmin(np.abs(Mh[h] - Mall))

                    # Get setup to 'drop' IHL postage stamp into full image
                    if postage_stamp is not None:
                        # Pixel coordinates for postage stamp image of linear dimension
                        # `postage_stamp` * Rvir
                        xx, yy, _r_ = self._get_postage_stamp_pix(R_pix[h], postage_stamp)

                        # Need an array of radii (wrt central halo position) at 
                        # which to evaluate IHL surface brightness.
                        # This is in pixels (through xx and yy) so then we 
                        # convert to cMpc before interpolating.
                        Rarr = np.sqrt(xx**2 + yy**2) * (pix / 60.) \
                            / arcmin_per_cmpc

                        # Generate the surface brightness profile of IHL 
                        # for this object.
                        I = self._get_ihl_postage_stamp(_r_, Rarr, Rall, Sall, iM)
    
                        # OK, now need to drop into full image. These are the 
                        # array slices needed to do so.
                        slcx, slcy, slcx2, slcy2 = \
                            self._get_postage_stamp_slices(I, img, i, j)
                    # Brute force solution where we evaluate the surface brightness 
                    # on the full image.
                    else:
                        # Image of distances from halo center
                        r0 = ra_c[i] / (arcmin_per_cmpc / 60.)
                        d0 = dec_c[j] / (arcmin_per_cmpc / 60.)
                        Rarr = np.sqrt((rr - r0)**2 + (dd - d0)**2)
    
                        # In Msun/cMpc^3
                        I = np.interp(np.log10(Rarr), np.log10(Rall), Sall[iM,:])
    
                    # Optional: hard cut at large radius.
                    # Recall that both `Rarr` and `Rvir` are in cMpc.
                    I[Rarr >= null_beyond_size * Rvir[h]] = 0
    
                    tot = I.sum()

                    ##
                    # Do some debugging
                    I_norm = I[slcx2,slcy2] \
                            / I[slcx2,slcy2].sum()
                    to_add = _flux_ * I[slcx2,slcy2] \
                            / I[slcx2,slcy2].sum()

                    if postage_stamp is not None:
                        img[slcx,slcy] += _flux_ * I[slcx2,slcy2] \
                            / I[slcx2,slcy2].sum()
                    elif tot == 0:
                        img[i,j] += _flux_
                    else:
                        img[:,:] += _flux_ * I / tot
    
                elif include_galaxy_sizes and (R_X[h] >= 1):
    
                    if postage_stamp is not None:
    
                        xx, yy, _r_ = self._get_postage_stamp_pix(R_pix[h], postage_stamp)
    
                        # This is in pixels, need to convert to cMpc before
                        # interpolating
                        Rarr = np.sqrt(xx**2 + yy**2) * (pix / 60.) \
                            / arcmin_per_cmpc
    
                        # Put galaxies at the center of the postage stamp, hence
                        # no (xx - x_0) factors, just xx
                        x_maj = xx * cos_theta[h] + yy * sin_theta[h]
                        x_min = -xx * sin_theta[h] + yy * cos_theta[h]
                        #z = np.sqrt((x_maj / a) ** 2 + (x_min / b) ** 2)
                        zsq = (x_maj / a[h])**2 + (x_min / b[h])**2
    
                        # Fractional contribution to total flux
                        pstamp = np.exp(-b_n[h] * (zsq**(1. / nsers[h] / 2.) - 1))
    
                        slcx, slcy, slcx2, slcy2 = \
                            self._get_postage_stamp_slices(pstamp, img, i, j)
    
                        I = pstamp
    
                    else:
                        Rarr = np.sqrt((rr - x_0[h])**2 + (dd - y_0[h])**2)
    
                        x_maj =  (rr - x_0[h]) * cos_theta[h] \
                              + (dd - y_0[h]) * sin_theta[h]
                        x_min = -(rr - x_0[h]) * sin_theta[h] \
                              + (dd - y_0[h]) * cos_theta[h]
                        #z = np.sqrt((x_maj / a) ** 2 + (x_min / b) ** 2)
                        zsq = (x_maj / a[h])**2 + (x_min / b[h])**2
    
                        # Fractional contribution to total flux
                        I = np.exp(-b_n[h] * (zsq**(1. / nsers[h] / 2.) - 1))
    
                    # Optional: hard cut at large radius.
                    I[Rarr >= null_beyond_size * Rvir[h]] = 0
    
                    # Get total flux
                    tot = I.sum()
    
                    if postage_stamp is not None:
                        img[slcx,slcy] += _flux_ * pstamp[slcx2,slcy2] \
                            / pstamp[slcx2,slcy2].sum()
                    elif tot == 0 or R_X[h] < 1:
                        img[i,j] += _flux_
                    else:
                        img[:,:] += _flux_ * I / tot
    
                ##
                # Otherwise just add flux to single pixel
                else:
                    img[i,j] += _flux_
    
        ##
        # Clear out some memory sheesh
        del flux, _flux_, ra, dec, red, Mh, ok, okp, okz, ra_ind, de_ind, \
            mask_ra, mask_de
        if self.mem_concious:
            gc.collect()

    def get_output_dir(self, fov, zlim, logmlim=None, force_chunk=False):
        fn = f"{self.base_dir}/fov_{fov:.1f}"
        fn += f"/box_{self.Lbox:.0f}/dim_{self.dims:.0f}"
        fn += f"/{self.model_name}"
        fn += f"/zmin_{self.zmin:.3f}"

        # Need directory for zmax, logmlim range
        final = (zlim[0] == self.zlim[0]) and (zlim[1] == self.zlim[1])

        # [new] Check if this redshift range spans more than one layer.
        # BUT: don't count if final=True, since the definition of final
        # is 100% of the layers
        all_zchunks = self.get_redshift_layers(self.zlim)
        ilo = np.argmin(np.abs(zlim[0] - all_zchunks[:,0]))
        ihi = np.argmin(np.abs(zlim[1] - all_zchunks[:,1]))
        is_chunk = (force_chunk or (ihi > ilo)) and (not final)

        #
        if final or is_chunk:
            fn += f"/zmax_{self.zlim[1]:.3f}"
            if logmlim is not None:
                fn += f"/m_{logmlim[0]:.2f}_{logmlim[1]:.2f}"
        else:
            fn += f'/checkpoints/z_{zlim[0]:.3f}_{zlim[1]:.3f}'
            if logmlim is not None:
                fn += f'/m_{logmlim[0]:.2f}_{logmlim[1]:.2f}'

        #
        if is_chunk:
            fn += f'/z_{zlim[0]:.3f}_{zlim[1]:.3f}'

        # Everything should exist up to the m_??.??_??.?? subdirectory
        if not os.path.exists(fn):
            path = Path(fn)
            path.mkdir(parents=True)

        return fn

    def get_map_fn(self, fov, pix, channel, popid, logmlim=None, zlim=None,
        fmt='fits', wave_units='um', force_chunk=False, suffix=None,
        include_galaxy_sizes=False):
        """
        Return filename expected for map with given properties.
        """

        save_dir = self.get_output_dir(fov=fov, 
            zlim=zlim, logmlim=logmlim, force_chunk=force_chunk)

        pid, pid_parent, pid_str = get_pop_info(popid)

        fn = f'{save_dir}/map_pix_{pix:.1f}_{channel[0]:.3f}_{channel[1]:.3f}_{wave_units}_pop_{pid_str}'

        if include_galaxy_sizes:
            if popid in [4, '4']:
                fn += '_prof_nfw'
            else:
                fn += '_prof_sers'
        else:
            fn += '_prof_delt'

        if suffix is not None:
            fn += f'_{suffix}'

        return fn + '.' + fmt

    def get_cat_fn(self, fov, channel, popid, logmlim=None, zlim=None,
        fmt='fits', wave_units='um', suffix=None):
        """
        Return filename expected for catalog with given properties.
        """

        save_dir = self.get_output_dir(fov=fov, 
            zlim=zlim, logmlim=logmlim)

        pid, pid_parent, pid_str = get_pop_info(popid)

        if type(channel) in [tuple, list, np.ndarray]:
            fn = f'{save_dir}/cat_{channel[0]:.3f}_{channel[1]:.3f}_{wave_units}_pop_{pid_str}'
        else:
            fn = f'{save_dir}/cat_{channel}_pop_{pid_str}'

        if suffix is not None:
            fn += f'_{suffix}'

        return fn + '.' + fmt

    def get_README(self, fov, zlim=None, logmlim=None,
        is_map=True, verbose=False):
        """

        """

        assert is_map

        base_dir = self.get_output_dir(fov, zlim=zlim, logmlim=logmlim)

        hdr = "#" * 78
        hdr += '\n# README\n'
        hdr += "#" * 78
        hdr +=  "\n# This is an automatically-generated file! \n"
        hdr += "# It contains some basic metadata for maps once they are available.\n"
        hdr += "# Note: all wavelengths here are in microns.\n"
        hdr += "#" * 78
        hdr += "\n"
        hdr += "# channel name; central wavelength; "
        hdr += "channel lower edge; channel upper edge; "
        hdr += "population ID; filename \n"

        ##
        # Write
        if not os.path.exists(f"{base_dir}/README"):
            with open(f'{base_dir}/README', 'w') as f:
                f.write(hdr)

            if verbose:
                print(f"# Wrote to {base_dir}/README")

        return hdr

    def get_lc_grid(self, fov, pix, coordinates='comoving'):
        """
        This returns a tuple of arrays whose values correspond to grid points 
        of our lightcone, both in the transverse direction and along the line 
        of sight. Voxel edges and centers are provided. 

        Parameters
        ----------
        fov : int, float 
            Field of view [deg]
        pix : int, float 
            Pixel scale [arcsec]
        coordinates : str
            Either 'comoving' or 'angular'.
        
        We provide grids both in cMpc/h and redshift, e.g.:

        >>> xgrids, ygrids, zgrids = self.get_lc_grid(fov, pix)
        >>> d_e, d_c, z_e, z_c = zgrids
        >>> x_e, x_c = xgrids
        >>> y_e, y_c = ygridsf

        That is all.
        """

        # Determine LoS grid in cMpc / h
        # First, convert redshift bounds of lightcone to co-moving distance
        Lmin = self.sim.cosm.get_dist_los_comoving(0, self.zlim[0]) \
                * self.sim.cosm.h70 / cm_per_mpc
        Lmax = self.sim.cosm.get_dist_los_comoving(0, self.zlim[-1]) \
            * self.sim.cosm.h70 / cm_per_mpc
        # LoS resolution is just our grid scale
        Lpix = self.Lbox / float(self.dims)

        # Use these numbers to construct array of grid points.
        # These are cMpc / h
        Larr_e = np.arange(Lmin, Lmax+Lpix, Lpix)
        Larr_c = Larr_e[0:-1] + 0.5 * Lpix

        # Interpolate using comoving radial distance lookup table
        # to get corresponding redshift bins.
        zarr_e = np.interp(Larr_e / self.sim.cosm.h70, 
            self.sim.cosm._tab_dist_los_co / cm_per_mpc, self.sim.cosm.tab_z)
        zarr_c = np.interp(Larr_c / self.sim.cosm.h70, 
            self.sim.cosm._tab_dist_los_co / cm_per_mpc, self.sim.cosm.tab_z)

        # Also keep track of (x, y) coordinates in cMpc / h
        x_e = y_e = np.arange(-self.Lbox / 2., (self.Lbox + Lpix) / 2., Lpix)
        x_c = y_c = x_e[0:-1] + Lpix / 2.

        # If we just wanted comoving coordinates, we're done.
        if coordinates == 'comoving':
            return (x_e, x_c), (y_e, y_c), (Larr_e, Larr_c, zarr_e, zarr_c)
        # Otherwise, we have some more work to do.
        elif coordinates == 'angular':
            ra_e, ra_c, dec_e, dec_c = self.get_pixels(fov, pix=pix)

            xarr_c_ang = np.zeros((zarr_c.size, ra_c.size))
            yarr_c_ang = np.zeros((zarr_c.size, dec_c.size))
            arcmin_per_cmpc = np.array([
                self.sim.cosm.get_angle_from_length_comoving(zz, 1) \
                    for zz in zarr_c])
            deg_per_cmpc = arcmin_per_cmpc / 60.

            for i, _z_ in enumerate(zarr_c):
                xarr_c_ang[i] = (ra_c / deg_per_cmpc[i]) * self.sim.cosm.h70
                yarr_c_ang[i] = (dec_c / deg_per_cmpc[i]) * self.sim.cosm.h70

            return xarr_c_ang, yarr_c_ang, (Larr_e, Larr_c, zarr_e, zarr_c)
        else:
            raise NotImplementedError('help')

    def generate_lightcone(self, fov, pix=None, coordinates='comoving',
        field='density', interp_method='linear', logmlim=None, clobber=False,
        use_pbar=1, nthreads=1):
        """
        Generate a lightcone. So far, the only option is a density lightcone 
        but we could generalize this in the future.

        .. note :: We're saving the fractional overdensity, delta, and so 
            values span the domain (-1, inf).

        Parameters
        ----------
        fov : int, float 
            Field of view, linear dimension [degrees].
        pix : int, float
            Pixel scale [arcseconds].
            Only required for coordinates='angular'.
        field : str
            Field of interest. Default is 'density' (assumed to be fractional 
            overdensity, delta). Other options forthcoming.
        interp_method : str 
            Will be passed to RegularGridInterpolator, and so should be 
            'linear', 'sliner', 'quadratic', 'cubic', etc.

        """

        zlayers = self.get_redshift_layers(zlim=self.zlim)
        zmid = zlayers.mean(axis=1)

        xgrids, ygrids, zgrids = self.get_lc_grid(fov, pix, 'comoving')

        # d's are cMpc / h, z's are redshifts
        (d_e, d_c, z_e, z_c) = zgrids 

        # For final outputs. 
        final_dir = self.get_output_dir(fov=fov, zlim=self.zlim,
            logmlim=None)
        
        ##
        # Save to hdf5 file.
        if coordinates == 'comoving':
            fn = f"{final_dir}/lcone_{field}_{coordinates}_coords.hdf5"
        else:
            fn = f"{final_dir}/lcone_{field}_{coordinates}_coords_pix_{pix:.1f}.hdf5"

        if field.startswith('halo'):
            fn = fn.replace(field, f"{field}_m_{logmlim[0]:.2f}_{logmlim[1]:.2f}")

        # Try to load pre-existing file         
        if os.path.exists(fn) and (not clobber):
            with h5py.File(fn, 'r') as f:
                x_e = np.array(f[('x_e')])
                x_c = np.array(f[('x_c')])
                y_e = np.array(f[('y_e')])
                y_c = np.array(f[('y_c')])
                d_e = np.array(f[('d_e')])
                d_c = np.array(f[('d_c')])
                z_e = np.array(f[('z_e')])
                z_c = np.array(f[('z_c')])
                xgrids = x_e, x_c
                ygrids = y_e, y_c
                zgrids = d_e, d_c, z_e, z_c 
                lc = np.array(f[('lc')])

            if self.verbose:
                (f"* Loaded lightcone from {fn}.")

            return xgrids, ygrids, zgrids, lc
        
        elif self.verbose:
            print(f"* Will save lightcone to {fn}.")


        ##
        # Always need to first setup lightcone on normal grid
        #lc = np.zeros((self.dims, self.dims, self.dims * len(zmid)))
        lc = np.zeros((self.dims, self.dims, len(z_c)))
        for i, layer in enumerate(zlayers):
            
            # Note that the random seed for the density box only 
            # depends on `i` but we pass logmlim (10, 15) and popid here 
            # just to avoid breaking stuff.
            #seed_kwargs = self.get_seed_kwargs(i, (10, 15), 0)

            ss_rng = self._get_rng_for_chunk(self.seed_rho, zlim=i)
            ss_rho, rng_rho = ss_rng

            int_seed = int(ss_rho.generate_state(1)[0])

            delta = self.get_density_field(z=zmid[i], ssrng=ss_rng)
            
            if field == 'density':
                rho = delta
            
            elif field.startswith('halo'):
                
                # Get mean halo abundance in #/cMpc^3 [note: this is *not* (cMpc/h)^-3]
                nbar, mbar = self.get_mean_halo_density(zmid[i], zlayers[i],
                    mmin=10**logmlim[0], mmax=10**logmlim[1])
                
                # If self.lightcone_corr == True, `nbar` and `mbar` will 
                # both be arrays of the same shape as `delta` already.
                # Doesn't matter for what follows, just FYI.

                # Redundant with some of the bias_method stuff...
                assert self.bias_model == 0
                #ntot = nbar * (self.Lbox / self.sim.cosm.h70)**3

                # Expected number of halos in each cell, just scaling mean number
                # (over whole box) by 1+delta and voxel volume
                if field.startswith('halo_num'):
                    rho = nbar * (self.dx / self.sim.cosm.h70)**3 * (1. + delta)
                # Expected halo mass density
                elif field == 'halo_mass':
                    rho = mbar * (self.dx / self.sim.cosm.h70)**3 * (1. + delta)
                else:
                    raise NotImplemented('help')
            else:
                raise NotImplemented('help')
            
            ##
            # As of early 2026 we allow users to truncate the z range rather than
            # always including an integer number of co-eval cubes along the LoS.
            # So, we have to be a little careful on the last slice.
            if i < len(zlayers) - 1:
                lc[:,:,self.dims*i:self.dims*(i+1)] = rho.copy()
            else:
                nlos = lc.shape[-1] - self.dims*i
                lc[:,:,self.dims*i:] = rho[:,:,0:nlos].copy()


        ##
        # Re-gridding starts here.
        if coordinates == 'comoving':
            pass
        elif coordinates == 'angular':

            xgrids_a, ygrids_a, zgrids_a = self.get_lc_grid(fov, pix, 'angular')

            x_e, x_c = xgrids
            y_e, y_c = ygrids
            xarr_c_ang = xgrids_a
            yarr_c_ang = ygrids_a

            ra_e, ra_c, dec_e, dec_c = self.get_pixels(fov, pix)

            # Progress bar
            pb = ProgressBar(z_c.size,
                name=f"lightcone ({self.zlim[0]:.2f} <= z < {self.zlim[1]:.2f})",                
                use=use_pbar and nthreads == 1)
            pb.start()

            def run_single_z_slc(run_info):
                (i, return_result) = run_info

                fn_chk = f"{fn.replace('.hdf5', '_checkpts')}/zslc_{str(i).zfill(5)}.hdf5"

                if os.path.exists(fn_chk):

                    if return_result:
                        with h5py.File(fn_chk) as f:
                            out = np.array(f[('img')])
                        return out
                    else:
                        return

                interp = RegularGridInterpolator((x_c, y_c), 
                    np.log10(1+lc[:,:,i]), method=interp_method,
                    bounds_error=False)
            
                # At each redshift, we have slightly different mapping from angle 
                # to comoving scale.
                xg, yg = np.meshgrid(xarr_c_ang[i], yarr_c_ang[i], indexing='ij')
                new_f = 10**interp(np.array([xg.ravel(), yg.ravel()]).T) - 1.
                
                out = new_f.reshape(xg.shape, order='C')

                with h5py.File(fn_chk, 'w') as f:
                    f.create_dataset('img', data=out)

                # If nthreads == 1 we have the progressbar            
                if nthreads > 1:
                    print(f"! Wrote {fn_chk}")
            
                if return_result:
                    with h5py.File(fn_chk) as f:
                        out = np.array(f[('img')])
                    return out
                else:
                    return

                # Slower approach for sanity check
                #for j, xx in enumerate(xarr_c_ang[i]):
                #    for k, yy in enumerate(yarr_c_ang[i]):
                #        lc_a[j,k,i] = 10**interp((xx, yy)) - 1.


            t1 = time.time()

            if not os.path.exists(fn.replace('.hdf5', "_checkpts")):
                os.mkdir(fn.replace('.hdf5', "_checkpts"))
                    
            ##
            # Actually run, possibly over nthreads
            if (nthreads > 1):
                p = multiprocess.Pool(nthreads)
                run_info = [(i, False) for i in range(len(z_c))]

                print(f"! Running {z_c.size} z slices with {nthreads} threads...")
                p.map(run_single_z_slc, run_info)

            else:
                for i, _z_ in enumerate(z_c):
                    run_single_z_slc((i, False))
                    pb.update(i)


            pb.finish()

            t2 = time.time()

            print(f"! Done with lightcone in {(t2-t1) / 60.:.2} minutes.")

            # Stitch together result
            lc_a = np.zeros((ra_c.size, dec_c.size, z_c.size))
            run_info = [(i, True) for i in range(len(z_c))]    

            for i, _z_ in enumerate(z_c):
                lc_a[:,:,i] = run_single_z_slc((i, True))
        
            xgrids = (ra_e, ra_c)
            ygrids = (dec_e, dec_c)
            zgrids = zgrids_a
            lc = lc_a
                
        else:
            raise NotImplementedError('help')
        
        ##
        # Save and return 
        with h5py.File(fn, 'w') as f:
            f.create_dataset('x_e', data=xgrids[0])
            f.create_dataset('x_c', data=xgrids[1])
            f.create_dataset('y_e', data=ygrids[0])
            f.create_dataset('y_c', data=ygrids[1])
            f.create_dataset('d_e', data=zgrids[0])
            f.create_dataset('d_c', data=zgrids[1])
            f.create_dataset('z_e', data=zgrids[2])
            f.create_dataset('z_c', data=zgrids[3])
            f.create_dataset('lc', data=lc)
            f.create_dataset('rho_0', data=self.sim.cosm.mean_density0)

        print(f"* Wrote {fn}.")

        return xgrids, ygrids, zgrids, lc
        
    def _filter_by_fov(self, ok):
        """

        """

        # Pairs of (index before filtering, index after filtering) for
        # all entries with ok == True.
        ids = np.flatnonzero(ok).astype(np.int64)
        if ids.size == 0:
            return np.array([], dtype=np.int64)

        return np.stack([ids, np.arange(ids.size, dtype=np.int64)], axis=1)
 
    def _refresh_sat_ids(self, ids_in, ids_out, parents_in):
        """
        Initially we record the parent ID of satellites as the index of the
        parent in a particular layer BEFORE any FoV filtering. After filtering,
        we must adjust the indices accordingly. This routine figures out the
        mapping between indices before and after FoV filtering.

        Parameters
        ----------
        ids_in : np.ndarray
            Indices of central halos BEFORE filtering on FoV.
        ids_out : np.ndarray
            Final indices of central halos.
        parents_in : np.ndarray
            Indices corresponding to parent ID of each satellite BEFORE
            the FoV filter.

        Returns
        -------
        Tuple containing: (new parent IDs AFTER FoV filter, mask indicating which
        centrals in original catalog were filtered out by FoV cut). Note that
        the length of these two arrays will be different anytime some > 0
        number of halos are filtered out by the FoV cut.
        """

        parents_in = np.asarray(parents_in, dtype=np.int64)
        ids_in = np.asarray(ids_in, dtype=np.int64)
        if parents_in.size == 0:
            return np.array([], dtype=np.int64), np.array([], dtype=int)
 
        # Lookup table: original central index -> new index (-1 if the
        # central was filtered out by the FoV cut).
        n = max(parents_in.max(), ids_in.max() if ids_in.size else -1) + 1
        new_index = np.full(n, -1, dtype=np.int64)
        new_index[ids_in] = ids_out
 
        p = new_index[parents_in]
        cen_ok = (p >= 0).astype(int)

        return p[cen_ok == 1], cen_ok

    def generate_cats(self, fov, channels, logmlim, dlogm=1, zlim=None,
        dlam=20, path='.', channel_names=None,
        suffix=None, fmt='fits', hdr={}, wave_units='um',
        cat_units='uJy', keep_layers=False, logmmin_sats=10,
        include_pops=[0], clobber=False, verbose=False, dryrun=False,
        use_pbar=True):
        """
        Generate galaxy catalogs.

        Parameters
        ----------
        fov : int, float
            Field of view (single dimension) in degrees, so total area is
            FOV^2/deg^2.
        keep_layers : bool
            DEPRECATED. Previously saved a catalog for each (z, M) layer in
            the `checkpoints` subdirectory, and would resume from them. Final
            catalogs now carry a per-layer index instead, see
            `read_cat_layer` to access the entries of individual layers.
        """

        if keep_layers:
            warnings.warn("`keep_layers` is deprecated for `generate_cats` "
                "and will be removed: per-layer catalogs are no longer "
                "written or read. Use `read_cat_layer` to access individual "
                "(z, M) layers of the final catalogs.", DeprecationWarning,
                stacklevel=2)

        # This attribute is only used internally during a run
        # to figure out an appropriate random number sequence.
        self._logmlim_run = logmlim
        self._dlogm_run = dlogm
        self._logmmin_sats_run = logmmin_sats

        # Create root directory if it doesn't already exist.
        self.build_directory_structure(fov, dryrun=False)

        # Create root directory if it doesn't already exist.
        base_dir = self.get_output_dir(fov, zlim=self.zlim, logmlim=logmlim)

        # At least save halo mass since we get it for free.
        if (channels is None):
            channels = ['Mh']
            # Override cat_units
            cat_units = 'Msun'

        if channel_names is None:
            channel_names = channels

        ##
        # Write a README file that says what all the final products are
        #README = self.get_README(fov=fov, pix=pix, channels=channels,
        #    zlim=zlim, logmlim=logmlim, path=path, fmt=fmt,
        #    channel_names=channel_names,
        #    suffix=suffix, save=True, is_map=False, verbose=verbose)

        if zlim is None:
            zlim = self.zlim

        zlayers = self.get_redshift_layers(self.zlim)
        zcent, ze, Re = self.get_domain_info(self.zlim)
        mlayers = self.get_mass_layers(logmlim, dlogm)

        # Work through layers with (z, M) outermost and populations and
        # channels innermost, so each layer's halos (and the centrals that
        # satellite populations are built on) are re-used right away rather
        # than after a full sweep over all layers. Caching then only needs
        # to hold one layer's halos (see `cache_max_gb`).
        all_layers = self.get_layers(channels, logmlim, dlogm=dlogm,
            include_pops=include_pops, channel_names=channel_names,
            layer_outer=True, with_channel_index=True)

        # Progress bar
        pb = ProgressBar(len(all_layers),
            name="cat(Mh>={:.1f}, Mh<{:.1f}, z>={:.3f}, z<{:.3f})".format(
                logmlim[0], logmlim[1], zlim[0], zlim[1]),
            use=use_pbar)
        pb.start()

        ##
        # Start doing work.
        ct = 0

        Nlayers = len(zlayers) * len(mlayers)

        # The `tracker` keeps track of the number of central halos per
        # layer of work. This is because we use indices to keep track of 
        # the parents of satellites, so from one iteration to the next we 
        # need a running tally to get our indices right.
        # For example, tracker[0,1,2] contains the number of star-forming
        # centrals (0) in the second redshift chunk (1) and third mass 
        # chunk (3).
        tracker = {}
        tracker_flat = {}
        for popid in include_pops:
            pid, pid_par, pid_str = get_pop_info(popid)
            if pid_str not in tracker:
                tracker[pid_str] = np.zeros((len(zlayers), len(mlayers)), dtype=np.int64)
                tracker_flat[pid_str] = [None] * Nlayers
                tracker_flat[pid_str][0] = 0


        # Accumulate results for all populations and channels as we go,
        # and write the final catalogs at the end. Positions (and the
        # per-layer index) are the same for every channel of a population,
        # so we keep one copy per population, and channel data per
        # (population, channel). Each entry is a list of per-layer arrays.
        pos = {}
        dat = {}
        for popid in include_pops:
            pid_str = get_pop_info(popid)[2]
            # Per-layer index for final catalogs: one entry per (z, M) layer
            # giving the first row and number of rows in the final catalog.
            pos[pid_str] = {'ra': [], 'dec': [], 'red': [], 'nrow': 0,
                'layer_index': []}
            for ichan in range(len(channels)):
                dat[(pid_str, ichan)] = []

        run_sig = self._get_run_signature()
        for h, layer in enumerate(all_layers):  

            # Unpack info about this layer
            popid, channel, chname, zlayer, mlayer, ichan = layer

            # Need channel in microns for internal routines
            chan_mic = self.convert_chan_to_micron(channel, wave_units)

            # Just used for file naming
            field_names = ['ra', 'dec', 'z', 
                channel.lower() if isinstance(channel, str) else channel]
            field_units = ['deg', 'deg', '', cat_units]

            # Retrieve info about population:
            # ARES ID, parent ID (in ARES), `popid` as string
            pid, pid_par, pid_str = get_pop_info(popid)

            # Short-hand needed below
            zlo, zhi = zlayer

            # Get number of z layer
            #iz = np.digitize(zlayer.mean(), bins=zlayers[:,0]) - 1

            # Get number of M layer
            #im = np.argmin(np.abs(mlayer[0] - mlayers[:,0]))

            iz, im = self._get_chunk_id(zlayer, mlayer)

            seed_kw = self.get_seed_kwargs(zlayer=iz, logmlim=im)
        
            izm = iz * len(mlayers) + im

            pb.update(h)

            if dryrun:
                print(f"# Dry run: would run catalog channel={channel}, "
                    f"pop={popid}, z={zlayer}, logM={mlayer}")
                continue

            # [deprecated `keep_layers`: per-layer catalogs used to be read
            # from disk here, if they existed. Remove this `if True` and
            # de-indent the block below when `keep_layers` is removed.]
            if True:
                # If we already have a final halo mass catalog from this
                # realization (e.g., from `generate_cats(channels=['Mh'])`,
                # possibly in an earlier session), read this layer from it
                # rather than re-generating halos. These halos have already
                # been restricted to the FoV and z < zmax and shifted by
                # `self.fxy`, so the cuts below are no-ops.
                _from_index = None
                if (not self.sim.pops[pid].is_satellite_pop) and \
                   (str(field_names[3]).lower() != 'mh'):
                    _from_index = self._read_cat_layer_fields(fov, 'mh',
                        popid, zlayer, mlayer, wave_units=wave_units)

                if _from_index is not None:
                    _ra, _dec, _red, _Mh, _ = _from_index
                    _parents = None
                else:
                    # Get basic halo properties
                    # Note that, if this is a satellite population,
                    # the central population will be created under the hood
                    # (since satellite positions are generated wrt their parents)
                    _ra, _dec, _red, _Mh, _parents = \
                        self.get_catalog_halos(zlim=zlayer,
                        logmlim=mlayer, popid=popid, verbose=verbose,
                        satellites=self.sim.pops[pid].is_satellite_pop,
                        logmmin_sats=logmmin_sats, layer_id=(iz, im), fov=fov)
    
                # Should be able to cache this, no? Just until we get
                # to the next redshift and/or mass bin?
                # Or, read from catalog? I/O can be slow...

                # Could be empty layers for very massive halos and/or early times.
                if (_ra is None) or (len(_ra) == 0):
                    # You might think: let's `continue` to the next iteration!
                    # BUT, if we do that, and we're really unlucky and this
                    # happens on the last layer of work for a given channel,
                    # then no checkpoint will be written below :/
                    if (izm < Nlayers - 1):
                        tracker_flat[pid_str][izm+1] = tracker_flat[pid_str][izm]

                    tracker[pid_str][iz,im] = 0

                    _parents = []
                else:

                    # Correct for field position. Always (0,0) for log-normal boxes,
                    # may not be for halo catalogs from sims.
                    if _from_index is None:
                        _ra -= self.fxy[0]
                        _dec -= self.fxy[1]

                    # Hack out galaxies outside our requested lightcone.
                    ok = np.logical_and(np.abs(_ra)  < fov / 2.,
                                        np.abs(_dec) < fov / 2.)
                    
                    # Hack out galaxies at z > zmax
                    # We didn't used to do this because we adjusted zmax
                    # (in zlim[1]) to always be the edge of a co-eval 
                    # cube along the LoS. But, we now allow truncatation
                    # along the LoS (to save time for cross-correlations in 
                    # narrow z slices), hence the manual cut here.
                    ok = np.logical_and(ok, _red < self.zlim[1])

                    # Isolate OK entries.
                    _ra = _ra[ok==1]
                    _dec = _dec[ok==1]
                    _red = _red[ok==1]
                    _Mh = _Mh[ok==1]

                    # Handle satellites
                    if self.sim.pops[pid].is_satellite_pop:
                        
                        if ok.sum():
                            _parents = _parents[ok==1]

                            # Retrieve centrals for these satellites. Use
                            # the parent's popid (and the same arguments as
                            # for the parent itself), so we hit the cached
                            # catalog of the parent population for this
                            # layer rather than building a copy of it.
                            _ra_c, _dec_c, _red_c, _Mh_c, _parents_c = \
                                self.get_catalog_halos(zlim=zlayer,
                                logmlim=mlayer, popid=pid_par, verbose=verbose,
                                satellites=0, logmmin_sats=logmmin_sats,
                                layer_id=(iz, im))

                            # Problem: `_parents` are indices generated within
                            # each layer, need to be incremented so that
                            # elements point to the right central in the
                            # FINAL halo catalog. So, we need to increment by
                            # the number of halos up to but NOT including
                            # this layer.

                            ok_c = np.logical_and(np.abs(_ra_c)  < fov / 2.,
                                                  np.abs(_dec_c) < fov / 2.)
                            
                            ok_c = np.logical_and(ok_c, _red_c < self.zlim[1])

                            tracker[pid_str][iz,im] = ok_c.sum()

                            # Figure out how many centrals there are up to,
                            # but not including, this layer of work.
                            if izm == 0:
                                Ncen = 0
                            else:
                                Ncen = tracker_flat[pid_str][izm]

                            # Prep for next iteration
                            if (izm < Nlayers - 1) and (tracker_flat[pid_str][izm+1] is None):
                                tracker_flat[pid_str][izm+1] = ok_c.sum() \
                                    + tracker_flat[pid_str][izm]

                            # Will need to edit indices based on the fact that some 
                            # halos are filtered out for being just outside the FoV.
                            if ok_c.sum():
                                # Gives a mapping between indices in the 'full array'
                                # and the 'final array', where the difference between
                                # full and final is just removing halos outside the
                                # FoV
                                ids_in, ids_out = self._filter_by_fov(ok_c).T

                                # Need to worry about satellites being ok
                                # but their centrals being not OK.
                                _parents, cen_ok = \
                                    self._refresh_sat_ids(ids_in, ids_out, _parents)
                                #print("turned off FoV filtering for sats based on parents.")
                                #cen_ok = np.ones_like(_parents)

                                if not np.all(cen_ok):
                                    _ra = _ra[cen_ok==1]
                                    _dec = _dec[cen_ok==1]
                                    _red = _red[cen_ok==1]
                                    _Mh = _Mh[cen_ok==1]

                                if ok_c.sum() > 0:
                                    _parents += Ncen
                            else:
                                _parents = _ra = _dec = _red = _Mh = []

                            # Done dealing with scenario in which >0 satellites
                            # are (at least initially) `ok`.
                        else:
                            # This means there aren't any satellites
                            # in the FoV.
                            _parents = _ra = _dec = _red = _Mh = []
                            if (izm < Nlayers - 1):
                                tracker_flat[pid_str][izm+1] = \
                                    tracker_flat[pid_str][izm]
                            tracker[pid_str][iz,im] = 0

                        ##
                        # Done with satellites
                        if (len(_parents) != len(_ra)) or (len(_Mh) != len(_ra)):
                            raise ValueError("Differing number of elements in `parents`, `Mh`, `ra`!")    
                        
                    ct += ok.sum()

                    if len(_ra) > 0:

                        # Positions: once per population and layer (same
                        # for every channel).
                        P = pos[pid_str]
                        if ichan == 0:
                            P['ra'].append(np.array(_ra, dtype=float))
                            P['dec'].append(np.array(_dec, dtype=float))
                            P['red'].append(np.array(_red, dtype=float))
                        elif len(_ra) != P['ra'][-1].size:
                            raise ValueError(f"Number of halos in pop={popid}, "
                                f"z={zlayer}, logM={mlayer} differs between "
                                "channels!")
                        
                        ##
                        # Unpack channel info
                        # Could be name of field, e.g., 'Mh', 'SFR', 'Mstell',
                        # photometric info, e.g., ('roman', 'F087'),
                        # or special quantities like Ly-a EW or luminosity.
                        # Note: if pops[popid] is a GalaxyEnsemble object
                        if type(channel) in [tuple, list, np.ndarray]:               
                            _dat = self._get_flux_catalog(zlayer, mlayer, _red, _Mh,
                                chan_mic, pid, seed=seed_kw['seed_lum'], dlam=dlam)
                            # This gets conversion factor from cgs (internal) to user's 
                            # preferred `cat_units`
                            _dat *= self.get_map_norm(cat_units)

                            assert np.all(_dat > 0), f"Have {sum(_dat == 0)} fluxes == 0!"
                            
                        elif channel.lower() in ['mh']:
                            _dat = _Mh
                        elif channel in ['rvir']:
                            # in kpc internally for some reason, convert to cMpc
                            _dat = self.sim.pops[pid].halos.get_Rvir(_red, _Mh) / 1e3
                        elif channel in ['nsats']:
                            _dat = self.get_Nsats(_Mh, logmmin_sats=logmmin_sats)
                        elif channel in ['parents']:
                            _dat = _parents
                        elif (type(channel) == str) and (channel.lower() in known_lines):
                            _dat = self._get_flux_catalog(zlayer, mlayer, _red, _Mh,
                                channel, pid, seed=seed_kw['seed_lum'])
                            # This gets conversion factor from cgs (internal) to user's 
                            # preferred `cat_units`.
                            _dat *= (c * 1e8 / known_lines[channel.lower()]**2) * self.get_map_norm(cat_units)
                            
                        elif channel.lower().startswith('ew'):
                            raise NotImplemented('help')
                        elif channel.lower() == 'sfr':
                            _dat = self.sim.pops[pid].get_sfr(z=_red, Mh=_Mh)
                        elif channel.lower() in ['ms', 'mstell']:
                            # I'm not sure why I let get_sfr interpolate (just above)
                            # and don't have get_mstell do it...
                            _dat = self.sim.pops[pid].get_mstell(z=_red, Mh=_Mh)
                        elif channel.lower() in ['ms_obs', 'mstell_obs']:
                            _dat = self.sim.pops[pid].get_mstell_obs(z=_red, Mh=_Mh)
                        elif channel.lower() in ['ellip', 'nsers', 'pa', 'r50']:
                            R_sec, nsers, ellip, pa = self._get_size_catalog(zlayer,
                                mlayer, _red, _Mh, pid)

                            _dat_dict = {'r50': R_sec, 'nsers': nsers,
                                'ellip': ellip, 'pa': pa}

                            _dat = _dat_dict[channel.lower()]
                        else:
                            # If `channel` is a string, this routine will first generate
                            # spectra at `dlam` resolution before convolving with the
                            # relevant filter transmission curve.
                            mags = self._get_flux_catalog(zlayer, mlayer, _red, _Mh,
                                channel, pid, seed=seed_kw['seed_lum'], dlam=dlam)

                            if cat_units == 'mags':
                                _dat = np.atleast_1d(mags.squeeze())
                            elif 'jy' in cat_units.lower():
                                flux = 3631. * 10**(mags / -2.5)

                                if cat_units.lower() == 'jy':
                                    _dat = np.atleast_1d(flux.squeeze())
                                elif cat_units.lower() in ['microjy', 'ujy']:
                                    _dat = np.atleast_1d(1e6 * flux.squeeze())
                                else:
                                    raise NotImplemented('help')
                            else:
                                raise NotImplemented('Unrecognized `cat_units`.')

                        ##
                        # This is just because all datasets will be arrays if
                        # they contain entries. If there are no entries, _dat
                        # will be either an empty list or None. The latter
                        # case is what we're trying to avoid here since
                        # len(None) = error.
                        if (type(_dat) == np.ndarray):
                            dat[(pid_str, ichan)].append(
                                np.array(_dat, dtype=float))
                        else:
                            pass
                    ##
                    # len(_ra) == 0, i.e., no halos to do anything with
                    else:
                        pass

                # End of else block that generates new catalog if one isn't found.

            # Back to level of loop over layers of work.
            
            # Record where this layer lives in the final catalog (once per
            # population, from its first channel).
            if ichan == 0:
                P = pos[pid_str]
                n0 = P['nrow']
                P['nrow'] = sum(a.size for a in P['ra'])
                P['layer_index'].append((iz, im, zlayer[0], zlayer[1],
                    mlayer[0], mlayer[1], n0, P['nrow'] - n0))

        pb.finish()

        if dryrun:
            return

        # If we're done with this channel, save file containing
        # full redshift and mass range.
        # Only reason we do np.all here is because a spectral channel will
        # be a 2-element tuple.
        ##
        # Write final catalogs: positions once per population, then one
        # catalog per channel.
        for popid in include_pops:
            pid, pid_par, pid_str = get_pop_info(popid)
            P = pos[pid_str]
            if P['nrow'] == 0:
                print(f"! No halos for pop={popid} in z={self.zlim}, "
                    f"logmlim={logmlim}")
                continue

            ra = np.concatenate(P['ra'])
            dec = np.concatenate(P['dec'])
            red = np.concatenate(P['red'])
            for ichan, channel in enumerate(channels):
                # Just used for file naming
                field_names = ['ra', 'dec', 'z', 
                    channel.lower() if isinstance(channel, str) else channel]
                field_units = ['deg', 'deg', '', cat_units]

                _dat = dat[(pid_str, ichan)]
                _dat = np.concatenate(_dat) if len(_dat) else None

                for ff, field in enumerate([ra, dec, red, _dat]):
                    # e.g., `parents` field for centrals is None
                    if (field is None) or (len(field) == 0):
                        print(f"! No entries for field={field_names[ff]}, "
                            f"pop={popid} in z={self.zlim}, logmlim={logmlim}")
                        break

                    if len(field) != len(ra):
                        raise ValueError(f"Field {field_names[ff]} for "
                            f"pop={popid} has {len(field)} entries, but "
                            f"there are {len(ra)} halos!")
                    
                    _fn_ff = self.get_cat_fn(fov, field_names[ff], popid,
                        logmlim=logmlim, zlim=self.zlim, fmt=fmt, 
                        wave_units=wave_units, suffix=suffix)
                    
                    self.save_cat(_fn_ff, field,
                        field_names[ff], self.zlim, logmlim,
                        fov, fmt=fmt, hdr=hdr, cat_units=field_units[ff],
                        clobber=clobber, verbose=verbose,
                        layer_index=P['layer_index'], run_sig=run_sig)

               

        ##
        # Done
        return

    def get_layers(self, channels, logmlim, dlogm=0.5, include_pops=[0],
        channel_names=None, layer_outer=False, with_channel_index=False):
        """
        Take a list of channels, populations, and bounds in halo mass,
        and construct a list of layers of work to do of the form:

        all_layers = [
            (popid, channel, chname, zlayer, mlayer),
            (popid, channel, chname, zlayer, mlayer),
            (popid, channel, chname, zlayer, mlayer),
            (popid, channel, chname, zlayer, mlayer),
          ...
        ]

        Basically this allows us to 'flatten' a series of for loops over
        spectral channels, populations, redshift, and mass layers into
        a single loop. Just unpack as, e.g.,

        >>> all_layers = self.get_layers(channels, logmlim, dlogm=dlogm,
        >>>    include_pops=include_pops)
        >>> for layer in all_layers:
        >>>    popid, channel, chname, zlayer, mlayer = layer
        >>>    <do cool stuff>

        If `layer_outer` is True, (z, M) layers are the outer loops and
        populations and channels the inner ones, i.e., all work for one
        (z, M) layer is done before moving on to the next. If
        `with_channel_index` is True, each entry also gets the index of its
        channel in `channels` as a sixth element.

        """

        zlayers = self.get_redshift_layers(self.zlim)
        mlayers = self.get_mass_layers(logmlim, dlogm)
        players = include_pops

        if channel_names is None:
            channel_names = [None] * len(channels)

        def _entry(popid, i, channel, zlayer, mlayer):
            entry = (popid, channel, channel_names[i], zlayer, mlayer)
            return entry + (i,) if with_channel_index else entry

        all_layers = []
        if layer_outer:
            for j, zlayer in enumerate(zlayers):
                for k, mlayer in enumerate(mlayers):
                    for h, popid in enumerate(players):
                        for i, channel in enumerate(channels):
                            all_layers.append(_entry(popid, i, channel,
                                zlayer, mlayer))
        else:
            for h, popid in enumerate(players):
                for i, channel in enumerate(channels):
                    for j, zlayer in enumerate(zlayers):
                        for k, mlayer in enumerate(mlayers):
                            all_layers.append(_entry(popid, i, channel,
                                zlayer, mlayer))

        return all_layers

    def _check_for_corrupted_files(self, fov, pix, channels, logmlim, dlogm,
        include_pops, channel_names=None, include_galaxy_sizes=False):
        """
        When running on a cluster, occasionally we get really unlucky and an
        output file will be corrupted, (probably) because we hit the wallclock
        time limit on the job while the file is being written. This routine
        does a cursory check that pre-existing files all have the same size, as
        a quick-and-dirty way of rooting out corrupted files.
        """


        # Assemble list of map layers to run.
        all_layers = self.get_layers(channels, logmlim, dlogm=dlogm,
            include_pops=include_pops, channel_names=channel_names)

        all_zlayers = np.array(self.get_redshift_layers(self.zlim))
        all_mlayers = np.array(self.get_mass_layers(logmlim, dlogm))

        # Check status before we start
        all_sizes = np.zeros(len(all_layers))
        all_fn = []

        for h, layer in enumerate(all_layers):

            # Unpack info about this layer
            popid, channel, chname, zlayer, mlayer = layer

            # See if we already finished this map.
            fn = self.get_map_fn(fov, pix, channel, popid,
                logmlim=mlayer, zlim=zlayer,
                include_galaxy_sizes=include_galaxy_sizes)

            all_fn.append(fn)

            if not os.path.exists(fn):
                continue

            all_sizes[h] = os.path.getsize(fn)


        # Find
        usizes = np.unique(all_sizes)

        if len(usizes) > 2:
            print(f"! WARNING: evidence for corrupted file(s)!")
            should_be = usizes.max()

            probs = []
            for h, fn in enumerate(all_fn):
                if all_sizes[h] in [0, should_be]:
                    continue

                probs.append(fn)

                print(f"! Problem file for layer={h}: {fn}.")

            ##
            # Consistent with failed write as job is killed
            if len(probs) == 1:
                #os.remove(probs[0])
                print(f"! Removed corrupted file {fn}.")
            else:
                raise IOError('! {len(probs)} corrupted files detected. Help?')

        elif np.all(all_sizes == 0):
            # Means this is the first time the mock is being run.
            pass
        else:
            ##
            # Made it here? All good
            print(f"! No corrupted files detected! All {len(all_layers)} layers look good.")

    def get_map_norm(self, map_units, pix=None):
        """
        Remember: we're using cgs units internally. This method determines the
        conversion factor to user's favorite `map_units` (within reason).

        Parameters
        ----------
        map_units : str
            Current options are 'si' (nW/m^2/sr^1), 'cgs' (erg/s/cm^2),
            or 'MJy/sr'. Case insensitive.
        pix : int, float
            Pixel scale [arcseconds]. This is just in here because we are
            generating fluxes *per pixel* first and so much convert to
            per solid angle units.

        Returns
        -------
        Normalization factor, i.e., if you multiply by this number it will
        convert intensities *from* cgs *to* `map_units`.
        """
        if (map_units.lower() == 'si') or ('nw/m^2' in map_units.lower()):
            # aka (1e2)^2 / 0.01 = 1e6
            f_norm = cm_per_m**2 / erg_per_s_per_nW
        elif map_units.lower() == 'cgs':
            f_norm = 1.
        elif 'mjy' in map_units.lower() :
            # 1 MJy = 1e6 Jy = 1e6 * 1e-23 erg/s/cm^2/sr -> 1e17 MJy / cgs units
            f_norm = 1e17
        elif 'ujy' in map_units.lower() :
            # 1 micro-Jy = 1e-6 Jy = 1e-6 * 1e-23 erg/s/cm^2/sr -> 1e29 uJy / cgs units
            f_norm = 1e29
        else:
            raise ValueError(f"Unrecognized option `map_units={map_units}`")

        if pix is not None:
            pix_deg = pix / 3600.
            if '/sr' in map_units.lower():
                sr_per_pix = pix_deg**2 / sqdeg_per_std
                f_norm /= sr_per_pix

        return f_norm

    def _check_chunks(self, keep_chunks):
        """
        Go through user-provided `keep_chunks`, check to see that their demands
        can be met, and offer up slightly modified chunk edges if they've
        strayed from what's actually available. We'll also return a list of
        custom redshift layers that are needed in order to construct the
        desired chunks in post processing.

        Returns
        -------
        Tuple containing: (keep_chunks -> closest available redshifts,
            bounding indices of redshift layers in chunks,
            list of custom redshift layers needed to be able to construct
            the requested chunks)



        """

        if keep_chunks is None:
            return None, None, None

        zlayers = self.get_redshift_layers(self.zlim)

        chunks_edges = []
        chunks_edges_ids = []
        zlayers_minimal = []

        for (zlo, zhi) in keep_chunks:

            i = np.argmin(np.abs(zlo - zlayers[:,0]))
            j = np.argmin(np.abs(zhi - zlayers[:,1]))

            zlayers_minimal.extend(list(np.arange(i,j+1)))

            chunks_edges.append((zlayers[i,0], zlayers[j,1]))
            chunks_edges_ids.append((i, j))

        return chunks_edges, chunks_edges_ids, list(np.sort(zlayers_minimal))

    def convert_chan_to_micron(self, channel, wave_units='um'):
        """

        """

        if wave_units == 'um':
            return channel
        elif wave_units == 'ghz':
            lam_obs = c * 1e4 / np.array(channel) / 1e9
            return tuple(lam_obs[-1::-1])

    def generate_maps(self, fov, pix, channels, logmlim, dlogm=1,
        include_galaxy_sizes=False, null_beyond_size=np.inf, size_cut=0.5, dlam=20,
        suffix=None, fmt='fits', hdr={}, map_units='MJy/sr', channel_names=None,
        include_pops=[0], clobber=False, wave_units='um',
        load_if_found=True, keep_layers_custom_z=None, keep_layers=False,
        keep_chunks=None, use_pbar=True, verbose=False, dryrun=False,
        logmmin_sats=10,
        postage_stamp=5, nthreads=None, layer_outer=False, **kwargs):
        """
        Write maps in one or more spectral channels to disk.

        Parameters
        ----------
        fov : int, float
            Field of view, linear dimension, in degrees.
        pix : int, float
            Pixel scale, i.e., size of each pixel (linear dimension) [arcsec]
        channels : list
            List of channel edges, e.g., [(1, 1.05), (1.05, 1.1)] [microns].
        logmlim : tuple
            Halo mass range to include in model (log10(Mhalo/Msun)), e.g.,
            (12, 13).
        dlogm : float
            To limit memory consumption, only generate halos in a log10(mass)
            bin this wide at a time.
        include_galaxy_sizes : bool
            If True, use empirical mass-size relations to paint on galaxy
            surface brightness profiles (assume Sersic). Relies on parameter
            `pop_msr`, a function of argument `z` and `Ms`.
        size_cut : float
            It is computationally expensive to generate galaxy sizes. So, for
            sufficiently small galaxies, we revert to the point source treatment.
            `size_cut` determines when we revert -- if size_cut=0.5, it means
            that any galaxy with half-light radius >= 1 pixel will be modeled
            in detail. If `size_cut=0.9`, it means any galaxy whose 90%-light
            radius is bigger than a pixel will be modeled. Bigger numbers mean
            more expensive calculations.
        zlim : tuple
            Boundaries of lightcone used to create map in redshift.
        dlam : int, float
            Generate galaxy SEDs at intrinsic resolution of `dlam` (Angstroms)
            before ultimately binning into `channels`.
        include_pops : tuple, list
            Integers corresponding to population ID numbers to be included in
            calculation, e.g., [0] would just include the first population,
            typically star-forming galaxies, while [0, 1] would include the
            first two (ID number 1 is usually quiescent centrals).
        keep_layers : bool
            If True, individual mass and redshift 'layers' will be saved to
            disk in the `checkpoints` subdirectory. This can get heavy for
            big mocks -- see next parameter for another option.
        keep_layers_custom_z : list
            If provided, this is a list of individual layers to save (i.e.,
            not all of them). Note that these need to be integers for now, so
            you have to kind of know what you're doing. See the method
            `get_redshift_layers` to reveal the co-eval redshift layers
            that are available.
        layer_outer : bool
            If True, do all populations and channels for one (z, M) layer
            before moving on to the next, so halo catalogs are re-used from
            the cache right away (only one layer's worth needs to fit in
            `cache_max_gb`). This needs one map buffer per (population,
            channel) at a time, i.e., len(include_pops) * len(channels) *
            npix**2 * 8 bytes, instead of one. If False, do all layers for
            one (population, channel) at a time.

        Returns
        -------
        Right now, nothing. Just saves files to disk.

        """

        # This attribute is only used internally during a run
        # to figure out an appropriate random number sequence.
        self._logmlim_run = logmlim
        self._dlogm_run = dlogm

        pix_deg = pix / 3600.

        # Create root directory if it doesn't already exist.
        self.build_directory_structure(fov, dryrun=False)

        # Must do this after building the directory tree otherwise
        # we'll get errors.
        if not clobber:
            self._check_for_corrupted_files(fov, pix, channels,
                logmlim=logmlim, dlogm=dlogm,
                include_pops=include_pops, channel_names=channel_names,
                include_galaxy_sizes=include_galaxy_sizes)

        ##
        # Initialize a README file / see what's in it.
        README = self.get_README(fov=fov, zlim=self.zlim,
            logmlim=logmlim)

        # For final outputs
        final_dir = self.get_output_dir(fov=fov, zlim=self.zlim,
            logmlim=logmlim)

        # Only reason this may not exist yet is because build_directory_structure
        # doesn't know about the mass range of interest.
        if not os.path.exists(final_dir):
            os.mkdir(final_dir)

        if np.array(channels).ndim == 1:
            channels = np.array([channels])
        elif type(channels) in [list, tuple]:
            channels = np.array(channels)

        if channel_names is None:
            channel_names = [None] * len(channels)

        #if zlim is None:
        zlim = self.zlim

        assert fov * 3600 / pix % 1 == 0, \
            "FOV must be integer number of pixels wide!"

        npix = int(fov * 3600 / pix)

        # Converts from cgs [internal units] to `map_units`
        f_norm = self.get_map_norm(map_units, pix)

        # Assemble list of map layers to run.
        all_layers = self.get_layers(channels, logmlim, dlogm=dlogm,
            include_pops=include_pops, channel_names=channel_names,
            layer_outer=layer_outer)

        all_zlayers = np.array(self.get_redshift_layers(self.zlim))
        all_mlayers = np.array(self.get_mass_layers(logmlim, dlogm))

        # Users can keep custom chunks (i.e., sums over layers)
        if keep_chunks is not None:
            assert keep_layers, "Must set keep_layers=True to `keep_chunks`."
            chunks_edges, chunks_edges_ids, chunks_zlayers_needed = \
                self._check_chunks(keep_chunks)
        else:
            chunk_edges = chunk_edges_ids = chunks_zlayers_needed = None

        # User can custom define subset of redshift layers to save
        # (this is a computational choice: saving all can be ~TBs of images)
        if keep_layers:
            if (keep_layers_custom_z == None):
                _keep_layers_custom = list(np.arange(0, len(all_zlayers)))
            else:
                _keep_layers_custom = list(keep_layers_custom_z)

            # Make sure we save the layers needed to build provided chunks
            if keep_chunks is not None:
                for layer_id in chunks_zlayers_needed:
                    if layer_id not in _keep_layers_custom:
                        _keep_layers_custom.append(layer_id)
                        if verbose:
                            print(f"! Added layer {layer_id} to list of layers to keep.")

                _keep_layers_custom = list(np.sort(_keep_layers_custom))
        else:
            if keep_layers_custom_z is not None:
                raise ValueError('You set keep_layers_custom_z but not keep_layers! Set latter to True (probably).')

        # Array telling us which layers were already done and which
        # we ran from scratch so at the end we know whether to update
        # the channel maps.
        # Recall that if we changed zmax, final maps will go in a new
        # subdirectory.
        status_done_pre = np.zeros((len(include_pops), len(channels),
            len(all_zlayers), len(all_mlayers)))
        status_done_now = status_done_pre.copy()

        ##
        # Check status before we start
        for h, layer in enumerate(all_layers):

            # Unpack info about this layer
            popid, channel, chname, zlayer, mlayer = layer

            # Identify indices of each (channel, z, m) layer
            ichan = np.argmin(np.abs(channel[0] - channels[:,0]))
            iz = np.argmin(np.abs(zlayer[0] - all_zlayers[:,0]))
            im = np.argmin(np.abs(mlayer[0] - all_mlayers[:,0]))
            ip = include_pops.index(popid)

            if np.all(status_done_pre[ip,ichan,:,:]) == 1:
                continue

            # Check first for final map.
            fn = self.get_map_fn(fov, pix, channel, popid,
                logmlim=logmlim, zlim=self.zlim,
                wave_units=wave_units, suffix=suffix,
                include_galaxy_sizes=include_galaxy_sizes)

            if os.path.exists(fn) and (not clobber):
                status_done_pre[ip,ichan,:,:] = 1
                print(f"! Final map for popid={ip} and channel={channel} exists.")
                continue

            # See if we already finished this map.
            fn = self.get_map_fn(fov, pix, channel, popid,
                logmlim=mlayer, zlim=zlayer, wave_units=wave_units,
                suffix=suffix,
                include_galaxy_sizes=include_galaxy_sizes)

            if os.path.exists(fn) and (not clobber):
                status_done_pre[ip,ichan,iz,im] = 1

        ##
        # If all maps done, exit.
        if np.all(status_done_pre == 1):
            return

        # Progress bar
        pb = ProgressBar(len(all_layers),
            name="img(Mh>={:.1f}, Mh<{:.1f}, z>={:.3f}, z<{:.3f})".format(
                logmlim[0], logmlim[1], zlim[0], zlim[1]),
            use=use_pbar)
        pb.start()

        # Buffers for channel maps (hence 'c' + 'img'), one per (population,
        # channel) in progress, created as needed. With layer_outer=False
        # there's only ever one.
        cimgs = {}

        if verbose:
            print(f"# Generating {len(all_layers)} individual map layers...")

        ##
        # Start doing work.
        # The way this works is we treat each layer: (z, M, pop, lambda)
        # separately. We'll keep a running tally of the "final" flux in any
        # given channel map as we go, and only create a new buffer when we
        # finish all the work for a single channel and a given population.
        for h, layer in enumerate(all_layers):

            # Unpack info about this layer
            popid, channel, chname, zlayer, mlayer = layer

            # Unpack popid more [as of March 2025]
            # (id number in ARES, parent ID number [if satellite], name as str)
            pid, pid_par, pid_str = get_pop_info(popid)

            # Identify indices of each (channel, z, m) layer
            ichan = np.argmin(np.abs(channel[0] - channels[:,0]))
            iz = np.argmin(np.abs(zlayer[0] - all_zlayers[:,0]))
            im = np.argmin(np.abs(mlayer[0] - all_mlayers[:,0]))
            ip = include_pops.index(popid)

            # Can only move on if ALL layers are already done, otherwise
            # it means the user has added z or m layers since the last run,
            # and so the final channel map (saved into new subdirectory
            # to reflect new zmax, logmlim range) must be incremented.
            if np.all(status_done_pre[ip,ichan,:,:]):
                continue

            # See if we already finished this map.
            fn = self.get_map_fn(fov, pix, channel, popid,
                logmlim=mlayer, zlim=zlayer, wave_units=wave_units,
                suffix=suffix,
                include_galaxy_sizes=include_galaxy_sizes)

            pb.update(h)

            if dryrun:
                print(f"# Dry run: would run map {fn}")
                continue

            chan_mic = self.convert_chan_to_micron(channel, wave_units)

            # Will need channel width in Hz to recover specific intensities
            # averaged over band.
            dnu = (c * 1e4 / chan_mic[0]) - (c * 1e4 / chan_mic[1])

            # Channel map for this population and channel
            if (ip, ichan) not in cimgs:
                cimgs[(ip, ichan)] = np.zeros([npix]*2)
            cimg = cimgs[(ip, ichan)]

            # What buffer should we increment?
            if (not keep_layers):
                buffer = cimg
            else:
                buffer = np.zeros([npix]*2)

            ran_new = True
            if os.path.exists(fn) and (not clobber):
                # Load map
                if load_if_found:
                    _buffer, _hdr = self._load_map(fn)

                    # Might need to adjust units before incrementing
                    if _hdr['BUNIT'] == map_units:
                        _buffer *= (f_norm / dnu)**-1.
                    else:
                        raise NotImplemented('help')

                    # Increment map for this z layer
                    cimg += _buffer

                    if verbose:
                        print(f"# Loaded map {fn}.")
                else:
                    print(f"# Elected not to load {fn} since load_if_found=False.")
                    print(f"# Be sure to re-run `generate_maps` once all checkpoints are done with load_if_found=True.")

                ran_new = False
            else:
                if verbose:
                    print(f"# Generating map {fn}...")

                # Make sure user gave us info needed to generate surface
                # brightness profiles. Note that IHL is exempt from this as
                # we only have one option (projected NFW treatment).
                if include_galaxy_sizes and (not self.sim.pops[pid].is_diffuse):
                    assert self.sim.pops[pid].pf['pop_msr'] is not None, \
                        "Must provide `pop_msr` if include_galaxy_sizes=True!"

                # Generate map -> buffer
                # Internal flux units are cgs [erg/s/cm^2/Hz/sr]
                self.get_map(fov, pix, chan_mic,
                    logmlim=mlayer, zlim=zlayer, popid=popid,
                    wave_units=wave_units,
                    include_galaxy_sizes=include_galaxy_sizes,
                    null_beyond_size=null_beyond_size,
                    size_cut=size_cut,
                    dlam=dlam, use_pbar=False,
                    logmmin_sats=logmmin_sats,
                    buffer=buffer, nthreads=nthreads, verbose=verbose,
                    postage_stamp=postage_stamp)

                status_done_now[ip,ichan,iz,im] = 1

            # Save every mass layer within every redshift layer if the user
            # says so.
            if keep_layers and ran_new:

                if iz in _keep_layers_custom:
                    _fn = self.get_map_fn(fov, pix, channel, popid,
                        logmlim=mlayer, zlim=zlayer, wave_units=wave_units,
                        suffix=suffix,
                        fmt=fmt, include_galaxy_sizes=include_galaxy_sizes)
                    self.save_map(_fn, buffer * f_norm,
                        channel, zlayer, logmlim, fov,
                        pix=pix, fmt=fmt, hdr=hdr, map_units=map_units,
                        verbose=verbose, clobber=clobber)

            # Increment map for this z layer
            # (a new `cimg` gets created later once full mass range is done)
            #if ran_new:
                cimg += buffer
            #else:
                # Already incremented above after loaded
            #    pass

            ##
            # Otherwise, figure out what (if anything) needs to be
            # written to disk now.
            done_w_chan = np.all(
                status_done_pre[ip,ichan,:,:] +
                status_done_now[ip,ichan,:,:]
                )

            # This probably means our re-run only added channels, not
            # z layers or mass layers.
            was_done_already = np.all(status_done_pre[ip,ichan,:,:] == 1) \
                and (not clobber)

            ##
            # Need to know:
            # Did we do any work to fill out this spectral channel, e.g.,
            # augmenting the redshift or mass range? If so, we need to save
            # a new channel map. If not, we don't need to write anything to
            # disk, but we do need to clear 'cimg' since the next iteration
            # will be a new channel.

            # Also: for mass layers, we might run, e.g., (11,12) in one call,
            # (12,13) next, and then later decide to do (11,13), in which case
            # all the work is done already *except* creating the final
            # channel map. That's why below we'll either write the final map
            # if we can tell the work wasn't done before OR if we can't find
            # an output file.

            # Filename for the final channel map
            # (note use of self.zlim, not zlayer, and logmlim, not mlayer)
            _fn = self.get_map_fn(fov, pix, channel, popid,
                logmlim=logmlim, zlim=self.zlim, fmt=fmt, wave_units=wave_units,
                suffix=suffix,
                include_galaxy_sizes=include_galaxy_sizes)

            _fn_exists = os.path.exists(_fn)

            # If we're done with the channel and population, time to write
            # a final "channel map". Afterward, we'll zero-out `cimg` to be
            # incremented starting on the next iteration.
            if done_w_chan and ((not was_done_already) or (not _fn_exists)) \
                and load_if_found:

                self.save_map(_fn, cimg * f_norm,
                    channel, self.zlim, logmlim, fov,
                    pix=pix, fmt=fmt, hdr=hdr, map_units=map_units,
                    verbose=verbose, clobber=clobber)

                del buffer
                if self.mem_concious:
                    gc.collect()

                base_dir = self.get_output_dir(fov, zlim=self.zlim, logmlim=logmlim)

                write_README = True

                # Check to see if we need to update the README.
                if os.path.exists(f'{base_dir}/README'):
                    _fn_ = np.loadtxt(f'{base_dir}/README', unpack=True,
                        dtype=str, usecols=[5])
                    _fn_ = np.atleast_1d(_fn_)
                    if _fn_.size > 0:
                        fnavail = [element.strip() for element in _fn_]

                        if _fn in fnavail:
                            write_README = False

                # channel name [optional]; central wavelength (microns); channel lower edge (microns) ; channel upper edge (microns) ; filename
                s_ch  = f'{chname}; {np.mean(channel):.6f}; '
                s_ch += f'{channel[0]:.5f}; {channel[1]:.6f}; '
                s_ch += f'{popid}; {_fn} \n'

                ##
                # # Append to README to indicate channel map is complete
                if write_README:
                    with open(f'{base_dir}/README', 'a') as f:
                        f.write(s_ch)
            elif done_w_chan and ((not was_done_already) or (not _fn_exists)):
                print(f"! Done with map {_fn} but did not write because load_if_found=False.")

            ##
            # Need to zero-out channel map if done with channel, regardless
            # of how much work was already done before.
            if done_w_chan:
                # Free this channel map (a new one gets created if needed)
                del cimgs[(ip, ichan)], cimg

            ##
            # Next task


        # All done.
        pb.finish()

        ##
        # Stitch together z slices?
        self.post_process_z_layers(fov, pix, channels,
            logmlim=logmlim, dlogm=dlogm,
            clobber=clobber, channel_names=channel_names,
            include_pops=include_pops, verbose=verbose,
            map_units=map_units,
            include_galaxy_sizes=include_galaxy_sizes,
            keep_layers=keep_layers,
            keep_layers_custom_z=keep_layers_custom_z,
            keep_chunks=keep_chunks)

        return

    def post_process_z_layers(self, fov, pix, channels, logmlim, dlogm=1,
        clobber=False, include_pops=[0], verbose=True, channel_names=None,
        keep_layers=False, keep_layers_custom_z=None, keep_chunks=None,
        include_galaxy_sizes=False,
        map_units='MJy/sr', hdr={}, fmt='fits'):
        """
        If we decided to save redshift layers, we may still need to sum
        together the individual mass layers.

        .. note :: Generalize this to automatically sum over source populations
            as well?

        """

        if (not keep_layers) and (keep_chunks is None):
            return

        chunks_edges_z, chunks_edges_ids, chunks_zlayers_needed = \
            self._check_chunks(keep_chunks)

        # Full list of map layers to run.
        all_layers = self.get_layers(channels, logmlim, dlogm=dlogm,
            include_pops=include_pops, channel_names=channel_names)

        all_zlayers = np.array(self.get_redshift_layers(self.zlim))
        all_mlayers = np.array(self.get_mass_layers(logmlim, dlogm))

        # User can custom define subset of redshift layers to save
        # (this is a computational choice: saving all can be ~TBs of images)
        if (keep_layers_custom_z == None):
            _keep_layers_custom = list(np.arange(0, len(all_zlayers)))
        else:
            _keep_layers_custom = list(keep_layers_custom_z)

        # A few last things we need
        f_norm = self.get_map_norm(map_units, pix)
        npix = int(fov * 3600 / pix)

        ##
        # loop through redshift layers of interest
        for ichan, channel in enumerate(channels):

            nu = c * 1e4 / np.mean(channel)
            dnu = c * 1e4 * (channel[1] - channel[0]) / np.mean(channel)**2

            for popid in include_pops:

                for iz in _keep_layers_custom:

                    cimg = np.zeros([npix, npix])
                    for im, mlayer in enumerate(all_mlayers):

                        # See if we already finished this map.
                        fn = self.get_map_fn(fov, pix, channel, popid,
                            logmlim=mlayer, zlim=all_zlayers[iz],
                            wave_units=wave_units,
                            include_galaxy_sizes=include_galaxy_sizes)

                        _buffer, _hdr = self._load_map(fn)

                        # Might need to adjust units before incrementing
                        if _hdr['BUNIT'] == map_units:
                            _buffer *= (f_norm / dnu)**-1.
                        else:
                            raise NotImplemented('help')

                        # Increment map for this z layer
                        cimg += _buffer

                    ##
                    # Done with mass slices. Save redshift slice.
                    _fn = self.get_map_fn(fov, pix, channel, popid,
                        logmlim=logmlim, zlim=all_zlayers[iz],
                        wave_units=wave_units,
                        include_galaxy_sizes=include_galaxy_sizes)

                    self.save_map(_fn, cimg * f_norm / dnu,
                        channel, all_zlayers[iz], logmlim, fov,
                        pix=pix, fmt=fmt, hdr=hdr, map_units=map_units,
                        verbose=verbose, clobber=clobber)

                if chunks_edges_ids is None:
                    continue

                ##
                # Now, [optionally] sum over redshift layers to form 'chunks'
                # like "EoR", "cosmic noon", etc.
                for k, chunk_edge_id in enumerate(chunks_edges_ids):

                    cimg = np.zeros([npix, npix])
                    for iz in range(chunk_edge_id[0], chunk_edge_id[1]+1):
                        # Load z layer summed over mass (`logmlim` is whole range)
                        fn = self.get_map_fn(fov, pix, channel, popid,
                            logmlim=logmlim, wave_units=wave_units,
                            zlim=all_zlayers[iz],
                            include_galaxy_sizes=include_galaxy_sizes)

                        _buffer, _hdr = self._load_map(fn)

                        # Might need to adjust units before incrementing
                        if _hdr['BUNIT'] == map_units:
                            _buffer *= (f_norm / dnu)**-1.
                        else:
                            raise NotImplemented('help')

                        # Increment map for this z layer
                        cimg += _buffer

                    ##
                    # Done with mass slices. Save redshift slice.
                    _fn = self.get_map_fn(fov, pix, channel, popid,
                        logmlim=logmlim, zlim=chunks_edges_z[k],
                        wave_units=wave_units,
                        force_chunk=True, include_galaxy_sizes=include_galaxy_sizes)

                    self.save_map(_fn, cimg * f_norm / dnu,
                        channel, chunks_edges_z[k], logmlim, fov,
                        pix=pix, fmt=fmt, hdr=hdr, map_units=map_units,
                        verbose=verbose, clobber=clobber)

    def save_cat(self, fn, cat, channel, zlim, logmlim, fov, fmt='fits',
        hdr={}, clobber=False, verbose=False, cat_units='', layer_index=None,
        run_sig=None):
        """
        Save galaxy catalog.

        Parameters
        ----------
        fn : str
            Output filename.
        cat : np.array
            1-D Array containing the quantity to be saved.
        channel : str
            Name of the field being saved.
        layer_index : list
            Optional list of (iz, im, zlo, zhi, mlo, mhi, start, count), one
            per (z, M) layer, giving rows of `cat` that came from each layer.
            Saved as a 'LAYERS' extension (fits only), used by
            `read_cat_layer`.
        run_sig : str
            Signature of the realization (see `_get_run_signature`), saved
            in the header of the 'LAYERS' extension.

        """

        # Should just figure out `fmt` from filename in future
        assert fn.endswith(fmt)

        if os.path.exists(fn) and (not clobber):
            if verbose:
                print(f"# {fn} exists! Set clobber=True to overwrite.")
            return

        if fmt == 'hdf5':
            with h5py.File(fn, 'w') as f:
                #f.create_dataset('ra', data=ra)
                #f.create_dataset('dec', data=dec)
                #f.create_dataset('z', data=red)
                f.create_dataset(channel, data=cat)

                # Save hdr
                grp = f.create_group('hdr')
                for key in hdr:
                    grp.create_dataset(key, data=hdr[key])

        elif fmt == 'fits':
            #col1 = fits.Column(name='ra', format='D', unit='deg', array=ra)
            #col2 = fits.Column(name='dec', format='D', unit='deg', array=dec)
            #col3 = fits.Column(name='z', format='D', unit='', array=red)
            if type(channel) in [list, tuple, np.ndarray]:
                col4 = fits.Column(name='flux', format='D', unit=cat_units,
                    array=np.array(cat, dtype=float))
            else:
                col4 = fits.Column(name=channel, format='D', unit=cat_units,
                    array=np.array(cat, dtype=float))
            coldefs = fits.ColDefs([col4])

            hdu = fits.BinTableHDU.from_columns(coldefs)
            hdus = [fits.PrimaryHDU(), hdu]
            if layer_index is not None:
                hdus.append(self._get_layer_index_hdu(layer_index, run_sig))
            fits.HDUList(hdus).writeto(fn, overwrite=clobber)
        else:
            raise NotImplemented(f'Unrecognized `fmt` option "{fmt}"')

        if verbose:
            print(f"# Wrote {fn}.")

    def save_map(self, fn, img, channel, zlim, logmlim, fov, pix=1, fmt='fits',
        hdr={}, map_units='MJy/sr', clobber=False, verbose=True):
        """
        Save map to disk.
        """

        if os.path.exists(fn) and (not clobber):
            if verbose:
                print(f"# {fn} exists! Set clobber=True to overwrite.")
            return

        ra_e, ra_c, dec_e, dec_c = self.get_pixels(fov, pix=pix)

        nu = c * 1e4 / np.mean(channel)

        # Save as MJy/sr in this case.

        if fmt == 'hdf5':
            with h5py.File(fn, 'w') as f:
                f.create_dataset('ebl', data=img)
                f.create_dataset('ra_bin_e', data=ra_e)
                f.create_dataset('ra_bin_c', data=bin_e2c(ra_e))
                f.create_dataset('dec_bin_e', data=dec_e)
                f.create_dataset('dec_bin_c', data=bin_e2c(dec_e))
                f.create_dataset('wave_bin_e', data=channel)
                f.create_dataset('z_bin_e', data=zlim)
                f.create_dataset('m_bin_e', data=logmlim)
                f.create_dataset('nu_bin_c', data=nu)

            if verbose:
                print(f"# Wrote {fn}.")

        elif fmt == 'fits':
            hdr = fits.Header(hdr)
            #_hdr.update(hdr)
            #hdr = _hdr
            hdr['DATE'] = time.ctime()

            hdr['NAXIS'] = 2
            if 'mjy' in map_units.lower():
                hdr['BUNIT'] = map_units
            elif map_units.lower() == 'cgs':
                hdr['BUNIT'] = 'erg/s/cm^2/sr'
            elif 'erg/s/cm^2' in map_units.lower():
                hdr['BUNIT'] = map_units
            elif 'nW/m^2' in map_units.lower():
                hdr['BUNIT'] = map_units
            elif map_units.lower() == 'si':
                hdr['BUNIT'] = 'nW/m^2/sr'
            else:
                raise ValueError('help')

            hdr['CUNIT1'] = 'deg'
            hdr['CUNIT2'] = 'deg'
            hdr['CDELT1'] = pix / 3600.
            hdr['CDELT2'] = pix / 3600.
            hdr['NAXIS1'] = img.shape[0]
            hdr['NAXIS2'] = img.shape[1]

            hdr['PLATESC'] = pix
            hdr['WAVEMIN'] = channel[0]
            hdr['WAVEMAX'] = channel[1]
            hdr['CENTRWV'] = np.mean(channel)

            # Stuff specific to this modeling
            hdr['ZMIN'] = zlim[0]
            hdr['ZMAX'] = zlim[1]
            hdr['MHMIN'] = logmlim[0]
            hdr['MHMAX'] = logmlim[1]
            # This doesn't work anymore
            #hdr['ARES'] = get_hash().decode('utf-8')

            hdr.update(hdr)

            if os.path.exists(fn) and (not clobber):
                print(f"# {fn} exists and clobber=False. Moving on.")
            else:
                hdu = fits.PrimaryHDU(data=img, header=hdr)
                hdul = fits.HDUList([hdu])
                hdul.writeto(fn, overwrite=clobber)
                hdul.close()

                if verbose:
                    print(f"# Wrote {fn}.")

                del hdu, hdul
        else:
            raise NotImplementedError(f'No support for fmt={fmt}')

    def _load_map(self, fn):

        fmt = fn[fn.rfind('.')+1:]

        ##
        # Read!
        if fmt == 'hdf5':
            with h5py.File(fn, 'r') as f:
                img = np.array(f[('ebl')])
        elif fmt == 'fits':

            if self.verbose:
                print(f"! Attempting to load {fn}...")

            t1 = time.time()
            with fits.open(fn) as hdu:
                # In whatever `map_units` user supplied.
                img = hdu[0].data
                hdr = hdu[0].header

            t2 = time.time()
            print(f"! Loaded {fn} [took {(t2-t1):.2f} sec].")

        else:
            raise NotImplementedError(f'No support for fmt={fmt}!')

        return img, hdr

    def _load_cat(self, fn, skip_pos=False):
        """
        Load a catalog from disk.

        Parameters
        ----------
        fn : str
            Filename.
        skip_pos : bool
            If True, will not (re-)load (ra, dec, z) from file. This an be
            advantageous for big catalogs if you already have the galaxy
            positions loaded in memory.

        Returns
        -------
        A tuple containing (ra, dec, redshift, catalog, catalog_units), unless
        skip_pos==True, in which case it will just be (catalog, catalog_units).
        """
        if fn.endswith('hdf5'):
            raise NotImplemented('hdf5 option needs updating')
            with h5py.File(fn, 'r') as f:
                ra = np.array(f[('ra')])
                dec = np.array(f[('dec')])
                red = np.array(f[('z')])
                X = np.array(f[('Mh')])
                Xunit = None
        elif fn.endswith('fits'):

            with fits.open(fn) as f:
                data = f[1].data

            # Determine field name from column header
            name = data.columns[0].name
            X = np.array(data[name], dtype=float)
            Xunit = f[1].header['TUNIT1']

            # Files are named `cat_<field>_pop_<popid>[_suffix].fits` (see
            # `get_cat_fn`), and <field> is not necessarily the column name
            # (e.g., spectral channels are saved in a 'flux' column), so
            # swap out <field> in the basename only.
            _dir, _base = os.path.split(fn)
            _i = _base.rfind('_pop_')
            assert _base.startswith('cat_') and (_i > 0), \
                f"Unrecognized catalog filename {fn}"

            out = []
            for field in ['ra', 'dec', 'z']:
                if skip_pos or name in ['ra', 'dec', 'z']:
                    break

                _fn = os.path.join(_dir, f'cat_{field}{_base[_i:]}')
                with fits.open(_fn) as f:
                    data = np.array(f[1].data, dtype=float)

                out.append(data)

            out.extend([X, Xunit])

        else:
            raise NotImplemented('Unrecognized file format `{}`'.format(
                fn[fn.rfind('.'):]))

        return tuple(out)

    def read_maps(self, fov, channels, pix=1, logmlim=None, dlogm=0.5,
        prefix=None, suffix=None, save_dir=None, keep_layers=False, fmt='fits'):
        """
        Assemble an array of maps.
        """

        raise NotImplemented('needs fixing')

        if save_dir is None:
            save_dir = '.'

        npix = int(fov * 3600 / pix)
        zlayers = self.get_redshift_layers(self.zlim)
        mlayers = self.get_mass_layers(logmlim, dlogm)

        if keep_layers:
            layers = np.zeros((len(channels), len(zlayers), len(mlayers), npix, npix))
        else:
            layers = np.zeros((len(channels), npix, npix))

        ra_e, ra_c, dec_e, dec_c = self.get_pixels(fov, pix=pix)

        Nloaded = 0
        for i, channel in enumerate(channels):

            for j, (zlo, zhi) in enumerate(zlayers):

                for k, (mlo, mhi) in enumerate(mlayers):

                    fn = self.get_fn(fov, channel, pix=pix,
                        zlim=(zlo, zhi), prefix=prefix, suffix=suffix,
                        logmlim=(mlo, mhi), fmt=fmt)

                    fn = save_dir + '/' + fn

                    # Try to read from disk.
                    if not os.path.exists(fn):
                        continue

                    if keep_layers:
                        layers[i,j,k,:,:], _hdr = self._load_map(fn)
                    else:
                        layers[i,:,:] = self._load_map(fn)

                    print(f"# Loaded {fn}.")
                    Nloaded += 1

        if Nloaded == 0:
            raise IOError("Did not find any files! Are prefix, suffix, and save_dir set appropriately?")

        return channels, zlayers, mlayers, ra_c, dec_c, layers

    @staticmethod
    def _stable_repr(obj):
        """
        repr that is stable across sessions, with arrays replaced by a hash
        of their contents (numpy truncates the repr of large arrays).
        """
        if isinstance(obj, np.ndarray):
            return f"arr{obj.shape}{obj.dtype}:" \
                + hashlib.sha1(np.ascontiguousarray(obj).tobytes()).hexdigest()
        if isinstance(obj, (list, tuple)):
            return '(' + ','.join(LightCone._stable_repr(v) for v in obj) + ')'
        if isinstance(obj, dict):
            return '{' + ','.join(f'{k!r}:{LightCone._stable_repr(obj[k])}'
                for k in sorted(obj)) + '}'
        if isinstance(obj, (np.floating, np.integer, np.bool_)):
            return repr(obj.item())
        return repr(obj)

    def _get_run_signature(self):
        """
        Return a hash identifying the current realization, i.e., everything
        that determines which halos land in which (z, M) layer, or None if
        the halo random seeds aren't all set (in which case every run is a
        new realization and catalogs on disk shouldn't be re-used).

        .. note :: Does NOT include the ARES model parameters, which are
            assumed to be uniquely identified by `model_name`.
        """
        seeds = [getattr(self, f'seed_{s}', None)
            for s in ['rho', 'halo_mass', 'halo_pos', 'halo_occ']]
        if any(s is None for s in seeds):
            return None

        attrs = ['Lbox', 'dims', 'zlim', 'model_name', 'fxy',
            '_logmlim_run', '_dlogm_run',
            'seed_rho', 'seed_halo_mass', 'seed_halo_pos', 'seed_halo_occ',
            'seed_sats', 'seed_lum', 'seed_rot', 'seed_tra', 'seed_profile',
            'bias_model', 'bias_params', 'bias_replacement', 'bias_within_bin',
            'randomise_in_cell', 'lightcone_corr', 'lightcone_max_evol',
            'apply_rotations', 'apply_translations',
            'distribute_sats_spatially', 'profile_info', '_logmmin_sats_run']
        sig = self._stable_repr([(a, getattr(self, a, None)) for a in attrs])
        return hashlib.sha1(sig.encode()).hexdigest()

    def _get_layer_index_hdu(self, layer_index, run_sig):
        names = ['iz', 'im', 'zlo', 'zhi', 'mlo', 'mhi', 'start', 'count']
        fmts = ['K', 'K', 'D', 'D', 'D', 'D', 'K', 'K']
        cols = [fits.Column(name=n, format=f,
            array=np.array([row[i] for row in layer_index],
                dtype=np.int64 if f == 'K' else float))
            for i, (n, f) in enumerate(zip(names, fmts))]
        hdu = fits.BinTableHDU.from_columns(cols, name='LAYERS')
        hdu.header['RUNSIG'] = '' if run_sig is None else run_sig
        return hdu

    def _get_cat_index(self, fn):
        """
        Return dict mapping (iz, im) -> (first row, number of rows) for the
        final catalog `fn`, or None if it doesn't exist, has no layer index,
        or was made from a different realization.
        """
        sig = self._get_run_signature()
        if (sig is None) or (not os.path.exists(fn)):
            return None

        if not hasattr(self, '_cat_index_cache'):
            self._cat_index_cache = {}

        key = (fn, os.path.getmtime(fn), sig)
        if key not in self._cat_index_cache:
            idx = None
            with fits.open(fn, memmap=True) as f:
                if ('LAYERS' in f) and (f['LAYERS'].header.get('RUNSIG') == sig):
                    d = f['LAYERS'].data
                    idx = {(int(a), int(b)): (int(i0), int(n))
                        for a, b, i0, n in zip(d['iz'], d['im'], d['start'],
                            d['count'])}
            self._cat_index_cache[key] = idx

        return self._cat_index_cache[key]

    def read_cat_layer(self, fov, field, popid, zlayer, mlayer,
        wave_units='um', suffix=None):
        """
        Read the entries of a final catalog (i.e., spanning the full redshift
        and mass range of the run) that came from a single (z, M) layer,
        using the layer index written by `generate_cats`.

        .. note :: Only rows for this layer are read from disk.

        Parameters
        ----------
        field : str, tuple
            Name of catalog field, e.g., 'ra', 'dec', 'z', 'mh', or a
            spectral channel.
        zlayer, mlayer : tuple
            Redshift and log10(halo mass) bounds of the layer.

        Returns
        -------
        Tuple of (values, units), or None if no suitable catalog was found.
        """
        logmlim = getattr(self, '_logmlim_run', None)
        if logmlim is None:
            return None

        fn = self.get_cat_fn(fov, field, popid, logmlim=logmlim,
            zlim=self.zlim, wave_units=wave_units, suffix=suffix)

        idx = self._get_cat_index(fn)
        if idx is None:
            return None

        iz, im = self._get_chunk_id(zlayer, mlayer)
        if (iz, im) not in idx:
            return None

        i0, n = idx[(iz, im)]
        with fits.open(fn, memmap=True) as f:
            name = f[1].columns[0].name
            X = np.array(f[1].data[name][i0:i0+n], dtype=float)
            units = f[1].header.get('TUNIT1', '')

        return X, units

    def _read_cat_layer_fields(self, fov, field, popid, zlayer, mlayer,
        wave_units='um', suffix=None):
        """
        Read (ra, dec, z, field, units) for a single (z, M) layer from final
        catalogs, or None if any of them can't be found (see
        `read_cat_layer`).
        """
        out = []
        for _field_ in ['ra', 'dec', 'z', field]:
            res = self.read_cat_layer(fov, _field_, popid, zlayer, mlayer,
                wave_units=wave_units, suffix=suffix)
            if res is None:
                return None
            out.append(res[0])

        if len(set(len(x) for x in out)) != 1:
            return None

        return (*out, res[1])

