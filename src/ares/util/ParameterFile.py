"""

ParameterFile.py

Author: Jordan Mirocha
Affiliation: University of Colorado at Boulder
Created on: Fri Nov 28 16:19:26 CST 2014

Description:

"""

import re
from .SetDefaultParameterValues import ParameterizedQuantityParameters
from .SetDefaultParameterValues import SetAllDefaults, CosmologyParameters

old_pars = ['fX', 'cX', 'fstar', 'fesc', 'Nion', 'Nlw', 'Tmin', 'Mmin', 'fXh']

_cosmo_params = CosmologyParameters()

def bracketify(**kwargs):
    """
    Convert underscores to brackets.
    """
    kw = {}
    for par in kwargs:
        m = re.search(r"\_([0-9])\_", par)

        if m is None:
            kw[par] = kwargs[par]
            continue

        prefix = par.split(m.group(0))[0]

        kw['{0!s}{{{1}}}'.format(prefix, int(m.group(1)))] = kwargs[par]

    return kw

def check_for_brackets(pf):
    has_brackets = False
    for par in pf:
        # Spare us from using re.search if we can.
        if not (par.startswith('pop') or par.startswith('pq') or par.startswith('source')):
            continue

        # Look for integers within curly braces
        m = re.search(r"\{([0-9])\}", par)

        if m is None:
            continue

        has_brackets = True
        break

    return has_brackets

def pop_id_num(par):
    """
    Split apart parameter prefix and ID number.
    """

    # Spare us from using re.search if we can.
    if not (par.startswith('pop') or par.startswith('pq') or par.startswith('source')):
        return None, None

    # Look for integers within curly braces
    m = re.search(r"\{([0-9])\}", par)

    if m is None:

        # Look for integers within underscores
        m = re.search(r"\_([0-9])\_", par)

        if m is None:
            return par, None

    prefix = par.replace(m.group(0), '')

    return prefix, int(m.group(1))

def get_pars_for_pop(num, strip_id=0, **kwargs):
    """
    Given a full set of parameters via `kwargs`, pluck out those that describe
    population `num`. The keyword argument `strip_id` can be used to remove the
    population ID number (`strip_id=1`).
    """
    out = {}
    for par in kwargs:
        if f"{{{num}}}" not in par:
            continue
        
        if strip_id:
            out[par.rstrip(f"{{{num}}}")] = kwargs[par]
        else:
            out[par] = kwargs[par]

    return out 

def par_info(par):
    """
    Break apart parameter name, a population ID #, and potentially another
    identification number that corresponds to a ParameterizedQuantity.
    """

    prefix1, popid = pop_id_num(par)

    if prefix1 is not None:
        m = re.search(r"\[(\d+(\.\d*)?)\]", prefix1)
    else:
        m = None
        prefix1 = par

    if m is None:
        return prefix1, popid, None

    prefix2 = prefix1.replace(m.group(0), '')
    phpid = m.group(1)

    return prefix2, popid, int(phpid)

def count_populations(**kwargs):
    """
    Count the number of populations to be used for this calculation.
    """

    any_curly_brackets = 0
    any_missing_IDs = 0
    popIDs = [0]
    for par in kwargs:

        prefix, num = pop_id_num(par)

        # Not a population parameter. Move on.
        if prefix is None:
            continue
        
        # Population parameter without ID. Allowed, but we need to 
        # make sure the user didn't provide some without ID numbers and 
        # some parameters with.
        if (num is None):
            num = 0
            any_missing_IDs += 1
            assert not any_curly_brackets
        else:
            any_curly_brackets = 1

        if num not in popIDs:
            popIDs.append(num)

    # Final check that there either (i) weren't any curly brackets or (ii) 
    # there were, but some parameters didn't have an ID.
    if any_curly_brackets:
        #assert len(popIDs) == 1
        assert not any_missing_IDs

    return len(popIDs)

def count_properties(**kwargs):
    """
    Count the number of parameterized halo properties in this model.
    """

    phps = []
    phpIDs = []
    for par in kwargs:

        if not isinstance(kwargs[par], str):
            continue

        if kwargs[par][0:2] != 'pq':
            continue

        prefix, popid, phpid = par_info(kwargs[par])

        if phpid is None:
            phpid = 0

        if phpid not in phpIDs:
            phps.append(par)
            phpIDs.append(phpid)

    return len(phpIDs), phps

def identify_pqs(**kwargs):
    """
    Count the number of ParameterizedQuantity parameters in this model.

    Sort them by population ID #.

    Returns
    -------
    List of lists: ParameterizedQuantity ID numbers for each population.
    NOTE: they are not in order.
    """

    Npops = count_populations(**kwargs)

    phps = [[] for i in range(Npops)]

    for par in kwargs:

        if not isinstance(kwargs[par], str):
            continue

        if (kwargs[par] != 'pq') and (kwargs[par][0:3] != 'pq['):
            continue

        # This will NOT have a pop ID
        just_php, nothing, phpid = par_info(kwargs[par])

        # This might have a popid
        prefix, popid, age = par_info(par)

        if (popid is None) and (Npops == 1):
            # I think this is guaranteed to be true
            if prefix not in phps[0]:
                phps[0].append(prefix)
        elif (popid is not None):
            if prefix in phps[popid]:
                continue

            phps[popid].append(prefix)
        else:
            # Not clear why this happens...
            continue

    return phps

def get_pq_pars(par, pf):
    """
    Find ParameterizedQuantity parameters...for this parameter.

    ..note:: par isn't the name of the parameter, it is the value. Usually,
        it's something like 'pq[0]'.

    For example, if in the parameter file, you set:

        'pop_fesc{0}'='pq[1]'

    This routine runs off and finds all parameters that look like:

        'pq_*par?{0}[1]'

    Returns
    -------
    Dictionary of parameters to be used to initialize a new HaloProperty.

    """

    prefix, popid, phpid = par_info(par)

    pars = {}
    for key in pf:

        # If this isn't a PQ parameter, move on
        if key[0:2] != 'pq':
            continue

        # This is to prevent unset PQ parameters from causing
        if not re.search(r'\[{}\]'.format(phpid), key):

            if (pf.Npqs == 1):
                # In this case, the default for this parameter will
                # be found since PQs are listed in defaults without any
                # ID number.
                pass
            else:
                # In this case, no default will be found, so an error will
                # get thrown unless we tag an ID on?
                continue

        # Break apart parameter name, pop ID number, and PQ ID number
        p, popid, phpid_ = par_info(key)

        # If there's only one PQ, not having an ID number is OK. We'll just
        # grab whatever is in the parameter file already, which will be
        # the default if nothing else was supplied.
        if (phpid is None) and (pf.Npqs == 1):
            pars[p] = pf['{!s}'.format(p)]

        # This means we probably have some parameters bracketed
        # and some not...should make it so this doesn't happen
        elif (phpid is not None) and (pf.Npqs == 1):

            try:
                pars[p] = pf['{0!s}[{1}]'.format(p, phpid)]
            except KeyError:
                # This means it's just default values
                pars[p] = pf['{!s}'.format(p)]
        else:
            pars[p] = pf['{0!s}[{1}]'.format(p, phpid)]

    return pars

# All defaults
defaults = SetAllDefaults()

# Defaults w/o all parameters that are population-specific
# This is to-be-used in reconstructing a master parameter file
pops_need = 'pop_', 'source_', 
defaults_pop_dep = {}
defaults_pop_indep = {}
for key in defaults:

    ct = 0
    for pop_par in pops_need:
        if re.search(pop_par, key):
            ct += 1

    if ct > 0:
        defaults_pop_dep[key] = defaults[key]
        continue

    defaults_pop_indep[key] = defaults[key]

class ParameterFile(dict):
    def __init__(self, is_sim_level=True, **kwargs):
        """
        Build parameter file instance.

        This is kind of complicated, but really only a few things happening here:
            1. Make sure each parameter file gets a full set of defaults before 
               updating with user's settings (supplied via `kwargs`).
            2. Make separate parameter file instances for each population that 
               carry both that population's parameters as well as the full set of 
               other parameters needed (to later initialize a single population 
               model, for example).
            3. Make sure that ParameterizedQuantity parameters also are initialized
               first with a set of defaults. This is really just taking the defaults 
               and giving them the appropriate ID number.

        Parameters
        ----------
        is_sim_level : bool
            This parameter exists to avoid an infinite recursion error. When 
            initializing a parameter file for an ares.simulations.Simulation, 
            we also create parameter files for each individual source population 
            by recursively calling this class. For those calls, we set this 
            parameter to False to avoid re-parsing the user's inputs.
        kwargs : dict
            Parameters defining the simulation settings and source properties.

        Returns
        -------
        Nothing returned -- resulting ParameterFile object can be used like a 
        dictionary. Also the `pfs` attribute is initialized, which is a list 
        containing a separate ParameterFile instance for each population.

        """

        # Keep user-supplied kwargs as attribute
        self._kwargs = kwargs.copy()

        # Fix up everything
        if is_sim_level:
            self._parse(**kwargs)
        else:
            for key in kwargs:
                self[key] = kwargs[key]
    
    @classmethod
    def from_parsed(cls, **kwargs):
        """
        Build a ParameterFile from kwargs that are already a complete, parsed
        single-population parameter set (e.g., dict(pop.pf) + source_* pars),
        without running _parse.

        For such kwargs (no population ID numbers, no links), _parse reduces to
        "all defaults, then the user's values", which is all this does.
        """
        pf = cls(is_sim_level=False)
        pf.update(defaults)
        pf.update(bracketify(**kwargs))
        pf._kwargs = dict(kwargs)
        return pf

    @property
    def Npops(self):
        if not hasattr(self, '_Npops'):

            tmp = {}
            tmp.update(self._kwargs)

            self._Npops = count_populations(**tmp)

        return self._Npops

    @property
    def Npqs(self):
        if not hasattr(self, '_Npqs'):
            tmp = {}
            tmp.update(self)

            self._Npqs, self._pqs = count_properties(**tmp)

        return self._Npqs

    @property
    def pqs(self):
        """
        List of parameterized halo properties.
        """
        if not hasattr(self, '_pqs'):
            tmp = self.Npqs
        return self._pqs
    
    def get_pq_pars(self, pq):
        """
        Return all the "sub" parameters for a given ParameterizedQuantity.

        For example, `get_pq_pars('pop_fstar{0}')` will yield a dictinonary containing
        all the parameters that describe pop_fstar, if indeed it is a 
        ParameterizedQuantity.
        """
        return get_pq_pars(pq, self)
    
    def get_pars_for_pop(self, num, strip_id=0, kwargs=None):
        if kwargs is not None:
            return get_pars_for_pop(num, strip_id=strip_id, **kwargs)
        else:
            return get_pars_for_pop(num, strip_id=strip_id, **self)

    def _parse(self, **kw):
        """
        Construct main parameter file in addition to separate parameter files 
        for each source population.
        """

        # Change underscores (enclosing integers) to brackets in parameter names
        # May deprecate this eventually, not clear that anybody uses this.
        kw = bracketify(**kw)

        # Add in user-supplied kwargs
        #tmp = kwargs.copy()
        kwargs = {}
        kwargs.update(kw)

        ##
        # Up until this point, just kwargs passed in by the user.
        ##

        # This is defaults for all non-population-specific parameters.
        # Build from here
        pf_base = defaults_pop_indep.copy()

        ##
        # Loop over parameters passed in by user and update `pf_base`
        # Focus first on population-agnostic parameters and parameterized 
        # quantities that aren't associated with a population (e.g., exotic 
        # cooling, radiation background, etc.)
        for par in kwargs:
            if par in defaults_pop_indep:
                pf_base[par] = kwargs[par]
            else:
                # This is exclusively to handle the case where
                # we have a PQ that's NOT attached to a population.
                prefix, popid, pqpid = par_info(par)
                if (pqpid is not None) and (popid is None) and \
                    (not prefix.startswith('pop')):
                    pf_base[par] = kwargs[par]
        
        # We now have a parameter file containing all non-pop-specific
        # parameters, which we can use as a base for all pop-specific
        # parameter files. 
        pfs_by_pop = []
        for i in range(self.Npops):
            # Start each pop with the base parameter file
            pf_pop = pf_base.copy()
            # Update with defaults for populations
            pf_pop_def = defaults_pop_dep.copy()

            # Create defaults for all PQs here?
            pf_pop.update(pf_pop_def)

            # Update parameter dict with user-supplied parameters for this pop
            kw_i = get_pars_for_pop(i, strip_id=1, **kwargs)

            # For single pop models, there may not be ID numbers. That's OK.
            # In this case, just update with all kwargs.
            if kw_i == {} and self.Npops == 1:
                kw_i = kwargs.copy()

            pf_pop.update(kw_i)

            # Store in master list and move on.
            # Setting is_sim_level=False avoids re-doing all this parsing 
            # (and getting an infinite recursion error).
            pfs_by_pop.append(ParameterFile(is_sim_level=False, **pf_pop))

        #
        #pfs_by_pop = self._update_pq_par_defaults(pfs_by_pop, **kwargs)

        # Some pops are linked together: keep track of them, apply
        # fixes at the end.
        linked_pars = []
        # Add population-specific changes
        for par in kwargs:
            # See if this parameter belongs to a particular population
            # We DON'T care at this stage about []'s
            #prefix, popid, phpid = par_info(par)
            prefix, popid = pop_id_num(par)
            if (popid is None):
                # We already handled non-pop-specific parameters
                continue
            # If we're here, it means this parameter has a population
            # or source tag (i.e., an ID number in {}'s or _'s)
            # See if this parameter is linked to another population
            # OR another parameter within the same population.
            # The latter only occurs for PHPs.
            if isinstance(kwargs[par], str):
                prefix_link, popid_link, phpid_link = par_info(kwargs[par])
                if (popid_link is None) and (phpid_link is None):
                    # Move-on: nothing to see here
                    # Just a parameter that can be a string
                    pass
                if (phpid_link is None):
                    pass
                # In this case, might have some intra-population link-age
                elif kwargs[par] == 'pq[{}]'.format(phpid_link):
                    # This is the only false alarm I think
                    prefix_link, popid_link, phpid_link = None, None, None
            else:
                prefix_link, popid_link, phpid_link = None, None, None
            # If it is linked, we'll handle it in just a sec
            if (popid_link is not None) or (phpid_link is not None):
                linked_pars.append(par)
                continue
            # Otherwise, save it
            pfs_by_pop[popid][prefix] = kwargs[par]
        
        # Update linked parameters
        for par in linked_pars:
            # Grab info for linker and linkee
            # Info for the parameter whose value is linked to another
            prefix, popid, phpid = par_info(par)
            # Parameter whose value were taking
            prefix_link, popid_link, phpid_link = par_info(kwargs[par])
            # Account for the fact that the parameter name might have []'s
            if phpid is None:
                name = prefix
            else:
                name = '{0!s}[{1}]'.format(prefix, phpid)
            if phpid_link is None:
                name_link = prefix_link
            else:
                name_link = '{0!s}[{1}]'.format(prefix_link, phpid_link)
            # If we didn't supply this parameter for the linked population,
            # assume default parameter value
            if name_link not in pfs_by_pop[popid_link]:
                val = defaults[prefix_link]
            else:
                val = pfs_by_pop[popid_link][name_link]

            pfs_by_pop[popid][name] = val
        
        # Save as attribute
        self.pfs = pfs_by_pop

        if self.Npops == 0:
            for key in pf_base:
                self[key] = pf_base[key]
            
            return

        # Master parameter file
        # Only tag ID number to pop or source parameters
        for i, pop_pf in enumerate(self.pfs):

            # Loop over all population parameters and add them to the
            # master parameter file with their {ID} UNLESS it's a single 
            # source population, in which case {}'s get left out.
            for key in pop_pf:

                # Remember, `key` won't have any {}'s

                if (key in defaults_pop_dep) and self.Npops > 1:
                    self[f'{key}{{{i}}}'] = pop_pf[key]
                else:
                    self[key] = pop_pf[key]

        # Distribute 'master' parameters.

    def _update_pq_par_defaults(self, pfs_by_pop, **kwargs):
        """
        In a given population, there may be 1+ ParameterizedQuantity parameters 
        denoted by []'s. We need to update the defaults to have these square brackets!
        """

        # This is a list, one element per population, containing 
        # sub-lists of the PQ ID numbers for each population. 
        pqs = identify_pqs(**kwargs)
        pq_defs = ParameterizedQuantityParameters()

        # Need to do this even for single population runs
        for i, pf in enumerate(pfs_by_pop):
            if len(pqs[i]) < 2:
                continue

            for key in pq_defs:
                del pf[key]
                for k in range(len(pqs[i])):
                    pf[f'{key}[{k}]'] = pq_defs[key]

        return pfs_by_pop

    @property
    def not_default(self):
        """
        Show the parameters that are not defaults.
        """
        if not hasattr(self, '_not_default'):
            self._not_default = {}

            ptype = {}

            for key in self:
                if key in defaults_pop_indep:
                    if self[key] != defaults_pop_indep[key]:
                        self._not_default[key] = self[key]

                elif key in ptype:
                    if self[key] != ptype[key]:
                        self._not_default[key] = self[key]

                # Additional population?
                else:
                    prefix, num = pop_id_num(key)

                    if prefix in defaults:
                        if self[key] != defaults[prefix]:
                            self._not_default[key] = self[key]

        return self._not_default

