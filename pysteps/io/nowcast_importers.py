# -*- coding: utf-8 -*-
"""
pysteps.io.nowcast_importers
============================

Methods for importing nowcast files.

The methods in this module implement the following interface::

  import_xxx(filename, optional arguments)

where xxx is the name (or abbreviation) of the file format and filename is the
name of the input file.

The output of each method is an xarray dataset containing the nowcast, with the
variables and attributes as stored in the file. The attributes used by pysteps are
described in the documentation of :py:mod:`pysteps.io.importers`.

Available Nowcast Importers
---------------------------

.. autosummary::
    :toctree: ../generated/

    import_netcdf_pysteps
"""

import numpy as np
import xarray as xr

from pysteps.exceptions import MissingOptionalDependency

try:
    import netCDF4

    NETCDF4_IMPORTED = True
except ImportError:
    NETCDF4_IMPORTED = False


# XR: need to implement dtype and fillna once exporter is fixed as we need to
# apply those transformation on precip_var, which is not known set in the currently openend file
def import_netcdf_pysteps(
    filename, dtype="double", fillna=np.nan, onerror="warn", **kwargs
):
    """
    Read a nowcast or an ensemble of nowcasts from a NetCDF file conforming
    to the CF 1.7 specification.

    If an error occurs during the import, the corresponding error message
    is shown, and None is returned.

    Parameters
    ----------
    filename: str
        Name of the file to import.
    dtype: str
        Data-type to which the array is cast.
        Valid values:  "float32", "float64", "single", and "double".
    fillna:
        TODO:
    onerror: str
        Define the behavior if an exception is raised during the import.
        - "warn": Print an error message and return None
        - "raise": Raise an exception

    Returns
    -------
    out: xarray.Dataset or None
        Dataset containing the nowcast, as read from the file. None if the
        import failed and onerror="warn".
    """
    if not NETCDF4_IMPORTED:
        raise MissingOptionalDependency(
            "netCDF4 package is required to import pysteps netcdf "
            "nowcasts but it is not installed"
        )

    onerror = onerror.lower()
    if onerror not in ["warn", "raise"]:
        raise ValueError("'onerror' keyword must be 'warn' or 'raise'.")
    try:
        dataset = xr.open_dataset(filename)
        return dataset
    except Exception as er:
        if onerror == "warn":
            print("There was an error processing the file", er)
            return None
        else:
            raise er
