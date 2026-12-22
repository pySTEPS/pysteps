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

_ACCEPTED_PRECISIONS = ["float32", "float64", "single", "double"]

_KNOWN_PRECIP_VARIABLE_NAMES = ("precip_intensity", "precip_accum", "reflectivity")


def _find_precip_variable(dataset):
    """
    Find the precipitation variable in an imported nowcast dataset.

    The variable is identified by the dataset attribute 'precip_var' if
    present, and otherwise by matching the variable names written by the
    pysteps netcdf exporter.
    """
    precip_var = dataset.attrs.get("precip_var")
    if precip_var is not None:
        if precip_var not in dataset.data_vars:
            raise KeyError(
                "The precipitation variable '{}' indicated by the dataset "
                "attribute 'precip_var' is not present in the file. The "
                "available variables are: {}".format(
                    precip_var, sorted(dataset.data_vars)
                )
            )
        return precip_var

    candidates = [
        name
        for name in dataset.data_vars
        if name in _KNOWN_PRECIP_VARIABLE_NAMES and "time" in dataset[name].dims
    ]
    if len(candidates) != 1:
        raise KeyError(
            "Unable to identify the precipitation variable in the file. "
            "Expected exactly one of {} having a time dimension, but found "
            "{}. Write the file with a 'precip_var' dataset attribute to "
            "identify it explicitly.".format(
                list(_KNOWN_PRECIP_VARIABLE_NAMES), candidates
            )
        )
    return candidates[0]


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
        Data-type to which the precipitation variable is cast. The other
        variables and coordinates are left unchanged.
        Valid values:  "float32", "float64", "single", and "double".
    fillna: float or np.nan, optional
        Value used to replace missing (non-finite) precipitation values.
        Defaults to np.nan, meaning that missing values are kept as NaN.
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
    if dtype not in _ACCEPTED_PRECISIONS:
        raise ValueError(
            "The selected precision does not correspond to a valid value. "
            "The accepted values are: " + str(_ACCEPTED_PRECISIONS)
        )

    onerror = onerror.lower()
    if onerror not in ["warn", "raise"]:
        raise ValueError("'onerror' keyword must be 'warn' or 'raise'.")

    try:
        dataset = xr.open_dataset(filename)
        precip_var = _find_precip_variable(dataset)
        dataset.attrs["precip_var"] = precip_var
    except Exception as er:
        if onerror == "warn":
            print("There was an error processing the file", er)
            return None
        else:
            raise er

    if fillna is not np.nan:
        attrs = dataset[precip_var].attrs
        dataset[precip_var] = dataset[precip_var].where(
            np.isfinite(dataset[precip_var]), fillna
        )
        dataset[precip_var].attrs = attrs

    dataset[precip_var] = dataset[precip_var].astype(dtype)

    return dataset
