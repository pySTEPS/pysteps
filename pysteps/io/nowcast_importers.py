"""Read pySTEPS forecast NetCDF datasets through the compatibility interface.

New physical CF files use :func:`pysteps.io.import_netcdf_cf`. Both readers
return an xarray Dataset. The compatibility reader also supports unlabelled
legacy arrays and the historical warn/return-None error policy.

.. autosummary::
    :toctree: ../generated/

    import_netcdf_pysteps
"""

import numpy as np

__all__ = ["import_netcdf_pysteps"]


def import_netcdf_pysteps(
    filename, dtype="double", fillna=np.nan, onerror="warn", **kwargs
):
    """
    Read forecast NetCDF through the compatibility CF importer.

    Parameters
    ----------
    filename : str or pathlib.Path
        Path to the NetCDF file.
    dtype : str or numpy.dtype, optional
        Physical output precision: float32/'single' or float64/'double'. Default
        is 'double'.
    fillna : float, optional
        Finite replacement for missing values, or NaN to retain missing values.
        Default is NaN.
    onerror : {'warn', 'raise'}, optional
        Warn and return None, or propagate import errors. Default is
        warn.
    **kwargs : dict
        Options forwarded to pysteps.io.netcdf_cf.import_netcdf_cf, including
        variable, group, load, metadata, and legacy. Here legacy defaults to
        True.

    Returns
    -------
    out : xarray.Dataset or None
        Dataset on success, or None after an error with
        onerror="warn".

    Notes
    -----
    Supply missing scientific definitions through metadata. A finite-fill view
    carries a linked validity mask that the CF exporter restores before validation.
    Legacy arrays without physical metadata retain their original dimensions and
    carry no inferred units, temporal support or CRS. dtype and fillna apply to
    the selected precipitation field. With load=False, the caller must close
    the dataset. Invalid onerror or dtype values always raise ValueError.
    """
    import warnings

    from pysteps.io.netcdf_cf import _float_dtype, _read_netcdf

    if not isinstance(onerror, str) or onerror.lower() not in ("warn", "raise"):
        raise ValueError("'onerror' keyword must be 'warn' or 'raise'.")

    dtype = _float_dtype(dtype)
    try:
        kwargs.setdefault("legacy", True)
        return _read_netcdf(
            filename, dtype=dtype, fillna=fillna, nowcast_compat=True, **kwargs
        )
    except Exception as error:
        if onerror.lower() == "raise":
            raise
        warnings.warn(
            f"There was an error processing {filename}: {error}",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
