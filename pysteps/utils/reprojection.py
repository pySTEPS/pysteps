# -*- coding: utf-8 -*-
"""
pysteps.utils.reprojection
==========================

Reprojection tools to reproject grids and adjust the grid cell size of an
input field to a destination field.

.. autosummary::
    :toctree: ../generated/

    reproject_grids
    unstructured2regular
"""

import numpy as np
import xarray as xr
from scipy.spatial import cKDTree

from pysteps.exceptions import MissingOptionalDependency

try:
    import pyproj

    PYPROJ_IMPORTED = True
except ImportError:
    PYPROJ_IMPORTED = False


def reproject_grids(src_dataset, dst_dataset):
    """
    Reproject precipitation fields to the domain of another precipitation field.

    Parameters
    ----------
    src_dataset: xr.Dataset
        xr.Dataset containing a precipitation variable which needs to be reprojected
    dst_dataset: xr.Dataset
        xr.Dataset containing a precipitation variable which is used to project the provided src_dataset

    Returns
    -------
    reprojected_dataset: xr.Dataset
        xr.Dataset containing the reprojected precipitation variable
    """

    if not PYPROJ_IMPORTED:
        raise MissingOptionalDependency(
            "pyproj package is required for the reprojection module, but it is "
            "not installed"
        )

    x_r = dst_dataset.x.values
    y_r = dst_dataset.y.values
    x_2d, y_2d = np.meshgrid(x_r, y_r)
    # Calculate match  between the two projections
    transfomer = pyproj.Transformer.from_proj(
        src_dataset.attrs["projection"], dst_dataset.attrs["projection"]
    )
    dest_src_x, dest_src_y = transfomer.transform(
        x_2d.flatten(), y_2d.flatten(), direction="INVERSE"
    )
    dest_src_x, dest_src_y = (
        dest_src_x.reshape(x_2d.shape),
        dest_src_y.reshape(y_2d.shape),
    )
    dest_src_x_dataarray = xr.DataArray(
        dest_src_x, dims=("y_src", "x_src"), coords={"y_src": y_r, "x_src": x_r}
    )
    dest_src_y_dataarray = xr.DataArray(
        dest_src_y, dims=("y_src", "x_src"), coords={"y_src": y_r, "x_src": x_r}
    )
    # Select the nearest neighbour in the source dataset for each point in the destination dataset
    reproj_dataset = src_dataset.sel(
        x=dest_src_x_dataarray, y=dest_src_y_dataarray, method="nearest"
    )
    # Clean up the dataset
    reproj_dataset = reproj_dataset.drop_vars(["x", "y"])
    reproj_dataset = reproj_dataset.rename({"x_src": "x", "y_src": "y"})
    # Fill attributes from dst_dataset to reproj_dataset
    reproj_dataset.attrs = dst_dataset.attrs
    reproj_dataset[reproj_dataset.attrs["precip_var"]].attrs = dst_dataset[
        dst_dataset.attrs["precip_var"]
    ].attrs

    return reproj_dataset


def unstructured2regular(src_dataset, dst_dataset):
    """
    Reproject data on an unstructured grid onto the regular grid of another
    dataset, using nearest neighbor interpolation.

    Parameters
    ----------
    src_dataset: xr.Dataset
        Dataset on an unstructured grid, containing a precipitation variable
        with a "cell" dimension, along which the "lon" and "lat" coordinates
        give the location of the grid cells.
    dst_dataset: xr.Dataset
        Dataset following the pysteps data model, defining the destination
        grid, for instance a radar composite dataset. Its "x" and "y"
        coordinates and its "projection" attribute are used. The x and y
        coordinates are assumed to be expressed in the units of that
        projection.

    Returns
    -------
    dataset: xr.Dataset
        Dataset following the pysteps data model, with all variables of
        src_dataset that have a "cell" dimension reprojected onto the grid of
        dst_dataset. The "cell" dimension is replaced by (y, x), e.g.
        (ens_number, time, y, x). The spatial coordinates, the grid mappings
        and the projection are those of dst_dataset. Destination grid cells
        outside of the source domain get the value of the nearest source grid
        cell.
    """

    if not PYPROJ_IMPORTED:
        raise MissingOptionalDependency(
            "pyproj package is required for the reprojection module, but it is "
            "not installed"
        )

    if "cell" not in src_dataset.dims:
        raise ValueError(
            "src_dataset should be on an unstructured grid with a 'cell' dimension"
        )

    precip_var = src_dataset.attrs["precip_var"]

    # Location of the source grid cells in the destination projection, with a
    # KD-tree index for nearest neighbor lookups
    x_src, y_src = pyproj.Proj(dst_dataset.attrs["projection"])(
        src_dataset["lon"].values, src_dataset["lat"].values
    )
    tree = cKDTree(np.column_stack((x_src, y_src)))

    # Select the nearest source grid cell of every destination grid cell
    y_dst, x_dst = xr.broadcast(dst_dataset["y"], dst_dataset["x"])
    _, ic = tree.query(np.column_stack((x_dst.values.ravel(), y_dst.values.ravel())))
    ic = ic.reshape(y_dst.shape)

    dataset = src_dataset.drop_vars(["lon", "lat", "cell"], errors="ignore").isel(
        cell=xr.DataArray(ic, dims=("y", "x"))
    )
    dataset = dataset.transpose(..., "y", "x")

    # Spatial coordinates (x, y, lon, lat) and the grid mapping coordinate of
    # the destination
    dst_precip_var = dst_dataset.attrs.get("precip_var")
    grid_mapping_name = None
    if dst_precip_var in dst_dataset:
        grid_mapping_name = dst_dataset[dst_precip_var].attrs.get("grid_mapping")

    spatial_coords = {
        name: coord.variable
        for name, coord in dst_dataset.coords.items()
        if coord.dims and set(coord.dims) <= {"y", "x"}
    }
    if grid_mapping_name is not None and grid_mapping_name in dst_dataset.variables:
        spatial_coords[grid_mapping_name] = dst_dataset[grid_mapping_name].variable
    dataset = dataset.assign_coords(spatial_coords)

    # The regridded variables now live on the destination grid: replace their
    # grid mapping references with the one of the destination
    for variable in dataset.data_vars.values():
        if {"y", "x"} <= set(variable.dims):
            variable.attrs = {
                key: value
                for key, value in variable.attrs.items()
                if key != "grid_mapping"
            }
            if grid_mapping_name is not None:
                variable.attrs["grid_mapping"] = grid_mapping_name

    if "cartesian_unit" in dst_dataset.attrs:
        dataset.attrs["cartesian_unit"] = dst_dataset.attrs["cartesian_unit"]

    return dataset.assign_attrs(projection=dst_dataset.attrs["projection"])
