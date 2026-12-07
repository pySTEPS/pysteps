# -*- coding: utf-8 -*-

from datetime import datetime, timedelta

import numpy as np
import pytest
import xarray as xr

import pysteps
from pysteps import blending, cascade
from pysteps.blending.steps import _external_nowcast_to_array
from pysteps.blending.utils import preprocess_nwp_data
from pysteps.xarray_helpers import convert_input_to_xarray_dataset

# fmt:off
steps_arg_values = [
    (1, 3, 4, 8, 'steps', None, None, False, "spn", True, 4, False, False, 0, False, None, None, None, False),
    (1, 3, 4, 8,'steps', "obs", None, False, "spn", True, 4, False, False, 0, False, None, None, None, False),
    (1, 3, 4, 8,'steps', "incremental", None, False, "spn", True, 4, False, False, 0, False, None, None, None, False),
    (1, 3, 4, 8,'steps', None, "mean", False, "spn", True, 4, False, False, 0, False, None, None, None, False),
    (1, 3, 4, 8,'steps', None, "mean", False, "spn", True, 4, False, False, 0, True, None, None, None, False),
    (1, 3, 4, 8,'steps', None, "cdf", False, "spn", True, 4, False, False, 0, False, None, None, None, False),
    (1, [1, 2, 3], 4, 8,'steps', None, "cdf", False, "spn", True, 4, False, False, 0, False, None, None, None, False),
    # Regression test for a gap in the timesteps list (e.g. [1, 3] skips 2): this used to raise
    # "TypeError: 'NoneType' object is not iterable" because the bin for the skipped step never
    # got a value written to final_blended_forecast_all_members_one_timestep.
    (1, [1, 3], 4, 8,'steps', None, "cdf", False, "spn", True, 4, False, False, 0, False, None, None, None, False),
    (1, 3, 4, 8,'steps', "incremental", "cdf", False, "spn", True, 4, False, False, 0, False, None, None, None, False),
    (1, 3, 4, 6,'steps', "incremental", "cdf", False, "bps", True, 4, False, False, 0, False, None, None, None, False),
    (1, 3, 4, 6,'steps', "incremental", "cdf", False, "bps", False, 4, False, False, 0, False, None, None, None, False),
    (1, 3, 4, 6,'steps', "incremental", "cdf", False, "bps", False, 4, False, False, 0, True, None, None, None, False),
    (1, 3, 4, 9,'steps', "incremental", "cdf", False, "spn", True, 4, False, False, 0, False, None, None, None, False),
    (2, 3, 10, 8,'steps', "incremental", "cdf", False, "spn", True, 10, False, False, 0, False, None, None, None, False),
    (5, 3, 5, 8,'steps', "incremental", "cdf", False, "spn", True, 5, False, False, 0, False, None, None, None, False),
    (1, 10, 1, 8,'steps', "incremental", "cdf", False, "spn", True, 1, False, False, 0, False, None, None, None, False),
    (2, 3, 2, 8,'steps', "incremental", "cdf", True, "spn", True, 2, False, False, 0, False, None, None, None, False),
    (1, 3, 6, 8,'steps', None, None, False, "spn", True, 6, False, False, 0, False, None, None, None, False),
    (1, 3, 6, 8,'steps', None, None, False, "spn", True, 6, False, False, 0, False, "bps", None, None, False),
    # Test the case where the radar image contains no rain.
    (1, 3, 6, 8,'steps', None, None, False, "spn", True, 6, True, False, 0, False, None, None, None, False),
    (5, 3, 5, 6,'steps', "incremental", "cdf", False, "spn", False, 5, True, False, 0, False, None, None, None, False),
    (5, 3, 5, 6,'steps', "incremental", "cdf", False, "spn", False, 5, True, False, 0, True, None, None, None, False),
    # Test the case where the NWP fields contain no rain.
    (1, 3, 6, 8,'steps', None, None, False, "spn", True, 6, False, True, 0, False, None, None, None, False),
    (5, 3, 5, 6,'steps', "incremental", "cdf", False, "spn", False, 5, False, True, 0, True, None, None, None, False),
    # Test the case where both the radar image and the NWP fields contain no rain.
    (1, 3, 6, 8,'steps', None, None, False, "spn", True, 6, True, True, 0, False, None, None, None, False),
    (5, 3, 5, 6,'steps', "incremental", "cdf", False, "spn", False, 5, True, True, 0, False, None, None, None, False),
    (5, 3, 5, 6,'steps', "obs", "mean", True, "spn", True, 5, True, True, 0, False, None, None, None, False),
    # Test cases where we apply timestep_start_full_nwp_weight
    (1, 10, 2, 6,'steps', "incremental", "cdf", False, "bps", False, 2, False, False, 0, True, None, None, 5, False),
    (1, 10, 2, 6,'steps', "incremental", "cdf", False, "spn", False, 2, False, False, 0, False, None, None, 5, False),
    # Test for smooth radar mask
    (1, 3, 6, 8,'steps', None, None, False, "spn", True, 6, False, False, 80, False, None, None, None, False),
    (5, 3, 5, 6,'steps', "incremental", "cdf", False, "spn", False, 5, False, False, 80, False, None, None, None, False),
    (5, 3, 5, 6,'steps', "obs", "mean", False, "spn", False, 5, False, False, 80, False, None, None, None, False),
    (1, 3, 6, 8,'steps', None, None, False, "spn", True, 6, False, True, 80, False, None, None, None, False),
    (5, 3, 5, 6,'steps', "incremental", "cdf", False, "spn", False, 5, True, False, 80, True, None, None, None, False),
    (5, 3, 5, 6,'steps', "obs", "mean", False, "spn", False, 5, True, True, 80, False, None, None, None, False),
    (5, [1, 2, 3], 5, 6,'steps', "obs", "mean", False, "spn", False, 5, True, True, 80, False, None, None, None, False),
    (5, [1, 3], 5, 6,'steps', "obs", "mean", False, "spn", False, 5, True, True, 80, False, None, None, None, False),
    # Test the usage of a max_mask_rim in the mask_kwargs
    (1, 3, 6, 8,'steps', None, None, False, "bps", True, 6, False, False, 80, False, None, 40, None, False),
    (5, 3, 5, 6,'steps', "obs", "mean", False, "bps", False, 5, False, False, 80, False, None, 40, None, False),
    (5, 3, 5, 6,'steps', "incremental", "cdf", False, "bps", False, 5, False, False, 80, False, None, 25, None, False),
    (5, 3, 5, 6,'steps', "incremental", "cdf", False, "bps", False, 5, False, False, 80, False, None, 40, None, False),
    (5, 3, 5, 6,'steps', "incremental", "cdf", False, "bps", False, 5, False, False, 80, False, None, 60, None, False),
    #Test the externally provided nowcast
    (1, 10, 1, 8,'external_nowcast_det', None, None, False, "spn", True, 1, False, False, 0, False, None, None, None, False),
    (1, 10, 1, 8,'external_nowcast_det', "incremental", None, False, "bps", True, 1, False, False, 0, False, None, None, None, False),
    (1, 10, 1, 8,'external_nowcast_det', "incremental", None, False, "spn", True, 1, False, False, 80, False, None, None, None, False),
    (1, 10, 1, 8,'external_nowcast_det', "incremental", None, False, "bps", True, 1, True, False, 0, False, None, None, None, False),
    (1, 10, 1, 8,'external_nowcast_det', "incremental", None, False, "spn", True, 1, False, True, 0, False, None, None, None, False),
    (1, 10, 1, 8,'external_nowcast_det', "incremental", None, False, "bps", True, 1, True, True, 0, False, None, None, None, False),
    (1, 10, 1, 8,'external_nowcast_det', "incremental", "cdf", False, "spn", True, 1, False, False, 0, True, None, None, None, False),
    (1, 10, 1, 8,'external_nowcast_det', "incremental", "obs", False, "bps", True, 1, False, False, 0, False, None, None, None, False),
    (1, 10, 1, 8,'external_nowcast_det', "incremental", None, False, "bps", True, 1, False, False, 0, False, None, None, 5, False),
    (5, 10, 5, 8,'external_nowcast_ens', "incremental", None, False, "spn", True, 5, False, False, 0, False, None, None, None, False),
    (5, 10, 5, 8,'external_nowcast_ens', "incremental", None, False, "spn", True, 5, False, False, 0, False, None, None, None, False),
    (1, 10, 5, 8,'external_nowcast_ens', "incremental", None, False, "spn", True, 5, False, False, 0, False, None, None, None, False),
    (1, 10, 1, 8,'external_nowcast_ens', "incremental", "cdf", False, "bps", True, 5, False, False, 0, False, None, None, None, False),
    (5, 10, 1, 8,'external_nowcast_ens', "incremental", "obs", False, "spn", True, 5, False, False, 0, False, None, None, None, False),
    (1, 10, 5, 8,'external_nowcast_ens', "incremental", "cdf", False, "bps", True, 5, False, False, 0, False, None, None, 5, False),
    # Regression test for #579: with conditional=False and a low fraction of rainy pixels,
    # the noise adjustment coefficients exploded and so did the forecast values.
    (1, 3, 4, 8,'steps', None, None, False, "spn", True, 4, False, False, 0, False, None, None, None, True),
    (1, 3, 4, 8,'steps', "incremental", None, False, "bps", True, 4, False, False, 0, False, None, None, None, True)
]

# fmt:on


def run_and_assert_forecast(
    radar_dataset,
    forecast_kwargs,
    expected_n_ens_members,
    n_timesteps,
    converter,
    metadata,
    max_precip=None,
):
    """Run a blended nowcast and assert the output has the expected shape.

    If max_precip is given, also assert that the forecast (in mm/h) stays below it.
    """
    precip_forecast_dataset = blending.steps.forecast(radar_dataset, **forecast_kwargs)
    precip_var_forecast = precip_forecast_dataset.attrs["precip_var"]
    precip_forecast = precip_forecast_dataset[precip_var_forecast].values

    assert precip_forecast.ndim == 4, "Wrong amount of dimensions in forecast output"
    assert precip_forecast.shape[0] == expected_n_ens_members, (
        "Wrong amount of output ensemble members in forecast output"
    )
    assert precip_forecast.shape[1] == n_timesteps, (
        "Wrong amount of output time steps in forecast output"
    )

    # Transform the data back into mm/h
    precip_forecast_dataset = converter(precip_forecast_dataset)
    precip_var_forecast = precip_forecast_dataset.attrs["precip_var"]
    precip_forecast = precip_forecast_dataset[precip_var_forecast].values

    assert precip_forecast.ndim == 4, (
        "Wrong amount of dimensions in converted forecast output"
    )
    assert precip_forecast.shape[0] == expected_n_ens_members, (
        "Wrong amount of output ensemble members in converted forecast output"
    )
    assert precip_forecast.shape[1] == n_timesteps, (
        "Wrong amount of output time steps in converted forecast output"
    )
    if max_precip is not None:
        assert np.nanmax(precip_forecast) < max_precip, (
            "Forecast precipitation values exploded (see #579)"
        )


steps_arg_names = (
    "n_models",
    "timesteps",
    "n_ens_members",
    "n_cascade_levels",
    "nowcasting_method",
    "mask_method",
    "probmatching_method",
    "blend_nwp_members",
    "weights_method",
    "decomposed_nwp",
    "expected_n_ens_members",
    "zero_radar",
    "zero_nwp",
    "smooth_radar_mask_range",
    "resample_distribution",
    "vel_pert_method",
    "max_mask_rim",
    "timestep_start_full_nwp_weight",
    "low_rain_fraction",
)


@pytest.mark.parametrize(steps_arg_names, steps_arg_values)
def test_steps_blending(
    n_models,
    timesteps,
    n_ens_members,
    n_cascade_levels,
    nowcasting_method,
    mask_method,
    probmatching_method,
    blend_nwp_members,
    weights_method,
    decomposed_nwp,
    expected_n_ens_members,
    zero_radar,
    zero_nwp,
    smooth_radar_mask_range,
    resample_distribution,
    vel_pert_method,
    max_mask_rim,
    timestep_start_full_nwp_weight,
    low_rain_fraction,
):
    pytest.importorskip("cv2")

    ###
    # The input data
    ###
    # Initialise dummy NWP data
    if not isinstance(timesteps, int):
        n_timesteps = len(timesteps)
        last_timestep = timesteps[-1]
    else:
        n_timesteps = timesteps
        last_timestep = timesteps

    nwp_precip = np.zeros((n_models, last_timestep + 1, 200, 200))

    if not zero_nwp:
        for n_model in range(n_models):
            for i in range(nwp_precip.shape[1]):
                nwp_precip[n_model, i, 30:185, 30 + 1 * (i + 1) * n_model] = 0.1
                nwp_precip[n_model, i, 30:185, 31 + 1 * (i + 1) * n_model] = 0.1
                nwp_precip[n_model, i, 30:185, 32 + 1 * (i + 1) * n_model] = 1.0
                nwp_precip[n_model, i, 30:185, 33 + 1 * (i + 1) * n_model] = 5.0
                nwp_precip[n_model, i, 30:185, 34 + 1 * (i + 1) * n_model] = 5.0
                nwp_precip[n_model, i, 30:185, 35 + 1 * (i + 1) * n_model] = 4.5
                nwp_precip[n_model, i, 30:185, 36 + 1 * (i + 1) * n_model] = 4.5
                nwp_precip[n_model, i, 30:185, 37 + 1 * (i + 1) * n_model] = 4.0
                nwp_precip[n_model, i, 30:185, 38 + 1 * (i + 1) * n_model] = 2.0
                nwp_precip[n_model, i, 30:185, 39 + 1 * (i + 1) * n_model] = 1.0
                nwp_precip[n_model, i, 30:185, 40 + 1 * (i + 1) * n_model] = 0.5
                nwp_precip[n_model, i, 30:185, 41 + 1 * (i + 1) * n_model] = 0.1

    # Define dummy nowcast input data
    radar_precip = np.zeros((3, 200, 200))

    if not zero_radar:
        for i in range(2):
            radar_precip[i, 5:150, 30 + 1 * i] = 0.1
            radar_precip[i, 5:150, 31 + 1 * i] = 0.5
            radar_precip[i, 5:150, 32 + 1 * i] = 0.5
            radar_precip[i, 5:150, 33 + 1 * i] = 5.0
            radar_precip[i, 5:150, 34 + 1 * i] = 5.0
            radar_precip[i, 5:150, 35 + 1 * i] = 4.5
            radar_precip[i, 5:150, 36 + 1 * i] = 4.5
            radar_precip[i, 5:150, 37 + 1 * i] = 4.0
            radar_precip[i, 5:150, 38 + 1 * i] = 1.0
            radar_precip[i, 5:150, 39 + 1 * i] = 0.5
            radar_precip[i, 5:150, 40 + 1 * i] = 0.5
            radar_precip[i, 5:150, 41 + 1 * i] = 0.1
        radar_precip[2, 30:155, 30 + 1 * 2] = 0.1
        radar_precip[2, 30:155, 31 + 1 * 2] = 0.1
        radar_precip[2, 30:155, 32 + 1 * 2] = 1.0
        radar_precip[2, 30:155, 33 + 1 * 2] = 5.0
        radar_precip[2, 30:155, 34 + 1 * 2] = 5.0
        radar_precip[2, 30:155, 35 + 1 * 2] = 4.5
        radar_precip[2, 30:155, 36 + 1 * 2] = 4.5
        radar_precip[2, 30:155, 37 + 1 * 2] = 4.0
        radar_precip[2, 30:155, 38 + 1 * 2] = 2.0
        radar_precip[2, 30:155, 39 + 1 * 2] = 1.0
        radar_precip[2, 30:155, 40 + 1 * 3] = 0.5
        radar_precip[2, 30:155, 41 + 1 * 3] = 0.1

    if low_rain_fraction:
        # Keep only a thin strip of the rain band: ~0.15% of the domain is rainy
        radar_precip[:, :100, :] = 0.0
        radar_precip[:, 105:, :] = 0.0

    precip_nowcast = np.zeros((n_ens_members, last_timestep + 1, 200, 200))

    if nowcasting_method == "external_nowcast_ens":
        nowcasting_method = "external_nowcast"
        for n_ens_member in range(n_ens_members):
            for i in range(precip_nowcast.shape[1]):
                precip_nowcast[
                    n_ens_member, i, 30:165, 30 + 1 * (i + 1) * n_ens_member
                ] = 0.1
                precip_nowcast[
                    n_ens_member, i, 30:165, 31 + 1 * (i + 1) * n_ens_member
                ] = 0.5
                precip_nowcast[
                    n_ens_member, i, 30:165, 32 + 1 * (i + 1) * n_ens_member
                ] = 0.5
                precip_nowcast[
                    n_ens_member, i, 30:165, 33 + 1 * (i + 1) * n_ens_member
                ] = 5.0
                precip_nowcast[
                    n_ens_member, i, 30:165, 34 + 1 * (i + 1) * n_ens_member
                ] = 5.0
                precip_nowcast[
                    n_ens_member, i, 30:165, 35 + 1 * (i + 1) * n_ens_member
                ] = 4.5
                precip_nowcast[
                    n_ens_member, i, 30:165, 36 + 1 * (i + 1) * n_ens_member
                ] = 4.5
                precip_nowcast[
                    n_ens_member, i, 30:165, 37 + 1 * (i + 1) * n_ens_member
                ] = 4.0
                precip_nowcast[
                    n_ens_member, i, 30:165, 38 + 1 * (i + 1) * n_ens_member
                ] = 1.0
                precip_nowcast[
                    n_ens_member, i, 30:165, 39 + 1 * (i + 1) * n_ens_member
                ] = 0.5
                precip_nowcast[
                    n_ens_member, i, 30:165, 40 + 1 * (i + 1) * n_ens_member
                ] = 0.5
                precip_nowcast[
                    n_ens_member, i, 30:165, 41 + 1 * (i + 1) * n_ens_member
                ] = 0.1
        if n_ens_members < expected_n_ens_members:
            n_ens_members = expected_n_ens_members

    elif nowcasting_method == "external_nowcast_det":
        nowcasting_method = "external_nowcast"
        for i in range(precip_nowcast.shape[1]):
            precip_nowcast[0, i, 30:165, 30 + 1 * i] = 0.1
            precip_nowcast[0, i, 30:165, 31 + 1 * i] = 0.5
            precip_nowcast[0, i, 30:165, 32 + 1 * i] = 0.5
            precip_nowcast[0, i, 30:165, 33 + 1 * i] = 5.0
            precip_nowcast[0, i, 30:165, 34 + 1 * i] = 5.0
            precip_nowcast[0, i, 30:165, 35 + 1 * i] = 4.5
            precip_nowcast[0, i, 30:165, 36 + 1 * i] = 4.5
            precip_nowcast[0, i, 30:165, 37 + 1 * i] = 4.0
            precip_nowcast[0, i, 30:165, 38 + 1 * i] = 1.0
            precip_nowcast[0, i, 30:165, 39 + 1 * i] = 0.5
            precip_nowcast[0, i, 30:165, 40 + 1 * i] = 0.5
            precip_nowcast[0, i, 30:165, 41 + 1 * i] = 0.1

    metadata = dict()
    metadata["unit"] = "mm"
    metadata["cartesian_unit"] = "km"
    metadata["accutime"] = 5.0
    metadata["zerovalue"] = 0.0
    metadata["threshold"] = 0.01
    metadata["zr_a"] = 200.0
    metadata["zr_b"] = 1.6
    metadata["x1"] = 0.0
    metadata["x2"] = 200.0
    metadata["y1"] = 0.0
    metadata["y2"] = 200.0
    metadata["yorigin"] = "lower"
    metadata["institution"] = "test"
    metadata["projection"] = (
        "+proj=lcc +lon_0=4.55 +lat_1=50.8 +lat_2=50.8 +a=6371229 +es=0 +lat_0=50.8 +x_0=365950 +y_0=-365950.000000001"
    )

    # Also set the outdir_path, clim_kwargs and mask_kwargs
    outdir_path_skill = "./tmp/"
    if n_models == 1:
        clim_kwargs = None
    else:
        clim_kwargs = dict({"n_models": n_models, "window_length": 30})

    if max_mask_rim is not None:
        mask_kwargs = dict({"mask_rim": 10, "max_mask_rim": max_mask_rim})
    else:
        mask_kwargs = None

    ###
    # First threshold the data and convert it to dBR
    ###
    # threshold the data
    radar_precip[radar_precip < metadata["threshold"]] = 0.0
    nwp_precip[nwp_precip < metadata["threshold"]] = 0.0

    radar_dataset = convert_input_to_xarray_dataset(
        radar_precip,
        None,
        metadata,
        datetime.fromisoformat("2021-07-04T11:50:00.000000000"),
        300,
    )
    model_dataset = convert_input_to_xarray_dataset(
        nwp_precip,
        None,
        metadata,
        datetime.fromisoformat("2021-07-04T12:00:00.000000000"),
        300,
    )
    # convert the data
    converter = pysteps.utils.get_method("mm/h")
    radar_dataset = converter(radar_dataset)
    model_dataset = converter(model_dataset)

    # transform the data
    transformer = pysteps.utils.get_method("dB")
    radar_dataset = transformer(radar_dataset)
    model_dataset = transformer(model_dataset)

    if nowcasting_method == "external_nowcast":
        # Like the nowcasting methods, the external nowcast only contains the
        # forecast lead times, not the issue time
        nowcast_dataset = convert_input_to_xarray_dataset(
            precip_nowcast[:, 1:],
            None,
            metadata,
            datetime.fromisoformat("2021-07-04T12:05:00.000000000"),
            300,
        )
        nowcast_dataset = transformer(converter(nowcast_dataset))
    else:
        nowcast_dataset = None

    radar_precip_var = radar_dataset.attrs["precip_var"]
    model_precip_var = model_dataset.attrs["precip_var"]

    # set NaN equal to zero
    radar_dataset[radar_precip_var].data[
        ~np.isfinite(radar_dataset[radar_precip_var].values)
    ] = radar_dataset[radar_precip_var].attrs["zerovalue"]
    model_dataset[model_precip_var].data[
        ~np.isfinite(model_dataset[model_precip_var].values)
    ] = model_dataset[model_precip_var].attrs["zerovalue"]

    assert np.any(~np.isfinite(radar_dataset[radar_precip_var].values)) == False, (
        "There are still infinite values in the input radar data"
    )
    assert np.any(~np.isfinite(model_dataset[radar_precip_var].values)) == False, (
        "There are still infinite values in the NWP data"
    )

    ###
    # Decompose the R_NWP data
    ###

    radar_precip = radar_dataset[radar_precip_var].values

    oflow_method = pysteps.motion.get_method("lucaskanade")
    nwp_preproc_dataset = preprocess_nwp_data(
        model_dataset,
        oflow_method,
        "test",
        None,
        decomposed_nwp,
        {"num_cascade_levels": n_cascade_levels},
    )

    ###
    # Determine the velocity fields
    ###
    radar_dataset_w_velocity = oflow_method(radar_dataset)

    ###
    # Shared forecast kwargs
    ###
    forecast_kwargs = dict(
        model_dataset=nwp_preproc_dataset,
        precip_nowcast=nowcast_dataset,
        nowcasting_method=nowcasting_method,
        timesteps=timesteps,
        timestep=5.0,
        issuetime=datetime.fromisoformat("2021-07-04T12:00:00.000000000"),
        n_ens_members=n_ens_members,
        n_cascade_levels=n_cascade_levels,
        blend_nwp_members=blend_nwp_members,
        precip_thr=metadata["threshold"],
        kmperpixel=1.0,
        extrap_method="semilagrangian",
        decomp_method="fft",
        bandpass_filter_method="gaussian",
        noise_method="nonparametric",
        noise_stddev_adj="auto",
        ar_order=2,
        vel_pert_method=vel_pert_method,
        weights_method=weights_method,
        timestep_start_full_nwp_weight=timestep_start_full_nwp_weight,
        conditional=False,
        probmatching_method=probmatching_method,
        mask_method=mask_method,
        resample_distribution=resample_distribution,
        smooth_radar_mask_range=smooth_radar_mask_range,
        callback=None,
        return_output=True,
        seed=42,
        num_workers=1,
        fft_method="numpy",
        domain="spatial",
        outdir_path_skill=outdir_path_skill,
        extrap_kwargs=None,
        filter_kwargs=None,
        noise_kwargs=None,
        vel_pert_kwargs=None,
        clim_kwargs=clim_kwargs,
        mask_kwargs=mask_kwargs,
        measure_time=False,
    )

    ###
    # The blending
    ###
    # Test with full radar data
    run_and_assert_forecast(
        radar_dataset_w_velocity,
        forecast_kwargs,
        expected_n_ens_members,
        n_timesteps,
        converter,
        metadata,
        max_precip=1000.0 if low_rain_fraction else None,
    )


def _make_external_nowcast_weight_inputs():
    """Build small dummy radar, NWP and external-nowcast fields plus the shared
    forecast kwargs used by the external-nowcast weight regression tests.

    Returns ``(radar_dataset_w_velocity, precip_nowcast, common_kwargs)`` where
    ``common_kwargs`` omits ``model_dataset``, ``precip_nowcast``, ``nowcasting_method``
    and ``noise_method`` so each test can set those per run.
    """
    n_cascade_levels = 6
    timesteps = 8

    nwp_precip = np.zeros((1, timesteps + 1, 200, 200))
    for i in range(nwp_precip.shape[1]):
        nwp_precip[0, i, 30:185, 30 + i] = 0.1
        nwp_precip[0, i, 30:185, 31 + i] = 0.1
        nwp_precip[0, i, 30:185, 32 + i] = 1.0
        nwp_precip[0, i, 30:185, 33 + i] = 5.0
        nwp_precip[0, i, 30:185, 34 + i] = 5.0
        nwp_precip[0, i, 30:185, 35 + i] = 4.5
        nwp_precip[0, i, 30:185, 36 + i] = 4.5
        nwp_precip[0, i, 30:185, 37 + i] = 4.0
        nwp_precip[0, i, 30:185, 38 + i] = 2.0
        nwp_precip[0, i, 30:185, 39 + i] = 1.0

    radar_precip = np.zeros((3, 200, 200))
    for i in range(3):
        radar_precip[i, 5:150, 30 + i] = 0.1
        radar_precip[i, 5:150, 31 + i] = 0.5
        radar_precip[i, 5:150, 32 + i] = 0.5
        radar_precip[i, 5:150, 33 + i] = 5.0
        radar_precip[i, 5:150, 34 + i] = 5.0
        radar_precip[i, 5:150, 35 + i] = 4.5
        radar_precip[i, 5:150, 36 + i] = 4.5
        radar_precip[i, 5:150, 37 + i] = 4.0
        radar_precip[i, 5:150, 38 + i] = 1.0
        radar_precip[i, 5:150, 39 + i] = 0.5

    precip_nowcast = np.zeros((1, timesteps + 1, 200, 200))
    for i in range(precip_nowcast.shape[1]):
        precip_nowcast[0, i, 30:165, 30 + i] = 0.1
        precip_nowcast[0, i, 30:165, 31 + i] = 0.5
        precip_nowcast[0, i, 30:165, 32 + i] = 0.5
        precip_nowcast[0, i, 30:165, 33 + i] = 5.0
        precip_nowcast[0, i, 30:165, 34 + i] = 5.0
        precip_nowcast[0, i, 30:165, 35 + i] = 4.5
        precip_nowcast[0, i, 30:165, 36 + i] = 4.5
        precip_nowcast[0, i, 30:165, 37 + i] = 4.0
        precip_nowcast[0, i, 30:165, 38 + i] = 1.0

    metadata = dict(
        unit="mm",
        cartesian_unit="km",
        accutime=5.0,
        zerovalue=0.0,
        threshold=0.01,
        zr_a=200.0,
        zr_b=1.6,
        x1=0.0,
        x2=200.0,
        y1=0.0,
        y2=200.0,
        yorigin="lower",
        institution="test",
        projection=(
            "+proj=lcc +lon_0=4.55 +lat_1=50.8 +lat_2=50.8 +a=6371229 +es=0 "
            "+lat_0=50.8 +x_0=365950 +y_0=-365950.000000001"
        ),
    )

    radar_precip[radar_precip < metadata["threshold"]] = 0.0
    nwp_precip[nwp_precip < metadata["threshold"]] = 0.0
    precip_nowcast[precip_nowcast < metadata["threshold"]] = 0.0

    issuetime = datetime.strptime("202112012355", "%Y%m%d%H%M")

    radar_dataset = convert_input_to_xarray_dataset(
        radar_precip, None, metadata, issuetime - timedelta(minutes=10), 300
    )
    model_dataset = convert_input_to_xarray_dataset(
        nwp_precip, None, metadata, issuetime, 300
    )
    nowcast_dataset = convert_input_to_xarray_dataset(
        precip_nowcast, None, metadata, issuetime, 300
    )

    converter = pysteps.utils.get_method("mm/h")
    radar_dataset = converter(radar_dataset)
    model_dataset = converter(model_dataset)
    nowcast_dataset = converter(nowcast_dataset)

    transformer = pysteps.utils.get_method("dB")
    radar_dataset = transformer(radar_dataset)
    model_dataset = transformer(model_dataset)
    nowcast_dataset = transformer(nowcast_dataset)

    radar_precip_var = radar_dataset.attrs["precip_var"]
    model_precip_var = model_dataset.attrs["precip_var"]
    nowcast_precip_var = nowcast_dataset.attrs["precip_var"]

    radar_dataset[radar_precip_var].data[
        ~np.isfinite(radar_dataset[radar_precip_var].values)
    ] = radar_dataset[radar_precip_var].attrs["zerovalue"]
    model_dataset[model_precip_var].data[
        ~np.isfinite(model_dataset[model_precip_var].values)
    ] = model_dataset[model_precip_var].attrs["zerovalue"]
    nowcast_dataset[nowcast_precip_var].data[
        ~np.isfinite(nowcast_dataset[nowcast_precip_var].values)
    ] = nowcast_dataset[nowcast_precip_var].attrs["zerovalue"]

    # Like the nowcasting methods, the external nowcast only contains the
    # forecast lead times, not the issue time
    precip_nowcast = nowcast_dataset.isel(time=slice(1, None))

    oflow_method = pysteps.motion.get_method("lucaskanade")
    nwp_preproc_dataset = preprocess_nwp_data(
        model_dataset,
        oflow_method,
        "test",
        None,
        False,
        {"num_cascade_levels": n_cascade_levels},
    )
    radar_dataset_w_velocity = oflow_method(radar_dataset)

    common_kwargs = dict(
        model_dataset=nwp_preproc_dataset,
        timesteps=timesteps,
        timestep=5.0,
        issuetime=issuetime,
        n_ens_members=1,
        n_cascade_levels=n_cascade_levels,
        blend_nwp_members=False,
        precip_thr=metadata["threshold"],
        kmperpixel=1.0,
        extrap_method="semilagrangian",
        decomp_method="fft",
        bandpass_filter_method="gaussian",
        noise_stddev_adj="auto",
        ar_order=2,
        vel_pert_method=None,
        weights_method="bps",
        conditional=False,
        probmatching_method=None,
        mask_method=None,
        resample_distribution=False,
        smooth_radar_mask_range=0,
        callback=None,
        return_output=True,
        seed=42,
        num_workers=1,
        fft_method="numpy",
        domain="spatial",
        outdir_path_skill="./tmp/",
        clim_kwargs=None,
        measure_time=False,
    )

    return radar_dataset_w_velocity, precip_nowcast, common_kwargs


def _capture_full_blend_weights(forecast_kwargs):
    """Run a blended forecast and return the weights passed to the full-blend
    ``blend_cascades`` calls.

    ``__blend_cascades`` calls ``blend_cascades`` twice per member/subtimestep:
    once with all components (the full blend) and once with the first
    (nowcast/extrapolation) component dropped (the model-only blend, one fewer
    row). The full-blend calls are the ones with the maximum number of rows.
    """
    original = blending.utils.blend_cascades
    captured = []

    def wrapper(cascades_norm, weights):
        captured.append(np.asarray(weights).copy())
        return original(cascades_norm=cascades_norm, weights=weights)

    blending.utils.blend_cascades = wrapper
    try:
        blending.steps.forecast(**forecast_kwargs)
    finally:
        blending.utils.blend_cascades = original

    n_rows = max(w.shape[0] for w in captured)
    return [w for w in captured if w.shape[0] == n_rows]


def test_steps_blending_external_nowcast_weight_distribution():
    """Regression test for the external-nowcast blending weights (no noise).

    Blending a precomputed (external) nowcast with noise disabled must give the
    NWP component the same variance share as the standard STEPS path, where the
    radar side is split over a separate extrapolation and noise cascade. Both
    paths compute the same extrapolation and NWP skill, and BPS weights are
    L2-normalized (sum of squares == 1), so the radar-side and NWP variance
    shares fed to ``blend_cascades`` must match.

    The external path folds the noise weight into the nowcast component in
    quadrature (w_nowcast**2 = w_extrap**2 + w_noise**2). Simply dropping the
    noise weight and L1-renormalizing (the previous behaviour) inflated the NWP
    share and collapsed the forecast onto the NWP far too quickly.
    """
    pytest.importorskip("cv2")

    radar_dataset_w_velocity, precip_nowcast, common_kwargs = (
        _make_external_nowcast_weight_inputs()
    )

    def variance_shares(weights_list, has_noise):
        radar_side, nwp_side = [], []
        for w in weights_list:
            if has_noise:
                # [w_extrap, w_nwp..., w_noise]
                radar_side.append(w[0] ** 2 + w[-1] ** 2)
                nwp_side.append(np.sum(w[1:-1] ** 2, axis=0))
            else:
                # [w_nowcast, w_nwp...] with the noise weight folded in
                radar_side.append(w[0] ** 2)
                nwp_side.append(np.sum(w[1:] ** 2, axis=0))
        return np.array(radar_side), np.array(nwp_side)

    # Standard STEPS path: separate extrapolation + noise cascades.
    normal_weights = _capture_full_blend_weights(
        dict(
            radar_dataset=radar_dataset_w_velocity.copy(deep=True),
            nowcasting_method="steps",
            noise_method="nonparametric",
            **common_kwargs,
        )
    )
    normal_radar, normal_nwp = variance_shares(normal_weights, has_noise=True)

    # External-nowcast path with noise disabled.
    external_weights = _capture_full_blend_weights(
        dict(
            radar_dataset=radar_dataset_w_velocity.copy(deep=True),
            precip_nowcast=precip_nowcast,
            nowcasting_method="external_nowcast",
            noise_method=None,
            **common_kwargs,
        )
    )
    external_radar, external_nwp = variance_shares(external_weights, has_noise=False)

    assert normal_nwp.size > 0, "No full-blend weights were captured"
    assert normal_nwp.shape == external_nwp.shape, (
        "The two paths produced a different number/shape of blend weights"
    )

    # The NWP (and thus radar-side) variance share must be identical between
    # the standard and external-nowcast paths at every blend call and scale.
    np.testing.assert_allclose(external_nwp, normal_nwp, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(external_radar, normal_radar, rtol=1e-6, atol=1e-8)


def test_steps_blending_external_nowcast_with_noise_weight_distribution():
    """Regression test for a deterministic external nowcast blended *with* noise.

    When a deterministic (e.g. advection-only) external nowcast is provided and
    ``noise_method`` is left enabled, the separate stochastic noise cascade is
    still generated - exactly as in the standard STEPS path - and the external
    nowcast merely substitutes the extrapolation cascade values. The AR fit
    (``PHI``), extrapolation skill and NWP skill are computed from the radar
    regardless of the external nowcast, so the full three-component weights
    ``[w_extrap/nowcast, w_nwp, w_noise]`` must be identical to the standard
    path, component-for-component.
    """
    pytest.importorskip("cv2")

    radar_dataset_w_velocity, precip_nowcast, common_kwargs = (
        _make_external_nowcast_weight_inputs()
    )

    # Standard STEPS path.
    normal_weights = _capture_full_blend_weights(
        dict(
            radar_dataset=radar_dataset_w_velocity.copy(deep=True),
            nowcasting_method="steps",
            noise_method="nonparametric",
            **common_kwargs,
        )
    )

    # External deterministic nowcast, but with the noise cascade left enabled.
    external_weights = _capture_full_blend_weights(
        dict(
            radar_dataset=radar_dataset_w_velocity.copy(deep=True),
            precip_nowcast=precip_nowcast,
            nowcasting_method="external_nowcast",
            noise_method="nonparametric",
            **common_kwargs,
        )
    )

    assert len(normal_weights) > 0, "No full-blend weights were captured"
    assert len(normal_weights) == len(external_weights), (
        "The two paths produced a different number of blend weights"
    )

    # Both paths use the full three-component weights, so they must match
    # exactly (extrapolation, NWP and noise weights alike).
    for w_normal, w_external in zip(normal_weights, external_weights):
        assert w_normal.shape[0] == 3
        assert w_external.shape[0] == 3
        np.testing.assert_allclose(w_external, w_normal, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("ar_order", [1, 2])
def test_steps_blending_partial_zero_radar(ar_order):
    """Test that a forecast succeeds when only the 2 latest radar frames have
    precipitation (initiating cell corner case that produces NaN autocorrelations
    for the earlier, all-zero cascade levels)."""
    pytest.importorskip("cv2")

    n_timesteps = 3
    metadata = dict(
        unit="mm",
        cartesian_unit="km",
        accutime=5.0,
        zerovalue=0.0,
        threshold=0.01,
        zr_a=200.0,
        zr_b=1.6,
        x1=0.0,
        x2=200.0,
        y1=0.0,
        y2=200.0,
        yorigin="lower",
        institution="test",
        projection=(
            "+proj=lcc +lon_0=4.55 +lat_1=50.8 +lat_2=50.8 +a=6371229 +es=0 "
            "+lat_0=50.8 +x_0=365950 +y_0=-365950.000000001"
        ),
    )

    # Build minimal NWP data (1 model, 4 time steps)
    nwp_precip = np.zeros((1, n_timesteps + 1, 200, 200))
    for i in range(nwp_precip.shape[1]):
        nwp_precip[0, i, 30:185, 32 + i] = 1.0
        nwp_precip[0, i, 30:185, 33 + i] = 5.0
        nwp_precip[0, i, 30:185, 34 + i] = 5.0
        nwp_precip[0, i, 30:185, 35 + i] = 4.5

    # Build radar data: only the latest (most recent) frame has precipitation
    radar_precip = np.zeros((3, 200, 200))
    radar_precip[-2, 40:125, 30] = 0.5
    radar_precip[-2, 40:125, 31] = 4.5
    radar_precip[-2, 40:125, 32] = 4.0
    radar_precip[-2, 40:125, 33] = 2.0
    radar_precip[-1, 30:155, 32] = 1.0
    radar_precip[-1, 30:155, 33] = 5.0
    radar_precip[-1, 30:155, 34] = 5.0
    radar_precip[-1, 30:155, 35] = 4.5

    # Threshold the data
    radar_precip[radar_precip < metadata["threshold"]] = 0.0
    nwp_precip[nwp_precip < metadata["threshold"]] = 0.0

    issuetime = datetime.strptime("202112012355", "%Y%m%d%H%M")

    radar_dataset = convert_input_to_xarray_dataset(
        radar_precip, None, metadata, issuetime - timedelta(minutes=10), 300
    )
    model_dataset = convert_input_to_xarray_dataset(
        nwp_precip, None, metadata, issuetime, 300
    )

    # convert the data
    converter = pysteps.utils.get_method("mm/h")
    radar_dataset = converter(radar_dataset)
    model_dataset = converter(model_dataset)

    # transform the data
    transformer = pysteps.utils.get_method("dB")
    radar_dataset = transformer(radar_dataset)
    model_dataset = transformer(model_dataset)

    radar_precip_var = radar_dataset.attrs["precip_var"]
    model_precip_var = model_dataset.attrs["precip_var"]

    # set NaN equal to zero
    radar_dataset[radar_precip_var].data[
        ~np.isfinite(radar_dataset[radar_precip_var].values)
    ] = radar_dataset[radar_precip_var].attrs["zerovalue"]
    model_dataset[model_precip_var].data[
        ~np.isfinite(model_dataset[model_precip_var].values)
    ] = model_dataset[model_precip_var].attrs["zerovalue"]

    n_cascade_levels = 6

    oflow_method = pysteps.motion.get_method("lucaskanade")
    nwp_preproc_dataset = preprocess_nwp_data(
        model_dataset,
        oflow_method,
        "test",
        None,
        False,
        {"num_cascade_levels": n_cascade_levels},
    )
    radar_dataset_w_velocity = oflow_method(radar_dataset)

    run_and_assert_forecast(
        radar_dataset_w_velocity,
        dict(
            model_dataset=nwp_preproc_dataset,
            timesteps=n_timesteps,
            timestep=5.0,
            issuetime=issuetime,
            n_ens_members=1,
            n_cascade_levels=n_cascade_levels,
            blend_nwp_members=False,
            precip_thr=metadata["threshold"],
            kmperpixel=1.0,
            extrap_method="semilagrangian",
            decomp_method="fft",
            bandpass_filter_method="gaussian",
            noise_method="nonparametric",
            noise_stddev_adj="auto",
            ar_order=ar_order,
            vel_pert_method=None,
            weights_method="bps",
            conditional=False,
            probmatching_method=None,
            mask_method="incremental",
            resample_distribution=False,
            smooth_radar_mask_range=0,
            callback=None,
            return_output=True,
            seed=42,
            num_workers=1,
            fft_method="numpy",
            domain="spatial",
            outdir_path_skill="./tmp/",
            extrap_kwargs=None,
            filter_kwargs=None,
            noise_kwargs=None,
            vel_pert_kwargs=None,
            clim_kwargs=None,
            mask_kwargs=None,
            measure_time=False,
        ),
        expected_n_ens_members=1,
        n_timesteps=n_timesteps,
        converter=converter,
        metadata=metadata,
    )


def test_steps_blending_external_nowcast_dataset():
    """The external nowcast is a dataset: check the accepted forms and the errors."""
    pytest.importorskip("cv2")
    pytest.importorskip("netCDF4")

    radar_dataset_w_velocity, precip_nowcast, common_kwargs = (
        _make_external_nowcast_weight_inputs()
    )

    def run(nowcast):
        forecast = blending.steps.forecast(
            radar_dataset_w_velocity.copy(deep=True),
            precip_nowcast=nowcast,
            nowcasting_method="external_nowcast",
            noise_method=None,
            **common_kwargs,
        )
        return forecast[forecast.attrs["precip_var"]].values

    # A deterministic nowcast does not need an ensemble dimension
    np.testing.assert_array_equal(
        run(precip_nowcast.isel(ens_number=0)), run(precip_nowcast)
    )

    with pytest.raises(ValueError, match="lead times"):
        run(precip_nowcast.isel(time=slice(None, -1)))

    with pytest.raises(ValueError, match="transform"):
        run(pysteps.utils.get_method("dB")(precip_nowcast, inverse=True))

    other_zerovalue = precip_nowcast.copy(deep=True)
    other_zerovalue[other_zerovalue.attrs["precip_var"]].attrs["zerovalue"] -= 5.0
    with pytest.raises(ValueError, match="zerovalue"):
        run(other_zerovalue)

    with pytest.raises(ValueError, match="x coordinates"):
        run(precip_nowcast.assign_coords(x=precip_nowcast.x + 1000.0))


def test_external_nowcast_to_array_selects_requested_lead_times():
    """The external nowcast must provide exactly the requested lead times, in
    order, whether the request is contiguous or sparse and whether the input
    contains additional timestamps."""
    proj = "+proj=stere +lat_0=90 +lat_ts=60 +lon_0=10 +a=6378137 +b=6356752"
    ny, nx = 4, 4
    y = 1000.0 * (np.arange(ny) + 0.5)
    x = 1000.0 * (np.arange(nx) + 0.5)

    def build_dataset(times, values, ensemble):
        dims = ("ens_number", "time", "y", "x") if ensemble else ("time", "y", "x")
        coords = {
            "time": times,
            "y": ("y", y, {"stepsize": 1000.0, "units": "m"}),
            "x": ("x", x, {"stepsize": 1000.0, "units": "m"}),
        }
        if ensemble:
            coords["ens_number"] = np.arange(values.shape[0])
        da = xr.DataArray(
            values,
            dims=dims,
            coords=coords,
            name="precip",
            attrs={"units": "mm/h", "threshold": 0.1, "zerovalue": 0.0},
        )
        ds = xr.Dataset({"precip": da})
        ds.attrs = {"projection": proj, "precip_var": "precip", "cartesian_unit": "m"}
        return ds

    radar = build_dataset(300.0 * np.arange(1, 6), np.zeros((5, ny, nx)), False)

    # One distinct constant field per timestamp: the field for the timestamp
    # t is filled with t, so any wrong selection shows up in the values
    all_times = 300.0 * np.arange(1, 7)
    nowcast_values = np.ones((2, 6, ny, nx)) * all_times[None, :, None, None]
    nowcast = build_dataset(all_times, nowcast_values, ensemble=True)

    lead_times = 300.0 * np.arange(1, 6)

    # Contiguous request: all lead times, selected with a slice
    result = _external_nowcast_to_array(nowcast, radar, lead_times)
    assert result.shape == (2, 5, ny, nx)
    np.testing.assert_array_equal(result, nowcast_values[:, :5])

    # Sparse request: only a subset of the available timestamps, which cannot
    # be selected with a slice
    sparse_lead_times = lead_times[[0, 2]]
    result = _external_nowcast_to_array(nowcast, radar, sparse_lead_times)
    assert result.shape == (2, 2, ny, nx)
    np.testing.assert_array_equal(result, nowcast_values[:, [0, 2]])

    # A requested lead time that is missing in the input raises
    with pytest.raises(ValueError, match="missing"):
        _external_nowcast_to_array(nowcast, radar, np.append(lead_times, 3000.0))

    # A deterministic nowcast gets an ensemble axis
    result = _external_nowcast_to_array(
        build_dataset(all_times, nowcast_values[0], False), radar, lead_times
    )
    assert result.shape == (1, 5, ny, nx)
    np.testing.assert_array_equal(result[0], nowcast_values[0, :5])


def test_steps_blending_external_nowcast_spn_no_noise():
    """Regression test for SPN blending with an external nowcast and no noise.

    When ``nowcasting_method="external_nowcast"`` and ``noise_method=None``,
    ``cascade_stack_all_components`` omits the noise cascade. The SPN weights
    path must keep all non-noise components when building the covariance matrix
    and still allocate the trailing noise weight row, for both single-NWP and
    multi-member (``blend_nwp_members=True``) configurations.
    """
    pytest.importorskip("cv2")

    radar_dataset_w_velocity, precip_nowcast, common_kwargs = (
        _make_external_nowcast_weight_inputs()
    )
    n_timesteps = common_kwargs["timesteps"]
    n_cascade_levels = common_kwargs["n_cascade_levels"]

    # Single NWP model (blend_nwp_members=False): previously failed with
    # TypeError: len() of unsized object in calculate_weights_spn.
    single_kwargs = dict(
        radar_dataset=radar_dataset_w_velocity.copy(deep=True),
        precip_nowcast=precip_nowcast,
        nowcasting_method="external_nowcast",
        noise_method=None,
        **{**common_kwargs, "weights_method": "spn"},
    )
    single_weights = _capture_full_blend_weights(single_kwargs)
    assert len(single_weights) == n_timesteps
    assert all(w.shape == (2, n_cascade_levels) for w in single_weights)
    assert all(np.all(np.isfinite(w)) for w in single_weights)

    single_forecast = blending.steps.forecast(
        **{
            **single_kwargs,
            "radar_dataset": radar_dataset_w_velocity.copy(deep=True),
        }
    )
    single_precip = single_forecast[single_forecast.attrs["precip_var"]].values
    assert single_precip.shape == (1, n_timesteps, 200, 200)
    assert np.all(np.isfinite(single_precip))

    # Multi-member NWP (blend_nwp_members=True): previously dropped the last
    # NWP member from the SPN covariance matrix.
    model_ds = common_kwargs["model_dataset"]
    ens_dim = [d for d in model_ds.dims if d not in ("time", "y", "x", "scale_level")][
        0
    ]
    model_ds_2 = model_ds.copy(deep=True).assign_coords({ens_dim: [1]})
    model_var = model_ds_2.attrs["precip_var"]
    model_ds_2[model_var] = model_ds_2[model_var].roll(x=5, y=-4, roll_coords=False)
    model_ds_multi = xr.concat([model_ds, model_ds_2], dim=ens_dim)

    nowcast_dim = [d for d in precip_nowcast.dims if d not in ("time", "y", "x")][0]
    nowcast_2 = precip_nowcast.copy(deep=True).assign_coords({nowcast_dim: [1]})
    nowcast_var = nowcast_2.attrs["precip_var"]
    nowcast_2[nowcast_var] = nowcast_2[nowcast_var].roll(x=-3, roll_coords=False)
    precip_nowcast_multi = xr.concat([precip_nowcast, nowcast_2], dim=nowcast_dim)

    multi_kwargs = dict(
        radar_dataset=radar_dataset_w_velocity.copy(deep=True),
        precip_nowcast=precip_nowcast_multi,
        nowcasting_method="external_nowcast",
        noise_method=None,
        **{
            **common_kwargs,
            "model_dataset": model_ds_multi,
            "blend_nwp_members": True,
            "n_ens_members": 2,
            "weights_method": "spn",
        },
    )
    multi_weights = _capture_full_blend_weights(multi_kwargs)
    assert len(multi_weights) == 2 * n_timesteps
    assert all(w.shape == (3, n_cascade_levels) for w in multi_weights)
    assert all(np.all(np.isfinite(w)) for w in multi_weights)

    multi_forecast = blending.steps.forecast(
        **{
            **multi_kwargs,
            "radar_dataset": radar_dataset_w_velocity.copy(deep=True),
        }
    )
    multi_precip = multi_forecast[multi_forecast.attrs["precip_var"]].values
    assert multi_precip.shape == (2, n_timesteps, 200, 200)
    assert np.all(np.isfinite(multi_precip))
