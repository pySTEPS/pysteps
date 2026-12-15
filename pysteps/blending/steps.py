# -*- coding: utf-8 -*-
"""
pysteps.blending.steps
======================

Implementation of the STEPS stochastic blending method as described in
:cite:`BPS2004`, :cite:`BPS2006`, :cite:`SPN2013` and :cite:`Imhoff2023`.
The STEPS blending method consists of the following main steps:

    #. Set the radar rainfall fields in a Lagrangian space.
    #. Perform the cascade decomposition for the input radar rainfall fields.
       The method assumes that the cascade decomposition of the NWP model fields is
       already done prior to calling the function, as the NWP model fields are
       generally not updated with the same frequency (which is more efficient). A
       method to decompose and store the NWP model fields whenever a new NWP model
       field is present, is present in pysteps.blending.utils.preprocess_nwp_data.
    #. Initialize the noise method (this will be bypassed if a deterministic nowcast
       is provided and n_ens_members is 1).
    #. Estimate AR parameters for the extrapolation nowcast and noise cascade.
    #. Initialize all the random generators.
    #. Calculate the initial skill of the NWP model forecasts at t=0.
    #. Start the forecasting loop:
        #. Determine which NWP models will be combined with which nowcast ensemble
           member. The number of output ensemble members equals the maximum number
           of (ensemble) members in the input, which can be either the defined
           number of (nowcast) ensemble members or the number of NWP models/members.
        #. Determine the skill and weights of the forecasting components
           (extrapolation, NWP and noise) for that lead time.
        #. Regress the extrapolation and noise cascades separately to the subsequent
           time step.
        #. Extrapolate the extrapolation and noise cascades to the current time step.
        #. Blend the cascades.
        #. Recompose the cascade to a rainfall field.
        #. Post-processing steps (masking and probability matching, which are
           different from the original blended STEPS implementation).

.. autosummary::
    :toctree: ../generated/

    forecast
    calculate_ratios
    calculate_weights_bps
    calculate_weights_spn
    blend_means_sigmas
"""

import math
import time
from copy import copy, deepcopy
from datetime import datetime
from functools import partial
from multiprocessing.pool import ThreadPool

import numpy as np
import xarray as xr
from scipy.linalg import inv
from scipy.ndimage import binary_dilation, generate_binary_structure, iterate_structure

from pysteps import blending, cascade, extrapolation, noise, utils
from pysteps.nowcasts import utils as nowcast_utils
from pysteps.postprocessing import probmatching
from pysteps.timeseries import autoregression, correlation
from pysteps.utils.check_norain import check_norain, check_previous_radar_obs
from pysteps.xarray_helpers import convert_output_to_xarray_dataset

try:
    import dask

    DASK_IMPORTED = True
except ImportError:
    DASK_IMPORTED = False

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class StepsBlendingConfig:
    """
    Parameters
    ----------

    precip_threshold: float, optional
      Specifies the threshold value for minimum observable precipitation
      intensity. Required if mask_method is not None or conditional is True.
    norain_threshold: float
      Specifies the threshold value for the fraction of rainy (see above) pixels
      in the radar rainfall field below which we consider there to be no rain.
      Depends on the amount of clutter typically present.
      Standard set to 0.0
    kmperpixel: float, optional
      Spatial resolution of the input data (kilometers/pixel). Required if
      vel_pert_method is not None or mask_method is 'incremental'.
    timestep: float
      Time step of the motion vectors (minutes). Required if vel_pert_method is
      not None or mask_method is 'incremental'.
    n_ens_members: int
      The number of ensemble members to generate. This number should always be
      equal to or larger than the number of NWP ensemble members / number of
      NWP models.
    n_cascade_levels: int, optional
      The number of cascade levels to use. Defaults to 6,
      see issue #385 on GitHub.
    blend_nwp_members: bool
      Check if NWP models/members should be used individually, or if all of
      them are blended together per nowcast ensemble member. Standard set to
      false.
    extrapolation_method: str, optional
      Name of the extrapolation method to use. See the documentation of
      :py:mod:`pysteps.extrapolation.interface`.
    decomposition_method: {'fft'}, optional
      Name of the cascade decomposition method to use. See the documentation
      of :py:mod:`pysteps.cascade.interface`.
    bandpass_filter_method: {'gaussian', 'uniform'}, optional
      Name of the bandpass filter method to use with the cascade decomposition.
      See the documentation of :py:mod:`pysteps.cascade.interface`.
    nowcasting_method: {'steps', 'external_nowcast'},
      Name of the nowcasting method used to generate the nowcasts. If an external
      nowcast is provided, the script will use this as input and bypass the
      autoregression and advection of the extrapolation cascade. Defaults to 'steps',
      which follows the method described in :cite:`Imhoff2023`. Note, if
      nowcasting_method is 'external_nowcast', precip_nowcast cannot be None.
      See ``precip_nowcast`` for the two recommended ways of combining an
      external nowcast with the noise generator.
    noise_method: {'parametric','nonparametric','ssft','nested',None}, optional
      Name of the noise generator to use for perturbating the precipitation
      field. See the documentation of :py:mod:`pysteps.noise.interface`. If set to None,
      no noise is generated.
    noise_stddev_adj: {'auto','fixed',None}, optional
      Optional adjustment for the standard deviations of the noise fields added
      to each cascade level. This is done to compensate incorrect std. dev.
      estimates of casace levels due to presence of no-rain areas. 'auto'=use
      the method implemented in :py:func:`pysteps.noise.utils.compute_noise_stddev_adjs`.
      'fixed'= use the formula given in :cite:`BPS2006` (eq. 6), None=disable
      noise std. dev adjustment.
    ar_order: int, optional
      The order of the autoregressive model to use. Must be >= 1.
    velocity_perturbation_method: {'bps',None}, optional
      Name of the noise generator to use for perturbing the advection field. See
      the documentation of :py:mod:`pysteps.noise.interface`. If set to None, the advection
      field is not perturbed.
    weights_method: {'bps','spn'}, optional
      The calculation method of the blending weights. Options are the method
      by :cite:`BPS2006` and the covariance-based method by :cite:`SPN2013`.
      Defaults to bps.
    timestep_start_full_nwp_weight: int, optional.
      The timestep, which should be smaller than timesteps, at which a linear
      transition takes place from the calculated weights to full NWP weight
      (and zero extrapolation and noise weight) to ensure the blending
      procedure becomes equal to the NWP forecast(s) at the last timestep
      of the blending procedure. If not provided, the blending stick to the
      theoretical weights provided by the chosen weights_method for a given
      lead time and skill of each blending component.
    conditional: bool, optional
      If set to True, compute the statistics of the precipitation field
      conditionally by excluding pixels where the values are below the threshold
      precip_thr. This setting does not affect the noise standard deviation
      adjustment (noise_stddev_adj='auto'), which always uses conditional
      statistics (see #579).
    probmatching_method: {'cdf','mean',None}, optional
      Method for matching the statistics of the forecast field with those of
      the most recently observed one. 'cdf'=map the forecast CDF to the observed
      one, 'mean'=adjust only the conditional mean value of the forecast field
      in precipitation areas, None=no matching applied. Using 'mean' requires
      that mask_method is not None.
    mask_method: {'obs','incremental',None}, optional
      The method to use for masking no precipitation areas in the forecast field.
      The masked pixels are set to the minimum value of the observations.
      'obs' = apply precip_thr to the most recently observed precipitation intensity
      field, 'incremental' = iteratively buffer the mask with a certain rate
      (currently it is 1 km/min), None=no masking.
    resample_distribution: bool, optional
      Method to resample the distribution from the extrapolation and NWP cascade as input
      for the probability matching. Not resampling these distributions may lead to losing
      some extremes when the weight of both the extrapolation and NWP cascade is similar.
      Defaults to True.
    smooth_radar_mask_range: int, Default is 0.
      Method to smooth the transition between the radar-NWP-noise blend and the NWP-noise
      blend near the edge of the radar domain (radar mask), where the radar data is either
      not present anymore or is not reliable. If set to 0 (grid cells), this generates a
      normal forecast without smoothing. To create a smooth mask, this range should be a
      positive value, representing a buffer band of a number of pixels by which the mask
      is cropped and smoothed. The smooth radar mask removes the hard edges between NWP
      and radar in the final blended product. Typically, a value between 50 and 100 km
      can be used. 80 km generally gives good results.
    seed: int, optional
      Optional seed number for the random generators.
    num_workers: int, optional
      The number of workers to use for parallel computation. Applicable if dask
      is enabled or pyFFTW is used for computing the FFT. When num_workers>1, it
      is advisable to disable OpenMP by setting the environment variable
      OMP_NUM_THREADS to 1. This avoids slowdown caused by too many simultaneous
      threads.
    fft_method: str, optional
      A string defining the FFT method to use (see FFT methods in
      :py:func:`pysteps.utils.interface.get_method`).
      Defaults to 'numpy' for compatibility reasons. If pyFFTW is installed,
      the recommended method is 'pyfftw'.
    domain: {"spatial", "spectral"}
      If "spatial", all computations are done in the spatial domain (the
      classical STEPS model). If "spectral", the AR(2) models and stochastic
      perturbations are applied directly in the spectral domain to reduce
      memory footprint and improve performance :cite:`PCH2019b`.
    outdir_path_skill: string, optional
      Path to folder where the historical skill are stored. Defaults to
      path_workdir from rcparams. If no path is given, './tmp' will be used.
    extrapolation_kwargs: dict, optional
      Optional dictionary containing keyword arguments for the extrapolation
      method. See the documentation of :py:func:`pysteps.extrapolation.interface`.
    filter_kwargs: dict, optional
      Optional dictionary containing keyword arguments for the filter method.
      See the documentation of :py:mod:`pysteps.cascade.bandpass_filters`.
    noise_kwargs: dict, optional
      Optional dictionary containing keyword arguments for the initializer of
      the noise generator. See the documentation of :py:mod:`pysteps.noise.fftgenerators`.
    velocity_perturbation_kwargs: dict, optional
      Optional dictionary containing keyword arguments 'p_par' and 'p_perp' for
      the initializer of the velocity perturbator. The choice of the optimal
      parameters depends on the domain and the used optical flow method.

      Default parameters from :cite:`BPS2006`:
      p_par  = [10.88, 0.23, -7.68]
      p_perp = [5.76, 0.31, -2.72]

      Parameters fitted to the data (optical flow/domain):

      darts/fmi:
      p_par  = [13.71259667, 0.15658963, -16.24368207]
      p_perp = [8.26550355, 0.17820458, -9.54107834]

      darts/mch:
      p_par  = [24.27562298, 0.11297186, -27.30087471]
      p_perp = [-7.80797846e+01, -3.38641048e-02, 7.56715304e+01]

      darts/fmi+mch:
      p_par  = [16.55447057, 0.14160448, -19.24613059]
      p_perp = [14.75343395, 0.11785398, -16.26151612]

      lucaskanade/fmi:
      p_par  = [2.20837526, 0.33887032, -2.48995355]
      p_perp = [2.21722634, 0.32359621, -2.57402761]

      lucaskanade/mch:
      p_par  = [2.56338484, 0.3330941, -2.99714349]
      p_perp = [1.31204508, 0.3578426, -1.02499891]

      lucaskanade/fmi+mch:
      p_par  = [2.31970635, 0.33734287, -2.64972861]
      p_perp = [1.90769947, 0.33446594, -2.06603662]

      vet/fmi:
      p_par  = [0.25337388, 0.67542291, 11.04895538]
      p_perp = [0.02432118, 0.99613295, 7.40146505]

      vet/mch:
      p_par  = [0.5075159, 0.53895212, 7.90331791]
      p_perp = [0.68025501, 0.41761289, 4.73793581]

      vet/fmi+mch:
      p_par  = [0.29495222, 0.62429207, 8.6804131 ]
      p_perp = [0.23127377, 0.59010281, 5.98180004]

      fmi=Finland, mch=Switzerland, fmi+mch=both pooled into the same data set

      The above parameters have been fitted by using run_vel_pert_analysis.py
      and fit_vel_pert_params.py located in the scripts directory.

      See :py:mod:`pysteps.noise.motion` for additional documentation.
    climatology_kwargs: dict, optional
      Optional dictionary containing keyword arguments for the climatological
      skill file. Arguments can consist of: 'outdir_path', 'n_models'
      (the number of NWP models) and 'window_length' (the minimum number of
      days the clim file should have, otherwise the default is used).
    mask_kwargs: dict
      Optional dictionary containing mask keyword arguments 'mask_f',
      'mask_rim' and 'max_mask_rim', the factor defining the the mask
      increment and the (maximum) rim size, respectively.
      The mask increment is defined as mask_f*timestep/kmperpixel.
    measure_time: bool
      If set to True, measure, print and return the computation time.
    callback: function, optional
      Optional function that is called after computation of each time step of
      the nowcast. The function takes one argument: a three-dimensional array
      of shape (n_ens_members,h,w), where h and w are the height and width
      of the input precipitation fields, respectively. This can be used, for instance,
      writing the outputs into files.
    return_output: bool, optional
      Set to False to disable returning the output dataset. This can
      save memory if the intermediate results are written to output files using
      the callback function.
    """

    precip_threshold: float | None
    norain_threshold: float
    kmperpixel: float
    timestep: float
    n_ens_members: int
    n_cascade_levels: int
    blend_nwp_members: bool
    extrapolation_method: str
    decomposition_method: str
    bandpass_filter_method: str
    nowcasting_method: str
    noise_method: str | None
    noise_stddev_adj: str | None
    ar_order: int
    velocity_perturbation_method: str | None
    weights_method: str
    timestep_start_full_nwp_weight: int | None
    conditional: bool
    probmatching_method: str | None
    mask_method: str | None
    resample_distribution: bool
    smooth_radar_mask_range: int
    seed: int | None
    num_workers: int
    fft_method: str
    domain: str
    outdir_path_skill: str
    extrapolation_kwargs: dict[str, Any] = field(default_factory=dict)
    filter_kwargs: dict[str, Any] = field(default_factory=dict)
    noise_kwargs: dict[str, Any] = field(default_factory=dict)
    velocity_perturbation_kwargs: dict[str, Any] = field(default_factory=dict)
    climatology_kwargs: dict[str, Any] = field(default_factory=dict)
    mask_kwargs: dict[str, Any] = field(default_factory=dict)
    measure_time: bool = False
    callback: Any | None = None
    return_output: bool = True


@dataclass
class StepsBlendingParams:
    noise_std_coeffs: np.ndarray | None = None
    bandpass_filter: Any | None = None
    fft: Any | None = None
    perturbation_generator: Callable[..., np.ndarray] | None = None
    noise_generator: Callable[..., np.ndarray] | None = None
    PHI: np.ndarray | None = None
    extrapolation_method: Callable[..., Any] | None = None
    decomposition_method: Callable[..., dict] | None = None
    recomposition_method: Callable[..., np.ndarray] | None = None
    velocity_perturbations: Any | None = None
    generate_velocity_noise: Callable[[Any, float], np.ndarray] | None = None
    velocity_perturbations_parallel: np.ndarray | None = None
    velocity_perturbations_perpendicular: np.ndarray | None = None
    fft_objs: list[Any] = field(default_factory=list)
    mask_rim: int | None = None
    struct: np.ndarray | None = None
    time_steps_is_list: bool = False
    precip_models_provided_is_cascade: bool = False
    xy_coordinates: np.ndarray | None = None
    precip_zerovalue: float | None = None
    precip_threshold: float | None = None
    mask_threshold: np.ndarray | None = None
    zero_precip_radar: bool = False
    zero_precip_model_fields: bool = False
    original_timesteps: list | np.ndarray | None = None
    num_ensemble_workers: int | None = None
    rho_nwp_models: np.ndarray | None = None
    domain_mask: np.ndarray | None = None
    filter_kwargs: dict | None = None
    noise_kwargs: dict | None = None
    velocity_perturbation_kwargs: dict | None = None
    climatology_kwargs: dict | None = None
    mask_kwargs: dict | None = None


@dataclass
class StepsBlendingState:
    # Radar and noise states
    precip_cascades: np.ndarray | None = None
    precip_nowcast_cascades_timestep: np.ndarray | None = None
    precip_nowcast_nan_mask_timestep: np.ndarray | None = None
    precip_noise_input: np.ndarray | None = None
    precip_noise_cascades: np.ndarray | None = None
    precip_mean_noise: np.ndarray | None = None
    precip_std_noise: np.ndarray | None = None

    # Extrapolation states
    mean_extrapolation: np.ndarray | None = None
    std_extrapolation: np.ndarray | None = None
    mean_nowcast_timestep: np.ndarray | None = None
    std_nowcast_timestep: np.ndarray | None = None
    rho_extrap_cascade_prev: np.ndarray | None = None
    rho_extrap_cascade: np.ndarray | None = None
    precip_cascades_prev_subtimestep: np.ndarray | None = None
    cascade_noise_prev_subtimestep: np.ndarray | None = None
    precip_extrapolated_after_decomp: np.ndarray | None = None
    noise_extrapolated_after_decomp: np.ndarray | None = None
    precip_extrapolated_probability_matching: np.ndarray | None = None

    # NWP model states
    precip_models_cascades: np.ndarray | None = None
    precip_models_cascades_timestep: np.ndarray | None = None
    precip_models_timestep: np.ndarray | None = None
    mean_models_timestep: np.ndarray | None = None
    std_models_timestep: np.ndarray | None = None
    velocity_models_timestep: np.ndarray | None = None

    # Mapping from NWP members to ensemble members
    mapping_list_NWP_member_to_ensemble_member: np.ndarray | None = None

    # Random states for precipitation, motion and probmatching
    randgen_precip: list[np.random.RandomState] | None = None
    randgen_motion: list[np.random.RandomState] | None = None
    randgen_probmatching: list[np.random.RandomState] | None = None

    # Variables for final forecast computation
    previous_displacement: list[Any] | None = None
    previous_displacement_noise_cascade: list[Any] | None = None
    previous_displacement_prob_matching: list[Any] | None = None
    rho_final_blended_forecast: np.ndarray | None = None
    final_blended_forecast_means: np.ndarray | None = None
    final_blended_forecast_stds: np.ndarray | None = None
    final_blended_forecast_means_mod_only: np.ndarray | None = None
    final_blended_forecast_stds_mod_only: np.ndarray | None = None
    final_blended_forecast_cascades: np.ndarray | None = None
    final_blended_forecast_cascades_mod_only: np.ndarray | None = None
    final_blended_forecast_recomposed: np.ndarray | None = None
    final_blended_forecast_recomposed_mod_only: np.ndarray | None = None

    # Final outputs
    final_blended_forecast: np.ndarray | None = None
    final_blended_forecast_non_perturbed: np.ndarray | None = None

    # Timing and indexing
    time_prev_timestep: list[float] | None = None
    leadtime_since_start_forecast: list[float] | None = None
    subtimesteps: list[float] | None = None
    is_nowcast_time_step: bool | None = None
    subtimestep_index: int | None = None

    # Weights used for blending. `weights` / `weights_model_only` are per-worker
    # scratch (the current member's weights, used by the downstream blends).
    # `weights_per_member` / `weights_model_only_per_member` persist each member's
    # weights across timesteps so members do not overwrite one another and the
    # full-NWP smoothing reads each member's own previous-timestep weights.

    # Current working copy: full weights (extrapolation + NWP + noise)
    weights: np.ndarray | None = None

    # Current working copy: Extrapolation + radar removed (for when there is no radar)
    weights_model_only: np.ndarray | None = None

    # List index by j that survives over timesteps (full weights)
    weights_per_member: list[Any] | None = None

    # List index by j that survives over timesteps (Extrapolation + radar removed)
    weights_model_only_per_member: list[Any] | None = None

    # This is stores here as well because this is changed during the forecast loop and thus no longer part of the config
    extrapolation_kwargs: dict[str, Any] = field(default_factory=dict)


def _external_nowcast_to_array(precip_nowcast, radar_dataset, lead_times):
    """
    Check the external nowcast dataset against the radar dataset and return its
    precipitation for the given lead times as an array of shape
    (n_ens_members, len(lead_times), y, x).
    """
    if precip_nowcast is None:
        return None

    radar_precip = radar_dataset[radar_dataset.attrs["precip_var"]]
    nowcast_precip = precip_nowcast[precip_nowcast.attrs["precip_var"]]
    attrs_to_check = ["units", "transform", "threshold", "zerovalue"]
    if radar_precip.attrs.get("transform") == "BoxCox":
        attrs_to_check.append("BoxCox_lambda")
    for attr in attrs_to_check:
        if nowcast_precip.attrs.get(attr) != radar_precip.attrs.get(attr):
            raise ValueError(
                f"precip_nowcast has {attr}={nowcast_precip.attrs.get(attr)!r}, but "
                f"radar_dataset has {attr}={radar_precip.attrs.get(attr)!r}"
            )
    for axis in ("y", "x"):
        if nowcast_precip[axis].shape != radar_precip[axis].shape or not np.allclose(
            nowcast_precip[axis], radar_precip[axis]
        ):
            raise ValueError(
                f"precip_nowcast {axis} coordinates must match radar_dataset"
            )

    # Select the lead times with a slice if possible, as this creates a view
    # instead of a copy
    sliced = nowcast_precip.sel(time=slice(lead_times[0], lead_times[-1]))
    if np.array_equal(sliced.time.values, lead_times):
        nowcast_precip = sliced
    else:
        missing = np.setdiff1d(lead_times, nowcast_precip.time.values)
        if missing.size > 0:
            raise ValueError(
                "precip_nowcast must contain all forecast lead times, but these "
                f"are missing: {missing}"
            )
        nowcast_precip = nowcast_precip.sel(time=lead_times)

    if "ens_number" in nowcast_precip.dims:
        return nowcast_precip.transpose("ens_number", "time", "y", "x").values
    return nowcast_precip.transpose("time", "y", "x").values[np.newaxis]


class StepsBlendingNowcaster:
    def __init__(
        self,
        radar_dataset: xr.Dataset,
        model_dataset: xr.Dataset,
        precip_nowcast: xr.Dataset | None,
        time_steps,
        issue_time: datetime,
        steps_blending_config: StepsBlendingConfig,
    ):
        """Initializes the StepsBlendingNowcaster with inputs and configurations."""
        # Store inputs
        radar_precip_var = radar_dataset.attrs["precip_var"]
        model_precip_var = model_dataset.attrs["precip_var"]
        if issue_time != radar_dataset.time.isel(time=-1).values.astype(
            "datetime64[us]"
        ).astype(datetime):
            raise ValueError(
                "Issue time should be equal to last timestep in radar dataset"
            )
        time_stepsize_seconds = radar_dataset.time.attrs["stepsize"]
        if isinstance(time_steps, list):
            # XR: validates this works or just remove the subtimestep stuff
            timesteps_seconds = (
                np.array(list(range(time_steps[-1] + 1))) * time_stepsize_seconds
            )
        else:
            timesteps_seconds = (
                np.array(list(range(time_steps + 1))) * time_stepsize_seconds
            )
        model_times = radar_dataset.time.isel(
            time=-1
        ).values + timesteps_seconds.astype("timedelta64[s]")
        # creates a view instead of a copy
        sliced = model_dataset.sel(time=slice(model_times[0], model_times[-1]))
        if np.array_equal(sliced.time.values, model_times):
            model_dataset = sliced
        else:
            model_dataset = model_dataset.sel(time=model_times)

        self.__precip = radar_dataset[radar_precip_var].values
        # XR: don't extract to dict but pass dataset
        if model_dataset[model_precip_var].ndim == 5:
            self.__precip_models = np.array(
                [
                    [
                        {
                            "cascade_levels": model_dataset[model_precip_var]
                            .sel(time=time, ens_number=ens_number)
                            .values,
                            "means": model_dataset["means"]
                            .sel(time=time, ens_number=ens_number)
                            .values,
                            "stds": model_dataset["stds"]
                            .sel(time=time, ens_number=ens_number)
                            .values,
                            "domain": model_dataset[model_precip_var].attrs["domain"],
                            "normalized": model_dataset[model_precip_var].attrs[
                                "normalized"
                            ],
                            "compact_output": model_dataset[model_precip_var].attrs[
                                "compact_output"
                            ],
                        }
                        for time in model_dataset.time
                    ]
                    for ens_number in model_dataset.ens_number
                ]
            )
        else:
            self.__precip_models = model_dataset[model_precip_var].values
        self.__velocity = np.array(
            [radar_dataset["velocity_x"].values, radar_dataset["velocity_y"].values]
        )
        self.__velocity_models_x = model_dataset["velocity_x"].values
        self.__velocity_models_y = model_dataset["velocity_y"].values
        self.__original_timesteps = time_steps
        self.__input_radar_dataset = radar_dataset
        # The external nowcast only contains the forecast lead times, so time
        # step t is at index t - 1. At t = 0 (the issue time), no output is
        # produced and index 0 is used.
        self.__precip_nowcast = _external_nowcast_to_array(
            precip_nowcast, radar_dataset, model_times[1:]
        )
        self.__timesteps = time_steps
        self.__issuetime = issue_time

        self.__config = steps_blending_config

        # Initialize Params and State
        self.__params = StepsBlendingParams()
        self.__state = StepsBlendingState()

        # Additional variables for time measurement
        self.__start_time_init = None
        self.__init_time = None
        self.__mainloop_time = None

    def compute_forecast(self):
        """
        Generate a blended nowcast ensemble by using the Short-Term Ensemble
        Prediction System (STEPS) method.

        Parameters
        ----------
        radar_dataset: xarray.Dataset
          Dataset containing the input precipitation fields as described in the
          documentation of :py:mod:`pysteps.io.importers`. It has to contain the
          ``velocity_x`` and ``velocity_y`` data variables, as well as any precipitation
          data variable. The time dimension of the dataset has to be size ``ar_order + 1``
          and the precipitation variable has to have this dimension. All velocity values
          are required to be finite.
        model_dataset: xarray.Dataset
          Dataset containing either raw (NWP) model forecast data or decomposed (NWP) model
          forecast data, as described in the documentation of :py:mod:`pysteps.io.importers`.
          It has to contain the ``velocity_x`` and ``velocity_y`` data variables, as well as
          any precipitation data variable, all with the dimensions (ens_number,time,y,x).
          If you supply decomposed data, the precipitation variable needs to have the
          dimensions (ens_number,time,cascade_level,y,x) and the dataset also has to contain
          the ``means`` and ``stds`` data variables, as obtained by calling
          :py:func:`pysteps.blending.utils.preprocess_nwp_data`. If you supply the original
          (NWP) model forecast data, it will be decomposed in this function. The time
          coordinate has to contain the issue time and all forecast lead times. All velocity
          values are required to be finite.

          Depending on your use case it can be advantageous to decompose the model
          forecasts outside beforehand, as this slightly reduces calculation times.
          This is possible with :py:func:`pysteps.blending.utils.preprocess_nwp_data`.
          However, if you have a lot of (NWP) model members (e.g. 1 model member per nowcast
          member), this can lead to excessive memory usage.

          To further reduce memory usage, both the precipitation and the velocity variables
          can be given as float32. They will then be converted to float64 before computations
          to minimize loss in precision.

          In case of one (deterministic) model as input, add an ``ens_number`` dimension of
          size 1 prior to calling this function.
        time_steps: int or list of floats
          Number of time steps to forecast or a list of time steps for which the
          forecasts are computed (relative to the input time step). The elements of
          the list are required to be in ascending order.
        issue_time: datetime
          Time at which the forecast is issued. Has to be equal to the last time in
          radar_dataset.
        config: StepsBlendingConfig
            Provides a set of configuration parameters for the nowcast ensemble generation.

        Returns
        -------
        out: xarray.Dataset
          If return_output is True, a dataset as described in the documentation of
          :py:mod:`pysteps.io.importers` is returned containing a time series of forecast
          precipitation fields for each ensemble member. Otherwise, a None value
          is returned. The time series starts from t0+timestep, where timestep is
          taken from the metadata of the time coordinate. If measure_time is True, the
          return value is a three-element tuple containing the nowcast dataset, the
          initialization time of the nowcast generator and the time used in the
          main loop (seconds).

        See also
        --------
        :py:mod:`pysteps.extrapolation.interface`, :py:mod:`pysteps.cascade.interface`,
        :py:mod:`pysteps.noise.interface`, :py:func:`pysteps.noise.utils.compute_noise_stddev_adjs`

        References
        ----------
        :cite:`Seed2003`, :cite:`BPS2004`, :cite:`BPS2006`, :cite:`SPN2013`, :cite:`PCH2019b`

        Notes
        -----
        1. The blending currently does not blend the beta-parameters in the parametric
        noise method. It is recommended to use the non-parameteric noise method.

        2. If blend_nwp_members is True, the BPS2006 method for the weights is
        suboptimal. It is recommended to use the SPN2013 method instead.

        3. Not yet implemented (and neither in the steps nowcasting module): The regression
        of the lag-1 and lag-2 parameters to their climatological values. See also eq.
        12 - 19 in :cite: `BPS2004`. By doing so, the Phi parameters change over time,
        which enhances the AR process. This can become a future development if this
        turns out to be a warranted functionality.
        """

        self.__check_inputs()
        self.__print_forecast_info()
        # Measure time for initialization
        if self.__config.measure_time:
            self.__start_time_init = time.time()

        # Slice the precipitation field to only use the last ar_order + 1 fields
        self.__precip = self.__precip[-(self.__config.ar_order + 1) :, :, :].copy()
        self.__initialize_nowcast_components()
        self.__prepare_radar_and_NWP_fields()

        # Determine if rain is present in both radar and NWP fields
        if self.__params.zero_precip_radar and self.__params.zero_precip_model_fields:
            result = self.__zero_precipitation_forecast()
        else:
            # Prepare the data for the zero precipitation radar case and initialize the noise correctly
            if self.__params.zero_precip_radar:
                self.__prepare_nowcast_for_zero_radar()
            else:
                self.__state.precip_noise_input = self.__precip.copy()
            self.__initialize_noise()
            self.__estimate_ar_parameters_radar()
            self.__multiply_precip_cascade_to_match_ensemble_members()
            self.__initialize_random_generators()
            self.__prepare_forecast_loop()
            self.__initialize_noise_cascades()
            if self.__config.measure_time:
                self.__init_time = self.__measure_time(
                    "initialization", self.__start_time_init
                )

            self.__blended_nowcast_main_loop()
            # Stack and return the forecast output
            if self.__config.return_output:
                self.__state.final_blended_forecast = np.stack(
                    [
                        np.stack(self.__state.final_blended_forecast[j])
                        for j in range(self.__config.n_ens_members)
                    ]
                )
                result = self.__state.final_blended_forecast
            else:
                return None
        result_dataset = convert_output_to_xarray_dataset(
            self.__input_radar_dataset, self.__original_timesteps, result
        )
        if self.__config.measure_time:
            return (
                result_dataset,
                self.__init_time,
                self.__mainloop_time,
            )
        else:
            return result_dataset

    def __blended_nowcast_main_loop(self):
        """
        Main nowcast loop that iterates through the ensemble members and time steps
        to generate forecasts.
        """
        # Isolate the last time slice of observed precipitation
        self.__precip = self.__precip[-1, :, :]
        print("Starting blended nowcast computation.")

        if self.__config.measure_time:
            starttime_mainloop = time.time()
        self.__state.extrapolation_kwargs["return_displacement"] = True

        self.__state.precip_cascades_prev_subtimestep = deepcopy(
            self.__state.precip_cascades
        )
        self.__state.cascade_noise_prev_subtimestep = deepcopy(
            self.__state.precip_noise_cascades
        )

        self.__state.time_prev_timestep = [
            0.0 for j in range(self.__config.n_ens_members)
        ]
        self.__state.leadtime_since_start_forecast = [
            0.0 for j in range(self.__config.n_ens_members)
        ]

        # iterate each time step
        for t, subtimestep_idx in enumerate(self.__timesteps):
            self.__determine_subtimesteps_and_nowcast_time_step(t, subtimestep_idx)
            if self.__config.measure_time:
                starttime = time.time()
            self.__decompose_nwp_if_needed_and_fill_nans_in_nwp(t)
            self.__decompose_nowcast_if_needed_and_fill_nans_in_nowcast(t)
            self.__find_nowcast_NWP_combination(t)
            self.__determine_skill_for_current_timestep(t)
            # the nowcast iteration for each ensemble member
            final_blended_forecast_all_members_one_timestep = [
                None for _ in range(self.__config.n_ens_members)
            ]

            def worker(j):
                worker_state = copy(self.__state)
                self.__determine_NWP_skill_for_next_timestep(t, j, worker_state)
                self.__determine_weights_per_component(t, j, worker_state)
                self.__regress_extrapolation_and_noise_cascades(j, worker_state)
                self.__perturb_blend_and_advect_extrapolation_and_noise_to_current_timestep(
                    t, j, worker_state
                )
                # 8.5 Blend the cascades
                final_blended_forecast_single_member = []
                for t_sub in self.__state.subtimesteps:
                    # TODO: does it make sense to use sub time steps - check if it works?
                    if t_sub > 0:
                        self.__blend_cascades(t_sub, j, worker_state)
                        self.__recompose_cascade_to_rainfall_field(j, worker_state)
                        # For external_nowcast: restore NaN outside the radar
                        # domain in the recomposed field and the model-only
                        # field so the post-processing (smooth radar mask, NaN
                        # filling, incremental mask, CDF matching) works the
                        # same as the standard STEPS path.
                        if (
                            self.__config.nowcasting_method == "external_nowcast"
                            and self.__precip_nowcast is not None
                        ):
                            nan_mask_t = worker_state.precip_nowcast_nan_mask_timestep[
                                j
                            ]
                            worker_state.final_blended_forecast_recomposed[
                                nan_mask_t
                            ] = np.nan
                        final_blended_forecast_single_member = (
                            self.__post_process_output(
                                j,
                                t_sub,
                                final_blended_forecast_single_member,
                                worker_state,
                            )
                        )

                final_blended_forecast_all_members_one_timestep[j] = (
                    final_blended_forecast_single_member
                )

            dask_worker_collection = []

            if DASK_IMPORTED and self.__config.n_ens_members > 1:
                for j in range(self.__config.n_ens_members):
                    dask_worker_collection.append(dask.delayed(worker)(j))
                dask.compute(
                    *dask_worker_collection,
                    num_workers=self.__params.num_ensemble_workers,
                )
            else:
                for j in range(self.__config.n_ens_members):
                    worker(j)

            dask_worker_collection = None

            if self.__state.is_nowcast_time_step:
                if self.__config.measure_time:
                    _ = self.__measure_time("subtimestep", starttime)
                else:
                    print("done.")

            if self.__config.callback is not None:
                precip_forecast_final = np.stack(
                    final_blended_forecast_all_members_one_timestep
                )
                if precip_forecast_final.shape[1] > 0:
                    self.__config.callback(precip_forecast_final.squeeze())

            if self.__config.return_output:
                for j in range(self.__config.n_ens_members):
                    self.__state.final_blended_forecast[j].extend(
                        final_blended_forecast_all_members_one_timestep[j]
                    )

            final_blended_forecast_all_members_one_timestep = None
        if self.__config.measure_time:
            self.__mainloop_time = time.time() - starttime_mainloop

    def __check_inputs(self):
        """
        Validates the inputs and determines if the user provided raw forecasts or decomposed forecasts.
        """
        # Check dimensions of precip
        if self.__precip.ndim != 3:
            raise ValueError(
                "precip must be a three-dimensional array of shape (ar_order + 1, m, n)"
            )
        if self.__precip.shape[0] < self.__config.ar_order + 1:
            raise ValueError(
                f"precip must have at least {self.__config.ar_order + 1} time steps in the first dimension "
                f"to match the autoregressive order (ar_order={self.__config.ar_order})"
            )

        # Check when precip_nowcast is provided that nowcasting_method is set to 'external_nowcast'
        # and the other way around.
        if (
            self.__precip_nowcast is not None
            and self.__config.nowcasting_method != "external_nowcast"
        ):
            raise KeyError(
                "if precip_nowcast is not None, nowcasting_method should be set to 'external_nowcast' "
            )
        if (
            self.__config.nowcasting_method == "external_nowcast"
            and self.__precip_nowcast is None
        ):
            raise KeyError(
                "if nowcasting_method is set to 'external_nowcast', an external precip_nowcast should be provided as variable."
            )

        # Check dimensions of velocity
        if self.__velocity.ndim != 3:
            raise ValueError(
                "velocity must be a three-dimensional array of shape (2, m, n)"
            )
        if self.__velocity_models_x.ndim != 4 or self.__velocity_models_y.ndim != 4:
            raise ValueError(
                "model velocities must be four-dimensional arrays of shape (n_models, timestep, m, n)"
            )
        if self.__velocity.shape[0] != 2:
            raise ValueError(
                "velocity must have an x- and y-component, check the shape"
            )

        # Check that spatial dimensions match between precip and velocity
        if self.__precip.shape[1:3] != self.__velocity.shape[1:3]:
            raise ValueError(
                f"Spatial dimensions of precip and velocity do not match: "
                f"{self.__precip.shape[1:3]} vs {self.__velocity.shape[1:3]}"
            )
        # Check if the number of members in the precipitation models and velocity models match
        if (
            self.__precip_models.shape[0] != self.__velocity_models_x.shape[0]
            or self.__precip_models.shape[0] != self.__velocity_models_y.shape[0]
        ):
            raise ValueError(
                "The number of members in the precipitation models and velocity models must match"
            )

        if isinstance(self.__timesteps, list):
            self.__params.time_steps_is_list = True
            if not sorted(self.__timesteps) == self.__timesteps:
                raise ValueError(
                    "timesteps is not in ascending order", self.__timesteps
                )
            if self.__precip_models.shape[1] != math.ceil(self.__timesteps[-1]) + 1:
                raise ValueError(
                    "precip_models does not contain sufficient lead times for this forecast"
                )
            self.__params.original_timesteps = [0] + list(self.__timesteps)
            self.__timesteps = nowcast_utils.binned_timesteps(
                self.__params.original_timesteps
            )
        else:
            self.__params.time_steps_is_list = False
            if self.__precip_models.shape[1] != self.__timesteps + 1:
                raise ValueError(
                    "precip_models does not contain sufficient lead times for this forecast"
                )
            self.__timesteps = list(range(self.__timesteps + 1))

        precip_nwp_dim = self.__precip_models.ndim
        if precip_nwp_dim == 2:
            if isinstance(self.__precip_models[0][0], dict):
                # It's a 2D array of dictionaries with decomposed cascades
                self.__params.precip_models_provided_is_cascade = True
            else:
                raise ValueError(
                    "When precip_models has ndim == 2, it must contain dictionaries with decomposed cascades."
                )
        elif precip_nwp_dim == 4:
            self.__params.precip_models_provided_is_cascade = False
        else:
            raise ValueError(
                "precip_models must be either a two-dimensional array containing dictionaries with decomposed model fields"
                "or a four-dimensional array containing the original (NWP) model forecasts"
            )
        if self.__config.extrapolation_kwargs is None:
            self.__state.extrapolation_kwargs = dict()
        else:
            self.__state.extrapolation_kwargs = deepcopy(
                self.__config.extrapolation_kwargs
            )

        if self.__config.filter_kwargs is None:
            self.__params.filter_kwargs = dict()
        else:
            self.__params.filter_kwargs = deepcopy(self.__config.filter_kwargs)

        if self.__config.noise_kwargs is None:
            self.__params.noise_kwargs = {"win_fun": "tukey"}
        else:
            self.__params.noise_kwargs = deepcopy(self.__config.noise_kwargs)

        if self.__config.velocity_perturbation_kwargs is None:
            self.__params.velocity_perturbation_kwargs = dict()
        else:
            self.__params.velocity_perturbation_kwargs = deepcopy(
                self.__config.velocity_perturbation_kwargs
            )

        if self.__config.climatology_kwargs is None:
            # Make sure clim_kwargs at least contains the number of models
            self.__params.climatology_kwargs = dict(
                {"n_models": self.__precip_models.shape[0]}
            )
        else:
            self.__params.climatology_kwargs = deepcopy(
                self.__config.climatology_kwargs
            )

        if self.__config.mask_kwargs is None:
            self.__params.mask_kwargs = dict()
        else:
            self.__params.mask_kwargs = deepcopy(self.__config.mask_kwargs)

        self.__params.precip_threshold = self.__config.precip_threshold

        if np.any(~np.isfinite(self.__velocity)):
            raise ValueError("velocity contains non-finite values")

        if self.__config.mask_method not in ["obs", "incremental", None]:
            raise ValueError(
                "unknown mask method %s: must be 'obs', 'incremental' or None"
                % self.__config.mask_method
            )

        if self.__config.conditional and self.__params.precip_threshold is None:
            raise ValueError("conditional=True but precip_thr is not set")

        if (
            self.__config.mask_method is not None
            and self.__params.precip_threshold is None
        ):
            raise ValueError("mask_method!=None but precip_thr=None")

        if self.__config.noise_stddev_adj not in ["auto", "fixed", None]:
            raise ValueError(
                "unknown noise_std_dev_adj method %s: must be 'auto', 'fixed', or None"
                % self.__config.noise_stddev_adj
            )

        if self.__config.kmperpixel is None:
            if self.__config.velocity_perturbation_method is not None:
                raise ValueError(
                    "velocity_perturbation_method is set but kmperpixel=None"
                )
            if self.__config.mask_method == "incremental":
                raise ValueError("mask_method='incremental' but kmperpixel=None")

        if self.__config.timestep is None:
            if self.__config.velocity_perturbation_method is not None:
                raise ValueError(
                    "velocity_perturbation_method is set but timestep=None"
                )
            if self.__config.mask_method == "incremental":
                raise ValueError("mask_method='incremental' but timestep=None")

        if self.__config.timestep_start_full_nwp_weight is not None:
            if self.__config.timestep_start_full_nwp_weight < 0:
                raise ValueError(
                    "timestep_start_full_nwp_weight cannot be smaller than zero"
                )

        if self.__config.timestep_start_full_nwp_weight is not None:
            if self.__config.timestep_start_full_nwp_weight >= self.__timesteps[-1]:
                raise ValueError(
                    "timestep_start_full_nwp_weight cannot be the same or larger than the total number of timesteps in this forecast"
                )

    def __print_forecast_info(self):
        """
        Print information about the forecast setup, including inputs, methods, and parameters.
        """
        print("STEPS blending")
        print("==============")
        print("")

        print("Inputs")
        print("------")
        print(f"forecast issue time:         {self.__issuetime.isoformat()}")
        print(
            f"input dimensions:            {self.__precip.shape[1]}x{self.__precip.shape[2]}"
        )
        if self.__precip_nowcast is not None:
            print(
                f"input dimensions pre-computed nowcast:            {self.__precip_nowcast.shape[2]}x{self.__precip_nowcast.shape[3]}"
            )
        if self.__config.kmperpixel is not None:
            print(f"km/pixel:                    {self.__config.kmperpixel}")
        if self.__config.timestep is not None:
            print(f"time step:                   {self.__config.timestep} minutes")
        print("")

        print("NWP and blending inputs")
        print("-----------------------")
        print(f"number of (NWP) models:      {self.__precip_models.shape[0]}")
        print(f"blend (NWP) model members:   {self.__config.blend_nwp_members}")
        print(
            f"decompose (NWP) models:      {'yes' if self.__precip_models.ndim == 4 else 'no'}"
        )
        print("")

        print("Methods")
        print("-------")
        print(f"extrapolation:               {self.__config.extrapolation_method}")
        print(f"bandpass filter:             {self.__config.bandpass_filter_method}")
        print(f"decomposition:               {self.__config.decomposition_method}")
        print(f"nowcasting algorithm:        {self.__config.nowcasting_method}")
        print(f"noise generator:             {self.__config.noise_method}")
        print(
            f"noise adjustment:            {'yes' if self.__config.noise_stddev_adj else 'no'}"
        )
        print(
            f"velocity perturbator:        {self.__config.velocity_perturbation_method}"
        )
        print(f"blending weights method:     {self.__config.weights_method}")
        print(
            f"conditional statistics:      {'yes' if self.__config.conditional else 'no'}"
        )
        print(f"precip. mask method:         {self.__config.mask_method}")
        print(f"probability matching:        {self.__config.probmatching_method}")
        print(f"FFT method:                  {self.__config.fft_method}")
        print(f"domain:                      {self.__config.domain}")
        print("")

        print("Parameters")
        print("----------")
        if isinstance(self.__timesteps, int):
            print(f"number of time steps:        {self.__timesteps}")
        else:
            print(f"time steps:                  {self.__timesteps}")
        print(f"ensemble size:               {self.__config.n_ens_members}")
        print(f"parallel threads:            {self.__config.num_workers}")
        print(f"number of cascade levels:    {self.__config.n_cascade_levels}")
        print(f"order of the AR(p) model:    {self.__config.ar_order}")
        if self.__config.velocity_perturbation_method == "bps":
            self.__params.velocity_perturbations_parallel = (
                self.__params.velocity_perturbation_kwargs.get(
                    "p_par", noise.motion.get_default_params_bps_par()
                )
            )
            self.__params.velocity_perturbations_perpendicular = (
                self.__params.velocity_perturbation_kwargs.get(
                    "p_perp", noise.motion.get_default_params_bps_perp()
                )
            )
            print(
                f"vel. pert. parallel:        {self.__params.velocity_perturbations_parallel[0]},{self.__params.velocity_perturbations_parallel[1]},{self.__params.velocity_perturbations_parallel[2]}"
            )
            print(
                f"vel. pert. perpendicular:   {self.__params.velocity_perturbations_perpendicular[0]},{self.__params.velocity_perturbations_perpendicular[1]},{self.__params.velocity_perturbations_perpendicular[2]}"
            )
        else:
            (
                self.__params.velocity_perturbations_parallel,
                self.__params.velocity_perturbations_perpendicular,
            ) = (None, None)

        if self.__config.conditional or self.__config.mask_method is not None:
            print(f"precip. intensity threshold: {self.__params.precip_threshold}")
        print(f"no-rain fraction threshold for radar: {self.__config.norain_threshold}")
        print("")

    def __initialize_nowcast_components(self):
        """
        Initialize the FFT, bandpass filters, decomposition methods, and extrapolation method.
        """
        # Initialize number of ensemble workers
        self.__params.num_ensemble_workers = min(
            self.__config.n_ens_members, self.__config.num_workers
        )

        M, N = self.__precip.shape[1:]  # Extract the spatial dimensions (height, width)

        # Initialize FFT method
        self.__params.fft = utils.get_method(
            self.__config.fft_method, shape=(M, N), n_threads=self.__config.num_workers
        )

        # Initialize the band-pass filter for the cascade decomposition
        filter_method = cascade.get_method(self.__config.bandpass_filter_method)
        self.__params.bandpass_filter = filter_method(
            (M, N),
            self.__config.n_cascade_levels,
            **(self.__params.filter_kwargs or {}),
        )

        # Get the decomposition method (e.g., FFT)
        (
            self.__params.decomposition_method,
            self.__params.recomposition_method,
        ) = cascade.get_method(self.__config.decomposition_method)

        # Get the extrapolation method (e.g., semilagrangian)
        self.__params.extrapolation_method = extrapolation.get_method(
            self.__config.extrapolation_method
        )

        # Generate the mesh grid for spatial coordinates
        x_values, y_values = np.meshgrid(np.arange(N), np.arange(M))
        self.__params.xy_coordinates = np.stack([x_values, y_values])

        self.__precip = self.__precip[-(self.__config.ar_order + 1) :, :, :].copy()
        # Determine the domain mask from non-finite values in the precipitation data
        self.__params.domain_mask = np.logical_or.reduce(
            [~np.isfinite(self.__precip[i, :]) for i in range(self.__precip.shape[0])]
        )

        print("Blended nowcast components initialized successfully.")

    def __prepare_radar_and_NWP_fields(self):
        """
        Prepare radar and NWP precipitation fields for nowcasting.
        This includes generating a threshold mask, transforming fields into
        Lagrangian coordinates, cascade decomposing/recomposing, and checking
        for zero-precip areas. The results are stored in class attributes.
        """
        # determine the precipitation threshold mask
        if self.__config.conditional:
            # TODO: is this logical_and correct here? Now only those places where precip is in all images is saved?
            self.__params.mask_threshold = np.logical_and.reduce(
                [
                    self.__precip[i, :, :] >= self.__params.precip_threshold
                    for i in range(self.__precip.shape[0])
                ]
            )
        else:
            self.__params.mask_threshold = None

        # we need to know the zerovalue of precip to replace the mask when decomposing after
        # extrapolation
        self.__params.nowcast_zerovalue = np.nanmin(self.__precip_nowcast)
        self.__params.precip_zerovalue = np.nanmin(self.__precip)
        # 1. Start with the radar rainfall fields. We want the fields in a Lagrangian
        # space. Advect the previous precipitation fields to the same position with
        # the most recent one (i.e. transform them into the Lagrangian coordinates).
        self.__state.extrapolation_kwargs["xy_coords"] = self.__params.xy_coordinates
        res = []

        def transform_to_lagrangian(precip, i):
            return self.__params.extrapolation_method(
                precip[i, :, :],
                self.__velocity,
                self.__config.ar_order - i,
                "min",
                allow_nonfinite_values=True,
                **self.__state.extrapolation_kwargs.copy(),
            )[-1]

        if not DASK_IMPORTED:
            # Process each earlier precipitation field directly
            for i in range(self.__config.ar_order):
                self.__precip[i, :, :] = transform_to_lagrangian(self.__precip, i)
        else:
            # Use Dask delayed for parallelization if DASK_IMPORTED is True
            for i in range(self.__config.ar_order):
                res.append(dask.delayed(transform_to_lagrangian)(self.__precip, i))
            num_workers_ = (
                len(res)
                if self.__config.num_workers > len(res)
                else self.__config.num_workers
            )
            self.__precip = np.stack(
                list(dask.compute(*res, num_workers=num_workers_))
                + [self.__precip[-1, :, :]]
            )

        # Replace non-finite values with the minimum value for each field
        self.__precip = self.__precip.copy()
        for i in range(self.__precip.shape[0]):
            self.__precip[i, ~np.isfinite(self.__precip[i, :])] = np.nanmin(
                self.__precip[i, :]
            )
        # Perform the cascade decomposition for the input precip fields and,
        # if necessary, for the (NWP) model fields
        # Compute the cascade decompositions of the input precipitation fields
        precip_forecast_decomp = []
        for i in range(self.__config.ar_order + 1):
            precip_forecast = self.__params.decomposition_method(
                self.__precip[i, :, :],
                self.__params.bandpass_filter,
                mask=self.__params.mask_threshold,
                fft_method=self.__params.fft,
                output_domain=self.__config.domain,
                normalize=True,
                compute_stats=True,
                compact_output=True,
            )
            precip_forecast_decomp.append(precip_forecast)

        # Rearrange the cascaded into a four-dimensional array of shape
        # (n_cascade_levels,ar_order+1,y,x) for the autoregressive model
        self.__state.precip_cascades = nowcast_utils.stack_cascades(
            precip_forecast_decomp, self.__config.n_cascade_levels
        )

        precip_forecast_decomp = precip_forecast_decomp[-1]
        self.__state.mean_extrapolation = np.array(precip_forecast_decomp["means"])
        self.__state.std_extrapolation = np.array(precip_forecast_decomp["stds"])

        # If necessary, recompose (NWP) model forecasts
        self.__state.precip_models_cascades = None

        if self.__params.precip_models_provided_is_cascade:
            self.__state.precip_models_cascades = self.__precip_models
            # Inline logic of _compute_cascade_recomposition_nwp
            temp_precip_models = []
            for i in range(self.__precip_models.shape[0]):
                precip_model = []
                for time_step in range(self.__precip_models.shape[1]):
                    # Use the recomposition method to rebuild the rainfall fields
                    recomposed = self.__params.recomposition_method(
                        self.__precip_models[i, time_step]
                    )
                    precip_model.append(recomposed)
                temp_precip_models.append(precip_model)

            self.__precip_models = np.stack(temp_precip_models)

        # Check for zero input fields in the radar, nowcast and NWP data.
        # decide based on latest input file only
        self.__params.zero_precip_radar = check_norain(
            self.__precip[-1],
            self.__params.precip_threshold,
            self.__config.norain_threshold,
            self.__params.noise_kwargs["win_fun"],
        )
        # Set all inputs to 0 (also previous times)
        # not strictly necessary but to be consistent with checking only
        # latest observation rain field to set zero_precip_radar
        if self.__params.zero_precip_radar:
            self.__precip = np.where(
                np.isfinite(self.__precip),
                np.ones(self.__precip.shape) * np.nanmin(self.__precip),
                self.__precip,
            )

        # The norain fraction threshold used for nwp is the default value of 0.0,
        # since nwp does not suffer from clutter.
        self.__params.zero_precip_model_fields = check_norain(
            self.__precip_models,
            self.__params.precip_threshold,
            self.__config.norain_threshold,
            self.__params.noise_kwargs["win_fun"],
        )

    def __decompose_nowcast_member_timestep(self, member_field_t):
        """Decompose a single ensemble member's nowcast field for one time step."""
        res = self.__params.decomposition_method(
            field=member_field_t,
            bp_filter=self.__params.bandpass_filter,
            n_levels=self.__config.n_cascade_levels,
            mask=self.__params.mask_threshold,
            method="fft",
            fft_method=self.__params.fft,
            output_domain=self.__config.domain,
            compute_stats=True,
            normalize=True,
            compact_output=True,
        )
        return {
            "precip_nowcast_decomp": res["cascade_levels"],
            "precip_nowcast_means": res["means"],
            "precip_nowcast_stds": res["stds"],
        }

    def __zero_precipitation_forecast(self):
        """
        Generate a zero-precipitation forecast (filled with the minimum precip value)
        when no precipitation above the threshold is detected. The forecast is
        optionally returned or passed to a callback.
        """
        print(
            "No precipitation above the threshold found in both the radar and NWP fields"
        )
        print("The resulting forecast will contain only zeros")
        # Create the output list
        precip_forecast = [[] for j in range(self.__config.n_ens_members)]

        # Save per time step to ensure the array does not become too large if
        # no return_output is requested and callback is not None.
        for t, subtimestep_idx in enumerate(self.__timesteps):
            # If the timestep is not the first one, we need to provide the zero forecast
            if t > 0:
                # Create an empty np array with shape [n_ens_members, rows, cols]
                # and fill it with the minimum value from precip (corresponding to
                # zero precipitation)
                N, M = self.__precip.shape[1:]
                precip_forecast_workers = np.full(
                    (self.__config.n_ens_members, N, M), self.__params.precip_zerovalue
                )
                if subtimestep_idx:
                    if self.__config.callback is not None:
                        if precip_forecast_workers.shape[1] > 0:
                            self.__config.callback(precip_forecast_workers.squeeze())
                    if self.__config.return_output:
                        for j in range(self.__config.n_ens_members):
                            precip_forecast[j].append(precip_forecast_workers[j])
                precip_forecast_workers = None

        if self.__config.measure_time:
            zero_precip_time = time.time() - self.__start_time_init

        if self.__config.return_output:
            precip_forecast_all_members_all_times = np.stack(
                [
                    np.stack(precip_forecast[j])
                    for j in range(self.__config.n_ens_members)
                ]
            )

            if self.__config.measure_time:
                return (
                    precip_forecast_all_members_all_times,
                    zero_precip_time,
                    zero_precip_time,
                )
            else:
                return precip_forecast_all_members_all_times
        else:
            return None

    def __prepare_nowcast_for_zero_radar(self):
        """
        Handle the case when radar fields indicate zero precipitation. This method
        updates the cascade with NWP data, uses the NWP velocity field, and
        initializes the noise model based on the time step with the most rain.
        """
        # If zero_precip_radar is True, only use the velocity field of the NWP
        # forecast. I.e., velocity (radar) equals velocity_model at the first time
        # step.
        # Use the velocity from velocity_models at time step 0
        self.__velocity = self.__velocity_models_at(0)
        # Take the average over the first axis, which corresponds to n_models
        # (hence, the model average)
        self.__velocity = np.mean(self.__velocity, axis=0)

        # Initialize the noise method.
        # If zero_precip_radar is True, initialize noise based on the NWP field time
        # step where the fraction of rainy cells is highest (because other lead times
        # might be zero as well). Else, initialize the noise with the radar
        # rainfall data
        # Initialize noise based on the NWP field time step where the fraction of rainy cells is highest
        if self.__params.precip_threshold is None:
            self.__params.precip_threshold = np.nanmin(self.__precip_models)

        max_rain_pixels = -1
        max_rain_pixels_j = -1
        max_rain_pixels_t = -1
        for j in range(self.__precip_models.shape[0]):
            for t in self.__timesteps:
                rain_pixels = self.__precip_models[j][t][
                    self.__precip_models[j][t] > self.__params.precip_threshold
                ].size
                if rain_pixels > max_rain_pixels:
                    max_rain_pixels = rain_pixels
                    max_rain_pixels_j = j
                    max_rain_pixels_t = t
        self.__state.precip_noise_input = self.__precip_models[max_rain_pixels_j][
            max_rain_pixels_t
        ]
        self.__state.precip_noise_input = self.__state.precip_noise_input.astype(
            np.float64, copy=False
        )

        # If zero_precip_radar, make sure that precip_cascade does not contain
        # only nans or infs. If so, fill it with the zero value.
        if self.__state.precip_models_cascades is not None:
            self.__state.precip_cascades[~np.isfinite(self.__state.precip_cascades)] = (
                np.nanmin(
                    self.__state.precip_models_cascades[
                        max_rain_pixels_j, max_rain_pixels_t
                    ]["cascade_levels"]
                )
            )
        else:
            precip_models_cascade_timestep = self.__params.decomposition_method(
                self.__precip_models[max_rain_pixels_j, max_rain_pixels_t, :, :],
                bp_filter=self.__params.bandpass_filter,
                fft_method=self.__params.fft,
                output_domain=self.__config.domain,
                normalize=True,
                compute_stats=True,
                compact_output=True,
            )["cascade_levels"]
            self.__state.precip_cascades[~np.isfinite(self.__state.precip_cascades)] = (
                np.nanmin(precip_models_cascade_timestep)
            )

        # Make sure precip_noise_input is three-dimensional
        if len(self.__state.precip_noise_input.shape) != 3:
            self.__state.precip_noise_input = self.__state.precip_noise_input[
                np.newaxis, :, :
            ]

    def __initialize_noise(self):
        """
        Initialize noise-based perturbations if configured, computing any required
        adjustment coefficients and setting up the perturbation generator.
        """
        if self.__config.noise_method is not None:
            # get methods for perturbations
            init_noise, self.__params.noise_generator = noise.get_method(
                self.__config.noise_method
            )

            # initialize the perturbation generator for the precipitation field
            self.__params.perturbation_generator = init_noise(
                self.__state.precip_noise_input,
                fft_method=self.__params.fft,
                **self.__params.noise_kwargs,
            )

            if self.__config.noise_stddev_adj == "auto":
                print("Computing noise adjustment coefficients... ", end="", flush=True)
                if self.__config.measure_time:
                    starttime = time.time()

                precip_forecast_min = np.min(self.__state.precip_noise_input)

                # Conditonal = False leads to issue with blending. See #579
                # Conditional=True is hardcoded currently and bypasses the user provided values
                # will always require user to provide a threshold as it is needed to compute the precipitation mask

                self.__params.noise_std_coeffs = noise.utils.compute_noise_stddev_adjs(
                    self.__state.precip_noise_input[-1, :, :],
                    self.__params.precip_threshold,
                    precip_forecast_min,
                    self.__params.bandpass_filter,
                    self.__params.decomposition_method,
                    self.__params.perturbation_generator,
                    self.__params.noise_generator,
                    20,
                    conditional=True,
                    num_workers=self.__config.num_workers,
                    seed=self.__config.seed,
                )

                if self.__config.measure_time:
                    _ = self.__measure_time("Initialize noise", starttime)
                else:
                    print("done.")
            elif self.__config.noise_stddev_adj == "fixed":
                f = lambda k: 1.0 / (0.75 + 0.09 * k)
                self.__params.noise_std_coeffs = [
                    f(k) for k in range(1, self.__config.n_cascade_levels + 1)
                ]
            else:
                self.__params.noise_std_coeffs = np.ones(self.__config.n_cascade_levels)

            if self.__config.noise_stddev_adj is not None:
                print(f"noise std. dev. coeffs:   {self.__params.noise_std_coeffs}")

        else:
            self.__params.perturbation_generator = None
            self.__params.noise_generator = None
            self.__params.noise_std_coeffs = None

    def __estimate_ar_parameters_radar(self):
        """
        Estimate autoregressive (AR) parameters for the radar rainfall field. If
        precipitation exists, compute temporal auto-correlations; otherwise, use
        predefined climatological values. Adjust coefficients if necessary and
        estimate AR model parameters.
        """
        # If there are values in the radar fields, compute the auto-correlations
        GAMMA = np.empty((self.__config.n_cascade_levels, self.__config.ar_order))
        if not self.__params.zero_precip_radar:
            # compute lag-l temporal auto-correlation coefficients for each cascade level
            for i in range(self.__config.n_cascade_levels):
                GAMMA[i, :] = correlation.temporal_autocorrelation(
                    self.__state.precip_cascades[i], mask=self.__params.mask_threshold
                )

        # Else, use standard values for the auto-correlations
        else:
            # Get the climatological lag-1 and lag-2 auto-correlation values from Table 2
            # in `BPS2004`.
            # Hard coded, change to own (climatological) values when present.
            # TODO: add user warning here so users can be aware of this without reading the code?
            GAMMA = np.array(
                [
                    [0.99805, 0.9925, 0.9776, 0.9297, 0.796, 0.482, 0.079, 0.0006],
                    [0.9933, 0.9752, 0.923, 0.750, 0.367, 0.069, 0.0018, 0.0014],
                ]
            )

            # Check whether the number of cascade_levels is correct
            if GAMMA.shape[1] > self.__config.n_cascade_levels:
                GAMMA = GAMMA[:, 0 : self.__config.n_cascade_levels]
            elif GAMMA.shape[1] < self.__config.n_cascade_levels:
                # Get the number of cascade levels that is missing
                n_extra_lev = self.__config.n_cascade_levels - GAMMA.shape[1]
                # Append the array with correlation values of 10e-4
                GAMMA = np.append(
                    GAMMA,
                    [np.repeat(0.0006, n_extra_lev), np.repeat(0.0014, n_extra_lev)],
                    axis=1,
                )

            # Finally base GAMMA.shape[0] on the AR-level
            if self.__config.ar_order == 1:
                GAMMA = GAMMA[0, :]
            if self.__config.ar_order > 2:
                for _ in range(self.__config.ar_order - 2):
                    GAMMA = np.vstack((GAMMA, GAMMA[1, :]))

            # Finally, transpose GAMMA to ensure that the shape is the same as np.empty((n_cascade_levels, ar_order))
            GAMMA = GAMMA.transpose()
            if len(GAMMA.shape) == 1:
                GAMMA = GAMMA.reshape((GAMMA.size, 1))
            if not GAMMA.shape == (
                self.__config.n_cascade_levels,
                self.__config.ar_order,
            ):
                raise ValueError(
                    f"GAMMA shape {GAMMA.shape} does not match {self.__config.n_cascade_levels} cascade levels and ar_order of {self.__config.ar_order}"
                )

        # Print the GAMMA value
        nowcast_utils.print_corrcoefs(GAMMA)

        if self.__config.ar_order == 2:
            # adjust the lag-2 correlation coefficient to ensure that the AR(p)
            # process is stationary
            for i in range(self.__config.n_cascade_levels):
                GAMMA[i, 1] = autoregression.adjust_lag2_corrcoef2(
                    GAMMA[i, 0], GAMMA[i, 1]
                )

        # estimate the parameters of the AR(p) model from the auto-correlation
        # coefficients
        self.__params.PHI = np.empty(
            (self.__config.n_cascade_levels, self.__config.ar_order + 1)
        )
        for i in range(self.__config.n_cascade_levels):
            self.__params.PHI[i, :] = autoregression.estimate_ar_params_yw(GAMMA[i, :])

        nowcast_utils.print_ar_params(self.__params.PHI)

    def __multiply_precip_cascade_to_match_ensemble_members(self):
        """
        Duplicate the last p-1 precipitation cascades across all ensemble members
        for the AR(p) model, ensuring each member has the required input structure.
        """
        self.__state.precip_cascades = np.stack(
            [
                [
                    self.__state.precip_cascades[i][-self.__config.ar_order :].copy()
                    for i in range(self.__config.n_cascade_levels)
                ]
            ]
            * self.__config.n_ens_members
        )

    def __initialize_random_generators(self):
        """
        Initialize random generators for precipitation noise, probability matching,
        and velocity perturbations. Each ensemble member gets a separate generator,
        ensuring reproducibility and controlled randomness in forecasts.
        """
        seed = self.__config.seed
        if self.__config.noise_method is not None:
            self.__state.randgen_precip = []
            for j in range(self.__config.n_ens_members):
                rs = np.random.RandomState(seed)
                self.__state.randgen_precip.append(rs)
                seed = rs.randint(0, high=1e9)

        if self.__config.probmatching_method is not None:
            self.__state.randgen_probmatching = []
            for j in range(self.__config.n_ens_members):
                rs = np.random.RandomState(seed)
                self.__state.randgen_probmatching.append(rs)
                seed = rs.randint(0, high=1e9)

        if self.__config.velocity_perturbation_method is not None:
            self.__state.randgen_motion = []
            for j in range(self.__config.n_ens_members):
                rs = np.random.RandomState(seed)
                self.__state.randgen_motion.append(rs)
                seed = rs.randint(0, high=1e9)

            (
                init_velocity_noise,
                self.__params.generate_velocity_noise,
            ) = noise.get_method(self.__config.velocity_perturbation_method)

            # initialize the perturbation generators for the motion field
            self.__params.velocity_perturbations = []
            for j in range(self.__config.n_ens_members):
                kwargs = {
                    "randstate": self.__state.randgen_motion[j],
                    "p_par": self.__params.velocity_perturbations_parallel,
                    "p_perp": self.__params.velocity_perturbations_perpendicular,
                }
                vp_ = init_velocity_noise(
                    self.__velocity,
                    1.0 / self.__config.kmperpixel,
                    self.__config.timestep,
                    **kwargs,
                )
                self.__params.velocity_perturbations.append(vp_)
        else:
            (
                self.__params.velocity_perturbations,
                self.__params.generate_velocity_noise,
            ) = (None, None)

    def __prepare_forecast_loop(self):
        """
        Initialize variables and structures needed for the forecast loop, including
        displacement tracking, mask parameters, noise handling, FFT objects, and
        extrapolation scaling for nowcasting.
        """
        # Empty arrays for the previous displacements and the forecast cascade
        self.__state.previous_displacement = np.stack(
            [None for j in range(self.__config.n_ens_members)]
        )
        self.__state.previous_displacement_noise_cascade = np.stack(
            [None for j in range(self.__config.n_ens_members)]
        )
        self.__state.previous_displacement_prob_matching = np.stack(
            [None for j in range(self.__config.n_ens_members)]
        )
        # Per-member blending weights, persisted across timesteps so members do
        # not overwrite one another (see StepsBlendingState).
        self.__state.weights_per_member = [
            None for j in range(self.__config.n_ens_members)
        ]
        self.__state.weights_model_only_per_member = [
            None for j in range(self.__config.n_ens_members)
        ]
        self.__state.final_blended_forecast = [
            [] for j in range(self.__config.n_ens_members)
        ]

        if self.__config.mask_method == "incremental":
            # get mask parameters
            self.__params.mask_rim = self.__params.mask_kwargs.get("mask_rim", 10)
            self.__params.max_mask_rim = self.__params.mask_kwargs.get(
                "max_mask_rim", 10
            )
            mask_f = self.__params.mask_kwargs.get("mask_f", 1.0)
            # initialize the structuring element
            struct = generate_binary_structure(2, 1)
            # iterate it to expand it nxn
            n = mask_f * self.__config.timestep / self.__config.kmperpixel
            self.__params.struct = iterate_structure(struct, int((n - 1) / 2.0))
        else:
            self.__params.mask_rim, self.__params.struct = None, None

        if self.__config.noise_method is None:
            self.__state.final_blended_forecast_non_perturbed = [
                self.__state.precip_cascades[0][i].copy()
                for i in range(self.__config.n_cascade_levels)
            ]
        else:
            self.__state.final_blended_forecast_non_perturbed = None

        self.__params.fft_objs = []
        for i in range(self.__config.n_ens_members):
            self.__params.fft_objs.append(
                utils.get_method(
                    self.__config.fft_method,
                    shape=self.__state.precip_cascades.shape[-2:],
                )
            )

        # initizalize the current and previous extrapolation forecast scale for the nowcasting component
        # ar_order=1: rho = phi1
        # ar_order=2: rho = phi1 / (1 - phi2)
        #   -> see Hamilton1994, Pulkkinen2019, BPS2004 (Yule-Walker equations)
        self.__state.rho_extrap_cascade_prev = np.repeat(
            1.0, self.__params.PHI.shape[0]
        )
        if self.__config.ar_order == 1:
            self.__state.rho_extrap_cascade = self.__params.PHI[:, 0]
        elif self.__config.ar_order == 2:
            self.__state.rho_extrap_cascade = self.__params.PHI[:, 0] / (
                1.0 - self.__params.PHI[:, 1]
            )
        else:
            raise ValueError(
                "Autoregression of higher order than 2 is not defined. Please set ar_order = 2."
            )

    def __initialize_noise_cascades(self):
        """
        Initialize the noise cascade with identical noise for all AR(n) steps
        We also need to return the mean and standard deviations of the noise
        for the recombination of the noise before advecting it.
        """
        self.__state.precip_noise_cascades = np.zeros(
            self.__state.precip_cascades.shape
        )
        self.__state.precip_mean_noise = np.zeros(
            (self.__config.n_ens_members, self.__config.n_cascade_levels)
        )
        self.__state.precip_std_noise = np.zeros(
            (self.__config.n_ens_members, self.__config.n_cascade_levels)
        )
        if self.__config.noise_method:
            for j in range(self.__config.n_ens_members):
                epsilon = self.__params.noise_generator(
                    self.__params.perturbation_generator,
                    randstate=self.__state.randgen_precip[j],
                    fft_method=self.__params.fft_objs[j],
                    domain=self.__config.domain,
                )
                epsilon_decomposed = self.__params.decomposition_method(
                    epsilon,
                    self.__params.bandpass_filter,
                    fft_method=self.__params.fft_objs[j],
                    input_domain=self.__config.domain,
                    output_domain=self.__config.domain,
                    compute_stats=True,
                    normalize=True,
                    compact_output=True,
                )
                self.__state.precip_mean_noise[j] = epsilon_decomposed["means"]
                self.__state.precip_std_noise[j] = epsilon_decomposed["stds"]
                for i in range(self.__config.n_cascade_levels):
                    epsilon_temp = epsilon_decomposed["cascade_levels"][i]
                    epsilon_temp *= self.__params.noise_std_coeffs[i]
                    for n in range(self.__config.ar_order):
                        self.__state.precip_noise_cascades[j][i][n] = epsilon_temp
                epsilon_decomposed = None
                epsilon_temp = None

    def __determine_subtimesteps_and_nowcast_time_step(self, t, subtimestep_idx):
        """
        Determine the current sub-timesteps and check if the current time step
        requires nowcasting. Updates the `is_nowcast_time_step` flag accordingly.
        """
        if self.__params.time_steps_is_list:
            self.__state.subtimesteps = [
                self.__params.original_timesteps[t_] for t_ in subtimestep_idx
            ]
        else:
            self.__state.subtimesteps = [t]

        if (self.__params.time_steps_is_list and self.__state.subtimesteps) or (
            not self.__params.time_steps_is_list and t > 0
        ):
            self.__state.is_nowcast_time_step = True
        else:
            self.__state.is_nowcast_time_step = False

        if self.__state.is_nowcast_time_step:
            print(
                f"Computing nowcast for time step {t}... ",
                end="",
                flush=True,
            )

    def __decompose_nwp_if_needed_and_fill_nans_in_nwp(self, t):
        """
        Decompose NWP model precipitation fields if needed, store cascade components,
        and replace any NaN or infinite values with appropriate minimum values.
        """
        if self.__state.precip_models_cascades is not None:
            decomp_precip_models = list(self.__state.precip_models_cascades[:, t])

        else:
            if self.__precip_models.shape[0] == 1:
                decomp_precip_models = [
                    self.__params.decomposition_method(
                        self.__precip_models[0, t, :, :],
                        bp_filter=self.__params.bandpass_filter,
                        fft_method=self.__params.fft,
                        output_domain=self.__config.domain,
                        normalize=True,
                        compute_stats=True,
                        compact_output=True,
                    )
                ]
            else:
                with ThreadPool(self.__config.num_workers) as pool:
                    decomp_precip_models = pool.map(
                        partial(
                            self.__params.decomposition_method,
                            bp_filter=self.__params.bandpass_filter,
                            fft_method=self.__params.fft,
                            output_domain=self.__config.domain,
                            normalize=True,
                            compute_stats=True,
                            compact_output=True,
                        ),
                        list(self.__precip_models[:, t, :, :]),
                    )

        self.__state.precip_models_cascades_timestep = np.array(
            [decomp["cascade_levels"] for decomp in decomp_precip_models]
        )
        self.__state.mean_models_timestep = np.array(
            [decomp["means"] for decomp in decomp_precip_models]
        )
        self.__state.std_models_timestep = np.array(
            [decomp["stds"] for decomp in decomp_precip_models]
        )

        # Check if the NWP fields contain nans or infinite numbers. If so,
        # fill these with the minimum value present in precip (corresponding to
        # zero rainfall in the radar observations)

        # Ensure that the NWP cascade and fields do no contain any nans or infinite number
        # Fill nans and infinite numbers with the minimum value present in precip
        # (corresponding to zero rainfall in the radar observations)
        min_cascade = np.nanmin(self.__state.precip_cascades)
        min_precip = np.nanmin(self.__precip)
        self.__state.precip_models_cascades_timestep[
            ~np.isfinite(self.__state.precip_models_cascades_timestep)
        ] = min_cascade
        # np.where returns a new array: the model input is a view of the
        # caller's (possibly read-only) data and must not be modified.
        precip_models_timestep = self.__precip_models[:, t, :, :]
        self.__state.precip_models_timestep = np.where(
            np.isfinite(precip_models_timestep), precip_models_timestep, min_precip
        ).astype(np.float64, copy=False)
        # Also set any nans or infs in the mean and sigma of the cascade to
        # respectively 0.0 and 1.0
        self.__state.mean_models_timestep[
            ~np.isfinite(self.__state.mean_models_timestep)
        ] = 0.0
        self.__state.std_models_timestep[
            ~np.isfinite(self.__state.std_models_timestep)
        ] = 0.0

    def __decompose_nowcast_if_needed_and_fill_nans_in_nowcast(self, t):
        """
        Decompose the externally provided nowcast for the current time step only.
        precip_nowcast can be a large shared-memory array covering all ensemble
        members and lead times, so only the slice for this time step is copied
        out of it (leaving the original array untouched), before replacing any
        NaN or infinite values with the per-member minimum and decomposing.
        """
        if self.__precip_nowcast is None:
            return

        precip_nowcast_timestep = self.__precip_nowcast[:, max(t - 1, 0), :, :].copy()
        self.__state.precip_nowcast_nan_mask_timestep = ~np.isfinite(
            precip_nowcast_timestep
        )
        for ens_mem in range(precip_nowcast_timestep.shape[0]):
            precip_nowcast_timestep[
                ens_mem, self.__state.precip_nowcast_nan_mask_timestep[ens_mem]
            ] = np.nanmin(precip_nowcast_timestep[ens_mem])

        if precip_nowcast_timestep.shape[0] == 1:
            results = [
                self.__decompose_nowcast_member_timestep(precip_nowcast_timestep[0])
            ]
        else:
            with ThreadPool(self.__config.num_workers) as pool:
                results = pool.map(
                    self.__decompose_nowcast_member_timestep,
                    list(precip_nowcast_timestep),
                )

        self.__state.precip_nowcast_cascades_timestep = np.array(
            [result["precip_nowcast_decomp"] for result in results]
        )
        self.__state.mean_nowcast_timestep = np.array(
            [result["precip_nowcast_means"] for result in results]
        )
        self.__state.std_nowcast_timestep = np.array(
            [result["precip_nowcast_stds"] for result in results]
        )

    def __velocity_models_at(self, t):
        """Return the model velocities at timestep t, shape (n_models, 2, y, x)."""
        return np.stack(
            [self.__velocity_models_x[:, t], self.__velocity_models_y[:, t]],
            axis=1,
        ).astype(np.float64, copy=False)

    def __find_nowcast_NWP_combination(self, t):
        """
        Determine which (NWP) models will be combined with which nowcast ensemble members.
        With the way it is implemented at this moment: n_ens_members of the output equals
        the maximum number of (ensemble) members in the input (either the nowcasts or NWP).
        """

        self.__state.velocity_models_timestep = self.__velocity_models_at(t)
        # Make sure the number of model members is not larger than or equal to n_ens_members
        n_model_members = self.__state.precip_models_cascades_timestep.shape[0]
        if n_model_members > self.__config.n_ens_members:
            raise ValueError(
                "The number of NWP model members is larger than the given number of ensemble members. n_model_members <= n_ens_members."
            )

        # Check if NWP models/members should be used individually, or if all of
        # them are blended together per nowcast ensemble member.
        if self.__config.blend_nwp_members:
            self.__state.mapping_list_NWP_member_to_ensemble_member = None

        elif self.__config.nowcasting_method == "external_nowcast":
            self.__state.precip_nowcast_timestep = self.__precip_nowcast[
                :, max(t - 1, 0), :, :
            ].astype(np.float64, copy=False)

            n_ens_members_provided = self.__precip_nowcast.shape[0]
            if n_ens_members_provided > self.__config.n_ens_members:
                raise ValueError(
                    "The number of nowcast ensemble members provided is larger than the given number of ensemble members requested. n_ens_members_provided <= n_ens_members."
                )

            n_ens_members_max = self.__config.n_ens_members
            n_ens_members_min = min(n_ens_members_provided, n_model_members)

            # Also make a list of the model index numbers. These indices are needed
            # for indexing the right climatological skill file when pysteps calculates
            # the blended forecast in parallel.
            if n_model_members > 1:
                self.__state.mapping_list_NWP_member_to_ensemble_member = np.arange(
                    n_model_members
                )
            else:
                self.__state.mapping_list_NWP_member_to_ensemble_member = [0]

            def repeat_precip_to_match_ensemble_size(repeats, model_type):
                if model_type == "nwp":
                    print("Repeating the NWP model for all ensemble members")
                    self.__state.precip_models_cascades_timestep = np.repeat(
                        self.__state.precip_models_cascades_timestep,
                        repeats,
                        axis=0,
                    )
                    self.__state.mean_models_timestep = np.repeat(
                        self.__state.mean_models_timestep, repeats, axis=0
                    )
                    self.__state.std_models_timestep = np.repeat(
                        self.__state.std_models_timestep, repeats, axis=0
                    )
                    self.__state.velocity_models_timestep = np.repeat(
                        self.__state.velocity_models_timestep, repeats, axis=0
                    )
                    # For the prob. matching
                    self.__state.precip_models_timestep = np.repeat(
                        self.__state.precip_models_timestep, repeats, axis=0
                    )
                    # Finally, for the model indices
                    self.__state.mapping_list_NWP_member_to_ensemble_member = np.repeat(
                        self.__state.mapping_list_NWP_member_to_ensemble_member,
                        repeats,
                        axis=0,
                    )
                if model_type == "nowcast":
                    print("Repeating the nowcast for all ensemble members")
                    self.__state.precip_nowcast_cascades_timestep = np.repeat(
                        self.__state.precip_nowcast_cascades_timestep,
                        repeats,
                        axis=0,
                    )
                    self.__precip_nowcast = np.repeat(
                        self.__precip_nowcast,
                        repeats,
                        axis=0,
                    )
                    self.__state.precip_nowcast_nan_mask_timestep = np.repeat(
                        self.__state.precip_nowcast_nan_mask_timestep,
                        repeats,
                        axis=0,
                    )
                    self.__state.mean_nowcast_timestep = np.repeat(
                        self.__state.mean_nowcast_timestep, repeats, axis=0
                    )
                    self.__state.std_nowcast_timestep = np.repeat(
                        self.__state.std_nowcast_timestep, repeats, axis=0
                    )
                    # For the prob. matching
                    self.__state.precip_nowcast_timestep = np.repeat(
                        self.__state.precip_nowcast_timestep, repeats, axis=0
                    )

            # Now, repeat the nowcast ensemble members or the nwp models/members until
            # it has the same amount of members as n_ens_members_max. For instance, if
            # you have 10 ensemble nowcasts members and 3 NWP members, the output will
            # be an ensemble of 10 members. Hence, the three NWP members are blended
            # with the first three members of the nowcast (member one with member one,
            # two with two, etc.), subsequently, the same NWP members are blended with
            # the next three members (NWP member one with member 4, NWP member 2 with
            # member 5, etc.), until 10 is reached.
            if n_ens_members_min != n_ens_members_max:
                if n_model_members == 1:
                    repeat_precip_to_match_ensemble_size(n_ens_members_max, "nwp")
                if n_ens_members_provided == 1:
                    repeat_precip_to_match_ensemble_size(n_ens_members_max, "nowcast")

                if n_model_members == n_ens_members_min and n_model_members != 1:
                    print("Repeating the NWP model for all ensemble members")
                    repeats = [
                        (n_ens_members_max + i) // n_ens_members_min
                        for i in range(n_ens_members_min)
                    ]
                    repeat_precip_to_match_ensemble_size(repeats, "nwp")

                if (
                    n_ens_members_provided == n_ens_members_min
                    and n_ens_members_provided != 1
                ):
                    repeat_precip_to_match_ensemble_size(repeats, "nowcast")

        else:
            # Start with determining the maximum and mimimum number of members/models
            # in both input products
            n_ens_members_max = max(self.__config.n_ens_members, n_model_members)
            n_ens_members_min = min(self.__config.n_ens_members, n_model_members)
            # Also make a list of the model index numbers. These indices are needed
            # for indexing the right climatological skill file when pysteps calculates
            # the blended forecast in parallel.
            if n_model_members > 1:
                self.__state.mapping_list_NWP_member_to_ensemble_member = np.arange(
                    n_model_members
                )
            else:
                self.__state.mapping_list_NWP_member_to_ensemble_member = [0]

            # Now, repeat the nowcast ensemble members or the nwp models/members until
            # it has the same amount of members as n_ens_members_max. For instance, if
            # you have 10 ensemble nowcasts members and 3 NWP members, the output will
            # be an ensemble of 10 members. Hence, the three NWP members are blended
            # with the first three members of the nowcast (member one with member one,
            # two with two, etc.), subsequently, the same NWP members are blended with
            # the next three members (NWP member one with member 4, NWP member 2 with
            # member 5, etc.), until 10 is reached.
            if n_ens_members_min != n_ens_members_max:
                if n_model_members == 1:
                    self.__state.precip_models_cascades_timestep = np.repeat(
                        self.__state.precip_models_cascades_timestep,
                        n_ens_members_max,
                        axis=0,
                    )
                    self.__state.mean_models_timestep = np.repeat(
                        self.__state.mean_models_timestep, n_ens_members_max, axis=0
                    )
                    self.__state.std_models_timestep = np.repeat(
                        self.__state.std_models_timestep, n_ens_members_max, axis=0
                    )
                    self.__state.velocity_models_timestep = np.repeat(
                        self.__state.velocity_models_timestep, n_ens_members_max, axis=0
                    )
                    # For the prob. matching
                    self.__state.precip_models_timestep = np.repeat(
                        self.__state.precip_models_timestep, n_ens_members_max, axis=0
                    )
                    # Finally, for the model indices
                    self.__state.mapping_list_NWP_member_to_ensemble_member = np.repeat(
                        self.__state.mapping_list_NWP_member_to_ensemble_member,
                        n_ens_members_max,
                        axis=0,
                    )

                elif n_model_members == n_ens_members_min:
                    repeats = [
                        (n_ens_members_max + i) // n_ens_members_min
                        for i in range(n_ens_members_min)
                    ]
                    self.__state.precip_models_cascades_timestep = np.repeat(
                        self.__state.precip_models_cascades_timestep,
                        repeats,
                        axis=0,
                    )
                    self.__state.mean_models_timestep = np.repeat(
                        self.__state.mean_models_timestep, repeats, axis=0
                    )
                    self.__state.std_models_timestep = np.repeat(
                        self.__state.std_models_timestep, repeats, axis=0
                    )
                    self.__state.velocity_models_timestep = np.repeat(
                        self.__state.velocity_models_timestep, repeats, axis=0
                    )
                    # For the prob. matching
                    self.__state.precip_models_timestep = np.repeat(
                        self.__state.precip_models_timestep, repeats, axis=0
                    )
                    # Finally, for the model indices
                    self.__state.mapping_list_NWP_member_to_ensemble_member = np.repeat(
                        self.__state.mapping_list_NWP_member_to_ensemble_member,
                        repeats,
                        axis=0,
                    )

    def __determine_skill_for_current_timestep(self, t):
        """
        Compute the skill of NWP model forecasts at t=0 using spatial correlation,
        ensuring skill decreases with increasing scale level. For t>0, update
        extrapolation skill based on lead time.
        """
        if t == 0:
            # Calculate the initial skill of the (NWP) model forecasts at t=0.
            self.__params.rho_nwp_models = []
            for model_index in range(
                self.__state.precip_models_cascades_timestep.shape[0]
            ):
                rho_value = blending.skill_scores.spatial_correlation(
                    obs=self.__state.precip_cascades[0, :, -1, :, :].copy(),
                    mod=self.__state.precip_models_cascades_timestep[
                        model_index, :, :, :
                    ].copy(),
                    domain_mask=self.__params.domain_mask,
                )
                self.__params.rho_nwp_models.append(rho_value)
            self.__params.rho_nwp_models = np.stack(self.__params.rho_nwp_models)

            # Ensure that the model skill decreases with increasing scale level.
            for model_index in range(
                self.__state.precip_models_cascades_timestep.shape[0]
            ):
                for i in range(
                    1, self.__state.precip_models_cascades_timestep.shape[1]
                ):
                    if (
                        self.__params.rho_nwp_models[model_index, i]
                        > self.__params.rho_nwp_models[model_index, i - 1]
                    ):
                        # Set it equal to the previous scale level
                        self.__params.rho_nwp_models[model_index, i] = (
                            self.__params.rho_nwp_models[model_index, i - 1]
                        )

            # Save this in the climatological skill file
            blending.clim.save_skill(
                current_skill=self.__params.rho_nwp_models,
                validtime=self.__issuetime,
                outdir_path=self.__config.outdir_path_skill,
                **self.__params.climatology_kwargs,
            )
        if t > 0:
            # Determine the skill of the components for lead time (t0 + t)
            # First for the extrapolation component. Only calculate it when t > 0.
            (
                self.__state.rho_extrap_cascade,
                self.__state.rho_extrap_cascade_prev,
            ) = blending.skill_scores.lt_dependent_cor_extrapolation(
                PHI=self.__params.PHI,
                correlations=self.__state.rho_extrap_cascade,
                correlations_prev=self.__state.rho_extrap_cascade_prev,
                ar_order=self.__config.ar_order,
            )

    def __determine_NWP_skill_for_next_timestep(self, t, j, worker_state):
        """
        Compute the skill of NWP model components for the next lead time (t0 + t),
        blending with extrapolation skill if configured. Updates the worker state
        with the final blended skill forecast.
        """
        if self.__config.blend_nwp_members:
            rho_nwp_forecast = []
            for model_index in range(self.__params.rho_nwp_models.shape[0]):
                rho_value = blending.skill_scores.lt_dependent_cor_nwp(
                    lt=(t * int(self.__config.timestep)),
                    correlations=self.__params.rho_nwp_models[model_index],
                    outdir_path=self.__config.outdir_path_skill,
                    n_model=model_index,
                    skill_kwargs=self.__params.climatology_kwargs,
                )
                rho_nwp_forecast.append(rho_value)
            rho_nwp_forecast = np.stack(rho_nwp_forecast)
            # Concatenate rho_extrap_cascade and rho_nwp
            worker_state.rho_final_blended_forecast = np.concatenate(
                (worker_state.rho_extrap_cascade[None, :], rho_nwp_forecast), axis=0
            )
        else:
            # TODO: check if j is the best accessor for this variable
            rho_nwp_forecast = blending.skill_scores.lt_dependent_cor_nwp(
                lt=(t * int(self.__config.timestep)),
                correlations=self.__params.rho_nwp_models[j],
                outdir_path=self.__config.outdir_path_skill,
                n_model=worker_state.mapping_list_NWP_member_to_ensemble_member[j],
                skill_kwargs=self.__params.climatology_kwargs,
            )
            # Concatenate rho_extrap_cascade and rho_nwp
            worker_state.rho_final_blended_forecast = np.concatenate(
                (worker_state.rho_extrap_cascade[None, :], rho_nwp_forecast[None, :]),
                axis=0,
            )

    def __determine_weights_per_component(self, t, j, worker_state):
        """
        Compute blending weights for each component based on the selected method
        ('bps' or 'spn'). Weights are determined for both full blending and
        model-only scenarios, accounting for correlations and covariance.

        The resulting weights are stored per ensemble member ``j`` in
        ``weights_per_member`` / ``weights_model_only_per_member`` so members do
        not overwrite one another and the full-NWP smoothing reads each member's
        own previous-timestep weights.
        """
        start_smoothing_to_final_weights = False
        if self.__config.timestep_start_full_nwp_weight is not None:
            if t > self.__config.timestep_start_full_nwp_weight:
                start_smoothing_to_final_weights = True
        # Weights following the bps method. These are needed for the velocity
        # weights prior to the advection step. If weights method spn is
        # selected, weights will be overwritten with those weights prior to
        # blending step.
        # weight = [(extr_field, n_model_fields, noise), n_cascade_levels, ...]
        if not start_smoothing_to_final_weights:
            worker_state.weights = calculate_weights_bps(
                worker_state.rho_final_blended_forecast
            )
        else:
            worker_state.weights = calculate_end_weights(
                previous_weights=worker_state.weights_per_member[j],
                timestep=t,
                n_timesteps=self.__timesteps[-1],
                start_full_nwp_weight=self.__config.timestep_start_full_nwp_weight,
                model_only=False,
            )

        # The model only weights
        if (
            self.__config.weights_method == "bps"
            and not start_smoothing_to_final_weights
        ):
            # Determine the weights of the components without the extrapolation
            # cascade, in case this is no data or outside the mask.
            worker_state.weights_model_only = calculate_weights_bps(
                worker_state.rho_final_blended_forecast[1:, :]
            )
        elif (
            self.__config.weights_method == "spn"
            and not start_smoothing_to_final_weights
        ):
            # Only the weights of the components without the extrapolation
            # cascade will be determined here. The full set of weights are
            # determined after the extrapolation step in this method.
            if (
                self.__config.blend_nwp_members
                and worker_state.precip_models_cascades_timestep.shape[0] > 1
            ):
                worker_state.weights_model_only = np.zeros(
                    (
                        worker_state.precip_models_cascades_timestep.shape[0] + 1,
                        self.__config.n_cascade_levels,
                    )
                )
                for i in range(self.__config.n_cascade_levels):
                    # Determine the normalized covariance matrix (containing)
                    # the cross-correlations between the models
                    covariance_nwp_models = np.corrcoef(
                        np.stack(
                            [
                                worker_state.precip_models_cascades_timestep[
                                    n_model, i, :, :
                                ].flatten()
                                for n_model in range(
                                    worker_state.precip_models_cascades_timestep.shape[
                                        0
                                    ]
                                )
                            ]
                        )
                    )
                    # Determine the weights for this cascade level
                    worker_state.weights_model_only[:, i] = calculate_weights_spn(
                        correlations=worker_state.rho_final_blended_forecast[1:, i],
                        covariance=covariance_nwp_models,
                    )
            else:
                # Same as correlation and noise is 1 - correlation
                worker_state.weights_model_only = calculate_weights_bps(
                    worker_state.rho_final_blended_forecast[1:, :],
                )
        elif start_smoothing_to_final_weights:
            worker_state.weights_model_only = calculate_end_weights(
                previous_weights=worker_state.weights_model_only_per_member[j],
                timestep=t,
                n_timesteps=self.__timesteps[-1],
                start_full_nwp_weight=self.__config.timestep_start_full_nwp_weight,
                model_only=True,
            )
        else:
            raise ValueError(
                "Unknown weights method %s: must be 'bps' or 'spn'"
                % self.__config.weights_method
            )
        # Persist this member's weights without overwriting other members. The
        # shallow copy shares the same list object, so index assignment touches a
        # disjoint element per member (mirrors previous_displacement[j]).
        worker_state.weights_per_member[j] = worker_state.weights
        worker_state.weights_model_only_per_member[j] = worker_state.weights_model_only

    def __regress_extrapolation_and_noise_cascades(self, j, worker_state):
        """
        Apply autoregressive (AR) updates to the extrapolation and noise cascades
        for the next time step. If noise is enabled, generate and decompose a
        spatially correlated noise field before applying the AR process.
        """
        # Determine the epsilon, a cascade of temporally independent
        # but spatially correlated noise
        if self.__config.noise_method is not None:
            # generate noise field
            epsilon = self.__params.noise_generator(
                self.__params.perturbation_generator,
                randstate=worker_state.randgen_precip[j],
                fft_method=self.__params.fft_objs[j],
                domain=self.__config.domain,
            )

            # decompose the noise field into a cascade
            epsilon_decomposed = self.__params.decomposition_method(
                epsilon,
                self.__params.bandpass_filter,
                fft_method=self.__params.fft_objs[j],
                input_domain=self.__config.domain,
                output_domain=self.__config.domain,
                compute_stats=True,
                normalize=True,
                compact_output=True,
            )
        else:
            epsilon_decomposed = None

        # Regress the extrapolation component to the subsequent time step.
        # Iterate the AR(p) model for each cascade level
        if self.__config.nowcasting_method == "external_nowcast":
            for i in range(self.__config.n_cascade_levels):
                # Use a deterministic Externally computed nowcasting model
                worker_state.precip_cascades[j][i] = (
                    worker_state.precip_nowcast_cascades_timestep[j][i]
                )

        # Follow the 'standard' STEPS blending approach as described in :cite:`Imhoff2023`
        elif self.__config.nowcasting_method == "steps":
            for i in range(self.__config.n_cascade_levels):
                # apply AR(p) process to extrapolation cascade level
                if (
                    epsilon_decomposed is not None
                    or self.__config.velocity_perturbation_method is not None
                ):
                    worker_state.precip_cascades[j][i] = (
                        autoregression.iterate_ar_model(
                            worker_state.precip_cascades[j][i], self.__params.PHI[i, :]
                        )
                    )
                    # Renormalize the cascade
                    for nt, obs_cascade_timestep in enumerate(
                        worker_state.precip_cascades[j][i]
                    ):
                        worker_state.precip_cascades[j][i][nt] /= np.std(
                            obs_cascade_timestep
                        )
                else:
                    # use the deterministic AR(p) model computed above if
                    # perturbations are disabled
                    worker_state.precip_cascades[j][i] = (
                        worker_state.final_blended_forecast_non_perturbed[i]
                    )

        if self.__config.noise_method is not None:
            # Regress the noise component to the subsequent time step
            # iterate the AR(p) model for each cascade level
            for i in range(self.__config.n_cascade_levels):
                # normalize the noise cascade
                if epsilon_decomposed is not None:
                    epsilon_temp = epsilon_decomposed["cascade_levels"][i]
                    epsilon_temp *= self.__params.noise_std_coeffs[i]
                else:
                    epsilon_temp = None
                # apply AR(p) process to noise cascade level
                # (Returns zero noise if epsilon_decomposed is None)
                worker_state.precip_noise_cascades[j][i] = (
                    autoregression.iterate_ar_model(
                        worker_state.precip_noise_cascades[j][i],
                        self.__params.PHI[i, :],
                        eps=epsilon_temp,
                    )
                )

            epsilon_decomposed = None
            epsilon_temp = None

    def __perturb_blend_and_advect_extrapolation_and_noise_to_current_timestep(
        self, t, j, worker_state
    ):
        """
        Apply perturbations, blend motion fields, and advect extrapolated and noise
        cascades to the current time step (or sub-timesteps). This step ensures
        realistic motion updates in nowcasting.
        """
        # Settings and initialize the output
        extrap_kwargs_ = worker_state.extrapolation_kwargs.copy()
        extrap_kwargs_noise = worker_state.extrapolation_kwargs.copy()
        extrap_kwargs_pb = worker_state.extrapolation_kwargs.copy()
        velocity_perturbations_extrapolation = self.__velocity
        # The following should be accessible after this function
        worker_state.precip_extrapolated_decomp = []
        worker_state.noise_extrapolated_decomp = []
        worker_state.precip_extrapolated_probability_matching = []

        # Extrapolate per sub time step
        for t_sub in worker_state.subtimesteps:
            if t_sub > 0:
                t_diff_prev_subtimestep_int = t_sub - int(t_sub)
                if t_diff_prev_subtimestep_int > 0.0:
                    if self.__config.nowcasting_method == "steps":
                        precip_forecast_cascade_subtimestep = [
                            (1.0 - t_diff_prev_subtimestep_int)
                            * worker_state.precip_cascades_prev_subtimestep[j][i][-1, :]
                            + t_diff_prev_subtimestep_int
                            * worker_state.precip_cascades[j][i][-1, :]
                            for i in range(self.__config.n_cascade_levels)
                        ]
                    if self.__config.noise_method is not None:
                        noise_cascade_subtimestep = [
                            (1.0 - t_diff_prev_subtimestep_int)
                            * worker_state.cascade_noise_prev_subtimestep[j][i][-1, :]
                            + t_diff_prev_subtimestep_int
                            * worker_state.precip_noise_cascades[j][i][-1, :]
                            for i in range(self.__config.n_cascade_levels)
                        ]

                else:
                    if self.__config.nowcasting_method == "steps":
                        precip_forecast_cascade_subtimestep = [
                            worker_state.precip_cascades_prev_subtimestep[j][i][-1, :]
                            for i in range(self.__config.n_cascade_levels)
                        ]
                    if self.__config.noise_method is not None:
                        noise_cascade_subtimestep = [
                            worker_state.cascade_noise_prev_subtimestep[j][i][-1, :]
                            for i in range(self.__config.n_cascade_levels)
                        ]

                if self.__config.nowcasting_method == "steps":
                    precip_forecast_cascade_subtimestep = np.stack(
                        precip_forecast_cascade_subtimestep
                    )
                if self.__config.noise_method is not None:
                    noise_cascade_subtimestep = np.stack(noise_cascade_subtimestep)

                t_diff_prev_subtimestep = t_sub - worker_state.time_prev_timestep[j]
                worker_state.leadtime_since_start_forecast[j] += t_diff_prev_subtimestep

                # compute the perturbed motion field - include the NWP
                # velocities and the weights. Note that we only perturb
                # the extrapolation velocity field, as the NWP velocity
                # field is present per time step
                if self.__config.velocity_perturbation_method is not None:
                    velocity_perturbations_extrapolation = (
                        self.__velocity
                        + self.__params.generate_velocity_noise(
                            self.__params.velocity_perturbations[j],
                            worker_state.leadtime_since_start_forecast[j]
                            * self.__config.timestep,
                        )
                    )

                # Stack the perturbed extrapolation and the NWP velocities
                if self.__config.blend_nwp_members:
                    velocity_stack_all = np.concatenate(
                        (
                            velocity_perturbations_extrapolation[None, :, :, :],
                            worker_state.velocity_models_timestep,
                        ),
                        axis=0,
                    )
                else:
                    velocity_models = worker_state.velocity_models_timestep[j]
                    velocity_stack_all = np.concatenate(
                        (
                            velocity_perturbations_extrapolation[None, :, :, :],
                            velocity_models[None, :, :, :],
                        ),
                        axis=0,
                    )
                    velocity_models = None

                # Obtain a blended optical flow, using the weights of the
                # second cascade following eq. 24 in BPS2006
                velocity_blended = blending.utils.blend_optical_flows(
                    flows=velocity_stack_all,
                    weights=worker_state.weights[
                        :-1, 1
                    ],  # [(extr_field, n_model_fields), cascade_level=2]
                )

                # Extrapolate both cascades to the next time step
                # First recompose the cascade, advect it and decompose it again
                # This is needed to remove the interpolation artefacts.
                # In addition, the number of extrapolations is greatly reduced

                # A. The extrapolation component
                if self.__config.nowcasting_method == "steps":
                    # First, recompose the cascades into one forecast
                    precip_forecast_recomp_subtimestep = (
                        blending.utils.recompose_cascade(
                            combined_cascade=precip_forecast_cascade_subtimestep,
                            combined_mean=worker_state.mean_extrapolation,
                            combined_sigma=worker_state.std_extrapolation,
                        )
                    )
                    # Make sure we have values outside the mask
                    if self.__params.zero_precip_radar:
                        precip_forecast_recomp_subtimestep = np.nan_to_num(
                            precip_forecast_recomp_subtimestep,
                            copy=True,
                            nan=self.__params.precip_zerovalue,
                            posinf=self.__params.precip_zerovalue,
                            neginf=self.__params.precip_zerovalue,
                        )
                    # Put back the mask
                    precip_forecast_recomp_subtimestep[self.__params.domain_mask] = (
                        np.nan
                    )
                    worker_state.extrapolation_kwargs["displacement_prev"] = (
                        worker_state.previous_displacement[j]
                    )
                    (
                        precip_forecast_extrapolated_recomp_subtimestep_temp,
                        worker_state.previous_displacement[j],
                    ) = self.__params.extrapolation_method(
                        precip_forecast_recomp_subtimestep,
                        velocity_blended,
                        [t_diff_prev_subtimestep],
                        allow_nonfinite_values=True,
                        **worker_state.extrapolation_kwargs,
                    )
                    precip_extrapolated_recomp_subtimestep = (
                        precip_forecast_extrapolated_recomp_subtimestep_temp[0].copy()
                    )
                    temp_mask = ~np.isfinite(precip_extrapolated_recomp_subtimestep)
                    # Set non-finite values to the zerovalue
                    precip_extrapolated_recomp_subtimestep[
                        ~np.isfinite(precip_extrapolated_recomp_subtimestep)
                    ] = self.__params.precip_zerovalue
                    # Decompose the forecast again into multiplicative cascades
                    precip_extrapolated_decomp = self.__params.decomposition_method(
                        precip_extrapolated_recomp_subtimestep,
                        self.__params.bandpass_filter,
                        mask=self.__params.mask_threshold,
                        fft_method=self.__params.fft,
                        output_domain=self.__config.domain,
                        normalize=True,
                        compute_stats=True,
                        compact_output=True,
                    )["cascade_levels"]
                    # Make sure we have values outside the mask
                    if self.__params.zero_precip_radar:
                        precip_extrapolated_decomp = np.nan_to_num(
                            precip_extrapolated_decomp,
                            copy=True,
                            nan=np.nanmin(precip_forecast_cascade_subtimestep),
                            posinf=np.nanmin(precip_forecast_cascade_subtimestep),
                            neginf=np.nanmin(precip_forecast_cascade_subtimestep),
                        )
                    for i in range(self.__config.n_cascade_levels):
                        precip_extrapolated_decomp[i][temp_mask] = np.nan

                    # Append the results to the output lists
                    worker_state.precip_extrapolated_decomp.append(
                        precip_extrapolated_decomp.copy()
                    )

                    precip_forecast_cascade_subtimestep = None
                    precip_forecast_recomp_subtimestep = None
                    precip_forecast_extrapolated_recomp_subtimestep_temp = None
                    precip_extrapolated_recomp_subtimestep = None
                    precip_extrapolated_decomp = None

                # B. The noise component
                if self.__config.noise_method is not None:
                    # First, recompose the cascades into one forecast
                    noise_cascade_subtimestep_recomp = blending.utils.recompose_cascade(
                        combined_cascade=noise_cascade_subtimestep,
                        combined_mean=worker_state.precip_mean_noise[j],
                        combined_sigma=worker_state.precip_std_noise[j],
                    )
                    extrap_kwargs_noise["displacement_prev"] = (
                        worker_state.previous_displacement_noise_cascade[j]
                    )
                    extrap_kwargs_noise["map_coordinates_mode"] = "wrap"
                    (
                        noise_extrapolated_recomp_temp,
                        worker_state.previous_displacement_noise_cascade[j],
                    ) = self.__params.extrapolation_method(
                        noise_cascade_subtimestep_recomp,
                        velocity_blended,
                        [t_diff_prev_subtimestep],
                        allow_nonfinite_values=True,
                        **extrap_kwargs_noise,
                    )
                    noise_extrapolated_recomp = noise_extrapolated_recomp_temp[0].copy()
                    # Decompose the noise component again into multiplicative cascades
                    noise_extrapolated_decomp = self.__params.decomposition_method(
                        noise_extrapolated_recomp,
                        self.__params.bandpass_filter,
                        mask=self.__params.mask_threshold,
                        fft_method=self.__params.fft,
                        output_domain=self.__config.domain,
                        normalize=True,
                        compute_stats=True,
                        compact_output=True,
                    )["cascade_levels"]
                    for i in range(self.__config.n_cascade_levels):
                        noise_extrapolated_decomp[i] *= self.__params.noise_std_coeffs[
                            i
                        ]

                    # Append the results to the output lists
                    worker_state.noise_extrapolated_decomp.append(
                        noise_extrapolated_decomp.copy()
                    )

                    noise_cascade_subtimestep = None
                    noise_cascade_subtimestep_recomp = None
                    noise_extrapolated_recomp_temp = None
                    noise_extrapolated_recomp = None
                    noise_extrapolated_decomp = None

                # Finally, also extrapolate the initial radar rainfall field. This will be
                # blended with the rainfall field(s) of the (NWP) model(s) for Lagrangian
                # blended prob. matching min_R = np.min(precip). If we use an external
                # nowcast, this variable will be set later in this function.
                if self.__config.nowcasting_method == "steps":
                    extrap_kwargs_pb["displacement_prev"] = (
                        worker_state.previous_displacement_prob_matching[j]
                    )
                    # Apply the domain mask to the extrapolation component
                    precip_forecast_temp_for_probability_matching = self.__precip.copy()
                    precip_forecast_temp_for_probability_matching[
                        self.__params.domain_mask
                    ] = np.nan

                    (
                        precip_forecast_extrapolated_probability_matching_temp,
                        worker_state.previous_displacement_prob_matching[j],
                    ) = self.__params.extrapolation_method(
                        precip_forecast_temp_for_probability_matching,
                        velocity_blended,
                        [t_diff_prev_subtimestep],
                        allow_nonfinite_values=True,
                        **extrap_kwargs_pb,
                    )

                    worker_state.precip_extrapolated_probability_matching.append(
                        precip_forecast_extrapolated_probability_matching_temp[0]
                    )

            worker_state.time_prev_timestep[j] = t_sub

        if len(worker_state.precip_extrapolated_decomp) > 0:
            if self.__config.nowcasting_method == "steps":
                worker_state.precip_extrapolated_decomp = np.stack(
                    worker_state.precip_extrapolated_decomp
                )
                worker_state.precip_extrapolated_probability_matching = np.stack(
                    worker_state.precip_extrapolated_probability_matching
                )
        if len(worker_state.noise_extrapolated_decomp) > 0:
            if self.__config.noise_method is not None:
                worker_state.noise_extrapolated_decomp = np.stack(
                    worker_state.noise_extrapolated_decomp
                )

        # advect the forecast field by one time step if no subtimesteps in the
        # current interval were found
        if not worker_state.subtimesteps:
            t_diff_prev_subtimestep = t + 1 - worker_state.time_prev_timestep[j]
            worker_state.leadtime_since_start_forecast[j] += t_diff_prev_subtimestep

            # compute the perturbed motion field - include the NWP
            # velocities and the weights
            if self.__config.velocity_perturbation_method is not None:
                velocity_perturbations_extrapolation = (
                    self.__velocity
                    + self.__params.generate_velocity_noise(
                        self.__params.velocity_perturbations[j],
                        worker_state.leadtime_since_start_forecast[j]
                        * self.__config.timestep,
                    )
                )

            # Stack the perturbed extrapolation and the NWP velocities
            if self.__config.blend_nwp_members:
                velocity_stack_all = np.concatenate(
                    (
                        velocity_perturbations_extrapolation[None, :, :, :],
                        worker_state.velocity_models_timestep,
                    ),
                    axis=0,
                )
            else:
                velocity_models = worker_state.velocity_models_timestep[j]
                velocity_stack_all = np.concatenate(
                    (
                        velocity_perturbations_extrapolation[None, :, :, :],
                        velocity_models[None, :, :, :],
                    ),
                    axis=0,
                )
                velocity_models = None

            # Obtain a blended optical flow, using the weights of the
            # second cascade following eq. 24 in BPS2006
            velocity_blended = blending.utils.blend_optical_flows(
                flows=velocity_stack_all,
                weights=worker_state.weights[
                    :-1, 1
                ],  # [(extr_field, n_model_fields), cascade_level=2]
            )

            # Extrapolate the extrapolation and noise cascade
            extrap_kwargs_["displacement_prev"] = worker_state.previous_displacement[j]
            extrap_kwargs_noise["displacement_prev"] = (
                worker_state.previous_displacement_noise_cascade[j]
            )
            extrap_kwargs_noise["map_coordinates_mode"] = "wrap"

            # Extrapolate the extrapolation cascade
            if self.__config.nowcasting_method == "steps":
                (
                    _,
                    worker_state.previous_displacement[j],
                ) = self.__params.extrapolation_method(
                    None,
                    velocity_blended,
                    [t_diff_prev_subtimestep],
                    allow_nonfinite_values=True,
                    **extrap_kwargs_,
                )
            # Extrapolate the noise cascade
            if self.__config.noise_method is not None:
                (
                    _,
                    worker_state.previous_displacement_noise_cascade[j],
                ) = self.__params.extrapolation_method(
                    None,
                    velocity_blended,
                    [t_diff_prev_subtimestep],
                    allow_nonfinite_values=True,
                    **extrap_kwargs_noise,
                )
            # Also extrapolate the radar observation, used for the probability
            # matching and post-processing steps
            if self.__config.nowcasting_method == "steps":
                extrap_kwargs_pb["displacement_prev"] = (
                    worker_state.previous_displacement_prob_matching[j]
                )
                (
                    _,
                    worker_state.previous_displacement_prob_matching[j],
                ) = self.__params.extrapolation_method(
                    None,
                    velocity_blended,
                    [t_diff_prev_subtimestep],
                    allow_nonfinite_values=True,
                    **extrap_kwargs_pb,
                )

            worker_state.time_prev_timestep[j] = t + 1

        # If an external nowcast is provided, precip_extrapolated_decomp and
        # precip_extrapolated_probability_matching have been omitted so far.
        # Fill them in with the external nowcast information now.
        if self.__config.nowcasting_method == "external_nowcast":
            for i in range(self.__config.n_cascade_levels):
                precip_extrapolated_decomp = worker_state.precip_cascades[j][i][-1, :]

                worker_state.time_prev_timestep[j] = t + 1

                worker_state.precip_extrapolated_decomp.append(
                    precip_extrapolated_decomp.copy()
                )

            # Also update the probability matching fields.
            precip_extrapolated = self.__precip_nowcast[j][max(t - 1, 0)][:, :].copy()
            worker_state.precip_extrapolated_probability_matching.append(
                precip_extrapolated
            )

            # Stack it for the output
            worker_state.precip_extrapolated_decomp = np.stack(
                worker_state.precip_extrapolated_decomp
            )[None, :]

            worker_state.precip_extrapolated_probability_matching = np.stack(
                worker_state.precip_extrapolated_probability_matching
            )  # [None, :]

        worker_state.precip_cascades_prev_subtimestep[j] = worker_state.precip_cascades[
            j
        ]
        worker_state.cascade_noise_prev_subtimestep[j] = (
            worker_state.precip_noise_cascades[j]
        )

    def __blend_cascades(self, t_sub, j, worker_state):
        """
        Blend extrapolated, NWP model, and noise cascades using predefined weights.
        Computes both full and model-only blends while also blending means and
        standard deviations across scales.
        """
        worker_state.subtimestep_index = np.where(
            np.array(worker_state.subtimesteps) == t_sub
        )[0][0]
        # First concatenate the cascades and the means and sigmas
        # precip_models = [n_models,timesteps,n_cascade_levels,y,x]
        if (
            self.__config.blend_nwp_members
            and self.__config.nowcasting_method == "external_nowcast"
        ):
            if self.__config.noise_method is None:
                cascade_stack_all_components = np.concatenate(
                    (
                        worker_state.precip_extrapolated_decomp[
                            None, worker_state.subtimestep_index
                        ],
                        worker_state.precip_models_cascades_timestep,
                    ),
                    axis=0,
                )  # [(extr_field, n_model_fields), n_cascade_levels, ...]
            else:
                cascade_stack_all_components = np.concatenate(
                    (
                        worker_state.precip_extrapolated_decomp[
                            None, worker_state.subtimestep_index
                        ],
                        worker_state.precip_models_cascades_timestep,
                        worker_state.noise_extrapolated_decomp[
                            None, worker_state.subtimestep_index
                        ],
                    ),
                    axis=0,
                )  # [(extr_field, n_model_fields), n_cascade_levels, ...]
            means_stacked = np.concatenate(
                (
                    worker_state.mean_nowcast_timestep[None, j, :],
                    worker_state.mean_models_timestep,
                ),
                axis=0,
            )
            sigmas_stacked = np.concatenate(
                (
                    worker_state.std_nowcast_timestep[None, j, :],
                    worker_state.std_models_timestep,
                ),
                axis=0,
            )

        elif (
            self.__config.blend_nwp_members
            and self.__config.nowcasting_method == "steps"
        ):
            cascade_stack_all_components = np.concatenate(
                (
                    worker_state.precip_extrapolated_decomp[
                        None, worker_state.subtimestep_index
                    ],
                    worker_state.precip_models_cascades_timestep,
                    worker_state.noise_extrapolated_decomp[
                        None, worker_state.subtimestep_index
                    ],
                ),
                axis=0,
            )  # [(extr_field, n_model_fields, noise), n_cascade_levels, ...]
            means_stacked = np.concatenate(
                (
                    worker_state.mean_extrapolation[None, :],
                    worker_state.mean_models_timestep,
                ),
                axis=0,
            )
            sigmas_stacked = np.concatenate(
                (
                    worker_state.std_extrapolation[None, :],
                    worker_state.std_models_timestep,
                ),
                axis=0,
            )

        elif self.__config.nowcasting_method == "external_nowcast":
            if self.__config.noise_method is None:
                cascade_stack_all_components = np.concatenate(
                    (
                        worker_state.precip_extrapolated_decomp[
                            None, worker_state.subtimestep_index
                        ],
                        worker_state.precip_models_cascades_timestep[None, j],
                    ),
                    axis=0,
                )  # [(extr_field, n_model_fields), n_cascade_levels, ...]
            else:
                cascade_stack_all_components = np.concatenate(
                    (
                        worker_state.precip_extrapolated_decomp[
                            None, worker_state.subtimestep_index
                        ],
                        worker_state.precip_models_cascades_timestep[None, j],
                        worker_state.noise_extrapolated_decomp[
                            None, worker_state.subtimestep_index
                        ],
                    ),
                    axis=0,
                )  # [(extr_field, n_model_fields), n_cascade_levels, ...]
            means_stacked = np.concatenate(
                (
                    worker_state.mean_nowcast_timestep[None, j, :],
                    worker_state.mean_models_timestep[None, j],
                ),
                axis=0,
            )
            sigmas_stacked = np.concatenate(
                (
                    worker_state.std_nowcast_timestep[None, j, :],
                    worker_state.std_models_timestep[None, j],
                ),
                axis=0,
            )

        else:
            cascade_stack_all_components = np.concatenate(
                (
                    worker_state.precip_extrapolated_decomp[
                        None, worker_state.subtimestep_index
                    ],
                    worker_state.precip_models_cascades_timestep[None, j],
                    worker_state.noise_extrapolated_decomp[
                        None, worker_state.subtimestep_index
                    ],
                ),
                axis=0,
            )  # [(extr_field, n_model_fields, noise), n_cascade_levels, ...]
            means_stacked = np.concatenate(
                (
                    worker_state.mean_extrapolation[None, :],
                    worker_state.mean_models_timestep[None, j],
                ),
                axis=0,
            )
            sigmas_stacked = np.concatenate(
                (
                    worker_state.std_extrapolation[None, :],
                    worker_state.std_models_timestep[None, j],
                ),
                axis=0,
            )

        # First determine the blending weights if method is spn. The
        # weights for method bps have already been determined.'
        start_smoothing_to_final_weights = False
        if self.__config.timestep_start_full_nwp_weight is not None:
            if t_sub >= self.__config.timestep_start_full_nwp_weight:
                start_smoothing_to_final_weights = True

        if (
            self.__config.weights_method == "spn"
            and not start_smoothing_to_final_weights
        ):
            has_noise = not (
                self.__config.nowcasting_method == "external_nowcast"
                and self.__config.noise_method is None
            )
            n_non_noise_components = (
                cascade_stack_all_components.shape[0] - 1
                if has_noise
                else cascade_stack_all_components.shape[0]
            )
            worker_state.weights = np.zeros(
                (
                    n_non_noise_components + 1,
                    self.__config.n_cascade_levels,
                )
            )
            for i in range(self.__config.n_cascade_levels):
                # Determine the normalized covariance matrix (containing)
                # the cross-correlations between the models
                cascade_stack_all_components_temp = np.stack(
                    [
                        cascade_stack_all_components[n_model, i, :, :].flatten()
                        for n_model in range(n_non_noise_components)
                    ]
                )  # Exclude the noise component if present.
                covariance_nwp_models = np.ma.corrcoef(
                    np.ma.masked_invalid(cascade_stack_all_components_temp)
                )
                # Determine the weights for this cascade level
                worker_state.weights[:, i] = calculate_weights_spn(
                    correlations=worker_state.rho_final_blended_forecast[:, i],
                    covariance=covariance_nwp_models,
                )

            # Persist this member's (spn) weights without overwriting other members.
            worker_state.weights_per_member[j] = worker_state.weights

        # Create weights_with_noise to ensure there is always a 3D weights field, even
        # if self.__config.nowcasting_method is "external_nowcast" and n_ens_members is 1.
        worker_state.weights_with_noise = worker_state.weights.copy()
        worker_state.weights_model_only_with_noise = (
            worker_state.weights_model_only.copy()
        )
        if (
            self.__config.nowcasting_method == "external_nowcast"
            and self.__config.noise_method is None
        ):
            # The external nowcast already contains the stochastic variance
            # that the separate noise cascade supplies in the standard STEPS
            # path. Fold the noise weight into the nowcast (extrapolation)
            # component in quadrature instead of discarding it, so that
            # w_nowcast**2 + w_nwp**2 == 1 is preserved. Simply dropping the
            # noise weight and renormalizing would collapse the forecast onto
            # the NWP far too quickly, because the extrapolation weight alone
            # decays much faster than the combined radar-side (extrapolation +
            # noise) weight.
            nowcast_weight = np.sqrt(
                worker_state.weights[0, :] ** 2 + worker_state.weights[-1, :] ** 2
            )
            worker_state.weights = np.concatenate(
                (nowcast_weight[None, :], worker_state.weights[1:-1, :]), axis=0
            )

            # Outside the radar domain there is no nowcast component; with noise
            # disabled the model-only blend reduces to the NWP model weight(s).
            worker_state.weights_model_only = worker_state.weights_model_only[
                :-1, :
            ] / np.sum(worker_state.weights_model_only[:-1, :], axis=0)
            # Blend the extrapolation, (NWP) model(s) and noise cascades
            worker_state.final_blended_forecast_cascades = (
                blending.utils.blend_cascades(
                    cascades_norm=cascade_stack_all_components,
                    weights=worker_state.weights,
                )
            )
            # Also blend the cascade without the extrapolation component
            worker_state.final_blended_forecast_cascades_mod_only = (
                blending.utils.blend_cascades(
                    cascades_norm=cascade_stack_all_components[1:, :],
                    weights=worker_state.weights_model_only,
                )
            )
        else:
            # Blend the extrapolation, (NWP) model(s) and noise cascades
            worker_state.final_blended_forecast_cascades = (
                blending.utils.blend_cascades(
                    cascades_norm=cascade_stack_all_components,
                    weights=worker_state.weights_with_noise,
                )
            )
            # Also blend the cascade without the extrapolation component
            worker_state.final_blended_forecast_cascades_mod_only = (
                blending.utils.blend_cascades(
                    cascades_norm=cascade_stack_all_components[1:, :],
                    weights=worker_state.weights_model_only,
                )
            )

        # Blend the means and standard deviations
        # Input is array of shape [number_components, scale_level, ...]
        (
            worker_state.final_blended_forecast_means,
            worker_state.final_blended_forecast_stds,
        ) = blend_means_sigmas(
            means=means_stacked,
            sigmas=sigmas_stacked,
            weights=worker_state.weights_with_noise,
        )
        # Also blend the means and sigmas for the cascade without extrapolation
        (
            worker_state.final_blended_forecast_means_mod_only,
            worker_state.final_blended_forecast_stds_mod_only,
        ) = blend_means_sigmas(
            means=means_stacked[1:, :],
            sigmas=sigmas_stacked[1:, :],
            weights=worker_state.weights_model_only_with_noise,
        )

    def __recompose_cascade_to_rainfall_field(self, j, worker_state):
        """
        Recompose the blended cascade into a precipitation field using the blended
        means and standard deviations. If using the spectral domain, apply inverse
        FFT for reconstruction.
        """
        worker_state.final_blended_forecast_recomposed = (
            blending.utils.recompose_cascade(
                combined_cascade=worker_state.final_blended_forecast_cascades,
                combined_mean=worker_state.final_blended_forecast_means,
                combined_sigma=worker_state.final_blended_forecast_stds,
            )
        )
        # The recomposed cascade without the extrapolation (for NaN filling
        # outside the radar domain)
        worker_state.final_blended_forecast_recomposed_mod_only = (
            blending.utils.recompose_cascade(
                combined_cascade=worker_state.final_blended_forecast_cascades_mod_only,
                combined_mean=worker_state.final_blended_forecast_means_mod_only,
                combined_sigma=worker_state.final_blended_forecast_stds_mod_only,
            )
        )
        if self.__config.domain == "spectral":
            # TODO: Check this! (Only tested with domain == 'spatial')
            worker_state.final_blended_forecast_recomposed = self.__params.fft_objs[
                j
            ].irfft2(worker_state.final_blended_forecast_recomposed)
            worker_state.final_blended_forecast_recomposed_mod_only = (
                self.__params.fft_objs[j].irfft2(
                    worker_state.final_blended_forecast_recomposed_mod_only
                )
            )

    def __post_process_output(
        self, j, t_sub, final_blended_forecast_single_member, worker_state
    ):
        """
        Apply post-processing steps to refine the final blended forecast. This
        involves masking, filling missing data with the blended NWP forecast,
        and applying probability matching to ensure consistency.

        **Steps:**

        1. **Use Mask and Fill Missing Data:**
           - Areas without reliable radar extrapolation are filled using the
             blended NWP forecast to maintain spatial coherence.

        2. **Lagrangian Blended Probability Matching:**
           - Uses the latest extrapolated radar rainfall field blended with
             the NWP model(s) forecast as a reference.
           - Ensures that the statistical distribution of the final forecast
             remains consistent with the benchmark dataset.

        3. **Blend the Extrapolated Rainfall Field with NWP Forecasts:**
           - The extrapolated rainfall field is used only for post-processing.
           - The forecast is blended using predefined weights at scale level 2.
           - This ensures that both extrapolated and modeled precipitation
             contribute appropriately to the final output.

        4. **Apply Probability Matching:**
           - Adjusts the final precipitation distribution using either empirical
             cumulative distribution functions (CDF) or mean adjustments to
             match the reference dataset.

        The final processed forecast is stored in `final_blended_forecast_single_member`.
        """

        weights_probability_matching = worker_state.weights_with_noise[
            :-1, 1
        ]  # Weights without noise, level 2
        weights_probability_matching_normalized = weights_probability_matching / np.sum(
            weights_probability_matching
        )

        # And the weights for outside the radar domain
        weights_probability_matching_mod_only = (
            worker_state.weights_model_only_with_noise[:-1, 1]
        )  # Weights without noise, level 2
        weights_probability_matching_normalized_mod_only = (
            weights_probability_matching_mod_only
            / np.sum(weights_probability_matching_mod_only)
        )
        # Stack the fields
        if self.__config.blend_nwp_members:
            precip_forecast_probability_matching_final = np.concatenate(
                (
                    worker_state.precip_extrapolated_probability_matching[
                        None, worker_state.subtimestep_index
                    ],
                    worker_state.precip_models_timestep,
                ),
                axis=0,
            )
        else:
            precip_forecast_probability_matching_final = np.concatenate(
                (
                    worker_state.precip_extrapolated_probability_matching[
                        None, worker_state.subtimestep_index
                    ],
                    worker_state.precip_models_timestep[None, j],
                ),
                axis=0,
            )
        # Blend it
        precip_forecast_probability_matching_blended = np.sum(
            weights_probability_matching_normalized.reshape(
                weights_probability_matching_normalized.shape[0], 1, 1
            )
            * precip_forecast_probability_matching_final,
            axis=0,
        )
        if self.__config.blend_nwp_members:
            precip_forecast_probability_matching_blended_mod_only = np.sum(
                weights_probability_matching_normalized_mod_only.reshape(
                    weights_probability_matching_normalized_mod_only.shape[0],
                    1,
                    1,
                )
                * worker_state.precip_models_timestep,
                axis=0,
            )
        else:
            precip_forecast_probability_matching_blended_mod_only = (
                worker_state.precip_models_timestep[j]
            )

        # The extrapolation components are NaN outside the advected
        # radar domain. This results in NaN values in the blended
        # forecast outside the radar domain. Therefore, fill these
        # areas with the "..._mod_only" blended forecasts, consisting
        # of the NWP and noise components.
        nan_indices = np.isnan(worker_state.final_blended_forecast_recomposed)
        if self.__config.smooth_radar_mask_range != 0 and np.any(nan_indices):
            # Compute the smooth dilated mask
            new_mask = blending.utils.compute_smooth_dilated_mask(
                nan_indices,
                max_padding_size_in_px=self.__config.smooth_radar_mask_range,
            )

            # Ensure mask values are between 0 and 1
            mask_model = np.clip(new_mask, 0, 1)
            mask_radar = np.clip(1 - new_mask, 0, 1)

            # Handle NaNs in precip_forecast_new and precip_forecast_new_mod_only by setting NaNs to 0 in the blending step
            precip_forecast_recomposed_mod_only_no_nan = np.nan_to_num(
                worker_state.final_blended_forecast_recomposed_mod_only, nan=0
            )
            precip_forecast_recomposed_no_nan = np.nan_to_num(
                worker_state.final_blended_forecast_recomposed, nan=0
            )

            # Perform the blending of radar and model inside the radar domain using a weighted combination
            worker_state.final_blended_forecast_recomposed = np.nansum(
                [
                    mask_model * precip_forecast_recomposed_mod_only_no_nan,
                    mask_radar * precip_forecast_recomposed_no_nan,
                ],
                axis=0,
            )
            precip_forecast_probability_matching_blended = np.nansum(
                [
                    precip_forecast_probability_matching_blended * mask_radar,
                    precip_forecast_probability_matching_blended_mod_only * mask_model,
                ],
                axis=0,
            )
        else:
            worker_state.final_blended_forecast_recomposed[nan_indices] = (
                worker_state.final_blended_forecast_recomposed_mod_only[nan_indices]
            )
            nan_indices = np.isnan(precip_forecast_probability_matching_blended)
            precip_forecast_probability_matching_blended[nan_indices] = (
                precip_forecast_probability_matching_blended_mod_only[nan_indices]
            )

        # Finally, fill the remaining nan values, if present, with
        # the minimum value in the forecast
        nan_indices = np.isnan(worker_state.final_blended_forecast_recomposed)
        worker_state.final_blended_forecast_recomposed[nan_indices] = np.nanmin(
            worker_state.final_blended_forecast_recomposed
        )
        nan_indices = np.isnan(precip_forecast_probability_matching_blended)
        precip_forecast_probability_matching_blended[nan_indices] = np.nanmin(
            precip_forecast_probability_matching_blended
        )

        # Apply the masking and prob. matching
        precip_field_mask_temp = None
        if self.__config.mask_method is not None:
            # apply the precipitation mask to prevent generation of new
            # precipitation into areas where it was not originally
            # observed
            precip_forecast_min_value = (
                worker_state.final_blended_forecast_recomposed.min()
            )
            if self.__config.mask_method == "incremental":
                # The incremental mask is slightly different from the implementation in
                # nowcasts.steps.py, as it is not computed in the Lagrangian space. Instead,
                # we use precip_forecast_probability_matched and let the mask_rim increase with
                # the time step until mask_rim_max. This ensures that for the first t time
                # steps, the buffer mask keeps increasing.
                precip_field_mask = (
                    precip_forecast_probability_matching_blended
                    >= self.__params.precip_threshold
                )

                # Buffer the mask
                # Convert the precipitation field mask into an 8-bit unsigned integer mask
                obs_mask_uint8 = precip_field_mask.astype("uint8")

                # Perform an initial binary dilation using the provided structuring element
                dilated_mask = binary_dilation(obs_mask_uint8, self.__params.struct)

                # Create a binary structure element for incremental dilations
                struct_element = generate_binary_structure(2, 1)

                # Initialize a floating-point mask to accumulate dilations for a smooth transition
                accumulated_mask = dilated_mask.astype(float)

                # Iteratively dilate the mask and accumulate the results to create a grayscale rim
                mask_rim_temp = min(
                    self.__params.mask_rim + t_sub - 1, self.__params.max_mask_rim
                )
                for _ in range(mask_rim_temp):
                    dilated_mask = binary_dilation(dilated_mask, struct_element)
                    accumulated_mask += dilated_mask

                # Normalize the accumulated mask values between 0 and 1
                precip_field_mask = accumulated_mask / np.max(accumulated_mask)
                # Get the final mask
                worker_state.final_blended_forecast_recomposed = (
                    precip_forecast_min_value
                    + (
                        worker_state.final_blended_forecast_recomposed
                        - precip_forecast_min_value
                    )
                    * precip_field_mask
                )
                precip_field_mask_temp = (
                    worker_state.final_blended_forecast_recomposed
                    > precip_forecast_min_value
                )
            elif self.__config.mask_method == "obs":
                # The mask equals the most recent benchmark
                # rainfall field
                precip_field_mask_temp = (
                    precip_forecast_probability_matching_blended
                    >= self.__params.precip_threshold
                )

            # Set to min value outside of mask
            worker_state.final_blended_forecast_recomposed[~precip_field_mask_temp] = (
                precip_forecast_min_value
            )

        # If probmatching_method is not None, resample the distribution from
        # both the extrapolation cascade and the model (NWP) cascade and use
        # that for the probability matching.
        if (
            self.__config.probmatching_method is not None
            and self.__config.resample_distribution
        ):
            arr1 = worker_state.precip_extrapolated_probability_matching[
                worker_state.subtimestep_index
            ]
            arr2 = worker_state.precip_models_timestep[j]
            # resample weights based on cascade level 2.
            # Areas where one of the fields is nan are not included.
            precip_forecast_probability_matching_resampled = (
                probmatching.resample_distributions(
                    first_array=arr1,
                    second_array=arr2,
                    probability_first_array=weights_probability_matching_normalized[0],
                    randgen=worker_state.randgen_probmatching[j],
                )
            )
        else:
            precip_forecast_probability_matching_resampled = (
                precip_forecast_probability_matching_blended.copy()
            )

        if self.__config.probmatching_method == "cdf":
            # nan indices in the extrapolation nowcast
            nan_indices = np.isnan(
                worker_state.precip_extrapolated_probability_matching[
                    worker_state.subtimestep_index
                ]
            )

            # Adjust the CDF of the forecast to match the resampled distribution combined from
            # extrapolation and model fields.
            # Rainfall outside the pure extrapolation domain is not taken into account.

            if np.any(np.isfinite(worker_state.final_blended_forecast_recomposed)):
                worker_state.final_blended_forecast_recomposed = (
                    probmatching.nonparam_match_empirical_cdf(
                        worker_state.final_blended_forecast_recomposed,
                        precip_forecast_probability_matching_resampled,
                        nan_indices,
                    )
                )
                precip_forecast_probability_matching_resampled = None

        elif self.__config.probmatching_method == "mean":
            # Use R_pm_blended as benchmark field and
            mean_probabiltity_matching_forecast = np.mean(
                precip_forecast_probability_matching_resampled[
                    precip_forecast_probability_matching_resampled
                    >= self.__params.precip_threshold
                ]
            )
            no_rain_mask = (
                worker_state.final_blended_forecast_recomposed
                >= self.__params.precip_threshold
            )
            mean_precip_forecast = np.mean(
                worker_state.final_blended_forecast_recomposed[no_rain_mask]
            )
            worker_state.final_blended_forecast_recomposed[no_rain_mask] = (
                worker_state.final_blended_forecast_recomposed[no_rain_mask]
                - mean_precip_forecast
                + mean_probabiltity_matching_forecast
            )
            precip_forecast_probability_matching_resampled = None

        final_blended_forecast_single_member.append(
            worker_state.final_blended_forecast_recomposed
        )
        return final_blended_forecast_single_member

    def __measure_time(self, label, start_time):
        """
        Measure and print the time taken for a specific part of the process.

        Parameters:
        - label: A description of the part of the process being measured.
        - start_time: The timestamp when the process started (from time.time()).
        """
        if self.__config.measure_time:
            elapsed_time = time.time() - start_time
            print(f"{label} took {elapsed_time:.2f} seconds.")
            return elapsed_time
        return None


def forecast(
    radar_dataset,
    model_dataset,
    timesteps,
    timestep,
    issuetime,
    n_ens_members,
    precip_nowcast=None,
    n_cascade_levels=6,
    blend_nwp_members=False,
    precip_thr=None,
    norain_thr=0.0,
    kmperpixel=None,
    extrap_method="semilagrangian",
    decomp_method="fft",
    bandpass_filter_method="gaussian",
    nowcasting_method="steps",
    noise_method="nonparametric",
    noise_stddev_adj=None,
    ar_order=2,
    vel_pert_method="bps",
    weights_method="bps",
    timestep_start_full_nwp_weight=None,
    conditional=False,
    probmatching_method="cdf",
    mask_method="incremental",
    resample_distribution=True,
    smooth_radar_mask_range=0,
    callback=None,
    return_output=True,
    seed=None,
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
):
    """
    Generate a blended nowcast ensemble by using the Short-Term Ensemble
    Prediction System (STEPS) method.

    Parameters
    ----------
    radar_dataset: xarray.Dataset
      Dataset containing the input precipitation fields as described in the
      documentation of :py:mod:`pysteps.io.importers`. It has to contain the
      ``velocity_x`` and ``velocity_y`` data variables, as well as any precipitation
      data variable. The time dimension of the dataset has to be size ``ar_order + 1``
      and the precipitation variable has to have this dimension. All velocity values
      are required to be finite.
    model_dataset: xarray.Dataset
      Dataset containing either raw (NWP) model forecast data or decomposed (NWP) model
      forecast data, as described in the documentation of :py:mod:`pysteps.io.importers`.
      It has to contain the ``velocity_x`` and ``velocity_y`` data variables, as well as
      any precipitation data variable, all with the dimensions (ens_number,time,y,x).
      If you supply decomposed data, the precipitation variable needs to have the
      dimensions (ens_number,time,cascade_level,y,x) and the dataset also has to contain
      the ``means`` and ``stds`` data variables, as obtained by calling
      :py:func:`pysteps.blending.utils.preprocess_nwp_data`. If you supply the original
      (NWP) model forecast data, it will be decomposed in this function. The time
      coordinate has to contain the issue time and all forecast lead times. All velocity
      values are required to be finite.

      Depending on your use case it can be advantageous to decompose the model
      forecasts outside beforehand, as this slightly reduces calculation times.
      This is possible with :py:func:`pysteps.blending.utils.preprocess_nwp_data`.
      However, if you have a lot of (NWP) model members (e.g. 1 model member per nowcast
      member), this can lead to excessive memory usage.

      To further reduce memory usage, both the precipitation and the velocity variables
      can be given as float32. They will then be converted to float64 before computations
      to minimize loss in precision.

      In case of one (deterministic) model as input, add an ``ens_number`` dimension of
      size 1 prior to calling this function.
    timesteps: int or list of floats
      Number of time steps to forecast or a list of time steps for which the
      forecasts are computed (relative to the input time step). The elements of
      the list are required to be in ascending order.
    timestep: float
      Time step of the motion vectors (minutes). Required if vel_pert_method is
      not None or mask_method is 'incremental'.
    issuetime: datetime
      Time at which the forecast is issued. Has to be equal to the last time in
      radar_dataset.
    n_ens_members: int
      The number of ensemble members to generate. This number should always be
      equal to or larger than the number of NWP ensemble members / number of
      NWP models.
    precip_nowcast: xarray.Dataset, optional
      Optional dataset containing an external nowcast as input to the blending, as
      returned by the methods in :py:mod:`pysteps.nowcasts` and described in the
      documentation of :py:mod:`pysteps.io.importers`. The precipitation variable
      has the dimensions (ens_number,time,y,x), or (time,y,x) for a deterministic
      nowcast, and the same units, transform, threshold, zerovalue and y and x
      coordinates as radar_dataset. The time coordinate has to contain all forecast lead times
      (after the issue time).
      If precip_nowcast is provided,
      the autoregression step and advection step will be omitted for the
      extrapolation cascade of the blending procedure and instead, precip_nowcast
      will be used as estimate. Defaults to None (which is the standard STEPS)
      method described in :cite:`Imhoff2023`.
      Note that nowcasting_method should be set to 'external_nowcast' if
      precip_nowcast is not None.

      There are two recommended ways of using an external nowcast, both of which
      reproduce the radar-side/NWP variance balance of the standard STEPS path:

      1. A probabilistic nowcast (e.g. the members of a STEPS ensemble, providing
         one member per blending call) combined with ``noise_method=None``. The
         external members already carry the stochastic variance, so no separate
         noise cascade is added and its weight is folded into the nowcast
         component (in quadrature) instead of being discarded.
      2. A deterministic nowcast (e.g. an advection-only or deterministic
         AI-based nowcast) combined with a noise generator (e.g.
         ``noise_method='nonparametric'``). A separate stochastic noise cascade
         is then generated, exactly as in the standard STEPS path.
    n_cascade_levels: int, optional
      The number of cascade levels to use. Defaults to 6,
      see issue #385 on GitHub.
    blend_nwp_members: bool
      Check if NWP models/members should be used individually, or if all of
      them are blended together per nowcast ensemble member. Standard set to
      false.
    precip_thr: float, optional
      Specifies the threshold value for minimum observable precipitation
      intensity. Required if mask_method is not None or conditional is True.
    norain_thr: float
      Specifies the threshold value for the fraction of rainy (see above) pixels
      in the radar rainfall field below which we consider there to be no rain.
      Depends on the amount of clutter typically present.
      Standard set to 0.0
    kmperpixel: float, optional
      Spatial resolution of the input data (kilometers/pixel). Required if
      vel_pert_method is not None or mask_method is 'incremental'.
    extrap_method: str, optional
      Name of the extrapolation method to use. See the documentation of
      :py:mod:`pysteps.extrapolation.interface`.
    decomp_method: {'fft'}, optional
      Name of the cascade decomposition method to use. See the documentation
      of :py:mod:`pysteps.cascade.interface`.
    bandpass_filter_method: {'gaussian', 'uniform'}, optional
      Name of the bandpass filter method to use with the cascade decomposition.
      See the documentation of :py:mod:`pysteps.cascade.interface`.
    nowcasting_method: {'steps', 'external_nowcast'},
      Name of the nowcasting method used to generate the nowcasts. If an external
      nowcast is provided, the script will use this as input and bypass the
      autoregression and advection of the extrapolation cascade. Defaults to 'steps',
      which follows the method described in :cite:`Imhoff2023`. Note, if
      nowcasting_method is 'external_nowcast', precip_nowcast cannot be None.
      See ``precip_nowcast`` for the two recommended ways of combining an
      external nowcast with the noise generator.
    noise_method: {'parametric','nonparametric','ssft','nested',None}, optional
      Name of the noise generator to use for perturbating the precipitation
      field. See the documentation of :py:mod:`pysteps.noise.interface`. If set to None,
      no noise is generated.
    noise_stddev_adj: {'auto','fixed',None}, optional
      Optional adjustment for the standard deviations of the noise fields added
      to each cascade level. This is done to compensate incorrect std. dev.
      estimates of casace levels due to presence of no-rain areas. 'auto'=use
      the method implemented in :py:func:`pysteps.noise.utils.compute_noise_stddev_adjs`.
      'fixed'= use the formula given in :cite:`BPS2006` (eq. 6), None=disable
      noise std. dev adjustment.
    ar_order: int, optional
      The order of the autoregressive model to use. Must be >= 1.
    vel_pert_method: {'bps',None}, optional
      Name of the noise generator to use for perturbing the advection field. See
      the documentation of :py:mod:`pysteps.noise.interface`. If set to None, the advection
      field is not perturbed.
    weights_method: {'bps','spn'}, optional
      The calculation method of the blending weights. Options are the method
      by :cite:`BPS2006` and the covariance-based method by :cite:`SPN2013`.
      Defaults to bps.
    timestep_start_full_nwp_weight: int, optional.
      The timestep, which should be smaller than timesteps, at which a linear
      transition takes place from the calculated weights to full (1.0) NWP weight
      (and zero extrapolation and noise weight) to ensure the blending
      procedure becomes equal to the NWP forecast(s) at the last timestep
      of the blending procedure. If not provided, the blending stick to the
      theoretical weights provided by the chosen weights_method for a given
      lead time and skill of each blending component.
    conditional: bool, optional
      If set to True, compute the statistics of the precipitation field
      conditionally by excluding pixels where the values are below the threshold
      precip_thr. This setting does not affect the noise standard deviation
      adjustment (noise_stddev_adj='auto'), which always uses conditional
      statistics (see #579).
    probmatching_method: {'cdf','mean',None}, optional
      Method for matching the statistics of the forecast field with those of
      the most recently observed one. 'cdf'=map the forecast CDF to the observed
      one, 'mean'=adjust only the conditional mean value of the forecast field
      in precipitation areas, None=no matching applied. Using 'mean' requires
      that mask_method is not None.
    mask_method: {'obs','incremental',None}, optional
      The method to use for masking no precipitation areas in the forecast field.
      The masked pixels are set to the minimum value of the observations.
      'obs' = apply precip_thr to the most recently observed precipitation intensity
      field, 'incremental' = iteratively buffer the mask with a certain rate
      (currently it is 1 km/min), None=no masking.
    resample_distribution: bool, optional
        Method to resample the distribution from the extrapolation and NWP cascade as input
        for the probability matching. Not resampling these distributions may lead to losing
        some extremes when the weight of both the extrapolation and NWP cascade is similar.
        Defaults to True.
    smooth_radar_mask_range: int, Default is 0.
      Method to smooth the transition between the radar-NWP-noise blend and the NWP-noise
      blend near the edge of the radar domain (radar mask), where the radar data is either
      not present anymore or is not reliable. If set to 0 (grid cells), this generates a
      normal forecast without smoothing. To create a smooth mask, this range should be a
      positive value, representing a buffer band of a number of pixels by which the mask
      is cropped and smoothed. The smooth radar mask removes the hard edges between NWP
      and radar in the final blended product. Typically, a value between 50 and 100 km
      can be used. 80 km generally gives good results.
    callback: function, optional
      Optional function that is called after computation of each time step of
      the nowcast. The function takes one argument: a three-dimensional array
      of shape (n_ens_members,h,w), where h and w are the height and width
      of the input precipitation fields, respectively. This can be used, for instance,
      writing the outputs into files.
    return_output: bool, optional
      Set to False to disable returning the output dataset. This can
      save memory if the intermediate results are written to output files using
      the callback function.
    seed: int, optional
      Optional seed number for the random generators.
    num_workers: int, optional
      The number of workers to use for parallel computation. Applicable if dask
      is enabled or pyFFTW is used for computing the FFT. When num_workers>1, it
      is advisable to disable OpenMP by setting the environment variable
      OMP_NUM_THREADS to 1. This avoids slowdown caused by too many simultaneous
      threads.
    fft_method: str, optional
      A string defining the FFT method to use (see FFT methods in
      :py:func:`pysteps.utils.interface.get_method`).
      Defaults to 'numpy' for compatibility reasons. If pyFFTW is installed,
      the recommended method is 'pyfftw'.
    domain: {"spatial", "spectral"}
      If "spatial", all computations are done in the spatial domain (the
      classical STEPS model). If "spectral", the AR(2) models and stochastic
      perturbations are applied directly in the spectral domain to reduce
      memory footprint and improve performance :cite:`PCH2019b`.
    outdir_path_skill: string, optional
      Path to folder where the historical skill are stored. Defaults to
      path_workdir from rcparams. If no path is given, './tmp' will be used.
    extrap_kwargs: dict, optional
      Optional dictionary containing keyword arguments for the extrapolation
      method. See the documentation of :py:func:`pysteps.extrapolation.interface`.
    filter_kwargs: dict, optional
      Optional dictionary containing keyword arguments for the filter method.
      See the documentation of :py:mod:`pysteps.cascade.bandpass_filters`.
    noise_kwargs: dict, optional
      Optional dictionary containing keyword arguments for the initializer of
      the noise generator. See the documentation of :py:mod:`pysteps.noise.fftgenerators`.
    vel_pert_kwargs: dict, optional
      Optional dictionary containing keyword arguments 'p_par' and 'p_perp' for
      the initializer of the velocity perturbator. The choice of the optimal
      parameters depends on the domain and the used optical flow method.

      Default parameters from :cite:`BPS2006`:
      p_par  = [10.88, 0.23, -7.68]
      p_perp = [5.76, 0.31, -2.72]

      Parameters fitted to the data (optical flow/domain):

      darts/fmi:
      p_par  = [13.71259667, 0.15658963, -16.24368207]
      p_perp = [8.26550355, 0.17820458, -9.54107834]

      darts/mch:
      p_par  = [24.27562298, 0.11297186, -27.30087471]
      p_perp = [-7.80797846e+01, -3.38641048e-02, 7.56715304e+01]

      darts/fmi+mch:
      p_par  = [16.55447057, 0.14160448, -19.24613059]
      p_perp = [14.75343395, 0.11785398, -16.26151612]

      lucaskanade/fmi:
      p_par  = [2.20837526, 0.33887032, -2.48995355]
      p_perp = [2.21722634, 0.32359621, -2.57402761]

      lucaskanade/mch:
      p_par  = [2.56338484, 0.3330941, -2.99714349]
      p_perp = [1.31204508, 0.3578426, -1.02499891]

      lucaskanade/fmi+mch:
      p_par  = [2.31970635, 0.33734287, -2.64972861]
      p_perp = [1.90769947, 0.33446594, -2.06603662]

      vet/fmi:
      p_par  = [0.25337388, 0.67542291, 11.04895538]
      p_perp = [0.02432118, 0.99613295, 7.40146505]

      vet/mch:
      p_par  = [0.5075159, 0.53895212, 7.90331791]
      p_perp = [0.68025501, 0.41761289, 4.73793581]

      vet/fmi+mch:
      p_par  = [0.29495222, 0.62429207, 8.6804131 ]
      p_perp = [0.23127377, 0.59010281, 5.98180004]

      fmi=Finland, mch=Switzerland, fmi+mch=both pooled into the same data set

      The above parameters have been fitted by using run_vel_pert_analysis.py
      and fit_vel_pert_params.py located in the scripts directory.

      See :py:mod:`pysteps.noise.motion` for additional documentation.
    clim_kwargs: dict, optional
      Optional dictionary containing keyword arguments for the climatological
      skill file. Arguments can consist of: 'outdir_path', 'n_models'
      (the number of NWP models) and 'window_length' (the minimum number of
      days the clim file should have, otherwise the default is used).
    mask_kwargs: dict
      Optional dictionary containing mask keyword arguments 'mask_f',
      'mask_rim' and 'max_mask_rim', the factor defining the the mask
      increment and the (maximum) rim size, respectively.
      The mask increment is defined as mask_f*timestep/kmperpixel.
    measure_time: bool
      If set to True, measure, print and return the computation time.

    Returns
    -------
    out: xarray.Dataset
      If return_output is True, a dataset as described in the documentation of
      :py:mod:`pysteps.io.importers` is returned containing a time series of forecast
      precipitation fields for each ensemble member. Otherwise, a None value
      is returned. The time series starts from t0+timestep, where timestep is
      taken from the metadata of the time coordinate. If measure_time is True, the
      return value is a three-element tuple containing the nowcast dataset, the
      initialization time of the nowcast generator and the time used in the
      main loop (seconds).

    See also
    --------
    :py:mod:`pysteps.extrapolation.interface`, :py:mod:`pysteps.cascade.interface`,
    :py:mod:`pysteps.noise.interface`, :py:func:`pysteps.noise.utils.compute_noise_stddev_adjs`

    References
    ----------
    :cite:`Seed2003`, :cite:`BPS2004`, :cite:`BPS2006`, :cite:`SPN2013`, :cite:`PCH2019b`

    Notes
    -----
    1. The blending currently does not blend the beta-parameters in the parametric
    noise method. It is recommended to use the non-parameteric noise method.

    2. If blend_nwp_members is True, the BPS2006 method for the weights is
    suboptimal. It is recommended to use the SPN2013 method instead.

    3. Not yet implemented (and neither in the steps nowcasting module): The regression
    of the lag-1 and lag-2 parameters to their climatological values. See also eq.
    12 - 19 in :cite: `BPS2004`. By doing so, the Phi parameters change over time,
    which enhances the AR process. This can become a future development if this
    turns out to be a warranted functionality.
    """

    # Check the input precip and ar_order to be consistent
    # zero-precip/constant field in previous time steps has to be removed
    # (constant field causes autoregression to fail)
    radar_precip_var = radar_dataset.attrs["precip_var"]
    precip = radar_dataset[radar_precip_var].values
    precip, ar_order = check_previous_radar_obs(
        precip,
        ar_order,
        {
            "precip_thr": precip_thr,
            "norain_thr": norain_thr,
            # Set default window function to "tukey" to match the default in check_inputs() below
            "win_fun": "tukey" if noise_kwargs is None else noise_kwargs["win_fun"],
        },
    )
    radar_dataset = radar_dataset.isel(time=slice(-precip.shape[0], None)).copy(
        deep=True
    )
    radar_dataset[radar_precip_var].values = precip

    blending_config = StepsBlendingConfig(
        n_ens_members=n_ens_members,
        n_cascade_levels=n_cascade_levels,
        blend_nwp_members=blend_nwp_members,
        precip_threshold=precip_thr,
        norain_threshold=norain_thr,
        kmperpixel=kmperpixel,
        timestep=timestep,
        extrapolation_method=extrap_method,
        decomposition_method=decomp_method,
        bandpass_filter_method=bandpass_filter_method,
        nowcasting_method=nowcasting_method,
        noise_method=noise_method,
        noise_stddev_adj=noise_stddev_adj,
        ar_order=ar_order,
        velocity_perturbation_method=vel_pert_method,
        weights_method=weights_method,
        timestep_start_full_nwp_weight=timestep_start_full_nwp_weight,
        conditional=conditional,
        probmatching_method=probmatching_method,
        mask_method=mask_method,
        resample_distribution=resample_distribution,
        smooth_radar_mask_range=smooth_radar_mask_range,
        seed=seed,
        num_workers=num_workers,
        fft_method=fft_method,
        domain=domain,
        outdir_path_skill=outdir_path_skill,
        extrapolation_kwargs=extrap_kwargs,
        filter_kwargs=filter_kwargs,
        noise_kwargs=noise_kwargs,
        velocity_perturbation_kwargs=vel_pert_kwargs,
        climatology_kwargs=clim_kwargs,
        mask_kwargs=mask_kwargs,
        measure_time=measure_time,
        callback=callback,
        return_output=return_output,
    )

    """
    With the new refactoring, the blending nowcaster is a class that can be used in multiple ways.
    This method is here to ensure that the class can be used in a similar way as the old function.
    The new refactoring provides more possibilities, eg. when doing multiple forecasts in a row, 
    the config does not need to be provided each time
    """
    # Create an instance of the new class with all the provided arguments
    blended_nowcaster = StepsBlendingNowcaster(
        radar_dataset,
        model_dataset,
        precip_nowcast,
        timesteps,
        issuetime,
        blending_config,
    )

    forecast_steps_nowcast = blended_nowcaster.compute_forecast()
    return forecast_steps_nowcast


# TODO: Where does this piece of code best fit: in utils or inside the class?
def calculate_ratios(correlations):
    """Calculate explained variance ratios from correlation.

    Parameters
    ----------
    Array of shape [component, scale_level, ...]
      containing correlation (skills) for each component (NWP and nowcast),
      scale level, and optionally along [y, x] dimensions.

    Returns
    -------
    out : numpy array
      An array containing the ratios of explain variance for each
      component, scale level, ...
    """
    # correlations: [component, scale, ...]
    square_corrs = np.square(correlations)
    # Calculate the ratio of the explained variance to the unexplained
    # variance of the nowcast and NWP model components
    out = square_corrs / (1 - square_corrs)
    # out: [component, scale, ...]
    return out


# TODO: Where does this piece of code best fit: in utils or inside the class?
def calculate_weights_bps(correlations):
    """Calculate BPS blending weights for STEPS blending from correlation.

    Parameters
    ----------
    correlations : array-like
      Array of shape [component, scale_level, ...]
      containing correlation (skills) for each component (NWP and nowcast),
      scale level, and optionally along [y, x] dimensions.

    Returns
    -------
    weights : array-like
      Array of shape [component+1, scale_level, ...]
      containing the weights to be used in STEPS blending for
      each original component plus an addtional noise component, scale level,
      and optionally along [y, x] dimensions.

    References
    ----------
    :cite:`BPS2006`

    Notes
    -----
    The weights in the BPS method can sum op to more than 1.0.
    """
    # correlations: [component, scale, ...]
    # Check if the correlations are positive, otherwise rho = 10e-5
    correlations = np.where(correlations < 10e-5, 10e-5, correlations)

    # If we merge more than one component with the noise cascade, we follow
    # the weights impolementation in either :cite:`BPS2006` or :cite:`SPN2013`.
    if correlations.shape[0] > 1:
        # Calculate weights for each source
        ratios = calculate_ratios(correlations)
        # ratios: [component, scale, ...]
        total_ratios = np.sum(ratios, axis=0)
        # total_ratios: [scale, ...] - the denominator of eq. 11 & 12 in BPS2006
        weights = correlations * np.sqrt(ratios / total_ratios)
        # weights: [component, scale, ...]

        # Calculate the weight of the noise component.
        # Original BPS2006 method in the following two lines (eq. 13)
        total_square_weights = np.sum(np.square(weights), axis=0)
        noise_weight = np.sqrt(1.0 - total_square_weights)
        # Finally, add the noise_weights to the weights variable.
        weights = np.concatenate((weights, noise_weight[None, ...]), axis=0)

    # Otherwise, the weight equals the correlation on that scale level and
    # the noise component weight equals 1 - this weight. This only occurs for
    # the weights calculation outside the radar domain where in the case of 1
    # NWP model or ensemble member, no blending of multiple models has to take
    # place
    else:
        noise_weight = 1.0 - correlations
        weights = np.concatenate((correlations, noise_weight), axis=0)

    return weights


# TODO: Where does this piece of code best fit: in utils or inside the class?
def calculate_weights_spn(correlations, covariance):
    """Calculate SPN blending weights for STEPS blending from correlation.

    Parameters
    ----------
    correlations : array-like
      Array of shape [n_components]
      containing correlation (skills) for each component (NWP models and nowcast).
    covariance : array-like
        Array of shape [n_components, n_components] containing the covariance
        matrix of the models that will be blended. If cov is set to None and
        correlations only contains one model, the weight equals the correlation
        on that scale level and the noise component weight equals 1 - this weight.

    Returns
    -------
    weights : array-like
      Array of shape [component+1]
      containing the weights to be used in STEPS blending for each original
      component plus an addtional noise component.

    References
    ----------
    :cite:`SPN2013`
    """
    # Check if the correlations are positive, otherwise rho = 10e-5
    correlations = np.where(correlations < 10e-5, 10e-5, correlations)

    if correlations.shape[0] > 1 and len(covariance) > 1:
        if isinstance(covariance, type(None)):
            raise ValueError("cov must contain a covariance matrix")
        else:
            # Make a numpy array out of cov and get the inverse
            covariance = np.where(covariance == 0.0, 10e-5, covariance)
            # Make sure the determinant of the matrix is not zero, otherwise
            # subtract 10e-5 from the cross-correlations between the models
            if np.linalg.det(covariance) == 0.0:
                covariance = covariance - 10e-5
            # Ensure the correlation of the model with itself is always 1.0
            for i, _ in enumerate(covariance):
                covariance[i][i] = 1.0
            # Use a numpy array instead of a matrix
            cov_matrix = np.array(covariance)
            # Get the inverse of the matrix using scipy's inv function
            cov_matrix_inv = inv(cov_matrix)
            # The component weights are the dot product between cov_matrix_inv and cor_vec
            weights = np.dot(cov_matrix_inv, correlations)
            weights = np.nan_to_num(
                weights, copy=True, nan=10e-5, posinf=10e-5, neginf=10e-5
            )
            weights_dot_correlations = np.dot(weights, correlations)
            # If the dot product of the weights with the correlations is
            # larger than 1.0, we assign a weight of 0.0 to the noise (to make
            # it numerically stable)
            if weights_dot_correlations > 1.0:
                noise_weight = np.array([0])
            # Calculate the noise weight
            else:
                noise_weight = np.sqrt(1.0 - weights_dot_correlations)
            # Convert weights to a 1D array
            weights = np.array(weights).flatten()
            # Ensure noise_weight is a 1D array before concatenation
            noise_weight = np.array(noise_weight).flatten()
            # Finally, add the noise_weights to the weights variable.
            weights = np.concatenate((weights, noise_weight), axis=0)

    # Otherwise, the weight equals the correlation on that scale level and
    # the noise component weight equals 1 - this weight. This only occurs for
    # the weights calculation outside the radar domain where in the case of 1
    # NWP model or ensemble member, no blending of multiple models has to take
    # place
    else:
        noise_weight = 1.0 - correlations
        weights = np.concatenate((correlations, noise_weight), axis=0)

    # Make sure weights are always a real number
    weights = np.nan_to_num(weights, copy=True, nan=10e-5, posinf=10e-5, neginf=10e-5)

    return weights


# TODO: Where does this piece of code best fit: in utils or inside the class?
def calculate_end_weights(
    previous_weights, timestep, n_timesteps, start_full_nwp_weight, model_only=False
):
    """Calculate the linear transition from the previous weights to the final weights
    (1.0 for NWP and 0.0 for the extrapolation and noise components). This method uses
    the BPS weights determination method to determine the corresponding noise.

    Parameters
    ----------
    previous_weights : array-like
      The weights from the previous timestep. This weight will be used to ensure
      a linear transition takes place from the last weights at the timestep of
      start_full_nwp_weight and the final weights (1.0 for NWP and 0.0 for
      the extrapolation and noise components).
    timestep : int
      The timestep or sub timestep for which the weight is calculated. Only
      used when start_full_nwp_weight is not None.
    n_timesteps: int
      The total number of forecast timesteps in the forecast.
    start_full_nwp_weight : int
      The timestep, which should be smaller than timesteps, at which a linear
      transition takes place from the calculated weights to full NWP weight
      (and zero extrapolation and noise weight) to ensure the blending
      procedure becomes equal to the NWP forecast(s) at the last timestep
      of the blending procedure. If not provided, the blending stick to the
      theoretical weights provided by the chosen weights_method for a given
      lead time and skill of each blending component.
    model_only : bool
      If set to True, the weights will only be determined for the model and
      noise components.

    Returns
    -------
    weights : array-like
      Array of shape [component+1, scale_level, ...]
      containing the weights to be used in STEPS blending for
      each original component plus an addtional noise component, scale level,
      and optionally along [y, x] dimensions.

    References
    ----------
    :cite:`BPS2006`

    Notes
    -----
    The weights in the BPS method can sum op to more than 1.0.
    """
    weights = previous_weights[:-1, :].copy()
    if not model_only:
        if timestep > start_full_nwp_weight and timestep < n_timesteps:
            weights[0, :] = weights[0, :] - (
                (timestep - start_full_nwp_weight)
                / (n_timesteps - start_full_nwp_weight)
                * weights[0, :]
            )
            weights[1:, :] = (
                1.0
                / weights[1:, :].shape[0]
                * (
                    weights[1:, :]
                    + (
                        (timestep - start_full_nwp_weight)
                        / (n_timesteps - start_full_nwp_weight)
                        * (1.0 - weights[1:, :])
                    )
                )
            )
        elif timestep > start_full_nwp_weight and timestep == n_timesteps:
            weights[0, :] = 0.0
            # If one model or model member is provided to blend together,
            # the weight equals 1.0, otherwise the sum of the weights
            # equals 1.0.
            weights[1:, :] = 1.0 / weights[1:, :].shape[0]

    else:
        if timestep > start_full_nwp_weight and timestep < n_timesteps:
            weights = (
                1.0
                / weights.shape[0]
                * (
                    weights
                    + (
                        (timestep - start_full_nwp_weight)
                        / (n_timesteps - start_full_nwp_weight)
                        * (1.0 - weights)
                    )
                )
            )
        elif timestep > start_full_nwp_weight and timestep == n_timesteps:
            weights[:] = 1.0 / weights.shape[0]

    if weights.shape[0] > 1:
        # Calculate the weight of the noise component.
        # Original BPS2006 method in the following two lines (eq. 13)
        total_square_weights = np.sum(np.square(weights), axis=0)
        noise_weight = np.sqrt(1.0 - total_square_weights)
        # Finally, add the noise_weights to the weights variable.
        weights = np.concatenate((weights, noise_weight[None, ...]), axis=0)
    else:
        noise_weight = 1.0 - weights
        weights = np.concatenate((weights, noise_weight), axis=0)

    return weights


# TODO: Where does this piece of code best fit: in utils or inside the class?
def blend_means_sigmas(means, sigmas, weights):
    """Calculate the blended means and sigmas, the normalization parameters
    needed to recompose the cascade. This procedure uses the weights of the
    blending of the normalized cascades and follows eq. 32 and 33 in BPS2004.

    Parameters
    ----------
    means : array-like
      Array of shape [number_components, scale_level, ...]
      with the mean for each component (NWP, nowcasts, noise).
    sigmas : array-like
      Array of shape [number_components, scale_level, ...]
      with the standard deviation for each component.
    weights : array-like
      An array of shape [number_components + 1, scale_level, ...]
      containing the weights to be used in this routine
      for each component plus noise, scale level, and optionally [y, x]
      dimensions, obtained by calling either
      :py:func:`pysteps.blending.steps.calculate_weights_bps` or
      :py:func:`pysteps.blending.steps.calculate_weights_spn`.

    Returns
    -------
    combined_means : array-like
      An array of shape [scale_level, ...]
      containing per scale level (cascade) the weighted combination of
      means from multiple components (NWP, nowcasts and noise).
    combined_sigmas : array-like
      An array of shape [scale_level, ...]
      similar to combined_means, but containing the standard deviations.

    """
    # Check if the dimensions are the same
    diff_dims = weights.ndim - means.ndim
    if diff_dims:
        for i in range(diff_dims):
            means = np.expand_dims(means, axis=means.ndim)
    diff_dims = weights.ndim - sigmas.ndim
    if diff_dims:
        for i in range(diff_dims):
            sigmas = np.expand_dims(sigmas, axis=sigmas.ndim)
    # Weight should have one component more (the noise component) than the
    # means and sigmas. Check this
    if (
        weights.shape[0] - means.shape[0] != 1
        or weights.shape[0] - sigmas.shape[0] != 1
    ):
        raise ValueError(
            "The weights array does not have one (noise) component more than mu and sigma"
        )
    else:
        # Throw away the last component, which is the noise component
        weights = weights[:-1]

    # Combine (blend) the means and sigmas
    combined_means = np.zeros(weights.shape[1])
    combined_sigmas = np.zeros(weights.shape[1])
    total_weight = np.sum((weights), axis=0)
    for i in range(weights.shape[0]):
        combined_means += (weights[i] / total_weight) * means[i]
        combined_sigmas += (weights[i] / total_weight) * sigmas[i]

    return combined_means, combined_sigmas
