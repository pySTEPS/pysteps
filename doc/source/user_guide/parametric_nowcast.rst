Parametric nowcasting and simulation
====================================

``pysteps.nowcasts.parametric.forecast`` takes three consecutive rain-rate
observations and returns an ensemble in mm/h. Transformation, motion estimation,
cascade decomposition, statistical estimation, and forecast evolution happen
inside the call. Each ensemble member represents one possible evolution of the
rainfall field. For simulations with prescribed rainfall statistics and motion,
use :func:`pysteps.nowcasts.parametric.simulate` instead. Both interfaces share
the same numerical evolution.

The method describes rainfall using the fraction of rainy pixels, the
rain-intensity distribution, spectral exponents describing spatial structure, and
correlation times describing persistence at different spatial scales. It holds
these statistics and motion fixed while individual rainfall patterns evolve.
Rain intensity is modelled in dBR, defined as ``10*log10(R)`` for rain rate R in
mm/h. A cascade separates this transformed field into bands of spatial scales;
each band evolves with a second-order autoregressive, or AR(2), model.

.. _parametric-forecast-paper:

From forecast arguments to the paper
------------------------------------

Figure 1 in Alan Seed's :download:`A parametric approach to generating ensemble rainfall nowcasts (PDF) <parametric/parametric_advection_nowcasts.pdf>`
shows one forecast step. Table 3 defines the model quantities. To inspect the
values for a particular forecast, pass ``return_diagnostics=True``. In the table
below, ``statistics`` and ``parameters`` are keys in the returned diagnostics
dictionary. The former contains estimates from the newest observation and the
latter contains the values selected for generation.

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - Argument or diagnostic
     - Paper reference
     - Meaning in pySTEPS
   * - ``dataset``, ``rain_threshold``, ``zerovalue``
     - Eq. (1), :math:`R(x)` and :math:`X(x)`
     - Input rain rate is in mm/h. Pixels at or above the threshold are
       transformed to dBR. Drier pixels receive ``zerovalue`` in dBR.
       ``statistics["rain_fraction"]`` is the wet fraction :math:`f` in Table 3.
   * - ``lower_truncation``, ``moment_distance_limit``
     - Appendix A, :math:`c, \mu, \sigma`
     - The fit uses cutoff :math:`c` in dBR. Inspect ``statistics["latent_mean"]``
       and ``statistics["latent_stdev"]`` for the fitted parent Normal. The
       distance limit selects that fit or the ordinary wet-pixel moments.
       The generation safeguard below can then reduce ``parameters["stdev_db"]``.
   * - ``kmperpixel``, ``n_cascade_levels``
     - Table 3, :math:`L_p` and :math:`K`; Eq. (2)
     - Pixel size in km and number of Gaussian bands in the decomposition.
       ``wavelengths_km`` gives the nominal wavelength of each band.
   * - ``scale_break``, ``parameters["beta_1"]``, ``parameters["beta_2"]``
     - Table 3, :math:`L_b`; Eq. (3), :math:`\beta_1, \beta_2`
     - The argument fixes the break wavelength in km. The forecast estimates
       the large- and small-scale exponents in :math:`P(f) \propto f^{-\beta}`.
       A fitted log–log slope of −1.90 gives an exponent of 1.90 in both
       the paper and the API.
   * - ``motion_kwargs``, ``timestep``
     - Eqs. (4)–(5), :math:`A_{-\Delta t}`
     - The operator advects the previous cascade states. The dataset supplies
       the observation interval (in minutes for ``timestep``). It can also
       supply displacements in pixels per interval. Otherwise ``motion_kwargs``
       configures the Lucas–Kanade estimate.
   * - ``observed_correlations``, ``observed_correlation_times_minutes``
     - Eqs. (6) and (9), :math:`\rho_{k,1}, \rho_{k,2}, \tau_k`
     - The three aligned observations give lag-one and lag-two correlations
       for each band. The implementation uses the one-sided sum in Eq. (9)
       to express persistence in minutes.
   * - ``reference_time``, ``reference_levels``, ``temporal_exponent``
     - Eq. (10), :math:`\tau_r, L_r, h`
     - The reference time is in minutes at the largest cascade wavelength
       (``wavelengths_km[0]``). The selected levels estimate that reference
       time when the caller omits it. The exponent scales it to each wavelength.
   * - ``alpha``, ``model_correlations``, ``ar_coefficients``
     - Eq. (11), :math:`\alpha`; Eqs. (5)–(7)
     - For each band, the forecast uses the target timescale and the lag-pair
       power law to construct the model correlations. These give the two AR
       coefficients and the innovation weight used to advance the band.
   * - ``noise_kwargs``, ``generation``
     - Fig. 1, calibrated stochastic field; Eq. (5), innovation term
     - The settings control generation of a field with the target marginal
       and spectrum. Its normalized bands supply the innovations.
       ``generation[member][lead]`` records the calibration for that draw.
   * - ``timesteps``, ``n_ens_members``
     - Table 4, forecast steps and ensemble members
     - Set the number of output intervals and independent member streams
       for one forecast initialization.

When comparing a run with the Auckland experiments, use the paper's settings
explicitly. For example, Table 4 uses a 15 km spectral break and the paper fits
:math:`h=0.77`; the API defaults are 20 km and 0.81. The paper's *Nowcast Engine*
section also reports using observed lag correlations directly for those
experiments. In ``forecast()``, the observed correlations estimate persistence
and the model correlations drive the AR update.

Nowcasting from observations
----------------------------

For observations stored in a v2 ``dataset`` with three time slices, ordered
oldest to newest::

    from pysteps import nowcasts

    forecast = nowcasts.get_method("parametric")
    ensemble, diagnostics = forecast(
        dataset,
        timesteps=12,
        n_ens_members=20,
        seed=42,
        return_diagnostics=True,
    )
    rain = ensemble[ensemble.attrs["precip_var"]]

The precipitation variable must have dimensions ``(time, y, x)``, in any order,
and its name must be stored in ``dataset.attrs["precip_var"]``. Its ``units``
attribute must be ``mm/h`` and ``transform`` must be absent or ``None``.
Observations must be floating point, finite, and nonnegative. Missing pixels
are rejected, including when the latest observation is dry.

The spatial coordinates must be regularly spaced with square pixels, ``units``
of ``m`` or ``km``, and signed ``stepsize`` attributes matching the coordinates.
Descending y coordinates are supported without reversing the data. The three
observation timestamps must be increasing, regularly spaced datetime64 values.
``time.attrs["stepsize"]`` must give their interval in seconds. Pixel size and
cadence are derived from these coordinates. Optional ``kmperpixel`` (km) and
``timestep`` (minutes) overrides must agree with the dataset. In particular,
450-second observations retain their physical interval of 7.5 minutes.

The result is an xarray dataset whose precipitation has dimensions
``(ens_number, time, y, x)``, with ensemble members numbered from one. It
preserves spatial coordinates and projection metadata and adds a scalar
``forecast_reference_time`` equal to the newest observation time. Forecast
valid times start one observation interval later. Outputs are thresholded
linear rain rates in mm/h, with the occurrence threshold and zero dry value
recorded in their attributes. Untransformed output omits the ``transform``
attribute, allowing native xarray NetCDF serialization. The numerical engine
loads arrays eagerly.

Fixed motion can be supplied in ``velocity_x`` and ``velocity_y`` dataset
variables, each with dimensions ``(y, x)`` in any order. Their values are x/y
pixel displacements per observation interval. Velocity units can be omitted,
as in the upstream motion methods, or recorded as ``pixels/timestep``.
Both components must be present together and finite. Otherwise dense
Lucas-Kanade motion is estimated from the latest two transformed observations.
Statistical parameters and motion remain fixed throughout each forecast.

For the complete Swiss radar nowcasting workflow, including clipping,
aggregation, plotting, and a lossless NetCDF round trip, see
:ref:`sphx_glr_auto_examples_plot_parametric_nowcast_swiss.py`. The common
dataset model is described in :py:mod:`pysteps.io.importers`.

The Swiss example also writes ``parametric_nowcast_swiss_member0.gif`` into
``rcparams.outputs["path_outputs"]`` (the current directory by default). It
plays the three QPE observations followed by the six forecasts of member index
zero, which has ``ens_number=1``. All frames share a map and colour scale, and
titles identify the data source and valid time. QPE retains measured rain
rates, while forecasts apply the configured occurrence threshold. The frames
show the actual five-minute fields, with no temporal interpolation.

NetCDF export
--------------

The returned dataset can be exported directly with xarray::

    import xarray as xr

    precip_var = ensemble.attrs["precip_var"]
    ensemble.to_netcdf(
        "forecast.nc",
        engine="netcdf4",
        encoding={precip_var: {"zlib": True, "complevel": 1}},
    )
    with xr.open_dataset("forecast.nc", engine="netcdf4") as reopened:
        xr.testing.assert_identical(ensemble, reopened.load())

This uses lossless compression and retains float64 rainfall, member identifiers,
valid times, forecast reference time, and available geographic metadata.
Projection metadata are preserved as supplied; this does not add missing CF
projection mappings. The older ``pysteps.io.exporters`` interface still expects
arrays and a separate metadata dictionary.

Callbacks continue to receive one NumPy array per lead. Native NetCDF export
here writes the assembled dataset; incremental writing through the older
exporter remains a separate interface.

Settings and regional calibration
---------------------------------

The defaults provide a starting configuration. Rainfall thresholds, spectral
corrections, temporal scaling, and parameter bounds may need adjustment for the
region, spatial resolution, and observation interval. The low-rain-fraction
replacement values below were derived from Auckland rainfall data; they are
regional estimates rather than universal constants.

Top-level settings:

.. list-table::
   :header-rows: 1

   * - Setting
     - Default
     - Meaning
   * - ``n_cascade_levels``
     - 6
     - Normalized Gaussian cascades
   * - ``rain_threshold``
     - 1.0
     - Occurrence threshold, mm/h
   * - ``scale_break``
     - 20.0
     - Fixed spectral break, km
   * - ``zerovalue``
     - threshold dBR - 0.1
     - Dry transformed value
   * - ``taper_sigma``
     - 5.0
     - Boundary-mask Gaussian width, pixels
   * - ``min_rain_fraction``
     - 0.025
     - Return dry rainfall for target fractions strictly below this value

Estimation settings are keyword arguments to ``forecast()``:

=========================== ======================== ==============================
Key                         Default                  Meaning
=========================== ======================== ==============================
``lower_truncation``        1.25                     Latent Normal fit cutoff, dBR
``temporal_exponent``       0.81                     Timescale versus wavelength
``alpha``                   2.72                     Pre-adjustment lag-pair power
``reference_levels``        ``(0,)``                 Levels used for reference time
``reference_time``          None                     Optional time prior, minutes
``moment_distance_limit``   0.5                      Latent/ordinary selection
``maximum_rain_rate``       200.0                    Upper wet quantile, mm/h
``beta_1_bounds``           (just above 1.25, 3.9)   Large-scale exponent bounds
``beta_2_max``              4.0                      Small-scale upper bound
``minimum_beta_gap``        0.1                      beta_2 >= beta_1 + gap
``correlation_time_bounds`` (60.0, 720.0)            Reference-time bounds, minutes
``low_rain_fraction``       0.05                     Regional fallback below this
``fallback_beta_1``         1.45                     Low-coverage exponent
``fallback_beta_2``         3.253958088759979        Regional median replacement
``fallback_reference_time`` 330.61752959848894       Regional median, minutes
=========================== ======================== ==============================

For configurations saved with the earlier signed-slope convention, negate both
beta values, both fallback betas, and any explicit ``spectral_bias``. Convert
``beta_1_bounds=(a, b)`` to ``(-b, -a)`` and ``beta_2_min=m`` to ``beta_2_max=-m``.
The minimum gap and calibration variances keep their values. New diagnostics
record the definition under ``spectral_convention``.

Ordinary wet-pixel moments and fitted parent-Normal moments are returned
separately in diagnostics. The latent pair is selected only if finite, with
positive scale, and within the configured normalized Euclidean distance of
the ordinary pair. Otherwise the ordinary pair is used. Below the low-coverage
threshold, both exponents and reference time are replaced together before joint
bounds are applied. The replacement small-scale exponent and reference time are
medians from the Auckland archive; all three replacement values are configurable.

The ``maximum_rain_rate`` safeguard applies only to ``forecast()``. Its default
of 200 mm/h is a modelling choice. Consider the resolution and characteristics
of the rainfall product when choosing a limit. Set ``maximum_rain_rate=None``
to reproduce the earlier behaviour without this safeguard.

The wet-pixel mapping uses an upper probability of :math:`1-\epsilon`, where
``noise_kwargs["eps"]`` defaults to 0.001. Given a limit :math:`R_{\max}` in mm/h,
the forecast keeps the selected dBR location :math:`\mu` and uses the scale

.. math::

   \sigma_{\mathrm{used}} = \min\left(\sigma,
   \frac{10\log_{10}(R_{\max})-\mu}{\Phi^{-1}(1-\epsilon)}\right).

Here :math:`\Phi^{-1}` is the standard Normal quantile function. The limit
must exceed ``rain_threshold``. A location leaving no positive scale raises
``ValueError``. Both the innovations and the rainfall fields after the AR update
use the adjusted scale. No output pixels are clipped. Reducing the scale
can lower the mean rain rate in mm/h and change exceedance probabilities.

With ``return_diagnostics=True``, compare ``safeguards["before_bounds"]["stdev_db"]``
with ``parameters["stdev_db"]``. Their applied-to-original ratio is
``safeguards["stdev_scale_factor"]``, equal to one when no adjustment was made.
The raw estimates remain in ``statistics``.

The forecast estimates reference time from the largest cascade level by default.
The standalone estimator averages scale-adjusted times from three levels by
default. Set ``reference_levels=(0, 1, 2)`` to use that approach in a forecast,
and choose a temporal scaling exponent appropriate to the data. Every selected
level must have a valid estimate; failed levels are not dropped automatically.
Timescales use the one-sided discrete AR(2) ACF sum including lag zero; they are
persistence summaries rather than forecast-skill horizons. Nominal wavelengths
come from the actual Gaussian filter. Scale-specific times at or below one
timestep resolve to white noise, with the limitation recorded in diagnostics.

``noise_kwargs`` accepts ``spectral_bias=0.5``, ``low_war_threshold=0.1``,
``max_attempts=5``, ``distance_threshold=1.0``,
``beta_variances=(0.067738, 0.076405)``, ``nbins=500``, and ``eps=0.001``.
The last two also control the post-AR marginal mapping. See
:doc:`calibrated_generator` for calibration and finite-grid limitations.

``motion_kwargs`` overrides dense Lucas-Kanade settings. Mapping values such
as ``lk_kwargs`` or ``fd_kwargs`` update the corresponding default submapping.
The defaults use window (31,31), three pyramid levels, minimum eigenvalue
3e-5, Shi-Tomasi corners (400, quality 0.025, separation 5), IDW interpolation
(8 neighbors, power 1.25), outlier settings 3.5 and 20, and declustering scale 8.
It is estimated from two images, once, with no velocity perturbations.

Dry and unavailable estimates
-----------------------------

If the newest field has no rain at the occurrence threshold, the ensemble is
zero, including when earlier observations were wet. Motion/noise generation is
unnecessary and the diagnostic status is ``dry_latest_observation``. Subthreshold
rain counts as dry for this method. Earlier constant fields give zero normalized
anomalies rather than a division by zero.

Positive rainfall requires at least two distinct wet-pixel values to estimate
its marginal. Failure raises a clear error. If spectral or temporal estimates
are unavailable outside the configured low-coverage fallback, the engine raises
instead of inventing estimates or reporting dry output. For example, partly dry
histories can lack a persistence estimate; users with an investigated temporal
prior can supply ``reference_time=200.0``. The raw failed
estimate remains visible, and bounds still apply to the supplied prior.

The post-AR fraction cutoff is separate: a valid positive target below 0.025
produces dry output. Set ``min_rain_fraction=0.0`` to disable that suppression.
Missing data is always an error.

Configured temporal fallback
----------------------------

A supplied temporal scaling model can replace unavailable persistence estimates::

    ensemble, diagnostics = forecast(
        dataset,
        timesteps=12,
        temporal_fallback={"lzero": 100.0, "tzero": 200.0},
        seed=42,
        return_diagnostics=True,
    )

These example values are illustrative. ``lzero`` is a positive reference
wavelength in km, and ``tzero`` is its positive correlation time in minutes.
If any observed AR(2) correlation time or the estimated reference time is invalid,
the method constructs correlation times for all levels from
``tzero * (wavelength / lzero)**temporal_exponent``. Requested times at or below
one observation interval resolve to white noise, as in the ordinary temporal
model. Diagnostics under ``temporal_selection`` record the selected source,
reason, and configuration.

Supplying ``temporal_fallback`` disables the combined low-rain-fraction
replacement of both exponents and reference time, even when temporal fallback is
not activated. Spatial estimates must therefore be available. Missing input,
invalid motion, and unavailable marginal estimates remain errors. An activated
fallback uses its configured time without clipping to
``correlation_time_bounds``; spectral bounds still apply. This option cannot be
combined with an explicit ``reference_time`` override.

Simulation with prescribed parameters
-------------------------------------

:func:`pysteps.nowcasts.parametric.simulate` uses supplied rainfall parameters
and motion to generate stochastic time series. The initial fields provide the
cascade states; they are not used to estimate the generation parameters.
This is useful for controlled experiments with specified rainfall statistics.
See :ref:`sphx_glr_auto_examples_plot_parametric_simulation.py` for a complete
example that constructs its initial history and a uniform advection field.

Supply the same three-field dataset used by ``forecast``, including both
``velocity_x`` and ``velocity_y`` variables. Their values are displacements in
pixels per observation interval. Motion is required even for a dry target;
use zero-valued components for no advection. The latest two fields initialize
the AR(2) state. The oldest field is accepted and validated for consistency
with the forecast input interface.

For an initial ``dataset`` prepared in this way::

    from pysteps.nowcasts.parametric import simulate

    parameters = {
        "beta_1": 2.4,
        "beta_2": 3.1,
        "rain_fraction": 0.2,
        "mean_db": 6.0,
        "stdev_db": 3.0,
    }
    ensemble, diagnostics = simulate(
        dataset,
        timesteps=12,
        parameters=parameters,
        reference_time=400.0,         # minutes
        reference_wavelength=256.0,  # km
        temporal_exponent=0.81,
        alpha=2.72,
        n_ens_members=1,
        seed=42,
        return_diagnostics=True,
    )

The five rainfall parameters are finite real scalars. ``rain_fraction`` must
lie in [0, 1] and ``stdev_db`` must be positive. The two spectral exponents describe how
power varies with frequency. ``mean_db`` and ``stdev_db`` are Normal location and scale in dBR.
These are generation targets, distinct from the initial fields' sample moments.
You can pass the forecast diagnostics parameter mapping directly when its
reference time agrees with the explicit argument. Values are held fixed without
moment selection, regional replacements, or clipping to estimation bounds.
Spectral calibration still uses the configurable controls described in
:doc:`calibrated_generator`.

Reference time and reference wavelength are required, positive inputs. In this
example, correlation time is 400 minutes at 256 km, and each cascade level uses

.. math::

    T_j = 400 \left(\frac{\lambda_j}{256}\right)^{0.81},

where :math:`\lambda_j` is its nominal wavelength in km. The defaults are
``temporal_exponent=0.81`` and ``alpha=2.72``. The helper
:func:`pysteps.timeseries.parametric.model_cascade_correlations` finds lag-1 and
lag-2 correlations for these times. The relation
``rho2 = rho1**alpha`` is adjusted where needed for a nonperiodic AR(2) model;
the correlations are then converted to AR coefficients and innovation weights.
These quantities are reported separately in diagnostics.

Correlation time is the one-sided discrete AR(2) autocorrelation sum including
lag zero. It is not an e-folding time. Requested times at or below the observation
interval use white noise, with the achieved times recorded. Distribution
matching and boundary feedback can change the correlations measured from the
resulting rainfall fields.

A zero target rain fraction produces dry output even from wet initial fields.
A positive target can generate rain from dry initial fields. Unlike ``forecast``,
``simulate`` defaults to ``min_rain_fraction=0.0`` so positive target fractions
are not suppressed. Missing inputs and failed positive-fraction distribution
mappings remain errors.

Shifted copies of one stochastic field can provide the initial history, as in
the gallery example. They describe pure translation, so the initial history
is not stationary under the prescribed temporal model. Interpretation of
simulated statistics should account for this initial transient.

The returned dataset, member numbering, random streams, callbacks, and output
retention follow the forecast conventions below. For compatibility, the output
``forecast_reference_time`` coordinate identifies the newest initial field.
With diagnostics requested, ``parameter_source`` is ``supplied`` and
``model_correlations`` and ``ar_coefficients`` identify the model driving the
simulation. No observation-based fitting diagnostics are produced.

State evolution and boundaries
------------------------------

Each member starts from the newest and previous initial cascade states.
One- and two-step semi-Lagrangian backward trajectories are cached once. The
two-step trajectory retains two unit integration steps. Histories are sampled
with linear interpolation and zero normalized anomalies outside the domain.
Normalized stochastic innovations are then added everywhere, including inflow.
There is no second output-advection pass or periodic wrap of rainfall.

After normalization across all cascade levels and spatial pixels together,
recomposition uses the innovation cascade's moments. Histogram-based marginal
mapping is applied to the recomposed field. The engine returns its inverse dBR
transform, then multiplies the transformed field by the smoothed one-step
domain mask and decomposes it again to form the next state. This nonlinear
feedback differs from native STEPS, which keeps its AR state separate from
output probability matching. Raw calibrated fields retain a rainfall marginal;
their cascade decomposition supplies normalized innovations.

All calculations and results are float64, and generated values must be finite.
Input observations and settings are not modified.

Randomness, diagnostics, and incremental output
-----------------------------------------------

A local NumPy SeedSequence spawns independent member streams. With the same
seed and settings, the leading members agree when ensemble size increases.
Global NumPy random state and supplied SeedSequence objects are unchanged.
When seed is omitted, diagnostics record the entropy needed to repeat the run.
Numerical implementations, calibration retry decisions, and method settings
are part of reproducibility.

``return_diagnostics=True`` returns ``(ensemble, diagnostics)`` with effective
settings, seed information, motion source/field, raw marginal and spectral
estimates, observed correlations/times, selected bounded parameters, safeguards,
AR coefficients, and calibration diagnostics indexed ``[member][lead]``.

A callback receives one complete ``(member, y, x)`` array in mm/h per lead.
Its copy can be modified without affecting state or retained output. Set
``return_output=False`` to return None while streaming; this retains cascade
histories and current fields rather than the full forecast horizon. Diagnostics
can still be requested. Callback exceptions propagate to the caller.

The method supports integer lead counts at the observation cadence,
fixed motion and parameters, complete grids, and AR(2). Irregular output times,
motion perturbations, and lead-dependent parameter blending remain extensions.
