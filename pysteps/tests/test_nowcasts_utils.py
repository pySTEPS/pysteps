import numpy as np
import pytest

from pysteps import motion
from pysteps.nowcasts import utils as nowcast_utils
from pysteps.tests.helpers import get_precipitation_fields

main_loop_arg_names = (
    "timesteps",
    "ensemble",
    "num_ensemble_members",
    "velocity_perturbations",
    "return_output",
    "measure_time",
)

# TODO: add tests for callback and other untested options
main_loop_arg_values = [
    (6, False, 0, False, True, False),
    ([0.5, 1.5], False, 0, False, True, False),
    (6, True, 2, False, True, False),
    (6, True, 2, True, True, False),
    (6, False, 0, False, True, True),
    (6, False, 0, False, False, True),
]


@pytest.mark.parametrize(main_loop_arg_names, main_loop_arg_values)
def test_nowcast_main_loop(
    timesteps,
    ensemble,
    num_ensemble_members,
    velocity_perturbations,
    return_output,
    measure_time,
):
    """Test the nowcast_main_loop function."""
    dataset = get_precipitation_fields(
        num_prev_files=2,
        num_next_files=0,
        upscale=2000,
    )

    oflow_method = motion.get_method("LK")
    dataset = oflow_method(dataset)
    precip = dataset["precip_intensity"].values
    velocity = np.stack([dataset["velocity_x"].values, dataset["velocity_y"].values])

    precip = precip[-1]

    state = {"input": precip}
    extrap_method = "semilagrangian"

    def func(state, params):
        if not ensemble:
            precip_out = state["input"]
        else:
            precip_out = state["input"][np.newaxis, :]

        return precip_out, state

    precip_forecast = nowcast_utils.nowcast_main_loop(
        precip,
        velocity,
        state,
        timesteps,
        extrap_method,
        func,
        ensemble=ensemble,
        num_ensemble_members=num_ensemble_members,
        return_output=return_output,
        measure_time=measure_time,
    )

    # With measure_time, the loop time is returned also when there is no output.
    if measure_time:
        precip_forecast, _ = precip_forecast
    assert (precip_forecast is None) == (not return_output)
