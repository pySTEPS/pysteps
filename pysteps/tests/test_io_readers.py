from datetime import datetime, timedelta

import numpy as np
import xarray as xr

from pysteps.io import read_timeseries
from pysteps.tests.helpers import get_precipitation_fields


def test_read_timeseries_mch():
    precip_dataset = get_precipitation_fields(
        num_prev_files=1,
        num_next_files=1,
        return_raw=True,
        source="mch",
        log_transform=False,
    )

    precip_var = precip_dataset.attrs["precip_var"]
    precip_dataarray = precip_dataset[precip_var]

    assert isinstance(precip_dataset, xr.Dataset)
    assert precip_dataarray.shape[0] == 3


def test_read_timeseries():
    thresholds = {"a": 3.0, "b": 1.0, "c": 2.0}
    imported = []

    def importer(fn):
        imported.append(fn)
        precip = xr.DataArray(np.ones((2, 2)), dims=("y", "x"))
        precip.attrs["threshold"] = thresholds[fn]
        return xr.Dataset({"precip": precip}, attrs={"precip_var": "precip"})

    dates = [datetime(2026, 1, 1) + timedelta(minutes=5 * i) for i in range(3)]
    dataset = read_timeseries((list(thresholds), dates), importer)

    assert imported == ["a", "b", "c"]
    assert dataset["precip"].shape == (3, 2, 2)
    assert dataset["precip"].attrs["threshold"] == 1.0
